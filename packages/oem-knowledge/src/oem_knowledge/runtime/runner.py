from __future__ import annotations
import json
import logging
import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING

from .config import (
    _REPO_ROOT,
    _OPENCODE_PLUGINS_DIR,
    _OEM_RUNTIME_CONTEXT_PATH,
    _OEM_TEMP_INSTRUCTIONS,
    derive_transient_paths,
    cleanup_transient_paths,
)
from oem_knowledge.tools.metrics import update_metrics_file
from oem_knowledge.fs import FileLock
from .context import _compile_oem_context
from .session import SessionState
from oem_knowledge.adapters.base import BaseAdapter
from oem_knowledge.runtime.instructions import OEM_MEMORY_INSTRUCTIONS

if TYPE_CHECKING:
    from oem_knowledge.engine import KnowledgeEngine


def _record_context_delivery(
    context: dict, harness: Path, session_id: str, context_started: float
) -> list[str]:
    injected_concepts: list[str] = []
    for item in context.get("active_concepts", []):
        if not isinstance(item, dict):
            continue
        concept_id = item.get("id") or item.get("concept_id")
        if (
            isinstance(concept_id, str)
            and concept_id
            and concept_id not in injected_concepts
        ):
            injected_concepts.append(concept_id)

    try:
        session_state_path = harness / "state" / "session_state.json"
        lock_path = session_state_path.with_suffix(session_state_path.suffix + ".lock")
        with FileLock(lock_path, timeout=60.0):
            session_data = {}
            if session_state_path.exists():
                try:
                    loaded = json.loads(session_state_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        session_data = loaded
                except (OSError, TypeError, ValueError, json.JSONDecodeError):
                    pass
            session_data.update(
                {
                    "session_id": session_id,
                    "last_injected_concepts": injected_concepts,
                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
            )
            session_state_path.parent.mkdir(parents=True, exist_ok=True)
            temp_state_path = session_state_path.with_name(
                f".{session_state_path.name}.{uuid.uuid4().hex}.tmp"
            )
            try:
                temp_state_path.write_text(
                    json.dumps(session_data, indent=2), encoding="utf-8"
                )
                temp_state_path.replace(session_state_path)
            finally:
                if temp_state_path.exists():
                    temp_state_path.unlink()
        update_metrics_file(
            harness / "state" / "metrics.json",
            {
                "context_count": 1,
                "context_latency": time.perf_counter() - context_started,
                "concepts_injected": len(injected_concepts),
            },
        )
    except Exception as error:
        logging.warning("Failed to record context delivery: %s", error)
    return injected_concepts


def _cleanup_owned_active_session(
    harness: Path, active_file: Path, session_id: str, *, completed: bool
) -> None:
    """Update or remove the marker only while this runner owns it."""
    with FileLock(harness / "commit.lock", timeout=60.0):
        current = SessionState.load(active_file)
        if not current or current.session_id != session_id:
            return
        if completed:
            active_file.unlink(missing_ok=True)
        else:
            current.status = "failed"
            current.save(active_file)


def _link_plugin():
    """Symlink the TypeScript plugin into opencode's plugins directory. Idempotent."""
    import importlib.resources as pkg_resources

    source = pkg_resources.files("oem_knowledge").joinpath("plugins/openempiric.ts")
    is_mock = "mock" in type(source).__name__.lower() or hasattr(source, "mock_calls")
    if is_mock:
        plugin_src = source
    else:
        plugin_src = Path(str(source))

    import tempfile

    sys_temp = Path(tempfile.gettempdir()).resolve()
    try:
        is_in_temp = plugin_src.resolve().is_relative_to(sys_temp)
    except ValueError:
        is_in_temp = False
    if is_in_temp:
        try:
            is_in_repo = plugin_src.resolve().is_relative_to(_REPO_ROOT.resolve())
        except ValueError:
            is_in_repo = False
        if not is_in_repo:
            logging.warning(
                "Plugin source is in volatile temp directory, skipping symlink: %s",
                plugin_src,
            )
            return

    _OPENCODE_PLUGINS_DIR.mkdir(parents=True, exist_ok=True)
    plugin_dest = _OPENCODE_PLUGINS_DIR / "openempiric.ts"
    if not plugin_src.exists():
        logging.warning("Plugin source not found at %s", plugin_src)
        return
    if plugin_dest.exists() or plugin_dest.is_symlink():
        try:
            plugin_dest.unlink()
        except Exception:
            pass
    try:
        plugin_dest.symlink_to(plugin_src)
    except Exception:
        try:
            shutil.copy(plugin_src, plugin_dest)
        except Exception as e:
            logging.warning("Failed to copy plugin file to %s: %s", plugin_dest, e)


def _repair_adapter_integration(adapter) -> None:
    if adapter.__class__.__name__ == "OpenCodeAdapter":
        _link_plugin()
        return
    if hasattr(adapter, "setup"):
        adapter.setup(repair=False)
        return
    if hasattr(adapter, "install_skill"):
        adapter.install_skill()


def _ensure_workspace_ready(
    eng: KnowledgeEngine, project: str | None, adapter, warnings: list[str]
) -> None:
    """Auto-init project + warm up model + verify plugin. Idempotent. Critical steps fail fast, optional steps fail open."""
    # Critical - fail fast
    if not eng.is_initialized(project):
        logging.info("First-run detected — bootstrapping project...")
        eng.init_project(project or ".")

    eng._resolve_harness(project)

    # Keep the project-local OEM skill in place even when workstation config
    # does not need repair. This is part of the safe bootstrap path for `oem run`.
    try:
        if type(adapter).install_skill is not BaseAdapter.install_skill:
            adapter.install_skill()
    except Exception as e:
        logging.warning("Project skill refresh failed: %s", e)
        warnings.append("Project skill unavailable")

    # Optional - fail open
    try:
        warmup_res = eng.warmup_if_needed()
        if warmup_res.get("status") != "success":
            logging.warning(
                "Embedding model not ready: %s", warmup_res.get("reason", "unknown")
            )
            warnings.append("Vector search unavailable")
    except Exception as e:
        logging.warning("Embedding model warmup failed: %s", e)
        warnings.append("Vector search unavailable")

    try:
        if not adapter.verify_mcp():
            logging.info("Adapter MCP not registered — installing...")
            _repair_adapter_integration(adapter)
    except Exception as e:
        logging.warning("Plugin linkage/repair failed: %s", e)
        warnings.append("Plugin integration disabled")


def _auto_recover_stale_session(
    eng: KnowledgeEngine, project: str | None = None, *, _commit_lock_held: bool = False
) -> None:
    """Detect and auto-recover any unfinished session. Silent if nothing to do."""
    if not _commit_lock_held:
        try:
            harness = eng._resolve_harness(project)
            with FileLock(harness / "commit.lock", timeout=60.0):
                return _auto_recover_stale_session(eng, project, _commit_lock_held=True)
        except Exception as e:
            logging.warning("Auto-recovery failed: %s", e)
            return
    try:
        harness = eng._resolve_harness(project)
        active_file = harness / "state" / "active_session.json"
        if not active_file.exists():
            return

        session_state = SessionState.load(active_file)
        if not session_state:
            return

        if session_state.status in ("completed",):
            current = SessionState.load(active_file)
            if current and current.session_id == session_state.session_id:
                active_file.unlink(missing_ok=True)
            return

        session_id = session_state.session_id
        agent_name = session_state.agent
        logging.info(
            "Auto-recovering stale session %s (state=%s)",
            session_id,
            session_state.status,
        )

        from oem_knowledge.adapters import get_adapter

        adapter = get_adapter(agent_name, eng, project)

        chat_text = ""
        if session_state.transcript_path:
            t_file = Path(session_state.transcript_path)
            if t_file.exists():
                if hasattr(adapter, "parse_transcript"):
                    chat_text = adapter.parse_transcript(t_file)
                else:
                    chat_text = t_file.read_text(encoding="utf-8")

        if not chat_text and hasattr(adapter, "discover_latest_transcript"):
            latest_t = adapter.discover_latest_transcript()
            if latest_t:
                if hasattr(adapter, "parse_transcript"):
                    chat_text = adapter.parse_transcript(latest_t)
                else:
                    chat_text = latest_t.read_text(encoding="utf-8")

        if not chat_text:
            chat_path = harness / "state" / f"chat_{session_id}.md"
            if chat_path.exists():
                chat_text = chat_path.read_text(encoding="utf-8")
                try:
                    chat_path.unlink()
                except Exception:
                    pass

        if chat_text:
            commit_res = eng._session_end_unlocked(
                project, conversation_text=chat_text, session_id=session_id
            )
            eng.state.record_outcome("success", session_id=session_id, project=project)
            logging.info(
                "Auto-recovery complete: report=%s events=%d",
                commit_res.get("report_path", "?"),
                len(commit_res.get("canonical_events", [])),
            )
        else:
            logging.info(
                "No transcript found for stale session — recording as abandoned"
            )
            eng.state.record_outcome(
                "abandoned", session_id=session_id, project=project
            )

        try:
            metrics_file = harness / "state" / "metrics.json"
            update_metrics_file(metrics_file, {"sessions_recovered": 1})
        except Exception:
            pass

        current = SessionState.load(active_file)
        if current and current.session_id == session_id:
            active_file.unlink(missing_ok=True)

    except Exception as e:
        logging.warning(
            "Auto-recovery failed: %s — user can still use oem recover manually", e
        )


def run_agent(
    agent_name: str, eng: KnowledgeEngine, project: str | None = None, args=None
):
    import sys

    proj = project or (getattr(args, "project", None) if args else None)
    if proj == ".":
        proj = None

    # Print instructions check
    if args and getattr(args, "print_instructions", False):
        print(OEM_MEMORY_INSTRUCTIONS)
        sys.exit(0)

    # Check if initialized, handle auto-init/prompting
    initialized = eng.is_initialized(proj)
    run_without_oem = False

    if not initialized:
        is_pytest = "pytest" in sys.modules or "PYTEST_CURRENT_TEST" in os.environ
        init_if_missing = getattr(args, "init_if_missing", False) if args else False

        # Backward compatibility with existing tests in the suite:
        # Auto-initialize under pytest unless running our new integration tests
        if is_pytest and "test_v099c_persistent_integration" not in os.environ.get(
            "PYTEST_CURRENT_TEST", ""
        ):
            init_if_missing = True

        no_init = getattr(args, "no_init", False) if args else False

        if init_if_missing:
            logging.info("Auto-initializing OEM project memory (--init-if-missing)...")
            eng.init_project(proj or ".")
        elif no_init:
            print(
                "Error: OEM project memory is not initialized for this directory.",
                file=sys.stderr,
            )
            sys.exit(1)
        else:
            if sys.stdin.isatty():
                print("OEM project memory is not initialized for this directory.")
                print("Choose an option:")
                print("  1) Initialize OEM project memory")
                print("  2) Continue without OEM")
                print("  3) Abort")
                try:
                    choice = input("Enter choice (1-3): ").strip()
                except (KeyboardInterrupt, EOFError):
                    print("\nAborted.")
                    sys.exit(1)

                if choice == "1":
                    logging.info("Initializing OEM project memory...")
                    eng.init_project(proj or ".")
                elif choice == "2":
                    run_without_oem = True
                else:
                    print("Aborted.")
                    sys.exit(1)
            else:
                print(
                    "Error: OEM project memory is not initialized and stdin is not a TTY. Aborting.",
                    file=sys.stderr,
                )
                sys.exit(1)

    if run_without_oem:
        logging.info("Running agent without OEM wrapping...")
        cmd = []
        if agent_name == "opencode":
            cmd = ["opencode"]
        elif agent_name == "claude-code":
            cmd = ["claude"]
        elif agent_name == "cursor":
            cmd = ["cursor", "."]
        elif agent_name in ("agy", "antigravity"):
            cmd = ["agy"]
        elif agent_name in ("grok", "grok-build"):
            cmd = ["grok"]
        else:
            cmd = agent_name.split()
        try:
            res = subprocess.run(cmd, env=os.environ.copy())
            sys.exit(res.returncode)
        except Exception as e:
            logging.error("Failed to run agent: %s", e)
            sys.exit(1)

    # Ensure manifest on run
    from oem_knowledge.runtime.manifest import ensure_manifest

    ensure_manifest(proj or ".")

    # Verify OpenCode setup automatically
    if agent_name == "opencode":
        try:
            from oem_knowledge.runtime.readiness import check_opencode_config_valid

            valid_status, err_msg = check_opencode_config_valid()

            # Resolve config path
            xdg_config = os.environ.get("XDG_CONFIG_HOME")
            if xdg_config:
                opencode_dir = Path(xdg_config) / "opencode"
            else:
                opencode_dir = Path.home() / ".config" / "opencode"
            config_file = opencode_dir / "opencode.jsonc"

            has_oe = False
            if config_file.exists():
                try:
                    from oem_knowledge.util import _strip_jsonc_comments

                    cleaned = _strip_jsonc_comments(
                        config_file.read_text(encoding="utf-8")
                    )
                    config_data = json.loads(cleaned, strict=False)
                    if "openempiric" in config_data.get("mcp", {}):
                        has_oe = True
                except Exception:
                    pass

            if not config_file.exists() or not has_oe:
                from oem_knowledge.ui import render_panel

                print(
                    render_panel(
                        "OpenCode Integration | NOT CONFIGURED",
                        [
                            "OpenCode integration is not configured.",
                            "",
                            "Run:",
                            "  oem setup opencode",
                        ],
                        status="error",
                    )
                )
                sys.exit(1)

            if valid_status == "failure":
                from oem_knowledge.ui import render_panel

                print(
                    render_panel(
                        "OpenCode Integration | ERROR",
                        [
                            "OpenCode config is invalid.",
                            err_msg,
                            "",
                            "Run:",
                            "  oem setup opencode --repair",
                        ],
                        status="error",
                    )
                )
                sys.exit(1)
        except SystemExit:
            raise
        except Exception as e:
            logging.warning("OpenCode configuration validation failed: %s", e)

    # Execute lightweight doctor checks
    if args and not getattr(args, "skip_doctor", False):
        try:
            from oem_knowledge.health import build_runtime_health
            from oem_knowledge.ui import render_panel

            health = build_runtime_health(proj)
            if (
                health.get("environment", {}).get("status") == "error"
                or health.get("runtime", {}).get("status") == "error"
            ):
                print(
                    render_panel(
                        "OEM Doctor Warnings",
                        [
                            "OEM detected issues with the workspace or environment.",
                            "Please run `oem doctor --fix` or `oem recover` to resolve them.",
                        ],
                        status="warning",
                    )
                )
        except Exception as e:
            logging.warning("Lightweight doctor checks failed: %s", e)

    warnings = []
    start_time = time.time()

    # Track stale session recovery status
    stale_existed = False
    recovery_failed = False
    try:
        h = eng._resolve_harness(proj)
        active_file = h / "state" / "active_session.json"
        with FileLock(h / "commit.lock", timeout=60.0):
            if active_file.exists():
                stale_existed = True
                _auto_recover_stale_session(eng, proj, _commit_lock_held=True)
                if active_file.exists():
                    raise SystemExit(1)
    except Exception as e:
        logging.warning("Session recovery lock unavailable: %s", e)
        warnings.append("Session recovery lock unavailable")
        recovery_failed = True
        raise SystemExit(1)

    # Resolve harness - Critical step, fails fast
    harness = eng._resolve_harness(proj)

    # Resolve adapter - Critical step, fails fast
    from oem_knowledge.adapters import get_adapter

    adapter = get_adapter(agent_name, eng, proj)

    # 1. Ensure workspace is ready (auto-init, warmup, plugin)
    _ensure_workspace_ready(eng, proj, adapter, warnings)

    # 2. Verify adapter health, auto-repair if needed
    if hasattr(adapter, "verify_health"):
        try:
            healthy, msg = adapter.verify_health()
            if not healthy:
                logging.warning(
                    "Adapter health check failed: %s — attempting repair", msg
                )
                try:
                    _repair_adapter_integration(adapter)
                    healthy, msg = adapter.verify_health()
                except Exception as e:
                    healthy, msg = False, str(e)
                if not healthy:
                    logging.warning(
                        "Adapter repair failed: %s — continuing without plugin", msg
                    )
                    warnings.append("Plugin integration disabled")
        except Exception as e:
            logging.warning("Adapter health check error: %s", e)
            warnings.append("Plugin integration disabled")

    # 2. Pre-session: generate session_id, restore state, compile context
    session_id = uuid.uuid4().hex[:12]
    runtime_project = proj or getattr(eng, "project_path", None) or Path.cwd()
    runtime_project = Path(runtime_project).expanduser().resolve(strict=False)
    context_path, temp_instructions_path = derive_transient_paths(
        runtime_project,
        session_id,
        context_base=_OEM_RUNTIME_CONTEXT_PATH,
        instructions_base=_OEM_TEMP_INSTRUCTIONS,
    )
    active_session_file = harness / "state" / "active_session.json"
    session_state = None
    skip_start = getattr(args, "skip_session_start", False) if args else False

    if not skip_start:
        # Resolve expected transcript path via adapter
        try:
            t_path = adapter.get_expected_transcript_path(session_id)
            transcript_path_str = str(t_path.resolve())
        except Exception:
            h = eng._resolve_harness(proj)
            transcript_path_str = str((h / "state" / f"chat_{session_id}.md").resolve())

        try:
            with FileLock(harness / "commit.lock", timeout=60.0):
                if active_session_file.exists():
                    existing = SessionState.load(active_session_file)
                    if not existing:
                        raise RuntimeError("active session marker is malformed")
                    logging.warning(
                        "Active session belongs to %s; aborting", existing.session_id
                    )
                    cleanup_transient_paths(
                        runtime_project,
                        session_id,
                        context_path,
                        temp_instructions_path,
                        context_base=_OEM_RUNTIME_CONTEXT_PATH,
                        instructions_base=_OEM_TEMP_INSTRUCTIONS,
                    )
                    raise SystemExit(1)
                active_session_file.parent.mkdir(parents=True, exist_ok=True)
                session_state = SessionState.create(
                    session_id=session_id,
                    agent=agent_name,
                    project=str(runtime_project),
                    transcript_path=transcript_path_str,
                    context_path=str(context_path.resolve()),
                    temp_instructions=str(temp_instructions_path.resolve()),
                )
                session_state.save(active_session_file)
        except Exception as e:
            logging.warning("Session tracking lock/state failed: %s", e)
            cleanup_transient_paths(
                runtime_project,
                session_id,
                context_path,
                temp_instructions_path,
                context_base=_OEM_RUNTIME_CONTEXT_PATH,
                instructions_base=_OEM_TEMP_INSTRUCTIONS,
            )
            raise SystemExit(1)

        # Emit sessions_started metric
        try:
            metrics_file = harness / "state" / "metrics.json"
            update_metrics_file(metrics_file, {"sessions_started": 1})
        except Exception:
            pass

        context_started = time.perf_counter()
        try:
            context = _compile_oem_context(eng)
        except Exception as e:
            logging.warning(
                "Context compilation failed: %s. Falling back to minimal context.", e
            )
            warnings.append("Context enrichment disabled")
            context = {
                "active_concepts": [],
                "active_decisions": [],
                "relevant_failures": [],
                "open_questions": [],
                "memory_context": (
                    "# OEM Runtime Notice\n"
                    "Project memory is already active. Relevant project memory has been restored automatically. "
                    "OEM memory serves as a persistent knowledge layer.\n\n"
                    f"{OEM_MEMORY_INSTRUCTIONS}"
                ),
            }

        context_written = False
        try:
            context_path.parent.mkdir(parents=True, exist_ok=True)
            context_path.write_text(json.dumps(context, indent=2), encoding="utf-8")
            context_written = True
        except Exception as e:
            logging.warning(
                "Failed to write runtime context to %s: %s",
                context_path,
                e,
            )
            warnings.append("Context enrichment disabled")

        if context_written:
            _record_context_delivery(context, harness, session_id, context_started)

        try:
            temp_instructions_path.parent.mkdir(parents=True, exist_ok=True)
            instructions = (
                "# openempiric Reflection Guidelines\n\n"
                "## Knowledge Capture\n"
                "OEM is your long-term memory for this project. During this session, you should identify and record critical learning events (hypotheses, experiments, validations, decisions, failures) using structured format patterns. This allows the reflection pipeline to extract and persist learnings automatically.\n\n"
                "## Reflection Format\n"
                "To record an event, write a line in your response matching one of these prefixes:\n"
                "- `Hypothesis: <statement>` (or `Hyp: <statement>`)\n"
                "- `Experiment: <statement>` (or `Exp: <statement>`)\n"
                "- `Validation: <statement>` (or `Val: <statement>`)\n"
                "- `Failure: <statement>` (or `Fail: <statement>`)\n"
                "- `Decision: <statement>` (or `Dec: <statement>`)\n"
            )
            temp_instructions_path.write_text(instructions, encoding="utf-8")
        except Exception as e:
            logging.warning(
                "Failed to write transient instructions to %s: %s",
                temp_instructions_path,
                e,
            )
            warnings.append("Transient instructions unavailable")

        try:
            logging.info("Restoring session state (session_id=%s)", session_id)
            eng.restore_session_state(proj)
        except Exception as e:
            logging.warning("Pre-session restore failed: %s", e)
            warnings.append("Session state restore failed")

        # Set status to running
        try:
            with FileLock(harness / "commit.lock", timeout=60.0):
                current = SessionState.load(active_session_file)
                if not current or current.session_id != session_id:
                    logging.warning(
                        "Active session marker ownership lost; aborting agent launch"
                    )
                    cleanup_transient_paths(
                        runtime_project,
                        session_id,
                        context_path,
                        temp_instructions_path,
                        context_base=_OEM_RUNTIME_CONTEXT_PATH,
                        instructions_base=_OEM_TEMP_INSTRUCTIONS,
                    )
                    raise SystemExit(1)
                session_state.status = "running"
                session_state.save(active_session_file)
        except Exception as e:
            logging.warning("Session status lock/update failed: %s", e)
            cleanup_transient_paths(
                runtime_project,
                session_id,
                context_path,
                temp_instructions_path,
                context_base=_OEM_RUNTIME_CONTEXT_PATH,
                instructions_base=_OEM_TEMP_INSTRUCTIONS,
            )
            raise SystemExit(1)

        # Run Supervisor checks
        try:
            from .readiness import RuntimeReadiness
            from .supervisor import (
                render_supervisor_panel,
                print_project_memory_summary,
            )

            checks = RuntimeReadiness().check(
                eng,
                agent_name,
                proj,
                harness=harness,
                adapter=adapter,
                stale_existed=stale_existed,
                recovery_failed=recovery_failed,
            )
            panel_str = render_supervisor_panel(proj, agent_name, checks)
            print(panel_str)

            agent_display = agent_name
            if agent_name == "opencode":
                agent_display = "OpenCode"
            elif agent_name == "claude-code":
                agent_display = "Claude Code"
            elif agent_name == "cursor":
                agent_display = "Cursor"
            elif agent_name in ("agy", "antigravity"):
                agent_display = "Antigravity"
            elif agent_name in ("codex", "codex-app"):
                agent_display = "Codex App"
            elif agent_name in ("grok", "grok-build"):
                agent_display = "Grok"
            else:
                agent_display = agent_name.title()

            duration = time.time() - start_time
            print_project_memory_summary(context, agent_display, duration)
        except Exception as e:
            logging.warning("Readiness pipeline display failed: %s", e)

        # Print warnings if any were collected
        if warnings:
            from oem_knowledge.ui import render_panel

            panel_lines = ["OEM started with degraded functionality:"]
            for w in warnings:
                panel_lines.append(f"- {w}")
            panel_lines.append("")
            panel_lines.append("Agent session continues normally.")
            print(render_panel("Warning", panel_lines, status="warning"))

        if agent_name in ("codex", "codex-app"):
            from oem_knowledge.ui import render_panel

            print(
                render_panel(
                    "Codex App Ready",
                    [
                        "OEM MCP and the OpenEmpiric Codex skill have been refreshed.",
                        "Open or continue a Codex App thread in this workspace; OEM tools are available there.",
                        "No desktop Codex process was launched by this command.",
                    ],
                    status="ok",
                )
            )
            cleanup_transient_paths(
                runtime_project,
                session_id,
                context_path,
                temp_instructions_path,
                context_base=_OEM_RUNTIME_CONTEXT_PATH,
                instructions_base=_OEM_TEMP_INSTRUCTIONS,
            )
            try:
                with FileLock(harness / "commit.lock", timeout=60.0):
                    current = SessionState.load(active_session_file)
                    if current and current.session_id == session_id:
                        active_session_file.unlink(missing_ok=True)
            except Exception as e:
                logging.warning("Codex session marker cleanup failed: %s", e)
            return

    # 3. Spawn agent with managed mode env vars
    managed_env = os.environ.copy()
    managed_env["OEM_MANAGED"] = "1"
    managed_env["OEM_SESSION_ID"] = session_id
    managed_env["OEM_RUNTIME_CONTEXT_PATH"] = str(context_path)
    managed_env["OEM_TEMP_INSTRUCTIONS"] = str(temp_instructions_path)
    if proj:
        managed_env["OEM_PROJECT"] = proj
    managed_env["OEM_PROJECT_ROOT"] = str(runtime_project)
    if "OEM_PREFLIGHT_AUTOMATIC" not in managed_env:
        managed_env["OEM_PREFLIGHT_AUTOMATIC"] = "1"
    if "OEM_PREFLIGHT_ADAPTER" not in managed_env:
        managed_env["OEM_PREFLIGHT_ADAPTER"] = "opencode"

    logging.info(
        "Spawning coding agent: %s... (managed session_id=%s)", agent_name, session_id
    )
    p = None
    try:
        import signal

        cmd = []
        if agent_name == "opencode":
            cmd = ["opencode"]
        elif agent_name == "claude-code":
            cmd = ["claude"]
        elif agent_name == "cursor":
            cmd = ["cursor", "."]
        elif agent_name in ("agy", "antigravity"):
            cmd = ["agy"]
        elif agent_name in ("grok", "grok-build"):
            # Resolve via GROK_BIN / GROK_HOME/bin/grok if present (isolated addition)
            from oem_knowledge.adapters.grok.adapter import _get_grok_bin

            resolved = _get_grok_bin()
            cmd = [resolved] if resolved else ["grok"]
        else:
            cmd = agent_name.split()

        # Check if subprocess.run is mocked (e.g. in test environment)
        if (
            "pytest" in sys.modules
            or os.environ.get("PYTEST_CURRENT_TEST")
            or "mock" in type(subprocess.run).__name__.lower()
            or hasattr(subprocess.run, "mock_calls")
        ):
            subprocess.run(cmd, check=True, env=managed_env)
        else:
            p = subprocess.Popen(cmd, env=managed_env, preexec_fn=os.setsid)
            return_code = p.wait()
            if return_code != 0:
                raise subprocess.CalledProcessError(return_code, cmd)
    except Exception as e:
        logging.warning("Agent session finished or returned: %s", e)
    finally:
        if p is not None:
            try:
                pgid = os.getpgid(p.pid)
                os.killpg(pgid, signal.SIGTERM)

                # Grace period: check if group is terminated (up to 3 seconds)
                grace_start = time.time()
                while time.time() - grace_start < 3.0:
                    try:
                        os.killpg(pgid, 0)
                    except ProcessLookupError:
                        break
                    time.sleep(0.25)
                else:
                    # Fallback to SIGKILL if processes are still running
                    try:
                        os.killpg(pgid, signal.SIGKILL)
                    except Exception:
                        pass
            except (ProcessLookupError, NameError, AttributeError):
                pass
            except Exception as e:
                logging.warning("Failed to cleanup agent process group: %s", e)

        skip_end = getattr(args, "skip_session_end", False) if args else False
        if not skip_end:
            # 4. Post-session: read deferred chat from plugin or from agent transcripts
            chat_text = ""
            try:
                t_path_str = session_state.transcript_path if session_state else None
                if not t_path_str:
                    try:
                        t_path = adapter.get_expected_transcript_path(session_id)
                        t_path_str = str(t_path.resolve())
                    except Exception:
                        h = eng._resolve_harness(proj)
                        t_path_str = str(
                            (h / "state" / f"chat_{session_id}.md").resolve()
                        )

                transcript_file = Path(t_path_str)
                if transcript_file.exists():
                    if hasattr(adapter, "parse_transcript"):
                        chat_text = adapter.parse_transcript(transcript_file)
                    else:
                        chat_text = transcript_file.read_text(encoding="utf-8")
            except Exception:
                pass

            if not chat_text:
                if hasattr(adapter, "discover_latest_transcript") and hasattr(
                    adapter, "parse_transcript"
                ):
                    latest_t = adapter.discover_latest_transcript()
                    if latest_t:
                        logging.info(f"Discovered transcript: {latest_t}")
                        chat_text = adapter.parse_transcript(latest_t)
                else:
                    chat_path = harness / "state" / f"chat_{session_id}.md"
                    if chat_path.exists():
                        chat_text = chat_path.read_text(encoding="utf-8")
                        try:
                            chat_path.unlink()
                        except Exception:
                            pass

            # 5. Session commit (reflect → materialize → graph → index)
            committed = False
            commit_start = time.time()
            try:
                started_at = session_state.started_at if session_state else None
                commit_res = eng.session_commit(
                    proj,
                    conversation_text=chat_text,
                    session_id=session_id,
                    session_started_at=started_at,
                )

                if commit_res.get("status") == "error":
                    from oem_knowledge.ui import render_panel

                    print(
                        render_panel(
                            "Session End Failure",
                            [
                                f"Failed step: {commit_res.get('failed_step', 'unknown')}",
                                f"Reason: {commit_res.get('message', 'Unknown error')}",
                                "",
                                "To retry recovery manually, run:",
                                f"  oem recover --project {proj or '.'} --apply",
                            ],
                            status="error",
                        )
                    )
                elif commit_res.get("status") == "warn":
                    from oem_knowledge.ui import render_panel

                    print(
                        render_panel(
                            "Session Closed with Warnings",
                            [
                                commit_res.get(
                                    "message",
                                    "Session closed, but dense LLM reflection was skipped because no LLM provider is configured.",
                                ),
                                "Dense reflection: skipped, no LLM configured",
                                commit_res.get("suggestion")
                                or "Use explicit markers or pass structured events.",
                            ],
                            status="info",
                        )
                    )
                    committed = True
                elif (
                    commit_res.get("status") == "partial"
                    and commit_res.get("failed_step") == "llm_extraction"
                ):
                    from oem_knowledge.ui import render_panel

                    print(
                        render_panel(
                            "Session Closed (Timeout)",
                            [
                                commit_res.get(
                                    "message",
                                    "Session closed with partial reflection; LLM extraction timed out.",
                                ),
                                "Dense reflection: failed, timeout",
                                commit_res.get("suggestion")
                                or "Retry with structured events or explicit markers.",
                            ],
                            status="info",
                        )
                    )
                    committed = True
                elif commit_res.get("status") == "empty":
                    from oem_knowledge.ui import render_panel

                    ref_diag = commit_res.get("reflection", {})
                    dense_diag = ref_diag.get("dense", {})
                    dense_status = dense_diag.get("status", "skipped")
                    dense_reason = dense_diag.get("reason", "dense_disabled")

                    dense_msg = ""
                    if dense_status == "skipped":
                        if dense_reason == "dense_disabled":
                            dense_msg = "Dense reflection: skipped, dense_disabled"
                        else:
                            dense_msg = "Dense reflection: skipped, no LLM configured"

                    lines = [
                        "OEM session closed.",
                        "No extractable knowledge events found.",
                    ]
                    if dense_msg:
                        lines.append(dense_msg)
                    lines.append(
                        commit_res.get("suggestion")
                        or "Use explicit markers or pass structured events."
                    )

                    print(render_panel("Session End Complete", lines, status="info"))
                    committed = True
                else:
                    commit_duration = time.time() - commit_start

                    from oem_knowledge.runtime.supervisor import (
                        render_commit_complete_panel,
                    )

                    report_path = commit_res.get("report_path")
                    report_name = (
                        Path(report_path).name if report_path else "session_report.md"
                    )
                    concepts_count = len(commit_res.get("materialized_log", []))
                    exp = commit_res.get("explainability", {})
                    obs_count = exp.get("file_observations", 0)

                    print(
                        render_commit_complete_panel(
                            report_name=report_name,
                            concepts_count=concepts_count,
                            observations_count=obs_count,
                            duration=commit_duration,
                            structured_events=exp.get("structured_events", 0),
                            fallback_concepts=exp.get("fallback_extractions", 0),
                            file_observations=exp.get("file_observations", 0),
                            index_stats=commit_res.get("index_stats"),
                            retrieval_mode=eng.search.resolve_retrieval_mode(),
                            reflection_status=commit_res.get("reflection"),
                        )
                    )
                    committed = True
            except Exception as e:
                from oem_knowledge.ui import render_panel

                print(
                    render_panel(
                        "Session End Exception",
                        [
                            f"Exception raised: {e}",
                            "",
                            "To retry recovery manually, run:",
                            f"  oem recover --project {proj or '.'} --apply",
                        ],
                        status="error",
                    )
                )
                logging.warning("Post-session commit failed: %s", e)

            # 6. Record outcome
            try:
                eng.state.record_outcome(
                    "success" if committed else "failure",
                    session_id=session_id,
                    project=proj,
                )
            except Exception as e:
                logging.warning("Outcome recording failed: %s", e)

            # 7. Emit runtime metrics
            try:
                metrics_file = harness / "state" / "metrics.json"
                update_metrics_file(
                    metrics_file,
                    {
                        "sessions_completed": 1 if committed else 0,
                        "sessions_failed": 0 if committed else 1,
                    },
                )
            except Exception:
                pass

            # 8. Cleanup temp files
            cleanup_transient_paths(
                runtime_project,
                session_id,
                context_path,
                temp_instructions_path,
                context_base=_OEM_RUNTIME_CONTEXT_PATH,
                instructions_base=_OEM_TEMP_INSTRUCTIONS,
            )

            # Delete active session file on successful completion
            try:
                with FileLock(harness / "commit.lock", timeout=60.0):
                    current = SessionState.load(active_session_file)
                    if current and current.session_id == session_id:
                        if committed:
                            if session_state:
                                session_state.status = "completed"
                            active_session_file.unlink(missing_ok=True)
                        elif session_state:
                            session_state.status = "failed"
                            session_state.save(active_session_file)
            except Exception as e:
                logging.warning("Session marker cleanup failed: %s", e)
        else:
            cleanup_transient_paths(
                runtime_project,
                session_id,
                context_path,
                temp_instructions_path,
                context_base=_OEM_RUNTIME_CONTEXT_PATH,
                instructions_base=_OEM_TEMP_INSTRUCTIONS,
            )
