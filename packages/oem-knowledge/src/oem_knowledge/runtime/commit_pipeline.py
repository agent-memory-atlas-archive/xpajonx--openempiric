"""Commit pipeline with write-ahead intent logging for session-end operations.

Provides crash recovery: if a commit fails mid-pipeline, the intent log
records which phase was in progress so the next session can resume or rollback.
"""

import json
import os
import time
from pathlib import Path
from typing import Any
from contextlib import nullcontext
from oem_knowledge.fs import FileLock


def _contains_symlink_component(path: Path) -> bool:
    """Return whether a lexical path, or one of its parents, is a symlink."""
    try:
        lexical = Path(path).expanduser()
        if not lexical.is_absolute():
            lexical = Path.cwd() / lexical
        current = lexical
        while True:
            if current.is_symlink():
                return True
            parent = current.parent
            if parent == current:
                return False
            current = parent
    except OSError:
        return True


def _sha256_bytes(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


def prefix_checksum(file_path: Path, offset: int) -> str | None:
    """SHA-256 of the first `offset` bytes of a file, or None when unreadable."""
    try:
        with open(file_path, "rb") as f:
            return _sha256_bytes(f.read(offset))
    except OSError:
        return None


class CommitRollbackError(Exception):
    """Raised when a pipeline phase fails, triggering rollback."""

    def __init__(self, phase: str, original_error: Exception):
        self.phase = phase
        self.original_error = original_error
        super().__init__(f"Pipeline phase '{phase}' failed: {original_error}")


class StagingArea:
    """Manages staged writes with atomic commit and rollback.

    For append-only files like events.jsonl, this tracks byte offsets
    rather than using atomic renames.
    """

    def __init__(self, staging_dir: Path):
        self.staging_dir = staging_dir
        self.staging_dir.mkdir(parents=True, exist_ok=True)
        self._phase_results: dict[str, Any] = {}
        self._byte_offsets: dict[str, int] = {}

    def commit_phase(self, phase: str, result: Any) -> None:
        self._phase_results[phase] = result

    def record_byte_offset(self, phase: str, file_path: Path) -> None:
        """Record current byte length of an append-only file before writing."""
        if file_path.exists():
            self._byte_offsets[phase] = file_path.stat().st_size
        else:
            self._byte_offsets[phase] = 0

    def get_byte_offset(self, phase: str) -> int | None:
        return self._byte_offsets.get(phase)

    def rollback_to(self, failed_phase: str) -> None:
        """Remove staged results for the failed phase and any subsequent phases.

        For append-only files, the caller must manually truncate to recorded offsets.
        """
        phases_order = [
            "reflect",
            "validate",
            "append_events",
            "write_report",
            "materialize",
            "index",
            "cleanup",
            "dream",
        ]
        if failed_phase not in phases_order:
            return
        idx = phases_order.index(failed_phase)
        for phase in phases_order[idx:]:
            self._phase_results.pop(phase, None)

    def get_results(self) -> dict[str, Any]:
        return dict(self._phase_results)


class CommitIntentLog:
    """Write-ahead log recording which pipeline phase is currently active.

    Survives crashes: on next pipeline start, any uncompleted intent
    can be detected and the pipeline resumed or rolled back.
    """

    def __init__(self, intent_path: Path):
        self.intent_path = intent_path

    def write_intent(self, phase: str, **extra: Any) -> None:
        self.intent_path.parent.mkdir(parents=True, exist_ok=True)
        existing = self.read_intent() or {}
        intent = {
            "intent_id": existing.get("intent_id"),
            "phase": phase,
            "timestamp": time.time(),
            **extra,
        }
        if not intent["intent_id"]:
            import uuid

            intent["intent_id"] = uuid.uuid4().hex[:12]
        import uuid

        tmp_path = self.intent_path.with_name(f"intent.{uuid.uuid4().hex}.tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(intent, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, self.intent_path)

    def read_intent(self) -> dict | None:
        if not self.intent_path.exists():
            return None
        try:
            with open(self.intent_path, "r") as f:
                value = json.load(f)
                return value if isinstance(value, dict) else None
        except (json.JSONDecodeError, OSError):
            return None

    def clear_intent(self) -> None:
        if self.intent_path.exists():
            self.intent_path.unlink()

    def quarantine(self, reason: str) -> Path | None:
        """Rename the intent file to a quarantine name; returns the new path."""
        if not self.intent_path.exists():
            return None
        ts = time.strftime("%Y%m%d-%H%M%S")
        quarantine_path = self.intent_path.with_name(f"intent.quarantine-{ts}.json")
        try:
            os.replace(self.intent_path, quarantine_path)
            return quarantine_path
        except OSError:
            return None

    def has_uncompleted_intent(self) -> bool:
        intent = self.read_intent()
        if intent is None:
            return False
        return intent.get("phase") != "complete"


class CommitPipeline:
    """Orchestrates session-end commit as a sequence of phases with crash recovery.

    Usage:
        pipeline = CommitPipeline(oem_dir)

        # Check for crash recovery
        if pipeline.intent_log.has_uncompleted_intent():
            pipeline.recover_from_crash(events_path)

        # Run phases
        pipeline.run_phase("append_events", staging, events_path)
        pipeline.run_phase("index", staging)
        # ... etc
    """

    phases = [
        "reflect",
        "validate",
        "append_events",
        "write_report",
        "materialize",
        "index",
        "cleanup",
        "dream",
    ]

    def __init__(self, oem_dir: Path):
        self.oem_dir = oem_dir
        self.staging_dir = oem_dir / ".staging"
        self.intent_log = CommitIntentLog(self.staging_dir / "intent.json")
        self.staging = StagingArea(self.staging_dir)
        self.timings: dict[str, float] = {}

    def start_phase(self, phase: str) -> None:
        """Record intent before executing a phase."""
        if phase not in self.phases:
            raise ValueError(f"Unknown phase: {phase}")
        self.intent_log.write_intent(phase)

    def complete_phase(self, phase: str, result: Any = None) -> None:
        """Mark a phase as complete and record its result."""
        self.staging.commit_phase(phase, result)

    def record_appended_bytes(self, events_path: Path) -> None:
        """Record byte offset before appending to events.jsonl."""
        self.staging.record_byte_offset("append_events", events_path)

    def rollback_events(self, events_path: Path, offset: int | None = None) -> None:
        """Truncate events.jsonl to pre-append byte offset on failure."""
        if offset is None:
            offset = self.staging.get_byte_offset("append_events")
        if offset is not None and events_path.exists():
            with open(events_path, "r+b") as f:
                f.truncate(offset)

    def complete_pipeline(self) -> None:
        """Mark the entire pipeline as complete."""
        self.intent_log.write_intent("complete")
        self.intent_log.clear_intent()

    def append_mixed_events(
        self,
        *,
        project_path: Path,
        user_path: Path,
        session_id: str,
        prepare_project,
        append_project,
        prepare_user,
        append_user,
        commit_lock_held=False,
    ) -> None:
        """Atomically append two independently locked event streams."""
        project_input = Path(project_path).expanduser()
        user_input = Path(user_path).expanduser()
        if _contains_symlink_component(project_input) or _contains_symlink_component(
            user_input
        ):
            raise ValueError("mixed event targets must not contain symlink components")
        project_path = project_input.resolve(strict=False)
        user_path = user_input.resolve(strict=False)
        if project_path == user_path or any(
            path.exists() and not path.is_file() for path in (project_path, user_path)
        ):
            raise ValueError("mixed event targets must be distinct files")
        commit = (
            nullcontext()
            if commit_lock_held
            else FileLock(self.oem_dir / "commit.lock")
        )
        project_lock = FileLock(project_path.with_suffix(".lock"))
        user_lock = FileLock(user_path.with_suffix(".lock"))
        with commit:
            project_path.parent.mkdir(parents=True, exist_ok=True)
            user_path.parent.mkdir(parents=True, exist_ok=True)
            with project_lock:
                with user_lock:
                    if _contains_symlink_component(
                        project_input
                    ) or _contains_symlink_component(user_input):
                        raise ValueError(
                            "mixed event targets must not contain symlink components"
                        )
                    project_before = (
                        project_path.stat().st_size if project_path.exists() else 0
                    )
                    user_before = user_path.stat().st_size if user_path.exists() else 0
                    project_exists_before = project_path.exists()
                    user_exists_before = user_path.exists()
                    project_prefix = (
                        prefix_checksum(project_path, project_before)
                        if project_path.exists()
                        else _sha256_bytes(b"")
                    )
                    user_prefix = (
                        prefix_checksum(user_path, user_before)
                        if user_path.exists()
                        else _sha256_bytes(b"")
                    )
                    project_payload = prepare_project()
                    user_payload = prepare_user()
                    intent = {
                        "transaction_type": "mixed_scope_append",
                        "schema_version": 1,
                        "commit_state": "prepared",
                        "session_id": str(session_id),
                        "project_path": str(project_path),
                        "user_path": str(user_path),
                        "project": {
                            "exists_before": project_exists_before,
                            "offset": project_before,
                            "prefix_checksum": project_prefix,
                            "expected_bytes": len(project_payload),
                            "suffix_checksum": _sha256_bytes(project_payload),
                        },
                        "user": {
                            "exists_before": user_exists_before,
                            "offset": user_before,
                            "prefix_checksum": user_prefix,
                            "expected_bytes": len(user_payload),
                            "suffix_checksum": _sha256_bytes(user_payload),
                        },
                    }
                    self.intent_log.write_intent("append_events", **intent)
                    try:
                        append_project()
                        append_user()
                        for path, before, payload in (
                            (project_path, project_before, project_payload),
                            (user_path, user_before, user_payload),
                        ):
                            data = path.read_bytes() if path.exists() else b""
                            if len(data) != before + len(payload) or _sha256_bytes(
                                data[before:]
                            ) != _sha256_bytes(payload):
                                raise OSError("mixed append verification failed")
                        self.intent_log.write_intent(
                            "append_events", **{**intent, "commit_state": "committed"}
                        )
                    except Exception:
                        errors = []
                        for path, before, checksum, exists_before in (
                            (
                                project_path,
                                project_before,
                                project_prefix,
                                project_exists_before,
                            ),
                            (user_path, user_before, user_prefix, user_exists_before),
                        ):
                            try:
                                # A target that was absent before the append is
                                # a valid unchanged state when it is still
                                # absent.  In particular, append_user may fail
                                # before opening/creating its target.
                                if (
                                    not exists_before
                                    and before == 0
                                    and not path.exists()
                                ):
                                    continue
                                if not exists_before and before == 0:
                                    if not path.is_file():
                                        raise OSError(
                                            "rollback target is not a regular file"
                                        )
                                    path.unlink()
                                    continue
                                if not path.is_file():
                                    raise OSError(
                                        "rollback target is not a regular file"
                                    )
                                if prefix_checksum(path, before) != checksum:
                                    raise OSError("rollback prefix mismatch")
                                with open(path, "r+b") as stream:
                                    stream.truncate(before)
                            except Exception as error:
                                errors.append(str(error))
                        if errors:
                            self.intent_log.write_intent(
                                "append_events",
                                **{
                                    **intent,
                                    "commit_state": "rollback_required",
                                    "rollback_errors": errors,
                                },
                            )
                        else:
                            self.intent_log.clear_intent()
                        raise

    def recover_from_crash(
        self,
        events_path: Path | None = None,
        user_path: Path | None = None,
        *,
        _locked=False,
    ) -> dict:
        """Check for an uncompleted intent and attempt bounded recovery.

        Rules:
        - No intent file -> noop.
        - Malformed intent file -> quarantined (malformed_intent).
        - phase 'complete' -> cleared (cleared_stale).
        - phase 'append_events': compare events file size against the recorded
          byte offset plus expected_bytes. Size == offset -> no_partial_write.
          Size == offset + expected_bytes -> events_committed (keep events).
          Any other size: verify the prefix checksum; match -> roll back by
          truncation; mismatch -> quarantine events + intent.
        - phase 'failed' -> quarantined (failed_intent).
        - other phases -> cleared (cleared_intent_will_retry).

        Returns {"recovered": bool, "action": str, "last_phase": str, "quarantine_path": str | None, "warning": str | None}.
        """
        if not _locked:
            with FileLock(self.oem_dir / "commit.lock"):
                return self.recover_from_crash(events_path, user_path, _locked=True)
        intent = self.intent_log.read_intent()
        if intent is None:
            if self.intent_log.intent_path.exists():
                qpath = self.intent_log.quarantine("malformed_intent")
                return {
                    "recovered": False,
                    "action": "quarantined_malformed_intent",
                    "last_phase": "unknown",
                    "quarantine_path": str(qpath) if qpath else None,
                    "warning": "Malformed commit intent quarantined.",
                }
            return {
                "recovered": False,
                "action": "no_intent",
                "last_phase": "",
                "quarantine_path": None,
                "warning": None,
            }

        phase = intent.get("phase", "unknown")
        if intent.get("transaction_type") == "mixed_scope_append":
            derive_project = events_path is None
            derive_user = user_path is None
            if events_path is None and isinstance(intent.get("project_path"), str):
                events_path = Path(intent["project_path"])
            if user_path is None and isinstance(intent.get("user_path"), str):
                user_path = Path(intent["user_path"])
            if derive_project or derive_user:
                project_expected = (self.oem_dir / "events.jsonl").resolve(strict=False)
                user_root = (
                    (Path.home() / ".config" / "openempiric" / "users")
                    .expanduser()
                    .resolve(strict=False)
                )

                def valid_derived(path, kind):
                    if not isinstance(path, Path):
                        return False
                    if _contains_symlink_component(path):
                        return False
                    candidate = path.expanduser().resolve(strict=False)
                    if kind == "project":
                        return candidate == project_expected
                    try:
                        relative = candidate.relative_to(user_root)
                    except ValueError:
                        return False
                    parts = relative.parts
                    return (
                        len(parts) == 2
                        and len(parts[0]) == 64
                        and all(char in "0123456789abcdef" for char in parts[0])
                        and parts[1] == "events.jsonl"
                    )

                if (derive_project and not valid_derived(events_path, "project")) or (
                    derive_user and not valid_derived(user_path, "user")
                ):
                    qpath = self.intent_log.quarantine("mixed_path_mismatch")
                    return {
                        "recovered": False,
                        "action": "quarantined_path_mismatch",
                        "last_phase": intent.get("phase", "unknown"),
                        "quarantine_path": str(qpath) if qpath else None,
                        "warning": "Derived mixed intent path is outside its allowed root.",
                    }
            return self._recover_mixed(intent, events_path, user_path)
        if phase == "complete":
            self.intent_log.clear_intent()
            return {
                "recovered": True,
                "action": "cleared_stale",
                "last_phase": "complete",
                "quarantine_path": None,
                "warning": None,
            }

        if phase == "append_events" and events_path is not None:
            with FileLock(
                Path(events_path)
                .expanduser()
                .resolve(strict=False)
                .with_suffix(".lock")
            ):
                return self._recover_legacy_append(intent, events_path, phase)

        if phase == "failed":
            qpath = self.intent_log.quarantine("failed_intent")
            return {
                "recovered": False,
                "action": "quarantined_failed_intent",
                "last_phase": intent.get("last_phase", "unknown"),
                "quarantine_path": str(qpath) if qpath else None,
                "warning": "Failed commit intent quarantined.",
            }

        self.intent_log.clear_intent()
        return {
            "recovered": False,
            "action": "cleared_intent_will_retry",
            "last_phase": phase,
            "quarantine_path": None,
            "warning": None,
        }

    def _recover_legacy_append(self, intent, events_path, phase):
        offset = intent.get("byte_offset")
        expected = intent.get("expected_bytes")
        if offset is None:
            offset = self.staging.get_byte_offset("append_events")
        try:
            actual_size = events_path.stat().st_size if events_path.exists() else 0
        except OSError:
            actual_size = 0
        if (
            offset is not None
            and actual_size == offset
            and expected is not None
            and expected == 0
        ):
            self.intent_log.clear_intent()
            return {
                "recovered": True,
                "action": "no_partial_write",
                "last_phase": "append_events",
                "quarantine_path": None,
                "warning": None,
            }
        if (
            offset is not None
            and expected is not None
            and actual_size == offset + expected
        ):
            recorded = intent.get("prefix_checksum")
            actual = (
                prefix_checksum(events_path, offset) if events_path.exists() else None
            )
            if recorded is None or actual == recorded:
                self.intent_log.clear_intent()
                return {
                    "recovered": True,
                    "action": "events_committed",
                    "last_phase": "append_events",
                    "quarantine_path": None,
                    "warning": None,
                }
            qpath = self.intent_log.quarantine("checksum_mismatch")
            return {
                "recovered": False,
                "action": "quarantined_checksum_mismatch",
                "last_phase": "append_events",
                "quarantine_path": str(qpath) if qpath else None,
                "warning": "Append prefix checksum mismatch; events and intent quarantined for manual review.",
            }
        if offset is not None:
            recorded = intent.get("prefix_checksum")
            actual = (
                prefix_checksum(events_path, offset) if events_path.exists() else None
            )
            if recorded is None or actual == recorded:
                self.rollback_events(events_path, offset)
                self.intent_log.clear_intent()
                return {
                    "recovered": True,
                    "action": "rolled_back_events",
                    "last_phase": "append_events",
                    "quarantine_path": None,
                    "warning": None,
                }
            qpath = self.intent_log.quarantine("checksum_mismatch")
            return {
                "recovered": False,
                "action": "quarantined_checksum_mismatch",
                "last_phase": "append_events",
                "quarantine_path": str(qpath) if qpath else None,
                "warning": "Append prefix checksum mismatch; events and intent quarantined for manual review.",
            }
        self.intent_log.clear_intent()
        return {
            "recovered": True,
            "action": "cleared_intent_will_retry",
            "last_phase": phase,
            "quarantine_path": None,
            "warning": None,
        }

    def _recover_mixed(self, intent, events_path, user_path):
        """Recover a mixed append, retaining the WAL when inspection fails."""
        try:
            return self._recover_mixed_impl(intent, events_path, user_path)
        except (OSError, TimeoutError) as error:
            return {
                "recovered": False,
                "action": "recovery_error",
                "last_phase": intent.get("phase", "unknown"),
                "quarantine_path": None,
                "warning": f"Mixed recovery target inspection failed: {error}",
            }
        except Exception as error:
            # File implementations can raise non-OSError exceptions while being
            # inspected. Do not mutate recovery state when that happens.
            return {
                "recovered": False,
                "action": "recovery_error",
                "last_phase": intent.get("phase", "unknown"),
                "quarantine_path": None,
                "warning": f"Mixed recovery target inspection failed: {error}",
            }

    def _recover_mixed_impl(self, intent, events_path, user_path):
        def quarantine(action, warning, reason):
            q = self.intent_log.quarantine("mixed_validation")
            return {
                "recovered": False,
                "action": action,
                "last_phase": intent.get("phase", "unknown"),
                "quarantine_path": str(q) if q else None,
                "warning": warning,
            }

        if (
            intent.get("schema_version") != 1
            or events_path is None
            or user_path is None
        ):
            return quarantine(
                "quarantined_path_mismatch",
                "Mixed intent targets were not explicitly validated.",
                "mixed_validation",
            )
        stored_project, stored_user = (
            intent.get("project_path"),
            intent.get("user_path"),
        )
        if not isinstance(stored_project, str) or not isinstance(stored_user, str):
            return quarantine(
                "quarantined_path_mismatch",
                "Mixed intent paths are invalid.",
                "mixed_path_mismatch",
            )
        stored_project_path = Path(stored_project).expanduser()
        stored_user_path = Path(stored_user).expanduser()
        caller_project_path = Path(events_path).expanduser()
        caller_user_path = Path(user_path).expanduser()
        if any(
            _contains_symlink_component(path)
            for path in (
                stored_project_path,
                stored_user_path,
                caller_project_path,
                caller_user_path,
            )
        ):
            return quarantine(
                "quarantined_path_mismatch",
                "Mixed intent path contains a symlink component.",
                "mixed_path_mismatch",
            )
        project = stored_project_path.resolve(strict=False)
        user = stored_user_path.resolve(strict=False)
        if (
            project == user
            or project != caller_project_path.resolve(strict=False)
            or user != caller_user_path.resolve(strict=False)
        ):
            return quarantine(
                "quarantined_path_mismatch",
                "Mixed intent path mismatch.",
                "mixed_path_mismatch",
            )
        if (project.exists() and not project.is_file()) or (
            user.exists() and not user.is_file()
        ):
            return quarantine(
                "quarantined_path_mismatch",
                "Mixed intent target is not a regular file.",
                "mixed_target_invalid",
            )
        pmeta, umeta = intent.get("project"), intent.get("user")

        def valid_meta(meta):
            return (
                isinstance(meta, dict)
                and isinstance(meta.get("offset"), int)
                and not isinstance(meta.get("offset"), bool)
                and meta["offset"] >= 0
                and isinstance(meta.get("expected_bytes"), int)
                and not isinstance(meta.get("expected_bytes"), bool)
                and meta["expected_bytes"] >= 0
                and isinstance(meta.get("prefix_checksum"), str)
                and isinstance(meta.get("suffix_checksum"), str)
                and (
                    "exists_before" not in meta
                    or isinstance(meta.get("exists_before"), bool)
                )
            )

        if (
            not valid_meta(pmeta)
            or not valid_meta(umeta)
            or intent.get("commit_state")
            not in {"prepared", "rollback_required", "committed"}
        ):
            return quarantine(
                "quarantined_mixed_intent",
                "Mixed intent metadata is invalid.",
                "mixed_metadata",
            )

        def recovery_error(message):
            return {
                "recovered": False,
                "action": "recovery_error",
                "last_phase": intent.get("phase", "unknown"),
                "quarantine_path": None,
                "warning": message,
            }

        try:
            with FileLock(project.with_suffix(".lock")):
                with FileLock(user.with_suffix(".lock")):
                    if any(
                        _contains_symlink_component(path)
                        for path in (
                            stored_project_path,
                            stored_user_path,
                            caller_project_path,
                            caller_user_path,
                        )
                    ):
                        return quarantine(
                            "quarantined_path_mismatch",
                            "Mixed intent path contains a symlink component.",
                            "mixed_path_mismatch",
                        )

                    def state(path, meta):
                        before = int(meta["offset"])
                        was_present = path.exists()
                        if not was_present:
                            if (
                                exists_before(meta)
                                and before == 0
                                and meta.get("prefix_checksum") == _sha256_bytes(b"")
                            ):
                                return "missing_empty"
                            if not exists_before(meta) and before == 0:
                                return "unchanged"
                            return "ambiguous"
                        data = path.read_bytes() if path.exists() else b""
                        if len(data) < before or _sha256_bytes(
                            data[:before]
                        ) != meta.get("prefix_checksum"):
                            return "ambiguous"
                        suffix = data[before:]
                        if len(suffix) == 0:
                            if int(meta["expected_bytes"]) == 0:
                                return "exact"
                            return "unchanged"
                        if len(suffix) == int(meta["expected_bytes"]) and _sha256_bytes(
                            suffix
                        ) == meta.get("suffix_checksum"):
                            return "exact"
                        return "ambiguous"

                    def exists_before(meta):
                        return meta.get("exists_before", int(meta["offset"]) != 0)

                    ps, us = state(project, pmeta), state(user, umeta)
                    if "ambiguous" in (ps, us):
                        q = self.intent_log.quarantine("mixed_checksum_mismatch")
                        return {
                            "recovered": False,
                            "action": "quarantined_checksum_mismatch",
                            "last_phase": intent.get("phase", "unknown"),
                            "quarantine_path": str(q) if q else None,
                            "warning": "Mixed append checksum mismatch; files preserved.",
                        }

                    commit_state = intent["commit_state"]
                    if ps == us == "exact":
                        action = "events_committed"
                    elif ps == us == "unchanged":
                        action = "no_partial_write"
                    elif {ps, us} <= {"exact", "unchanged", "missing_empty"}:
                        if commit_state == "committed":
                            q = self.intent_log.quarantine("mixed_state")
                            return {
                                "recovered": False,
                                "action": "quarantined_mixed_intent",
                                "last_phase": intent.get("phase", "unknown"),
                                "quarantine_path": str(q) if q else None,
                                "warning": "Committed mixed append is incomplete; files preserved.",
                            }

                        rollback_errors = []
                        for path, meta in ((project, pmeta), (user, umeta)):
                            try:
                                if (
                                    not exists_before(meta)
                                    and int(meta["offset"]) == 0
                                    and not path.exists()
                                ):
                                    continue
                                if (
                                    not path.exists()
                                    and exists_before(meta)
                                    and int(meta["offset"]) == 0
                                ):
                                    path.parent.mkdir(parents=True, exist_ok=True)
                                    path.touch()
                                    continue
                                if not path.is_file():
                                    raise OSError(
                                        "rollback target is not a regular file"
                                    )
                                if not exists_before(meta) and int(meta["offset"]) == 0:
                                    path.unlink()
                                else:
                                    with open(path, "r+b") as stream:
                                        stream.truncate(int(meta["offset"]))
                            except (OSError, TimeoutError) as exc:
                                rollback_errors.append(f"{path}: {exc}")

                        if rollback_errors:
                            return recovery_error(
                                "Mixed append rollback failed; intent retained: "
                                + "; ".join(rollback_errors)
                            )
                        action = "rolled_back_events"
                    else:
                        q = self.intent_log.quarantine("mixed_state")
                        return {
                            "recovered": False,
                            "action": "quarantined_mixed_intent",
                            "last_phase": intent.get("phase", "unknown"),
                            "quarantine_path": str(q) if q else None,
                            "warning": "Mixed append state is ambiguous.",
                        }

                    self.intent_log.clear_intent()
                    return {
                        "recovered": True,
                        "action": action,
                        "last_phase": intent.get("phase", "unknown"),
                        "quarantine_path": None,
                        "warning": None,
                    }
        except (OSError, TimeoutError) as exc:
            return recovery_error(
                "Mixed target inspection/lock failed; files and intent preserved: "
                + str(exc)
            )
        except Exception as exc:
            return recovery_error(
                "Mixed recovery failed safely; files and intent preserved: " + str(exc)
            )

    def get_phase_timings(self) -> dict[str, float]:
        return dict(self.timings)
