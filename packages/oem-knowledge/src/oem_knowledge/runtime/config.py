from __future__ import annotations
import os
import hashlib
from pathlib import Path


def _find_repo_root() -> Path:
    curr = Path(__file__).resolve().parent
    for _ in range(10):
        if (curr / "plugins" / "openempiric.ts").exists() or (curr / ".git").exists():
            return curr
        if curr.parent == curr:
            break
        curr = curr.parent
    # fallback
    return Path(__file__).resolve().parent.parent.parent.parent.parent.parent


_REPO_ROOT = _find_repo_root()


_OPENCODE_PLUGINS_DIR = Path(
    os.environ.get(
        "OPENCODE_PLUGINS_DIR",
        Path.home() / ".config" / "opencode" / "plugins",
    )
)

_OEM_RUNTIME_CONTEXT_PATH = Path(
    os.environ.get(
        "OEM_RUNTIME_CONTEXT_PATH",
        _OPENCODE_PLUGINS_DIR / ".oem_runtime_context.json",
    )
)

_OEM_TEMP_INSTRUCTIONS = Path(
    os.environ.get(
        "OEM_TEMP_INSTRUCTIONS",
        _OPENCODE_PLUGINS_DIR / ".openempiric_temp_instructions.md",
    )
)


def derive_transient_paths(
    project: str | Path | None,
    session_id: str | None,
    *,
    context_base: Path | None = None,
    instructions_base: Path | None = None,
) -> tuple[Path, Path]:
    """Return session-isolated transient paths, or legacy paths if unscoped."""
    context_base = Path(context_base or _OEM_RUNTIME_CONTEXT_PATH)
    instructions_base = Path(instructions_base or _OEM_TEMP_INSTRUCTIONS)
    normalized_session_id = (
        session_id.strip() if isinstance(session_id, str) else session_id
    )
    if project is None or not normalized_session_id:
        return context_base, instructions_base
    canonical = Path(project).expanduser().resolve(strict=False)
    key = hashlib.sha256(
        f"{canonical}\0{normalized_session_id}".encode("utf-8")
    ).hexdigest()[:24]

    def keyed(base: Path) -> Path:
        return base.with_name(f"{base.stem}.{key}{base.suffix}")

    return keyed(context_base), keyed(instructions_base)


def cleanup_transient_paths(
    project: str | Path | None,
    session_id: str | None,
    context_path: str | Path | None,
    temp_instructions: str | Path | None,
    *,
    context_base: Path | None = None,
    instructions_base: Path | None = None,
) -> list[str]:
    """Delete only recognized transient paths."""
    context_base = Path(context_base or _OEM_RUNTIME_CONTEXT_PATH)
    instructions_base = Path(instructions_base or _OEM_TEMP_INSTRUCTIONS)
    derived = derive_transient_paths(
        project,
        session_id,
        context_base=context_base,
        instructions_base=instructions_base,
    )
    allowed = {
        p.resolve(strict=False) for p in (context_base, instructions_base, *derived)
    }
    if project is not None:
        root = Path(project).expanduser().resolve(strict=False) / ".oem" / "state"
        allowed.update(
            {
                (root / "oem_runtime_context.json").resolve(strict=False),
                (root / "oem_temp_instructions.md").resolve(strict=False),
            }
        )
    known_project_paths = ()
    if project is not None:
        known_project_paths = (
            root / "oem_runtime_context.json",
            root / "oem_temp_instructions.md",
        )
    removed: list[str] = []
    for candidate in (context_path, temp_instructions, *known_project_paths):
        if candidate is None:
            continue
        path = Path(candidate).expanduser().resolve(strict=False)
        if path in allowed and path.exists():
            try:
                path.unlink()
                removed.append(str(path))
            except OSError:
                pass
    return removed
