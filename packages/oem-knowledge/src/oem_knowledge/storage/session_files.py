"""Session files — session state serialization wrapper.

Thin wrapper over SessionState for session I/O.
No protocol defined yet — this is a convenience wrapper.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING

from oem_knowledge.fs import FileLock

if TYPE_CHECKING:
    from oem_knowledge.engine import KnowledgeEngine


class SessionFiles:
    """Thin wrapper for session state persistence."""

    def __init__(self, engine: "KnowledgeEngine"):
        self._engine = engine

    def load_active_session(
        self, project: str | None = None, *, lock: bool = True
    ) -> dict | None:
        """Load the active session state from disk."""
        harness = self._engine._resolve_harness(project)
        active_file = harness / "state" / "active_session.json"
        with FileLock(harness / "commit.lock", timeout=60.0) if lock else nullcontext():
            if not active_file.exists():
                return None
            from oem_knowledge.runtime import SessionState

            try:
                state = SessionState.load(active_file)
                return state.to_dict() if state else None
            except Exception:
                return None

    def unlink_active_session(
        self,
        project: str | None = None,
        *,
        lock: bool = True,
        expected_session_id: str | None = None,
    ):
        """Remove the active session file."""
        harness = self._engine._resolve_harness(project)
        active_file = harness / "state" / "active_session.json"
        with FileLock(harness / "commit.lock", timeout=60.0) if lock else nullcontext():
            if expected_session_id is not None:
                from oem_knowledge.runtime import SessionState

                current_state = SessionState.load(active_file)
                if (
                    current_state is None
                    or current_state.session_id != expected_session_id
                ):
                    return
            if active_file.exists():
                active_file.unlink()
