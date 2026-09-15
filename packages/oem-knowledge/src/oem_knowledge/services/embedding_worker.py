"""Spawn-isolated semantic indexing worker.

Runs KnowledgeEngine indexing in a subprocess so the parent can enforce a
hard wall-clock bound (terminate) — session finalization must never hang.
"""

import inspect
import logging
import os
import time
from multiprocessing.queues import Queue

logger = logging.getLogger(__name__)


def run_isolated_index(
    project_dir: str, budget_s: float = 10.0, _deadline: float | None = None
) -> dict:
    """Run offline, local-only indexing. Returns a picklable result dict."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    try:
        from oem_knowledge.engine import KnowledgeEngine

        deadline = (
            _deadline
            if _deadline is not None
            else time.monotonic() + max(0.0, float(budget_s))
        )
        with KnowledgeEngine(project_dir) as eng:
            remaining = max(0.0, deadline - time.monotonic())
            index_all = eng.search.index_all
            if "_deadline" in inspect.signature(index_all).parameters:
                result = index_all(
                    progress_callback=None,
                    budget_seconds=remaining,
                    _deadline=deadline,
                )
            else:  # compatibility with test doubles and older integrations
                result = index_all(progress_callback=None, budget_seconds=remaining)
            user_res = None
            if time.monotonic() < deadline:
                remaining = max(0.0, deadline - time.monotonic())
                try:
                    index_user_events = eng.search.index_user_events
                    if "_deadline" in inspect.signature(index_user_events).parameters:
                        user_res = index_user_events(
                            budget_seconds=remaining, _deadline=deadline
                        )
                    else:
                        user_res = index_user_events(budget_seconds=remaining)
                except Exception as exc:
                    user_res = {"status": "partial", "reason": str(exc)}
            else:
                user_res = {"status": "partial", "reason": "Indexing budget exceeded"}
            if isinstance(result, dict):
                result["user_events"] = user_res
                if isinstance(user_res, dict) and user_res.get("status") in (
                    "partial",
                    "error",
                ):
                    result["status"] = "partial"
                    user_error = user_res.get("error") or user_res.get(
                        "reason"
                    ) or "Indexing budget exceeded"
                    if result.get("error") != "Indexing budget exceeded":
                        result["error"] = user_error
        if not isinstance(result, dict):
            result = {
                "status": "error",
                "error": f"unexpected result type: {type(result).__name__}",
            }
        return result
    except Exception as exc:  # pragma: no cover - defensive subprocess boundary
        logger.warning("[OEM] isolated index worker failed: %s", exc)
        return {"status": "error", "error": str(exc)}


def _worker_main(
    project_dir: str,
    budget_s: float,
    result_queue: Queue,
    deadline: float | None = None,
) -> None:
    result_queue.put(run_isolated_index(project_dir, budget_s, deadline))
