from __future__ import annotations

import json
import os
import time
from pathlib import Path

from oem_knowledge.fs import FileLock

_DEFAULT_METRICS = {
    "retrieval": {
        "search_count": 0,
        "search_latency_total": 0.0,
        "search_latency_min": None,
        "search_latency_max": None,
        "last_search_latency": None,
        "last_search_at": None,
        "cache_hits": 0,
        "cache_misses": 0,
        "concepts_retrieved": 0,
        "results_returned": 0,
        "fallback_searches": 0,
        "search_errors": 0,
    },
    "context": {
        "context_count": 0,
        "context_latency_total": 0.0,
        "context_latency_min": None,
        "context_latency_max": None,
        "last_context_latency": None,
        "last_context_at": None,
    },
    "knowledge_usage": {
        "concepts_injected": 0,
        "concepts_referenced": 0,
        "concepts_ignored": 0,
        "agent_decisions_aligned": 0,
        "last_report_at": None,
    },
    "reflection": {
        "structured_events": 0,
        "fallback_extractions": 0,
        "empty_reflections": 0,
        "file_observations": 0,
        "noise_events_filtered": 0,
        "telemetry_events_skipped": 0,
    },
    "runtime": {
        "sessions_started": 0,
        "sessions_completed": 0,
        "sessions_failed": 0,
        "sessions_recovered": 0,
        "reflections": 0,
        "materializations": 0,
    },
}
_UPDATE_SECTIONS = {
    "search_count": "retrieval",
    "search_latency": "retrieval",
    "results_returned": "retrieval",
    "concepts_retrieved": "retrieval",
    "fallback_searches": "retrieval",
    "search_errors": "retrieval",
    "context_count": "context",
    "context_latency": "context",
    "concepts_injected": "knowledge_usage",
    "concepts_referenced": "knowledge_usage",
    "concepts_ignored": "knowledge_usage",
    "agent_decisions_aligned": "knowledge_usage",
    "structured_events": "reflection",
    "fallback_extractions": "reflection",
    "empty_reflections": "reflection",
    "file_observations": "reflection",
    "noise_events_filtered": "reflection",
    "telemetry_events_skipped": "reflection",
    "sessions_started": "runtime",
    "sessions_completed": "runtime",
    "sessions_failed": "runtime",
    "sessions_recovered": "runtime",
    "reflections": "runtime",
    "materializations": "runtime",
}
_LATENCY_KEYS = {"search_latency", "context_latency"}
_USAGE_KEYS = {
    "concepts_injected",
    "concepts_referenced",
    "concepts_ignored",
    "agent_decisions_aligned",
}


def _new_metrics() -> dict:
    return {section: values.copy() for section, values in _DEFAULT_METRICS.items()}


def _merge_existing(data: dict, existing: object) -> None:
    if not isinstance(existing, dict):
        return
    for section, values in existing.items():
        if isinstance(data.get(section), dict) and isinstance(values, dict):
            data[section].update(values)
        elif section not in data:
            data[section] = values


def _apply_updates(data: dict, updates: dict, now_str: str) -> None:
    for key, raw_value in updates.items():
        section = _UPDATE_SECTIONS.get(key)
        if section is None or raw_value is None:
            continue
        target = data.setdefault(section, {})
        if key in _LATENCY_KEYS:
            try:
                value = float(raw_value)
            except (TypeError, ValueError):
                continue
            prefix = "search" if key == "search_latency" else "context"
            total_key = f"{prefix}_latency_total"
            min_key = f"{prefix}_latency_min"
            max_key = f"{prefix}_latency_max"
            target[total_key] = float(target.get(total_key, 0.0)) + value
            previous_min = target.get(min_key)
            previous_max = target.get(max_key)
            target[min_key] = (
                value if previous_min is None else min(float(previous_min), value)
            )
            target[max_key] = (
                value if previous_max is None else max(float(previous_max), value)
            )
            target[f"last_{prefix}_latency"] = value
            target[f"last_{prefix}_at"] = now_str
            continue
        try:
            value = int(raw_value)
        except (TypeError, ValueError):
            continue
        target[key] = int(target.get(key, 0)) + value
    if _USAGE_KEYS.intersection(updates):
        data["knowledge_usage"]["last_report_at"] = now_str


def update_metrics_file(metrics_file: Path, updates: dict):
    metrics_file = Path(metrics_file)
    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    lock_path = metrics_file.with_suffix(metrics_file.suffix + ".lock")
    with FileLock(lock_path, timeout=60.0):
        data = _new_metrics()
        if metrics_file.exists():
            try:
                _merge_existing(
                    data, json.loads(metrics_file.read_text(encoding="utf-8"))
                )
            except (OSError, TypeError, ValueError, json.JSONDecodeError):
                pass
        now_str = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _apply_updates(data, updates, now_str)
        temp_path = metrics_file.with_name(
            f".{metrics_file.name}.{os.getpid()}.{time.time_ns()}.tmp"
        )
        try:
            temp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
            temp_path.replace(metrics_file)
        finally:
            if temp_path.exists():
                try:
                    temp_path.unlink()
                except OSError:
                    pass


def report_usage(
    concepts_used: list[str],
    concepts_ignored: list[str] | None = None,
    decisions: list[str] | None = None,
    project: str | None = None,
) -> str:
    from oem_knowledge.engine import find_harness_root, OEM_DIR

    p = Path(project or ".").resolve()
    root = find_harness_root(p) or p
    harness = root / OEM_DIR

    # 1. Read last injected concepts from session state
    session_state_path = harness / "state" / "session_state.json"
    injected_concepts = []
    if session_state_path.exists():
        try:
            state_data = json.loads(session_state_path.read_text(encoding="utf-8"))
            injected_concepts = state_data.get("last_injected_concepts", [])
        except Exception:
            pass

    # 2. Auto-derive ignored concepts if not provided
    ignored = concepts_ignored if concepts_ignored is not None else []
    if concepts_ignored is None:
        ignored = [cid for cid in injected_concepts if cid not in concepts_used]

    # 3. Update metrics
    metrics_file = harness / "state" / "metrics.json"
    update_metrics_file(
        metrics_file,
        {
            "concepts_referenced": len(concepts_used),
            "concepts_ignored": len(ignored),
            "agent_decisions_aligned": len(decisions) if decisions else 0,
        },
    )

    # 4. Append to usage_log.jsonl
    log_path = harness / "state" / "usage_log.jsonl"
    log_entry = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "concepts_used": concepts_used,
        "concepts_ignored": ignored,
        "decisions": decisions or [],
        "session_concepts_injected": injected_concepts,
    }
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(log_entry) + "\n")

    # Format output panel
    from oem_knowledge.ui import render_panel

    lines = [
        f"Report Timestamp: {log_entry['timestamp']}",
        f"Concepts Used:    [{', '.join(concepts_used) if concepts_used else 'None'}]",
        f"Concepts Ignored: [{', '.join(ignored) if ignored else 'None'}]",
        f"Decisions Aligned: {len(decisions) if decisions else 0}",
        "",
        "Note: This is experimental telemetry for establishing pipelines.",
        "Roadmap decisions are not made on this reported usage.",
    ]
    return render_panel("Knowledge Usage Report Received", lines, "ok")


def register(mcp: object) -> None:
    from fastmcp import FastMCP

    if not isinstance(mcp, FastMCP):
        return

    @mcp.tool()
    def knowledge_usage_report(
        concepts_used: list[str],
        concepts_ignored: list[str] | None = None,
        decisions: list[str] | None = None,
        project: str = "",
    ) -> str:
        """Report concept usage and decision alignment for the session. (Experimental/Low-Confidence Telemetry)"""
        return report_usage(concepts_used, concepts_ignored, decisions, project or None)
