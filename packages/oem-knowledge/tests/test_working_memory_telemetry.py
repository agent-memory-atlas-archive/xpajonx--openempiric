from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor

from oem_knowledge.engine import KnowledgeEngine
from oem_knowledge.runtime.runner import _record_context_delivery
from oem_knowledge.tools.metrics import report_usage, update_metrics_file


def _engine(tmp_path):
    engine = KnowledgeEngine(project_path=tmp_path)
    engine.init_project(str(tmp_path))
    return engine


def _seed_concept(engine):
    registry = engine.state._load_registry()
    registry["concept_001"] = {
        "concept_id": "concept_001",
        "canonical_name": "database-guidelines",
        "status": "canonical",
        "confidence": 4,
        "evidence_count": 2,
    }
    engine.state._save_registry(registry)


def _candidate():
    return {
        "id": "concept_001#chunk_1",
        "document": "Decision: use PostgreSQL for storage.",
        "metadata": {
            "concept_id": "concept_001",
            "scope": "project",
            "source": ".oem/wiki/concept_001.md",
            "title": "database-guidelines",
        },
        "score": 1.0,
    }


def test_metrics_accumulate_latency_and_preserve_sections(tmp_path):
    metrics_path = tmp_path / "metrics.json"
    metrics_path.write_text(
        json.dumps({"custom": {"keep": True}, "runtime": {"sessions_started": 2}}),
        encoding="utf-8",
    )
    update_metrics_file(
        metrics_path,
        {
            "search_count": 1,
            "results_returned": 2,
            "concepts_retrieved": 1,
            "search_latency": 0.20,
            "context_count": 1,
            "context_latency": 0.10,
            "sessions_started": 1,
        },
    )
    update_metrics_file(metrics_path, {"search_count": 1, "search_latency": 0.05})
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert data["custom"] == {"keep": True}
    assert data["runtime"]["sessions_started"] == 3
    assert data["retrieval"]["search_count"] == 2
    assert data["retrieval"]["results_returned"] == 2
    assert data["retrieval"]["concepts_retrieved"] == 1
    assert data["retrieval"]["search_latency_total"] == 0.25
    assert data["retrieval"]["search_latency_min"] == 0.05
    assert data["retrieval"]["search_latency_max"] == 0.20
    assert data["context"]["context_count"] == 1
    assert data["context"]["context_latency_total"] == 0.10
    assert data["context"]["context_latency_min"] == 0.10
    assert data["context"]["context_latency_max"] == 0.10


def test_metrics_concurrent_updates_are_atomic(tmp_path):
    metrics_path = tmp_path / "metrics.json"

    def write_one(_index):
        update_metrics_file(metrics_path, {"sessions_started": 1})

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(write_one, range(8)))

    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert data["runtime"]["sessions_started"] == 8
    assert not list(tmp_path.glob(".metrics.json.*.tmp"))


def test_search_metrics_count_success_empty_fallback_and_opt_out(tmp_path, monkeypatch):
    engine = _engine(tmp_path)
    _seed_concept(engine)
    metrics_path = engine._resolve_harness() / "state" / "metrics.json"
    monkeypatch.setattr(
        engine.search,
        "_collect_raw_candidates",
        lambda query, hybrid=True, auto_index=True: [_candidate()],
    )
    result = engine.search.search("PostgreSQL", record_references=False)
    assert result
    monkeypatch.setattr(
        engine.search,
        "_collect_raw_candidates",
        lambda query, hybrid=True, auto_index=True: [],
    )
    assert engine.search.search("missing", record_references=False) == []
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert data["retrieval"]["search_count"] == 2
    assert data["retrieval"]["results_returned"] == 1
    assert data["retrieval"]["concepts_retrieved"] == 1
    assert data["retrieval"]["search_errors"] == 0

    monkeypatch.setattr(
        engine.search,
        "_collect_raw_candidates",
        lambda query, hybrid=True, auto_index=True: (_ for _ in ()).throw(
            RuntimeError("primary")
        ),
    )
    monkeypatch.setattr(
        engine.search, "_search_registry_fallback", lambda *args, **kwargs: []
    )
    assert engine.search.search("fallback", record_references=False) == []
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert data["retrieval"]["search_count"] == 3
    assert data["retrieval"]["fallback_searches"] == 1
    assert data["retrieval"]["search_errors"] == 0

    monkeypatch.setattr(
        engine.search,
        "_search_registry_fallback",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("fallback")),
    )
    assert engine.search.search("failed", record_references=False) == []
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert data["retrieval"]["search_count"] == 4
    assert data["retrieval"]["fallback_searches"] == 2
    assert data["retrieval"]["search_errors"] == 1
    before = metrics_path.read_text(encoding="utf-8")
    assert (
        engine.search.search("silent", record_references=False, record_metrics=False)
        == []
    )
    assert metrics_path.read_text(encoding="utf-8") == before


def test_hidden_searches_disable_metrics_references_and_indexing(tmp_path, monkeypatch):
    engine = _engine(tmp_path)
    goals = tmp_path / ".oem" / "state" / "current-goals.md"
    goals.write_text("- restore package drift context\n", encoding="utf-8")
    calls = []

    def capture(*args, **kwargs):
        calls.append(kwargs)
        return []

    monkeypatch.setattr(engine.search, "search", capture)
    engine.restore_session_state(str(tmp_path))
    assert calls
    assert all(
        call.get("record_metrics") is False
        and call.get("record_references") is False
        and call.get("auto_index") is False
        for call in calls
    )

    calls.clear()
    engine.preflight("package drift", project=str(tmp_path), write_audit=False)
    assert calls
    assert all(
        call.get("record_metrics") is False
        and call.get("record_references") is False
        and call.get("auto_index") is False
        for call in calls
    )


def test_context_delivery_persists_injection_and_usage_semantics(tmp_path):
    engine = _engine(tmp_path)
    harness = engine._resolve_harness(str(tmp_path))
    session_state_path = harness / "state" / "session_state.json"
    session_state_path.write_text(json.dumps({"keep": "value"}), encoding="utf-8")

    injected = _record_context_delivery(
        {
            "active_concepts": [
                {"id": "concept_001"},
                {"id": "concept_001"},
                {"concept_id": "concept_002"},
            ]
        },
        harness,
        "session_telemetry",
        time.perf_counter() - 0.01,
    )
    assert injected == ["concept_001", "concept_002"]
    state = json.loads(session_state_path.read_text(encoding="utf-8"))
    assert state["keep"] == "value"
    assert state["session_id"] == "session_telemetry"
    assert state["last_injected_concepts"] == injected
    metrics_path = harness / "state" / "metrics.json"
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert data["context"]["context_count"] == 1
    assert data["knowledge_usage"]["concepts_injected"] == 2
    assert data["knowledge_usage"]["concepts_referenced"] == 0

    report_usage(["concept_001"], project=str(tmp_path))
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert data["knowledge_usage"]["concepts_referenced"] == 1
    assert data["knowledge_usage"]["concepts_injected"] == 2
