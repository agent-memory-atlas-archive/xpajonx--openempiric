"""Wave 3A: user-scoped events are indexed, searchable, idempotent, and hygienic."""

import os
import json
import pytest
from pathlib import Path


@pytest.fixture(autouse=True)
def _user_home(monkeypatch, tmp_path):
    monkeypatch.setenv("OEM_USER_ID", "test-user@example.com")
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))
    yield tmp_path


def _write_user_events(events: list[dict]) -> Path:
    from oem_knowledge.services.state import (
        get_user_events_path,
        resolve_user_identity,
        user_identity_key,
    )

    path = get_user_events_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    owner = user_identity_key(resolve_user_identity())
    with open(path, "w", encoding="utf-8") as f:
        for ev in events:
            value = dict(ev)
            value["user_id"] = owner
            f.write(json.dumps(value) + "\n")
    return path


def _make_engine(tmp_path):
    from oem_knowledge.engine import KnowledgeEngine

    eng = KnowledgeEngine(project_path=tmp_path / "proj")
    eng.init_project(str(tmp_path / "proj"))
    eng.search.set_retrieval_mode("bm25")
    return eng


def _event(
    event_id, summary, event_type="preference", timestamp="2026-07-10T12:00:00Z"
):
    return {
        "event_id": event_id,
        "timestamp": timestamp,
        "project": "test-proj",
        "session_id": "sess-1",
        "event_type": event_type,
        "summary": summary,
        "evidence": summary,
        "source": "inline_agent",
    }


def test_user_events_indexed_and_searchable_by_scope(tmp_path):
    _write_user_events([_event("evt-1", "Preference: prefer hybrid retrieval")])
    eng = _make_engine(tmp_path)
    eng.search.index_user_events()
    user = eng.search.search("hybrid retrieval", k=5, scope="user")
    assert user[0]["id"].startswith("user#")
    assert user[0]["id"].endswith("#event_evt-1")
    proj = eng.search.search("hybrid retrieval", k=5, scope="project")
    assert proj == []


def test_index_is_idempotent_by_event_id(tmp_path):
    _write_user_events([_event("evt-1", "Preference: prefer hybrid retrieval")])
    eng = _make_engine(tmp_path)
    eng.search.index_user_events()
    eng.search.index_user_events()
    assert eng.search.vector_store.count_chunks_by_source("user_events.jsonl") == 1


def test_stale_user_events_removed_on_reindex(tmp_path):
    _write_user_events(
        [_event("evt-1", "Preference: hybrid"), _event("evt-2", "Preference: bm25")]
    )
    eng = _make_engine(tmp_path)
    eng.search.index_user_events()
    _write_user_events([_event("evt-2", "Preference: bm25")])
    eng.search.index_user_events()
    assert eng.search.vector_store.count_chunks_by_source("user_events.jsonl") == 1
    res = eng.search.search("bm25", k=5, scope="user")
    assert len(res) == 1
    assert res[0]["id"].endswith("#event_evt-2")


def test_user_event_indexes_are_isolated_between_owners(tmp_path, monkeypatch):
    monkeypatch.setenv("OEM_USER_ID", "user-a")
    _write_user_events([_event("evt-a", "Preference: alpha")])
    eng = _make_engine(tmp_path)
    eng.search.index_user_events()
    a_id = next(
        chunk["id"]
        for chunk in eng.search.vector_store.all_chunks()
        if chunk["metadata"].get("event_id") == "evt-a"
    )

    monkeypatch.setenv("OEM_USER_ID", "user-b")
    _write_user_events(
        [_event("evt-b", "Preference: beta"), _event("stale", "Preference: stale")]
    )
    eng = _make_engine(tmp_path)
    eng.search.index_user_events()
    ids = {chunk["id"] for chunk in eng.search.vector_store.all_chunks()}
    assert a_id in ids
    assert any(chunk.endswith("#event_evt-b") for chunk in ids)
    _write_user_events([_event("evt-b", "Preference: beta")])
    eng.search.index_user_events()
    metadata = [chunk["metadata"] for chunk in eng.search.vector_store.all_chunks()]
    assert a_id in {chunk["id"] for chunk in eng.search.vector_store.all_chunks()}
    assert not any(item.get("event_id") == "stale" for item in metadata)


def test_request_scoped_identity_snapshot_indexes_each_owner(tmp_path, monkeypatch):
    monkeypatch.delenv("OEM_USER_ID", raising=False)
    from oem_knowledge.engine import KnowledgeEngine
    from oem_knowledge.services.state import user_identity_key

    project = tmp_path / "proj"
    request_a = KnowledgeEngine(project_path=project, user_identity="request-a")
    request_a.init_project(str(project))
    request_a.search.set_retrieval_mode("bm25")
    request_a.user_store.append_event(_event("evt-a", "Preference: alpha"))
    assert request_a.search.index_user_events()["indexed"] == 1

    request_b = KnowledgeEngine(project_path=project, user_identity="request-b")
    request_b.search.set_retrieval_mode("bm25")
    request_b.user_store.append_event(_event("evt-b", "Preference: beta"))
    assert request_b.search.index_user_events()["indexed"] == 1

    chunks = request_b.search.vector_store.all_chunks()
    by_event = {chunk["metadata"]["event_id"]: chunk for chunk in chunks}
    assert (
        by_event["evt-a"]["id"] == f"user#{user_identity_key('request-a')}#event_evt-a"
    )
    assert (
        by_event["evt-b"]["id"] == f"user#{user_identity_key('request-b')}#event_evt-b"
    )
    for event_id, owner in (("evt-a", "request-a"), ("evt-b", "request-b")):
        assert by_event[event_id]["metadata"]["user_id"] == user_identity_key(owner)
        assert by_event[event_id]["metadata"]["scope"] == "user"
        assert by_event[event_id]["metadata"]["source"] == "user_events.jsonl"


def test_empty_current_owner_does_not_delete_other_owner_chunks(tmp_path, monkeypatch):
    monkeypatch.setenv("OEM_USER_ID", "user-a")
    _write_user_events([_event("evt-a", "Preference: alpha")])
    eng = _make_engine(tmp_path)
    eng.search.index_user_events()
    a_id = next(
        chunk["id"]
        for chunk in eng.search.vector_store.all_chunks()
        if chunk["metadata"].get("event_id") == "evt-a"
    )

    monkeypatch.setenv("OEM_USER_ID", "user-b")
    _write_user_events([])
    eng = _make_engine(tmp_path)
    stats = eng.search.index_user_events()

    assert stats["reason"] is None
    assert a_id in {chunk["id"] for chunk in eng.search.vector_store.all_chunks()}


def test_missing_current_owner_file_does_not_delete_other_owner_chunks(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("OEM_USER_ID", "user-a")
    _write_user_events([_event("evt-a", "Preference: alpha")])
    eng = _make_engine(tmp_path)
    eng.search.index_user_events()
    a_chunk = next(
        chunk
        for chunk in eng.search.vector_store.all_chunks()
        if chunk["metadata"].get("event_id") == "evt-a"
    )

    monkeypatch.setenv("OEM_USER_ID", "user-b")
    from oem_knowledge.services.state import get_user_events_path

    assert not get_user_events_path().exists()
    eng = _make_engine(tmp_path)
    stats = eng.search.index_user_events()

    chunks = eng.search.vector_store.all_chunks()
    assert stats["reason"] is None
    assert a_chunk["id"] in {chunk["id"] for chunk in chunks}
    retained = next(chunk for chunk in chunks if chunk["id"] == a_chunk["id"])
    assert retained["metadata"] == a_chunk["metadata"]


def test_command_log_user_events_rejected(tmp_path):
    _write_user_events([_event("evt-1", "Command `ls` executed with exit code 0")])
    eng = _make_engine(tmp_path)
    stats = eng.search.index_user_events()
    assert eng.search.vector_store.count_chunks_by_source("user_events.jsonl") == 0
    assert stats["rejected"] == 1


def test_malformed_line_rejected(tmp_path):
    path = _write_user_events([_event("evt-1", "Preference: hybrid")])
    with open(path, "a", encoding="utf-8") as f:
        f.write("not json {{{\n")
    eng = _make_engine(tmp_path)
    stats = eng.search.index_user_events()
    assert eng.search.vector_store.count_chunks_by_source("user_events.jsonl") == 1
    assert stats["rejected"] == 1


def test_missing_event_id_rejected(tmp_path):
    ev = _event("evt-1", "Preference: hybrid")
    del ev["event_id"]
    _write_user_events([ev])
    eng = _make_engine(tmp_path)
    stats = eng.search.index_user_events()
    assert eng.search.vector_store.count_chunks_by_source("user_events.jsonl") == 0
    assert stats["rejected"] == 1


def test_inline_user_memory_indexed_immediately(tmp_path):
    eng = _make_engine(tmp_path)
    res = eng.reflection.add_inline_memory(
        memory_type="preference",
        content="Preference: use hybrid retrieval mode",
        scope="user",
        evidence="The team prefers hybrid retrieval with BM25 fallback for reliability",
    )
    assert res.get("status") == "success"
    found = eng.search.search("hybrid retrieval", k=5, scope="user")
    assert len(found) >= 1
    assert found[0]["metadata"].get("scope") == "user"


def test_epoch_timestamp_file_chunks_are_window_filterable(tmp_path):
    eng = _make_engine(tmp_path)
    harness = eng._resolve_harness(str(tmp_path / "proj"))
    wiki = harness / "wiki"
    wiki.mkdir(parents=True, exist_ok=True)
    concept_file = wiki / "concept_001.md"
    concept_file.write_text(
        "# Storage\n\nDecision: use SQLite for event storage\n", encoding="utf-8"
    )
    ts = 1768521600  # 2026-01-15
    os.utime(concept_file, (ts, ts))
    eng.search.index_all()
    res = eng.search.search("use SQLite", k=5)
    assert any("concept_001.md" in r["id"] for r in res)
    filtered = eng.search.search("use SQLite", k=5, since="2026-06-01")
    assert all("concept_001.md" not in r["id"] for r in filtered)
