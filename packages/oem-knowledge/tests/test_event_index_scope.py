import json

from oem_knowledge.services.state import user_identity_key


def _engine(tmp_path):
    from oem_knowledge.engine import KnowledgeEngine

    engine = KnowledgeEngine(project_path=tmp_path / "project")
    engine.init_project(str(tmp_path / "project"))
    engine.search.set_retrieval_mode("bm25")
    return engine


def _metadata(engine, chunk_id):
    row = engine.search.vector_store.conn.execute(
        "SELECT metadata FROM chunks WHERE id = ?", (chunk_id,)
    ).fetchone()
    return json.loads(row[0])


def test_project_event_metadata_round_trip_and_legacy_id(tmp_path, monkeypatch):
    engine = _engine(tmp_path)
    event = {
        "event_id": "evt-1",
        "scope": "project",
        "project": "alpha",
        "project_id": "project-1",
        "session_id": "session-1",
        "user_id": "user-1",
        "created_by": "agent",
        "event_type": "decision",
        "memory_type": "commitment",
        "timestamp": "2026-09-13T10:00:00Z",
        "created_at": "2026-09-13T09:00:00Z",
        "summary": "Use SQLite for event indexing",
    }
    monkeypatch.setattr(engine.state, "get_events", lambda **kwargs: [event])

    assert engine.search.index_concept_events("search") == 1
    metadata = _metadata(engine, "search#event_evt-1")
    assert metadata["source"] == "events.jsonl"
    assert metadata["source_path"] == "events.jsonl"
    assert metadata["event_id"] == "evt-1"
    assert metadata["event_type"] == "decision"
    assert metadata["memory_type"] == "commitment"
    assert metadata["scope"] == "project"
    assert metadata["timestamp"] == metadata["created_at"] == event["timestamp"]
    for key in ("project", "project_id", "session_id", "user_id", "created_by"):
        assert metadata[key] == event[key]


def test_non_project_event_id_does_not_overwrite_project_chunk(tmp_path, monkeypatch):
    engine = _engine(tmp_path)
    project_event = {"event_id": "same", "summary": "project record"}
    session_event = {
        "event_id": "same",
        "scope": "session",
        "session_id": "session-1",
        "summary": "session record",
    }
    monkeypatch.setattr(engine.state, "get_events", lambda **kwargs: [project_event])
    engine.search.index_concept_events("concept")
    monkeypatch.setattr(engine.state, "get_events", lambda **kwargs: [session_event])
    engine.search.index_concept_events("concept")

    rows = engine.search.vector_store.conn.execute(
        "SELECT id, metadata FROM chunks ORDER BY id"
    ).fetchall()
    assert len(rows) == 2
    assert rows[0][0] == "concept#event_same"
    assert rows[1][0].startswith("concept#event_session_")
    assert _metadata(engine, "concept#event_same")["scope"] == "project"
    assert json.loads(rows[1][1])["scope"] == "session"


def test_non_project_event_ids_are_collision_safe_and_deterministic(
    tmp_path, monkeypatch
):
    engine = _engine(tmp_path)
    events = [
        {
            "event_id": "same",
            "scope": "session",
            "session_id": "s1",
            "user_id": "u1",
            "summary": "one",
        },
        {
            "event_id": "same",
            "scope": "session",
            "session_id": "s2",
            "user_id": "u2",
            "summary": "two",
        },
    ]
    monkeypatch.setattr(engine.state, "get_events", lambda **kwargs: events)
    assert engine.search.index_concept_events("concept") == 2
    ids = sorted(chunk["id"] for chunk in engine.search.vector_store.all_chunks())
    assert len(ids) == 2
    assert ids[0] != ids[1]
    engine.search.index_concept_events("concept")
    assert (
        sorted(chunk["id"] for chunk in engine.search.vector_store.all_chunks()) == ids
    )


def test_user_event_metadata_includes_identity_and_provenance(tmp_path, monkeypatch):
    monkeypatch.setenv("OEM_USER_ID", "test-user@example.com")
    engine = _engine(tmp_path)
    event_path = tmp_path / "user-events.jsonl"
    event_path.write_text("{}\n", encoding="utf-8")
    event = {
        "event_id": "user-evt-1",
        "user_id": user_identity_key("test-user@example.com"),
        "project": "alpha",
        "project_id": "project-1",
        "session_id": "session-1",
        "event_type": "preference",
        "summary": "Prefer BM25",
        "timestamp": "2026-09-13T11:00:00Z",
    }
    monkeypatch.setattr(engine.user_store, "get_events_path", lambda: event_path)
    monkeypatch.setattr(engine.user_store, "load_events", lambda: [event])

    assert engine.search.index_user_events()["indexed"] == 1
    owner_hash = user_identity_key("test-user@example.com")
    metadata = _metadata(engine, f"user#{owner_hash}#event_user-evt-1")
    assert metadata["scope"] == "user"
    assert metadata["event_id"] == "user-evt-1"
    assert metadata["source"] == metadata["source_path"] == "user_events.jsonl"
    assert metadata["user_id"] == owner_hash
    assert metadata["event_type"] == metadata["memory_type"] == "preference"
    assert metadata["project"] == "alpha"
    assert metadata["project_id"] == "project-1"
    assert metadata["session_id"] == "session-1"
