import json
from pathlib import Path

import pytest

from oem_knowledge.engine import KnowledgeEngine


def _event(event_id, summary, scope="project", candidates=None):
    return {
        "event_id": event_id,
        "timestamp": "2026-01-01T00:00:00Z",
        "project": "test-project",
        "event_type": "observation",
        "summary": summary,
        "evidence": summary + " evidence",
        "confidence": 4,
        "concept_candidates": candidates or [summary],
        "scope": scope,
        "source": "agent_structured",
    }


def test_session_end_routes_user_event_out_of_project(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", staticmethod(lambda: home))
    monkeypatch.setenv("OEM_USER_ID", "scope-test-user")
    project = tmp_path / "project"
    project.mkdir()
    engine = KnowledgeEngine(project)

    result = engine.session_end(
        events=[_event("user-1", "private preference", "user")],
        extraction_mode="structured",
        update_index=False,
    )

    assert result["status"] == "success"
    user_events = engine.user_store.load_events()
    assert [event["event_id"] for event in user_events] == ["user-1"]
    project_events = engine.event_store.load_events(str(project))
    assert all(event["event_id"] != "user-1" for event in project_events)
    registry = engine.state._load_registry(str(project))
    assert all("private preference" not in str(value) for value in registry.values())
    assert result["data"]["explainability"].get("skipped_scoped_events", 0) == 0

    materialized = engine.materialization.materialize_concepts(str(project))
    assert materialized["skipped_scoped_events"] == 1
    assert materialized["skipped_scoped_event_details"][0]["event_id"] == "user-1"


def test_public_reflect_session_routes_user_event(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", staticmethod(lambda: home))
    monkeypatch.setenv("OEM_USER_ID", "direct-user")
    project = tmp_path / "project"
    project.mkdir()
    engine = KnowledgeEngine(project)

    result = engine.reflection.reflect_session(
        project=str(project),
        session_id="session-1",
        events=[_event("user-2", "private setting", "user")],
        extraction_mode="structured",
    )

    assert result["status"] == "success"
    assert [event["event_id"] for event in engine.user_store.load_events()] == [
        "user-2"
    ]
    assert all(
        event["event_id"] != "user-2"
        for event in engine.event_store.load_events(str(project))
    )


def test_session_end_persists_project_before_user(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", staticmethod(lambda: home))
    monkeypatch.setenv("OEM_USER_ID", "ordering-user")
    project = tmp_path / "project"
    project.mkdir()
    engine = KnowledgeEngine(project)

    def fail_project_append(*args, **kwargs):
        raise OSError("project append failed")

    monkeypatch.setattr(engine.state, "append_events", fail_project_append)

    with pytest.raises(OSError, match="project append failed"):
        engine.session_end(
            events=[
                _event("user-ordering-1", "private preference", "user"),
                _event("project-ordering-1", "project fact", "project"),
            ],
            extraction_mode="structured",
            update_index=False,
        )

    assert engine.user_store.load_events() == []


def test_public_reflect_session_persists_project_before_user(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", staticmethod(lambda: home))
    monkeypatch.setenv("OEM_USER_ID", "direct-ordering-user")
    project = tmp_path / "project"
    project.mkdir()
    engine = KnowledgeEngine(project)

    def fail_project_append(*args, **kwargs):
        raise OSError("project append failed")

    monkeypatch.setattr(engine.state, "append_events", fail_project_append)

    with pytest.raises(OSError, match="project append failed"):
        engine.reflection.reflect_session(
            project=str(project),
            session_id="ordering-session-1",
            events=[
                _event("user-direct-ordering-1", "private setting", "user"),
                _event("project-direct-ordering-1", "project fact", "project"),
            ],
            extraction_mode="structured",
        )

    assert engine.user_store.load_events() == []


@pytest.mark.parametrize("method", ["session_end", "reflect_session"])
def test_mixed_append_failure_rolls_back_project_and_user(
    tmp_path, monkeypatch, method
):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", staticmethod(lambda: home))
    monkeypatch.setenv("OEM_USER_ID", "rollback-user")
    project = tmp_path / "project"
    project.mkdir()
    engine = KnowledgeEngine(project)
    engine.state.append_events([_event("sentinel", "keep")], str(project))
    before_project = engine._events_path(str(project)).read_bytes()
    before_user = (
        engine.user_store.get_events_path().read_bytes()
        if engine.user_store.get_events_path().exists()
        else b""
    )
    monkeypatch.setattr(
        engine.user_store,
        "append_event",
        lambda *a, **k: (_ for _ in ()).throw(OSError("user append failed")),
    )
    events = [
        _event("mixed-project", "project fact"),
        _event("mixed-user", "user fact", "user"),
    ]
    with pytest.raises(OSError, match="user append failed"):
        if method == "session_end":
            engine.session_end(
                events=events, extraction_mode="structured", update_index=False
            )
        else:
            engine.reflection.reflect_session(
                project=str(project),
                session_id="mixed",
                events=events,
                extraction_mode="structured",
            )
    assert engine._events_path(str(project)).read_bytes() == before_project
    user_path = engine.user_store.get_events_path()
    assert (user_path.read_bytes() if user_path.exists() else b"") == before_user
    assert not (project / ".oem" / ".staging" / "intent.json").exists()


def test_successful_mixed_direct_reflection_clears_intent(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", staticmethod(lambda: home))
    monkeypatch.setenv("OEM_USER_ID", "success-user")
    project = tmp_path / "project"
    project.mkdir()
    engine = KnowledgeEngine(project)
    result = engine.reflection.reflect_session(
        project=str(project),
        session_id="mixed-success",
        events=[_event("p", "project fact"), _event("u", "user fact", "user")],
        extraction_mode="structured",
    )
    assert result["status"] == "success"
    assert {e["event_id"] for e in engine.event_store.load_events(str(project))} >= {
        "p"
    }
    assert {e["event_id"] for e in engine.user_store.load_events()} >= {"u"}
    assert not (project / ".oem" / ".staging" / "intent.json").exists()


def test_materialization_skips_non_project_scopes(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    engine = KnowledgeEngine(project)
    harness = engine._resolve_harness(str(project))
    sessions = harness / "sessions"
    sessions.mkdir(parents=True, exist_ok=True)
    events = [
        _event("project-1", "project concept"),
        _event("session-1", "session concept", "session"),
        _event("user-1", "user concept", "user"),
    ]
    (sessions / "report.md").write_text(
        "```json\n" + json.dumps({"knowledge_events": events}) + "\n```\n",
        encoding="utf-8",
    )

    result = engine.materialization.materialize_concepts(str(project))

    assert result["skipped_scoped_events"] == 2
    assert {
        (detail["event_id"], detail["scope"])
        for detail in result["skipped_scoped_event_details"]
    } == {
        ("session-1", "session"),
        ("user-1", "user"),
    }
