from __future__ import annotations

import json
from pathlib import Path

from oem_knowledge.engine import KnowledgeEngine
from oem_knowledge.services.state import user_identity_key


EVIDENCE = "Durable inline quota regression evidence."


def _add(engine, project, content, session_id, scope="project"):
    return engine.reflection.add_inline_memory(
        "observation",
        content,
        scope=scope,
        confidence=1,
        evidence=EVIDENCE,
        session_id=session_id,
        project=str(project),
    )


def _new_project(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    engine = KnowledgeEngine(project)
    engine.init_project(str(project))
    engine.close()
    return project


def test_inline_quota_survives_engine_recreation(tmp_path):
    project = _new_project(tmp_path)
    for index in range(20):
        engine = KnowledgeEngine(project)
        result = _add(engine, project, f"project memory {index}", "session-a")
        engine.close()
        assert result["status"] == "success"

    engine = KnowledgeEngine(project)
    limited = _add(engine, project, "project memory over limit", "session-a")
    other_session = _add(engine, project, "project memory other session", "session-b")
    engine.close()

    assert limited["status"] == "rejected"
    assert limited["reason"] == "rate_limit"
    assert other_session["status"] == "success"

    events_path = project / ".oem" / "events.jsonl"
    records = [json.loads(line) for line in events_path.read_text().splitlines()]
    assert (
        sum(
            record.get("source") == "inline_agent"
            and record.get("session_id") == "session-a"
            for record in records
        )
        == 20
    )


def test_pre_append_failure_does_not_consume_durable_quota(tmp_path, monkeypatch):
    project = _new_project(tmp_path)
    engine = KnowledgeEngine(project)
    original = engine.state.append_event

    def fail_before_append(event, project=None):
        raise OSError("injected pre-append failure")

    monkeypatch.setattr(engine.state, "append_event", fail_before_append)
    failed = _add(engine, project, "pre-append failure", "session-a")
    assert failed["status"] == "error"
    assert failed["reason"] == "persist_failed"

    monkeypatch.setattr(engine.state, "append_event", original)
    retried = _add(engine, project, "pre-append retry", "session-a")
    engine.close()
    assert retried["status"] == "success"


def test_partial_append_is_counted_as_durable(tmp_path, monkeypatch):
    project = _new_project(tmp_path)
    engine = KnowledgeEngine(project)
    original = engine.state.append_event

    def append_then_fail(event, project=None):
        original(event, project)
        raise OSError("injected post-append failure")

    monkeypatch.setattr(engine.state, "append_event", append_then_fail)
    failed = _add(engine, project, "partial append", "session-a")
    assert failed["status"] == "error"
    assert failed["reason"] == "persist_failed"

    monkeypatch.setattr(engine.state, "append_event", original)
    retried = _add(engine, project, "partial retry", "session-a")
    engine.close()
    assert retried["status"] == "success"

    events_path = project / ".oem" / "events.jsonl"
    records = [json.loads(line) for line in events_path.read_text().splitlines()]
    assert sum(record.get("source") == "inline_agent" for record in records) == 2


def test_user_quota_isolated_by_request_identity(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", staticmethod(lambda: home))
    monkeypatch.delenv("OEM_USER_ID", raising=False)
    project = _new_project(tmp_path)

    owner_a = KnowledgeEngine(project, user_identity="owner-a")
    owner_a.search.set_retrieval_mode("bm25")
    for index in range(20):
        result = _add(
            owner_a,
            project,
            f"owner a memory {index}",
            "shared-session",
            scope="user",
        )
        assert result["status"] == "success"
    limited = _add(
        owner_a, project, "owner a over limit", "shared-session", scope="user"
    )
    owner_a.close()

    owner_b = KnowledgeEngine(project, user_identity="owner-b")
    owner_b.search.set_retrieval_mode("bm25")
    independent = _add(
        owner_b, project, "owner b first memory", "shared-session", scope="user"
    )
    path_a = owner_b.user_store.get_events_path(identity="owner-a")
    path_b = owner_b.user_store.get_events_path(identity="owner-b")
    owner_b.close()

    assert limited["status"] == "rejected"
    assert limited["reason"] == "rate_limit"
    assert independent["status"] == "success"
    assert path_a is not None and path_b is not None and path_a != path_b
    assert user_identity_key("owner-a") in str(path_a)
    assert user_identity_key("owner-b") in str(path_b)
    assert len([line for line in path_a.read_text().splitlines() if line.strip()]) == 20
    assert len([line for line in path_b.read_text().splitlines() if line.strip()]) == 1


def test_user_quota_counts_legacy_project_id_basename(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", staticmethod(lambda: home))
    monkeypatch.delenv("OEM_USER_ID", raising=False)
    project = tmp_path / "project"
    project.mkdir()
    engine = KnowledgeEngine(project, user_identity="legacy-owner")
    engine.init_project(str(project))
    for index in range(20):
        engine.user_store.append_event(
            {
                "event_id": f"legacy-event-{index}",
                "source": "inline_agent",
                "session_id": "legacy-session",
                "project_id": project.name,
                "summary": f"Legacy quota event {index} has a valid summary.",
                "user_id": user_identity_key("legacy-owner"),
            }
        )
    result = _add(
        engine, project, "Legacy quota over limit", "legacy-session", scope="user"
    )
    engine.close()
    assert result["status"] == "rejected"
    assert result["reason"] == "rate_limit"
