"""Tests for memory export/import (Phase 4 of layered architecture rebuild)."""

import json
import pytest
import tarfile
import threading
from pathlib import Path
from oem_knowledge.engine import KnowledgeEngine
from oem_knowledge.services.state import user_identity_key


@pytest.fixture
def project_a(tmp_path, monkeypatch):
    """Source project with some memory."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", staticmethod(lambda: home))
    monkeypatch.setenv("OEM_USER_ID", "fixture-owner")
    proj = tmp_path / "project_a"
    proj.mkdir()
    eng = KnowledgeEngine(proj)
    eng.init_project(str(proj))

    events = [
        {
            "event_id": "ev-a1",
            "timestamp": "2026-07-30T00:00:00Z",
            "project": str(proj),
            "session_id": "sess-a",
            "event_type": "decision",
            "concept_candidates": ["use-redis"],
            "summary": "Decided to use Redis for caching",
            "evidence": "Redis has sub-ms latency",
            "confidence": 4,
            "source": "agent_structured",
            "schema_version": 1,
        },
    ]
    events_path = eng._events_path(str(proj))
    with open(events_path, "w") as f:
        for ev in events:
            f.write(json.dumps(ev) + "\n")

    eng.state.rebuild_registry(str(proj))
    eng.search.index_all(force=True)
    return proj, eng


def test_export_manifest_uses_project_basename(tmp_path):
    """Nested harness exports identify the project by basename, not path."""
    project = tmp_path / "initialized_project"
    project.mkdir()
    engine = KnowledgeEngine(project)
    engine.init_project(str(project))
    nested_path = project / "nested" / "path"
    nested_path.mkdir(parents=True)

    archive = tmp_path / "export.tar.gz"
    result = engine.export_memory(str(archive), str(nested_path))
    assert result["status"] == "success"

    with tarfile.open(archive, "r:gz") as tar:
        manifest = json.load(tar.extractfile("manifest.json"))

    project_id = manifest["project_id"]
    assert project_id == project.name
    assert not Path(project_id).is_absolute()


def test_round_trip_export_import(project_a, tmp_path):
    """Export from project A, import to project B, concept survives."""
    proj_a, eng_a = project_a
    proj_b = tmp_path / "project_b"
    proj_b.mkdir()
    eng_b = KnowledgeEngine(proj_b)
    eng_b.init_project(str(proj_b))

    # Registry A should contain "use-redis" concept
    registry_a = eng_a.state.load_registry(str(proj_a))
    assert any(c["canonical_name"] == "use-redis" for c in registry_a.values())

    # Export from A
    archive = tmp_path / "export.tar.gz"
    result = eng_a.export_memory(str(archive), str(proj_a))
    assert result["status"] == "success"
    assert archive.exists()

    # Import into B
    result = eng_b.import_memory(str(archive), str(proj_b))
    assert result["status"] == "success"
    assert result["imported_events"] > 0

    # Rebuild B's registry from imported events
    eng_b.state.rebuild_registry(str(proj_b))

    # Registry B should also contain "use-redis" concept
    registry_b = eng_b.state.load_registry(str(proj_b))
    assert any(c["canonical_name"] == "use-redis" for c in registry_b.values())

    # Concept should have the same evidence_count
    c_a = next(c for c in registry_a.values() if c["canonical_name"] == "use-redis")
    c_b = next(c for c in registry_b.values() if c["canonical_name"] == "use-redis")
    assert c_a["evidence_count"] == c_b["evidence_count"]


def test_import_dedup(project_a, tmp_path):
    """Importing the same archive twice does not create duplicates."""
    proj_a, eng_a = project_a
    proj_b = tmp_path / "project_b"
    proj_b.mkdir()
    eng_b = KnowledgeEngine(proj_b)
    eng_b.init_project(str(proj_b))

    archive = tmp_path / "export.tar.gz"
    eng_a.export_memory(str(archive), str(proj_a))

    # First import
    eng_b.import_memory(str(archive), str(proj_b))

    # Second import — should skip all
    r2 = eng_b.import_memory(str(archive), str(proj_b))
    assert r2["skipped_events"] > 0
    # Imported events on second run should be 0 or low
    assert r2["imported_events"] == 0


def test_import_user_archive_without_identity_does_not_append_project_events(
    tmp_path, monkeypatch
):
    project = tmp_path / "target"
    project.mkdir()
    engine = KnowledgeEngine(project)
    engine.init_project(str(project))
    monkeypatch.setattr(engine, "resolve_user_identity", lambda: None)
    events_path = engine._events_path(str(project))
    original = events_path.read_bytes() if events_path.exists() else b""

    source = tmp_path / "archive_contents"
    (source / ".oem").mkdir(parents=True)
    project_event = {
        "event_id": "project-event",
        "scope": "project",
        "timestamp": "2026-07-30T00:00:00Z",
        "project": str(project),
        "session_id": "sess-project",
        "event_type": "decision",
        "concept_candidates": ["project-concept"],
        "summary": "Project event",
        "evidence": "The archive contains a complete project event",
        "confidence": 4,
        "source": "agent_structured",
        "schema_version": 1,
    }
    user_event = {
        "event_id": "user-event",
        "scope": "user",
        "summary": "User event",
    }
    (source / ".oem" / "events.jsonl").write_text(json.dumps(project_event) + "\n")
    (source / "user_events.jsonl").write_text(json.dumps(user_event) + "\n")
    archive = tmp_path / "archive.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(source / ".oem" / "events.jsonl", arcname=".oem/events.jsonl")
        tar.add(source / "user_events.jsonl", arcname="user_events.jsonl")

    result = engine.import_memory(str(archive), str(project))

    assert result["status"] == "error"
    assert result["message"] == "User identity is required to append user events"
    assert (events_path.read_bytes() if events_path.exists() else b"") == original


def test_import_rejects_git_only_identity_before_project_mutation(
    tmp_path, monkeypatch
):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", staticmethod(lambda: home))
    monkeypatch.delenv("OEM_USER_ID", raising=False)
    monkeypatch.setattr(
        "oem_knowledge.services.state._GIT_IDENTITY_CACHE",
        {"checked": False, "value": None},
    )
    project = tmp_path / "target"
    project.mkdir()
    engine = KnowledgeEngine(project)
    engine.init_project(str(project))
    events_path = engine._events_path(str(project))
    original = events_path.read_bytes() if events_path.exists() else b""
    source = tmp_path / "archive_contents"
    (source / ".oem").mkdir(parents=True)
    project_event = {
        "event_id": "project-event",
        "scope": "project",
        "timestamp": "2026-07-30T00:00:00Z",
        "project": str(project),
        "session_id": "sess-project",
        "event_type": "decision",
        "concept_candidates": ["project-concept"],
        "summary": "Project event",
        "evidence": "Complete project event",
        "confidence": 4,
        "source": "agent_structured",
        "schema_version": 1,
    }
    user_event = {"event_id": "user-event", "scope": "user", "summary": "User event"}
    (source / ".oem" / "events.jsonl").write_text(json.dumps(project_event) + "\n")
    (source / "user_events.jsonl").write_text(json.dumps(user_event) + "\n")
    archive = tmp_path / "archive.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(source / ".oem" / "events.jsonl", arcname=".oem/events.jsonl")
        tar.add(source / "user_events.jsonl", arcname="user_events.jsonl")
    calls = []

    def fake_run(*args, **kwargs):
        calls.append(args)
        return type("Result", (), {"stdout": "git@example.com\n", "returncode": 0})()

    monkeypatch.setattr("subprocess.run", fake_run)
    result = engine.import_memory(str(archive), str(project))
    assert result["status"] == "error"
    assert result["message"] == "User identity is required to append user events"
    assert calls == []
    assert (events_path.read_bytes() if events_path.exists() else b"") == original
    assert not engine.user_store.get_events_path(identity="git@example.com").exists()
    engine.close()


def test_import_rejects_foreign_user_before_project_mutation(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", staticmethod(lambda: home))
    project = tmp_path / "target"
    project.mkdir()
    engine = KnowledgeEngine(project, user_identity="target-owner")
    engine.init_project(str(project))
    monkeypatch.setattr(engine, "resolve_user_identity", lambda: "target-owner")
    events_path = engine._events_path(str(project))
    original = events_path.read_bytes() if events_path.exists() else b""
    project_event = {
        "event_id": "project-event",
        "scope": "project",
        "timestamp": "2026-07-30T00:00:00Z",
        "project": str(project),
        "session_id": "sess-project",
        "event_type": "decision",
        "concept_candidates": ["project-concept"],
        "summary": "Project event",
        "evidence": "The archive contains a complete project event",
        "confidence": 4,
        "source": "agent_structured",
        "schema_version": 1,
    }
    user_event = {
        "event_id": "user-event",
        "scope": "user",
        "user_id": user_identity_key("other-owner"),
        "summary": "User event",
    }
    archive = tmp_path / "foreign-user.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        import io

        for name, event in (
            (".oem/events.jsonl", project_event),
            ("user_events.jsonl", user_event),
        ):
            payload = (json.dumps(event) + "\n").encode()
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))

    result = engine.import_memory(str(archive), str(project))

    assert result["status"] == "error"
    assert "event user_id does not match current user" in result["message"].lower()
    assert (events_path.read_bytes() if events_path.exists() else b"") == original
    assert engine.user_store.load_events() == []


def test_import_rolls_back_both_scopes_when_user_append_fails(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", staticmethod(lambda: home))
    project = tmp_path / "target"
    project.mkdir()
    engine = KnowledgeEngine(project, user_identity="target-owner")
    engine.init_project(str(project))
    project_path = engine._events_path(str(project))
    user_path = engine.user_store.get_events_path(identity="target-owner")
    project_before = project_path.read_bytes() if project_path.exists() else b""
    user_before = user_path.read_bytes() if user_path.exists() else b""

    source = tmp_path / "archive_contents"
    (source / ".oem").mkdir(parents=True)
    project_event = {
        "event_id": "atomic-project",
        "timestamp": "2026-07-30T00:00:00Z",
        "project": str(project),
        "session_id": "sess-project",
        "event_type": "decision",
        "concept_candidates": ["atomic-project"],
        "summary": "Project event for atomic import",
        "evidence": "The project event must roll back with the user stream",
        "confidence": 4,
        "source": "agent_structured",
        "schema_version": 1,
        "scope": "project",
    }
    user_event = {
        "event_id": "atomic-user",
        "scope": "user",
        "summary": "User event for atomic import",
    }
    (source / ".oem" / "events.jsonl").write_text(json.dumps(project_event) + "\n")
    (source / "user_events.jsonl").write_text(json.dumps(user_event) + "\n")
    archive = tmp_path / "atomic-import.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        import io

        for name, event in (
            (".oem/events.jsonl", project_event),
            ("user_events.jsonl", user_event),
        ):
            payload = (json.dumps(event) + "\n").encode()
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))

    def fail_user_append(*args, **kwargs):
        raise OSError("simulated user append failure")

    monkeypatch.setattr(engine.user_store, "append_event", fail_user_append)
    result = engine.import_memory(str(archive), str(project))

    assert result["status"] == "error"
    assert (project_path.read_bytes() if project_path.exists() else b"") == project_before
    assert (user_path.read_bytes() if user_path.exists() else b"") == user_before
    assert not (project / ".oem" / ".staging" / "intent.json").exists()
    engine.close()


def test_concurrent_import_deduplicates_atomically(tmp_path):
    project = tmp_path / "target"
    project.mkdir()
    engine = KnowledgeEngine(project)
    engine.init_project(str(project))
    event = {
        "event_id": "concurrent-event",
        "timestamp": "2026-07-30T00:00:00Z",
        "project": str(project),
        "session_id": "sess-concurrent",
        "event_type": "decision",
        "concept_candidates": ["concurrent-concept"],
        "summary": "Decided to preserve one concurrent import",
        "evidence": "The event archive contains a complete project event",
        "confidence": 4,
        "source": "agent_structured",
        "schema_version": 1,
        "scope": "project",
    }
    archive = tmp_path / "concurrent.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        payload = (json.dumps(event) + "\n").encode()
        info = tarfile.TarInfo(name=".oem/events.jsonl")
        info.size = len(payload)
        import io

        tar.addfile(info, io.BytesIO(payload))

    barrier = threading.Barrier(2)
    results = []
    errors = []

    def run_import():
        try:
            barrier.wait()
            results.append(engine.import_memory(str(archive), str(project)))
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=run_import) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert len(engine.event_store.load_events(str(project))) == 1
    assert sum(result["imported_events"] for result in results) == 1
    assert sum(result["skipped_events"] for result in results) == 1


def test_export_missing_project(tmp_path):
    """Export from an uninitialized project returns error."""
    proj = tmp_path / "bare_project"
    proj.mkdir()
    eng = KnowledgeEngine(proj)
    archive = tmp_path / "export.tar.gz"
    # Should not crash — export of empty/missing .oem is OK
    result = eng.export_memory(str(archive), str(proj))
    assert result["status"] in ("success", "error")


def test_import_missing_archive(tmp_path):
    """Import from a nonexistent archive returns error."""
    proj = tmp_path / "project"
    proj.mkdir()
    eng = KnowledgeEngine(proj)
    eng.init_project(str(proj))
    archive = tmp_path / "nonexistent.tar.gz"
    result = eng.import_memory(str(archive), str(proj))
    assert result["status"] == "error"
    assert "not found" in result["message"].lower()


def test_import_deduplicates_project_and_user_scopes_independently(
    tmp_path, monkeypatch
):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", staticmethod(lambda: home))
    project = tmp_path / "target"
    project.mkdir()
    engine = KnowledgeEngine(project, user_identity="target-owner")
    engine.init_project(str(project))
    owner_hash = user_identity_key("target-owner")
    project_record = {
        "event_id": "same",
        "timestamp": "2026-07-30T00:00:00Z",
        "project": str(project),
        "session_id": "sess-project",
        "event_type": "decision",
        "concept_candidates": ["project-concept"],
        "summary": "project",
        "evidence": "project evidence",
        "confidence": 4,
        "source": "agent_structured",
        "schema_version": 1,
        "scope": "project",
    }
    user_record = {
        "event_id": "same",
        "session_id": "sess-user",
        "summary": "user",
        "scope": "user",
        "user_id": owner_hash,
        "source": "agent_structured",
    }
    archive = tmp_path / "hand-built.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name, data in (
            (".oem/events.jsonl", project_record),
            ("user_events.jsonl", user_record),
        ):
            payload = (json.dumps(data) + "\n" + json.dumps(data) + "\n").encode()
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            import io

            tar.addfile(info, io.BytesIO(payload))
    first = engine.import_memory(str(archive), str(project))
    assert first["imported_events"] == 2 and first["skipped_events"] == 2
    assert len(engine.event_store.load_events(str(project))) == 1
    assert len(engine.user_store.load_events()) == 1
    second = engine.import_memory(str(archive), str(project))
    assert second["imported_events"] == 0 and second["skipped_events"] > 0
