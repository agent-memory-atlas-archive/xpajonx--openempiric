import json
from oem_knowledge.engine import KnowledgeEngine
from oem_knowledge.runtime.recovery import build_markdown_report, parse_markdown_report


def _project(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    KnowledgeEngine(project).init_project(str(project))
    return project


def _event(project, event_id, candidates=None, concept=None):
    event = {
        "event_id": event_id,
        "timestamp": "2026-09-12T00:00:00Z",
        "project": str(project),
        "session_id": "capture-session",
        "event_type": "observation",
        "summary": "A durable summary",
        "evidence": "Durable evidence",
        "confidence": 4,
        "source": "agent_structured",
        "schema_version": 1,
    }
    if candidates is not None:
        event["concept_candidates"] = candidates
    if concept is not None:
        event["concept"] = concept
    return event


def _names(registry):
    return {value["canonical_name"] for value in registry.values()}


def test_reflection_and_report_preserve_candidates(tmp_path):
    project = _project(tmp_path)
    engine = KnowledgeEngine(project)
    result = engine.reflection.extract_session_events(
        project=str(project),
        conversation_text="",
        session_id="capture-session",
        events=[
            _event(project, "empty", []),
            _event(project, "multi", ["first", "second"]),
        ],
        extraction_mode="structured",
    )
    assert result["status"] == "success"
    canonical = {event["event_id"]: event for event in result["canonical_events"]}
    assert canonical["empty"]["concept_candidates"] == []
    assert canonical["multi"]["concept_candidates"] == ["first", "second"]
    assert canonical["empty"]["concept"] == ""
    assert canonical["multi"]["concept"] == "first"
    assert all(
        event.get("concept") != "General Learning"
        for event in result["knowledge_events"] + result["canonical_events"]
    )

    report = build_markdown_report(
        "2026-09-12",
        "project",
        list(canonical.values()) + [_event(project, "legacy", None, "legacy-concept")],
    )
    parsed = parse_markdown_report(report)
    parsed_events = {event["event_id"]: event for event in parsed["events"]}
    assert parsed_events["empty"]["concept_candidates"] == []
    assert parsed_events["multi"]["concept_candidates"] == ["first", "second"]
    assert parsed_events["empty"]["concept"] == ""
    assert parsed_events["multi"]["concept"] == "first"
    assert parsed_events["legacy"]["concept"] == "legacy-concept"


def test_materialization_skips_unassigned_and_ambiguous(tmp_path):
    project = _project(tmp_path)
    engine = KnowledgeEngine(project)
    events = [
        _event(project, "modern-empty", []),
        _event(project, "modern-multi", ["first", "second"]),
        _event(project, "modern-single", ["assigned-concept"]),
        _event(project, "legacy-nonblank", None, "legacy-concept"),
        _event(project, "legacy-blank", None, ""),
    ]
    sessions = engine._sessions_dir(str(project))
    sessions.mkdir(parents=True, exist_ok=True)
    (sessions / "capture.md").write_text(
        build_markdown_report("2026-09-12", "project", events), encoding="utf-8"
    )
    result = engine.materialization.materialize_concepts(str(project))
    assert result["status"] == "success"
    assert result["skipped_unassigned_events"] == 2
    assert result["skipped_ambiguous_events"] == 1
    details = result["skipped_unassigned_event_details"]
    assert len(details) == 3
    assert sorted(detail["reason"] for detail in details) == [
        "ambiguous_concept_candidates",
        "unassigned_no_concept",
        "unassigned_no_concept_candidates",
    ]
    assert all(detail["action"] == "skipped" for detail in details)
    assert result["skipped_unassigned_events"] + result[
        "skipped_ambiguous_events"
    ] == len(details)
    registry = engine.state._load_registry(str(project))
    assert {"assigned-concept", "legacy-concept"} <= _names(registry)
    assert not {"general-learning", "first", "second"} & _names(registry)
    skipped = {detail["event_id"] for detail in details}
    assert not skipped & {
        event_id
        for value in registry.values()
        for event_id in value.get("source_event_ids", [])
    }
    second = engine.materialization.materialize_concepts(str(project))
    assert second["status"] == "success"
    registry2 = engine.state._load_registry(str(project))
    assert len(registry2) == len(registry)
    assert all(
        len(value.get("source_event_ids", []))
        == len(set(value.get("source_event_ids", [])))
        for value in registry2.values()
    )


def test_rebuild_preserves_event_log_and_skips_invalid_candidates(tmp_path):
    project = _project(tmp_path)
    engine = KnowledgeEngine(project)
    events = [
        _event(project, "modern-empty", []),
        _event(project, "modern-multi", ["first", "second"]),
        _event(project, "modern-single", ["assigned-concept"]),
        _event(project, "legacy-nonblank", None, "legacy-concept"),
        _event(project, "legacy-blank", None, ""),
    ]
    path = engine._events_path(str(project))
    path.write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
    )
    before = path.read_bytes()
    result = engine.state.rebuild_registry(str(project))
    assert result["status"] == "success"
    assert result["skipped_unassigned_events"] == 2
    assert result["skipped_ambiguous_events"] == 1
    assert len(result["skipped_unassigned_event_details"]) == 3
    registry = engine.state._load_registry(str(project))
    assert {"assigned-concept", "legacy-concept"} <= _names(registry)
    assert not {"general-learning", "first", "second"} & _names(registry)
    assert path.read_bytes() == before
    skipped = {
        detail["event_id"] for detail in result["skipped_unassigned_event_details"]
    }
    assert not skipped & {
        event_id
        for value in registry.values()
        for event_id in value.get("source_event_ids", [])
    }
