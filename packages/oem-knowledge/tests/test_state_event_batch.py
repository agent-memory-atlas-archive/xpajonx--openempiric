import json

from oem_knowledge.engine import KnowledgeEngine
from oem_knowledge.models import KnowledgeEvent


def _event(event_id: str, summary: str) -> KnowledgeEvent:
    return KnowledgeEvent(
        event_id=event_id,
        timestamp="2026-01-01T00:00:00Z",
        project="batch-test",
        event_type="decision",
        summary=summary,
        evidence="A deterministic batch regression test.",
        source="test",
    )


def test_append_events_deduplicates_events_within_batch(tmp_path):
    engine = KnowledgeEngine(project_path=tmp_path)
    engine.init_project(str(tmp_path))

    duplicate = _event("event-duplicate", "Keep one duplicate")
    distinct = _event("event-distinct", "Keep the distinct event")
    engine.state.append_events([duplicate, duplicate, distinct], project=str(tmp_path))

    events_path = engine._events_path(str(tmp_path))
    records = [json.loads(line) for line in events_path.read_text().splitlines()]
    assert [record["event_id"] for record in records] == [
        "event-duplicate",
        "event-distinct",
    ]
