import json

from oem_knowledge.runtime.context import _compile_oem_context


class State:
    def __init__(self, events=None):
        self.events = events or []

    def load_registry(self):
        return {}

    def load_events(self, include_user=True):
        return self.events


class Engine:
    def __init__(self, state=None):
        self.state = state or State()
        self.calls = []
        self.search = Search(self)

    def restore_session_state(self):
        return {
            "active_task": "fix adapter timeout",
            "active_topic": "runtime retrieval",
        }

    def search(self, query, **kwargs):
        self.calls.append((query, kwargs))
        return []

    def _concepts_dir(self):
        return __import__("pathlib").Path("/tmp")


class Search:
    def __init__(self, engine):
        self.engine = engine

    def search(self, query, **kwargs):
        return self.engine.search(query, **kwargs)


def ranked(event_id=None, source_path=None, ident="x", scope="project", score=5):
    row = {
        "id": ident,
        "document": "adapter timeout fix",
        "final_score": score,
        "ranking_boosts": {"topic_match": 1},
        "memory_type": "failure",
        "scope": scope,
    }
    if event_id:
        row["event_id"] = event_id
    if source_path:
        row["source_path"] = source_path
    return row


def test_derived_query_override_and_flags():
    engine = Engine()
    context = _compile_oem_context(
        engine, retriever=lambda q, k: [ranked(source_path="x.py")]
    )
    assert context["task_relevant_memories"][0]["snippet"] == "adapter timeout fix"
    captured = {}
    engine.search.search = lambda query, **kwargs: (
        captured.update(query=query, kwargs=kwargs) or []
    )
    _compile_oem_context(engine, task_query="explicit alpha beta")
    assert captured["query"] == "explicit alpha beta"
    assert captured["kwargs"] == {
        "k": 10,
        "record_references": False,
        "auto_index": False,
        "record_metrics": False,
    }


def test_no_meaningful_query_and_dedupe_citations_and_scope_labels():
    engine = Engine(
        State(
            [
                {"event_type": "failure", "evidence": "bad", "scope": "user"},
                {"event_type": "decision", "evidence": "ok", "scope": "session"},
            ]
        )
    )
    called = []
    assert (
        _compile_oem_context(
            engine,
            task_query="the project",
            retriever=lambda q, k: called.append(1) or [],
        )["task_relevant_memories"]
        == []
    )
    assert not called
    rows = [
        ranked(event_id="e", ident="a"),
        ranked(event_id="e", ident="b"),
        ranked(source_path="a.py", ident="c"),
        ranked(ident="d"),
    ]
    result = _compile_oem_context(
        engine, task_query="adapter timeout", retriever=lambda q, k: rows
    )
    memories = result["task_relevant_memories"]
    assert len(memories) == 3 and memories[0]["citation"] == "event:e"
    assert "[User memory] bad" in result["relevant_failures"]
    assert "[User preference]" not in " ".join(result["relevant_failures"])
    assert "[Session memory] ok" in result["recent_decisions"]
    assert len(json.dumps(memories)) <= 6000
