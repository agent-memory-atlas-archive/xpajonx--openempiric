from oem_knowledge.services.reflection import ReflectionService


class _FailingState:
    def __init__(self):
        self.fail = True

    def append_event(self, event, project=None):
        if self.fail:
            raise OSError("injected persistence failure")


def test_structured_metadata_and_durable_types_are_preserved():
    service = ReflectionService()
    warnings = []
    event = service._validate_and_normalize_event(
        {
            "event_type": " Preference ",
            "summary": "keep this",
            "scope": "session",
            "session_id": "sess-1",
            "user_id": "user-1",
            "project_id": "project-1",
            "created_by": "agent",
        },
        warnings,
    )
    assert event["event_type"] == "preference"
    assert event["scope"] == "session"
    assert event["session_id"] == "sess-1"
    assert event["user_id"] == "user-1"
    assert not warnings


def test_inline_validation_does_not_consume_quota():
    service = ReflectionService()
    assert service.add_inline_memory("invalid", "content")["reason"] == "validation"
    assert (
        service.add_inline_memory("observation", "content", scope="invalid")["reason"]
        == "validation"
    )
    assert (
        service.add_inline_memory("observation", "content", scope="session")["reason"]
        == "validation"
    )
    assert getattr(service, "_inline_memory_count", 0) == 0


def test_inline_persistence_failure_does_not_consume_quota():
    state = _FailingState()
    service = ReflectionService(type("Engine", (), {"state": state})())
    evidence = "This evidence is long enough to pass."

    failed = service.add_inline_memory(
        "observation", "retry this memory", evidence=evidence
    )

    assert failed["status"] == "error"
    assert failed["reason"] == "persist_failed"
    assert getattr(service, "_inline_memory_count", 0) == 0

    state.fail = False
    succeeded = service.add_inline_memory(
        "observation", "retry this memory", evidence=evidence
    )

    assert succeeded["status"] == "success"
    assert service._inline_memory_count == 1


def test_inline_quota_is_scoped_to_project_and_session():
    service = ReflectionService()
    evidence = "This evidence is long enough to pass."
    for index in range(20):
        result = service.add_inline_memory(
            "observation",
            f"session A memory {index}",
            evidence=evidence,
            session_id="A",
            project="/tmp/project-a",
        )
        assert result["status"] == "success"
    assert (
        service.add_inline_memory(
            "observation",
            "session A extra",
            evidence=evidence,
            session_id="A",
            project="/tmp/project-a",
        )["reason"]
        == "rate_limit"
    )
    assert (
        service.add_inline_memory(
            "observation",
            "session B memory",
            evidence=evidence,
            session_id="B",
            project="/tmp/project-a",
        )["status"]
        == "success"
    )


def test_direct_service_mixed_scope_quota_fallback_is_session_scoped():
    service = ReflectionService()
    evidence = "This evidence is long enough to pass."
    for index in range(20):
        result = service.add_inline_memory(
            "observation",
            f"project memory {index}",
            evidence=evidence,
            session_id="same-session",
            project="/tmp/project-a",
        )
        assert result["status"] == "success"

    session_result = service.add_inline_memory(
        "observation",
        "session memory over quota",
        scope="session",
        evidence=evidence,
        session_id="same-session",
        project="/tmp/project-a",
    )
    assert session_result["status"] == "rejected"
    assert session_result["reason"] == "rate_limit"

    different_session = service.add_inline_memory(
        "observation",
        "different session memory",
        scope="session",
        evidence=evidence,
        session_id="different-session",
        project="/tmp/project-a",
    )
    assert different_session["status"] == "success"
