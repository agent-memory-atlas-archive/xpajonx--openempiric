from __future__ import annotations
import pytest
from pathlib import Path
from oem_knowledge.engine import KnowledgeEngine
from oem_knowledge.runtime.context import _compile_oem_context


@pytest.fixture
def temp_project(tmp_path):
    eng = KnowledgeEngine(tmp_path)
    eng.init_project(str(tmp_path))
    return eng, tmp_path


def test_session_markers_detected_when_present(temp_project):
    engine, tmp_path = temp_project

    # Check both "session start" and "session end"
    res_start = engine.reflection.reflect_session(
        project=str(tmp_path),
        conversation_text="Session start: Let's refactor the search module.",
        session_id="test_start",
    )
    assert res_start["explainability"]["session_markers_detected"] is True

    res_end = engine.reflection.reflect_session(
        project=str(tmp_path),
        conversation_text="We completed everything. Session end.",
        session_id="test_end",
    )
    assert res_end["explainability"]["session_markers_detected"] is True


def test_session_markers_not_detected_when_absent(temp_project):
    engine, tmp_path = temp_project

    res = engine.reflection.reflect_session(
        project=str(tmp_path),
        conversation_text="This is a general chat without any special session markers.",
        session_id="test_absent",
    )
    assert res["explainability"]["session_markers_detected"] is False


def test_runtime_notice_contains_guidelines(temp_project):
    engine, tmp_path = temp_project

    ctx = _compile_oem_context(engine)
    notice = ctx.get("memory_context", "")

    assert "Project memory is already active" in notice
    # Updated: the new instructions use knowledge_read as step 1
    assert "knowledge_read" in notice
