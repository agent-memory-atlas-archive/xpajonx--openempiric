from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from oem_knowledge.engine import KnowledgeEngine
from oem_knowledge.preflight.models import PreflightMatch, PreflightResult


def _snapshot(root: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }


def test_preflight_without_audit_is_read_only(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    engine = KnowledgeEngine(project)
    engine.init_project(str(project))
    before = _snapshot(project / ".oem")

    result = PreflightResult(
        status="ok",
        operation="run_preflight",
        project_root=str(project),
        memory_root=str(project / ".oem"),
        task="fix adapter timeout",
        decision="required",
        reason="test",
        matched_concepts=[
            PreflightMatch(
                kind="concept",
                id="concept_adapter",
                title="Adapter",
                score=8.0,
                reason="test",
            )
        ],
    )

    with patch("oem_knowledge.preflight.run_preflight", return_value=result) as run:
        with patch.object(engine.state, "record_concept_references") as references:
            output = engine.preflight(
                "fix adapter timeout",
                project=str(project),
                session_id="no-write",
                write_audit=False,
            )

    assert run.call_args.kwargs["write_audit"] is False
    references.assert_not_called()
    assert output["decision"] == "required"
    assert output["status"] == "success"
    assert _snapshot(project / ".oem") == before


def test_real_preflight_without_audit_is_read_only(tmp_path: Path) -> None:
    project = tmp_path / "real-project"
    project.mkdir()
    engine = KnowledgeEngine(project)
    engine.init_project(str(project))
    before = _snapshot(project / ".oem")
    search_calls: list[dict] = []

    def search(_query: str, **kwargs):
        search_calls.append(kwargs)
        return []

    with patch.object(engine.search, "search", side_effect=search):
        output = engine.preflight(
            "deterministic no-match task",
            project=str(project),
            session_id="no-write-real",
            write_audit=False,
        )

    assert search_calls
    assert all(
        {
            "record_references": call["record_references"],
            "auto_index": call["auto_index"],
            "record_metrics": call["record_metrics"],
        }
        == {
            "record_references": False,
            "auto_index": False,
            "record_metrics": False,
        }
        for call in search_calls
    )
    assert isinstance(output, dict)
    assert output["status"] in {"success", "blocked", "error"}
    assert _snapshot(project / ".oem") == before
