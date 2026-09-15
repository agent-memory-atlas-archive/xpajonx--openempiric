import pytest
import shutil
import sys
from pathlib import Path
from unittest.mock import patch
from oem_knowledge.cli.parser import _setup_parser
from oem_knowledge.cli.commands.session import run_session_command
from oem_knowledge.engine import KnowledgeEngine


@pytest.fixture
def temp_project(tmp_path):
    project_dir = tmp_path / "test_project"
    project_dir.mkdir()
    engine = KnowledgeEngine(project_dir)
    engine.init_project(str(project_dir))
    yield project_dir
    shutil.rmtree(project_dir)


def test_cli_session_end_verbose_prints_phase_progress(temp_project, capsys):
    parser = _setup_parser()
    args = parser.parse_args(
        [
            "session-end",
            "--project",
            str(temp_project),
            "--chat",
            "decision: test verbose output",
            "--verbose",
        ]
    )
    run_session_command(args)
    captured = capsys.readouterr()
    assert "[session] load_state" in captured.out
    assert "[session] reflection" in captured.out
    assert "[session] append_events" in captured.out
    assert "[session] materialization" in captured.out
    assert "[session] search_index" in captured.out
    assert "[session] write_report" in captured.out
    assert "[session] done in" in captured.out


def test_cli_session_end_no_index_skips_search_index(temp_project):
    parser = _setup_parser()
    args = parser.parse_args(
        [
            "session-end",
            "--project",
            str(temp_project),
            "--chat",
            "decision: test no index option",
            "--no-index",
        ]
    )
    with patch.object(
        KnowledgeEngine,
        "session_commit",
        wraps=KnowledgeEngine(temp_project).session_commit,
    ) as mock_commit:
        try:
            run_session_command(args)
        except SystemExit:
            pass
        mock_commit.assert_called_once()
        assert mock_commit.call_args[1]["update_index"] is False


@pytest.mark.parametrize("verbose", [False, True])
def test_cli_session_end_indexing_partial_uses_indexing_failed_step(
    temp_project, capsys, verbose
):
    parser = _setup_parser()
    cli_args = [
        "session-end",
        "--project",
        str(temp_project),
        "--chat",
        "decision: indexing timed out",
    ]
    if verbose:
        cli_args.append("--verbose")
    args = parser.parse_args(cli_args)
    result = {
        "status": "partial",
        "failed_step": "indexing",
        "phase_timings": {"total": 1.25},
        "report_path": None,
        "materialized_log": [],
        "explainability": {},
    }

    with patch.object(KnowledgeEngine, "session_commit", return_value=result):
        run_session_command(args)

    output = capsys.readouterr().out
    if verbose:
        assert (
            "partial success: canonical memory saved; search index needs rebuild"
            in output
        )
    else:
        assert "Search indexing skipped after budget." in output
        assert f"Run `oem index --project {temp_project}`." in output


def test_cli_session_end_negative_index_budget_rejected(temp_project, capsys):
    parser = _setup_parser()
    args = parser.parse_args(
        [
            "session-end",
            "--project",
            str(temp_project),
            "--chat",
            "test negative budget",
            "--index-budget-seconds",
            "-5",
        ]
    )
    with pytest.raises(SystemExit) as excinfo:
        run_session_command(args)
    assert excinfo.value.code != 0
    captured = capsys.readouterr()
    assert "must be non-negative" in captured.out


def test_cli_session_end_no_index_and_index_budget_conflict_rejected(
    temp_project, capsys
):
    parser = _setup_parser()
    args = parser.parse_args(
        [
            "session-end",
            "--project",
            str(temp_project),
            "--chat",
            "test conflict",
            "--no-index",
            "--index-budget-seconds",
            "5",
        ]
    )
    with pytest.raises(SystemExit) as excinfo:
        run_session_command(args)
    assert excinfo.value.code != 0
    captured = capsys.readouterr()
    assert "Cannot specify both --no-index and --index-budget-seconds" in captured.out


def test_session_end_command_unlinks_active_session(temp_project):
    import json

    engine = KnowledgeEngine(temp_project)
    start_res = engine.session_start(project=temp_project)
    session_file = temp_project / ".oem" / "state" / "active_session.json"
    assert session_file.exists()
    assert start_res["session_id"]

    parser = _setup_parser()
    args = parser.parse_args(
        [
            "session-end",
            "--project",
            str(temp_project),
            "--chat",
            "decision: commit to the session-end cleanup plan",
            "--no-index",
        ]
    )
    run_session_command(args)

    assert not session_file.exists()
