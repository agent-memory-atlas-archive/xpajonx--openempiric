import json
import argparse
from datetime import datetime, timezone, timedelta
from pathlib import Path

import pytest

from oem_knowledge.runtime.working_set import (
    CheckpointValidationError,
    checkpoint_readiness,
    create_checkpoint,
    list_checkpoints,
    load_working_set,
    restore_checkpoint,
    save_working_set,
    update_working_set,
)


def test_checkpoint_readiness_requires_goal_and_next_action():
    assert checkpoint_readiness({"goal": " g ", "next_action": " n "}) == (
        "resume_ready",
        [],
    )
    assert checkpoint_readiness({"goal": " g "}) == ("incomplete", ["next_action"])
    assert checkpoint_readiness({}) == ("incomplete", ["goal", "next_action"])
    assert checkpoint_readiness({"goal": " ", "next_action": " "}) == (
        "incomplete",
        ["goal", "next_action"],
    )


def test_automatic_incomplete_checkpoint_is_reported(tmp_path):
    from oem_knowledge.runtime.working_set import create_checkpoint, list_checkpoints

    create_checkpoint("automatic", project=tmp_path)
    listed = list_checkpoints(tmp_path)
    assert listed and listed[-1]["checkpoint_status"] == "incomplete"
    assert listed[-1]["missing_fields"] == ["goal", "next_action"]
    raw = json.loads(Path(listed[-1]["path"]).read_text())
    assert "checkpoint_status" not in raw
    assert "missing_fields" not in raw


def test_manual_checkpoint_requires_resume_fields_and_reports_ready(tmp_path):
    with pytest.raises(CheckpointValidationError) as exc:
        create_checkpoint("manual", project=tmp_path, require_resume_ready=True)
    assert exc.value.missing_fields == ["goal", "next_action"]
    with pytest.raises(CheckpointValidationError) as exc:
        create_checkpoint(
            "manual", project=tmp_path, goal="goal", require_resume_ready=True
        )
    assert exc.value.missing_fields == ["next_action"]
    path = create_checkpoint(
        "manual",
        project=tmp_path,
        goal="goal",
        next_action="next",
        require_resume_ready=True,
    )
    assert path is not None
    raw = json.loads(path.read_text())
    assert "checkpoint_status" not in raw and "missing_fields" not in raw
    listed = list_checkpoints(tmp_path)[-1]
    assert listed["checkpoint_status"] == "resume_ready"
    assert listed["missing_fields"] == []
    assert listed["next_action"] == "next"


def _seed_checkpoint(tmp_path, **overrides):
    root = str(tmp_path.resolve())
    data = {
        "version": 1,
        "workspace_root": root,
        "goal": "goal",
        "next_action": "next",
        "active_work_item": "item",
        "active_task": "task",
        "active_topic": "topic",
        "active_files": [],
        "active_concepts": [],
        "active_memory_ids": [],
        "blocked_by": [],
        "open_questions": [],
        "completed_items": [],
        "decisions": [],
        "updated_at": "2030-01-01T00:00:00Z",
        "checkpoint_reason": "manual",
    }
    data.update(overrides)
    directory = tmp_path / ".oem" / "state" / "checkpoints"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "checkpoint_seed.json"
    path.write_text(json.dumps(data))
    return path


def test_restore_legacy_checkpoint_and_rejects_identity_and_paths(tmp_path):
    update_working_set(project=tmp_path, active_work_item="live")
    path = _seed_checkpoint(tmp_path, active_work_item="restored")
    assert restore_checkpoint(path.name, tmp_path)
    assert load_working_set(tmp_path).active_work_item == "restored"
    for entry in ("../outside.txt", str((tmp_path.parent / "outside.txt").resolve())):
        update_working_set(project=tmp_path, active_work_item="unchanged")
        invalid_path = _seed_checkpoint(tmp_path, active_files=[entry])
        assert not restore_checkpoint(invalid_path.name, tmp_path)
        assert load_working_set(tmp_path).active_work_item == "unchanged"
    update_working_set(project=tmp_path, active_work_item="unchanged")
    wrong_root_path = _seed_checkpoint(
        tmp_path, workspace_root=str((tmp_path.parent / "other-workspace").resolve())
    )
    assert not restore_checkpoint(wrong_root_path.name, tmp_path)
    assert load_working_set(tmp_path).active_work_item == "unchanged"
    outside = tmp_path.parent / "escape-target"
    outside.mkdir(exist_ok=True)
    link = tmp_path / "escape"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("symlink creation unsupported")
    symlink_path = _seed_checkpoint(tmp_path, active_files=["escape/file.txt"])
    assert not restore_checkpoint(symlink_path.name, tmp_path)
    assert load_working_set(tmp_path).active_work_item == "unchanged"


def test_restore_stale_requires_force_but_not_for_bypass(tmp_path):
    update_working_set(project=tmp_path, active_work_item="live")
    path = _seed_checkpoint(
        tmp_path, active_work_item="old", updated_at="2020-01-01T00:00:00Z"
    )
    ws = load_working_set(tmp_path)
    ws.updated_at = (
        datetime(2030, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=10)
    ).isoformat()
    save_working_set(ws, tmp_path)
    assert not restore_checkpoint(path.name, tmp_path)
    assert restore_checkpoint(path.name, tmp_path, force=True)
    assert load_working_set(tmp_path).active_work_item == "old"


def test_mcp_contract_and_parser(tmp_path):
    from oem_knowledge.tools.checkpoint import (
        oem_checkpoint_create,
        oem_checkpoint_list,
    )

    result = json.loads(oem_checkpoint_create(project=str(tmp_path), goal="goal"))
    assert result["code"] == "missing_fields"
    assert result["missing_fields"] == ["next_action"]
    update_working_set(project=tmp_path, goal="goal", next_action="next")
    oem_checkpoint_create(project=str(tmp_path))
    listed = json.loads(oem_checkpoint_list(project=str(tmp_path)))
    ready = listed["checkpoints"][0]
    assert ready["checkpoint_status"] == "resume_ready"
    assert ready["missing_fields"] == [] and ready["next_action"] == "next"
    from oem_knowledge.cli.parser import _setup_parser

    args = _setup_parser().parse_args(
        [
            "checkpoint",
            "create",
            "--goal",
            "g",
            "--active-task",
            "t",
            "--next-action",
            "n",
        ]
    )
    assert (args.goal, args.active_task, args.next_action) == ("g", "t", "n")
    args = _setup_parser().parse_args(["checkpoint", "restore", "name", "--force"])
    assert args.target == "name" and args.force is True


def test_mcp_manual_missing_fields_error(tmp_path):
    from oem_knowledge.tools.checkpoint import oem_checkpoint_create

    result = json.loads(oem_checkpoint_create(project=str(tmp_path)))
    assert result["code"] == "missing_fields"
    assert result["missing_fields"] == ["goal", "next_action"]


def test_checkpoint_cli_create_forwards_arguments_and_json(
    monkeypatch, tmp_path, capsys
):
    from oem_knowledge.cli.commands import checkpoint as checkpoint_command
    from oem_knowledge.cli.parser import _setup_parser

    checkpoint_path = tmp_path / "known-checkpoint.json"
    calls = {}

    def fake_create_checkpoint(**kwargs):
        calls.update(kwargs)
        return checkpoint_path

    monkeypatch.setattr(
        "oem_knowledge.runtime.working_set.create_checkpoint", fake_create_checkpoint
    )
    args = _setup_parser().parse_args(
        [
            "checkpoint",
            "create",
            "--goal",
            "G",
            "--active-task",
            "T",
            "--next-action",
            "N",
            "--project",
            "P",
            "--json",
        ]
    )
    assert isinstance(args, argparse.Namespace)
    checkpoint_command.run_checkpoint_command(args)

    assert calls == {
        "reason": "manual",
        "project": "P",
        "goal": "G",
        "active_task": "T",
        "next_action": "N",
        "require_resume_ready": True,
    }
    payload = json.loads(capsys.readouterr().out)
    assert payload == {"success": True, "checkpoint_path": str(checkpoint_path)}


def test_checkpoint_cli_restore_forwards_arguments_and_json(monkeypatch, capsys):
    from oem_knowledge.cli.commands import checkpoint as checkpoint_command
    from oem_knowledge.cli.parser import _setup_parser

    calls = {}

    def fake_restore_checkpoint(target, project, *, force):
        calls.update(target=target, project=project, force=force)
        return True

    monkeypatch.setattr(
        "oem_knowledge.runtime.working_set.restore_checkpoint", fake_restore_checkpoint
    )
    args = _setup_parser().parse_args(
        ["checkpoint", "restore", "TARGET", "--project", "P", "--force", "--json"]
    )
    checkpoint_command.run_checkpoint_command(args)

    assert calls == {"target": "TARGET", "project": "P", "force": True}
    assert json.loads(capsys.readouterr().out) == {
        "success": True,
        "target": "TARGET",
    }


def test_checkpoint_cli_list_forwards_project_and_json(monkeypatch, capsys):
    from oem_knowledge.cli.commands import checkpoint as checkpoint_command
    from oem_knowledge.cli.parser import _setup_parser

    checkpoints = [{"name_id": "checkpoint-1", "checkpoint_reason": "manual"}]
    calls = {}

    def fake_list_checkpoints(project):
        calls["project"] = project
        return checkpoints

    monkeypatch.setattr(
        "oem_knowledge.runtime.working_set.list_checkpoints", fake_list_checkpoints
    )
    args = _setup_parser().parse_args(
        ["checkpoint", "list", "--project", "P", "--json"]
    )
    checkpoint_command.run_checkpoint_command(args)

    assert calls == {"project": "P"}
    assert json.loads(capsys.readouterr().out) == checkpoints
