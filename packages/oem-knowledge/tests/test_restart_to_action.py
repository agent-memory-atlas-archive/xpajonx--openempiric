import json
from pathlib import Path
from runpy import run_path

run_restart_to_action_probe = run_path(
    str(Path(__file__).parent / "evals" / "restart_to_action.py")
)["run_restart_to_action_probe"]


def test_restart_to_action_probe(tmp_path):
    result = run_restart_to_action_probe(tmp_path)
    assert result["status"] == "pass"
    assert all(result["checks"].values())
    assert set(result["evidence"]["event_ids"]) == {
        "probe-flow-rights",
        "probe-cost-gate",
        "probe-actionable-failure",
    }


def test_restart_to_action_scorecard_is_json_serializable(tmp_path):
    json.dumps(run_restart_to_action_probe(tmp_path))
