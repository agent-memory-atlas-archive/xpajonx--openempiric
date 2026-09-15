import json
from pathlib import Path
from runpy import run_path

run_probe = run_path(
    str(Path(__file__).parent / "evals" / "scope_identity_quota_export.py")
)["run_scope_identity_quota_export_probe"]


def test_scope_identity_quota_export_probe(tmp_path):
    result = run_probe(tmp_path)
    assert result["status"] == "pass"
    assert all(result["checks"].values())
    json.dumps(result)
