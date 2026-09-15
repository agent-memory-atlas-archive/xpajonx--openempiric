from __future__ import annotations

import tempfile
import shutil
import json
from pathlib import Path
import pytest
from unittest.mock import patch, MagicMock

from oem_knowledge.engine import KnowledgeEngine, OEM_DIR
from oem_knowledge.cli import run_agent


@pytest.fixture
def tmp_proj():
    d = tempfile.mkdtemp()
    yield d
    shutil.rmtree(d)


@pytest.fixture
def mock_home(tmp_proj, monkeypatch):
    fake_home = Path(tmp_proj) / "fake_home"
    fake_home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: fake_home)
    return fake_home


def test_oem_runtime_context_injection(tmp_proj, mock_home):
    eng = KnowledgeEngine(tmp_proj)
    eng.init_project(tmp_proj)

    # 1. Seed local registry
    registry = eng.state._load_registry(tmp_proj)
    registry["concept_001"] = {
        "concept_id": "concept_001",
        "canonical_name": "database-guidelines",
        "status": "canonical",
        "confidence": 4,
        "evidence_count": 5,
    }
    eng.state._save_registry(registry, tmp_proj)

    concepts_dir = Path(tmp_proj) / OEM_DIR / "wiki"
    wiki_file = concepts_dir / "concept_001.md"
    wiki_file.write_text(
        "---\nstatus: canonical\n---\n# Database Guidelines\nUse PostgreSQL for storage.",
        encoding="utf-8",
    )

    # 2. Seed events
    eng.state._append_event(
        {
            "event_id": "dec-1",
            "timestamp": "2026-06-03T12:00:00Z",
            "project": tmp_proj,
            "session_id": "session-1",
            "event_type": "decision",
            "concept_candidates": ["database"],
            "summary": "Use PostgreSQL",
            "evidence": "Use PostgreSQL for storage.",
            "confidence": 1,
            "source": "chat",
            "schema_version": 1,
        },
        tmp_proj,
    )

    eng.state._append_event(
        {
            "event_id": "fail-1",
            "timestamp": "2026-06-03T12:05:00Z",
            "project": tmp_proj,
            "session_id": "session-1",
            "event_type": "failure",
            "concept_candidates": ["database"],
            "summary": "Connection timeout",
            "evidence": "Do not set timeout too low.",
            "confidence": 1,
            "source": "chat",
            "schema_version": 1,
        },
        tmp_proj,
    )

    # 3. Seed handoff for open questions
    handoff_file = Path(tmp_proj) / OEM_DIR / "session-handoff.md"
    handoff_file.write_text(
        "# Session Handoff\n\n## Next Action\nImplement security keys.\n",
        encoding="utf-8",
    )

    # 4. Create dummy plugins folder in fake home and mock valid configuration
    opencode_dir = mock_home / ".config" / "opencode"
    plugins_dir = opencode_dir / "plugins"
    plugins_dir.mkdir(parents=True)
    jsonc_file = opencode_dir / "opencode.jsonc"
    jsonc_file.write_text(
        json.dumps({"mcp": {"openempiric": {"type": "local", "command": "oem"}}}),
        encoding="utf-8",
    )

    # 5. Mock subprocess.run and capture context file state
    captured_paths = {}

    with patch("subprocess.run") as mock_run:

        def capture_context(*args, **kwargs):
            context_file = Path(kwargs["env"]["OEM_RUNTIME_CONTEXT_PATH"])
            captured_paths.update(kwargs["env"])
            assert context_file.exists()
            with open(context_file) as f:
                oem = json.load(f)

            assert len(oem["active_concepts"]) == 1
            assert oem["active_concepts"][0]["id"] == "concept_001"
            assert oem["active_concepts"][0]["name"] == "database-guidelines"
            assert (
                oem["active_concepts"][0]["description"]
                == "Use PostgreSQL for storage."
            )

            assert oem["recent_decisions"] == ["Use PostgreSQL for storage."]
            assert oem["relevant_failures"] == ["Do not set timeout too low."]
            assert oem["last_topic"] == "Implement security keys."
            assert oem["open_questions"] == []

        mock_run.side_effect = capture_context
        with patch(
            "oem_knowledge.runtime.readiness.check_opencode_config_valid",
            return_value=("success", ""),
        ):
            run_agent("opencode", eng)
    assert not Path(captured_paths["OEM_RUNTIME_CONTEXT_PATH"]).exists()
    assert not Path(captured_paths["OEM_TEMP_INSTRUCTIONS"]).exists()

    # 6. Verify cleanup - transient files should be removed
