from __future__ import annotations

import json
import sys
import threading
from pathlib import Path
from unittest.mock import patch, MagicMock

from oem_knowledge.cli import main
from oem_knowledge.engine import KnowledgeEngine
from oem_knowledge.runtime.commit_pipeline import CommitPipeline
from oem_knowledge.runtime.session import SessionState
from oem_knowledge.runtime.runner import _auto_recover_stale_session
from oem_knowledge.storage.session_files import SessionFiles


def test_session_start_rejects_malformed_active_session(tmp_path):
    engine = KnowledgeEngine(project_path=tmp_path)
    engine.init_project(str(tmp_path))
    active_session_file = tmp_path / ".oem" / "state" / "active_session.json"
    active_session_file.write_text("{invalid json", encoding="utf-8")

    result = engine.session_start(str(tmp_path))

    assert result["status"] == "error"
    assert active_session_file.read_text(encoding="utf-8") == "{invalid json"


def test_unlink_active_session_checks_expected_session_id(tmp_path):
    engine = KnowledgeEngine(project_path=tmp_path)
    engine.init_project(str(tmp_path))
    session_files = SessionFiles(engine)
    active_session_file = tmp_path / ".oem" / "state" / "active_session.json"
    state = SessionState.create(
        session_id="owned-session",
        agent="opencode",
        project=str(tmp_path),
        transcript_path=str(tmp_path / "transcript.md"),
        context_path=str(tmp_path / "context.json"),
        temp_instructions=str(tmp_path / "instructions.md"),
    )
    state.save(active_session_file)

    session_files.unlink_active_session(
        str(tmp_path), expected_session_id="other-session"
    )
    assert active_session_file.exists()

    session_files.unlink_active_session(
        str(tmp_path), expected_session_id="owned-session"
    )
    assert not active_session_file.exists()


def test_stale_recovery_does_not_remove_replaced_marker(tmp_path, monkeypatch):
    harness = tmp_path / ".oem"
    active_session_file = harness / "state" / "active_session.json"
    active_session_file.parent.mkdir(parents=True)
    transcript = tmp_path / "transcript.md"
    transcript.write_text("captured session", encoding="utf-8")
    state = SessionState.create(
        session_id="stale-session",
        agent="opencode",
        project=str(tmp_path),
        transcript_path=str(transcript),
        context_path=str(tmp_path / "context.json"),
        temp_instructions=str(tmp_path / "instructions.md"),
    )
    state.save(active_session_file)

    engine = MagicMock()
    engine._resolve_harness.return_value = harness
    replacement = SessionState.create(
        session_id="new-session",
        agent="opencode",
        project=str(tmp_path),
        transcript_path=str(tmp_path / "new-transcript.md"),
        context_path=str(tmp_path / "new-context.json"),
        temp_instructions=str(tmp_path / "new-instructions.md"),
    )

    def replace_marker(*args, **kwargs):
        replacement.save(active_session_file)
        return {"report_path": "report.md", "canonical_events": []}

    engine._session_end_unlocked.side_effect = replace_marker
    engine.state.record_outcome.return_value = None
    adapter = MagicMock()
    adapter.parse_transcript.return_value = "captured session"
    monkeypatch.setattr("oem_knowledge.adapters.get_adapter", lambda *args: adapter)

    _auto_recover_stale_session(engine, str(tmp_path))

    assert SessionState.load(active_session_file).session_id == "new-session"


def test_session_start_save_failure_returns_error(tmp_path, monkeypatch):
    engine = KnowledgeEngine(project_path=tmp_path)
    engine.init_project(str(tmp_path))

    def fail_save(self, path):
        raise OSError("save failed")

    monkeypatch.setattr(SessionState, "save", fail_save)
    result = engine.session_start(str(tmp_path))

    assert result["status"] == "error"
    assert not (tmp_path / ".oem" / "state" / "active_session.json").exists()


def test_session_start_serializes_concurrent_state_creation(tmp_path, monkeypatch):
    first_save_paused = threading.Event()
    release_first_save = threading.Event()
    second_save_entered = threading.Event()
    save_count = 0
    save_count_lock = threading.Lock()
    original_save = SessionState.save

    def gated_save(self, path):
        nonlocal save_count
        with save_count_lock:
            save_count += 1
            current_save = save_count
        result = original_save(self, path)
        if current_save == 1:
            first_save_paused.set()
            assert release_first_save.wait(timeout=5)
        else:
            second_save_entered.set()
        return result

    monkeypatch.setattr(SessionState, "save", gated_save)
    first_engine = KnowledgeEngine(project_path=tmp_path)
    second_engine = KnowledgeEngine(project_path=tmp_path)
    first_engine.init_project(str(tmp_path))
    results = []
    errors = []

    def start(engine):
        try:
            results.append(engine.session_start(str(tmp_path)))
        except Exception as exc:
            errors.append(exc)

    first_thread = threading.Thread(target=start, args=(first_engine,))
    first_thread.start()
    assert first_save_paused.wait(timeout=5)

    second_thread = threading.Thread(target=start, args=(second_engine,))
    second_thread.start()
    assert not second_save_entered.wait(timeout=0.2)
    assert second_thread.is_alive()

    release_first_save.set()
    first_thread.join(timeout=5)
    second_thread.join(timeout=5)
    assert not first_thread.is_alive()
    assert not second_thread.is_alive()
    assert errors == []
    assert len(results) == 2
    assert all(result["status"] == "success" for result in results)
    assert results[0]["session_id"] == results[1]["session_id"]

    active_session = json.loads(
        (tmp_path / ".oem" / "state" / "active_session.json").read_text(
            encoding="utf-8"
        )
    )
    assert active_session["session_id"] == results[0]["session_id"]


def test_session_start_forwards_locked_recovery(tmp_path, monkeypatch):
    engine = KnowledgeEngine(project_path=tmp_path)
    engine.init_project(str(tmp_path))
    pipeline = CommitPipeline(tmp_path / ".oem")
    pipeline.intent_log.write_intent("materialize")
    captured = []

    def fake_recover(self, events_path=None, user_path=None, *, _locked=False):
        captured.append(_locked)
        self.intent_log.intent_path.unlink()
        return {
            "recovered": True,
            "action": "events_committed",
            "warning": None,
        }

    monkeypatch.setattr(CommitPipeline, "recover_from_crash", fake_recover)
    result = engine.session_start(str(tmp_path))

    assert result["status"] == "success"
    assert captured == [True]


def test_session_start_fails_closed_when_recovery_errors(tmp_path, monkeypatch):
    engine = KnowledgeEngine(project_path=tmp_path)
    engine.init_project(str(tmp_path))
    pipeline = CommitPipeline(tmp_path / ".oem")
    pipeline.intent_log.write_intent("materialize")

    def fake_recover(self, events_path=None, user_path=None, *, _locked=False):
        return {
            "recovered": False,
            "action": "recovery_error",
            "warning": "target inspection failed",
        }

    monkeypatch.setattr(CommitPipeline, "recover_from_crash", fake_recover)
    result = engine.session_start(str(tmp_path))

    assert result["status"] == "error"
    assert result.get("recovered") is not True
    assert "success" not in result.get("message", "").lower()


def test_session_start_fails_closed_when_recovery_is_quarantined(
    tmp_path, monkeypatch
):
    engine = KnowledgeEngine(project_path=tmp_path)
    engine.init_project(str(tmp_path))
    pipeline = CommitPipeline(tmp_path / ".oem")
    pipeline.intent_log.write_intent("materialize")

    def fake_recover(self, events_path=None, user_path=None, *, _locked=False):
        self.intent_log.intent_path.unlink()
        return {
            "recovered": False,
            "action": "quarantined_checksum_mismatch",
            "warning": "checksum mismatch",
        }

    monkeypatch.setattr(CommitPipeline, "recover_from_crash", fake_recover)
    result = engine.session_start(str(tmp_path))

    assert result["status"] == "error"
    assert result.get("recovered") is not True


def test_session_recovery_flow(tmp_path):
    # Setup paths
    harness = tmp_path / ".oem"
    state_dir = harness / "state"
    state_dir.mkdir(parents=True, exist_ok=True)

    # Write virtual pyproject.toml
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text('[project]\nname = "oem-mcp"\n', encoding="utf-8")

    # Mocks for subprocess and agent adapters
    mock_run = MagicMock()

    # Define a custom mock subprocess.run that writes the transcript path file and then exits
    def run_side_effect(*args, **kwargs):
        # Write dummy transcript file so recovery can find it
        transcript_file = state_dir / "chat_dummy.md"
        transcript_file.write_text(
            "User: query info\nAgent: concept_001 resolved\n", encoding="utf-8"
        )

    mock_run.side_effect = run_side_effect

    # Mock session_commit to fail on the first run (simulating a crash) and succeed on recovery
    call_count = 0

    def commit_side_effect(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise RuntimeError("Simulated crash")
        return {
            "status": "success",
            "report_path": str(tmp_path / "sessions/report.md"),
            "knowledge_events": [],
            "materialized_log": [],
            "links_updated": 0,
            "index_stats": {},
        }

    # 1. Start session by mocking `subprocess.run` and `subprocess.Popen`
    with patch("subprocess.run", mock_run), patch("subprocess.Popen"):
        with patch.object(
            KnowledgeEngine, "session_commit", side_effect=commit_side_effect
        ):
            with patch.object(
                sys, "argv", ["oem", "run", "custom-agent", "--project", str(tmp_path)]
            ):
                try:
                    main()
                except SystemExit:
                    pass

    active_session_file = state_dir / "active_session.json"
    assert active_session_file.exists()

    # Read state object
    session_data = json.loads(active_session_file.read_text(encoding="utf-8"))
    assert (
        session_data["status"] == "failed"
    )  # status should be failed since commit raised
    assert session_data["agent"] == "custom-agent"

    # 2. Check recover --status
    with patch.object(
        sys, "argv", ["oem", "recover", "--status", "--project", str(tmp_path)]
    ):
        with patch("builtins.print") as mock_print:
            try:
                main()
            except SystemExit:
                pass
            # Verify status output includes active session details
            output_found = False
            for call in mock_print.call_args_list:
                args = call[0]
                if args and any("Active Session Status" in str(arg) for arg in args):
                    output_found = True
                    break
            assert output_found

    # 3. Check oem recover (successful commit on second call)
    # Write a dummy transcript matching transcript_path
    t_file = Path(session_data["transcript_path"])
    t_file.parent.mkdir(parents=True, exist_ok=True)
    t_file.write_text(
        "User: query info\nAgent: concept_001 resolved\n", encoding="utf-8"
    )

    with patch.object(
        KnowledgeEngine, "session_commit", side_effect=commit_side_effect
    ):
        with patch.object(sys, "argv", ["oem", "recover", "--project", str(tmp_path)]):
            try:
                main()
            except SystemExit:
                pass

    # Active session file should be unlinked upon recovery completion
    assert not active_session_file.exists()


def test_session_recovery_abort(tmp_path):
    harness = tmp_path / ".oem"
    state_dir = harness / "state"
    state_dir.mkdir(parents=True, exist_ok=True)

    # Write a pre-existing active session file (unfinished)
    active_session_file = state_dir / "active_session.json"
    session_state = {
        "session_id": "test_sess_123",
        "agent": "opencode",
        "status": "running",
        "started_at": 1000.0,
        "project": str(tmp_path),
        "transcript_path": str(state_dir / "chat_test.md"),
        "context_path": str(state_dir / "oem_runtime_context.json"),
        "temp_instructions": str(state_dir / "oem_temp_instructions.md"),
    }
    active_session_file.write_text(json.dumps(session_state), encoding="utf-8")

    # Create dummy temp files
    Path(session_state["context_path"]).write_text("{}", encoding="utf-8")
    Path(session_state["temp_instructions"]).write_text(
        "instructions", encoding="utf-8"
    )
    sentinel = tmp_path / "outside-sentinel.txt"
    sentinel.write_text("keep", encoding="utf-8")
    session_state["context_path"] = str(sentinel)
    active_session_file.write_text(json.dumps(session_state), encoding="utf-8")

    # Check abort unlinks session state and cleans up
    with patch.object(
        sys, "argv", ["oem", "recover", "--abort", "--project", str(tmp_path)]
    ):
        try:
            main()
        except SystemExit:
            pass

    assert not active_session_file.exists()
    assert sentinel.read_text(encoding="utf-8") == "keep"
    assert not (state_dir / "oem_runtime_context.json").exists()
    assert not (state_dir / "oem_temp_instructions.md").exists()
    assert not Path(session_state["temp_instructions"]).exists()
