"""Tests for the CommitPipeline crash recovery infrastructure."""


class TestCommitIntentLog:
    """Tests for the write-ahead intent log."""

    def test_write_and_read_intent(self, tmp_path):
        from oem_knowledge.runtime.commit_pipeline import CommitIntentLog

        log = CommitIntentLog(tmp_path / "intent.json")
        log.write_intent("append_events", session_id="test-123")
        intent = log.read_intent()
        assert intent is not None
        assert intent["phase"] == "append_events"
        assert intent["session_id"] == "test-123"

    def test_has_uncompleted_intent(self, tmp_path):
        from oem_knowledge.runtime.commit_pipeline import CommitIntentLog

        log = CommitIntentLog(tmp_path / "intent.json")
        assert not log.has_uncompleted_intent()
        log.write_intent("materialize")
        assert log.has_uncompleted_intent()
        log.write_intent("complete")
        assert not log.has_uncompleted_intent()

    def test_clear_intent(self, tmp_path):
        from oem_knowledge.runtime.commit_pipeline import CommitIntentLog

        log = CommitIntentLog(tmp_path / "intent.json")
        log.write_intent("index")
        log.clear_intent()
        assert not tmp_path.joinpath("intent.json").exists()

    def test_corrupt_intent_file_is_none(self, tmp_path):
        from oem_knowledge.runtime.commit_pipeline import CommitIntentLog

        intent_path = tmp_path / "intent.json"
        intent_path.write_text("not valid json {{{")
        log = CommitIntentLog(intent_path)
        assert log.read_intent() is None

    def test_non_dict_intent_is_quarantined(self, tmp_path):
        from oem_knowledge.runtime.commit_pipeline import CommitPipeline

        pipeline = CommitPipeline(tmp_path)
        pipeline.intent_log.intent_path.parent.mkdir(parents=True, exist_ok=True)
        pipeline.intent_log.intent_path.write_text("[]")

        result = pipeline.recover_from_crash()

        assert result["action"] == "quarantined_malformed_intent"
        assert not pipeline.intent_log.intent_path.exists()
        assert result["quarantine_path"] is not None


class TestStagingArea:
    """Tests for the staging area with byte-offset tracking."""

    def test_commit_phase(self, tmp_path):
        from oem_knowledge.runtime.commit_pipeline import StagingArea

        staging = StagingArea(tmp_path)
        staging.commit_phase("reflect", {"events": 5})
        assert staging.get_results()["reflect"] == {"events": 5}

    def test_rollback_removes_failed_and_later_phases(self, tmp_path):
        from oem_knowledge.runtime.commit_pipeline import StagingArea

        staging = StagingArea(tmp_path)
        staging.commit_phase("reflect", {"events": 5})
        staging.commit_phase("validate", {"valid": True})
        staging.commit_phase("append_events", {"written": 5})
        staging.rollback_to("append_events")
        results = staging.get_results()
        assert "reflect" in results
        assert "validate" in results
        assert "append_events" not in results

    def test_byte_offset_tracking(self, tmp_path):
        from oem_knowledge.runtime.commit_pipeline import StagingArea

        staging = StagingArea(tmp_path)
        events_file = tmp_path / "events.jsonl"
        events_file.write_text("line1\nline2\n")
        staging.record_byte_offset("append_events", events_file)
        offset = staging.get_byte_offset("append_events")
        assert offset == len("line1\nline2\n")

    def test_byte_offset_new_file_is_zero(self, tmp_path):
        from oem_knowledge.runtime.commit_pipeline import StagingArea

        staging = StagingArea(tmp_path)
        nonexistent = tmp_path / "nonexistent.jsonl"
        staging.record_byte_offset("append_events", nonexistent)
        assert staging.get_byte_offset("append_events") == 0


class TestCommitPipeline:
    """Tests for the commit pipeline orchestrator."""

    def test_start_and_complete_phase(self, tmp_path):
        from oem_knowledge.runtime.commit_pipeline import CommitPipeline

        pipeline = CommitPipeline(tmp_path)
        pipeline.start_phase("append_events")
        intent = pipeline.intent_log.read_intent()
        assert intent["phase"] == "append_events"
        pipeline.complete_phase("append_events", {"written": 10})
        pipeline.complete_pipeline()
        assert not pipeline.intent_log.has_uncompleted_intent()

    def test_recover_from_crash_clear_stale_complete(self, tmp_path):
        from oem_knowledge.runtime.commit_pipeline import CommitPipeline

        pipeline = CommitPipeline(tmp_path)
        pipeline.intent_log.write_intent("complete")
        result = pipeline.recover_from_crash()
        assert result["recovered"] is True
        assert not pipeline.intent_log.has_uncompleted_intent()

    def test_recover_from_crash_append_events_rollback(self, tmp_path):
        from oem_knowledge.runtime.commit_pipeline import CommitPipeline

        pipeline = CommitPipeline(tmp_path)
        events_file = tmp_path / "events.jsonl"
        events_file.write_text("event1\n")
        pipeline.intent_log.write_intent("append_events")
        pipeline.staging.record_byte_offset("append_events", events_file)
        # Simulate crash: append extra data that should be rolled back
        with open(events_file, "a") as f:
            f.write("partially_written_event2\n")
        result = pipeline.recover_from_crash(events_path=events_file)
        assert result["recovered"] is True
        assert result["action"] == "rolled_back_events"
        # File should be truncated to original size
        assert events_file.read_text() == "event1\n"

    def test_rollback_events_preserves_original_content(self, tmp_path):
        from oem_knowledge.runtime.commit_pipeline import CommitPipeline

        pipeline = CommitPipeline(tmp_path)
        events_file = tmp_path / "events.jsonl"
        original = "event_a\nevent_b\n"
        events_file.write_text(original)
        pipeline.staging.record_byte_offset("append_events", events_file)
        # Simulate partial write
        with open(events_file, "a") as f:
            f.write("partial_event_c")
        pipeline.rollback_events(events_file)
        assert events_file.read_text() == original

    def test_unknown_phase_raises(self, tmp_path):
        from oem_knowledge.runtime.commit_pipeline import CommitPipeline
        import pytest

        pipeline = CommitPipeline(tmp_path)
        with pytest.raises(ValueError, match="Unknown phase"):
            pipeline.start_phase("nonexistent_phase")

    def test_mixed_append_rejects_directories_before_mutation(self, tmp_path):
        import pytest
        from oem_knowledge.runtime.commit_pipeline import CommitPipeline

        for directory_target in ("project", "user"):
            project_dir = tmp_path / f"{directory_target}-directory"
            project_dir.mkdir()
            missing_parent = tmp_path / f"{directory_target}-missing-parent"
            project_path = (
                project_dir
                if directory_target == "project"
                else missing_parent / "project.jsonl"
            )
            user_path = (
                project_dir
                if directory_target == "user"
                else missing_parent / "user.jsonl"
            )
            pipeline = CommitPipeline(tmp_path / f"oem-{directory_target}")

            with pytest.raises(ValueError, match="distinct files"):
                pipeline.append_mixed_events(
                    project_path=project_path,
                    user_path=user_path,
                    session_id="directory-target",
                    prepare_project=lambda: b"project\n",
                    append_project=lambda: None,
                    prepare_user=lambda: b"user\n",
                    append_user=lambda: None,
                )

            assert not missing_parent.exists()

    def test_mixed_append_rejects_symlink_leaf_before_mutation(self, tmp_path):
        import pytest
        from oem_knowledge.runtime.commit_pipeline import CommitPipeline

        outside = tmp_path / "outside.jsonl"
        outside.write_bytes(b"sentinel\n")
        project = tmp_path / "project.jsonl"
        project.symlink_to(outside)
        user = tmp_path / "user.jsonl"
        pipeline = CommitPipeline(tmp_path / "oem")

        with pytest.raises(ValueError, match="symlink"):
            pipeline.append_mixed_events(
                project_path=project,
                user_path=user,
                session_id="symlink-target",
                prepare_project=lambda: b"project\n",
                append_project=lambda: outside.write_bytes(b"mutated\n"),
                prepare_user=lambda: b"user\n",
                append_user=lambda: None,
            )

        assert outside.read_bytes() == b"sentinel\n"

    def _mixed_intent(self, pipeline, project, user, project_payload, user_payload):
        from oem_knowledge.runtime.commit_pipeline import _sha256_bytes, prefix_checksum

        project_before, user_before = project.stat().st_size, user.stat().st_size
        pipeline.intent_log.write_intent(
            "append_events",
            transaction_type="mixed_scope_append",
            schema_version=1,
            commit_state="prepared",
            session_id="mixed",
            project_path=str(project.resolve()),
            user_path=str(user.resolve()),
            project={
                "offset": project_before,
                "prefix_checksum": prefix_checksum(project, project_before),
                "expected_bytes": len(project_payload),
                "suffix_checksum": _sha256_bytes(project_payload),
            },
            user={
                "offset": user_before,
                "prefix_checksum": prefix_checksum(user, user_before),
                "expected_bytes": len(user_payload),
                "suffix_checksum": _sha256_bytes(user_payload),
            },
        )

    def test_mixed_recovery_exact_suffixes(self, tmp_path):
        from oem_knowledge.runtime.commit_pipeline import CommitPipeline

        p, u = tmp_path / "events.jsonl", tmp_path / "user.jsonl"
        p.write_bytes(b"p0\n")
        u.write_bytes(b"u0\n")
        pp, up = b"p1\n", b"u1\n"
        pipeline = CommitPipeline(tmp_path)
        self._mixed_intent(pipeline, p, u, pp, up)
        p.write_bytes(p.read_bytes() + pp)
        u.write_bytes(u.read_bytes() + up)
        result = pipeline.recover_from_crash(p, u)
        assert (
            result["action"] == "events_committed"
            and not pipeline.intent_log.intent_path.exists()
        )

    def test_mixed_recovery_derives_paths_from_intent(self, tmp_path, monkeypatch):
        from oem_knowledge.runtime.commit_pipeline import CommitPipeline

        home = tmp_path / "home"
        monkeypatch.setattr("pathlib.Path.home", lambda: home)
        owner = "a" * 64
        user = home / ".config" / "openempiric" / "users" / owner / "events.jsonl"
        user.parent.mkdir(parents=True)
        oem_dir = tmp_path / ".oem"
        oem_dir.mkdir()
        project = oem_dir / "events.jsonl"
        project.write_bytes(b"project-before\n")
        user.write_bytes(b"user-before\n")
        project_payload, user_payload = b"project-after\n", b"user-after\n"
        pipeline = CommitPipeline(oem_dir)
        self._mixed_intent(pipeline, project, user, project_payload, user_payload)
        project.write_bytes(project.read_bytes() + project_payload)
        user.write_bytes(user.read_bytes() + user_payload)

        result = pipeline.recover_from_crash()

        assert result["action"] == "events_committed"
        assert not pipeline.intent_log.intent_path.exists()

    def test_mixed_recovery_rejects_derived_user_path(self, tmp_path, monkeypatch):
        from oem_knowledge.runtime.commit_pipeline import CommitPipeline

        home = tmp_path / "home"
        monkeypatch.setattr("pathlib.Path.home", lambda: home)
        oem_dir = tmp_path / ".oem"
        oem_dir.mkdir()
        project = oem_dir / "events.jsonl"
        project.write_bytes(b"project-before\n")
        outside_user = tmp_path / "outside-user.jsonl"
        outside_user.write_bytes(b"user-before\n")
        pipeline = CommitPipeline(oem_dir)
        self._mixed_intent(
            pipeline, project, outside_user, b"project-after\n", b"user-after\n"
        )
        project_before, user_before = project.read_bytes(), outside_user.read_bytes()

        result = pipeline.recover_from_crash(project, None)

        assert result["action"] == "quarantined_path_mismatch"
        assert project.read_bytes() == project_before
        assert outside_user.read_bytes() == user_before
        assert not pipeline.intent_log.intent_path.exists()
        assert result["quarantine_path"] is not None

    def test_mixed_recovery_rejects_symlink_caller_path(self, tmp_path):
        from oem_knowledge.runtime.commit_pipeline import CommitPipeline

        outside = tmp_path / "outside.jsonl"
        outside.write_bytes(b"sentinel\n")
        project = tmp_path / "project.jsonl"
        project.write_bytes(b"project-before\n")
        user = tmp_path / "user.jsonl"
        user.write_bytes(b"user-before\n")
        symlink = tmp_path / "project-link.jsonl"
        symlink.symlink_to(outside)
        pipeline = CommitPipeline(tmp_path / "oem")
        pipeline.staging_dir.mkdir(parents=True, exist_ok=True)
        self._mixed_intent(pipeline, project, user, b"project-after\n", b"user-after\n")
        intent = pipeline.intent_log.read_intent()
        intent.pop("phase", None)
        pipeline.intent_log.write_intent(
            "append_events", **{**intent, "project_path": str(symlink)}
        )

        result = pipeline.recover_from_crash(symlink, user)

        assert result["action"] == "quarantined_path_mismatch"
        assert outside.read_bytes() == b"sentinel\n"

    def test_mixed_recovery_restores_deleted_preexisting_empty_target(self, tmp_path):
        from oem_knowledge.runtime.commit_pipeline import (
            CommitPipeline,
            _sha256_bytes,
            prefix_checksum,
        )

        project, user = tmp_path / "events.jsonl", tmp_path / "user.jsonl"
        project.write_bytes(b"")
        user.write_bytes(b"u0\n")
        project_payload, user_payload = b"p1\n", b"u1\n"
        pipeline = CommitPipeline(tmp_path)
        pipeline.intent_log.write_intent(
            "append_events",
            transaction_type="mixed_scope_append",
            schema_version=1,
            commit_state="prepared",
            session_id="mixed-empty-project",
            project_path=str(project.resolve()),
            user_path=str(user.resolve()),
            project={
                "offset": 0,
                "exists_before": True,
                "prefix_checksum": prefix_checksum(project, 0),
                "expected_bytes": len(project_payload),
                "suffix_checksum": _sha256_bytes(project_payload),
            },
            user={
                "offset": user.stat().st_size,
                "exists_before": True,
                "prefix_checksum": prefix_checksum(user, user.stat().st_size),
                "expected_bytes": len(user_payload),
                "suffix_checksum": _sha256_bytes(user_payload),
            },
        )
        user.write_bytes(user.read_bytes() + user_payload)
        project.unlink()

        result = pipeline.recover_from_crash(project, user)

        assert result["action"] == "rolled_back_events"
        assert project.exists() and project.read_bytes() == b""
        assert user.read_bytes() == b"u0\n"
        assert not pipeline.intent_log.intent_path.exists()

    def test_mixed_recovery_committed_user_only_exact_suffix(self, tmp_path):
        from oem_knowledge.runtime.commit_pipeline import (
            CommitPipeline,
            _sha256_bytes,
            prefix_checksum,
        )

        p, u = tmp_path / "events.jsonl", tmp_path / "user.jsonl"
        p.write_bytes(b"p0\n")
        u.write_bytes(b"u0\n")
        user_payload = b"u1\n"
        pipeline = CommitPipeline(tmp_path)
        pipeline.intent_log.write_intent(
            "append_events",
            transaction_type="mixed_scope_append",
            schema_version=1,
            commit_state="committed",
            session_id="mixed-user-only",
            project_path=str(p.resolve()),
            user_path=str(u.resolve()),
            project={
                "offset": p.stat().st_size,
                "prefix_checksum": prefix_checksum(p, p.stat().st_size),
                "expected_bytes": 0,
                "suffix_checksum": _sha256_bytes(b""),
            },
            user={
                "offset": u.stat().st_size,
                "prefix_checksum": prefix_checksum(u, u.stat().st_size),
                "expected_bytes": len(user_payload),
                "suffix_checksum": _sha256_bytes(user_payload),
            },
        )
        u.write_bytes(u.read_bytes() + user_payload)

        result = pipeline.recover_from_crash(p, u)

        assert result["action"] == "events_committed"
        assert not pipeline.intent_log.intent_path.exists()
        assert u.read_bytes() == b"u0\nu1\n"

    def test_mixed_recovery_rolls_back_exact_and_unchanged(self, tmp_path):
        from oem_knowledge.runtime.commit_pipeline import CommitPipeline

        p, u = tmp_path / "events.jsonl", tmp_path / "user.jsonl"
        p.write_bytes(b"p0\n")
        u.write_bytes(b"u0\n")
        pipeline = CommitPipeline(tmp_path)
        self._mixed_intent(pipeline, p, u, b"p1\n", b"u1\n")
        p.write_bytes(p.read_bytes() + b"p1\n")
        result = pipeline.recover_from_crash(p, u)
        assert (
            result["action"] == "rolled_back_events"
            and p.read_bytes() == b"p0\n"
            and u.read_bytes() == b"u0\n"
            and not pipeline.intent_log.intent_path.exists()
        )

    def test_mixed_recovery_read_error_retains_intent_and_files(
        self, tmp_path, monkeypatch
    ):
        from oem_knowledge.runtime.commit_pipeline import CommitPipeline

        p, u = tmp_path / "events.jsonl", tmp_path / "user.jsonl"
        p.write_bytes(b"p0\n")
        u.write_bytes(b"u0\n")
        pipeline = CommitPipeline(tmp_path)
        self._mixed_intent(pipeline, p, u, b"p1\n", b"u1\n")
        intent_before = pipeline.intent_log.intent_path.read_bytes()
        project_before, user_before = p.read_bytes(), u.read_bytes()

        original_read_bytes = type(p).read_bytes
        raised = False

        def fail_once(path):
            nonlocal raised
            if not raised:
                raised = True
                raise OSError("simulated target read failure")
            return original_read_bytes(path)

        monkeypatch.setattr(type(p), "read_bytes", fail_once)
        result = pipeline.recover_from_crash(p, u)

        assert result["recovered"] is False
        assert result["action"] == "recovery_error"
        assert result["quarantine_path"] is None
        assert pipeline.intent_log.intent_path.read_bytes() == intent_before
        assert p.read_bytes() == project_before
        assert u.read_bytes() == user_before

    def test_mixed_recovery_rolls_back_project_when_user_missing(self, tmp_path):
        from oem_knowledge.runtime.commit_pipeline import (
            CommitPipeline,
            _sha256_bytes,
            prefix_checksum,
        )

        p, u = tmp_path / "events.jsonl", tmp_path / "user.jsonl"
        p.write_bytes(b"p0\n")
        project_payload = b"p1\n"
        pipeline = CommitPipeline(tmp_path)
        project_before = p.stat().st_size
        pipeline.intent_log.write_intent(
            "append_events",
            transaction_type="mixed_scope_append",
            schema_version=1,
            commit_state="prepared",
            session_id="mixed",
            project_path=str(p.resolve()),
            user_path=str(u.resolve()),
            project={
                "offset": project_before,
                "prefix_checksum": prefix_checksum(p, project_before),
                "expected_bytes": len(project_payload),
                "suffix_checksum": _sha256_bytes(project_payload),
            },
            user={
                "offset": 0,
                "prefix_checksum": _sha256_bytes(b""),
                "expected_bytes": 4,
                "suffix_checksum": _sha256_bytes(b"u1\n"),
            },
        )
        p.write_bytes(p.read_bytes() + project_payload)

        result = pipeline.recover_from_crash(p, u)
        assert result["action"] == "rolled_back_events"
        assert p.read_bytes() == b"p0\n"
        assert not u.exists()

    def test_mixed_recovery_quarantines_ambiguous_suffix(self, tmp_path):
        from oem_knowledge.runtime.commit_pipeline import CommitPipeline

        p, u = tmp_path / "events.jsonl", tmp_path / "user.jsonl"
        p.write_bytes(b"p0\n")
        u.write_bytes(b"u0\n")
        pipeline = CommitPipeline(tmp_path)
        self._mixed_intent(pipeline, p, u, b"p1\n", b"u1\n")
        p.write_bytes(p.read_bytes() + b"bad\n")
        u.write_bytes(u.read_bytes() + b"u1\n")
        result = pipeline.recover_from_crash(p, u)
        assert (
            result["action"] == "quarantined_checksum_mismatch"
            and result["quarantine_path"]
        )
        assert p.read_bytes().endswith(b"bad\n") and u.read_bytes().endswith(b"u1\n")

    def test_mixed_recovery_committed_exact_and_unchanged_quarantines(self, tmp_path):
        from oem_knowledge.runtime.commit_pipeline import CommitPipeline

        p, u = tmp_path / "events.jsonl", tmp_path / "user.jsonl"
        p.write_bytes(b"p0\n")
        u.write_bytes(b"u0\n")
        pipeline = CommitPipeline(tmp_path)
        self._mixed_intent(pipeline, p, u, b"p1\n", b"u1\n")
        intent = pipeline.intent_log.read_intent()
        intent["commit_state"] = "committed"
        intent.pop("phase", None)
        pipeline.intent_log.write_intent("append_events", **intent)
        p.write_bytes(p.read_bytes() + b"p1\n")

        result = pipeline.recover_from_crash(p, u)
        assert result["action"] == "quarantined_mixed_intent"
        assert p.read_bytes() == b"p0\np1\n"
        assert u.read_bytes() == b"u0\n"
        assert not pipeline.intent_log.intent_path.exists()


class TestExtendedIntent:
    def test_intent_has_intent_id_and_is_stable_across_phases(self, tmp_path):
        from oem_knowledge.runtime.commit_pipeline import CommitIntentLog

        log = CommitIntentLog(tmp_path / ".staging" / "intent.json")
        log.write_intent("reflect")
        first = log.read_intent()
        log.write_intent("append_events", session_id="sess-1")
        second = log.read_intent()
        assert first["intent_id"]
        assert second["intent_id"] == first["intent_id"]
        assert second["session_id"] == "sess-1"

    def test_intent_write_is_atomic(self, tmp_path, monkeypatch):
        from oem_knowledge.runtime.commit_pipeline import CommitIntentLog
        import os

        calls = []
        real_replace = os.replace

        def fake_replace(src, dst):
            calls.append((src, dst))
            return real_replace(src, dst)

        monkeypatch.setattr(os, "replace", fake_replace)
        log = CommitIntentLog(tmp_path / ".staging" / "intent.json")
        log.write_intent("reflect")
        assert calls, "write_intent must write atomically via os.replace"
        assert not list((tmp_path / ".staging").glob("*.tmp"))

    def test_no_temp_files_left_after_write(self, tmp_path):
        from oem_knowledge.runtime.commit_pipeline import CommitIntentLog

        log = CommitIntentLog(tmp_path / ".staging" / "intent.json")
        log.write_intent("reflect")
        log.write_intent("complete")
        assert not list((tmp_path / ".staging").glob("*.tmp"))
