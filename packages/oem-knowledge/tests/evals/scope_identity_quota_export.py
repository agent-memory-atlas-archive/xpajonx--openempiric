from __future__ import annotations

import json
import tarfile
from pathlib import Path
from unittest.mock import patch

from oem_knowledge.engine import KnowledgeEngine
from oem_knowledge.services.state import user_identity_key


def _add(engine, project, text, session, scope="user"):
    return engine.reflection.add_inline_memory(
        "observation",
        text,
        scope=scope,
        confidence=1,
        evidence="deterministic scope probe",
        session_id=session,
        project=str(project),
    )


def run_scope_identity_quota_export_probe(tmp_path: Path) -> dict:
    def _bytes(path: Path) -> bytes:
        return path.read_bytes() if path.exists() else b""

    checks = {
        "identity_isolation": False,
        "quota": False,
        "export": False,
        "import_contract": False,
        "mixed_scope_atomicity": False,
        "git_only_import_rejected": False,
    }
    evidence = {}
    home = tmp_path / "home"
    home.mkdir()
    project = tmp_path / "scope-project"
    project.mkdir()
    with (
        patch.object(Path, "home", staticmethod(lambda: home)),
        patch.dict("os.environ", {}, clear=False),
    ):
        import os

        os.environ.pop("OEM_USER_ID", None)
        a = KnowledgeEngine(project, user_identity="owner-a")
        a.init_project(str(project))
        a.search.set_retrieval_mode("bm25")
        _add(a, project, "owner a event", "shared")
        a.close()
        b = KnowledgeEngine(project, user_identity="owner-b")
        b.search.set_retrieval_mode("bm25")
        _add(b, project, "owner b event", "shared")
        paths = [
            b.user_store.get_events_path(identity=x) for x in ("owner-a", "owner-b")
        ]
        chunks = list(b.search.vector_store.all_chunks())
        evidence["owner_hashes"] = [
            user_identity_key(x) for x in ("owner-a", "owner-b")
        ]
        evidence["user_paths"] = [str(p) for p in paths]
        checks["identity_isolation"] = all(
            p and user_identity_key(x) in str(p)
            for p, x in zip(paths, ("owner-a", "owner-b"))
        ) and all(
            user_identity_key(x) in json.dumps(chunks) for x in ("owner-a", "owner-b")
        )
        for i in range(20):
            assert (
                _add(b, project, f"project memory {i}", "shared", scope="project")[
                    "status"
                ]
                == "success"
            )
        limited = _add(b, project, "project memory 20", "shared", scope="project")
        other = _add(b, project, "other session", "different", scope="project")
        checks["quota"] = (
            limited.get("reason") == "rate_limit" and other.get("status") == "success"
        )
        project_path = b._events_path(str(project))
        user_path = b.user_store.get_events_path()
        project_before = project_path.read_bytes() if project_path.exists() else b""
        user_before = user_path.read_bytes() if user_path.exists() else b""
        original_append = b.user_store.append_event

        def fail_user(*args, **kwargs):
            raise OSError("deterministic mixed append failure")

        with patch.object(b.user_store, "append_event", side_effect=fail_user):
            try:
                b.session_end(
                    events=[
                        {
                            "event_id": "atomic-project",
                            "summary": "atomic project",
                            "scope": "project",
                        },
                        {
                            "event_id": "atomic-user",
                            "summary": "atomic user",
                            "scope": "user",
                        },
                    ],
                    extraction_mode="structured",
                    update_index=False,
                )
            except OSError:
                pass
        checks["mixed_scope_atomicity"] = (
            project_path.read_bytes() if project_path.exists() else b""
        ) == project_before and (
            user_path.read_bytes() if user_path.exists() else b""
        ) == user_before
        b.user_store.append_event = original_append
        archive = tmp_path / "nested" / "export.tar.gz"
        archive.parent.mkdir()
        exported = b.export_memory(str(archive), str(project))
        b.close()
    with tarfile.open(archive, "r:gz") as tar:
        names = set(tar.getnames())
        manifest = json.load(tar.extractfile("manifest.json"))
    checks["export"] = (
        exported["status"] == "success"
        and {"manifest.json", ".oem"}.issubset(names)
        and "user_events.jsonl" in names
        and manifest["project_id"] == project.name
        and not Path(manifest["project_id"]).is_absolute()
    )
    import_project = tmp_path / "import-project"
    import_project.mkdir()
    with (
        patch.object(Path, "home", staticmethod(lambda: home)),
        patch.dict("os.environ", {}, clear=False),
    ):
        target = KnowledgeEngine(import_project, user_identity="owner-b")
        target.init_project(str(import_project))
        target.search.set_retrieval_mode("bm25")
        imported = target.import_memory(str(archive), str(import_project))
        target_user_events = target.user_store.load_events("owner-b")
        target_events_path = import_project / ".oem" / "events.jsonl"
        target_events = target_events_path.read_text(encoding="utf-8").splitlines()
        repeated = target.import_memory(str(archive), str(import_project))
        checks["import_contract"] = (
            imported["status"] == "success"
            and imported["imported_events"] > 0
            and any(
                event.get("source") == "inline_agent" for event in target_user_events
            )
            and any(target_events)
            and repeated["imported_events"] == 0
            and repeated["skipped_events"] > 0
        )
        evidence["import_result"] = imported
        evidence["repeat_import_result"] = repeated
        mixed_project = tmp_path / "mixed-scope-import-project"
        mixed_project.mkdir()
        mixed_target = KnowledgeEngine(mixed_project, user_identity="owner-b")
        mixed_target.init_project(str(mixed_project))
        mixed_project_path = mixed_target._events_path(str(mixed_project))
        mixed_user_path = mixed_target.user_store.get_events_path(identity="owner-b")
        mixed_project_before = _bytes(mixed_project_path)
        mixed_user_before = _bytes(mixed_user_path)

        def fail_import_user(*args, **kwargs):
            raise OSError("deterministic import user append failure")

        with patch.object(
            mixed_target.user_store, "append_event", side_effect=fail_import_user
        ):
            mixed_imported = mixed_target.import_memory(
                str(archive), str(mixed_project)
            )
        checks["import_mixed_scope_atomicity"] = (
            mixed_imported["status"] == "error"
            and _bytes(mixed_project_path) == mixed_project_before
            and _bytes(mixed_user_path) == mixed_user_before
        )
        evidence["import_mixed_scope_result"] = mixed_imported
        mixed_target.close()
        git_project = tmp_path / "git-only-import-project"
        git_project.mkdir()
        git_target = KnowledgeEngine(git_project)
        git_target.init_project(str(git_project))
        git_events_path = git_project / ".oem" / "events.jsonl"
        git_project_before = _bytes(git_events_path)
        git_calls = []

        def fake_git_run(*args, **kwargs):
            git_calls.append(args)
            return type(
                "Result", (), {"stdout": "fake-git@example.com\n", "returncode": 0}
            )()

        from oem_knowledge.services import state

        with (
            patch.dict(state._GIT_IDENTITY_CACHE, {"checked": False, "value": None}),
            patch("subprocess.run", side_effect=fake_git_run),
        ):
            git_rejected = git_target.import_memory(str(archive), str(git_project))
        git_user_path = git_target.user_store.get_events_path(
            identity="fake-git@example.com"
        )
        checks["git_only_import_rejected"] = (
            git_rejected["status"] == "error"
            and git_rejected["message"]
            == "User identity is required to append user events"
            and len(git_calls) == 0
            and _bytes(git_events_path) == git_project_before
            and not git_user_path.exists()
        )
        evidence["git_only_import_result"] = git_rejected
        evidence["git_only_import_subprocess_calls"] = len(git_calls)
        git_target.close()
        target.close()
    evidence["archive_members"] = sorted(names)
    evidence["manifest"] = manifest
    return {
        "status": "pass" if all(checks.values()) else "fail",
        "checks": checks,
        "evidence": evidence,
    }
