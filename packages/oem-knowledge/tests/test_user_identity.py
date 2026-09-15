"""Wave 3 follow-up: git identity probing is cached on success, retried on failure."""


def test_successful_git_probe_cached(monkeypatch):
    from oem_knowledge.services import state
    from unittest.mock import MagicMock

    state._GIT_IDENTITY_CACHE.update({"checked": False, "value": None})
    monkeypatch.delenv("OEM_USER_ID", raising=False)
    calls = []
    fake = MagicMock()
    fake.stdout = "dev@example.com\n"
    fake.returncode = 0

    def fake_run(*args, **kwargs):
        calls.append(args)
        return fake

    # subprocess is imported function-locally in state.resolve_user_identity,
    # so patch the global subprocess module rather than state.subprocess.
    monkeypatch.setattr("subprocess.run", fake_run)
    assert state.resolve_user_identity() == "dev@example.com"
    assert state.resolve_user_identity() == "dev@example.com"
    assert len(calls) == 1, "successful probe must be cached"


def test_failed_git_probe_not_cached(monkeypatch):
    from oem_knowledge.services import state
    from unittest.mock import MagicMock

    state._GIT_IDENTITY_CACHE.update({"checked": False, "value": None})
    monkeypatch.delenv("OEM_USER_ID", raising=False)
    calls = []
    fake = MagicMock()
    fake.stdout = ""
    fake.returncode = 1

    def fake_run(*args, **kwargs):
        calls.append(args)
        return fake

    monkeypatch.setattr("subprocess.run", fake_run)
    assert state.resolve_user_identity() is None
    assert state.resolve_user_identity() is None
    assert len(calls) == 2, "failed probe must be retried, not cached"


def test_env_var_takes_precedence_and_is_not_cached(monkeypatch):
    from oem_knowledge.services import state
    from unittest.mock import MagicMock

    state._GIT_IDENTITY_CACHE.update({"checked": False, "value": None})
    monkeypatch.setenv("OEM_USER_ID", "env@example.com")
    calls = []
    fake = MagicMock()
    fake.stdout = "git@example.com\n"
    fake.returncode = 0

    def fake_run(*args, **kwargs):
        calls.append(args)
        return fake

    monkeypatch.setattr("subprocess.run", fake_run)
    assert state.resolve_user_identity() == "env@example.com"
    assert state.resolve_user_identity() == "env@example.com"
    assert calls == [], "env var path must never spawn a subprocess"


def test_engine_identity_snapshot_ignores_later_environment_changes(monkeypatch):
    from oem_knowledge.engine import KnowledgeEngine

    monkeypatch.setenv("OEM_USER_ID", "owner-a")
    engine = KnowledgeEngine()
    assert engine.resolve_user_identity() == "owner-a"
    monkeypatch.setenv("OEM_USER_ID", "owner-b")
    assert engine.resolve_user_identity() == "owner-a"


def test_engine_request_identity_snapshot_ignores_environment_changes(monkeypatch):
    from oem_knowledge.engine import KnowledgeEngine

    monkeypatch.delenv("OEM_USER_ID", raising=False)
    engine = KnowledgeEngine(user_identity="request-owner")
    assert engine.resolve_user_identity() == "request-owner"
    monkeypatch.setenv("OEM_USER_ID", "owner-b")
    assert engine.resolve_user_identity() == "request-owner"


def test_invalid_request_identity_uses_valid_environment_identity(monkeypatch):
    from oem_knowledge.engine import KnowledgeEngine

    monkeypatch.setenv("OEM_USER_ID", "env-owner")
    engine = KnowledgeEngine(user_identity=object())
    assert engine.resolve_user_identity() == "env-owner"


def test_engine_snapshots_missing_identity(monkeypatch):
    from oem_knowledge.engine import KnowledgeEngine
    from unittest.mock import MagicMock

    from oem_knowledge.services import state

    monkeypatch.delenv("OEM_USER_ID", raising=False)
    state._GIT_IDENTITY_CACHE.update({"checked": False, "value": None})
    fake = MagicMock(stdout="", returncode=1)
    monkeypatch.setattr("subprocess.run", lambda *args, **kwargs: fake)
    engine = KnowledgeEngine()
    assert engine.resolve_user_identity() is None
    fake.returncode = 0
    fake.stdout = "later-owner\n"
    assert engine.resolve_user_identity() is None
