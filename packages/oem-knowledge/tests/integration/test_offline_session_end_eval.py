"""Offline session-end eval: session_end must never download an embedding
model, must complete within wall-clock bounds, and index_isolated must honor
its wall-clock budget.

Deviation note: session_end with empty events/conversation may return
"success", "warn", or "empty" depending on the reflection outcome in the
non-fatal branch; the contract under test is completion + no download +
session unlinked, so status is asserted against all three values.
"""

import os
import queue
import sys
import time
import types
from unittest.mock import patch

import pytest

import oem_knowledge.engine
from oem_knowledge.engine import KnowledgeEngine
from oem_knowledge.services.embedding_worker import run_isolated_index


@pytest.fixture
def temp_project(tmp_path):
    project_dir = tmp_path / "test_project"
    project_dir.mkdir()
    engine = KnowledgeEngine(project_dir)
    engine.init_project(str(project_dir))
    return project_dir, engine


def _break_cache(monkeypatch, tmp_path):
    """Point both cache roots at empty dirs (broken fastembed cache layout)."""
    root_a = tmp_path / "cache-a"
    root_b = tmp_path / "cache-b"
    root_a.mkdir(parents=True)
    root_b.mkdir(parents=True)
    monkeypatch.setattr("pathlib.Path.home", classmethod(lambda cls: root_a))
    monkeypatch.setitem(
        sys.modules,
        "fastembed.common.utils",
        types.SimpleNamespace(define_cache_dir=lambda _: str(root_b)),
    )
    return root_a, root_b


def _run_session_end(engine, project_dir):
    with patch.object(
        KnowledgeEngine,
        "_download_model",
        side_effect=AssertionError("download attempted"),
    ) as mock_dl:
        t0 = time.monotonic()
        res = engine.session_end(
            project=str(project_dir),
            conversation_text="",
            events=[],
            extraction_mode="auto",
        )
        elapsed = time.monotonic() - t0
    return res, elapsed, mock_dl


def test_session_end_fastembed_import_failure_never_downloads(
    tmp_path, monkeypatch, temp_project
):
    project_dir, engine = temp_project
    monkeypatch.setitem(sys.modules, "fastembed", None)
    _break_cache(monkeypatch, tmp_path)

    engine.session_start(project=str(project_dir))
    res, elapsed, mock_dl = _run_session_end(engine, project_dir)

    assert res["status"] in ("success", "warn", "empty")
    assert not (project_dir / ".oem" / "state" / "active_session.json").exists()
    mock_dl.assert_not_called()
    assert elapsed < 60.0


def test_session_end_broken_cache_never_downloads(tmp_path, monkeypatch, temp_project):
    project_dir, engine = temp_project
    _break_cache(monkeypatch, tmp_path)

    engine.session_start(project=str(project_dir))
    res, elapsed, mock_dl = _run_session_end(engine, project_dir)

    assert res["status"] in ("success", "warn", "empty")
    assert not (project_dir / ".oem" / "state" / "active_session.json").exists()
    mock_dl.assert_not_called()
    assert elapsed < 60.0


class _FakeQueue:
    def __init__(self, events=None):
        self.events = events if events is not None else []

    def get(self, timeout=None):
        self.events.append(("get", timeout))
        raise queue.Empty()

    def cancel_join_thread(self):
        self.events.append("cancel_join_thread")

    def close(self):
        self.events.append("close")


class _FakeProc:
    def __init__(self, events, stubborn=False, terminate_raises=False, join_raises=False):
        self.events = events
        self.stubborn = stubborn
        self.terminate_raises = terminate_raises
        self.join_raises = join_raises
        self._alive = True

    def start(self):
        self.events.append("start")

    def join(self, timeout=None):
        self.events.append(("join", timeout))
        if timeout == 5.0 and self.join_raises:
            raise RuntimeError("join failed")

    def is_alive(self):
        self.events.append("is_alive")
        return self._alive

    def terminate(self):
        self.events.append("terminate")
        if self.terminate_raises:
            raise RuntimeError("terminate failed")
        if not self.stubborn:
            self._alive = False

    def kill(self):
        self.events.append("kill")
        self._alive = False


class _FakeCtx:
    def __init__(self, stubborn=False, terminate_raises=False, join_raises=False):
        self.events = []
        self.stubborn = stubborn
        self.terminate_raises = terminate_raises
        self.join_raises = join_raises
        self.process = None

    def Queue(self):
        return _FakeQueue(self.events)

    def Process(self, target, args):
        self.process = _FakeProc(
            self.events,
            stubborn=self.stubborn,
            terminate_raises=self.terminate_raises,
            join_raises=self.join_raises,
        )
        return self.process


class _CompletedFakeProc:
    def start(self):
        pass

    def join(self, timeout=None):
        pass

    def is_alive(self):
        return False


class _CompletedFakeQueue:
    def __init__(self):
        self.get_called = False

    def get(self, timeout=None):
        self.get_called = True
        raise AssertionError("fixed post-budget queue wait used")

    def get_nowait(self):
        return {"status": "success", "marker": "completed-before-handoff"}

    def cancel_join_thread(self):
        pass

    def close(self):
        pass


class _CompletedFakeCtx:
    def __init__(self, result_queue):
        self.result_queue = result_queue

    def Queue(self):
        return self.result_queue

    def Process(self, target, args):
        return _CompletedFakeProc()


def test_index_isolated_hands_off_completed_result_at_exhausted_deadline(tmp_path):
    result_queue = _CompletedFakeQueue()
    ctx = _CompletedFakeCtx(result_queue)
    clock = iter((100.0, 101.0, 101.0))
    engine = KnowledgeEngine(tmp_path)
    with (
        patch("multiprocessing.get_context", return_value=ctx),
        patch("oem_knowledge.engine.time.monotonic", side_effect=clock),
    ):
        result = engine.index_isolated(project_dir=str(tmp_path), budget_s=1.0)

    assert result["marker"] == "completed-before-handoff"
    assert not result_queue.get_called


def test_index_isolated_budget_timeout_returns_partial_fast(
    tmp_path, monkeypatch, temp_project
):
    project_dir, engine = temp_project
    ctx = _FakeCtx(stubborn=True)
    with patch("multiprocessing.get_context", return_value=ctx):
        t0 = time.monotonic()
        res = engine.index_isolated(project_dir=str(project_dir), budget_s=1.0)
        elapsed = time.monotonic() - t0

    assert res["status"] == "partial"
    assert res["error"] == "Indexing budget exceeded"
    assert elapsed < 10.0
    assert ctx.process is not None
    joins = [event for event in ctx.events if isinstance(event, tuple) and event[0] == "join"]
    assert joins and 0.0 <= joins[0][1] <= 1.0
    assert "terminate" in ctx.events
    assert ("join", 5.0) in ctx.events
    assert "kill" in ctx.events
    assert ("join", None) in ctx.events
    assert ctx.events.index("terminate") < ctx.events.index(("join", 5.0))
    assert not ctx.process.is_alive()
    for field in (
        "scanned",
        "new",
        "updated",
        "unchanged",
        "failed",
        "new_chunks",
        "updated_chunks",
        "unchanged_chunks",
        "failed_chunks",
        "failed_files",
        "deletes",
        "timings",
        ):
        assert field in res
    assert isinstance(res["failed_files"], int)


def test_index_isolated_cleanup_error_still_returns_timeout_partial(
    tmp_path, monkeypatch, temp_project
):
    project_dir, engine = temp_project
    ctx = _FakeCtx(stubborn=True, terminate_raises=True)
    with patch("multiprocessing.get_context", return_value=ctx):
        res = engine.index_isolated(project_dir=str(project_dir), budget_s=1.0)

    assert res["status"] == "partial"
    assert res["error"] == "Indexing budget exceeded"
    assert "terminate" in ctx.events
    assert ("join", 5.0) in ctx.events
    assert "kill" in ctx.events
    assert ("join", None) in ctx.events
    assert not ctx.process.is_alive()


def test_index_isolated_join_cleanup_error_still_returns_timeout_partial(
    tmp_path, monkeypatch, temp_project
):
    project_dir, engine = temp_project
    ctx = _FakeCtx(stubborn=True, join_raises=True)
    with patch("multiprocessing.get_context", return_value=ctx):
        res = engine.index_isolated(project_dir=str(project_dir), budget_s=1.0)

    assert res["status"] == "partial"
    assert res["error"] == "Indexing budget exceeded"
    assert "terminate" in ctx.events
    assert ("join", 5.0) in ctx.events
    assert "kill" in ctx.events
    assert ("join", None) in ctx.events
    assert not ctx.process.is_alive()


def test_index_isolated_real_worker_exits_and_store_reopens(temp_project, monkeypatch):
    project_dir, engine = temp_project
    hook_dir = project_dir / "spawn_hook"
    hook_dir.mkdir()
    pid_path = project_dir / "worker.pid"
    db_path = project_dir / ".oem" / ".local_vector_db" / "vectors.db"
    (hook_dir / "sitecustomize.py").write_text(
        "import os\n"
        "import time\n"
        "from pathlib import Path\n"
        "from oem_knowledge.vector_store import VectorStore\n"
        'command_line = Path("/proc/self/cmdline").read_bytes()\n'
        'if b"resource_tracker" not in command_line:\n'
        '    Path(os.environ["OEM_TEST_WORKER_PID"]).write_text(str(os.getpid()), encoding="utf-8")\n'
        '    store = VectorStore(Path(os.environ["OEM_TEST_WORKER_DB"]))\n'
        "    store.close()\n"
        "    time.sleep(30.0)\n",
        encoding="utf-8",
    )
    monkeypatch.setenv(
        "PYTHONPATH", f"{hook_dir}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"
    )
    monkeypatch.setenv("OEM_TEST_WORKER_PID", str(pid_path))
    monkeypatch.setenv("OEM_TEST_WORKER_DB", str(db_path))
    result = engine.index_isolated(project_dir=str(project_dir), budget_s=2.0)
    assert result["status"] == "partial"
    assert result["error"] == "Indexing budget exceeded"
    worker_pid = int((project_dir / "worker.pid").read_text(encoding="utf-8"))
    for _ in range(20):
        try:
            os.kill(worker_pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        pytest.fail("isolated worker is still alive")
    from oem_knowledge.vector_store import VectorStore

    db_path = project_dir / ".oem" / ".local_vector_db" / "vectors.db"
    with engine.search._index_lock():
        store = VectorStore(db_path)
        try:
            store.upsert(
                "post-timeout", "post-timeout", {"source": "post-timeout"}, None
            )
            assert store.count() == 1
        finally:
            store.close()


def test_run_isolated_index_sets_offline_env_and_succeeds(temp_project):
    project_dir, engine = temp_project
    prev_hf = os.environ.get("HF_HUB_OFFLINE")
    prev_tf = os.environ.get("TRANSFORMERS_OFFLINE")
    try:
        res = run_isolated_index(str(project_dir), budget_s=10.0)
        assert os.environ.get("HF_HUB_OFFLINE") == "1"
        assert os.environ.get("TRANSFORMERS_OFFLINE") == "1"
        assert res["status"] == "success"
    finally:
        for key, prev in (
            ("HF_HUB_OFFLINE", prev_hf),
            ("TRANSFORMERS_OFFLINE", prev_tf),
        ):
            if prev is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prev


class _FakeErrorQueue:
    def get(self, timeout=None):
        return {"status": "error", "error": "worker boom"}


class _FakeFinishedProc:
    def start(self):
        pass

    def join(self, timeout=None):
        return None

    def is_alive(self):
        return False

    def terminate(self):
        pass


class _FakeErrorCtx:
    def Queue(self):
        return _FakeErrorQueue()

    def Process(self, target, args):
        return _FakeFinishedProc()


class _FakeSearchIndex:
    def index_all(self, progress_callback=None, budget_seconds=None):
        raise RuntimeError("boom")


class _FakeEngine:
    def __init__(self, *args, **kwargs):
        self.search = _FakeSearchIndex()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class _DeadlineSearch:
    def __init__(self, user_result):
        self.user_result = user_result
        self.index_all_call = None
        self.user_events_call = None

    def index_all(self, progress_callback=None, budget_seconds=None, _deadline=None):
        self.index_all_call = {
            "progress_callback": progress_callback,
            "budget_seconds": budget_seconds,
            "_deadline": _deadline,
        }
        return {"status": "success"}

    def index_user_events(self, budget_seconds=None, _deadline=None):
        self.user_events_call = {
            "budget_seconds": budget_seconds,
            "_deadline": _deadline,
        }
        return self.user_result


class _DeadlineEngine:
    def __init__(self, search):
        self.search = search

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def test_run_isolated_index_shares_deadline_and_propagates_user_partial(tmp_path):
    search = _DeadlineSearch(
        {"status": "partial", "reason": "user events indexing failed: disk"}
    )
    fake_engine = _DeadlineEngine(search)
    clock = [100.0, 100.0, 100.25, 100.25]
    with (
        patch.object(oem_knowledge.engine, "KnowledgeEngine", return_value=fake_engine),
        patch(
            "oem_knowledge.services.embedding_worker.time.monotonic", side_effect=clock
        ),
    ):
        result = run_isolated_index(str(tmp_path), budget_s=10.0)
    assert search.index_all_call["_deadline"] == 110.0
    assert search.user_events_call["_deadline"] == 110.0
    assert search.user_events_call["budget_seconds"] == pytest.approx(9.75)
    assert result["status"] == "partial"
    assert result["error"] == "user events indexing failed: disk"
    assert result["user_events"]["status"] == "partial"


def test_run_isolated_index_propagates_user_error_as_partial(tmp_path):
    search = _DeadlineSearch({"status": "error", "reason": "user failure"})
    fake_engine = _DeadlineEngine(search)
    clock = [100.0, 100.0, 100.25, 100.25]
    with (
        patch.object(oem_knowledge.engine, "KnowledgeEngine", return_value=fake_engine),
        patch(
            "oem_knowledge.services.embedding_worker.time.monotonic", side_effect=clock
        ),
    ):
        result = run_isolated_index(str(tmp_path), budget_s=10.0)
    assert result["status"] == "partial"
    assert result["user_events"]["status"] == "error"
    assert result["error"] == "user failure"


def test_run_isolated_index_skips_user_phase_after_shared_deadline(tmp_path):
    search = _DeadlineSearch({"status": "success", "reason": None})
    fake_engine = _DeadlineEngine(search)
    clock = [0.0, 0.0, 1.0]
    with (
        patch.object(oem_knowledge.engine, "KnowledgeEngine", return_value=fake_engine),
        patch(
            "oem_knowledge.services.embedding_worker.time.monotonic", side_effect=clock
        ),
    ):
        result = run_isolated_index(str(tmp_path), budget_s=1.0)
    assert search.user_events_call is None
    assert result["status"] == "partial"
    assert result["error"] == "Indexing budget exceeded"
    assert result["user_events"]["reason"] == "Indexing budget exceeded"


def test_index_isolated_worker_error_becomes_partial(tmp_path):
    engine = KnowledgeEngine(tmp_path)
    with patch("multiprocessing.get_context", return_value=_FakeErrorCtx()):
        result = engine.index_isolated(project_dir=str(tmp_path), budget_s=1.0)

    assert result["status"] == "partial"
    assert result["error"] == "worker boom"


def test_index_isolated_hands_off_large_result_from_importable_worker(tmp_path, monkeypatch):
    module = tmp_path / "large_worker.py"
    module.write_text(
        "def target(project_dir, budget_s, result_queue, deadline):\n"
        "    result_queue.put({'status': 'success', 'payload': 'x' * (1024 * 1024 + 1)})\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    import large_worker

    engine = KnowledgeEngine(tmp_path)
    with patch.object(oem_knowledge.engine, "_worker_main", large_worker.target):
        result = engine.index_isolated(project_dir=str(tmp_path), budget_s=10.0)

    assert result["status"] == "success"
    assert len(result["payload"]) > 1024 * 1024


class _LivenessErrorQueue:
    def __init__(self):
        self.closed = False

    def get(self, timeout=None):
        raise queue.Empty()

    def cancel_join_thread(self):
        pass

    def close(self):
        self.closed = True


class _LivenessErrorProc:
    def start(self):
        pass

    def join(self, timeout=None):
        pass

    def is_alive(self):
        raise OSError("liveness unavailable")


class _LivenessErrorCtx:
    def __init__(self):
        self.queue = _LivenessErrorQueue()

    def Queue(self):
        return self.queue

    def Process(self, target, args):
        return _LivenessErrorProc()


def test_index_isolated_closes_queue_on_liveness_error(tmp_path):
    ctx = _LivenessErrorCtx()
    engine = KnowledgeEngine(tmp_path)
    with patch("multiprocessing.get_context", return_value=ctx), pytest.raises(
        RuntimeError, match="unable to determine isolated index worker liveness"
    ):
        engine.index_isolated(project_dir=str(tmp_path), budget_s=1.0)
    assert ctx.queue.closed


def test_run_isolated_index_worker_exception_returns_error_dict(tmp_path):
    prev_hf = os.environ.get("HF_HUB_OFFLINE")
    prev_tf = os.environ.get("TRANSFORMERS_OFFLINE")
    try:
        with patch.object(oem_knowledge.engine, "KnowledgeEngine", _FakeEngine):
            result = run_isolated_index(str(tmp_path), budget_s=1.0)
        assert isinstance(result, dict)
        assert result["status"] == "error"
        assert "boom" in result["error"]
    finally:
        for key, prev in (
            ("HF_HUB_OFFLINE", prev_hf),
            ("TRANSFORMERS_OFFLINE", prev_tf),
        ):
            if prev is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prev
