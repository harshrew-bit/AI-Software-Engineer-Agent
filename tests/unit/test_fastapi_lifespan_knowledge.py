"""Unit and ASGI integration tests for M2F.3 Subtask 4: FastAPI lifespan and route integration."""

import asyncio
import threading
from pathlib import Path
from typing import Any, Dict, List

import git
import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.agents.schemas import PlanGenerationOutput, ReviewSummaryOutput
from app.api.routes import task_service as module_task_service
from app.database import session as db_session
from app.database.repository import TaskRepository
from app.database.session import get_db_session
from app.knowledge.service import KnowledgeService
from app.llm.base import LLMResponse, ToolCallRequest
from app.llm.mock import MockLLMClient
from app.main import app as module_app
from app.main import create_app
from app.models.db_models import Base
from app.models.state import PlanStep
from app.models.task import CreateTaskRequest
from app.services.task_service import TaskManagerService
from app.services.workspace_service import WorkspaceService


def _isolated_settings(test_settings, tmp_path: Path, name: str = "app", *, enabled: bool = True):
    root = tmp_path / name
    return test_settings.model_copy(
        update={
            "knowledge_enabled": enabled,
            "knowledge_database_url": f"sqlite+aiosqlite:///{root / 'knowledge.db'}",
            "knowledge_okf_root": root / "knowledge_okf",
            "workspaces_root": root / "workspaces",
        }
    )


def _init_bare_remote_and_seed(tmp_path: Path, name: str, files: Dict[str, str]) -> Path:
    remote_dir = tmp_path / f"remote_{name}.git"
    git.Repo.init(str(remote_dir), bare=True)

    seed_dir = tmp_path / f"seed_{name}"
    seed_repo = git.Repo.init(str(seed_dir))
    for rel_path, content in files.items():
        target = seed_dir / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    seed_repo.git.add(A=True)
    seed_repo.index.commit("Initial commit")
    seed_repo.create_head("main")
    seed_repo.create_remote("origin", str(remote_dir))
    seed_repo.git.push("origin", "main:main")
    return remote_dir


async def _wait_for_task_status(
    client: AsyncClient,
    task_id: str,
    target_statuses: tuple[str, ...],
    *,
    bg_tasks: List[asyncio.Task[Any]],
) -> Dict[str, Any]:
    """Wait deterministically by yielding while checking status until terminal/target status or background exit."""
    for _ in range(500):
        resp = await client.get(f"/api/v1/tasks/{task_id}")
        assert resp.status_code == 200
        data = resp.json()
        if data["status"] in target_statuses:
            return data
        if bg_tasks and all(t.done() for t in bg_tasks):
            resp2 = await client.get(f"/api/v1/tasks/{task_id}")
            assert resp2.status_code == 200
            return resp2.json()
        await asyncio.sleep(0.01)
    raise AssertionError(f"Task '{task_id}' did not reach {target_statuses}; last={data}")


@pytest.fixture
async def isolated_task_db(tmp_path, monkeypatch):
    """Redirect process-global app.database.session helpers to a temporary task SQLite DB.

    Note: In production, app/database/session.py configures the task database globally
    rather than per FastAPI app instance; this fixture isolates that shared DB per test.
    """
    db_path = tmp_path / "global_tasks_test.db"
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{db_path}",
        echo=False,
        connect_args={"timeout": 30},
    )
    sf = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False, autoflush=False)

    orig_engine = db_session._engine
    orig_sf = db_session._session_factory
    db_session._engine = engine
    db_session._session_factory = sf

    class _FactoryProxy:
        def __call__(self):
            return sf()

    proxy = _FactoryProxy()
    monkeypatch.setattr("app.database.session.get_engine", lambda: engine)
    monkeypatch.setattr("app.database.session.get_session_factory", lambda: proxy)
    monkeypatch.setattr("app.main.get_session_factory", lambda: proxy)
    monkeypatch.setattr("app.services.task_service.get_session_factory", lambda: proxy)

    async def _local_init_db(target_engine=None):
        eng = target_engine or engine
        async with eng.begin() as conn:
            await conn.exec_driver_sql("PRAGMA journal_mode=WAL")
            await conn.run_sync(Base.metadata.create_all)

    monkeypatch.setattr("app.main.init_db", _local_init_db)

    try:
        await _local_init_db(engine)
        yield sf
    finally:
        db_session._engine = orig_engine
        db_session._session_factory = orig_sf
        await engine.dispose()


# ---------------------------------------------------------------------------
# 1. App-scoped TaskManagerService, create_app Validation, and Route DI
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_create_app_isolates_task_service_and_validates_settings_conflicts(
    tmp_path, test_settings, isolated_task_db
):
    """Each create_app() owns an isolated TaskManagerService, rejects conflicting settings, and preserves module app."""
    settings_a = _isolated_settings(test_settings, tmp_path, "app_a")
    settings_b = _isolated_settings(test_settings, tmp_path, "app_b")

    svc_a = TaskManagerService(
        llm_client=MockLLMClient(),
        workspace_service=WorkspaceService(root_dir=settings_a.workspaces_root),
        settings=settings_a,
    )
    svc_b = TaskManagerService(
        llm_client=MockLLMClient(),
        workspace_service=WorkspaceService(root_dir=settings_b.workspaces_root),
        settings=settings_b,
    )

    app_a = create_app(task_manager=svc_a)
    app_b = create_app(task_manager=svc_b, settings=settings_b.model_copy())
    app_c = create_app(settings=_isolated_settings(test_settings, tmp_path, "app_c"))

    # Conflicting task_manager + settings must raise ValueError without mutating task_manager
    with pytest.raises(ValueError, match="Conflicting 'settings'"):
        create_app(task_manager=svc_a, settings=settings_b)
    assert svc_a.settings == settings_a

    # Each created app holds its own TaskManagerService distinct from module default
    assert app_a.state.task_service is svc_a
    assert app_b.state.task_service is svc_b
    assert app_c.state.task_service is not svc_a
    assert app_c.state.task_service is not svc_b
    assert app_a.state.task_service is not module_task_service
    assert module_app.state.task_service is module_task_service

    # Verify HTTP routes resolve request.app.state.task_service rather than module_task_service
    orig_create = svc_a.create_and_start_task
    routed_to: List[str] = []

    async def _SpyCreate(req, session):
        routed_to.append("svc_a")
        return await orig_create(req, session)

    svc_a.create_and_start_task = _SpyCreate  # type: ignore[method-assign]

    async def _override_db():
        async with isolated_task_db() as s:
            try:
                yield s
                await s.commit()
            except Exception:
                await s.rollback()
                raise

    app_a.dependency_overrides[get_db_session] = _override_db

    async with app_a.router.lifespan_context(app_a):
        async with AsyncClient(transport=ASGITransport(app=app_a), base_url="http://test") as client:
            resp = await client.post(
                "/api/v1/tasks",
                json={
                    "repository_url": "https://github.com/example/route-di",
                    "user_instruction": "Verify app-scoped dependency injection",
                    "base_branch": "main",
                },
            )
            assert resp.status_code == 201
            tid = resp.json()["id"]
            cancel_resp = await client.post(f"/api/v1/tasks/{tid}/cancel")
            assert cancel_resp.status_code == 200
            bg = svc_a._active_tasks.get(tid)
            if bg is not None:
                try:
                    await bg
                except asyncio.CancelledError:
                    pass

    assert routed_to == ["svc_a"]


# ---------------------------------------------------------------------------
# 2. Lifespan State Transitions Under startup_knowledge_runtime(initialize_service=False)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_lifespan_state_transitions_lazy_sqlite_init_and_clean_shutdown(
    tmp_path, test_settings, isolated_task_db
):
    """Verify exact runtime, KnowledgeService, and SQLite states at startup, post-workflow, and shutdown."""
    settings = _isolated_settings(test_settings, tmp_path, "lifecycle_states")
    settings.ensure_directories()
    knowledge_db_file = tmp_path / "lifecycle_states" / "knowledge.db"
    svc = TaskManagerService(
        llm_client=MockLLMClient(),
        workspace_service=WorkspaceService(root_dir=settings.workspaces_root),
        settings=settings,
    )
    app_inst = create_app(task_manager=svc)

    # Case A: Lifespan entry & exit without running a workflow keeps SQLite uninitialized
    async with app_inst.router.lifespan_context(app_inst):
        assert svc._runtime is not None
        assert svc._runtime.state == "active"
        assert svc._runtime.initialized is False
        assert svc._runtime.init_task is None
        ks = svc.knowledge_service
        assert ks is not None
        assert ks._initialized is False
        assert ks._closed is False
        assert ks._closing is False
        assert ks._store is None
        assert not knowledge_db_file.exists()

    assert ks._closed is True
    assert ks._closing is True
    assert svc._runtime.state == "closed"
    assert svc.knowledge_service is None
    assert not knowledge_db_file.exists()

    # Case B: Lifespan entry + workflow execution lazily initializes SQLite then disposes cleanly on exit
    ws_dir = tmp_path / "ws_state_check"
    git_mgr = git.Repo.init(str(ws_dir))
    (ws_dir / "mod.py").write_text("def hello():\n    return 'world'\n", encoding="utf-8")
    git_mgr.git.add(A=True)
    git_mgr.index.commit("Initial commit")

    async with app_inst.router.lifespan_context(app_inst):
        ks2 = svc.knowledge_service
        assert ks2 is not None
        assert ks2 is not ks
        assert ks2._initialized is False
        assert ks2._store is None

        analysis = await ks2.analyze_repository(ws_dir, task_id="task_state_wf")
        assert analysis.metadata.persisted is True
        assert ks2._store is not None
        assert ks2._initialized is True
        assert knowledge_db_file.exists()
        # TaskManagerService runtime.initialized stays False because initialize_service=False
        assert svc._runtime.initialized is False

    assert ks2._closed is True
    assert svc._runtime.state == "closed"
    assert svc.knowledge_service is None


# ---------------------------------------------------------------------------
# 3. Partial Startup Failure & Cross-Loop Rejection
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_partial_startup_failure_cleans_same_loop_runtime_and_preserves_cross_loop(
    tmp_path, test_settings, isolated_task_db, monkeypatch
):
    """Same-loop partial startup failure closes the attached service; cross-loop failure leaves Loop A intact."""
    settings = _isolated_settings(test_settings, tmp_path, "partial_startup")
    svc = TaskManagerService(
        llm_client=MockLLMClient(),
        workspace_service=WorkspaceService(root_dir=settings.workspaces_root),
        settings=settings,
    )
    app_inst = create_app(task_manager=svc)

    orig_startup = svc.startup_knowledge_runtime

    async def failing_partial_startup(*, initialize_service: bool = False):
        await orig_startup(initialize_service=initialize_service)
        assert svc.knowledge_service is not None
        raise RuntimeError("boom after attaching KnowledgeService")

    monkeypatch.setattr(svc, "startup_knowledge_runtime", failing_partial_startup)

    with pytest.raises(RuntimeError, match="boom after attaching KnowledgeService"):
        async with app_inst.router.lifespan_context(app_inst):
            pytest.fail("lifespan body must not execute when startup fails")

    assert svc._runtime is not None
    assert svc._runtime.state == "closed"
    assert svc.knowledge_service is None

    # Restore real startup and verify cross-loop startup failure does NOT close Loop A's service
    monkeypatch.setattr(svc, "startup_knowledge_runtime", orig_startup)

    loop_a_ready = threading.Event()
    loop_b_done = threading.Event()
    loop_b_errors: List[BaseException] = []

    def _run_loop_b():
        loop_b = asyncio.new_event_loop()
        try:
            assert loop_a_ready.wait(timeout=5.0)
            async def _attempt():
                async with app_inst.router.lifespan_context(app_inst):
                    pass
            with pytest.raises(RuntimeError, match="different event loop"):
                loop_b.run_until_complete(_attempt())
        except BaseException as exc:
            loop_b_errors.append(exc)
        finally:
            loop_b.close()
            loop_b_done.set()

    async with app_inst.router.lifespan_context(app_inst):
        ks_a = svc.knowledge_service
        assert ks_a is not None
        t = threading.Thread(target=_run_loop_b)
        t.start()
        loop_a_ready.set()
        assert await asyncio.to_thread(loop_b_done.wait, 5.0)
        await asyncio.to_thread(t.join, 5.0)
        assert not loop_b_errors
        assert svc._runtime is not None
        assert svc._runtime.state == "active"
        assert ks_a._closed is False

    assert ks_a._closed is True
    assert svc._runtime.state == "closed"


@pytest.mark.asyncio
async def test_cross_loop_rejection_occurs_before_init_db_and_orphan_recovery(
    tmp_path, test_settings, isolated_task_db, monkeypatch
):
    """Cross-loop ownership rejection aborts lifespan before init_db() or orphaned-task recovery run."""
    from app.models.enums import TaskStatus, WorkflowPhase

    settings = _isolated_settings(test_settings, tmp_path, "cross_loop_order")
    svc = TaskManagerService(
        llm_client=MockLLMClient(),
        workspace_service=WorkspaceService(root_dir=settings.workspaces_root),
        settings=settings,
    )
    app_inst = create_app(task_manager=svc)

    init_db_calls_after_a = 0
    recovery_factory_calls_after_a = 0
    orig_init_db = __import__("app.main", fromlist=["init_db"]).init_db
    orig_get_sf = __import__("app.main", fromlist=["get_session_factory"]).get_session_factory
    counting_enabled = False

    async def counting_init_db(*args, **kwargs):
        nonlocal init_db_calls_after_a
        if counting_enabled:
            init_db_calls_after_a += 1
        return await orig_init_db(*args, **kwargs)

    def counting_get_sf(*args, **kwargs):
        nonlocal recovery_factory_calls_after_a
        if counting_enabled:
            recovery_factory_calls_after_a += 1
        return orig_get_sf(*args, **kwargs)

    monkeypatch.setattr("app.main.init_db", counting_init_db)
    monkeypatch.setattr("app.main.get_session_factory", counting_get_sf)

    loop_a_ready = threading.Event()
    loop_b_done = threading.Event()
    loop_b_errors: List[BaseException] = []

    def _attempt_loop_b():
        loop_b = asyncio.new_event_loop()
        try:
            assert loop_a_ready.wait(timeout=5.0)
            async def _enter():
                async with app_inst.router.lifespan_context(app_inst):
                    pass
            with pytest.raises(RuntimeError, match="different event loop"):
                loop_b.run_until_complete(_enter())
        except BaseException as exc:
            loop_b_errors.append(exc)
        finally:
            loop_b.close()
            loop_b_done.set()

    async with app_inst.router.lifespan_context(app_inst):
        ks_a = svc.knowledge_service
        assert ks_a is not None

        # Create a RUNNING task on Loop A that must NOT be marked FAILED by Loop B's rejected startup
        async with isolated_task_db() as s:
            repo = TaskRepository(s)
            await repo.create_task(
                task_id="task-active-preserve",
                repository_url="https://github.com/example/preserve",
                user_instruction="Must remain running",
                workspace_path=str(tmp_path / "ws_preserve"),
            )
            await repo.update_task_phase(
                task_id="task-active-preserve",
                phase=WorkflowPhase.CODING,
                status=TaskStatus.RUNNING,
            )
            await s.commit()

        counting_enabled = True
        t = threading.Thread(target=_attempt_loop_b)
        t.start()
        loop_a_ready.set()
        assert await asyncio.to_thread(loop_b_done.wait, 5.0)
        await asyncio.to_thread(t.join, 5.0)
        counting_enabled = False

        assert not loop_b_errors
        assert init_db_calls_after_a == 0
        assert recovery_factory_calls_after_a == 0
        assert ks_a._closed is False

        async with isolated_task_db() as check_s:
            row = await TaskRepository(check_s).get_task("task-active-preserve")
            assert row is not None
            assert row.status == TaskStatus.RUNNING.value

    assert ks_a._closed is True


@pytest.mark.asyncio
async def test_init_db_failure_after_runtime_binding_closes_same_loop_runtime_and_preserves_db_error(
    tmp_path, test_settings, isolated_task_db, monkeypatch
):
    """If init_db() raises after runtime binding, same-loop runtime shuts down and DB error always propagates."""
    settings = _isolated_settings(test_settings, tmp_path, "init_db_fail")
    svc = TaskManagerService(
        llm_client=MockLLMClient(),
        workspace_service=WorkspaceService(root_dir=settings.workspaces_root),
        settings=settings,
    )
    app_inst = create_app(task_manager=svc)

    # Case A: init_db() fails and shutdown succeeds -> runtime closed cleanly, DB error propagates
    async def failing_init_db(*args, **kwargs):
        raise RuntimeError("primary database init failure")

    monkeypatch.setattr("app.main.init_db", failing_init_db)

    with pytest.raises(RuntimeError, match="primary database init failure"):
        async with app_inst.router.lifespan_context(app_inst):
            pytest.fail("lifespan body must not execute when init_db fails")

    assert svc._runtime is not None
    assert svc._runtime.state == "closed"
    assert svc.knowledge_service is None

    # Case B: init_db() fails AND shutdown_knowledge_runtime() cleanup also fails ->
    # original database exception still propagates without replacement, close_failed retained.
    orig_close = KnowledgeService.close

    async def failing_close(self):
        raise OSError("secondary shutdown failure")

    monkeypatch.setattr(KnowledgeService, "close", failing_close)

    with pytest.raises(RuntimeError, match="primary database init failure") as exc_info:
        async with app_inst.router.lifespan_context(app_inst):
            pytest.fail("lifespan body must not execute when init_db fails")

    notes = getattr(exc_info.value, "__notes__", [])
    assert any("secondary shutdown failure" in n for n in notes)
    assert svc._runtime.state == "close_failed"
    assert isinstance(svc._runtime.last_close_error, OSError)

    # Same-loop cleanup retry succeeds once close() is restored
    monkeypatch.setattr(KnowledgeService, "close", orig_close)
    await svc.shutdown_knowledge_runtime()
    assert svc._runtime.state == "closed"
    assert svc.knowledge_service is None


# ---------------------------------------------------------------------------
# 4. Deterministic Cross-Loop Sequential Reuse & Parallel Isolated Apps
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sequential_cross_loop_reuse_and_parallel_isolated_apps(
    tmp_path, test_settings, isolated_task_db
):
    """Sequential lifespans across loops obtain fresh services; concurrent isolated apps share Barrier without conflict."""
    settings_seq = _isolated_settings(test_settings, tmp_path, "seq_reuse")
    svc_seq = TaskManagerService(
        llm_client=MockLLMClient(),
        workspace_service=WorkspaceService(root_dir=settings_seq.workspaces_root),
        settings=settings_seq,
    )
    app_seq = create_app(task_manager=svc_seq)

    async with app_seq.router.lifespan_context(app_seq):
        ks_a = svc_seq.knowledge_service
        assert ks_a is not None
    assert ks_a._closed is True

    loop_b_ks: List[KnowledgeService] = []
    loop_b_errs: List[BaseException] = []

    def _run_seq_loop_b():
        loop_b = asyncio.new_event_loop()
        try:
            async def _cycle():
                async with app_seq.router.lifespan_context(app_seq):
                    assert svc_seq.knowledge_service is not None
                    loop_b_ks.append(svc_seq.knowledge_service)
            loop_b.run_until_complete(_cycle())
        except BaseException as exc:
            loop_b_errs.append(exc)
        finally:
            loop_b.close()

    t_seq = threading.Thread(target=_run_seq_loop_b)
    t_seq.start()
    await asyncio.to_thread(t_seq.join, 5.0)
    assert not loop_b_errs
    assert len(loop_b_ks) == 1
    assert loop_b_ks[0] is not ks_a
    assert loop_b_ks[0]._closed is True

    # Two independent create_app() instances synchronized concurrently via threading.Barrier
    barrier = threading.Barrier(2, timeout=5.0)
    concurrent_errors: List[BaseException] = []
    observed_services: Dict[str, KnowledgeService] = {}

    def _run_isolated_app(tag: str):
        loop = asyncio.new_event_loop()
        try:
            s = _isolated_settings(test_settings, tmp_path, f"parallel_{tag}")
            mgr = TaskManagerService(
                llm_client=MockLLMClient(),
                workspace_service=WorkspaceService(root_dir=s.workspaces_root),
                settings=s,
            )
            isolated_app = create_app(task_manager=mgr)

            async def _run():
                async with isolated_app.router.lifespan_context(isolated_app):
                    ks = mgr.knowledge_service
                    assert ks is not None
                    observed_services[tag] = ks
                    barrier.wait()
            loop.run_until_complete(_run())
        except BaseException as exc:
            concurrent_errors.append(exc)
        finally:
            loop.close()

    t1 = threading.Thread(target=_run_isolated_app, args=("one",))
    t2 = threading.Thread(target=_run_isolated_app, args=("two",))
    t1.start()
    t2.start()
    await asyncio.to_thread(t1.join, 10.0)
    await asyncio.to_thread(t2.join, 10.0)

    assert not concurrent_errors
    assert len(observed_services) == 2
    assert observed_services["one"] is not observed_services["two"]
    assert observed_services["one"]._closed is True
    assert observed_services["two"]._closed is True


# ---------------------------------------------------------------------------
# 5. Shutdown Failure Propagation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_lifespan_propagates_shutdown_failure_and_allows_same_loop_retry(
    tmp_path, test_settings, isolated_task_db, monkeypatch
):
    """Lifespan exit propagates KnowledgeService.close() failures openly and retains close_failed state."""
    settings = _isolated_settings(test_settings, tmp_path, "shutdown_fail")
    svc = TaskManagerService(
        llm_client=MockLLMClient(),
        workspace_service=WorkspaceService(root_dir=settings.workspaces_root),
        settings=settings,
    )
    app_inst = create_app(task_manager=svc)

    orig_close = KnowledgeService.close
    fail_once = True

    async def failing_close(self):
        nonlocal fail_once
        if fail_once:
            fail_once = False
            raise OSError("simulated close error during lifespan shutdown")
        await orig_close(self)

    monkeypatch.setattr(KnowledgeService, "close", failing_close)

    with pytest.raises(OSError, match="simulated close error during lifespan shutdown"):
        async with app_inst.router.lifespan_context(app_inst):
            assert svc.knowledge_service is not None

    assert svc._runtime is not None
    assert svc._runtime.state == "close_failed"
    assert isinstance(svc._runtime.last_close_error, OSError)

    # Cross-loop retry blocked deterministically while same-loop retry closes cleanly
    cross_loop_checked = threading.Event()
    cross_errs: List[BaseException] = []

    def _reject_cross():
        loop_b = asyncio.new_event_loop()
        try:
            async def _attempt():
                await svc.shutdown_knowledge_runtime()
            with pytest.raises(RuntimeError, match="different event loop"):
                loop_b.run_until_complete(_attempt())
        except BaseException as exc:
            cross_errs.append(exc)
        finally:
            loop_b.close()
            cross_loop_checked.set()

    t = threading.Thread(target=_reject_cross)
    t.start()
    assert await asyncio.to_thread(cross_loop_checked.wait, 5.0)
    await asyncio.to_thread(t.join, 5.0)
    assert not cross_errs

    await svc.shutdown_knowledge_runtime()
    assert svc._runtime.state == "closed"
    assert svc.knowledge_service is None


# ---------------------------------------------------------------------------
# 6. Deterministic Shutdown Drain & Non-Cancellation of _active_tasks
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_lifespan_drains_active_knowledge_op_without_cancelling_workflow_tasks(
    tmp_path, test_settings, isolated_task_db, monkeypatch
):
    """Lifespan shutdown drains active analyze_repository ops via events and never cancels _active_tasks."""
    settings = _isolated_settings(test_settings, tmp_path, "drain_and_noncancel")
    mock_llm = MockLLMClient(default_response="Done coding")
    mock_llm.set_structured_response(
        "PlanGenerationOutput",
        PlanGenerationOutput(
            objective="Modify app.py",
            architecture_overview="Edit app.py",
            steps=[PlanStep(step_id=1, title="Edit", description="Edit app.py")],
        ),
    )
    mock_llm.add_canned_response(
        LLMResponse(
            content="Creating output.py",
            tool_calls=[
                ToolCallRequest(
                    id="call_create_1",
                    name="create_file",
                    arguments={"file_path": "output.py", "content": "def gen():\n    return 1\n"},
                )
            ],
        )
    )
    mock_llm.add_canned_response(LLMResponse(content="Finished coding", tool_calls=[]))
    mock_llm.set_structured_response(
        "ReviewSummaryOutput",
        ReviewSummaryOutput(
            summary="Added output.py",
            commit_message="feat: add output.py",
            is_ready_for_commit=True,
        ),
    )

    remote_dir = _init_bare_remote_and_seed(
        tmp_path,
        "drain_repo",
        {
            "app.py": "def run():\n    return True\n",
            "test_app.py": "def test_run():\n    assert True\n",
        },
    )

    svc = TaskManagerService(
        llm_client=mock_llm,
        workspace_service=WorkspaceService(root_dir=settings.workspaces_root),
        settings=settings,
    )
    app_inst = create_app(task_manager=svc)

    op_entered = asyncio.Event()
    release_op = asyncio.Event()
    shutdown_started = asyncio.Event()
    op_cancelled = False

    orig_verify = KnowledgeService._verify_snapshot_freshness_unlocked
    orig_close = KnowledgeService.close

    async def gated_verify(self, *args, **kwargs):
        nonlocal op_cancelled
        op_entered.set()
        try:
            await release_op.wait()
        except asyncio.CancelledError:
            op_cancelled = True
            raise
        return await orig_verify(self, *args, **kwargs)

    async def tracked_close(self):
        if self is ks:
            assert self._active_ops >= 1
            assert self._ops_drained.is_set() is False
            shutdown_started.set()
        await orig_close(self)

    monkeypatch.setattr(KnowledgeService, "_verify_snapshot_freshness_unlocked", gated_verify)
    monkeypatch.setattr(KnowledgeService, "close", tracked_close)

    lifespan_ctx = app_inst.router.lifespan_context(app_inst)
    await lifespan_ctx.__aenter__()

    async with isolated_task_db() as s:
        task_resp = await svc.create_and_start_task(
            CreateTaskRequest(
                repository_url=str(remote_dir),
                user_instruction="Add output module",
                base_branch="main",
                max_retries=1,
            ),
            s,
        )
        await s.commit()

    bg_task = svc._active_tasks[task_resp.id]
    await op_entered.wait()
    ks = svc.knowledge_service
    assert ks is not None
    assert ks._active_ops == 1
    assert ks._ops_drained.is_set() is False

    # Begin lifespan exit concurrently and confirm ks.close() waits for op to drain
    exit_task = asyncio.create_task(lifespan_ctx.__aexit__(None, None, None))
    await shutdown_started.wait()
    assert not exit_task.done()
    assert not bg_task.cancelled()

    # Release the operation WHILE shutdown is waiting
    release_op.set()
    await exit_task
    await bg_task

    assert op_cancelled is False
    assert bg_task.cancelled() is False
    assert ks._closed is True
    assert svc.knowledge_service is None
    assert svc._runtime is not None and svc._runtime.state == "closed"

    # Non-knowledge background task in _active_tasks is NOT cancelled on lifespan exit,
    # whereas explicit POST /cancel still cancels normally
    app_cancel = create_app(
        task_manager=TaskManagerService(
            llm_client=MockLLMClient(),
            workspace_service=WorkspaceService(root_dir=settings.workspaces_root),
            settings=settings,
        )
    )
    svc2 = app_cancel.state.task_service
    non_ks_started = asyncio.Event()
    release_non_ks = asyncio.Event()
    non_ks_cancelled = False

    async def _independent_worker():
        nonlocal non_ks_cancelled
        non_ks_started.set()
        try:
            await release_non_ks.wait()
            return "ok"
        except asyncio.CancelledError:
            non_ks_cancelled = True
            raise

    async with app_cancel.router.lifespan_context(app_cancel):
        independent_bg = asyncio.create_task(_independent_worker())
        svc2._active_tasks["task-non-ks"] = independent_bg
        await non_ks_started.wait()

    assert not independent_bg.cancelled()
    assert not independent_bg.done()
    assert non_ks_cancelled is False
    release_non_ks.set()
    assert await independent_bg == "ok"


# ---------------------------------------------------------------------------
# 7. End-to-End API Route + SQLite + OKF + Approval Resume Integration
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_end_to_end_api_lifespan_knowledge_okf_and_approval_resume(
    tmp_path, test_settings, isolated_task_db
):
    """End-to-end API workflow under lifespan builds SQLite + OKF outside workspace, pauses minimally, and resumes."""
    settings = _isolated_settings(test_settings, tmp_path, "e2e_api")
    remote_dir = _init_bare_remote_and_seed(
        tmp_path,
        "e2e_repo",
        {
            "old_file.py": "def legacy():\n    return 0\n",
            "test_e2e.py": "def test_pass():\n    assert True\n",
        },
    )

    mock_llm = MockLLMClient(default_response="Completed task")
    mock_llm.set_structured_response(
        "PlanGenerationOutput",
        PlanGenerationOutput(
            objective="Remove old_file.py cleanly",
            architecture_overview="Delete old_file.py and run tests",
            steps=[PlanStep(step_id=1, title="Delete old_file", description="Delete old_file.py")],
        ),
    )
    # First coding pass requests dangerous delete_file (triggers PAUSED_FOR_APPROVAL)
    mock_llm.add_canned_response(
        LLMResponse(
            content="Requesting delete_file",
            tool_calls=[
                ToolCallRequest(
                    id="call_del_e2e",
                    name="delete_file",
                    arguments={"file_path": "old_file.py"},
                )
            ],
        )
    )
    # Second coding pass (after approval resume) completes coding cleanly
    mock_llm.add_canned_response(LLMResponse(content="Cleanup complete after approval", tool_calls=[]))
    mock_llm.set_structured_response(
        "ReviewSummaryOutput",
        ReviewSummaryOutput(
            summary="Deleted old_file.py with human approval",
            commit_message="chore: delete old_file.py",
            is_ready_for_commit=True,
        ),
    )

    svc = TaskManagerService(
        llm_client=mock_llm,
        workspace_service=WorkspaceService(root_dir=settings.workspaces_root),
        settings=settings,
    )
    app_e2e = create_app(task_manager=svc)

    async def _override_db():
        async with isolated_task_db() as s:
            try:
                yield s
                await s.commit()
            except Exception:
                await s.rollback()
                raise

    app_e2e.dependency_overrides[get_db_session] = _override_db

    observed_bg: List[asyncio.Task[Any]] = []
    orig_execute = svc._execute_workflow

    async def _track_exec(*args, **kwargs):
        cur = asyncio.current_task()
        if cur is not None:
            observed_bg.append(cur)
        return await orig_execute(*args, **kwargs)

    svc._execute_workflow = _track_exec  # type: ignore[method-assign]

    async with app_e2e.router.lifespan_context(app_e2e):
        async with AsyncClient(transport=ASGITransport(app=app_e2e), base_url="http://test") as client:
            create_resp = await client.post(
                "/api/v1/tasks",
                json={
                    "repository_url": str(remote_dir),
                    "user_instruction": "Delete old_file.py cleanly",
                    "base_branch": "main",
                    "max_retries": 2,
                },
            )
            assert create_resp.status_code == 201
            task_id = create_resp.json()["id"]

            paused = await _wait_for_task_status(
                client, task_id, ("paused_for_approval", "failed", "completed"), bg_tasks=observed_bg
            )
            assert paused["status"] == "paused_for_approval"

            detail_resp = await client.get(f"/api/v1/tasks/{task_id}/detail")
            assert detail_resp.status_code == 200
            approval_id = detail_resp.json()["pending_approval"]["approval_id"]

            # Inspect minimal step snapshot and OKF retention outside workspaces_root
            async with isolated_task_db() as check_session:
                repo = TaskRepository(check_session)
                db_task = await repo.get_task(task_id, include_relations=True)
                assert db_task is not None
                assert len(db_task.steps) == 1
                snap_dict = repo.decode_step_snapshot(db_task.steps[0].state_snapshot)
                assert set(snap_dict.keys()) == {"knowledge_snapshot_id"}
                snap_id = snap_dict["knowledge_snapshot_id"]
                assert isinstance(snap_id, str) and snap_id

            okf_dir = settings.knowledge_okf_root.resolve() / task_id
            assert okf_dir.exists()
            assert not okf_dir.is_relative_to(settings.workspaces_root.resolve())

            approve_resp = await client.post(
                f"/api/v1/tasks/{task_id}/approve",
                params={"approval_id": approval_id},
                json={"approved": True, "feedback": "Proceed"},
            )
            assert approve_resp.status_code == 200
            assert approve_resp.json()["status"] == "approved"

            finished = await _wait_for_task_status(
                client, task_id, ("completed", "failed"), bg_tasks=observed_bg
            )
            assert finished["status"] == "completed"

    # Wait for any tracked background coroutines if needed (all completed above) and verify shutdown + OKF retention
    if observed_bg:
        await asyncio.gather(*observed_bg, return_exceptions=True)
    assert svc.knowledge_service is None
    assert svc._runtime is not None and svc._runtime.state == "closed"
    assert (settings.knowledge_okf_root.resolve() / task_id).exists()
