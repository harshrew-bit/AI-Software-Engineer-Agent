"""Unit and ASGI integration tests for M2F.3 Subtask 4: FastAPI lifespan and route integration."""

import asyncio
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import git
import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import SecretStr
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.agents.schemas import PlanGenerationOutput, ReviewSummaryOutput
from app.api.auth import AuthenticatedPrincipal, issue_access_token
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
from app.sandbox.local import LocalSubprocessSandbox
from app.services.task_service import TaskManagerService
from app.services.workspace_service import WorkspaceService


@pytest.fixture(autouse=True)
def _mock_local_sandbox_for_lifespan_tests(monkeypatch):
    """Use LocalSubprocessSandbox in lifespan tests when Docker is unavailable."""
    monkeypatch.setattr(
        "app.graph.nodes.get_sandbox",
        lambda workspace_path, **kwargs: LocalSubprocessSandbox(workspace_path=workspace_path),
    )
    monkeypatch.setattr(
        "app.services.task_service.get_sandbox",
        lambda workspace_path, **kwargs: LocalSubprocessSandbox(workspace_path=workspace_path),
    )


def _isolated_settings(test_settings, tmp_path: Path, name: str = "app", *, enabled: bool = True):
    root = tmp_path / name
    remotes_root = tmp_path / "remotes"
    remotes_root.mkdir(parents=True, exist_ok=True)
    return test_settings.model_copy(
        update={
            "app_env": "testing",
            "knowledge_enabled": enabled,
            "knowledge_database_url": f"sqlite+aiosqlite:///{root / 'knowledge.db'}",
            "knowledge_okf_root": root / "knowledge_okf",
            "workspaces_root": root / "workspaces",
            "allow_local_git_repositories": True,
            "allowed_local_git_roots": [remotes_root],
            "auth_secret_key": SecretStr("lifespan-test-secret-0123456789abcdef0123456789abcdef"),
        }
    )


def _auth_headers(settings, principal_id: str = "lifespan-user", is_admin: bool = False) -> Dict[str, str]:
    token, _ = issue_access_token(
        AuthenticatedPrincipal(principal_id=principal_id, is_admin=is_admin),
        settings,
    )
    return {"Authorization": f"Bearer {token}"}


def _init_bare_remote_and_seed(tmp_path: Path, name: str, files: Dict[str, str]) -> Path:
    remotes_root = tmp_path / "remotes"
    remotes_root.mkdir(parents=True, exist_ok=True)
    remote_dir = remotes_root / f"remote_{name}.git"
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
    headers: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Wait deterministically by yielding while checking status until terminal/target status or background exit."""
    for _ in range(500):
        resp = await client.get(f"/api/v1/tasks/{task_id}", headers=headers)
        assert resp.status_code == 200
        data = resp.json()
        if data["status"] in target_statuses:
            return data
        if bg_tasks and all(t.done() for t in bg_tasks):
            resp2 = await client.get(f"/api/v1/tasks/{task_id}", headers=headers)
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

    async def _SpyCreate(req, session, *args, **kwargs):
        routed_to.append("svc_a")
        return await orig_create(req, session, *args, **kwargs)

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

    headers_a = _auth_headers(settings_a)
    async with app_a.router.lifespan_context(app_a):
        async with AsyncClient(transport=ASGITransport(app=app_a), base_url="http://test") as client:
            resp = await client.post(
                "/api/v1/tasks",
                json={
                    "repository_url": "https://github.com/example/route-di",
                    "user_instruction": "Verify app-scoped dependency injection",
                    "base_branch": "main",
                },
                headers=headers_a,
            )
            assert resp.status_code == 201
            tid = resp.json()["id"]
            cancel_resp = await client.post(f"/api/v1/tasks/{tid}/cancel", headers=headers_a)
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
                owner_id="test-owner",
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
    monkeypatch.setattr("app.repository.git_manager.get_settings", lambda: settings)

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
            owner_id="test-owner",
        )
        await s.commit()

    bg_task = svc._active_tasks[task_resp.id]
    await op_entered.wait()
    ks = svc.knowledge_service
    assert ks is not None
    assert ks._active_ops == 1
    assert ks._ops_drained.is_set() is False

    # Begin non-cancelling shutdown (drain_workflows=False) concurrently and confirm ks.close() waits for op to drain
    exit_task = asyncio.create_task(svc.shutdown(drain_workflows=False))
    await shutdown_started.wait()
    assert not exit_task.done()
    assert not bg_task.cancelled()

    # Release the operation WHILE shutdown is waiting
    release_op.set()
    await exit_task
    await bg_task
    await lifespan_ctx.__aexit__(None, None, None)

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
        await svc2.shutdown(drain_workflows=False)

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
    tmp_path, test_settings, isolated_task_db, monkeypatch
):
    """End-to-end API workflow under lifespan builds SQLite + OKF outside workspace, pauses minimally, and resumes."""
    settings = _isolated_settings(test_settings, tmp_path, "e2e_api")
    monkeypatch.setattr("app.repository.git_manager.get_settings", lambda: settings)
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

    e2e_headers = _auth_headers(settings)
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
                headers=e2e_headers,
            )
            assert create_resp.status_code == 201
            task_id = create_resp.json()["id"]

            paused = await _wait_for_task_status(
                client,
                task_id,
                ("paused_for_approval", "failed", "completed"),
                bg_tasks=observed_bg,
                headers=e2e_headers,
            )
            assert paused["status"] == "paused_for_approval"

            detail_resp = await client.get(f"/api/v1/tasks/{task_id}/detail", headers=e2e_headers)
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
                headers=e2e_headers,
            )
            assert approve_resp.status_code == 200
            assert approve_resp.json()["status"] == "approved"

            finished = await _wait_for_task_status(
                client,
                task_id,
                ("completed", "failed"),
                bg_tasks=observed_bg,
                headers=e2e_headers,
            )
            assert finished["status"] == "completed"

    # Wait for any tracked background coroutines if needed (all completed above) and verify shutdown + OKF retention
    if observed_bg:
        await asyncio.gather(*observed_bg, return_exceptions=True)
    assert svc.knowledge_service is None
    assert svc._runtime is not None and svc._runtime.state == "closed"
    assert (settings.knowledge_okf_root.resolve() / task_id).exists()


# ---------------------------------------------------------------------------
# Gemini Client & TaskManagerService Shutdown Lifecycle Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_lifespan_shutdown_closes_gemini_client_once_and_shuts_down_knowledge(
    tmp_path, test_settings, isolated_task_db
):
    """Normal FastAPI lifespan exit closes GeminiLLMClient once and closes KnowledgeService."""
    from unittest.mock import AsyncMock, MagicMock
    from app.llm.gemini import GeminiLLMClient

    settings = _isolated_settings(test_settings, tmp_path, "gemini_normal_shutdown")
    gemini_client = GeminiLLMClient(api_key="test-key", timeout_seconds=5.0)
    mock_genai = MagicMock()
    mock_genai.aio.aclose = AsyncMock()
    gemini_client._client = mock_genai

    svc = TaskManagerService(
        llm_client=gemini_client,
        workspace_service=WorkspaceService(root_dir=settings.workspaces_root),
        settings=settings,
    )
    app_inst = create_app(task_manager=svc)

    async with app_inst.router.lifespan_context(app_inst):
        await svc.acquire_knowledge_service()
        assert svc._runtime is not None and svc._runtime.state == "active"

    assert mock_genai.aio.aclose.await_count == 1
    assert gemini_client._closing is True
    assert svc._runtime is not None and svc._runtime.state == "closed"


@pytest.mark.asyncio
async def test_shutdown_drains_active_workflow_before_closing_gemini_client(
    tmp_path, test_settings
):
    """Active workflow using GeminiLLMClient drains before client.aio.aclose() is invoked."""
    from unittest.mock import AsyncMock, MagicMock
    from app.llm.base import LLMMessage
    from app.llm.gemini import GeminiLLMClient

    settings = _isolated_settings(test_settings, tmp_path, "gemini_drain_shutdown")
    gemini_client = GeminiLLMClient(api_key="test-key", timeout_seconds=5.0)
    mock_genai = MagicMock()

    in_flight = asyncio.Event()
    release_flight = asyncio.Event()
    closed = False

    async def slow_create(**kwargs):
        in_flight.set()
        await release_flight.wait()
        res = MagicMock()
        res.id = "int_wf_drain"
        res.output_text = "done"
        res.steps = []
        res.usage = None
        return res

    async def fake_aclose():
        nonlocal closed
        closed = True

    mock_genai.aio.interactions.create = AsyncMock(side_effect=slow_create)
    mock_genai.aio.aclose = AsyncMock(side_effect=fake_aclose)
    gemini_client._client = mock_genai

    svc = TaskManagerService(
        llm_client=gemini_client,
        workspace_service=WorkspaceService(root_dir=settings.workspaces_root),
        settings=settings,
    )

    async def fake_workflow():
        resp = await gemini_client.generate([LLMMessage(role="user", content="hello")])
        assert resp.content == "done"

    wf_task = asyncio.create_task(fake_workflow())
    svc._active_tasks["task-drain-1"] = wf_task
    await asyncio.wait_for(in_flight.wait(), timeout=1.0)

    shutdown_task = asyncio.create_task(svc.shutdown(drain_workflows=True, drain_timeout=2.0))
    await asyncio.sleep(0.03)
    assert closed is False

    release_flight.set()
    await shutdown_task
    assert wf_task.done() and not wf_task.cancelled()
    assert closed is True
    assert mock_genai.aio.aclose.await_count == 1


@pytest.mark.asyncio
async def test_shutdown_cancels_hung_workflow_before_closing_gemini_client(
    tmp_path, test_settings
):
    """Hung workflow exceeding drain_timeout is cancelled and awaited before Gemini client closes."""
    from unittest.mock import AsyncMock, MagicMock
    from app.llm.gemini import GeminiLLMClient

    settings = _isolated_settings(test_settings, tmp_path, "gemini_cancel_shutdown")
    gemini_client = GeminiLLMClient(api_key="test-key", timeout_seconds=5.0)
    mock_genai = MagicMock()
    mock_genai.aio.aclose = AsyncMock()
    gemini_client._client = mock_genai

    svc = TaskManagerService(
        llm_client=gemini_client,
        workspace_service=WorkspaceService(root_dir=settings.workspaces_root),
        settings=settings,
    )

    started = asyncio.Event()
    cancelled = False

    async def hung_workflow():
        nonlocal cancelled
        started.set()
        try:
            await asyncio.sleep(10.0)
        except asyncio.CancelledError:
            cancelled = True
            raise

    wf_task = asyncio.create_task(hung_workflow())
    svc._active_tasks["task-hung-1"] = wf_task
    await asyncio.wait_for(started.wait(), timeout=1.0)

    await svc.shutdown(drain_workflows=True, drain_timeout=0.05)

    assert cancelled is True
    assert wf_task.cancelled() or wf_task.done()
    assert mock_genai.aio.aclose.await_count == 1


@pytest.mark.asyncio
async def test_shutdown_idempotent_concurrent_and_blocks_new_workflows(
    tmp_path, test_settings, isolated_task_db
):
    """Concurrent and repeated shutdown() calls close once and block new task/approval launches."""
    from unittest.mock import AsyncMock, MagicMock
    from app.llm.gemini import GeminiLLMClient

    settings = _isolated_settings(test_settings, tmp_path, "gemini_concurrent_shutdown")
    gemini_client = GeminiLLMClient(api_key="test-key", timeout_seconds=5.0)
    mock_genai = MagicMock()
    mock_genai.aio.aclose = AsyncMock()
    gemini_client._client = mock_genai

    svc = TaskManagerService(
        llm_client=gemini_client,
        workspace_service=WorkspaceService(root_dir=settings.workspaces_root),
        settings=settings,
    )
    await svc.startup_knowledge_runtime(initialize_service=False)

    # Concurrent + repeated shutdown calls share one operation and close once
    await asyncio.gather(svc.shutdown(), svc.shutdown())
    await svc.shutdown()
    assert mock_genai.aio.aclose.await_count == 1

    # New task creation and approval resumption are rejected during/after shutdown
    async with isolated_task_db() as s:
        with pytest.raises(RuntimeError, match="shutting down"):
            await svc.create_and_start_task(
                CreateTaskRequest(
                    repository_url="https://github.com/example/repo",
                    user_instruction="Should fail during shutdown",
                    base_branch="main",
                ),
                s,
                owner_id="test-owner",
            )
        with pytest.raises(RuntimeError, match="shutting down"):
            await svc.resolve_approval(
                task_id="task-nonexistent",
                approval_id="appr-1",
                approved=True,
                feedback=None,
                session=s,
                owner_id="test-owner",
            )

    assert svc._active_tasks == {}


@pytest.mark.asyncio
async def test_shutdown_preserves_knowledge_cleanup_on_llm_error_and_supports_mock_providers(
    tmp_path, test_settings
):
    """Knowledge shutdown still runs if LLM aclose raises, and mock/sync providers close safely."""
    from unittest.mock import MagicMock
    from app.llm.mock import MockLLMClient

    # 1. MockLLMClient (no aclose) and MagicMock (non-awaitable aclose) succeed cleanly
    for label, client in [
        ("mock_llm", MockLLMClient()),
        ("magic_mock", MagicMock()),
    ]:
        settings = _isolated_settings(test_settings, tmp_path, label)
        svc = TaskManagerService(
            llm_client=client,
            workspace_service=WorkspaceService(root_dir=settings.workspaces_root),
            settings=settings,
        )
        await svc.startup_knowledge_runtime(initialize_service=False)
        await svc.shutdown()
        assert svc._runtime is not None and svc._runtime.state == "closed"

    # 2. Failing LLM aclose still runs shutdown_knowledge_runtime() and preserves exception
    class FailingLLM:
        async def aclose(self):
            raise RuntimeError("llm close boom")

    settings_err = _isolated_settings(test_settings, tmp_path, "failing_llm")
    svc_err = TaskManagerService(
        llm_client=FailingLLM(),  # type: ignore[arg-type]
        workspace_service=WorkspaceService(root_dir=settings_err.workspaces_root),
        settings=settings_err,
    )
    await svc_err.startup_knowledge_runtime(initialize_service=False)
    with pytest.raises(RuntimeError, match="llm close boom"):
        await svc_err.shutdown()
    assert svc_err._runtime is not None and svc_err._runtime.state == "closed"


@pytest.mark.asyncio
async def test_shutdown_caller_cancellation_preserves_shared_shutdown_and_closes_once(
    tmp_path, test_settings
):
    """Cancelling a caller awaiting svc.shutdown() does not abort the shared shutdown task."""
    from unittest.mock import AsyncMock, MagicMock
    from app.llm.gemini import GeminiLLMClient

    settings = _isolated_settings(test_settings, tmp_path, "gemini_caller_cancel")
    gemini_client = GeminiLLMClient(api_key="test-key", timeout_seconds=5.0)
    mock_genai = MagicMock()

    aclose_entered = asyncio.Event()
    release_aclose = asyncio.Event()

    async def gated_aclose():
        aclose_entered.set()
        await release_aclose.wait()

    mock_genai.aio.aclose = AsyncMock(side_effect=gated_aclose)
    gemini_client._client = mock_genai

    svc = TaskManagerService(
        llm_client=gemini_client,
        workspace_service=WorkspaceService(root_dir=settings.workspaces_root),
        settings=settings,
    )
    await svc.startup_knowledge_runtime(initialize_service=False)
    ks = await svc.acquire_knowledge_service()
    assert ks is not None

    caller_task = asyncio.create_task(svc.shutdown())
    await asyncio.wait_for(aclose_entered.wait(), timeout=1.0)

    # Cancel the caller while shutdown is in progress
    caller_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller_task

    # Unblock underlying close and await the shared shutdown task
    release_aclose.set()
    shared_task = svc._shutdown_task
    assert shared_task is not None
    await asyncio.wait_for(shared_task, timeout=2.0)

    # Subsequent shutdown call is a clean no-op; resources closed once
    await svc.shutdown()
    assert mock_genai.aio.aclose.await_count == 1
    assert ks._closed is True
    assert svc._runtime is not None and svc._runtime.state == "closed"


@pytest.mark.asyncio
async def test_workflow_registration_race_during_shutdown_prevents_task_launch(
    tmp_path, test_settings, isolated_task_db, monkeypatch
):
    """If shutdown() starts while create_and_start_task() awaits DB creation, no workflow task is registered."""
    from unittest.mock import AsyncMock, MagicMock
    from app.llm.gemini import GeminiLLMClient
    from app.services.task_service import ServiceShuttingDownError

    settings = _isolated_settings(test_settings, tmp_path, "gemini_reg_race")
    gemini_client = GeminiLLMClient(api_key="test-key", timeout_seconds=5.0)
    mock_genai = MagicMock()
    mock_genai.aio.aclose = AsyncMock()
    gemini_client._client = mock_genai

    svc = TaskManagerService(
        llm_client=gemini_client,
        workspace_service=WorkspaceService(root_dir=settings.workspaces_root),
        settings=settings,
    )
    await svc.startup_knowledge_runtime(initialize_service=False)

    entered_create = asyncio.Event()
    release_create = asyncio.Event()
    orig_create_task = TaskRepository.create_task

    async def gated_create_task(self, *args, **kwargs):
        entered_create.set()
        await release_create.wait()
        return await orig_create_task(self, *args, **kwargs)

    monkeypatch.setattr(TaskRepository, "create_task", gated_create_task)

    workflow_started = False

    async def spy_execute(*args, **kwargs):
        nonlocal workflow_started
        workflow_started = True

    svc._execute_workflow = spy_execute  # type: ignore[method-assign]

    async with isolated_task_db() as s:
        create_coro_task = asyncio.create_task(
            svc.create_and_start_task(
                CreateTaskRequest(
                    repository_url="https://github.com/example/repo",
                    user_instruction="Race test",
                    base_branch="main",
                ),
                s,
                owner_id="test-owner",
            )
        )
        await asyncio.wait_for(entered_create.wait(), timeout=1.0)

        # Start shutdown concurrently while create_and_start_task is awaiting DB creation
        shutdown_task = asyncio.create_task(svc.shutdown())
        await asyncio.sleep(0.01)

        release_create.set()
        with pytest.raises(ServiceShuttingDownError, match="shutting down"):
            await create_coro_task

        await shutdown_task

    assert svc._active_tasks == {}
    assert workflow_started is False
    assert mock_genai.aio.aclose.await_count == 1


@pytest.mark.asyncio
async def test_api_create_task_and_approve_return_503_during_shutdown(
    tmp_path, test_settings, isolated_task_db
):
    """POST /api/v1/tasks and POST /api/v1/tasks/{id}/approve return HTTP 503 with Retry-After: 5 during shutdown."""
    from app.llm.mock import MockLLMClient

    settings = _isolated_settings(test_settings, tmp_path, "api_503_shutdown")
    svc = TaskManagerService(
        llm_client=MockLLMClient(),
        workspace_service=WorkspaceService(root_dir=settings.workspaces_root),
        settings=settings,
    )
    app_503 = create_app(task_manager=svc)

    async def _override_db():
        async with isolated_task_db() as s:
            yield s

    app_503.dependency_overrides[get_db_session] = _override_db
    headers = _auth_headers(settings)

    async with app_503.router.lifespan_context(app_503):
        await svc.shutdown()

        async with AsyncClient(transport=ASGITransport(app=app_503), base_url="http://test") as client:
            create_resp = await client.post(
                "/api/v1/tasks",
                json={
                    "repository_url": "https://github.com/example/repo",
                    "user_instruction": "Should return 503",
                    "base_branch": "main",
                },
                headers=headers,
            )
            assert create_resp.status_code == 503
            assert create_resp.headers.get("retry-after") == "5"
            assert create_resp.json()["detail"] == "Service is shutting down. Please try again later."

            approve_resp = await client.post(
                "/api/v1/tasks/task_any/approve",
                params={"approval_id": "appr_any"},
                json={"approved": True, "feedback": "Proceed"},
                headers=headers,
            )
            assert approve_resp.status_code == 503
            assert approve_resp.headers.get("retry-after") == "5"
            assert approve_resp.json()["detail"] == "Service is shutting down. Please try again later."


@pytest.mark.asyncio
async def test_h5_lifespan_stops_active_workflows_before_dispose_db(
    tmp_path, test_settings, monkeypatch
):
    """H5: Lifespan shutdown drains/cancels active workflows (recording CANCELLED) before dispose_db() runs."""
    import app.database.session as db_session
    import app.main as main_mod
    from app.models.enums import TaskStatus

    db_file = tmp_path / "h5_lifespan_order.db"
    settings = _isolated_settings(test_settings, tmp_path, "h5_lifespan_order")
    settings = settings.model_copy(
        update={
            "database_url": f"sqlite+aiosqlite:///{db_file}",
            "llm_provider": "mock",
            "knowledge_enabled": False,
        }
    )
    await db_session.dispose_db()
    monkeypatch.setattr(db_session, "get_settings", lambda: settings)

    events: list[str] = []
    orig_dispose_db = main_mod.dispose_db

    async def tracked_dispose_db():
        events.append("dispose_db")
        await orig_dispose_db()

    monkeypatch.setattr(main_mod, "dispose_db", tracked_dispose_db)

    svc = TaskManagerService(
        llm_client=MockLLMClient(default_response="done"),
        workspace_service=WorkspaceService(root_dir=settings.workspaces_root),
        settings=settings,
    )
    orig_shutdown = svc.shutdown

    async def fast_shutdown(*, drain_workflows: bool = False, drain_timeout: float = 0.05):
        # Use a short drain timeout in test so hung workflow is cancelled promptly
        res = await orig_shutdown(drain_workflows=drain_workflows, drain_timeout=0.05)
        events.append(f"shutdown(drain={drain_workflows})")
        return res

    svc.shutdown = fast_shutdown  # type: ignore[method-assign]
    app_inst = create_app(task_manager=svc)

    clone_entered = asyncio.Event()

    class HangingGM:
        def __init__(self, *a, **kw):
            pass

        async def ainitialize_workspace(self, *a, **kw):
            clone_entered.set()
            await asyncio.sleep(30)
            return "main"

    monkeypatch.setattr("app.services.task_service.GitWorkspaceManager", HangingGM)
    monkeypatch.setattr(
        "app.services.task_service.validate_repository_target",
        lambda url, _s: (False, url),
    )

    try:
        lifespan_ctx = app_inst.router.lifespan_context(app_inst)
        await lifespan_ctx.__aenter__()

        sf = db_session.get_session_factory()
        async with sf() as s:
            task_resp = await svc.create_and_start_task(
                CreateTaskRequest(
                    repository_url="https://github.com/octocat/Hello-World.git",
                    user_instruction="Hung workflow",
                    base_branch="main",
                ),
                s,
                owner_id="test-owner",
            )

        await clone_entered.wait()
        await lifespan_ctx.__aexit__(None, None, None)

        assert events == ["shutdown(drain=True)", "dispose_db"]
        # Re-open DB to verify cancellation status was persisted before dispose_db ran
        sf_after = db_session.get_session_factory()
        async with sf_after() as s_chk:
            t_row = await TaskRepository(s_chk).get_task(task_resp.id)
            assert t_row is not None
            assert t_row.status == TaskStatus.CANCELLED.value
    finally:
        await db_session.dispose_db()


@pytest.mark.asyncio
async def test_h5_lifespan_cancellation_during_shutdown_waits_for_shutdown_before_dispose_db(
    tmp_path, test_settings, monkeypatch
):
    """H5: Cancelling lifespan during svc.shutdown() waits for shutdown to finish before running dispose_db(), then propagates CancelledError."""
    import app.database.session as db_session
    import app.main as main_mod

    db_file = tmp_path / "h5_lifespan_cancel_race.db"
    settings = _isolated_settings(test_settings, tmp_path, "h5_lifespan_cancel_race")
    settings = settings.model_copy(
        update={
            "database_url": f"sqlite+aiosqlite:///{db_file}",
            "llm_provider": "mock",
            "knowledge_enabled": False,
        }
    )
    await db_session.dispose_db()
    monkeypatch.setattr(db_session, "get_settings", lambda: settings)

    events: list[str] = []
    shutdown_entered = asyncio.Event()
    release_shutdown = asyncio.Event()

    orig_dispose_db = main_mod.dispose_db

    async def tracked_dispose_db():
        events.append("dispose_db")
        await orig_dispose_db()

    monkeypatch.setattr(main_mod, "dispose_db", tracked_dispose_db)

    svc = TaskManagerService(
        llm_client=MockLLMClient(default_response="done"),
        workspace_service=WorkspaceService(root_dir=settings.workspaces_root),
        settings=settings,
    )

    async def gated_shutdown(*, drain_workflows: bool = False, drain_timeout: float = 5.0):
        shutdown_entered.set()
        await release_shutdown.wait()
        events.append("shutdown_finished")

    svc.shutdown = gated_shutdown  # type: ignore[method-assign]
    app_inst = create_app(task_manager=svc)

    try:
        lifespan_ctx = app_inst.router.lifespan_context(app_inst)
        await lifespan_ctx.__aenter__()

        exit_task = asyncio.create_task(lifespan_ctx.__aexit__(None, None, None))
        await shutdown_entered.wait()

        # Cancel lifespan exit while shutdown is blocked
        exit_task.cancel()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert "dispose_db" not in events
        assert not exit_task.done()

        # Release shutdown -> dispose_db runs after shutdown_finished, then CancelledError propagates
        release_shutdown.set()
        with pytest.raises(asyncio.CancelledError):
            await exit_task

        assert events == ["shutdown_finished", "dispose_db"]
    finally:
        await db_session.dispose_db()


@pytest.mark.asyncio
async def test_h5_lifespan_internally_cancelled_shutdown_does_not_loop_and_still_disposes(
    tmp_path, test_settings, monkeypatch
):
    """H5: An internally cancelled shutdown_task exits the shield loop immediately, runs dispose_db, and propagates CancelledError."""
    import app.database.session as db_session
    import app.main as main_mod

    db_file = tmp_path / "h5_lifespan_internal_cancel.db"
    settings = _isolated_settings(test_settings, tmp_path, "h5_lifespan_internal_cancel")
    settings = settings.model_copy(
        update={
            "database_url": f"sqlite+aiosqlite:///{db_file}",
            "llm_provider": "mock",
            "knowledge_enabled": False,
        }
    )
    await db_session.dispose_db()
    monkeypatch.setattr(db_session, "get_settings", lambda: settings)

    dispose_called = False
    orig_dispose_db = main_mod.dispose_db

    async def tracked_dispose_db():
        nonlocal dispose_called
        dispose_called = True
        await orig_dispose_db()

    monkeypatch.setattr(main_mod, "dispose_db", tracked_dispose_db)

    svc = TaskManagerService(
        llm_client=MockLLMClient(default_response="done"),
        workspace_service=WorkspaceService(root_dir=settings.workspaces_root),
        settings=settings,
    )

    async def self_cancelling_shutdown(*, drain_workflows: bool = False, drain_timeout: float = 5.0):
        current = asyncio.current_task()
        assert current is not None
        current.cancel()
        await asyncio.sleep(0)

    svc.shutdown = self_cancelling_shutdown  # type: ignore[method-assign]
    app_inst = create_app(task_manager=svc)

    try:
        lifespan_ctx = app_inst.router.lifespan_context(app_inst)
        await lifespan_ctx.__aenter__()

        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(lifespan_ctx.__aexit__(None, None, None), timeout=2.0)

        assert dispose_called is True
    finally:
        await db_session.dispose_db()
