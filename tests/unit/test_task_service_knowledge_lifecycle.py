"""Focused unit & integration tests for M2F.3 Subtask 3: TaskManagerService lifecycle and approval resume."""

import asyncio
import json
import threading
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import AsyncMock

import git
import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.agents.schemas import PlanGenerationOutput, ReviewSummaryOutput
from app.database.repository import TaskRepository
from app.database.session import init_db
from app.knowledge.service import KnowledgeService
from app.llm.base import LLMResponse, ToolCallRequest
from app.llm.mock import MockLLMClient
from app.models.enums import TaskStatus, WorkflowPhase
from app.models.state import PlanStep
from app.sandbox.local import LocalSubprocessSandbox
from app.services.task_service import TaskManagerService


@pytest.fixture(autouse=True)
def _mock_local_sandbox_for_lifecycle_tests(monkeypatch, tmp_path, test_settings):
    """Use LocalSubprocessSandbox and isolated git/workspace settings in lifecycle tests."""
    isolated = _isolated_settings(test_settings, tmp_path)
    monkeypatch.setattr("app.repository.git_manager.get_settings", lambda: isolated)
    monkeypatch.setattr(
        "app.graph.nodes.get_sandbox",
        lambda workspace_path, **kwargs: LocalSubprocessSandbox(workspace_path=workspace_path),
    )
    monkeypatch.setattr(
        "app.services.task_service.get_sandbox",
        lambda workspace_path, **kwargs: LocalSubprocessSandbox(workspace_path=workspace_path),
    )


def _isolated_settings(test_settings, tmp_path: Path, *, enabled: bool = True):
    ws_root = tmp_path / "workspaces"
    remotes_root = tmp_path / "remotes"
    ws_root.mkdir(parents=True, exist_ok=True)
    remotes_root.mkdir(parents=True, exist_ok=True)
    return test_settings.model_copy(
        update={
            "app_env": "testing",
            "allow_local_git_repositories": True,
            "allowed_local_git_roots": [remotes_root],
            "knowledge_enabled": enabled,
            "knowledge_database_url": f"sqlite+aiosqlite:///{tmp_path / 'knowledge.db'}",
            "knowledge_okf_root": tmp_path / "knowledge_okf",
            "workspaces_root": ws_root,
        }
    )


def _init_bare_remote_and_seed(tmp_path: Path, name: str, files: Dict[str, str]) -> Path:
    remotes_dir = tmp_path / "remotes"
    remotes_dir.mkdir(parents=True, exist_ok=True)
    remote_dir = remotes_dir / f"remote_{name}.git"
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


class _SessionFactoryWrapper:
    def __init__(self, session_factory):
        self._sf = session_factory

    def __call__(self):
        return self._sf()


# ---------------------------------------------------------------------------
# Lifecycle & Single-Loop Ownership Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_shared_knowledge_service_ownership_and_sequential_loop_reuse(
    tmp_path, test_settings
):
    """TaskManagerService shares one loop-bound KnowledgeService and supports clean cross-loop sequential reuse."""
    settings = _isolated_settings(test_settings, tmp_path)
    svc = TaskManagerService(llm_client=MockLLMClient(), settings=settings)

    ks1 = await svc.startup_knowledge_runtime()
    ks2 = await svc.acquire_knowledge_service()
    assert ks1 is not None
    assert ks1 is ks2
    assert svc.knowledge_service is ks1

    await svc.shutdown_knowledge_runtime()
    assert svc.knowledge_service is None
    assert ks1._closed is True

    # Running a subsequent lifespan on a separate event loop creates a fresh KnowledgeService
    created_on_loop_b: List[KnowledgeService] = []
    errors: List[BaseException] = []

    def _run_second_loop():
        loop_b = asyncio.new_event_loop()
        try:
            async def _cycle():
                ks_b = await svc.startup_knowledge_runtime()
                assert ks_b is not None
                created_on_loop_b.append(ks_b)
                await svc.shutdown_knowledge_runtime()

            loop_b.run_until_complete(_cycle())
        except BaseException as exc:
            errors.append(exc)
        finally:
            loop_b.close()

    t = threading.Thread(target=_run_second_loop)
    t.start()
    t.join(timeout=5.0)
    assert not errors
    assert len(created_on_loop_b) == 1
    assert created_on_loop_b[0] is not ks1
    assert created_on_loop_b[0]._closed is True


@pytest.mark.asyncio
async def test_cross_event_loop_misuse_is_rejected(tmp_path, test_settings):
    """Accessing or closing an active KnowledgeService runtime from another event loop fails explicitly."""
    settings = _isolated_settings(test_settings, tmp_path)
    svc = TaskManagerService(llm_client=MockLLMClient(), settings=settings)

    ks_loop_a = await svc.startup_knowledge_runtime()
    assert ks_loop_a is not None

    loop_b_errors: List[BaseException] = []

    def _attempt_cross_loop():
        loop_b = asyncio.new_event_loop()
        try:
            async def _bad_calls():
                for fn in (
                    svc.startup_knowledge_runtime,
                    svc.acquire_knowledge_service,
                    svc.shutdown_knowledge_runtime,
                    svc._acquire_workflow_knowledge_service,
                ):
                    with pytest.raises(RuntimeError, match="different event loop"):
                        await fn()

            loop_b.run_until_complete(_bad_calls())
        except BaseException as exc:
            loop_b_errors.append(exc)
        finally:
            loop_b.close()

    t = threading.Thread(target=_attempt_cross_loop)
    t.start()
    t.join(timeout=5.0)
    assert not loop_b_errors

    # Active KnowledgeService from loop A was neither discarded nor closed cross-loop
    assert svc.knowledge_service is ks_loop_a
    assert ks_loop_a._closed is False

    await svc.shutdown_knowledge_runtime()
    assert ks_loop_a._closed is True


@pytest.mark.asyncio
async def test_concurrent_initialization_and_concurrent_shutdown(
    tmp_path, test_settings, monkeypatch
):
    """Concurrent acquire calls share one instance and concurrent shutdowns execute close() once."""
    settings = _isolated_settings(test_settings, tmp_path)
    svc = TaskManagerService(llm_client=MockLLMClient(), settings=settings)

    acquired = await asyncio.gather(*(svc.acquire_knowledge_service() for _ in range(6)))
    first = acquired[0]
    assert all(item is first for item in acquired)

    close_entered = asyncio.Event()
    release_close = asyncio.Event()
    close_calls = 0
    orig_close = first.close

    async def gated_close():
        nonlocal close_calls
        close_calls += 1
        close_entered.set()
        await release_close.wait()
        await orig_close()

    monkeypatch.setattr(first, "close", gated_close)

    shutdown_1 = asyncio.create_task(svc.shutdown_knowledge_runtime())
    await close_entered.wait()
    shutdown_2 = asyncio.create_task(svc.shutdown_knowledge_runtime())
    shutdown_3 = asyncio.create_task(svc.shutdown_knowledge_runtime())

    # New acquire while closing must fail cleanly without creating a replacement service
    with pytest.raises(RuntimeError, match="closing"):
        await svc.acquire_knowledge_service()

    release_close.set()
    await asyncio.gather(shutdown_1, shutdown_2, shutdown_3)

    assert close_calls == 1
    assert svc.knowledge_service is None
    assert first._closed is True


@pytest.mark.asyncio
async def test_repeated_shutdown_is_safe_and_no_ephemeral_created_on_shutdown(
    tmp_path, test_settings, monkeypatch
):
    """Repeated shutdown is idempotent and shutdown never instantiates KnowledgeService if none exists."""
    settings = _isolated_settings(test_settings, tmp_path)

    def _forbid_init(*args, **kwargs):
        raise AssertionError("KnowledgeService must not be instantiated during shutdown")

    svc_empty = TaskManagerService(llm_client=MockLLMClient(), settings=settings)
    monkeypatch.setattr("app.services.task_service.KnowledgeService", _forbid_init)
    await svc_empty.shutdown_knowledge_runtime()
    await svc_empty.shutdown_knowledge_runtime()
    assert svc_empty.knowledge_service is None

    monkeypatch.undo()
    svc = TaskManagerService(llm_client=MockLLMClient(), settings=settings)
    ks = await svc.startup_knowledge_runtime()
    close_spy = AsyncMock(wraps=ks.close)
    monkeypatch.setattr(ks, "close", close_spy)

    await svc.shutdown_knowledge_runtime()
    await svc.shutdown_knowledge_runtime()
    await svc.shutdown_knowledge_runtime()
    assert close_spy.await_count == 1


@pytest.mark.asyncio
async def test_failed_close_remains_observable_and_blocks_silent_replacement(
    tmp_path, test_settings, monkeypatch
):
    """Failed close() stays observable, keeps service reference, blocks replacement, and retries on owning loop."""
    settings = _isolated_settings(test_settings, tmp_path)
    svc = TaskManagerService(llm_client=MockLLMClient(), settings=settings)
    ks = await svc.startup_knowledge_runtime()
    orig_close = ks.close

    should_fail = True

    async def flaky_close():
        if should_fail:
            raise OSError("sqlite dispose blocked")
        await orig_close()

    monkeypatch.setattr(ks, "close", flaky_close)

    # First shutdown fails openly
    with pytest.raises(OSError, match="sqlite dispose blocked"):
        await svc.shutdown_knowledge_runtime()

    # Failed service reference must NOT be discarded
    assert svc.knowledge_service is ks

    # Same-loop re-init/acquire must reject rather than silently discarding unclosed service
    with pytest.raises(RuntimeError, match="unresolved"):
        await svc.startup_knowledge_runtime()
    with pytest.raises(RuntimeError, match="unresolved"):
        await svc.acquire_knowledge_service()

    # Subsequent lifespan on another loop must NOT silently replace the close_failed service
    other_loop_errors: List[BaseException] = []

    def _attempt_second_lifespan():
        loop_b = asyncio.new_event_loop()
        try:
            async def _check():
                with pytest.raises(RuntimeError, match="different event loop"):
                    await svc.startup_knowledge_runtime()
                with pytest.raises(RuntimeError, match="different event loop"):
                    await svc.shutdown_knowledge_runtime()

            loop_b.run_until_complete(_check())
        except BaseException as exc:
            other_loop_errors.append(exc)
        finally:
            loop_b.close()

    t = threading.Thread(target=_attempt_second_lifespan)
    t.start()
    t.join(timeout=5.0)
    assert not other_loop_errors
    assert svc.knowledge_service is ks

    # Retrying shutdown on the original owning loop once transient failure clears succeeds
    should_fail = False
    await svc.shutdown_knowledge_runtime()
    assert svc.knowledge_service is None
    assert ks._closed is True

    # Now replacement startup is permitted cleanly
    ks_next = await svc.startup_knowledge_runtime()
    assert ks_next is not None and ks_next is not ks
    await svc.shutdown_knowledge_runtime()


@pytest.mark.asyncio
async def test_shutdown_does_not_cancel_active_workflow_tasks_and_explicit_cancel_works(
    tmp_path, test_settings, async_db_session
):
    """Lifespan shutdown drains only KnowledgeService without cancelling _active_tasks; explicit cancel_task() still cancels."""
    settings = _isolated_settings(test_settings, tmp_path)
    svc = TaskManagerService(llm_client=MockLLMClient(), settings=settings)
    await svc.startup_knowledge_runtime()

    active_started = asyncio.Event()
    release_worker = asyncio.Event()
    worker_cancelled = False

    async def active_workflow():
        nonlocal worker_cancelled
        active_started.set()
        try:
            await release_worker.wait()
            return "finished"
        except asyncio.CancelledError:
            worker_cancelled = True
            raise

    active_bg = asyncio.create_task(active_workflow())
    svc._active_tasks["task-active-1"] = active_bg
    await active_started.wait()

    await svc.shutdown_knowledge_runtime()

    assert not active_bg.done()
    assert not active_bg.cancelled()
    assert worker_cancelled is False

    release_worker.set()
    assert await active_bg == "finished"

    # Explicit cancel_task() preserves cancellation semantics
    repo = TaskRepository(async_db_session)
    await repo.create_task(
        task_id="task-explicit-cancel",
        owner_id="test-owner",
        repository_url="https://github.com/example/cancel",
        user_instruction="Cancel explicitly",
        workspace_path=str(tmp_path / "ws_cancel"),
    )
    cancel_started = asyncio.Event()

    async def _cancellable_worker():
        cancel_started.set()
        await asyncio.Event().wait()

    cancel_bg = asyncio.create_task(_cancellable_worker())
    svc._active_tasks["task-explicit-cancel"] = cancel_bg
    await cancel_started.wait()

    cancelled = await svc.cancel_task("task-explicit-cancel", async_db_session, owner_id="test-owner")
    assert cancelled is True
    with pytest.raises(asyncio.CancelledError):
        await cancel_bg
    db_task = await repo.get_task("task-explicit-cancel")
    assert db_task is not None
    assert db_task.status == TaskStatus.CANCELLED.value
    assert db_task.current_phase == WorkflowPhase.FINISHED.value


@pytest.mark.asyncio
async def test_init_shutdown_race_and_init_failure_preserve_clean_state(
    tmp_path, test_settings, monkeypatch
):
    """Blocked initialization delays shutdown until complete, concurrent startups share init, and failure recovers."""
    settings = _isolated_settings(test_settings, tmp_path)
    svc = TaskManagerService(llm_client=MockLLMClient(), settings=settings)

    init_started = asyncio.Event()
    allow_init = asyncio.Event()
    init_finished = asyncio.Event()
    close_started = asyncio.Event()
    init_calls = 0
    close_calls = 0
    orig_init = KnowledgeService.initialize
    orig_close = KnowledgeService.close

    async def gated_init(self):
        nonlocal init_calls
        init_calls += 1
        init_started.set()
        await allow_init.wait()
        await orig_init(self)
        init_finished.set()

    async def tracked_close(self):
        nonlocal close_calls
        assert init_finished.is_set(), "close() must never overlap an in-flight initialize()"
        close_calls += 1
        close_started.set()
        await orig_close(self)

    monkeypatch.setattr(KnowledgeService, "initialize", gated_init)
    monkeypatch.setattr(KnowledgeService, "close", tracked_close)

    # 1. Concurrent startups share one initialize() + concurrent shutdown waits without starting close()
    start_1 = asyncio.create_task(svc.startup_knowledge_runtime(initialize_service=True))
    start_2 = asyncio.create_task(svc.startup_knowledge_runtime(initialize_service=True))
    await init_started.wait()

    shutdown_task = asyncio.create_task(svc.shutdown_knowledge_runtime())
    # Give event loop turns for shutdown_task to enter and block waiting on init_task
    for _ in range(3):
        await asyncio.sleep(0)
    assert close_started.is_set() is False
    assert close_calls == 0

    allow_init.set()
    ks_1, ks_2, _ = await asyncio.gather(start_1, start_2, shutdown_task)
    assert ks_1 is ks_2
    assert init_calls == 1
    assert close_calls == 1
    assert svc.knowledge_service is None
    assert ks_1._closed is True

    # 2. Cancelling one startup caller does NOT cancel shared init_task for sibling callers
    init_started.clear()
    allow_init.clear()
    init_finished.clear()
    close_started.clear()
    init_cancelled_inside = False

    async def cancellable_check_init(self):
        nonlocal init_calls, init_cancelled_inside
        init_calls += 1
        init_started.set()
        try:
            await allow_init.wait()
            await orig_init(self)
            init_finished.set()
        except asyncio.CancelledError:
            init_cancelled_inside = True
            raise

    monkeypatch.setattr(KnowledgeService, "initialize", cancellable_check_init)
    c1 = asyncio.create_task(svc.startup_knowledge_runtime(initialize_service=True))
    c2 = asyncio.create_task(svc.startup_knowledge_runtime(initialize_service=True))
    await init_started.wait()

    c1.cancel()
    with pytest.raises(asyncio.CancelledError):
        await c1
    assert init_cancelled_inside is False

    allow_init.set()
    ks_survivor = await c2
    assert init_finished.is_set()
    await svc.shutdown_knowledge_runtime()
    assert ks_survivor._closed is True

    # 3. Failed initialize() stays observable to concurrent callers, preserves state, and recovers cleanly
    fail_init_calls = 0
    should_fail = True

    async def flaky_init(self):
        nonlocal fail_init_calls
        fail_init_calls += 1
        if should_fail:
            raise RuntimeError("init boom")
        await orig_init(self)

    monkeypatch.setattr(KnowledgeService, "initialize", flaky_init)
    monkeypatch.setattr(KnowledgeService, "close", orig_close)

    f1 = asyncio.create_task(svc.startup_knowledge_runtime(initialize_service=True))
    f2 = asyncio.create_task(svc.startup_knowledge_runtime(initialize_service=True))
    res_f1, res_f2 = await asyncio.gather(f1, f2, return_exceptions=True)
    assert isinstance(res_f1, RuntimeError) and "init boom" in str(res_f1)
    assert isinstance(res_f2, RuntimeError) and "init boom" in str(res_f2)
    assert fail_init_calls == 1
    assert svc.knowledge_service is not None

    # Retrying once transient init failure clears succeeds cleanly
    should_fail = False
    ks_recovered = await svc.startup_knowledge_runtime(initialize_service=True)
    assert ks_recovered is not None
    await svc.shutdown_knowledge_runtime()
    assert svc.knowledge_service is None


# ---------------------------------------------------------------------------
# Approval Snapshot Persistence & Resumption Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_approval_pause_persists_minimal_snapshot_and_resumes_freshness_verified(
    tmp_path, test_settings, monkeypatch
):
    """Pause persists only minimal snapshot dict; resume reruns analysis from START, checks freshness, and keeps plan."""
    db_path = tmp_path / "appr_resume.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}", echo=False)
    sf = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False, autoflush=False)

    remote_dir = _init_bare_remote_and_seed(
        tmp_path,
        "appr_flow",
        {
            "app/core.py": "def value():\n    return 1\n",
            "tests/test_core.py": "from app.core import value\ndef test_v():\n    assert value() == 1\n",
            "keep.py": "# keep\n",
        },
    )

    try:
        await init_db(engine)
        monkeypatch.setattr("app.services.task_service.get_session_factory", lambda: _SessionFactoryWrapper(sf))

        ws = tmp_path / "workspaces" / "ws_appr_flow"
        async with sf() as s:
            await TaskRepository(s).create_task(
                task_id="task-appr-know",
                owner_id="test-owner",
                repository_url=str(remote_dir),
                user_instruction="Inspect and pause",
                workspace_path=str(ws),
            )

        captured_expected_ids: List[Any] = []
        captured_reuse_reasons: List[str] = []
        planner_calls = 0

        class SpyLLM(MockLLMClient):
            async def generate_structured(self, prompt, response_schema, system_instruction=None, **kwargs):
                nonlocal planner_calls
                if response_schema is PlanGenerationOutput:
                    planner_calls += 1
                return await super().generate_structured(
                    prompt=prompt,
                    response_schema=response_schema,
                    system_instruction=system_instruction,
                    **kwargs,
                )

        mock_llm = SpyLLM()
        mock_llm.set_structured_response(
            "PlanGenerationOutput",
            PlanGenerationOutput(
                objective="Safe cleanup",
                architecture_overview="Inspect keep.py",
                steps=[PlanStep(step_id=1, title="Delete", description="Delete keep.py")],
            ),
        )
        mock_llm.set_structured_response(
            "ReviewSummaryOutput",
            ReviewSummaryOutput(
                summary="Completed after review",
                commit_message="chore: cleanup",
                is_ready_for_commit=True,
            ),
        )
        mock_llm.add_canned_response(
            LLMResponse(
                content="Request delete_file",
                tool_calls=[
                    ToolCallRequest(
                        id="call_del_1",
                        name="delete_file",
                        arguments={"file_path": "keep.py"},
                    )
                ],
            )
        )
        # Resume turn #1 (rejected, no further tool calls; tests fail? tests pass -> completes or stops cleanly)
        mock_llm.add_canned_response(LLMResponse(content="Stopped cleanly", tool_calls=[]))

        settings = _isolated_settings(test_settings, tmp_path, enabled=True)
        svc = TaskManagerService(llm_client=mock_llm, settings=settings)
        ks = await svc.startup_knowledge_runtime()
        assert ks is not None
        orig_analyze = ks.analyze_repository

        async def spy_analyze(workspace_path, **kwargs):
            captured_expected_ids.append(kwargs.get("expected_snapshot_id"))
            res = await orig_analyze(workspace_path, **kwargs)
            captured_reuse_reasons.append(res.metadata.reuse_reason)
            return res

        monkeypatch.setattr(ks, "analyze_repository", spy_analyze)

        try:
            # 1. Run until PAUSED_FOR_APPROVAL
            await svc._execute_workflow(
                task_id="task-appr-know",
                repository_url=str(remote_dir),
                user_instruction="Inspect and pause",
                workspace_path=str(ws),
                base_branch="main",
                working_branch="agent-fix/task-appr-know",
                max_retries=1,
            )

            async with sf() as check_s:
                repo = TaskRepository(check_s)
                paused_task = await repo.get_task("task-appr-know", include_relations=True)
                assert paused_task is not None
                assert paused_task.status == TaskStatus.PAUSED_FOR_APPROVAL.value
                assert len(paused_task.steps) == 1
                step = paused_task.steps[0]
                assert step.step_index == 0
                raw_dict = json.loads(step.state_snapshot)
                # Minimal snapshot only
                assert set(raw_dict.keys()) == {"knowledge_snapshot_id"}
                initial_snapshot_id = raw_dict["knowledge_snapshot_id"]
                assert isinstance(initial_snapshot_id, str) and initial_snapshot_id
                assert planner_calls == 1
                approval_id = paused_task.approval_requests[0].id

            # 2. Reject approval on UNCHANGED workspace -> resume rechecks freshness and achieves verified_reuse
            async with sf() as resolve_s:
                ok = await svc.resolve_approval(
                    task_id="task-appr-know",
                    approval_id=approval_id,
                    approved=False,
                    feedback="Keep file intact",
                    session=resolve_s,

                    owner_id="test-owner",                )
                assert ok is True

            bg = svc._active_tasks.get("task-appr-know")
            if bg is not None:
                await bg

            assert captured_expected_ids == [None, initial_snapshot_id]
            assert captured_reuse_reasons[-1] == "verified_reuse"
            # Plan from pause was preserved without calling planner again
            assert planner_calls == 1
            assert (ws / "keep.py").exists()
        finally:
            await svc.shutdown_knowledge_runtime()
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_approval_resume_rebuilds_snapshot_when_workspace_mutates_and_supports_repeated_pauses(
    tmp_path, test_settings, monkeypatch
):
    """Changed workspace invalidates reused snapshot_id on resume; repeated pauses get sequential step_index 0, 1."""
    db_path = tmp_path / "appr_repeat.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}", echo=False)
    sf = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False, autoflush=False)

    remote_dir = _init_bare_remote_and_seed(
        tmp_path,
        "appr_repeat",
        {
            "core.py": "def value():\n    return 1\n",
            "test_core.py": "from core import value\ndef test_v():\n    assert value() == 1\n",
            "temp1.py": "# first\n",
            "temp2.py": "# second\n",
        },
    )

    try:
        await init_db(engine)
        monkeypatch.setattr("app.services.task_service.get_session_factory", lambda: _SessionFactoryWrapper(sf))

        ws = tmp_path / "workspaces" / "ws_appr_repeat"
        async with sf() as s:
            await TaskRepository(s).create_task(
                task_id="task-appr-repeat",
                owner_id="test-owner",
                repository_url=str(remote_dir),
                user_instruction="Repeated pauses",
                workspace_path=str(ws),
            )

        observed_calls: List[Dict[str, Any]] = []
        mock_llm = MockLLMClient()
        mock_llm.set_structured_response(
            "PlanGenerationOutput",
            PlanGenerationOutput(
                objective="Repeated delete approvals",
                architecture_overview="Delete two files cleanly",
                steps=[PlanStep(step_id=1, title="Delete", description="Delete files")],
            ),
        )
        mock_llm.set_structured_response(
            "ReviewSummaryOutput",
            ReviewSummaryOutput(
                summary="All done",
                commit_message="chore: cleaned files",
                is_ready_for_commit=True,
            ),
        )
        # Pause 1: request delete_file(temp1.py)
        mock_llm.add_canned_response(
            LLMResponse(
                content="Delete temp1",
                tool_calls=[ToolCallRequest(id="d1", name="delete_file", arguments={"file_path": "temp1.py"})],
            )
        )
        # Resume 1 -> Pause 2: request create_pull_request
        mock_llm.add_canned_response(
            LLMResponse(
                content="Create PR",
                tool_calls=[
                    ToolCallRequest(
                        id="d2",
                        name="create_pull_request",
                        arguments={"title": "Cleanup", "body": "Delete temp1"},
                    )
                ],
            )
        )
        # Resume 2 -> Finish coding
        mock_llm.add_canned_response(LLMResponse(content="Finished deletes", tool_calls=[]))

        settings = _isolated_settings(test_settings, tmp_path, enabled=True)
        svc = TaskManagerService(llm_client=mock_llm, settings=settings)
        ks = await svc.startup_knowledge_runtime()
        assert ks is not None
        orig_analyze = ks.analyze_repository

        async def spy_analyze(workspace_path, **kwargs):
            res = await orig_analyze(workspace_path, **kwargs)
            observed_calls.append(
                {
                    "expected": kwargs.get("expected_snapshot_id"),
                    "snapshot_id": res.metadata.snapshot_id,
                    "reuse_reason": res.metadata.reuse_reason,
                }
            )
            return res

        monkeypatch.setattr(ks, "analyze_repository", spy_analyze)

        try:
            # Initial run -> Pause #1 (step_index 0)
            await svc._execute_workflow(
                task_id="task-appr-repeat",
                repository_url=str(remote_dir),
                user_instruction="Repeated pauses",
                workspace_path=str(ws),
                base_branch="main",
                working_branch="agent-fix/task-appr-repeat",
                max_retries=1,
            )

            async with sf() as s1:
                t1 = await TaskRepository(s1).get_task("task-appr-repeat", include_relations=True)
                assert t1 is not None and len(t1.steps) == 1
                assert t1.steps[0].step_index == 0
                snap0 = TaskRepository.decode_step_snapshot(t1.steps[0].state_snapshot)["knowledge_snapshot_id"]
                appr1 = t1.approval_requests[0].id

            # Approve Pause #1 -> deletes temp1.py (mutating workspace!) -> resumes -> Pause #2 (step_index 1)
            async with sf() as res1_s:
                assert await svc.resolve_approval(
                    task_id="task-appr-repeat",
                    approval_id=appr1,
                    approved=True,
                    feedback="Delete first",
                    session=res1_s,

                    owner_id="test-owner",                )
            bg1 = svc._active_tasks.get("task-appr-repeat")
            if bg1 is not None:
                await bg1

            assert not (ws / "temp1.py").exists()
            # Freshness check ran with snap0, detected workspace mutation -> fingerprint_mismatch -> rebuilt new snapshot
            assert observed_calls[1]["expected"] == snap0
            assert observed_calls[1]["reuse_reason"] == "fingerprint_mismatch"
            assert observed_calls[1]["snapshot_id"] != snap0

            async with sf() as s2:
                t2 = await TaskRepository(s2).get_task("task-appr-repeat", include_relations=True)
                assert t2 is not None
                assert t2.status == TaskStatus.PAUSED_FOR_APPROVAL.value
                assert [st.step_index for st in t2.steps] == [0, 1]
                snap1 = TaskRepository.decode_step_snapshot(t2.steps[1].state_snapshot)["knowledge_snapshot_id"]
                assert snap1 == observed_calls[1]["snapshot_id"]
                pending = [a for a in t2.approval_requests if a.status == "pending"]
                assert len(pending) == 1
                appr2 = pending[0].id

            # Manually mutate another file before Resume #2 -> triggers another rebuild with expected=snap1
            (ws / "core.py").write_text("def value():\n    return 2\n")
            (ws / "test_core.py").write_text(
                "from core import value\ndef test_v():\n    assert value() == 2\n"
            )

            async with sf() as res2_s:
                assert await svc.resolve_approval(
                    task_id="task-appr-repeat",
                    approval_id=appr2,
                    approved=True,
                    feedback="Approve dry-run PR",
                    session=res2_s,

                    owner_id="test-owner",                )
            bg2 = svc._active_tasks.get("task-appr-repeat")
            if bg2 is not None:
                await bg2

            assert observed_calls[2]["expected"] == snap1
            assert observed_calls[2]["reuse_reason"] == "fingerprint_mismatch"
            assert observed_calls[2]["snapshot_id"] != snap1

            async with sf() as s3:
                done_task = await TaskRepository(s3).get_task("task-appr-repeat", include_relations=True)
                assert done_task is not None
                assert done_task.status == TaskStatus.COMPLETED.value
                assert len(done_task.approval_requests) == 2
        finally:
            await svc.shutdown_knowledge_runtime()
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_concurrent_resolve_approval_allows_only_one_resumption(
    tmp_path, test_settings, monkeypatch
):
    """Concurrent resolve_approval calls for the same paused task claim execution exclusively."""
    db_path = tmp_path / "appr_concurrent.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}", echo=False)
    sf = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False, autoflush=False)

    try:
        await init_db(engine)
        ws = tmp_path / "ws_conc_appr"
        ws.mkdir()

        async with sf() as s:
            repo = TaskRepository(s)
            await repo.create_task(
                task_id="task-conc-appr",
                owner_id="test-owner",
                repository_url="https://github.com/example/conc",
                user_instruction="Approve once",
                workspace_path=str(ws),
            )
            await repo.pause_task_for_approval(
                "task-conc-appr",
                step_id="step-conc-0",
                state_snapshot={"knowledge_snapshot_id": "snap_conc_0"},
                resumable_state={"paused_tool_call_id": "call-conc-1"},
            )
            await repo.create_approval_request(
                approval_id="appr-conc-1",
                task_id="task-conc-appr",
                action_type="tool_execution",
                tool_name="delete_file",
                action_payload={"file_path": "x.py"},
            )

        settings = _isolated_settings(test_settings, tmp_path, enabled=True)
        svc = TaskManagerService(llm_client=MockLLMClient(), settings=settings)

        entered_exec = asyncio.Event()
        release_exec = asyncio.Event()

        async def _slow_bg(*args, **kwargs):
            entered_exec.set()
            await release_exec.wait()

        monkeypatch.setattr(svc, "_execute_workflow", _slow_bg)

        # Hold DB query/dispatch inside session 1 briefly so session 2 collides concurrently
        orig_resolve_req = TaskRepository.resolve_approval_request
        claim_entered = asyncio.Event()
        release_claim = asyncio.Event()

        async def _gated_resolve_req(self, **kwargs):
            claim_entered.set()
            await release_claim.wait()
            return await orig_resolve_req(self, **kwargs)

        monkeypatch.setattr(TaskRepository, "resolve_approval_request", _gated_resolve_req)

        async def _call_one():
            async with sf() as s1:
                return await svc.resolve_approval(
                    task_id="task-conc-appr",
                    approval_id="appr-conc-1",
                    approved=False,
                    feedback="first",
                    session=s1,

                    owner_id="test-owner",                )

        async def _call_two():
            async with sf() as s2:
                await claim_entered.wait()
                return await svc.resolve_approval(
                    task_id="task-conc-appr",
                    approval_id="appr-conc-1",
                    approved=False,
                    feedback="second",
                    session=s2,

                    owner_id="test-owner",                )

        t1 = asyncio.create_task(_call_one())
        t2 = asyncio.create_task(_call_two())
        await claim_entered.wait()
        await asyncio.sleep(0)
        release_claim.set()

        r1, r2 = await asyncio.gather(t1, t2)
        assert (r1, r2) == (True, False)

        release_exec.set()
        bg = svc._active_tasks.get("task-conc-appr")
        if bg is not None:
            await bg
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_missing_and_malformed_approval_snapshots_fail_safely(
    tmp_path, test_settings
):
    """Missing (when enabled) or malformed StepModel snapshots fail before mutating approval state."""
    db_path = tmp_path / "appr_bad_snap.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}", echo=False)
    sf = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False, autoflush=False)

    try:
        await init_db(engine)
        settings = _isolated_settings(test_settings, tmp_path, enabled=True)
        svc = TaskManagerService(llm_client=MockLLMClient(), settings=settings)

        # Case 1: Missing snapshot when knowledge_enabled=True
        async with sf() as s:
            repo = TaskRepository(s)
            await repo.create_task(
                task_id="task-missing-snap",
                owner_id="test-owner",
                repository_url="https://github.com/example/bad",
                user_instruction="Missing snap",
                workspace_path=str(tmp_path / "ws_missing"),
            )
            await repo.update_task_phase(
                task_id="task-missing-snap",
                phase=WorkflowPhase.CODING,
                status=TaskStatus.PAUSED_FOR_APPROVAL,
                resumable_state={"paused_tool_call_id": "call-test-1"},
            )
            await repo.create_approval_request(
                approval_id="appr-missing",
                task_id="task-missing-snap",
                action_type="tool_execution",
                tool_name="delete_file",
                action_payload={"file_path": "a.py"},
            )

        async with sf() as s:
            with pytest.raises(ValueError, match="no persisted step snapshot"):
                await svc.resolve_approval(
                    task_id="task-missing-snap",
                    approval_id="appr-missing",
                    approved=True,
                    feedback=None,
                    session=s,

                    owner_id="test-owner",                )

        async with sf() as s:
            t_check = await TaskRepository(s).get_task("task-missing-snap", include_relations=True)
            assert t_check is not None
            assert t_check.approval_requests[0].status == "pending"
            assert "task-missing-snap" not in svc._active_tasks

        # Case 2: Malformed JSON / wrong type / empty snapshot_id fail safely
        bad_payloads = [
            ("{not-json", json.JSONDecodeError),
            ('["not-a-dict"]', ValueError),
            ('{"other": 1}', ValueError),
            ('{"knowledge_snapshot_id": ""}', ValueError),
        ]
        for idx, (raw_text, exc_cls) in enumerate(bad_payloads):
            tid = f"task-bad-{idx}"
            aid = f"appr-bad-{idx}"
            async with sf() as s:
                repo = TaskRepository(s)
                await repo.create_task(
                    task_id=tid,
                    owner_id="test-owner",
                    repository_url="https://github.com/example/bad",
                    user_instruction="Bad snap",
                    workspace_path=str(tmp_path / f"ws_bad_{idx}"),
                )
                await repo.update_task_phase(
                    task_id=tid,
                    phase=WorkflowPhase.CODING,
                    status=TaskStatus.PAUSED_FOR_APPROVAL,
                    resumable_state={"paused_tool_call_id": "call-test-1"},
                )
                await repo.create_approval_request(
                    approval_id=aid,
                    task_id=tid,
                    action_type="tool_execution",
                    tool_name="delete_file",
                    action_payload={"file_path": "x.py"},
                )
                step = await repo.record_step(
                    step_id=f"step-bad-{idx}",
                    task_id=tid,
                    node_name="coding",
                    phase=WorkflowPhase.CODING,
                    step_index=0,
                    state_snapshot={"knowledge_snapshot_id": "placeholder"},
                )
                # Inject corrupt/invalid text directly
                step.state_snapshot = raw_text
                await s.commit()

            async with sf() as s:
                with pytest.raises(exc_cls):
                    await svc.resolve_approval(
                        task_id=tid,
                        approval_id=aid,
                        approved=True,
                        feedback=None,
                        session=s,

                        owner_id="test-owner",                    )

            async with sf() as s:
                t_bad = await TaskRepository(s).get_task(tid, include_relations=True)
                assert t_bad is not None
                assert t_bad.approval_requests[0].status == "pending"
                assert tid not in svc._active_tasks

        # Case 3: When knowledge_enabled=False, missing snapshot resumes cleanly without inventing snapshot_id
        disabled_settings = _isolated_settings(test_settings, tmp_path, enabled=False)
        svc_disabled = TaskManagerService(llm_client=MockLLMClient(), settings=disabled_settings)
        captured_initial: List[Dict[str, Any]] = []

        async def _capture_resume(*args, **kwargs):
            captured_initial.append(kwargs["initial_graph_state"])

        svc_disabled._execute_workflow = _capture_resume  # type: ignore[method-assign]
        async with sf() as s:
            assert await svc_disabled.resolve_approval(
                task_id="task-missing-snap",
                approval_id="appr-missing",
                approved=False,
                feedback="ok without knowledge",
                session=s,

                owner_id="test-owner",            )
        assert captured_initial[0]["knowledge_snapshot_id"] is None
        bg_dis = svc_disabled._active_tasks.get("task-missing-snap")
        if bg_dis is not None:
            await bg_dis
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_enabled_knowledge_requires_valid_snapshot_on_pause_without_partial_mutation(
    tmp_path, test_settings, monkeypatch
):
    """With knowledge_enabled=True, missing or invalid knowledge_snapshot_id on pause fails without PAUSED_FOR_APPROVAL or step insert."""
    db_path = tmp_path / "pause_require_snap.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}", echo=False)
    sf = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False, autoflush=False)

    remote_dir = _init_bare_remote_and_seed(tmp_path, "pause_req", {"main.py": "x = 1\n"})

    try:
        await init_db(engine)
        monkeypatch.setattr("app.services.task_service.get_session_factory", lambda: _SessionFactoryWrapper(sf))

        settings = _isolated_settings(test_settings, tmp_path, enabled=True)
        bad_snapshot_values: List[Any] = [None, "", "   ", 123]

        for idx, bad_val in enumerate(bad_snapshot_values):
            tid = f"task-pause-bad-{idx}"
            ws = tmp_path / "workspaces" / f"ws_pause_bad_{idx}"
            async with sf() as s:
                await TaskRepository(s).create_task(
                    task_id=tid,
                    owner_id="test-owner",
                    repository_url=str(remote_dir),
                    user_instruction="Trigger pause without valid snapshot",
                    workspace_path=str(ws),
                )

            class _FakeGraph:
                async def ainvoke(self, state):
                    return {
                        **state,
                        "pending_approval": {"tool_name": "delete_file"},
                        "knowledge_snapshot_id": bad_val,
                    }

            monkeypatch.setattr("app.graph.builder.build_agent_graph", lambda **kwargs: _FakeGraph())
            svc = TaskManagerService(llm_client=MockLLMClient(), settings=settings)
            try:
                await svc._execute_workflow(
                    task_id=tid,
                    repository_url=str(remote_dir),
                    user_instruction="Trigger pause without valid snapshot",
                    workspace_path=str(ws),
                    base_branch="main",
                    working_branch=f"agent-fix/{tid}",
                    max_retries=1,
                )
            finally:
                await svc.shutdown_knowledge_runtime()

            async with sf() as s:
                db_task = await TaskRepository(s).get_task(tid, include_relations=True)
                assert db_task is not None
                assert db_task.status == TaskStatus.FAILED.value
                assert db_task.status != TaskStatus.PAUSED_FOR_APPROVAL.value
                assert "knowledge_snapshot_id" in (db_task.error_message or "")
                assert db_task.steps == []
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_disabled_knowledge_pauses_cleanly_without_snapshot_and_resumes_lightweight(
    tmp_path, test_settings, monkeypatch
):
    """When knowledge_enabled=False, workflow pauses without a snapshot and resumes without inventing one."""
    db_path = tmp_path / "disabled_pause.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}", echo=False)
    sf = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False, autoflush=False)

    remote_dir = _init_bare_remote_and_seed(
        tmp_path,
        "disabled_pause",
        {
            "main.py": "def ok():\n    return True\n",
            "test_main.py": "from main import ok\ndef test_ok():\n    assert ok()\n",
            "obsolete.py": "# remove\n",
        },
    )

    try:
        await init_db(engine)
        monkeypatch.setattr("app.services.task_service.get_session_factory", lambda: _SessionFactoryWrapper(sf))

        ws = tmp_path / "workspaces" / "ws_disabled_pause"
        async with sf() as s:
            await TaskRepository(s).create_task(
                task_id="task-disabled-flow",
                owner_id="test-owner",
                repository_url=str(remote_dir),
                user_instruction="Delete obsolete.py",
                workspace_path=str(ws),
            )

        mock_llm = MockLLMClient()
        mock_llm.set_structured_response(
            "PlanGenerationOutput",
            PlanGenerationOutput(
                objective="Delete obsolete",
                architecture_overview="Remove obsolete.py",
                steps=[PlanStep(step_id=1, title="Delete", description="Remove obsolete.py")],
            ),
        )
        mock_llm.set_structured_response(
            "ReviewSummaryOutput",
            ReviewSummaryOutput(
                summary="Deleted obsolete.py",
                commit_message="chore: delete obsolete",
                is_ready_for_commit=True,
            ),
        )
        mock_llm.add_canned_response(
            LLMResponse(
                content="Request delete_file",
                tool_calls=[
                    ToolCallRequest(
                        id="c1", name="delete_file", arguments={"file_path": "obsolete.py"}
                    )
                ],
            )
        )
        mock_llm.add_canned_response(LLMResponse(content="Done", tool_calls=[]))

        settings = _isolated_settings(test_settings, tmp_path, enabled=False)
        svc = TaskManagerService(llm_client=mock_llm, settings=settings)
        try:
            await svc._execute_workflow(
                task_id="task-disabled-flow",
                repository_url=str(remote_dir),
                user_instruction="Delete obsolete.py",
                workspace_path=str(ws),
                base_branch="main",
                working_branch="agent-fix/task-disabled-flow",
                max_retries=1,
            )

            async with sf() as s:
                paused = await TaskRepository(s).get_task("task-disabled-flow", include_relations=True)
                assert paused is not None
                assert paused.status == TaskStatus.PAUSED_FOR_APPROVAL.value
                assert paused.steps == []
                appr_id = paused.approval_requests[0].id

            async with sf() as s:
                assert await svc.resolve_approval(
                    task_id="task-disabled-flow",
                    approval_id=appr_id,
                    approved=True,
                    feedback="Approved",
                    session=s,

                    owner_id="test-owner",                )

            bg = svc._active_tasks.get("task-disabled-flow")
            if bg is not None:
                await bg

            async with sf() as s:
                done = await TaskRepository(s).get_task("task-disabled-flow", include_relations=True)
                assert done is not None
                assert done.status == TaskStatus.COMPLETED.value
                assert not (ws / "obsolete.py").exists()
                assert not (tmp_path / "knowledge.db").exists()
        finally:
            await svc.shutdown_knowledge_runtime()
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_repeated_pause_cannot_reuse_stale_snapshot_when_latest_step_invalid(
    tmp_path, test_settings
):
    """Approval restoration inspects only the latest step and never falls back to an older snapshot."""
    db_path = tmp_path / "stale_snap_guard.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}", echo=False)
    sf = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False, autoflush=False)

    try:
        await init_db(engine)
        settings = _isolated_settings(test_settings, tmp_path, enabled=True)
        svc = TaskManagerService(llm_client=MockLLMClient(), settings=settings)

        scenarios = [
            ("task-stale-none", "appr-stale-none", None, ValueError),
            ("task-stale-empty", "appr-stale-empty", '{"knowledge_snapshot_id": ""}', ValueError),
            ("task-stale-corrupt", "appr-stale-corrupt", "{bad-json", json.JSONDecodeError),
        ]

        for tid, aid, latest_raw, expected_exc in scenarios:
            async with sf() as s:
                repo = TaskRepository(s)
                await repo.create_task(
                    task_id=tid,
                    owner_id="test-owner",
                    repository_url="https://github.com/example/stale",
                    user_instruction="Stale guard",
                    workspace_path=str(tmp_path / f"ws_{tid}"),
                )
                await repo.pause_task_for_approval(
                    tid,
                    step_id=f"step-0-{tid}",
                    state_snapshot={"knowledge_snapshot_id": "snap_older_0"},
                )
                step1 = await repo.record_next_step(
                    step_id=f"step-1-{tid}",
                    task_id=tid,
                    node_name="coding",
                    phase=WorkflowPhase.CODING,
                    state_snapshot={"knowledge_snapshot_id": "placeholder"},
                )
                step1.state_snapshot = latest_raw
                await s.commit()

                await repo.create_approval_request(
                    approval_id=aid,
                    task_id=tid,
                    action_type="tool_execution",
                    tool_name="delete_file",
                    action_payload={"file_path": "x.py"},
                )

            async with sf() as s:
                with pytest.raises(expected_exc):
                    await svc.resolve_approval(
                        task_id=tid,
                        approval_id=aid,
                        approved=True,
                        feedback=None,
                        session=s,

                        owner_id="test-owner",                    )

            async with sf() as s:
                check = await TaskRepository(s).get_task(tid, include_relations=True)
                assert check is not None
                assert check.approval_requests[0].status == "pending"
                assert tid not in svc._active_tasks
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_disabled_knowledge_restoration_tolerates_missing_unrelated_and_malformed_snapshots(
    tmp_path, test_settings
):
    """When knowledge_enabled=False, restoration returns None without error on missing/unrelated/malformed snapshots."""
    db_path = tmp_path / "disabled_restore_variants.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}", echo=False)
    sf = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False, autoflush=False)

    try:
        await init_db(engine)
        disabled_settings = _isolated_settings(test_settings, tmp_path, enabled=False)
        enabled_settings = _isolated_settings(test_settings, tmp_path, enabled=True)

        cases = [
            ("task-dis-unrelated", "appr-dis-unrelated", '{"unrelated_key": "value"}', ValueError),
            ("task-dis-empty", "appr-dis-empty", '{"knowledge_snapshot_id": ""}', ValueError),
            ("task-dis-missing-key", "appr-dis-missing-key", "{}", ValueError),
            ("task-dis-non-dict", "appr-dis-non-dict", '["not-a-dict"]', ValueError),
            ("task-dis-malformed", "appr-dis-malformed", "{bad-json", json.JSONDecodeError),
        ]

        captured: Dict[str, Any] = {}
        svc_disabled = TaskManagerService(llm_client=MockLLMClient(), settings=disabled_settings)
        svc_enabled = TaskManagerService(llm_client=MockLLMClient(), settings=enabled_settings)

        async def _capture_resume(*args, **kwargs):
            captured[kwargs["task_id"]] = kwargs["initial_graph_state"]["knowledge_snapshot_id"]

        svc_disabled._execute_workflow = _capture_resume  # type: ignore[method-assign]

        for tid, aid, raw_snapshot, enabled_exc in cases:
            async with sf() as s:
                repo = TaskRepository(s)
                await repo.create_task(
                    task_id=tid,
                    owner_id="test-owner",
                    repository_url="https://github.com/example/dis",
                    user_instruction="Disabled restore check",
                    workspace_path=str(tmp_path / f"ws_{tid}"),
                )
                # Include an older valid step_index=0 to also verify we never fall back to stale snapshots
                await repo.pause_task_for_approval(
                    tid,
                    step_id=f"step-0-{tid}",
                    state_snapshot={"knowledge_snapshot_id": "snap_stale_old"},
                    resumable_state={"paused_tool_call_id": "call-test-1"},
                )
                latest = await repo.record_next_step(
                    step_id=f"step-1-{tid}",
                    task_id=tid,
                    node_name="coding",
                    phase=WorkflowPhase.CODING,
                    state_snapshot={"knowledge_snapshot_id": "placeholder"},
                )
                latest.state_snapshot = raw_snapshot
                await s.commit()

                await repo.create_approval_request(
                    approval_id=aid,
                    task_id=tid,
                    action_type="tool_execution",
                    tool_name="delete_file",
                    action_payload={"file_path": "x.py"},
                )

            # 1. With knowledge_enabled=True, strict validation still rejects without mutating approval
            async with sf() as s:
                with pytest.raises(enabled_exc):
                    await svc_enabled.resolve_approval(
                        task_id=tid,
                        approval_id=aid,
                        approved=False,
                        feedback="strict check",
                        session=s,

                        owner_id="test-owner",                    )

            # 2. With knowledge_enabled=False, restoration returns None without error or stale fallback
            async with sf() as s:
                ok = await svc_disabled.resolve_approval(
                    task_id=tid,
                    approval_id=aid,
                    approved=False,
                    feedback="disabled ok",
                    session=s,

                    owner_id="test-owner",                )
                assert ok is True

            bg = svc_disabled._active_tasks.get(tid)
            if bg is not None:
                await bg
            assert captured[tid] is None
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_cancelling_shutdown_caller_during_init_preserves_init_and_completes_shared_shutdown(
    tmp_path, test_settings, monkeypatch
):
    """Cancelling one shutdown caller while init runs neither cancels init nor abandons shared cleanup."""
    settings = _isolated_settings(test_settings, tmp_path)
    svc = TaskManagerService(llm_client=MockLLMClient(), settings=settings)

    init_started = asyncio.Event()
    allow_init = asyncio.Event()
    init_finished = asyncio.Event()
    close_started = asyncio.Event()
    close_finished = asyncio.Event()
    init_cancelled = False
    close_calls = 0

    orig_init = KnowledgeService.initialize
    orig_close = KnowledgeService.close

    async def blocked_init(self):
        nonlocal init_cancelled
        init_started.set()
        try:
            await allow_init.wait()
            await orig_init(self)
            init_finished.set()
        except asyncio.CancelledError:
            init_cancelled = True
            raise

    async def tracked_close(self):
        nonlocal close_calls
        assert init_finished.is_set(), "close() started before init completed"
        close_calls += 1
        close_started.set()
        await orig_close(self)
        close_finished.set()

    monkeypatch.setattr(KnowledgeService, "initialize", blocked_init)
    monkeypatch.setattr(KnowledgeService, "close", tracked_close)

    # 1. Start initialization and block it
    startup_task = asyncio.create_task(svc.startup_knowledge_runtime(initialize_service=True))
    await init_started.wait()

    # 2. Start first shutdown caller and confirm close has not started
    shutdown_1 = asyncio.create_task(svc.shutdown_knowledge_runtime())
    for _ in range(3):
        await asyncio.sleep(0)
    assert close_started.is_set() is False
    assert close_calls == 0
    assert svc._runtime is not None and svc._runtime.shutdown_task is not None
    shared_shutdown_task = svc._runtime.shutdown_task

    # A second shutdown caller arriving concurrently shares the exact same shutdown_task
    shutdown_2 = asyncio.create_task(svc.shutdown_knowledge_runtime())
    for _ in range(3):
        await asyncio.sleep(0)
    assert svc._runtime.shutdown_task is shared_shutdown_task

    # 3. Cancel the first shutdown caller
    shutdown_1.cancel()
    with pytest.raises(asyncio.CancelledError):
        await shutdown_1
    assert not shared_shutdown_task.cancelled()
    assert close_started.is_set() is False

    # 4. Release initialization
    allow_init.set()

    # 5-7. Verify init was not cancelled, shared cleanup completed, second caller succeeded, and service closed
    ks = await startup_task
    await shutdown_2
    await shared_shutdown_task

    assert init_cancelled is False
    assert init_finished.is_set() is True
    assert close_finished.is_set() is True
    assert close_calls == 1
    assert svc.knowledge_service is None
    assert ks._closed is True

    # Calling shutdown again after completion remains an idempotent no-op
    await svc.shutdown_knowledge_runtime()
    assert close_calls == 1


# ---------------------------------------------------------------------------
# H1: Approval Pause/Resume State Preservation & Multi-Tool Regression Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_h1_resume_skips_planning_preserves_budgets_debug_guidance_and_multi_tool_order(
    tmp_path, test_settings, monkeypatch
):
    """H1: Resume skips repo analysis/planning, preserves budgets & debug_guidance, and finishes multi-tool turns without duplication."""
    from app.agents.schemas import DebugAnalysisOutput

    remote_dir = _init_bare_remote_and_seed(
        tmp_path,
        "h1_multi",
        {
            "old.py": "def old():\n    return 0\n",
            "test_app.py": "from pathlib import Path\n\ndef test_ok():\n    assert Path('post_pause.py').exists()\n",
        },
    )

    db_path = tmp_path / "h1_multi.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")
    sf = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    try:
        await init_db(engine)
        monkeypatch.setattr("app.services.task_service.get_session_factory", lambda: _SessionFactoryWrapper(sf))

        ws = tmp_path / "workspaces" / "ws_h1_multi"
        async with sf() as s:
            await TaskRepository(s).create_task(
                task_id="task-h1-multi",
                owner_id="test-owner",
                repository_url=str(remote_dir),
                user_instruction="Update files and fix test",
                workspace_path=str(ws),
            )

        planner_calls = 0
        debugger_calls = 0
        recorded_generate_calls: List[Dict[str, Any]] = []

        class SpyH1LLM(MockLLMClient):
            async def generate_structured(self, prompt, response_schema, system_instruction=None, **kwargs):
                nonlocal planner_calls, debugger_calls
                if response_schema is PlanGenerationOutput:
                    planner_calls += 1
                elif response_schema is DebugAnalysisOutput:
                    debugger_calls += 1
                return await super().generate_structured(
                    prompt, response_schema, system_instruction=system_instruction, **kwargs
                )

            async def generate(self, messages, system_instruction=None, tools=None, **kwargs):
                recorded_generate_calls.append(
                    {
                        "previous_interaction_id": kwargs.get("previous_interaction_id"),
                        "messages": [
                            {"role": m.role, "name": m.name, "tool_call_id": m.tool_call_id, "content": m.content}
                            for m in messages
                        ],
                    }
                )
                return await super().generate(messages, system_instruction=system_instruction, tools=tools, **kwargs)

        mock_llm = SpyH1LLM()
        mock_llm.set_structured_response(
            "PlanGenerationOutput",
            PlanGenerationOutput(
                objective="Fix test and remove old.py",
                architecture_overview="Fix test_app.py and delete old.py",
                steps=[PlanStep(step_id=1, title="Fix", description="Fix test and clean up")],
            ),
        )
        mock_llm.set_structured_response(
            "DebugAnalysisOutput",
            DebugAnalysisOutput(
                root_cause="test_app.py asserts False",
                proposed_fix="Update test_app.py to assert True and remove old.py",
                files_to_modify=["test_app.py", "old.py"],
            ),
        )
        mock_llm.set_structured_response(
            "ReviewSummaryOutput",
            ReviewSummaryOutput(
                summary="Fixed test and cleaned old.py",
                commit_message="fix: update test and remove old.py",
                is_ready_for_commit=True,
            ),
        )

        # Round 1 (before debugging): no changes -> testing fails -> debugging runs -> coding round 2
        mock_llm.add_canned_response(LLMResponse(content="Initial check", tool_calls=[], interaction_id="int_r1"))
        # Round 2 (after debugging, has debug_guidance & retry_count=1): multi-tool turn!
        # Tool 1: create_file pre_pause.py (executes before pause)
        # Tool 2: delete_file old.py (triggers PAUSED_FOR_APPROVAL)
        # Tool 3: create_file test_app.py (unprocessed before pause -> must execute on resume before LLM call)
        mock_llm.add_canned_response(
            LLMResponse(
                content="Applying multi-step fix",
                interaction_id="int_pause_turn",
                tool_calls=[
                    ToolCallRequest(
                        id="call_pre_1",
                        name="create_file",
                        arguments={"file_path": "pre_pause.py", "content": "PRE = 1\n"},
                    ),
                    ToolCallRequest(
                        id="call_del_2",
                        name="delete_file",
                        arguments={"file_path": "old.py"},
                    ),
                    ToolCallRequest(
                        id="call_post_3",
                        name="create_file",
                        arguments={"file_path": "post_pause.py", "content": "POST = 2\n"},
                    ),
                ],
            )
        )
        # Round 3 (on resume, after post_pause tool executes): LLM receives all 3 tool results & finishes
        mock_llm.add_canned_response(
            LLMResponse(content="All tools completed", tool_calls=[], interaction_id="int_resumed_done")
        )

        settings = _isolated_settings(test_settings, tmp_path, enabled=True)
        svc = TaskManagerService(llm_client=mock_llm, settings=settings)
        ks = await svc.startup_knowledge_runtime()
        assert ks is not None

        # Spy on _execute_workflow to capture initial_graph_state on resume
        captured_resume_states: List[Dict[str, Any]] = []
        orig_exec = svc._execute_workflow

        async def spy_exec(*args, **kwargs):
            if kwargs.get("is_resumption") and kwargs.get("initial_graph_state"):
                captured_resume_states.append(dict(kwargs["initial_graph_state"]))
            return await orig_exec(*args, **kwargs)

        svc._execute_workflow = spy_exec  # type: ignore[method-assign]

        # Seed a non-zero knowledge refresh count via coding_node hook or graph state before pause:
        # Wrap coding_node in app.graph.builder? Even cleaner: verify debugging_node incremented enrichment budget
        # (debugging_node runs _gather_targeted_enrichment) and verify it isn't reset on resume.
        try:
            await svc._execute_workflow(
                task_id="task-h1-multi",
                repository_url=str(remote_dir),
                user_instruction="Update files and fix test",
                workspace_path=str(ws),
                base_branch="main",
                working_branch="agent-fix/task-h1-multi",
                max_retries=2,
            )

            async with sf() as check_s:
                paused = await TaskRepository(check_s).get_task("task-h1-multi", include_relations=True)
                assert paused is not None
                assert paused.status == TaskStatus.PAUSED_FOR_APPROVAL.value
                assert paused.retry_count == 1
                assert planner_calls == 1
                assert debugger_calls == 1
                assert (ws / "pre_pause.py").exists()
                assert (ws / "old.py").exists()
                # post_pause.py must NOT exist yet (call_post_3 did NOT execute before pause)
                assert not (ws / "post_pause.py").exists()
                approval_id = paused.approval_requests[0].id

                snap = TaskRepository.decode_step_snapshot(paused.steps[-1].state_snapshot)
                assert set(snap.keys()) == {"knowledge_snapshot_id"}
                assert paused.resumable_state_json is not None
                rs = json.loads(paused.resumable_state_json)
                assert rs["coding_last_interaction_id"] == "int_pause_turn"
                assert "test_app.py asserts False" in (rs["debug_guidance"] or "")
                assert len(rs["coding_unprocessed_tool_calls"]) == 1
                assert rs["coding_unprocessed_tool_calls"][0]["id"] == "call_post_3"

            # Non-owner cannot resolve approval
            async with sf() as other_s:
                denied = await svc.resolve_approval(
                    task_id="task-h1-multi",
                    approval_id=approval_id,
                    approved=True,
                    feedback="Unauthorized",
                    session=other_s,
                    owner_id="other-user",
                )
                assert denied is False

            # Legitimate owner approves
            async with sf() as res_s:
                ok = await svc.resolve_approval(
                    task_id="task-h1-multi",
                    approval_id=approval_id,
                    approved=True,
                    feedback="Proceed",
                    session=res_s,
                    owner_id="test-owner",
                )
                assert ok is True

            bg = svc._active_tasks.get("task-h1-multi")
            if bg is not None:
                await bg

            # Verify planning was NOT repeated and debugging did NOT rerun
            assert planner_calls == 1
            assert debugger_calls == 1

            # Verify resumed initial_graph_state preserved debug_guidance, retry_count, interaction_id, budgets
            assert len(captured_resume_states) == 1
            resumed_state = captured_resume_states[0]
            assert resumed_state["is_resumption"] is True
            assert resumed_state["retry_count"] == 1
            assert "test_app.py asserts False" in (resumed_state["debug_guidance"] or "")
            assert resumed_state["coding_last_interaction_id"] == "int_pause_turn"

            # Verify the resumed LLM generate() call received previous_interaction_id and all 3 tool results
            assert len(recorded_generate_calls) == 3
            resumed_call = recorded_generate_calls[2]
            assert resumed_call["previous_interaction_id"] == "int_pause_turn"
            tool_ids = [m["tool_call_id"] for m in resumed_call["messages"] if m["role"] == "tool"]
            assert tool_ids == ["call_pre_1", "call_del_2", "call_post_3"]

            # Verify pre_pause.py was NOT executed twice, old.py was deleted, and test_app.py was updated
            async with sf() as final_s:
                final_task = await TaskRepository(final_s).get_task("task-h1-multi", include_relations=True)
                assert final_task is not None
                assert final_task.status == TaskStatus.COMPLETED.value
                create_pre_calls = [
                    tc for tc in final_task.tool_calls
                    if tc.tool_name == "create_file" and "pre_pause.py" in (tc.input_parameters or "")
                ]
                assert len(create_pre_calls) == 1
                assert not (ws / "old.py").exists()
                assert (ws / "post_pause.py").exists()
        finally:
            await svc.shutdown_knowledge_runtime()
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_h1_rejected_approval_skips_protected_tool_and_preserves_budgets_and_context(
    tmp_path, test_settings, monkeypatch
):
    """H1: Rejected approval does not execute protected tool, preserves budgets/context, and skips planning."""
    remote_dir = _init_bare_remote_and_seed(
        tmp_path,
        "h1_reject",
        {
            "keep.py": "KEEP = True\n",
            "test_app.py": "def test_ok():\n    assert True\n",
        },
    )

    db_path = tmp_path / "h1_reject.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")
    sf = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    try:
        await init_db(engine)
        monkeypatch.setattr("app.services.task_service.get_session_factory", lambda: _SessionFactoryWrapper(sf))

        ws = tmp_path / "workspaces" / "ws_h1_reject"
        async with sf() as s:
            await TaskRepository(s).create_task(
                task_id="task-h1-reject",
                owner_id="test-owner",
                repository_url=str(remote_dir),
                user_instruction="Attempt delete then respect rejection",
                workspace_path=str(ws),
            )

        planner_calls = 0
        recorded_generate_calls: List[Dict[str, Any]] = []

        class SpyRejectLLM(MockLLMClient):
            async def generate_structured(self, prompt, response_schema, system_instruction=None, **kwargs):
                nonlocal planner_calls
                if response_schema is PlanGenerationOutput:
                    planner_calls += 1
                return await super().generate_structured(
                    prompt, response_schema, system_instruction=system_instruction, **kwargs
                )

            async def generate(self, messages, system_instruction=None, tools=None, **kwargs):
                recorded_generate_calls.append(
                    {
                        "previous_interaction_id": kwargs.get("previous_interaction_id"),
                        "messages": [
                            {"role": m.role, "name": m.name, "tool_call_id": m.tool_call_id, "content": m.content}
                            for m in messages
                        ],
                    }
                )
                return await super().generate(messages, system_instruction=system_instruction, tools=tools, **kwargs)

        mock_llm = SpyRejectLLM()
        mock_llm.set_structured_response(
            "PlanGenerationOutput",
            PlanGenerationOutput(
                objective="Try deleting keep.py",
                architecture_overview="Delete keep.py",
                steps=[PlanStep(step_id=1, title="Delete", description="Delete keep.py")],
            ),
        )
        mock_llm.set_structured_response(
            "ReviewSummaryOutput",
            ReviewSummaryOutput(
                summary="Kept keep.py after rejection",
                commit_message="chore: keep file",
                is_ready_for_commit=True,
            ),
        )
        mock_llm.add_canned_response(
            LLMResponse(
                content="Requesting delete",
                interaction_id="int_rej_pause",
                tool_calls=[
                    ToolCallRequest(
                        id="call_rej_1",
                        name="delete_file",
                        arguments={"file_path": "keep.py"},
                    )
                ],
            )
        )
        mock_llm.add_canned_response(
            LLMResponse(content="Understood, keeping keep.py", tool_calls=[], interaction_id="int_rej_done")
        )

        settings = _isolated_settings(test_settings, tmp_path, enabled=True)
        svc = TaskManagerService(llm_client=mock_llm, settings=settings)
        await svc.startup_knowledge_runtime()
        try:
            await svc._execute_workflow(
                task_id="task-h1-reject",
                repository_url=str(remote_dir),
                user_instruction="Attempt delete then respect rejection",
                workspace_path=str(ws),
                base_branch="main",
                working_branch="agent-fix/task-h1-reject",
                max_retries=1,
            )

            async with sf() as check_s:
                paused = await TaskRepository(check_s).get_task("task-h1-reject", include_relations=True)
                assert paused is not None
                assert paused.status == TaskStatus.PAUSED_FOR_APPROVAL.value
                approval_id = paused.approval_requests[0].id

            async with sf() as res_s:
                ok = await svc.resolve_approval(
                    task_id="task-h1-reject",
                    approval_id=approval_id,
                    approved=False,
                    feedback="Do not delete keep.py",
                    session=res_s,
                    owner_id="test-owner",
                )
                assert ok is True

            bg = svc._active_tasks.get("task-h1-reject")
            if bg is not None:
                await bg

            assert planner_calls == 1
            assert (ws / "keep.py").exists()
            assert len(recorded_generate_calls) == 2
            resumed_call = recorded_generate_calls[1]
            assert resumed_call["previous_interaction_id"] == "int_rej_pause"
            assert resumed_call["messages"][0]["role"] == "tool"
            assert resumed_call["messages"][0]["tool_call_id"] == "call_rej_1"
            assert "Do not delete keep.py" in resumed_call["messages"][0]["content"]
        finally:
            await svc.shutdown_knowledge_runtime()
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_h1_disabled_knowledge_pause_resume_preserves_resumable_state_and_multi_tool_order(
    tmp_path, test_settings, monkeypatch
):
    """H1: With knowledge_enabled=False, pause creates zero StepModel rows while preserving full resumable state."""
    from app.agents.schemas import DebugAnalysisOutput

    remote_dir = _init_bare_remote_and_seed(
        tmp_path,
        "h1_disabled_multi",
        {
            "old.py": "def old():\n    return 0\n",
            "test_app.py": "from pathlib import Path\n\ndef test_ok():\n    assert Path('post_pause.py').exists()\n",
        },
    )

    db_path = tmp_path / "h1_disabled_multi.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")
    sf = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    try:
        await init_db(engine)
        monkeypatch.setattr("app.services.task_service.get_session_factory", lambda: _SessionFactoryWrapper(sf))

        ws = tmp_path / "workspaces" / "ws_h1_disabled_multi"
        async with sf() as s:
            await TaskRepository(s).create_task(
                task_id="task-h1-dis-multi",
                owner_id="test-owner",
                repository_url=str(remote_dir),
                user_instruction="Update files and fix test without knowledge",
                workspace_path=str(ws),
            )

        planner_calls = 0
        debugger_calls = 0
        recorded_generate_calls: List[Dict[str, Any]] = []

        class SpyDisabledLLM(MockLLMClient):
            async def generate_structured(self, prompt, response_schema, system_instruction=None, **kwargs):
                nonlocal planner_calls, debugger_calls
                if response_schema is PlanGenerationOutput:
                    planner_calls += 1
                elif response_schema is DebugAnalysisOutput:
                    debugger_calls += 1
                return await super().generate_structured(
                    prompt, response_schema, system_instruction=system_instruction, **kwargs
                )

            async def generate(self, messages, system_instruction=None, tools=None, **kwargs):
                recorded_generate_calls.append(
                    {
                        "previous_interaction_id": kwargs.get("previous_interaction_id"),
                        "messages": [
                            {"role": m.role, "name": m.name, "tool_call_id": m.tool_call_id, "content": m.content}
                            for m in messages
                        ],
                    }
                )
                return await super().generate(messages, system_instruction=system_instruction, tools=tools, **kwargs)

        mock_llm = SpyDisabledLLM()
        mock_llm.set_structured_response(
            "PlanGenerationOutput",
            PlanGenerationOutput(
                objective="Fix test and remove old.py",
                architecture_overview="Create post_pause.py and delete old.py",
                steps=[PlanStep(step_id=1, title="Fix", description="Create post_pause.py and delete old.py")],
            ),
        )
        mock_llm.set_structured_response(
            "DebugAnalysisOutput",
            DebugAnalysisOutput(
                root_cause="post_pause.py is missing",
                proposed_fix="Create pre_pause.py, delete old.py, and create post_pause.py",
                files_to_modify=["post_pause.py", "old.py"],
            ),
        )
        mock_llm.set_structured_response(
            "ReviewSummaryOutput",
            ReviewSummaryOutput(
                summary="Created post_pause.py and deleted old.py",
                commit_message="fix: add post_pause.py and delete old.py",
                is_ready_for_commit=True,
            ),
        )

        mock_llm.add_canned_response(LLMResponse(content="Initial check", tool_calls=[], interaction_id="int_d_r1"))
        mock_llm.add_canned_response(
            LLMResponse(
                content="Multi-tool fix",
                interaction_id="int_d_pause",
                tool_calls=[
                    ToolCallRequest(
                        id="call_d_pre_1",
                        name="create_file",
                        arguments={"file_path": "pre_pause.py", "content": "PRE = 1\n"},
                    ),
                    ToolCallRequest(
                        id="call_d_del_2",
                        name="delete_file",
                        arguments={"file_path": "old.py"},
                    ),
                    ToolCallRequest(
                        id="call_d_post_3",
                        name="create_file",
                        arguments={"file_path": "post_pause.py", "content": "POST = 2\n"},
                    ),
                ],
            )
        )
        mock_llm.add_canned_response(
            LLMResponse(content="Finished", tool_calls=[], interaction_id="int_d_done")
        )

        settings = _isolated_settings(test_settings, tmp_path, enabled=False)
        svc = TaskManagerService(llm_client=mock_llm, settings=settings)

        await svc._execute_workflow(
            task_id="task-h1-dis-multi",
            repository_url=str(remote_dir),
            user_instruction="Update files and fix test without knowledge",
            workspace_path=str(ws),
            base_branch="main",
            working_branch="agent-fix/task-h1-dis-multi",
            max_retries=2,
        )

        async with sf() as check_s:
            paused = await TaskRepository(check_s).get_task("task-h1-dis-multi", include_relations=True)
            assert paused is not None
            assert paused.status == TaskStatus.PAUSED_FOR_APPROVAL.value
            # Contract preserved: disabled knowledge creates zero StepModel rows
            assert paused.steps == []
            assert paused.resumable_state_json is not None
            rs = json.loads(paused.resumable_state_json)
            assert rs["coding_last_interaction_id"] == "int_d_pause"
            assert "post_pause.py is missing" in (rs["debug_guidance"] or "")
            assert rs["paused_tool_call_id"] == "call_d_del_2"
            assert len(rs["coding_unprocessed_tool_calls"]) == 1
            assert rs["coding_unprocessed_tool_calls"][0]["id"] == "call_d_post_3"
            approval_id = paused.approval_requests[0].id

        async with sf() as res_s:
            ok = await svc.resolve_approval(
                task_id="task-h1-dis-multi",
                approval_id=approval_id,
                approved=True,
                feedback="Proceed",
                session=res_s,
                owner_id="test-owner",
            )
            assert ok is True

        bg = svc._active_tasks.get("task-h1-dis-multi")
        if bg is not None:
            await bg

        assert planner_calls == 1
        assert debugger_calls == 1
        assert len(recorded_generate_calls) == 3
        resumed_call = recorded_generate_calls[2]
        assert resumed_call["previous_interaction_id"] == "int_d_pause"
        assert [m["tool_call_id"] for m in resumed_call["messages"] if m["role"] == "tool"] == [
            "call_d_pre_1",
            "call_d_del_2",
            "call_d_post_3",
        ]

        async with sf() as final_s:
            final_task = await TaskRepository(final_s).get_task("task-h1-dis-multi", include_relations=True)
            assert final_task is not None
            assert final_task.status == TaskStatus.COMPLETED.value
            assert final_task.resumable_state_json is None
            create_pre_calls = [
                tc for tc in final_task.tool_calls
                if tc.tool_name == "create_file" and "pre_pause.py" in (tc.input_parameters or "")
            ]
            assert len(create_pre_calls) == 1
            assert not (ws / "old.py").exists()
            assert (ws / "post_pause.py").exists()
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_resolve_approval_always_cleans_up_sandbox_on_success_failure_and_cancel(
    tmp_path, test_settings, monkeypatch
):
    """H3: TaskManagerService.resolve_approval() always cleans up its sandbox on success, failure, and cancellation."""
    from unittest.mock import AsyncMock
    from app.models.enums import TaskStatus, WorkflowPhase
    from app.repository.git_manager import GitWorkspaceManager

    db_path = tmp_path / "resolve_appr_cleanup.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")
    sf = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    cleanup_calls = 0

    class SpySandbox:
        async def run_command(self, *args, **kwargs):
            raise AssertionError("not expected")

        async def cleanup(self):
            nonlocal cleanup_calls
            cleanup_calls += 1

    try:
        await init_db(engine)
        monkeypatch.setattr("app.services.task_service.get_session_factory", lambda: _SessionFactoryWrapper(sf))
        monkeypatch.setattr("app.services.task_service.get_sandbox", lambda **kw: SpySandbox())

        settings = _isolated_settings(test_settings, tmp_path, enabled=False)
        monkeypatch.setattr("app.repository.git_manager.get_settings", lambda: settings)
        ws_root = tmp_path / "workspaces"
        ws_root.mkdir(parents=True, exist_ok=True)

        async def _create_paused_task(task_id: str, approval_id: str):
            ws = ws_root / f"ws_{task_id}"
            gm = GitWorkspaceManager(task_id=task_id, workspace_path=ws, settings=settings)
            gm.init_local_empty_repo()
            (ws / "old.py").write_text("x = 1\n")
            payload = {"file_path": "old.py"}
            async with sf() as s:
                repo = TaskRepository(s)
                await repo.create_task(
                    task_id=task_id,
                    owner_id="test-owner",
                    repository_url="https://github.com/octocat/Hello-World.git",
                    user_instruction="Delete old.py",
                    workspace_path=str(ws),
                )
                await repo.update_task_phase(
                    task_id,
                    WorkflowPhase.CODING,
                    status=TaskStatus.PAUSED_FOR_APPROVAL,
                    resumable_state={"plan": {"objective": "x", "steps": []}, "coding_pending_messages": [], "paused_tool_call_id": "call-test-1"},
                )
                await repo.create_approval_request(
                    approval_id=approval_id,
                    task_id=task_id,
                    action_type="tool_execution",
                    tool_name="delete_file",
                    action_payload=payload,
                )

        svc = TaskManagerService(llm_client=MockLLMClient(default_response="done"), settings=settings)

        # 1. Success path (also verify resolve_approval uses aget_status off the main thread)
        import threading
        main_thread_id = threading.get_ident()
        status_thread_ids: list[int] = []
        orig_aget_status = GitWorkspaceManager.aget_status
        aget_status_calls = 0

        async def spy_aget_status(self):
            nonlocal aget_status_calls
            aget_status_calls += 1
            return await orig_aget_status(self)

        orig_get_status = GitWorkspaceManager.get_status

        def spy_get_status(self):
            status_thread_ids.append(threading.get_ident())
            return orig_get_status(self)

        monkeypatch.setattr(GitWorkspaceManager, "aget_status", spy_aget_status)
        monkeypatch.setattr(GitWorkspaceManager, "get_status", spy_get_status)

        await _create_paused_task("task-appr-ok", "appr-ok")
        monkeypatch.setattr(svc, "_execute_workflow", AsyncMock(return_value=None))
        async with sf() as s1:
            ok = await svc.resolve_approval(
                task_id="task-appr-ok",
                approval_id="appr-ok",
                approved=True,
                feedback="go",
                session=s1,
                owner_id="test-owner",
            )
            assert ok is True
        bg = svc._active_tasks.get("task-appr-ok")
        if bg is not None:
            await bg
        assert cleanup_calls == 1
        assert aget_status_calls == 1
        assert status_thread_ids and all(tid != main_thread_id for tid in status_thread_ids)

        # 2. Tool dispatch raises RuntimeError
        await _create_paused_task("task-appr-err", "appr-err")
        mock_registry_err = type("R", (), {
            "dispatch": AsyncMock(side_effect=RuntimeError("dispatch boom")),
            "get_tool_definitions": lambda self: [],
        })()
        monkeypatch.setattr("app.services.task_service.create_default_tool_registry", lambda: mock_registry_err)
        async with sf() as s2:
            with pytest.raises(RuntimeError, match="dispatch boom"):
                await svc.resolve_approval(
                    task_id="task-appr-err",
                    approval_id="appr-err",
                    approved=True,
                    feedback="go",
                    session=s2,
                    owner_id="test-owner",
                )
        assert cleanup_calls == 2

        # 3. Tool dispatch raises asyncio.CancelledError
        await _create_paused_task("task-appr-cancel", "appr-cancel")
        mock_registry_cancel = type("R", (), {
            "dispatch": AsyncMock(side_effect=asyncio.CancelledError()),
            "get_tool_definitions": lambda self: [],
        })()
        monkeypatch.setattr("app.services.task_service.create_default_tool_registry", lambda: mock_registry_cancel)
        async with sf() as s3:
            with pytest.raises(asyncio.CancelledError):
                await svc.resolve_approval(
                    task_id="task-appr-cancel",
                    approval_id="appr-cancel",
                    approved=True,
                    feedback="go",
                    session=s3,
                    owner_id="test-owner",
                )
        assert cleanup_calls == 3
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_h5_resolve_approval_failure_windows_do_not_strand_task(
    tmp_path, test_settings, monkeypatch
):
    """H5: Sandbox failure keeps approval PENDING; post-approval shutdown or cancellation transitions task out of PAUSED_FOR_APPROVAL."""
    from unittest.mock import AsyncMock
    from app.models.enums import ApprovalStatus, TaskStatus, WorkflowPhase
    from app.repository.git_manager import GitWorkspaceManager
    from app.sandbox.factory import SandboxUnavailableError
    from app.services.task_service import ServiceShuttingDownError

    db_path = tmp_path / "h5_appr_windows.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")
    sf = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    try:
        await init_db(engine)
        monkeypatch.setattr("app.services.task_service.get_session_factory", lambda: _SessionFactoryWrapper(sf))

        settings = _isolated_settings(test_settings, tmp_path, enabled=False)
        monkeypatch.setattr("app.repository.git_manager.get_settings", lambda: settings)
        ws_root = tmp_path / "workspaces"
        ws_root.mkdir(parents=True, exist_ok=True)

        async def _seed_paused(task_id: str, appr_id: str):
            ws = ws_root / f"ws_{task_id}"
            gm = GitWorkspaceManager(task_id=task_id, workspace_path=ws, settings=settings)
            gm.init_local_empty_repo()
            (ws / "old.py").write_text("x = 1\n")
            async with sf() as s:
                repo = TaskRepository(s)
                await repo.create_task(
                    task_id=task_id,
                    owner_id="test-owner",
                    repository_url="https://github.com/octocat/Hello-World.git",
                    user_instruction="Delete old.py",
                    workspace_path=str(ws),
                )
                await repo.update_task_phase(
                    task_id,
                    WorkflowPhase.CODING,
                    status=TaskStatus.PAUSED_FOR_APPROVAL,
                    resumable_state={"plan": {"objective": "x", "steps": []}, "coding_pending_messages": [], "paused_tool_call_id": "call-test-1"},
                )
                await repo.create_approval_request(
                    approval_id=appr_id,
                    task_id=task_id,
                    action_type="tool_execution",
                    tool_name="delete_file",
                    action_payload={"file_path": "old.py"},
                )

        # 1. SandboxUnavailableError before approval mutation keeps approval PENDING and task PAUSED_FOR_APPROVAL
        svc1 = TaskManagerService(llm_client=MockLLMClient(default_response="done"), settings=settings)
        await _seed_paused("task-h5-sb-fail", "appr-h5-sb")
        monkeypatch.setattr(
            "app.services.task_service.get_sandbox",
            lambda **kw: (_ for _ in ()).throw(SandboxUnavailableError("no docker")),
        )
        async with sf() as s1:
            with pytest.raises(SandboxUnavailableError):
                await svc1.resolve_approval(
                    task_id="task-h5-sb-fail",
                    approval_id="appr-h5-sb",
                    approved=True,
                    feedback="go",
                    session=s1,
                    owner_id="test-owner",
                )
        async with sf() as v1:
            t1 = await TaskRepository(v1).get_task("task-h5-sb-fail", include_relations=True)
            assert t1.status == TaskStatus.PAUSED_FOR_APPROVAL.value
            assert t1.approval_requests[0].status == ApprovalStatus.PENDING.value

        # 2. Shutdown after approval resolution transitions task out of PAUSED_FOR_APPROVAL to FAILED
        class SpySandbox:
            async def run_command(self, *a, **kw):
                raise AssertionError("unused")
            async def cleanup(self):
                pass

        monkeypatch.setattr("app.services.task_service.get_sandbox", lambda **kw: SpySandbox())
        svc2 = TaskManagerService(llm_client=MockLLMClient(default_response="done"), settings=settings)
        await _seed_paused("task-h5-shut", "appr-h5-shut")

        orig_dispatch = None
        from app.tools.registry import create_default_tool_registry
        real_reg = create_default_tool_registry()
        orig_dispatch = real_reg.dispatch

        async def dispatch_and_shutdown(*a, **kw):
            res = await orig_dispatch(*a, **kw)
            svc2._shutting_down = True
            return res

        real_reg.dispatch = dispatch_and_shutdown  # type: ignore[method-assign]
        monkeypatch.setattr("app.services.task_service.create_default_tool_registry", lambda: real_reg)

        async with sf() as s2:
            with pytest.raises(ServiceShuttingDownError):
                await svc2.resolve_approval(
                    task_id="task-h5-shut",
                    approval_id="appr-h5-shut",
                    approved=True,
                    feedback="go",
                    session=s2,
                    owner_id="test-owner",
                )
        async with sf() as v2:
            t2 = await TaskRepository(v2).get_task("task-h5-shut", include_relations=True)
            assert t2.status == TaskStatus.FAILED.value
            assert t2.approval_requests[0].status == ApprovalStatus.CONSUMED.value

        # 3. CancelledError during dispatch transitions task to CANCELLED (not stranded in PAUSED_FOR_APPROVAL)
        svc3 = TaskManagerService(llm_client=MockLLMClient(default_response="done"), settings=settings)
        await _seed_paused("task-h5-cancel", "appr-h5-cancel")
        cancel_reg = type("R", (), {
            "dispatch": AsyncMock(side_effect=asyncio.CancelledError()),
            "get_tool_definitions": lambda self: [],
        })()
        monkeypatch.setattr("app.services.task_service.create_default_tool_registry", lambda: cancel_reg)
        async with sf() as s3:
            with pytest.raises(asyncio.CancelledError):
                await svc3.resolve_approval(
                    task_id="task-h5-cancel",
                    approval_id="appr-h5-cancel",
                    approved=True,
                    feedback="go",
                    session=s3,
                    owner_id="test-owner",
                )
        async with sf() as v3:
            t3 = await TaskRepository(v3).get_task("task-h5-cancel", include_relations=True)
            assert t3.status == TaskStatus.CANCELLED.value
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_h5_cancel_vs_completion_and_create_shutdown_race(
    tmp_path, test_settings, monkeypatch
):
    """H5: Conditional status updates prevent CANCELLED/COMPLETED overwrites, external cancel marks CANCELLED, and shutdown aborts task creation cleanly."""
    from unittest.mock import AsyncMock
    from app.models.enums import TaskStatus, WorkflowPhase
    from app.models.task import CreateTaskRequest
    from app.services.task_service import ServiceShuttingDownError

    db_path = tmp_path / "h5_races.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")
    sf = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    try:
        await init_db(engine)
        monkeypatch.setattr("app.services.task_service.get_session_factory", lambda: _SessionFactoryWrapper(sf))
        settings = _isolated_settings(test_settings, tmp_path, enabled=False)
        ws_root = tmp_path / "workspaces"
        ws_root.mkdir(parents=True, exist_ok=True)
        svc = TaskManagerService(llm_client=MockLLMClient(default_response="done"), settings=settings)

        # 1. Late workflow completion cannot overwrite CANCELLED, and cancel_task cannot overwrite COMPLETED
        async with sf() as s:
            repo = TaskRepository(s)
            await repo.create_task(
                task_id="task-h5-c1",
                owner_id="owner-h5",
                repository_url="https://github.com/octocat/Hello-World.git",
                user_instruction="Cancel test",
                workspace_path=str(ws_root / "c1"),
            )
            assert await svc.cancel_task("task-h5-c1", s, owner_id="owner-h5") is True
            late = await repo.update_task_phase(
                "task-h5-c1",
                WorkflowPhase.FINISHED,
                status=TaskStatus.COMPLETED,
                expected_statuses=(TaskStatus.PENDING, TaskStatus.RUNNING),
            )
            assert late is None
            assert (await repo.get_task("task-h5-c1")).status == TaskStatus.CANCELLED.value

            await repo.create_task(
                task_id="task-h5-c2",
                owner_id="owner-h5",
                repository_url="https://github.com/octocat/Hello-World.git",
                user_instruction="Complete test",
                workspace_path=str(ws_root / "c2"),
            )
            await repo.update_task_phase(
                "task-h5-c2",
                WorkflowPhase.FINISHED,
                status=TaskStatus.COMPLETED,
                expected_statuses=(TaskStatus.PENDING, TaskStatus.RUNNING),
            )
            assert await svc.cancel_task("task-h5-c2", s, owner_id="owner-h5") is False
            assert (await repo.get_task("task-h5-c2")).status == TaskStatus.COMPLETED.value

        # 2. External cancellation of _execute_workflow marks task CANCELLED and propagates CancelledError
        async with sf() as s_ext:
            await TaskRepository(s_ext).create_task(
                task_id="task-h5-ext-cancel",
                owner_id="owner-h5",
                repository_url="https://github.com/octocat/Hello-World.git",
                user_instruction="Ext cancel",
                workspace_path=str(ws_root / "ext"),
            )
        clone_entered = asyncio.Event()

        class FakeGM:
            def __init__(self, *a, **kw):
                pass
            async def ainitialize_workspace(self, *a, **kw):
                clone_entered.set()
                await asyncio.sleep(30)
                return "main"

        monkeypatch.setattr("app.services.task_service.GitWorkspaceManager", FakeGM)
        wf_task = asyncio.create_task(
            svc._execute_workflow(
                task_id="task-h5-ext-cancel",
                repository_url="https://github.com/octocat/Hello-World.git",
                user_instruction="Ext cancel",
                workspace_path=str(ws_root / "ext"),
                base_branch="main",
                working_branch="agent-fix/ext",
                max_retries=1,
            )
        )
        await clone_entered.wait()
        wf_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await wf_task
        async with sf() as s_chk:
            assert (await TaskRepository(s_chk).get_task("task-h5-ext-cancel")).status == TaskStatus.CANCELLED.value

        # 3. create_and_start_task during shutdown marks created task FAILED and purges its workspace
        monkeypatch.setattr(
            "app.services.task_service.validate_repository_target",
            lambda url, _s: (False, url),
        )
        orig_create_task = TaskRepository.create_task

        async def create_and_trigger_shutdown(self, *args, **kwargs):
            model = await orig_create_task(self, *args, **kwargs)
            svc._shutting_down = True
            return model

        monkeypatch.setattr(TaskRepository, "create_task", create_and_trigger_shutdown)
        req = CreateTaskRequest(
            repository_url="https://github.com/octocat/Hello-World.git",
            user_instruction="Shutdown race",
            base_branch="main",
        )
        async with sf() as s_shut:
            with pytest.raises(ServiceShuttingDownError):
                await svc.create_and_start_task(req, s_shut, owner_id="owner-h5")
            all_tasks = await TaskRepository(s_shut).list_tasks(owner_id="owner-h5")
            aborted = [t for t in all_tasks if t.user_instruction == "Shutdown race"]
            assert len(aborted) == 1
            assert aborted[0].status == TaskStatus.FAILED.value
            assert not Path(aborted[0].workspace_path).exists()
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_h5_approval_rejection_succeeds_without_sandbox(
    tmp_path, test_settings, monkeypatch
):
    """H5: Rejecting an approval succeeds even when Docker/sandbox acquisition fails."""
    from unittest.mock import AsyncMock
    from app.models.enums import ApprovalStatus, TaskStatus, WorkflowPhase
    from app.repository.git_manager import GitWorkspaceManager
    from app.sandbox.factory import SandboxUnavailableError

    db_path = tmp_path / "h5_reject_no_sb.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")
    sf = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    try:
        await init_db(engine)
        monkeypatch.setattr("app.services.task_service.get_session_factory", lambda: _SessionFactoryWrapper(sf))
        monkeypatch.setattr(
            "app.services.task_service.get_sandbox",
            lambda **kw: (_ for _ in ()).throw(SandboxUnavailableError("no docker")),
        )

        settings = _isolated_settings(test_settings, tmp_path, enabled=False)
        monkeypatch.setattr("app.repository.git_manager.get_settings", lambda: settings)
        ws = tmp_path / "workspaces" / "ws_reject_no_sb"
        GitWorkspaceManager(task_id="task-h5-rej", workspace_path=ws, settings=settings).init_local_empty_repo()

        async with sf() as s:
            repo = TaskRepository(s)
            await repo.create_task(
                task_id="task-h5-rej",
                owner_id="test-owner",
                repository_url="https://github.com/octocat/Hello-World.git",
                user_instruction="Reject without sandbox",
                workspace_path=str(ws),
            )
            await repo.update_task_phase(
                "task-h5-rej",
                WorkflowPhase.CODING,
                status=TaskStatus.PAUSED_FOR_APPROVAL,
                resumable_state={"plan": {"objective": "x", "steps": []}, "coding_pending_messages": [], "paused_tool_call_id": "call-test-1"},
            )
            await repo.create_approval_request(
                approval_id="appr-h5-rej",
                task_id="task-h5-rej",
                action_type="tool_execution",
                tool_name="delete_file",
                action_payload={"file_path": "old.py"},
            )

        svc = TaskManagerService(llm_client=MockLLMClient(default_response="done"), settings=settings)
        monkeypatch.setattr(svc, "_execute_workflow", AsyncMock(return_value=None))

        async with sf() as s_rej:
            ok = await svc.resolve_approval(
                task_id="task-h5-rej",
                approval_id="appr-h5-rej",
                approved=False,
                feedback="Do not delete",
                session=s_rej,
                owner_id="test-owner",
            )
            assert ok is True

        bg = svc._active_tasks.get("task-h5-rej")
        if bg is not None:
            await bg

        async with sf() as v:
            t = await TaskRepository(v).get_task("task-h5-rej", include_relations=True)
            assert t is not None
            assert t.approval_requests[0].status == ApprovalStatus.REJECTED.value
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_h6_resolve_approval_enforces_knowledge_category_policy(
    tmp_path, test_settings, monkeypatch
):
    """H6: Resumed approved-tool dispatch blocks KNOWLEDGE tools without an active snapshot and allows them when active."""
    from pydantic import BaseModel
    from app.models.enums import TaskStatus, ToolCategory, WorkflowPhase
    from app.repository.git_manager import GitWorkspaceManager
    from app.tools.base import BaseTool, ToolExecutionContext, ToolResult
    from app.tools.registry import ToolRegistry

    class _DummyArgs(BaseModel):
        query: str

    executed_calls: list[str] = []

    class _DummyKnowledgeTool(BaseTool):
        name = "dummy_knowledge_tool"
        description = "Dummy knowledge tool for H6 resume policy test"
        category = ToolCategory.KNOWLEDGE
        args_schema = _DummyArgs

        def requires_approval(self, args: _DummyArgs, context: ToolExecutionContext) -> bool:
            return True

        async def _run(self, args: _DummyArgs, context: ToolExecutionContext) -> ToolResult:
            executed_calls.append(context.task_id)
            return ToolResult(tool_name=self.name, success=True, output="knowledge-ok")

    def _build_registry() -> ToolRegistry:
        reg = ToolRegistry()
        reg.register(_DummyKnowledgeTool())
        return reg

    class _FakeSandbox:
        async def cleanup(self) -> None:
            return None

    db_path = tmp_path / "h6_resume_category.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")
    sf = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    try:
        await init_db(engine)
        monkeypatch.setattr("app.services.task_service.get_session_factory", lambda: _SessionFactoryWrapper(sf))
        monkeypatch.setattr("app.services.task_service.get_sandbox", lambda **kw: _FakeSandbox())
        monkeypatch.setattr("app.services.task_service.create_default_tool_registry", _build_registry)

        # Case 1: knowledge_enabled=False -> restored_snapshot_id is None -> KNOWLEDGE tool must be blocked
        disabled_settings = _isolated_settings(test_settings, tmp_path, enabled=False)
        monkeypatch.setattr("app.repository.git_manager.get_settings", lambda: disabled_settings)
        ws1 = tmp_path / "workspaces" / "ws_h6_no_snap"
        GitWorkspaceManager(task_id="task-h6-no-snap", workspace_path=ws1, settings=disabled_settings).init_local_empty_repo()

        async with sf() as s:
            repo = TaskRepository(s)
            await repo.create_task(
                task_id="task-h6-no-snap",
                owner_id="test-owner",
                repository_url="https://github.com/octocat/Hello-World.git",
                user_instruction="No snapshot",
                workspace_path=str(ws1),
            )
            await repo.update_task_phase(
                "task-h6-no-snap",
                WorkflowPhase.CODING,
                status=TaskStatus.PAUSED_FOR_APPROVAL,
                resumable_state={"plan": {"objective": "x", "steps": []}, "coding_pending_messages": [], "paused_tool_call_id": "call-h6-no-snap"},
            )
            await repo.create_approval_request(
                approval_id="appr-h6-no-snap",
                task_id="task-h6-no-snap",
                action_type="tool_execution",
                tool_name="dummy_knowledge_tool",
                action_payload={"query": "hello"},
            )

        captured_states: dict[str, dict] = {}
        svc_disabled = TaskManagerService(llm_client=MockLLMClient(default_response="done"), settings=disabled_settings)

        async def _capture_disabled(*args, **kwargs):
            captured_states[kwargs["task_id"]] = kwargs["initial_graph_state"]

        svc_disabled._execute_workflow = _capture_disabled  # type: ignore[method-assign]

        async with sf() as s1:
            ok1 = await svc_disabled.resolve_approval(
                task_id="task-h6-no-snap",
                approval_id="appr-h6-no-snap",
                approved=True,
                feedback=None,
                session=s1,
                owner_id="test-owner",
            )
            assert ok1 is True

        bg1 = svc_disabled._active_tasks.get("task-h6-no-snap")
        if bg1 is not None:
            await bg1

        assert executed_calls == []
        state1 = captured_states["task-h6-no-snap"]
        assert state1["tool_history"][-1]["success"] is False
        assert "not permitted in the current execution phase" in state1["tool_history"][-1]["error"]
        assert "not permitted in the current execution phase" in state1["coding_pending_messages"][-1]["content"]

        # Case 2: knowledge_enabled=True with active snapshot -> KNOWLEDGE tool is allowed
        enabled_settings = _isolated_settings(test_settings, tmp_path, enabled=True)
        monkeypatch.setattr("app.repository.git_manager.get_settings", lambda: enabled_settings)
        ws2 = tmp_path / "workspaces" / "ws_h6_with_snap"
        GitWorkspaceManager(task_id="task-h6-with-snap", workspace_path=ws2, settings=enabled_settings).init_local_empty_repo()

        async with sf() as s:
            repo = TaskRepository(s)
            await repo.create_task(
                task_id="task-h6-with-snap",
                owner_id="test-owner",
                repository_url="https://github.com/octocat/Hello-World.git",
                user_instruction="With snapshot",
                workspace_path=str(ws2),
            )
            await repo.pause_task_for_approval(
                "task-h6-with-snap",
                step_id="step-h6-with-snap",
                state_snapshot={"knowledge_snapshot_id": "snap-h6-active"},
                resumable_state={"plan": {"objective": "x", "steps": []}, "coding_pending_messages": [], "paused_tool_call_id": "call-h6-with-snap"},
            )
            await repo.create_approval_request(
                approval_id="appr-h6-with-snap",
                task_id="task-h6-with-snap",
                action_type="tool_execution",
                tool_name="dummy_knowledge_tool",
                action_payload={"query": "hello"},
            )

        svc_enabled = TaskManagerService(llm_client=MockLLMClient(default_response="done"), settings=enabled_settings)

        async def _capture_enabled(*args, **kwargs):
            captured_states[kwargs["task_id"]] = kwargs["initial_graph_state"]

        svc_enabled._execute_workflow = _capture_enabled  # type: ignore[method-assign]

        async with sf() as s2:
            ok2 = await svc_enabled.resolve_approval(
                task_id="task-h6-with-snap",
                approval_id="appr-h6-with-snap",
                approved=True,
                feedback=None,
                session=s2,
                owner_id="test-owner",
            )
            assert ok2 is True

        bg2 = svc_enabled._active_tasks.get("task-h6-with-snap")
        if bg2 is not None:
            await bg2

        assert executed_calls == ["task-h6-with-snap"]
        state2 = captured_states["task-h6-with-snap"]
        assert state2["tool_history"][-1]["success"] is True
        assert state2["coding_pending_messages"][-1]["content"] == "knowledge-ok"
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_h6_approval_resolved_event_phase_matches_action_type(
    tmp_path, test_settings, monkeypatch
):
    """H6: approval_resolved event uses WorkflowPhase.PULL_REQUEST for pull_request and WorkflowPhase.CODING otherwise."""
    from unittest.mock import AsyncMock
    from app.models.enums import TaskStatus, WorkflowPhase
    from app.repository.git_manager import GitWorkspaceManager

    db_path = tmp_path / "h6_resolved_event_phase.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")
    sf = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    published_events: list = []

    async def _capture_publish(task_id: str, event) -> None:
        published_events.append((task_id, event))

    try:
        await init_db(engine)
        monkeypatch.setattr("app.services.task_service.get_session_factory", lambda: _SessionFactoryWrapper(sf))
        monkeypatch.setattr("app.services.task_service.global_event_bus.publish", _capture_publish)

        settings = _isolated_settings(test_settings, tmp_path, enabled=False)
        monkeypatch.setattr("app.repository.git_manager.get_settings", lambda: settings)

        # 1. Tool approval -> WorkflowPhase.CODING
        ws_tool = tmp_path / "workspaces" / "ws_h6_phase_tool"
        GitWorkspaceManager(task_id="task-h6-phase-tool", workspace_path=ws_tool, settings=settings).init_local_empty_repo()

        async with sf() as s:
            repo = TaskRepository(s)
            await repo.create_task(
                task_id="task-h6-phase-tool",
                owner_id="test-owner",
                repository_url="https://github.com/octocat/Hello-World.git",
                user_instruction="Tool approval phase",
                workspace_path=str(ws_tool),
            )
            await repo.update_task_phase(
                "task-h6-phase-tool",
                WorkflowPhase.CODING,
                status=TaskStatus.PAUSED_FOR_APPROVAL,
                resumable_state={"plan": {"objective": "x", "steps": []}, "coding_pending_messages": [], "paused_tool_call_id": "call-h6-phase-tool"},
            )
            await repo.create_approval_request(
                approval_id="appr-h6-phase-tool",
                task_id="task-h6-phase-tool",
                action_type="tool_execution",
                tool_name="delete_file",
                action_payload={"file_path": "old.py"},
            )

        # 2. PR approval -> WorkflowPhase.PULL_REQUEST
        ws_pr = tmp_path / "workspaces" / "ws_h6_phase_pr"
        GitWorkspaceManager(task_id="task-h6-phase-pr", workspace_path=ws_pr, settings=settings).init_local_empty_repo()

        async with sf() as s:
            repo = TaskRepository(s)
            await repo.create_task(
                task_id="task-h6-phase-pr",
                owner_id="test-owner",
                repository_url="https://github.com/octocat/Hello-World.git",
                user_instruction="PR approval phase",
                workspace_path=str(ws_pr),
                base_branch="main",
                working_branch="agent/fix",
            )
            await repo.update_task_phase(
                "task-h6-phase-pr",
                WorkflowPhase.PULL_REQUEST,
                status=TaskStatus.PAUSED_FOR_APPROVAL,
                resumable_state={"plan": {"objective": "x", "steps": []}, "coding_pending_messages": []},
            )
            await repo.create_approval_request(
                approval_id="appr-h6-phase-pr",
                task_id="task-h6-phase-pr",
                action_type="pull_request",
                tool_name="pull_request",
                action_payload={
                    "repository_url": "https://github.com/octocat/Hello-World.git",
                    "working_branch": "agent/fix",
                    "base_branch": "main",
                    "commit_sha": "",
                },
            )

        svc = TaskManagerService(llm_client=MockLLMClient(default_response="done"), settings=settings)
        monkeypatch.setattr(svc, "_execute_workflow", AsyncMock(return_value=None))

        async with sf() as s1:
            assert await svc.resolve_approval(
                task_id="task-h6-phase-tool",
                approval_id="appr-h6-phase-tool",
                approved=False,
                feedback="no",
                session=s1,
                owner_id="test-owner",
            ) is True

        async with sf() as s2:
            assert await svc.resolve_approval(
                task_id="task-h6-phase-pr",
                approval_id="appr-h6-phase-pr",
                approved=True,
                feedback="go",
                session=s2,
                owner_id="test-owner",
            ) is True

        for tid in ("task-h6-phase-tool", "task-h6-phase-pr"):
            bg = svc._active_tasks.get(tid)
            if bg is not None:
                await bg

        tool_events = [
            ev for tid, ev in published_events
            if tid == "task-h6-phase-tool" and ev.event_type == "approval_resolved"
        ]
        pr_events = [
            ev for tid, ev in published_events
            if tid == "task-h6-phase-pr" and ev.event_type == "approval_resolved"
        ]
        assert len(tool_events) == 1
        assert tool_events[0].phase == WorkflowPhase.CODING
        assert len(pr_events) == 1
        assert pr_events[0].phase == WorkflowPhase.PULL_REQUEST
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_h6_paused_tool_call_id_validation_and_preservation(
    tmp_path, test_settings, monkeypatch
):
    """H6: tool_execution approvals require non-empty paused_tool_call_id and preserve it; PR approvals do not."""
    from pydantic import BaseModel
    from app.models.enums import ApprovalStatus, TaskStatus, ToolCategory, WorkflowPhase
    from app.repository.git_manager import GitWorkspaceManager
    from app.tools.base import BaseTool, ToolExecutionContext, ToolResult
    from app.tools.registry import ToolRegistry

    class _DummyArgs(BaseModel):
        path: str

    executed: list[str] = []

    class _DummyTool(BaseTool):
        name = "dummy_guarded_tool"
        description = "Dummy guarded tool"
        category = ToolCategory.EDITING
        args_schema = _DummyArgs

        def requires_approval(self, args: _DummyArgs, context: ToolExecutionContext) -> bool:
            return True

        async def _run(self, args: _DummyArgs, context: ToolExecutionContext) -> ToolResult:
            executed.append(context.task_id)
            return ToolResult(tool_name=self.name, success=True, output="tool-ok")

    def _build_registry() -> ToolRegistry:
        reg = ToolRegistry()
        reg.register(_DummyTool())
        return reg

    class _FakeSandbox:
        async def cleanup(self) -> None:
            return None

    db_path = tmp_path / "h6_tool_call_id.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")
    sf = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    try:
        await init_db(engine)
        monkeypatch.setattr("app.services.task_service.get_session_factory", lambda: _SessionFactoryWrapper(sf))
        monkeypatch.setattr("app.services.task_service.get_sandbox", lambda **kw: _FakeSandbox())
        monkeypatch.setattr("app.services.task_service.create_default_tool_registry", _build_registry)

        settings = _isolated_settings(test_settings, tmp_path, enabled=False)
        monkeypatch.setattr("app.repository.git_manager.get_settings", lambda: settings)

        captured_states: dict[str, dict] = {}
        svc = TaskManagerService(llm_client=MockLLMClient(default_response="done"), settings=settings)

        async def _capture_resume(*args, **kwargs):
            captured_states[kwargs["task_id"]] = kwargs["initial_graph_state"]

        svc._execute_workflow = _capture_resume  # type: ignore[method-assign]

        async def _seed_paused_task(
            tid: str,
            aid: str,
            action_type: str,
            tool_name: str,
            payload: dict,
            resumable_state: dict,
        ) -> None:
            ws = tmp_path / "workspaces" / f"ws_{tid}"
            GitWorkspaceManager(task_id=tid, workspace_path=ws, settings=settings).init_local_empty_repo()
            async with sf() as s:
                repo = TaskRepository(s)
                await repo.create_task(
                    task_id=tid,
                    owner_id="test-owner",
                    repository_url="https://github.com/octocat/Hello-World.git",
                    user_instruction=f"Test {tid}",
                    workspace_path=str(ws),
                    base_branch="main",
                    working_branch="agent/fix",
                )
                await repo.update_task_phase(
                    tid,
                    WorkflowPhase.PULL_REQUEST if action_type == "pull_request" else WorkflowPhase.CODING,
                    status=TaskStatus.PAUSED_FOR_APPROVAL,
                    resumable_state=resumable_state,
                )
                await repo.create_approval_request(
                    approval_id=aid,
                    task_id=tid,
                    action_type=action_type,
                    tool_name=tool_name,
                    action_payload=payload,
                )

        # 1. Approved tool_execution with valid paused_tool_call_id
        await _seed_paused_task(
            "task-tc-approve",
            "appr-tc-approve",
            "tool_execution",
            "dummy_guarded_tool",
            {"path": "a.py"},
            {"plan": {"objective": "x", "steps": []}, "coding_pending_messages": [], "paused_tool_call_id": "call-valid-approve"},
        )
        async with sf() as s:
            assert await svc.resolve_approval("task-tc-approve", "appr-tc-approve", True, None, s, owner_id="test-owner") is True
        await svc._active_tasks["task-tc-approve"]
        assert executed == ["task-tc-approve"]
        assert captured_states["task-tc-approve"]["coding_pending_messages"][-1]["tool_call_id"] == "call-valid-approve"

        # 2. Rejected tool_execution with valid paused_tool_call_id
        await _seed_paused_task(
            "task-tc-reject",
            "appr-tc-reject",
            "tool_execution",
            "dummy_guarded_tool",
            {"path": "b.py"},
            {"plan": {"objective": "x", "steps": []}, "coding_pending_messages": [], "paused_tool_call_id": "call-valid-reject"},
        )
        async with sf() as s:
            assert await svc.resolve_approval("task-tc-reject", "appr-tc-reject", False, "no", s, owner_id="test-owner") is True
        await svc._active_tasks["task-tc-reject"]
        assert executed == ["task-tc-approve"]
        assert captured_states["task-tc-reject"]["coding_pending_messages"][-1]["tool_call_id"] == "call-valid-reject"

        # 3. Missing or blank paused_tool_call_id -> fails before resolving approval or executing tool
        for suffix, bad_val in (("missing", None), ("empty", ""), ("blank", "   ")):
            tid = f"task-tc-{suffix}"
            aid = f"appr-tc-{suffix}"
            rstate = {"plan": {"objective": "x", "steps": []}, "coding_pending_messages": []}
            if bad_val is not None:
                rstate["paused_tool_call_id"] = bad_val
            await _seed_paused_task(tid, aid, "tool_execution", "dummy_guarded_tool", {"path": "c.py"}, rstate)
            async with sf() as s:
                with pytest.raises(ValueError, match="paused_tool_call_id"):
                    await svc.resolve_approval(tid, aid, True, None, s, owner_id="test-owner")
            async with sf() as check_s:
                t = await TaskRepository(check_s).get_task(tid, include_relations=True)
                assert t is not None
                assert t.approval_requests[0].status == ApprovalStatus.PENDING.value
        assert executed == ["task-tc-approve"]

        # 4. PR approval works without paused_tool_call_id
        await _seed_paused_task(
            "task-tc-pr",
            "appr-tc-pr",
            "pull_request",
            "pull_request",
            {
                "repository_url": "https://github.com/octocat/Hello-World.git",
                "working_branch": "agent/fix",
                "base_branch": "main",
                "commit_sha": "",
            },
            {"plan": {"objective": "x", "steps": []}, "coding_pending_messages": []},
        )
        async with sf() as s:
            assert await svc.resolve_approval("task-tc-pr", "appr-tc-pr", True, "ship it", s, owner_id="test-owner") is True
        await svc._active_tasks["task-tc-pr"]
        assert captured_states["task-tc-pr"]["pull_request_approved"] is True
    finally:
        await engine.dispose()
