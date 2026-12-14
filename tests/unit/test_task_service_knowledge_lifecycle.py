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
                    task_id=tid, phase=WorkflowPhase.CODING, status=TaskStatus.PAUSED_FOR_APPROVAL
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
