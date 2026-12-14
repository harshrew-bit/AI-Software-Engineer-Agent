"""Task Orchestration and Execution Service."""

import asyncio
import inspect
import json
import logging
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Set
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, get_settings
from app.database.repository import TaskRepository, validate_owner_id
from app.database.session import get_session_factory
from app.graph.state import GraphState
from app.knowledge.service import KnowledgeService
from app.llm.base import BaseLLMClient
from app.llm.factory import get_llm_client
from app.models.db_models import StepModel
from app.models.enums import ApprovalStatus, TaskStatus, WorkflowPhase
from app.models.state import AgentPlan, PendingApproval, TestExecutionSummary, ToolExecutionRecord
from app.sandbox.factory import get_sandbox
from app.models.task import (
    CreateTaskRequest,
    TaskDetailResponse,
    TaskEvent,
    TaskResponse,
)
from app.repository.git_manager import (
    GitWorkspaceManager,
    validate_git_ref_name,
    validate_repository_target,
)
from app.services.event_bus import global_event_bus
from app.services.workspace_service import WorkspaceService
from app.tools.base import ToolExecutionContext
from app.tools.registry import create_default_tool_registry

logger = logging.getLogger(__name__)


@dataclass
class _KnowledgeRuntime:
    """Single-event-loop runtime state for a TaskManagerService-managed KnowledgeService."""

    owner_loop: asyncio.AbstractEventLoop
    lock: asyncio.Lock
    service: Optional[KnowledgeService] = None
    owns_service: bool = False
    initialized: bool = False
    state: Literal["active", "closing", "closed", "close_failed"] = "active"
    init_task: Optional[asyncio.Task[KnowledgeService]] = None
    shutdown_task: Optional[asyncio.Task[None]] = None
    last_close_error: Optional[BaseException] = None


def _restore_approval_knowledge_snapshot(
    steps: Sequence[StepModel],
    *,
    require_snapshot: bool,
) -> Optional[str]:
    """Restore and validate the minimal knowledge_snapshot_id dict from the latest StepModel row."""
    ordered = sorted(steps, key=lambda s: (s.step_index, s.started_at, s.id))
    if not ordered:
        if require_snapshot:
            raise ValueError("Task paused for approval has no persisted step snapshot")
        return None

    # Never fall back to an older step's snapshot if the latest step is missing or invalid.
    latest_step = ordered[-1]
    if latest_step.state_snapshot is None:
        if require_snapshot:
            raise ValueError(
                f"Approval step '{latest_step.id}' is missing a persisted state_snapshot"
            )
        return None

    try:
        decoded = TaskRepository.decode_step_snapshot(latest_step.state_snapshot)
    except (json.JSONDecodeError, TypeError, ValueError):
        if require_snapshot:
            raise
        logger.warning(
            "Ignoring malformed approval snapshot for step '%s' while knowledge is disabled.",
            latest_step.id,
        )
        return None

    if not isinstance(decoded, dict):
        if require_snapshot:
            raise ValueError(
                f"Approval snapshot for step '{latest_step.id}' did not decode to a dictionary"
            )
        return None

    snapshot_id = decoded.get("knowledge_snapshot_id")
    if not isinstance(snapshot_id, str) or not snapshot_id.strip():
        if require_snapshot:
            raise ValueError(
                f"Approval snapshot for step '{latest_step.id}' is missing a non-empty 'knowledge_snapshot_id'"
            )
        return None
    return snapshot_id.strip()


class ServiceShuttingDownError(RuntimeError):
    """Raised when a workflow launch or resumption is attempted during service shutdown."""


class TaskManagerService:
    """Service managing task lifecycles, database persistence, and background LangGraph workers."""

    def __init__(
        self,
        llm_client: Optional[BaseLLMClient] = None,
        workspace_service: Optional[WorkspaceService] = None,
        settings: Optional[Settings] = None,
        knowledge_service: Optional[KnowledgeService] = None,
    ):
        self.settings = settings or get_settings()
        self.llm_client = llm_client or get_llm_client()
        self.workspace_service = workspace_service or WorkspaceService()
        self._active_tasks: Dict[str, asyncio.Task] = {}
        self._runtime_guard = threading.Lock()
        self._injected_knowledge_service: Optional[KnowledgeService] = knowledge_service
        self._runtime: Optional[_KnowledgeRuntime] = None
        self._approval_in_progress: Set[str] = set()
        self._shutting_down: bool = False
        self._shutdown_completed: bool = False
        self._shutdown_loop: Optional[asyncio.AbstractEventLoop] = None
        self._shutdown_task: Optional[asyncio.Task[None]] = None
        self._llm_closed: bool = False

    @property
    def knowledge_service(self) -> Optional[KnowledgeService]:
        """Return the currently bound KnowledgeService instance, if any."""
        with self._runtime_guard:
            return self._runtime.service if self._runtime is not None else None

    def _get_or_init_runtime(
        self,
        *,
        allow_create: bool,
        for_shutdown: bool = False,
    ) -> Optional[_KnowledgeRuntime]:
        """Enforce single-event-loop ownership and inspect/initialize runtime state atomically."""
        current_loop = asyncio.get_running_loop()
        with self._runtime_guard:
            rt = self._runtime
            if rt is None or rt.state == "closed":
                if not allow_create:
                    return None
                rt = _KnowledgeRuntime(
                    owner_loop=current_loop,
                    lock=asyncio.Lock(),
                    state="active",
                )
                self._runtime = rt
                return rt

            if rt.owner_loop is not current_loop:
                if rt.state == "close_failed":
                    raise RuntimeError(
                        "Previous KnowledgeService close failed on another event loop; "
                        f"open resources may remain ({rt.last_close_error!r}); cannot reuse or "
                        "replace from a different event loop"
                    )
                raise RuntimeError(
                    "KnowledgeService runtime is bound to a different event loop and cannot "
                    "be accessed or closed across loops"
                )

            if rt.state == "close_failed":
                if for_shutdown:
                    return rt
                raise RuntimeError(
                    "Previous KnowledgeService shutdown failed; open resources remain unresolved "
                    f"({rt.last_close_error!r})"
                )

            if rt.state == "closing" and not for_shutdown:
                raise RuntimeError("KnowledgeService runtime is closing")

            return rt

    async def _ensure_service_created(
        self, rt: _KnowledgeRuntime
    ) -> Optional[KnowledgeService]:
        """Create or attach the loop-bound KnowledgeService while holding rt.lock."""
        async with rt.lock:
            if rt.state == "closing":
                raise RuntimeError("KnowledgeService runtime is closing")
            if rt.state == "close_failed":
                raise RuntimeError(
                    "Previous KnowledgeService shutdown failed; open resources remain unresolved"
                )
            if rt.state != "active":
                raise RuntimeError(f"KnowledgeService runtime is in invalid state '{rt.state}'")

            if rt.service is None:
                if self._injected_knowledge_service is not None:
                    rt.service = self._injected_knowledge_service
                    rt.owns_service = False
                else:
                    rt.service = KnowledgeService(settings=self.settings)
                    rt.owns_service = True
            return rt.service

    async def _initialize_runtime_service(
        self, rt: _KnowledgeRuntime, ks: KnowledgeService
    ) -> KnowledgeService:
        """Execute KnowledgeService.initialize() once inside a shielded shared task."""
        try:
            if rt.owns_service:
                await ks.initialize()
        except BaseException:
            with self._runtime_guard:
                rt.initialized = False
            raise
        with self._runtime_guard:
            rt.initialized = True
        return ks

    async def startup_knowledge_runtime(
        self, *, initialize_service: bool = False
    ) -> Optional[KnowledgeService]:
        """Bind KnowledgeService lifecycle to the current event loop and optionally initialize it."""
        with self._runtime_guard:
            self._shutting_down = False
            self._shutdown_completed = False
            self._shutdown_task = None
            self._shutdown_loop = None
            self._llm_closed = False

        rt = self._get_or_init_runtime(allow_create=True, for_shutdown=False)
        assert rt is not None
        current_loop = asyncio.get_running_loop()

        init_task: Optional[asyncio.Task[KnowledgeService]] = None
        async with rt.lock:
            with self._runtime_guard:
                state = rt.state
            if state == "closing":
                raise RuntimeError("KnowledgeService runtime is closing")
            if state == "close_failed":
                raise RuntimeError(
                    "Previous KnowledgeService shutdown failed; open resources remain unresolved "
                    f"({rt.last_close_error!r})"
                )
            if state != "active":
                raise RuntimeError(f"KnowledgeService runtime is in invalid state '{state}'")

            if rt.service is None:
                if self._injected_knowledge_service is not None:
                    rt.service = self._injected_knowledge_service
                    rt.owns_service = False
                else:
                    rt.service = KnowledgeService(settings=self.settings)
                    rt.owns_service = True

            ks = rt.service
            assert ks is not None
            if not initialize_service:
                return ks
            if rt.initialized:
                return ks

            if rt.init_task is None or rt.init_task.done():
                rt.init_task = current_loop.create_task(
                    self._initialize_runtime_service(rt, ks),
                    name="task-manager-knowledge-init",
                )
            init_task = rt.init_task

        return await asyncio.shield(init_task)

    async def acquire_knowledge_service(self) -> KnowledgeService:
        """Obtain the owning-loop KnowledgeService, rejecting cross-loop or post-shutdown calls."""
        rt = self._get_or_init_runtime(allow_create=True, for_shutdown=False)
        assert rt is not None
        ks = await self._ensure_service_created(rt)
        assert ks is not None
        return ks

    async def _close_runtime_service(
        self,
        rt: _KnowledgeRuntime,
        *,
        init_task: Optional[asyncio.Task[KnowledgeService]] = None,
    ) -> None:
        """Await any shared init task to completion, execute KnowledgeService.close(), and retain errors."""
        if init_task is not None and not init_task.done():
            try:
                await asyncio.shield(init_task)
            except asyncio.CancelledError:
                pass
            except Exception:
                # Startup callers observe init failures directly; shutdown proceeds to close rt.service cleanly.
                pass

        async with rt.lock:
            ks = rt.service
            owns_service = rt.owns_service

        if ks is None or not owns_service:
            with self._runtime_guard:
                rt.service = None
                rt.owns_service = False
                rt.initialized = False
                rt.init_task = None
                rt.state = "closed"
                rt.last_close_error = None
            return

        try:
            await ks.close()
        except BaseException as exc:
            with self._runtime_guard:
                rt.state = "close_failed"
                rt.last_close_error = exc
            raise

        with self._runtime_guard:
            rt.service = None
            rt.owns_service = False
            rt.initialized = False
            rt.init_task = None
            rt.state = "closed"
            rt.last_close_error = None

    async def shutdown_knowledge_runtime(self) -> None:
        """Ensure a single shared shutdown task waits for any in-flight init and closes KnowledgeService."""
        rt = self._get_or_init_runtime(allow_create=False, for_shutdown=True)
        if rt is None:
            return

        current_loop = asyncio.get_running_loop()
        async with rt.lock:
            if rt.state == "closed":
                return
            with self._runtime_guard:
                rt.state = "closing"
            if rt.shutdown_task is None or rt.shutdown_task.done():
                rt.shutdown_task = current_loop.create_task(
                    self._close_runtime_service(rt, init_task=rt.init_task),
                    name="task-manager-knowledge-shutdown",
                )
            shutdown_task = rt.shutdown_task

        await asyncio.shield(shutdown_task)

    async def _close_llm_client_once(self) -> None:
        """Close self.llm_client at most once if it exposes an aclose() method."""
        with self._runtime_guard:
            if self._llm_closed:
                return
            self._llm_closed = True
            llm_client = self.llm_client

        if llm_client is None:
            return
        aclose_fn = getattr(llm_client, "aclose", None)
        if not callable(aclose_fn):
            return
        result = aclose_fn()
        if inspect.isawaitable(result):
            await result

    async def _perform_shutdown(self, *, drain_workflows: bool, drain_timeout: float) -> None:
        """Drain or cancel active workflows (when requested), close LLM client once, and shut down KnowledgeService."""
        if drain_workflows:
            with self._runtime_guard:
                active = [t for t in self._active_tasks.values() if not t.done()]

            if active:
                _, pending = await asyncio.wait(active, timeout=drain_timeout)
                if pending:
                    for task in pending:
                        task.cancel()
                    await asyncio.gather(*pending, return_exceptions=True)

            llm_exc: Optional[BaseException] = None
            try:
                await self._close_llm_client_once()
            except BaseException as exc:
                llm_exc = exc

            try:
                await self.shutdown_knowledge_runtime()
            except BaseException as ks_exc:
                if llm_exc is not None:
                    try:
                        llm_exc.add_note(f"Knowledge runtime shutdown also failed: {ks_exc!r}")
                    except Exception:
                        pass
                    raise llm_exc
                raise

            if llm_exc is not None:
                raise llm_exc
        else:
            # Lifespan exit: drain KnowledgeService ops and LLM requests concurrently without cancelling workflow tasks.
            results = await asyncio.gather(
                self.shutdown_knowledge_runtime(),
                self._close_llm_client_once(),
                return_exceptions=True,
            )
            errors = [r for r in results if isinstance(r, BaseException)]
            if errors:
                primary = errors[0]
                for extra in errors[1:]:
                    try:
                        primary.add_note(f"Additional shutdown failure: {extra!r}")
                    except Exception:
                        pass
                raise primary

        with self._runtime_guard:
            self._shutdown_completed = True

    async def shutdown(self, *, drain_workflows: bool = False, drain_timeout: float = 5.0) -> None:
        """Idempotently shut down KnowledgeService and close LLM client once (optionally draining/cancelling workflows)."""
        if drain_timeout < 0:
            raise ValueError("drain_timeout must be non-negative")

        current_loop = asyncio.get_running_loop()
        with self._runtime_guard:
            self._shutting_down = True
            if self._shutdown_completed:
                return
            if self._shutdown_task is None or self._shutdown_loop is not current_loop or (
                self._shutdown_task.done() and self._shutdown_task.exception() is not None
            ):
                if (
                    self._shutdown_task is not None
                    and not self._shutdown_task.done()
                    and self._shutdown_loop is not current_loop
                ):
                    raise RuntimeError(
                        "TaskManagerService.shutdown() cannot be awaited from a different event loop while active"
                    )
                self._shutdown_loop = current_loop
                self._shutdown_task = current_loop.create_task(
                    self._perform_shutdown(
                        drain_workflows=drain_workflows,
                        drain_timeout=drain_timeout,
                    ),
                    name="task-manager-service-shutdown",
                )
            shutdown_task = self._shutdown_task

        await asyncio.shield(shutdown_task)

    async def _acquire_workflow_knowledge_service(self) -> Optional[KnowledgeService]:
        """Acquire shared KnowledgeService for an active workflow, without creating ephemeral instances on shutdown."""
        current_loop = asyncio.get_running_loop()
        with self._runtime_guard:
            rt = self._runtime
            if rt is not None:
                if rt.owner_loop is not current_loop:
                    raise RuntimeError(
                        "KnowledgeService runtime is bound to a different event loop and cannot "
                        "be accessed across loops"
                    )
                if rt.state in ("closing", "close_failed"):
                    logger.warning(
                        "KnowledgeService runtime is in state '%s'; running workflow with "
                        "lightweight legacy fallback (allow_ephemeral_knowledge=False).",
                        rt.state,
                    )
                    return None
        try:
            return await self.acquire_knowledge_service()
        except RuntimeError as exc:
            with self._runtime_guard:
                rt_after = self._runtime
                is_same_loop_closing = (
                    rt_after is not None
                    and rt_after.owner_loop is current_loop
                    and rt_after.state in ("closing", "close_failed")
                )
            if is_same_loop_closing:
                logger.warning(
                    "KnowledgeService runtime entered closing state during acquisition (%s); "
                    "using lightweight legacy fallback without ephemeral instantiation.",
                    exc,
                )
                return None
            raise

    async def create_and_start_task(
        self,
        request: CreateTaskRequest,
        session: AsyncSession,
        *,
        owner_id: str,
    ) -> TaskResponse:
        """Create task in DB, initialize workspace, and start background workflow execution."""
        with self._runtime_guard:
            if self._shutting_down:
                raise ServiceShuttingDownError("TaskManagerService is shutting down")

        validated_owner_id = validate_owner_id(owner_id, allow_legacy=False)
        validate_git_ref_name(request.base_branch, kind="base_branch")
        if request.working_branch is not None:
            validate_git_ref_name(request.working_branch, kind="working_branch")
        _, validated_repo_target = await asyncio.to_thread(
            validate_repository_target,
            request.repository_url,
            self.settings,
        )

        task_id = f"task_{uuid.uuid4().hex[:10]}"
        workspace_path = self.workspace_service.allocate_workspace(task_id)
        working_branch = request.working_branch or f"agent-fix/{task_id}"

        repo = TaskRepository(session)
        task_model = await repo.create_task(
            task_id=task_id,
            owner_id=validated_owner_id,
            repository_url=validated_repo_target,
            user_instruction=request.user_instruction,
            workspace_path=str(workspace_path),
            base_branch=request.base_branch,
            working_branch=working_branch,
            max_retries=request.max_retries,
        )

        # Spawn background LangGraph workflow under the same guard as shutdown
        with self._runtime_guard:
            if self._shutting_down:
                raise ServiceShuttingDownError("TaskManagerService is shutting down")
            bg_task = asyncio.create_task(
                self._execute_workflow(
                    task_id=task_id,
                    repository_url=validated_repo_target,
                    user_instruction=request.user_instruction,
                    workspace_path=str(workspace_path),
                    base_branch=request.base_branch,
                    working_branch=working_branch,
                    max_retries=request.max_retries,
                )
            )
            self._active_tasks[task_id] = bg_task

        return TaskResponse(
            id=task_model.id,
            owner_id=task_model.owner_id,
            repository_url=task_model.repository_url,
            user_instruction=task_model.user_instruction,
            status=TaskStatus(task_model.status),
            current_phase=WorkflowPhase(task_model.current_phase),
            base_branch=task_model.base_branch,
            working_branch=task_model.working_branch,
            retry_count=task_model.retry_count,
            created_at=task_model.created_at,
            updated_at=task_model.updated_at,
        )

    async def _execute_workflow(
        self,
        task_id: str,
        repository_url: str,
        user_instruction: str,
        workspace_path: str,
        base_branch: str,
        working_branch: str,
        max_retries: int,
        is_resumption: bool = False,
        initial_graph_state: Optional[GraphState] = None,
    ) -> None:
        """Background worker that runs the LangGraph state machine and broadcasts progress."""
        session_factory = get_session_factory()
        git_manager = GitWorkspaceManager(task_id=task_id, workspace_path=Path(workspace_path))

        try:
            if not is_resumption:
                # 1. Initialize Git Workspace
                await global_event_bus.publish(
                    task_id,
                    TaskEvent(
                        task_id=task_id,
                        event_type="workspace_init",
                        phase=WorkflowPhase.INITIALIZED,
                        message=f"Initializing workspace for {repository_url}...",
                    ),
                )

                try:
                    git_manager.initialize_workspace(
                        repository_url=repository_url,
                        base_branch=base_branch,
                        working_branch=working_branch,
                    )
                except Exception as clone_err:
                    logger.error(
                        f"Failed to initialize repository '{repository_url}': {clone_err}",
                        exc_info=True,
                    )
                    raise
            else:
                # Resumed workflow event
                await global_event_bus.publish(
                    task_id,
                    TaskEvent(
                        task_id=task_id,
                        event_type="workflow_resumed",
                        phase=WorkflowPhase.CODING,
                        message=f"Resuming workflow for task {task_id}...",
                    ),
                )

            # 2. Update DB to RUNNING and build Graph with DB repository
            async with session_factory() as session:
                repo = TaskRepository(session)
                current_phase = WorkflowPhase.CODING if is_resumption else WorkflowPhase.REPOSITORY_ANALYSIS
                await repo.update_task_phase(
                    task_id=task_id,
                    phase=current_phase,
                    status=TaskStatus.RUNNING,
                )

                tool_registry = create_default_tool_registry()
                knowledge_svc = await self._acquire_workflow_knowledge_service()
                from app.graph.builder import build_agent_graph
                app = build_agent_graph(
                    llm_client=self.llm_client,
                    tool_registry=tool_registry,
                    repository=repo,
                    settings=self.settings,
                    knowledge_service=knowledge_svc,
                    allow_ephemeral_knowledge=False,
                )

                if initial_graph_state:
                    initial_state: GraphState = initial_graph_state
                else:
                    initial_state: GraphState = {
                        "task_id": task_id,
                        "repository_url": repository_url,
                        "base_branch": base_branch,
                        "working_branch": working_branch,
                        "workspace_path": workspace_path,
                        "user_instruction": user_instruction,
                        "max_retries": max_retries,
                        "retry_count": 0,
                    }

                final_state = await app.ainvoke(initial_state)

                # 3. Evaluate Workflow Result & Status
                plan_obj = None
                if final_state.get("plan"):
                    plan_obj = AgentPlan.model_validate(final_state["plan"])

                modified_files = final_state.get("modified_files", [])
                test_results = final_state.get("test_results", [])
                latest_test_passed = final_state.get("latest_test_passed", False)
                commit_sha = final_state.get("commit_sha")
                pull_request_url = final_state.get("pull_request_url")
                pending_approval = final_state.get("pending_approval")

                if pending_approval:
                    task_status = TaskStatus.PAUSED_FOR_APPROVAL
                    task_phase = WorkflowPhase.CODING
                    error_msg = f"Action '{pending_approval.get('tool_name')}' requires human approval."
                elif not latest_test_passed and test_results:
                    task_status = TaskStatus.FAILED
                    task_phase = WorkflowPhase.FINISHED
                    error_msg = "Automated tests failed after max retries."
                elif not commit_sha and not modified_files:
                    task_status = TaskStatus.FAILED
                    task_phase = WorkflowPhase.FINISHED
                    error_msg = "No code modifications were implemented."
                else:
                    task_status = TaskStatus.COMPLETED
                    task_phase = WorkflowPhase.FINISHED
                    error_msg = None

                if task_status == TaskStatus.PAUSED_FOR_APPROVAL:
                    knowledge_enabled = bool(getattr(self.settings, "knowledge_enabled", True))
                    pause_snapshot_id = final_state.get("knowledge_snapshot_id")
                    if knowledge_enabled:
                        if not isinstance(pause_snapshot_id, str) or not pause_snapshot_id.strip():
                            raise ValueError(
                                "Cannot transition task to PAUSED_FOR_APPROVAL without a valid "
                                "non-empty 'knowledge_snapshot_id' while knowledge_enabled=True"
                            )
                        await repo.pause_task_for_approval(
                            task_id=task_id,
                            step_id=f"step_{uuid.uuid4().hex[:12]}",
                            node_name="coding",
                            phase=task_phase,
                            plan=plan_obj,
                            retry_count=final_state.get("retry_count", 0),
                            commit_sha=commit_sha,
                            pull_request_url=pull_request_url,
                            modified_files=modified_files,
                            test_results=test_results,
                            error_message=error_msg,
                            state_snapshot={"knowledge_snapshot_id": pause_snapshot_id.strip()},
                        )
                    else:
                        # Explicit lightweight behavior when knowledge is disabled: no snapshot required or invented.
                        await repo.update_task_phase(
                            task_id=task_id,
                            phase=task_phase,
                            status=task_status,
                            plan=plan_obj,
                            retry_count=final_state.get("retry_count", 0),
                            commit_sha=commit_sha,
                            pull_request_url=pull_request_url,
                            modified_files=modified_files,
                            test_results=test_results,
                            error_message=error_msg,
                        )
                else:
                    await repo.update_task_phase(
                        task_id=task_id,
                        phase=task_phase,
                        status=task_status,
                        plan=plan_obj,
                        retry_count=final_state.get("retry_count", 0),
                        commit_sha=commit_sha,
                        pull_request_url=pull_request_url,
                        modified_files=modified_files,
                        test_results=test_results,
                        error_message=error_msg,
                    )

            if task_status == TaskStatus.COMPLETED:
                await global_event_bus.publish(
                    task_id,
                    TaskEvent(
                        task_id=task_id,
                        event_type="task_completed",
                        phase=WorkflowPhase.FINISHED,
                        message="Task completed successfully!",
                        data={
                            "commit_sha": commit_sha,
                            "pull_request_url": pull_request_url,
                            "modified_files": modified_files,
                        },
                    ),
                )
            elif task_status == TaskStatus.FAILED:
                await global_event_bus.publish(
                    task_id,
                    TaskEvent(
                        task_id=task_id,
                        event_type="task_failed",
                        phase=WorkflowPhase.FINISHED,
                        message=f"Task execution failed: {error_msg}",
                        data={"error_message": error_msg},
                    ),
                )

        except Exception as e:
            logger.error(f"Task {task_id} workflow execution failed: {e}", exc_info=True)
            async with session_factory() as session:
                repo = TaskRepository(session)
                await repo.update_task_phase(
                    task_id=task_id,
                    phase=WorkflowPhase.FINISHED,
                    status=TaskStatus.FAILED,
                    error_message=str(e),
                )
            await global_event_bus.publish(
                task_id,
                TaskEvent(
                    task_id=task_id,
                    event_type="task_failed",
                    phase=WorkflowPhase.FINISHED,
                    message=f"Task failed: {str(e)}",
                ),
            )
        finally:
            self._active_tasks.pop(task_id, None)

    async def get_task_summary(
        self,
        task_id: str,
        session: AsyncSession,
        *,
        owner_id: str,
        is_admin: bool = False,
    ) -> Optional[TaskResponse]:
        """Fetch summary model for a task scoped by owner_id."""
        repo = TaskRepository(session)
        task = await repo.get_task_for_owner(task_id, owner_id, is_admin=is_admin)
        if not task:
            return None

        plan = AgentPlan.model_validate_json(task.plan_json) if task.plan_json else None
        return TaskResponse(
            id=task.id,
            owner_id=task.owner_id,
            repository_url=task.repository_url,
            user_instruction=task.user_instruction,
            status=TaskStatus(task.status),
            current_phase=WorkflowPhase(task.current_phase),
            base_branch=task.base_branch,
            working_branch=task.working_branch,
            commit_sha=task.commit_sha,
            pull_request_url=task.pull_request_url,
            plan=plan,
            retry_count=task.retry_count,
            created_at=task.created_at,
            updated_at=task.updated_at,
            error_message=task.error_message,
        )

    async def get_task_detail(
        self,
        task_id: str,
        session: AsyncSession,
        *,
        owner_id: str,
        is_admin: bool = False,
    ) -> Optional[TaskDetailResponse]:
        """Fetch comprehensive details for a task scoped by owner_id."""
        repo = TaskRepository(session)
        task = await repo.get_task_for_owner(
            task_id,
            owner_id,
            include_relations=True,
            is_admin=is_admin,
        )
        if not task:
            return None

        plan = AgentPlan.model_validate_json(task.plan_json) if task.plan_json else None
        tool_records = [
            ToolExecutionRecord(
                call_id=tc.id,
                tool_name=tc.tool_name,
                input_args=json.loads(tc.input_parameters) if tc.input_parameters else {},
                output=tc.output_result,
                error=tc.error,
                exit_code=tc.exit_code,
                execution_time_ms=tc.execution_time_ms,
                requires_approval=tc.requires_approval,
                approval_status=ApprovalStatus(tc.approval_status),
                timestamp=tc.created_at,
            )
            for tc in task.tool_calls
        ]

        modified_files = json.loads(task.modified_files_json) if task.modified_files_json else []
        raw_tests = json.loads(task.test_results_json) if task.test_results_json else []
        test_summaries = []
        for t in raw_tests:
            if isinstance(t, dict):
                test_summaries.append(TestExecutionSummary.model_validate(t))
            elif isinstance(t, TestExecutionSummary):
                test_summaries.append(t)

        pending_approvals = [
            PendingApproval(
                approval_id=a.id,
                action_type=a.action_type,
                tool_name=a.tool_name,
                action_payload=json.loads(a.action_payload) if a.action_payload else {},
                status=ApprovalStatus(a.status),
                reviewer_feedback=a.reviewer_feedback,
                created_at=a.requested_at,
            )
            for a in task.approval_requests
            if a.status == "pending"
        ]

        return TaskDetailResponse(
            id=task.id,
            owner_id=task.owner_id,
            repository_url=task.repository_url,
            user_instruction=task.user_instruction,
            status=TaskStatus(task.status),
            current_phase=WorkflowPhase(task.current_phase),
            base_branch=task.base_branch,
            working_branch=task.working_branch,
            commit_sha=task.commit_sha,
            pull_request_url=task.pull_request_url,
            plan=plan,
            retry_count=task.retry_count,
            created_at=task.created_at,
            updated_at=task.updated_at,
            error_message=task.error_message,
            tool_history=tool_records,
            modified_files=modified_files,
            test_results=test_summaries,
            pending_approval=pending_approvals[0] if pending_approvals else None,
        )

    async def get_task_diff(
        self,
        task_id: str,
        session: AsyncSession,
        *,
        owner_id: str,
        is_admin: bool = False,
    ) -> Optional[str]:
        """Fetch active unified git diff against base branch for an owned task, else None."""
        repo = TaskRepository(session)
        task = await repo.get_task_for_owner(task_id, owner_id, is_admin=is_admin)
        if not task:
            return None

        git_manager = GitWorkspaceManager(task_id=task_id, workspace_path=Path(task.workspace_path))
        try:
            return git_manager.get_diff(against_branch=task.base_branch)
        except Exception:
            return ""

    async def resolve_approval(
        self,
        task_id: str,
        approval_id: str,
        approved: bool,
        feedback: Optional[str],
        session: AsyncSession,
        *,
        owner_id: Optional[str] = None,
        is_admin: bool = False,
    ) -> bool:
        """Resolve a human-in-the-loop approval checkpoint and resume workflow."""
        if owner_id is not None:
            validated_owner_id: Optional[str] = validate_owner_id(owner_id, allow_legacy=False)
        elif is_admin:
            validated_owner_id = None
        else:
            raise ValueError("owner_id is required unless is_admin=True")

        # 1. Prevent duplicate concurrent executions and concurrent approval resolution
        with self._runtime_guard:
            if self._shutting_down:
                raise ServiceShuttingDownError("TaskManagerService is shutting down")
            if task_id in self._approval_in_progress:
                logger.warning(f"Task '{task_id}' approval resolution is already in progress.")
                return False
            active_bg = self._active_tasks.get(task_id)
            if active_bg and not active_bg.done():
                logger.warning(f"Task '{task_id}' already has an active execution in progress.")
                return False
            self._approval_in_progress.add(task_id)

        try:
            repo = TaskRepository(session)
            if validated_owner_id is not None:
                task = await repo.get_task_for_owner(
                    task_id,
                    validated_owner_id,
                    include_relations=True,
                    is_admin=is_admin,
                )
            else:
                task = await repo.get_task(task_id, include_relations=True)
            if not task:
                logger.warning(f"Task '{task_id}' not found for approval resolution.")
                return False

            if task.status != TaskStatus.PAUSED_FOR_APPROVAL.value:
                logger.warning(
                    f"Task '{task_id}' is in status '{task.status}', cannot resolve approval unless '{TaskStatus.PAUSED_FOR_APPROVAL.value}'."
                )
                return False

            # Restore and validate approval snapshot BEFORE mutating approval state or spawning resume
            require_snapshot = bool(getattr(self.settings, "knowledge_enabled", True))
            restored_snapshot_id = _restore_approval_knowledge_snapshot(
                task.steps or [],
                require_snapshot=require_snapshot,
            )

            # 2. Resolve the approval request record in the database
            approval = await repo.resolve_approval_request(
                approval_id=approval_id,
                approved=approved,
                reviewer_feedback=feedback,
            )
            if not approval:
                logger.warning(f"Approval request '{approval_id}' not found for task '{task_id}'.")
                return False

            # 3. Publish approval_resolved event
            await global_event_bus.publish(
                task_id,
                TaskEvent(
                    task_id=task_id,
                    event_type="approval_resolved",
                    phase=WorkflowPhase.CODING,
                    message=f"Human approval resolved: {'APPROVED' if approved else 'REJECTED'}",
                    data={"approval_id": approval_id, "approved": approved, "feedback": feedback},
                ),
            )

            # 4. Reconstruct tool history & modified files from DB
            tool_history: List[Dict[str, Any]] = []
            for tc in task.tool_calls or []:
                tool_history.append({
                    "tool_name": tc.tool_name,
                    "call_id": tc.id,
                    "success": (tc.error is None or tc.error == ""),
                    "output": tc.output_result,
                    "error": tc.error,
                    "requires_approval": tc.requires_approval,
                    "approval_status": tc.approval_status,
                    "execution_time_ms": tc.execution_time_ms,
                })

            modified_files_list = json.loads(task.modified_files_json) if task.modified_files_json else []
            modified_files_set = set(modified_files_list)
            plan_dict = json.loads(task.plan_json) if task.plan_json else None
            test_results = json.loads(task.test_results_json) if task.test_results_json else []

            workspace_path = Path(task.workspace_path)
            git_manager = GitWorkspaceManager(task_id=task_id, workspace_path=workspace_path)
            sandbox = get_sandbox(workspace_path=workspace_path)
            tool_registry = create_default_tool_registry()
            tool_context = ToolExecutionContext(
                task_id=task_id,
                workspace_path=workspace_path,
                git_manager=git_manager,
                sandbox=sandbox,
                settings=self.settings,
                repository=repo,
            )

            # 5. Handle action execution (if approved) or rejection note (if rejected)
            raw_payload = {}
            if approval.action_payload:
                try:
                    raw_payload = json.loads(approval.action_payload) if isinstance(approval.action_payload, str) else approval.action_payload
                except Exception:
                    raw_payload = {}

            if approved:
                # Execute the approved dangerous tool with server-verified approval_id
                logger.info(f"Executing approved tool '{approval.tool_name}' for task '{task_id}'")
                tool_res = await tool_registry.dispatch(
                    tool_name=approval.tool_name,
                    arguments=raw_payload,
                    context=tool_context,
                    approved_approval_id=approval_id,
                )
                tool_history.append(tool_res.model_dump())

                if approval.tool_name in ("create_file", "modify_file", "delete_file"):
                    target_f = raw_payload.get("file_path")
                    if target_f:
                        modified_files_set.add(target_f)

                await global_event_bus.publish(
                    task_id,
                    TaskEvent(
                        task_id=task_id,
                        event_type="tool_execution",
                        phase=WorkflowPhase.CODING,
                        message=f"Executed approved {approval.tool_name} (success={tool_res.success})",
                        data={
                            "tool_name": approval.tool_name,
                            "success": tool_res.success,
                            "requires_approval": False,
                            "execution_time_ms": tool_res.execution_time_ms,
                        },
                    ),
                )
            else:
                # Rejection handling
                reject_msg = f"Action rejected by reviewer: {feedback or 'No feedback provided'}"
                tool_history.append({
                    "tool_name": approval.tool_name,
                    "call_id": f"rejected_{approval_id}",
                    "success": False,
                    "output": None,
                    "error": reject_msg,
                    "requires_approval": False,
                    "approval_status": "rejected",
                    "execution_time_ms": 0.0,
                })
                await global_event_bus.publish(
                    task_id,
                    TaskEvent(
                        task_id=task_id,
                        event_type="tool_execution",
                        phase=WorkflowPhase.CODING,
                        message=f"Tool execution rejected: {approval.tool_name}",
                        data={
                            "tool_name": approval.tool_name,
                            "success": False,
                            "error": reject_msg,
                        },
                    ),
                )

            # Inspect git status for modified files
            try:
                status = git_manager.get_status()
                for f in status.get("modified", []) + status.get("untracked", []):
                    modified_files_set.add(f)
            except Exception:
                pass

            # 6. Build initial state for resumed workflow
            initial_graph_state: GraphState = {
                "task_id": task.id,
                "repository_url": task.repository_url,
                "base_branch": task.base_branch,
                "working_branch": task.working_branch,
                "workspace_path": task.workspace_path,
                "user_instruction": task.user_instruction,
                "current_phase": WorkflowPhase.CODING.value,
                "plan": plan_dict,
                "tool_history": tool_history,
                "modified_files": sorted(list(modified_files_set)),
                "test_results": test_results,
                "max_retries": task.max_retries,
                "retry_count": task.retry_count,
                "pending_approval": None,
                "knowledge_snapshot_id": restored_snapshot_id,
            }

            # 7. Launch resumed workflow in the background under the same guard as shutdown
            with self._runtime_guard:
                if self._shutting_down:
                    raise ServiceShuttingDownError("TaskManagerService is shutting down")
                bg_task = asyncio.create_task(
                    self._execute_workflow(
                        task_id=task.id,
                        repository_url=task.repository_url,
                        user_instruction=task.user_instruction,
                        workspace_path=task.workspace_path,
                        base_branch=task.base_branch,
                        working_branch=task.working_branch,
                        max_retries=task.max_retries,
                        is_resumption=True,
                        initial_graph_state=initial_graph_state,
                    )
                )
                self._active_tasks[task_id] = bg_task
            return True
        finally:
            with self._runtime_guard:
                self._approval_in_progress.discard(task_id)

    async def cancel_task(
        self,
        task_id: str,
        session: AsyncSession,
        *,
        owner_id: Optional[str] = None,
        is_admin: bool = False,
    ) -> bool:
        """Cancel an active task."""
        if owner_id is not None:
            validated_owner_id: Optional[str] = validate_owner_id(owner_id, allow_legacy=False)
        elif is_admin:
            validated_owner_id = None
        else:
            raise ValueError("owner_id is required unless is_admin=True")

        repo = TaskRepository(session)
        if validated_owner_id is not None:
            task = await repo.get_task_for_owner(task_id, validated_owner_id, is_admin=is_admin)
        else:
            task = await repo.get_task(task_id)
        if not task:
            return False

        bg_task = self._active_tasks.get(task_id)
        if bg_task and not bg_task.done():
            bg_task.cancel()

        await repo.update_task_phase(
            task_id=task_id,
            phase=WorkflowPhase.FINISHED,
            status=TaskStatus.CANCELLED,
        )
        return True
