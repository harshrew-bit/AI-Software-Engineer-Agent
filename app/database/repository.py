"""Database repository pattern for tasks, steps, tool calls, and approvals."""

import asyncio
import hashlib
import hmac
import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from sqlalchemy import desc, func, select, update
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.database.session import LEGACY_TASK_OWNER_ID
from app.models.db_models import (
    ApprovalRequestModel,
    StepModel,
    TaskModel,
    ToolCallModel,
)
from app.models.enums import ApprovalStatus, TaskStatus, WorkflowPhase
from app.models.state import AgentPlan, ToolExecutionRecord


def utc_now() -> datetime:
    """Return timezone-aware current UTC datetime."""
    return datetime.now(timezone.utc)


def canonical_payload_hash(payload: Dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 hex digest of a canonical JSON tool payload."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _encode_step_snapshot(state_snapshot: Optional[Dict[str, Any]]) -> Optional[str]:
    """Validate that a step snapshot is a dict (or None) and encode it once as JSON text."""
    if state_snapshot is None:
        return None
    if not isinstance(state_snapshot, dict):
        raise TypeError(
            f"StepModel state_snapshot must be a dict or None, got {type(state_snapshot).__name__}"
        )
    return json.dumps(state_snapshot)


def _is_retryable_step_allocation_error(exc: Exception) -> bool:
    """Return True for transient concurrency collisions on SQLite (task_id, step_index) allocation."""
    msg = str(exc).lower()
    if isinstance(exc, OperationalError):
        return "locked" in msg or "busy" in msg
    if isinstance(exc, IntegrityError):
        return (
            "uq_task_steps_task_step_index" in msg
            or "task_steps.task_id, task_steps.step_index" in msg
        )
    return False


def validate_owner_id(owner_id: object, *, allow_legacy: bool = False) -> str:
    """Validate and normalize a task owner identifier."""
    if not isinstance(owner_id, str):
        raise ValueError("owner_id must be a non-empty string")
    cleaned = owner_id.strip()
    if not cleaned:
        raise ValueError("owner_id must be a non-empty string")
    if len(cleaned) > 128:
        raise ValueError("owner_id must be at most 128 characters")
    if not allow_legacy and cleaned == LEGACY_TASK_OWNER_ID:
        raise ValueError(f"owner_id cannot be reserved value '{LEGACY_TASK_OWNER_ID}'")
    return cleaned


class TaskRepository:
    """Async repository for managing Task entities."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def create_task(
        self,
        task_id: str,
        repository_url: str,
        user_instruction: str,
        workspace_path: str,
        owner_id: str,
        base_branch: str = "main",
        working_branch: str = "agent-fix",
        max_retries: int = 5,
    ) -> TaskModel:
        """Insert a new task into the database."""
        validated_owner_id = validate_owner_id(owner_id, allow_legacy=False)
        task = TaskModel(
            id=task_id,
            owner_id=validated_owner_id,
            repository_url=repository_url,
            user_instruction=user_instruction,
            workspace_path=workspace_path,
            base_branch=base_branch,
            working_branch=working_branch,
            status=TaskStatus.PENDING.value,
            current_phase=WorkflowPhase.INITIALIZED.value,
            max_retries=max_retries,
        )
        self.session.add(task)
        await self.session.commit()
        await self.session.refresh(task)
        return task

    async def get_task(
        self,
        task_id: str,
        include_relations: bool = False,
        *,
        populate_existing: bool = False,
    ) -> Optional[TaskModel]:
        """Fetch a task by ID."""
        stmt = select(TaskModel).where(TaskModel.id == task_id)
        if populate_existing:
            stmt = stmt.execution_options(populate_existing=True)
        if include_relations:
            stmt = stmt.options(
                selectinload(TaskModel.steps),
                selectinload(TaskModel.tool_calls),
                selectinload(TaskModel.approval_requests),
            )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_task_for_owner(
        self,
        task_id: str,
        owner_id: str,
        include_relations: bool = False,
        *,
        populate_existing: bool = False,
        is_admin: bool = False,
    ) -> Optional[TaskModel]:
        """Fetch a task by ID enforced against the caller's owner_id (unless admin)."""
        validated_owner_id = validate_owner_id(owner_id, allow_legacy=False)
        if is_admin:
            return await self.get_task(
                task_id,
                include_relations=include_relations,
                populate_existing=populate_existing,
            )
        stmt = select(TaskModel).where(
            TaskModel.id == task_id,
            TaskModel.owner_id == validated_owner_id,
        )
        if populate_existing:
            stmt = stmt.execution_options(populate_existing=True)
        if include_relations:
            stmt = stmt.options(
                selectinload(TaskModel.steps),
                selectinload(TaskModel.tool_calls),
                selectinload(TaskModel.approval_requests),
            )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def list_tasks(
        self,
        limit: int = 50,
        offset: int = 0,
        *,
        owner_id: Optional[str] = None,
        is_admin: bool = False,
    ) -> List[TaskModel]:
        """List tasks ordered by creation date descending, scoped to owner_id unless admin."""
        stmt = select(TaskModel)
        if not is_admin:
            validated_owner_id = validate_owner_id(owner_id, allow_legacy=False)
            stmt = stmt.where(TaskModel.owner_id == validated_owner_id)
        elif owner_id is not None:
            validated_owner_id = validate_owner_id(owner_id, allow_legacy=False)
            stmt = stmt.where(TaskModel.owner_id == validated_owner_id)
        stmt = stmt.order_by(desc(TaskModel.created_at)).limit(limit).offset(offset)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def list_active_tasks(self) -> List[TaskModel]:
        """Fetch all tasks currently in PENDING or RUNNING status."""
        stmt = select(TaskModel).where(
            TaskModel.status.in_([
                TaskStatus.PENDING.value,
                TaskStatus.RUNNING.value,
            ])
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    @staticmethod
    def _build_task_phase_values(
        *,
        phase: WorkflowPhase,
        status: Optional[TaskStatus] = None,
        plan: Optional[AgentPlan] = None,
        retry_count: Optional[int] = None,
        commit_sha: Optional[str] = None,
        pull_request_url: Optional[str] = None,
        modified_files: Optional[List[str]] = None,
        test_results: Optional[List[Dict[str, Any]]] = None,
        error_message: Optional[str] = None,
        resumable_state: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Build column update dict for task phase/status transitions."""
        values: Dict[str, Any] = {
            "current_phase": phase.value,
            "updated_at": utc_now(),
        }
        if status:
            values["status"] = status.value
            if status != TaskStatus.PAUSED_FOR_APPROVAL and resumable_state is None:
                values["resumable_state_json"] = None
        if plan:
            values["plan_json"] = plan.model_dump_json()
        if retry_count is not None:
            values["retry_count"] = retry_count
        if commit_sha:
            values["commit_sha"] = commit_sha
        if pull_request_url is not None:
            values["pull_request_url"] = pull_request_url
        if modified_files is not None:
            values["modified_files_json"] = json.dumps(modified_files)
        if test_results is not None:
            values["test_results_json"] = json.dumps(test_results)
        if error_message:
            values["error_message"] = error_message
        if resumable_state is not None:
            values["resumable_state_json"] = json.dumps(resumable_state)
        return values

    async def update_task_phase(
        self,
        task_id: str,
        phase: WorkflowPhase,
        status: Optional[TaskStatus] = None,
        plan: Optional[AgentPlan] = None,
        retry_count: Optional[int] = None,
        commit_sha: Optional[str] = None,
        pull_request_url: Optional[str] = None,
        modified_files: Optional[List[str]] = None,
        test_results: Optional[List[Dict[str, Any]]] = None,
        error_message: Optional[str] = None,
        resumable_state: Optional[Dict[str, Any]] = None,
        *,
        commit: bool = True,
        expected_statuses: Optional[Sequence[TaskStatus]] = None,
    ) -> Optional[TaskModel]:
        """Update task phase, status, or deliverables, optionally guarded by expected_statuses."""
        values = self._build_task_phase_values(
            phase=phase,
            status=status,
            plan=plan,
            retry_count=retry_count,
            commit_sha=commit_sha,
            pull_request_url=pull_request_url,
            modified_files=modified_files,
            test_results=test_results,
            error_message=error_message,
            resumable_state=resumable_state,
        )

        if expected_statuses is not None:
            allowed = [s.value for s in expected_statuses]
            if not allowed:
                return None
            upd = await self.session.execute(
                update(TaskModel)
                .where(
                    TaskModel.id == task_id,
                    TaskModel.status.in_(allowed),
                )
                .values(**values)
                .execution_options(synchronize_session=False)
            )
            if (upd.rowcount or 0) == 0:
                if commit:
                    await self.session.rollback()
                return None
            if commit:
                await self.session.commit()
            else:
                await self.session.flush()
            return await self.get_task(task_id, populate_existing=True)

        task = await self.get_task(task_id)
        if not task:
            return None

        for field_name, field_val in values.items():
            setattr(task, field_name, field_val)

        if commit:
            await self.session.commit()
            await self.session.refresh(task)
        else:
            await self.session.flush()
        return task

    async def record_tool_call(
        self,
        task_id: str,
        call_id: str,
        tool_name: str,
        input_args: Dict[str, Any],
        output: Optional[str] = None,
        error: Optional[str] = None,
        exit_code: Optional[int] = None,
        execution_time_ms: float = 0.0,
        requires_approval: bool = False,
        approval_status: ApprovalStatus = ApprovalStatus.NOT_REQUIRED,
    ) -> ToolCallModel:
        """Insert a tool execution audit record."""
        tool_call = ToolCallModel(
            id=call_id,
            task_id=task_id,
            tool_name=tool_name,
            input_parameters=json.dumps(input_args),
            output_result=output,
            error=error,
            exit_code=exit_code,
            execution_time_ms=execution_time_ms,
            requires_approval=requires_approval,
            approval_status=approval_status.value,
        )
        self.session.add(tool_call)
        await self.session.commit()
        await self.session.refresh(tool_call)
        return tool_call

    async def record_step(
        self,
        step_id: str,
        task_id: str,
        node_name: str,
        phase: WorkflowPhase,
        step_index: int,
        state_snapshot: Optional[Dict[str, Any]] = None,
        *,
        commit: bool = True,
    ) -> StepModel:
        """Record workflow step transition."""
        encoded_snapshot = _encode_step_snapshot(state_snapshot)
        step = StepModel(
            id=step_id,
            task_id=task_id,
            node_name=node_name,
            phase=phase.value,
            step_index=step_index,
            state_snapshot=encoded_snapshot,
        )
        self.session.add(step)
        if commit:
            await self.session.commit()
            await self.session.refresh(step)
        else:
            await self.session.flush()
        return step

    async def _acquire_task_write_lock(self, task_id: str) -> None:
        """Touch parent TaskModel row to acquire a per-task write lock before MAX(step_index)."""
        upd = await self.session.execute(
            update(TaskModel)
            .where(TaskModel.id == task_id)
            .values(updated_at=utc_now())
            .execution_options(synchronize_session=False)
        )
        if (upd.rowcount or 0) == 0:
            raise ValueError(f"Task '{task_id}' not found")

    async def _allocate_next_step_index(self, task_id: str) -> int:
        """Return next sequential step_index within an active write-locked transaction."""
        stmt = select(func.coalesce(func.max(StepModel.step_index), -1) + 1).where(
            StepModel.task_id == task_id
        )
        return int((await self.session.execute(stmt)).scalar_one())

    async def record_next_step(
        self,
        step_id: str,
        task_id: str,
        node_name: str,
        phase: WorkflowPhase,
        state_snapshot: Optional[Dict[str, Any]] = None,
        *,
        commit: bool = True,
        _write_lock_held: bool = False,
        max_attempts: int = 8,
    ) -> StepModel:
        """Transactionally allocate the next step_index for task_id and persist StepModel."""
        encoded_snapshot = _encode_step_snapshot(state_snapshot)

        if not commit:
            if not _write_lock_held:
                await self._acquire_task_write_lock(task_id)
            next_index = await self._allocate_next_step_index(task_id)
            step = StepModel(
                id=step_id,
                task_id=task_id,
                node_name=node_name,
                phase=phase.value,
                step_index=next_index,
                state_snapshot=encoded_snapshot,
            )
            self.session.add(step)
            await self.session.flush()
            return step

        last_exc: Optional[Exception] = None
        for attempt in range(max_attempts):
            try:
                if not _write_lock_held:
                    await self._acquire_task_write_lock(task_id)
                next_index = await self._allocate_next_step_index(task_id)
                step = StepModel(
                    id=step_id,
                    task_id=task_id,
                    node_name=node_name,
                    phase=phase.value,
                    step_index=next_index,
                    state_snapshot=encoded_snapshot,
                )
                self.session.add(step)
                await self.session.commit()
                await self.session.refresh(step)
                return step
            except (IntegrityError, OperationalError) as exc:
                await self.session.rollback()
                if not _is_retryable_step_allocation_error(exc) or attempt + 1 >= max_attempts:
                    raise
                last_exc = exc
                await asyncio.sleep(0.005 * (attempt + 1))

        assert last_exc is not None
        raise last_exc

    async def pause_task_for_approval(
        self,
        task_id: str,
        *,
        step_id: str,
        node_name: str = "coding",
        phase: WorkflowPhase = WorkflowPhase.CODING,
        plan: Optional[AgentPlan] = None,
        retry_count: Optional[int] = None,
        commit_sha: Optional[str] = None,
        pull_request_url: Optional[str] = None,
        modified_files: Optional[List[str]] = None,
        test_results: Optional[List[Dict[str, Any]]] = None,
        error_message: Optional[str] = None,
        state_snapshot: Dict[str, Any],
        resumable_state: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Optional[TaskModel], Optional[StepModel]]:
        """Atomically transition task to PAUSED_FOR_APPROVAL and insert its step snapshot in one transaction."""
        if not isinstance(state_snapshot, dict):
            raise TypeError(
                f"pause_task_for_approval requires a dict state_snapshot, got {type(state_snapshot).__name__}"
            )
        snapshot_id = state_snapshot.get("knowledge_snapshot_id")
        if not isinstance(snapshot_id, str) or not snapshot_id.strip():
            raise ValueError(
                "pause_task_for_approval requires state_snapshot['knowledge_snapshot_id'] "
                "to be a non-empty string"
            )
        _encode_step_snapshot(state_snapshot)
        values = self._build_task_phase_values(
            phase=phase,
            status=TaskStatus.PAUSED_FOR_APPROVAL,
            plan=plan,
            retry_count=retry_count,
            commit_sha=commit_sha,
            pull_request_url=pull_request_url,
            modified_files=modified_files,
            test_results=test_results,
            error_message=error_message,
            resumable_state=resumable_state,
        )

        step: Optional[StepModel] = None
        try:
            upd = await self.session.execute(
                update(TaskModel)
                .where(
                    TaskModel.id == task_id,
                    TaskModel.status.in_([
                        TaskStatus.PENDING.value,
                        TaskStatus.RUNNING.value,
                    ]),
                )
                .values(**values)
                .execution_options(synchronize_session=False)
            )
            if (upd.rowcount or 0) == 0:
                await self.session.rollback()
                return None, None

            step = await self.record_next_step(
                step_id=step_id,
                task_id=task_id,
                node_name=node_name,
                phase=phase,
                state_snapshot=state_snapshot,
                commit=False,
                _write_lock_held=True,
            )

            await self.session.commit()
        except Exception:
            await self.session.rollback()
            raise

        task = await self.get_task(task_id, populate_existing=True)
        if step is not None:
            await self.session.refresh(step)
        return task, step

    @staticmethod
    def decode_step_snapshot(
        raw_snapshot: Optional[Union[str, Dict[str, Any]]],
    ) -> Optional[Dict[str, Any]]:
        """Parse persisted StepModel.state_snapshot into a Python dict."""
        if raw_snapshot is None:
            return None
        if isinstance(raw_snapshot, dict):
            return dict(raw_snapshot)
        if isinstance(raw_snapshot, str):
            parsed = json.loads(raw_snapshot)
            if not isinstance(parsed, dict):
                raise ValueError(
                    f"Decoded StepModel state_snapshot must be a dict, got {type(parsed).__name__}"
                )
            return parsed
        raise TypeError(
            f"Unsupported StepModel state_snapshot type: {type(raw_snapshot).__name__}"
        )

    @classmethod
    def extract_latest_step_snapshot(
        cls,
        steps: Sequence[StepModel],
        *,
        required_key: Optional[str] = "knowledge_snapshot_id",
    ) -> Optional[Dict[str, Any]]:
        """Deterministically sort StepModel rows and return the latest matching snapshot dict."""
        ordered = sorted(
            steps,
            key=lambda s: (s.step_index, s.started_at, s.id),
        )
        for step in reversed(ordered):
            if step.state_snapshot is None:
                continue
            decoded = cls.decode_step_snapshot(step.state_snapshot)
            if decoded is None:
                continue
            if required_key is None or decoded.get(required_key):
                return decoded
        return None

    async def get_latest_step_snapshot(
        self,
        task_id: str,
        *,
        required_key: Optional[str] = "knowledge_snapshot_id",
    ) -> Optional[Dict[str, Any]]:
        """Query task_steps for task_id in descending order and return latest matching snapshot dict."""
        stmt = (
            select(StepModel)
            .where(StepModel.task_id == task_id)
            .order_by(
                desc(StepModel.step_index),
                desc(StepModel.started_at),
                desc(StepModel.id),
            )
        )
        steps = list((await self.session.execute(stmt)).scalars().all())
        return self.extract_latest_step_snapshot(steps, required_key=required_key)

    async def create_approval_request(
        self,
        approval_id: str,
        task_id: str,
        action_type: str,
        tool_name: str,
        action_payload: Dict[str, Any],
    ) -> ApprovalRequestModel:
        """Create a pending human approval request with an immutable canonical payload hash."""
        payload_hash = canonical_payload_hash(action_payload)
        approval = ApprovalRequestModel(
            id=approval_id,
            task_id=task_id,
            action_type=action_type,
            tool_name=tool_name,
            action_payload=json.dumps(action_payload, sort_keys=True, separators=(",", ":"), default=str),
            payload_hash=payload_hash,
            status=ApprovalStatus.PENDING.value,
        )
        self.session.add(approval)
        await self.session.commit()
        await self.session.refresh(approval)
        return approval

    async def get_pending_approval_request(
        self,
        *,
        task_id: str,
        action_type: str,
        tool_name: str,
        payload_hash: str,
    ) -> Optional[ApprovalRequestModel]:
        """Return an existing PENDING approval request matching task, action, tool, and payload hash."""
        stmt = select(ApprovalRequestModel).where(
            ApprovalRequestModel.task_id == task_id,
            ApprovalRequestModel.action_type == action_type,
            ApprovalRequestModel.tool_name == tool_name,
            ApprovalRequestModel.payload_hash == payload_hash,
            ApprovalRequestModel.status == ApprovalStatus.PENDING.value,
        )
        return (await self.session.execute(stmt)).scalars().first()

    async def consume_approved_request(
        self,
        *,
        approval_id: str,
        task_id: str,
        tool_name: str,
        payload_hash: str,
    ) -> bool:
        """Atomically verify and consume a single-use APPROVED request bound to task, tool, and payload hash."""
        stmt = select(ApprovalRequestModel).where(
            ApprovalRequestModel.id == approval_id,
            ApprovalRequestModel.task_id == task_id,
            ApprovalRequestModel.tool_name == tool_name,
        )
        row = (await self.session.execute(stmt)).scalar_one_or_none()
        if row is None or row.status != ApprovalStatus.APPROVED.value:
            return False

        expected_hash = row.payload_hash
        if not expected_hash:
            return False

        if not hmac.compare_digest(expected_hash, payload_hash):
            return False

        upd = (
            update(ApprovalRequestModel)
            .where(
                ApprovalRequestModel.id == approval_id,
                ApprovalRequestModel.task_id == task_id,
                ApprovalRequestModel.tool_name == tool_name,
                ApprovalRequestModel.status == ApprovalStatus.APPROVED.value,
                ApprovalRequestModel.payload_hash == expected_hash,
            )
            .values(status=ApprovalStatus.CONSUMED.value)
        )
        res = await self.session.execute(upd)
        await self.session.commit()
        return res.rowcount == 1

    async def resolve_approval_request(
        self,
        approval_id: str,
        approved: bool,
        reviewer_feedback: Optional[str] = None,
        *,
        task_id: str,
    ) -> Optional[ApprovalRequestModel]:
        """Atomically mark a PENDING approval request scoped to task_id as approved or rejected."""
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("task_id must be a non-empty string")
        normalized_task_id = task_id.strip()
        target_status = (
            ApprovalStatus.APPROVED.value if approved else ApprovalStatus.REJECTED.value
        )
        upd = (
            update(ApprovalRequestModel)
            .where(
                ApprovalRequestModel.id == approval_id,
                ApprovalRequestModel.task_id == normalized_task_id,
                ApprovalRequestModel.status == ApprovalStatus.PENDING.value,
            )
            .values(
                status=target_status,
                reviewer_feedback=reviewer_feedback,
                resolved_at=utc_now(),
            )
        )
        res = await self.session.execute(upd)
        await self.session.commit()
        if (res.rowcount or 0) != 1:
            return None

        stmt = select(ApprovalRequestModel).where(
            ApprovalRequestModel.id == approval_id,
            ApprovalRequestModel.task_id == normalized_task_id,
        )
        return (await self.session.execute(stmt)).scalar_one_or_none()
