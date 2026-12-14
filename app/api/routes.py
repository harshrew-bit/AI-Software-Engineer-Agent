"""FastAPI REST API Routes."""

import asyncio
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.auth import AuthenticatedPrincipal, require_auth
from app.database.repository import TaskRepository
from app.database.session import get_db_session
from app.models.enums import TaskStatus
from app.models.task import (
    ApprovalDecisionRequest,
    CreateTaskRequest,
    TaskDetailResponse,
    TaskResponse,
)
from app.repository.git_manager import (
    GitWorkspaceError,
    sanitize_repository_validation_error,
    validate_git_ref_name,
    validate_repository_target,
)
from app.sandbox.factory import SandboxUnavailableError
from app.services.task_service import ServiceShuttingDownError, TaskManagerService

api_router = APIRouter(prefix="/api/v1")
task_service = TaskManagerService()


def get_task_service(request: Request) -> TaskManagerService:
    """Resolve the app-scoped TaskManagerService, falling back to module default."""
    svc = getattr(request.app.state, "task_service", None)
    return svc if svc is not None else task_service


@api_router.post(
    "/tasks",
    response_model=TaskResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create and launch a software engineering task",
)
async def create_task(
    request: CreateTaskRequest,
    principal: AuthenticatedPrincipal = Depends(require_auth),
    session: AsyncSession = Depends(get_db_session),
    service: TaskManagerService = Depends(get_task_service),
):
    """Launch an autonomous engineering task on a GitHub repository."""
    try:
        await asyncio.to_thread(
            validate_repository_target,
            request.repository_url,
            service.settings,
        )
        validate_git_ref_name(request.base_branch, kind="base_branch")
        if request.working_branch is not None:
            validate_git_ref_name(request.working_branch, kind="working_branch")
    except ServiceShuttingDownError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Service is shutting down. Please try again later.",
            headers={"Retry-After": "5"},
        ) from exc
    except GitWorkspaceError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=sanitize_repository_validation_error(exc),
        ) from exc

    try:
        return await service.create_and_start_task(
            request,
            session,
            owner_id=principal.principal_id,
        )
    except ServiceShuttingDownError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Service is shutting down. Please try again later.",
            headers={"Retry-After": "5"},
        ) from exc
    except GitWorkspaceError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=sanitize_repository_validation_error(exc),
        ) from exc
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to start task due to an internal error.",
        )


@api_router.get(
    "/tasks",
    response_model=List[TaskResponse],
    summary="List tasks",
)
async def list_tasks(
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    principal: AuthenticatedPrincipal = Depends(require_auth),
    session: AsyncSession = Depends(get_db_session),
):
    """Retrieve list of tasks ordered by creation date."""
    repo = TaskRepository(session)
    tasks = await repo.list_tasks(
        limit=limit,
        offset=offset,
        owner_id=None if principal.is_admin else principal.principal_id,
        is_admin=principal.is_admin,
    )
    return [
        TaskResponse(
            id=t.id,
            owner_id=t.owner_id,
            repository_url=t.repository_url,
            user_instruction=t.user_instruction,
            status=TaskStatus(t.status),
            current_phase=t.current_phase,
            base_branch=t.base_branch,
            working_branch=t.working_branch,
            commit_sha=t.commit_sha,
            pull_request_url=t.pull_request_url,
            retry_count=t.retry_count,
            created_at=t.created_at,
            updated_at=t.updated_at,
            error_message=t.error_message,
        )
        for t in tasks
    ]


@api_router.get(
    "/tasks/{task_id}",
    response_model=TaskResponse,
    summary="Get task status",
)
async def get_task(
    task_id: str,
    principal: AuthenticatedPrincipal = Depends(require_auth),
    session: AsyncSession = Depends(get_db_session),
    service: TaskManagerService = Depends(get_task_service),
):
    """Get high-level summary and status of a task."""
    task = await service.get_task_summary(
        task_id,
        session,
        owner_id=principal.principal_id,
        is_admin=principal.is_admin,
    )
    if not task:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Task '{task_id}' not found.",
        )
    return task


@api_router.get(
    "/tasks/{task_id}/detail",
    response_model=TaskDetailResponse,
    summary="Get comprehensive task details",
)
async def get_task_detail(
    task_id: str,
    principal: AuthenticatedPrincipal = Depends(require_auth),
    session: AsyncSession = Depends(get_db_session),
    service: TaskManagerService = Depends(get_task_service),
):
    """Get full task history including tool calls and test outputs."""
    detail = await service.get_task_detail(
        task_id,
        session,
        owner_id=principal.principal_id,
        is_admin=principal.is_admin,
    )
    if not detail:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Task '{task_id}' not found.",
        )
    return detail


@api_router.get(
    "/tasks/{task_id}/diff",
    summary="Get active git diff",
)
async def get_task_diff(
    task_id: str,
    principal: AuthenticatedPrincipal = Depends(require_auth),
    session: AsyncSession = Depends(get_db_session),
    service: TaskManagerService = Depends(get_task_service),
):
    """Retrieve the unified git diff of all modifications made so far."""
    diff = await service.get_task_diff(
        task_id,
        session,
        owner_id=principal.principal_id,
        is_admin=principal.is_admin,
    )
    if diff is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Task '{task_id}' not found.",
        )
    return {"task_id": task_id, "diff": diff}


@api_router.post(
    "/tasks/{task_id}/approve",
    summary="Submit human approval decision",
)
async def approve_task_action(
    task_id: str,
    approval_id: str,
    decision: ApprovalDecisionRequest,
    principal: AuthenticatedPrincipal = Depends(require_auth),
    session: AsyncSession = Depends(get_db_session),
    service: TaskManagerService = Depends(get_task_service),
):
    """Approve or reject a paused dangerous action."""
    try:
        resolved = await service.resolve_approval(
            task_id=task_id,
            approval_id=approval_id,
            approved=decision.approved,
            feedback=decision.feedback,
            session=session,
            owner_id=principal.principal_id,
            is_admin=principal.is_admin,
        )
    except ServiceShuttingDownError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Service is shutting down. Please try again later.",
            headers={"Retry-After": "5"},
        ) from exc
    except SandboxUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Execution sandbox is currently unavailable. Please try again later.",
            headers={"Retry-After": "5"},
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Approval request cannot be resolved due to an invalid or conflicting state.",
        ) from exc
    if not resolved:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Approval request '{approval_id}' for task '{task_id}' not found.",
        )
    return {
        "task_id": task_id,
        "approval_id": approval_id,
        "status": "approved" if decision.approved else "rejected",
    }


@api_router.post(
    "/tasks/{task_id}/cancel",
    summary="Cancel active task",
)
async def cancel_task(
    task_id: str,
    principal: AuthenticatedPrincipal = Depends(require_auth),
    session: AsyncSession = Depends(get_db_session),
    service: TaskManagerService = Depends(get_task_service),
):
    """Cancel a running task."""
    cancelled = await service.cancel_task(
        task_id,
        session,
        owner_id=principal.principal_id,
        is_admin=principal.is_admin,
    )
    if not cancelled:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Task '{task_id}' not found.",
        )
    return {"task_id": task_id, "cancelled": True}
