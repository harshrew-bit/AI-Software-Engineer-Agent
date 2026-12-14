"""Server-Sent Events streaming handler."""

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.auth import AuthenticatedPrincipal, require_auth
from app.database.repository import TaskRepository
from app.database.session import get_db_session
from app.services.event_bus import EventBusCapacityError, global_event_bus

sse_router = APIRouter()


@sse_router.get("/tasks/{task_id}/events")
async def stream_task_events(
    task_id: str,
    principal: AuthenticatedPrincipal = Depends(require_auth),
    session: AsyncSession = Depends(get_db_session),
):
    """Stream real-time task lifecycle and progress events using SSE for an owned task."""
    repo = TaskRepository(session)
    task = await repo.get_task_for_owner(
        task_id,
        principal.principal_id,
        is_admin=principal.is_admin,
    )
    if not task:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Task '{task_id}' not found.",
        )

    try:
        queue = global_event_bus.subscribe(task_id)
    except EventBusCapacityError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Event stream capacity exceeded. Please try again later.",
            headers={"Retry-After": "1"},
        ) from exc

    return StreamingResponse(
        global_event_bus.stream_from_queue(task_id, queue),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
