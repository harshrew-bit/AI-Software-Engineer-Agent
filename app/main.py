"""Main FastAPI Application Entrypoint."""

import logging
from contextlib import asynccontextmanager
from typing import Optional
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.auth import CredentialRateLimiter, auth_router
from app.api.routes import api_router, task_service
from app.api.sse import sse_router
from app.config import Settings, get_settings
from app.database.repository import TaskRepository
from app.database.session import dispose_db, get_session_factory, init_db
from app.models.enums import TaskStatus, WorkflowPhase
from app.services.task_service import TaskManagerService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown events."""
    import asyncio

    svc = getattr(app.state, "task_service", None) or task_service
    app_settings = getattr(app.state, "settings", None)
    if app_settings is not None and not getattr(app_settings, "auth_enabled", True):
        logger.warning(
            "SECURITY WARNING: API authentication is disabled (auth_enabled=False, app_env=%s). "
            "All requests will authenticate as non-admin 'dev-local'.",
            getattr(app_settings, "app_env", "unknown"),
        )
    current_loop = asyncio.get_running_loop()
    runtime_bound = False
    startup_completed = False
    try:
        await svc.startup_knowledge_runtime(initialize_service=False)
        runtime_bound = True

        logger.info("Initializing database schema...")
        await init_db()
        logger.info("Database initialized successfully.")

        # Recover any orphaned tasks left in RUNNING or PENDING status across server restarts
        try:
            session_factory = get_session_factory()
            async with session_factory() as session:
                repo = TaskRepository(session)
                active_tasks = await repo.list_active_tasks()
                for t in active_tasks:
                    logger.warning(
                        f"Recovering orphaned task '{t.id}' left in status '{t.status}'; marking as FAILED."
                    )
                    await repo.update_task_phase(
                        task_id=t.id,
                        phase=WorkflowPhase.FINISHED,
                        status=TaskStatus.FAILED,
                        error_message="Task interrupted due to server process shutdown or reload.",
                    )
        except Exception as recover_err:
            logger.warning(f"Error during orphaned task recovery: {recover_err}")

        startup_completed = True
        yield
    except BaseException as exc:
        if not startup_completed:
            rt = getattr(svc, "_runtime", None)
            should_cleanup = runtime_bound or (
                rt is not None
                and getattr(rt, "owner_loop", None) is current_loop
                and getattr(rt, "state", None) == "active"
            )
            if should_cleanup:
                try:
                    await svc.shutdown_knowledge_runtime()
                except BaseException as cleanup_exc:
                    logger.error(
                        f"Failed shutting down KnowledgeService runtime after startup error: {cleanup_exc}",
                        exc_info=True,
                    )
                    try:
                        exc.add_note(
                            f"Startup cleanup also failed: {cleanup_exc!r}"
                        )
                    except Exception:
                        pass
        raise
    finally:
        if startup_completed:
            logger.info("Shutting down AI Software Engineer Agent application.")
            pending_cancel: Optional[asyncio.CancelledError] = None
            shutdown_exc: Optional[BaseException] = None
            shutdown_task = asyncio.create_task(svc.shutdown(drain_workflows=True))
            try:
                while True:
                    try:
                        await asyncio.shield(shutdown_task)
                        break
                    except asyncio.CancelledError as cancel_exc:
                        if shutdown_task.cancelled():
                            raise
                        if pending_cancel is None:
                            pending_cancel = cancel_exc
                        if shutdown_task.done():
                            shutdown_task.result()
                            break
            except BaseException as exc:
                shutdown_exc = exc
                raise
            finally:
                dispose_task = asyncio.create_task(dispose_db())
                while True:
                    try:
                        await asyncio.shield(dispose_task)
                        break
                    except asyncio.CancelledError as cancel_exc:
                        if dispose_task.cancelled():
                            if pending_cancel is not None and shutdown_exc is None:
                                raise pending_cancel
                            raise
                        if pending_cancel is None:
                            pending_cancel = cancel_exc
                        if dispose_task.done():
                            dispose_task.result()
                            break
                if pending_cancel is not None and shutdown_exc is None:
                    raise pending_cancel


def create_app(
    task_manager: Optional[TaskManagerService] = None,
    settings: Optional[Settings] = None,
) -> FastAPI:
    """Application factory for FastAPI server."""
    if task_manager is not None and settings is not None:
        if settings != task_manager.settings:
            raise ValueError(
                "Conflicting 'settings' and 'task_manager.settings' passed to create_app(); "
                "configure TaskManagerService(settings=...) or omit 'settings'."
            )
        resolved_settings = settings
    elif task_manager is not None:
        resolved_settings = task_manager.settings
    elif settings is not None:
        resolved_settings = settings
    else:
        resolved_settings = get_settings()

    app_task_service = (
        task_manager
        if task_manager is not None
        else TaskManagerService(settings=resolved_settings)
    )

    app = FastAPI(
        title=resolved_settings.app_name,
        version="0.1.0",
        description="Autonomous AI Software Engineer Agent with Docker Sandbox, LangGraph, and Human-in-the-Loop Controls.",
        lifespan=lifespan,
    )
    app.state.task_service = app_task_service
    app.state.settings = resolved_settings
    app.state.auth_rate_limiter = CredentialRateLimiter()

    # CORS Middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_allowed_origins,
        allow_credentials=resolved_settings.cors_allow_credentials,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "Accept"],
    )

    # Mount Routes
    app.include_router(auth_router)
    app.include_router(api_router)
    app.include_router(sse_router, prefix="/api/v1")

    @app.get("/health", summary="Health check")
    async def health_check():
        return {
            "status": "healthy",
            "app_name": resolved_settings.app_name,
            "env": resolved_settings.app_env,
            "version": "0.1.0",
        }

    @app.get("/", summary="Root index")
    async def root():
        return {
            "message": f"Welcome to {resolved_settings.app_name}",
            "docs_url": "/docs",
            "health_url": "/health",
        }

    return app


app = create_app(task_manager=task_service)

if __name__ == "__main__":
    import uvicorn
    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        reload_dirs=settings.reload_dirs,
        reload_excludes=settings.reload_excludes,
    )
