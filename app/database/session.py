"""Database session management and schema initialization."""

import asyncio
import threading
from typing import AsyncGenerator, Optional
from urllib.parse import urlsplit
from sqlalchemy import Connection, event, text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.config import get_settings
from app.models.db_models import Base

_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None
_db_lock = threading.RLock()
_disposing = False
_active_disposals = 0
_dispose_task: asyncio.Task[None] | None = None
_dispose_loop: asyncio.AbstractEventLoop | None = None

DEFAULT_SQLITE_BUSY_TIMEOUT_MS = 5000

# Reserved owner_id applied only when backfilling pre-migration task rows in SQLite.
LEGACY_TASK_OWNER_ID = "legacy"


class TaskDatabaseMigrationError(RuntimeError):
    """Raised when migrating an existing task database fails without modifying history."""


def _ensure_task_steps_unique_index(sync_conn: Connection) -> None:
    """Idempotently add non-partial UNIQUE(task_id, step_index) on existing SQLite task_steps tables."""
    if sync_conn.dialect.name != "sqlite":
        return

    index_rows = sync_conn.execute(text("PRAGMA index_list('task_steps')")).mappings().all()
    for idx in index_rows:
        if int(idx.get("unique") or 0) != 1:
            continue
        if int(idx.get("partial") or 0) != 0:
            continue
        idx_name = str(idx["name"]).replace('"', '""')
        info_rows = sync_conn.execute(text(f'PRAGMA index_info("{idx_name}")')).mappings().all()
        cols = [str(col["name"]) for col in sorted(info_rows, key=lambda r: int(r["seqno"]))]
        if cols == ["task_id", "step_index"]:
            return

    if any(str(idx["name"]) == "uq_task_steps_task_step_index" for idx in index_rows):
        raise TaskDatabaseMigrationError(
            "Existing index 'uq_task_steps_task_step_index' on task_steps does not enforce "
            "full non-partial uniqueness on (task_id, step_index)"
        )

    dup_rows = (
        sync_conn.execute(
            text(
                "SELECT task_id, step_index, COUNT(*) AS dup_count "
                "FROM task_steps "
                "GROUP BY task_id, step_index "
                "HAVING COUNT(*) > 1 "
                "ORDER BY task_id, step_index"
            )
        )
        .mappings()
        .all()
    )
    if dup_rows:
        details = ", ".join(
            f"(task_id={row['task_id']!r}, step_index={row['step_index']}, count={row['dup_count']})"
            for row in dup_rows
        )
        raise TaskDatabaseMigrationError(
            "Cannot add unique index on task_steps(task_id, step_index); "
            f"existing duplicate rows detected (preserving task history): {details}"
        )

    sync_conn.execute(
        text(
            "CREATE UNIQUE INDEX IF NOT EXISTS uq_task_steps_task_step_index "
            "ON task_steps (task_id, step_index)"
        )
    )


def _is_sqlite_url(database_url: str) -> bool:
    return database_url.lower().startswith("sqlite")


def _is_in_memory_sqlite_url(database_url: str) -> bool:
    lowered = database_url.lower()
    if ":memory:" in lowered:
        return True
    parsed = urlsplit(database_url)
    return "mode=memory" in parsed.query.lower()


def _configure_sqlite_engine(engine: AsyncEngine, database_url: str) -> None:
    """Attach per-connection SQLite pragmas (foreign_keys, busy_timeout, synchronous)."""
    if not _is_sqlite_url(database_url):
        return
    in_memory = _is_in_memory_sqlite_url(database_url)

    @event.listens_for(engine.sync_engine, "connect")
    def _on_sqlite_connect(dbapi_conn, _connection_record) -> None:
        cursor = dbapi_conn.cursor()
        try:
            cursor.execute("PRAGMA foreign_keys = ON")
            cursor.execute(f"PRAGMA busy_timeout = {DEFAULT_SQLITE_BUSY_TIMEOUT_MS}")
            if not in_memory:
                cursor.execute("PRAGMA synchronous = NORMAL")
        finally:
            cursor.close()


def get_engine() -> AsyncEngine:
    """Retrieve or create the Async SQLAlchemy engine (thread-safe)."""
    global _engine
    with _db_lock:
        if _disposing:
            raise RuntimeError("Database engine disposal is in progress")
        if _engine is None:
            settings = get_settings()
            engine_kwargs = {
                "echo": settings.db_echo,
                "future": True,
            }
            if _is_sqlite_url(settings.database_url):
                engine_kwargs["connect_args"] = {
                    "timeout": DEFAULT_SQLITE_BUSY_TIMEOUT_MS / 1000.0
                }
                if not _is_in_memory_sqlite_url(settings.database_url):
                    # File-backed SQLite keeps QueuePool (with WAL + busy_timeout) for connection/pragma reuse.
                    engine_kwargs["pool_pre_ping"] = True
            _engine = create_async_engine(settings.database_url, **engine_kwargs)
            _configure_sqlite_engine(_engine, settings.database_url)
        return _engine


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    """Retrieve or create the async session factory (thread-safe)."""
    global _session_factory
    with _db_lock:
        if _disposing:
            raise RuntimeError("Database engine disposal is in progress")
        if _session_factory is None:
            engine = get_engine()
            _session_factory = async_sessionmaker(
                bind=engine,
                class_=AsyncSession,
                expire_on_commit=False,
                autoflush=False,
            )
        return _session_factory


async def dispose_db() -> None:
    """Dispose the cached AsyncEngine and reset engine/session-factory state safely."""
    global _engine, _session_factory, _disposing, _active_disposals, _dispose_task, _dispose_loop
    current_loop = asyncio.get_running_loop()

    async def _run_dispose(target_engine: Optional[AsyncEngine]) -> None:
        global _disposing, _active_disposals, _dispose_task, _dispose_loop
        try:
            if target_engine is not None:
                await target_engine.dispose()
        finally:
            with _db_lock:
                _active_disposals = max(0, _active_disposals - 1)
                _disposing = _active_disposals > 0
                if not _disposing:
                    _dispose_task = None
                    _dispose_loop = None

    with _db_lock:
        if (
            _dispose_task is not None
            and not _dispose_task.done()
            and _dispose_loop is current_loop
        ):
            task = _dispose_task
        else:
            _active_disposals += 1
            _disposing = True
            engine = _engine
            _engine = None
            _session_factory = None
            task = current_loop.create_task(_run_dispose(engine), name="db-engine-dispose")
            task.add_done_callback(lambda t: t.exception() if not t.cancelled() else None)
            _dispose_task = task
            _dispose_loop = current_loop

    await asyncio.shield(task)


def _ensure_tasks_owner_id_column(sync_conn: Connection) -> None:
    """Idempotently add non-null owner_id column and index on existing SQLite tasks tables."""
    if sync_conn.dialect.name != "sqlite":
        return

    col_rows = sync_conn.execute(text("PRAGMA table_info('tasks')")).mappings().all()
    if not col_rows:
        return

    col_names = {str(row["name"]) for row in col_rows}
    if "owner_id" not in col_names:
        sync_conn.execute(
            text(
                f"ALTER TABLE tasks ADD COLUMN owner_id VARCHAR(128) NOT NULL DEFAULT '{LEGACY_TASK_OWNER_ID}'"
            )
        )

    sync_conn.execute(
        text("CREATE INDEX IF NOT EXISTS ix_tasks_owner_id ON tasks (owner_id)")
    )


def _ensure_approval_requests_payload_hash_column(sync_conn: Connection) -> None:
    """Idempotently add payload_hash column on existing SQLite approval_requests tables."""
    if sync_conn.dialect.name != "sqlite":
        return

    col_rows = sync_conn.execute(text("PRAGMA table_info('approval_requests')")).mappings().all()
    if not col_rows:
        return

    col_names = {str(row["name"]) for row in col_rows}
    if "payload_hash" not in col_names:
        sync_conn.execute(
            text("ALTER TABLE approval_requests ADD COLUMN payload_hash VARCHAR(64)")
        )


def _ensure_tasks_resumable_state_column(sync_conn: Connection) -> None:
    """Idempotently add resumable_state_json column on existing SQLite tasks tables."""
    if sync_conn.dialect.name != "sqlite":
        return

    col_rows = sync_conn.execute(text("PRAGMA table_info('tasks')")).mappings().all()
    if not col_rows:
        return

    col_names = {str(row["name"]) for row in col_rows}
    if "resumable_state_json" not in col_names:
        sync_conn.execute(
            text("ALTER TABLE tasks ADD COLUMN resumable_state_json TEXT")
        )


async def init_db(engine: Optional[AsyncEngine] = None) -> None:
    """Initialize database tables, enable SQLite WAL mode if file-backed, and apply migrations."""
    target_engine = engine if engine is not None else get_engine()
    if target_engine.dialect.name == "sqlite" and not _is_in_memory_sqlite_url(str(target_engine.url)):
        async with target_engine.begin() as conn:
            await conn.execute(text("PRAGMA journal_mode = WAL"))
    async with target_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await conn.run_sync(_ensure_tasks_owner_id_column)
        await conn.run_sync(_ensure_tasks_resumable_state_column)
        await conn.run_sync(_ensure_task_steps_unique_index)
        await conn.run_sync(_ensure_approval_requests_payload_hash_column)


async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    """Dependency provider for FastAPI route endpoints."""
    factory = get_session_factory()
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except BaseException:
            await session.rollback()
            raise
        finally:
            await session.close()
