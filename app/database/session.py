"""Database session management and schema initialization."""

from typing import AsyncGenerator, Optional
from sqlalchemy import Connection, text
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


def get_engine() -> AsyncEngine:
    """Retrieve or create the Async SQLAlchemy engine."""
    global _engine
    if _engine is None:
        settings = get_settings()
        _engine = create_async_engine(
            settings.database_url,
            echo=settings.db_echo,
            future=True,
        )
    return _engine


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    """Retrieve or create the async session factory."""
    global _session_factory
    if _session_factory is None:
        engine = get_engine()
        _session_factory = async_sessionmaker(
            bind=engine,
            class_=AsyncSession,
            expire_on_commit=False,
            autoflush=False,
        )
    return _session_factory


async def init_db(engine: Optional[AsyncEngine] = None) -> None:
    """Initialize database tables and apply idempotent schema migrations."""
    target_engine = engine if engine is not None else get_engine()
    async with target_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await conn.run_sync(_ensure_task_steps_unique_index)


async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    """Dependency provider for FastAPI route endpoints."""
    factory = get_session_factory()
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()
