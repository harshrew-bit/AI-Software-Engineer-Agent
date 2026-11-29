"""Async SQLAlchemy Core SQLite persistence store for RepositorySnapshot (M2C.2a)."""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import TracebackType
from typing import Any, AsyncIterator, Dict, List, Literal, Mapping, Optional, Sequence, Tuple, Type, Union
from urllib.parse import unquote, urlsplit
from weakref import WeakSet

import sqlalchemy.exc
from pydantic import BaseModel, ValidationError
from sqlalchemy import Engine, Table, delete, event, insert, select, text
from sqlalchemy.engine import URL, make_url
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, create_async_engine

from app.knowledge.db_schema import (
    discovered_files_table,
    file_fingerprints_table,
    import_resolutions_table,
    knowledge_edges_table,
    knowledge_metadata,
    knowledge_nodes_table,
    repository_snapshots_table,
)
from app.knowledge.hashing import (
    FactEntity,
    fact_hash,
    import_observation_hash,
    inference_hash,
)
from app.knowledge.schema import (
    ConfigurationEntity,
    DependencyEntity,
    DirectoryEntity,
    FileFingerprint,
    FrameworkEntity,
    ImportObservation,
    ImportResolution,
    KnowledgeEdge,
    ModuleEntity,
    RepositoryEntity,
    RepositorySnapshot,
    SymbolEntity,
)
from app.knowledge.validator import validate_repository_snapshot
from app.repository_scanner.models import DiscoveredFile

DEFAULT_KNOWLEDGE_DATABASE_URL = "sqlite+aiosqlite:///./data/knowledge.db"
_INSERT_BATCH_SIZE = 500
_SQLITE_BUSY_TIMEOUT_MS = 5000

_SQLITE_CONSTRAINT_PRIMARYKEY = getattr(sqlite3, "SQLITE_CONSTRAINT_PRIMARYKEY", 1555)
_SQLITE_CONSTRAINT_UNIQUE = getattr(sqlite3, "SQLITE_CONSTRAINT_UNIQUE", 2067)

_PRAGMA_LISTENER_LOCK = threading.Lock()
_PRAGMA_CONFIGURED_ENGINES: WeakSet[Engine] = WeakSet()

KnowledgeNodeEntity = Union[
    RepositoryEntity,
    DirectoryEntity,
    ConfigurationEntity,
    DependencyEntity,
    FrameworkEntity,
    ModuleEntity,
    SymbolEntity,
]

_ENTITY_MODEL_BY_TYPE: Dict[str, Type[BaseModel]] = {
    "Repository": RepositoryEntity,
    "Directory": DirectoryEntity,
    "Configuration": ConfigurationEntity,
    "Dependency": DependencyEntity,
    "Framework": FrameworkEntity,
    "Module": ModuleEntity,
    "Symbol": SymbolEntity,
}

_ENTITY_TYPE_ORDER: Tuple[str, ...] = (
    "Repository",
    "Directory",
    "Configuration",
    "Dependency",
    "Framework",
    "Module",
    "Symbol",
)


class SnapshotPersistenceError(RuntimeError):
    """Raised when snapshot persistence, reconstruction, PRAGMA preconditions, or DB integrity fail."""


class DuplicateSnapshotError(SnapshotPersistenceError):
    """Raised when saving an existing snapshot ID with on_conflict='error'."""


@dataclass(frozen=True)
class SnapshotSummary:
    """Metadata summary for a persisted repository knowledge snapshot."""

    id: str
    repo_id: str
    commit_sha: Optional[str]
    content_fingerprint: str
    schema_version: str
    scanner_version: str
    created_at: datetime


@dataclass(frozen=True)
class _ParsedSQLiteTarget:
    """Normalized SQLite URL target metadata."""

    is_in_memory: bool
    filesystem_path: Optional[Path]
    should_create_parent_dir: bool


def _normalize_utc_datetime(value: datetime) -> datetime:
    """Return a timezone-aware UTC datetime (normalizing naive SQLite DATETIME values)."""
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _query_param_values(
    query: Mapping[str, Union[str, Tuple[str, ...]]],
    key: str,
) -> Tuple[str, ...]:
    """Return all lowercased string values supplied for a SQLAlchemy URL query parameter."""
    values: List[str] = []
    target_key = key.lower()
    for raw_k, raw_v in query.items():
        if raw_k.lower() == target_key:
            if isinstance(raw_v, (tuple, list)):
                values.extend(str(item).lower() for item in raw_v)
            else:
                values.append(str(raw_v).lower())
    return tuple(values)


_SQLITE_URI_QUERY_PARAMS = frozenset({"mode", "cache", "vfs", "psow", "nolock", "immutable"})


def _parse_sqlite_url(url: URL, *, require_aiosqlite_driver: bool = True) -> _ParsedSQLiteTarget:
    """Validate SQLite URL/URI semantics and resolve optional filesystem path safely."""
    backend = url.get_backend_name()
    if backend != "sqlite":
        raise ValueError(
            f"Unsupported database backend {backend!r}; SQLiteKnowledgeStore requires SQLite"
        )

    driver = url.get_driver_name()
    if require_aiosqlite_driver and driver != "aiosqlite":
        raise ValueError(
            f"Unsupported SQLite driver {driver!r}; SQLiteKnowledgeStore requires 'sqlite+aiosqlite'"
        )

    db = url.database
    uri_values = _query_param_values(url.query, "uri")
    uri_flag = uri_values[-1] if uri_values else None
    mode_values = _query_param_values(url.query, "mode")
    mode = mode_values[-1] if mode_values else None

    if "ro" in mode_values:
        raise ValueError(
            "SQLiteKnowledgeStore requires a writable database; SQLite 'mode=ro' is not supported"
        )

    if db is not None and db.startswith("file:"):
        if uri_flag != "true":
            raise ValueError(
                "SQLite URI filenames starting with 'file:' require '?uri=true' in the database URL"
            )
        parts = urlsplit(db)
        if parts.scheme.lower() != "file" or parts.fragment:
            raise ValueError(f"Malformed SQLite file URI: {db!r}")

        netloc = parts.netloc.lower()
        if netloc not in ("", "localhost"):
            raise ValueError(
                f"Unsupported host {parts.netloc!r} in SQLite file URI; only empty host or 'localhost' is supported"
            )

        if mode == "memory" or parts.path == ":memory:":
            return _ParsedSQLiteTarget(
                is_in_memory=True,
                filesystem_path=None,
                should_create_parent_dir=False,
            )

        decoded_path = unquote(parts.path)
        if not decoded_path or decoded_path.startswith(":"):
            raise ValueError(f"Unsupported or empty path in SQLite file URI: {db!r}")

        return _ParsedSQLiteTarget(
            is_in_memory=False,
            filesystem_path=Path(decoded_path).expanduser(),
            should_create_parent_dir=True,
        )

    if uri_flag == "true":
        raise ValueError(
            "SQLite URLs with '?uri=true' must use the 'file:' URI filename scheme"
        )

    uri_params = sorted({k for k in url.query if k.lower() in _SQLITE_URI_QUERY_PARAMS})
    if uri_params:
        raise ValueError(
            f"SQLite URI parameter(s) {uri_params} cannot be used on non-URI filenames without a 'file:' URI and '?uri=true'"
        )

    if db in (None, "", ":memory:"):
        return _ParsedSQLiteTarget(
            is_in_memory=True,
            filesystem_path=None,
            should_create_parent_dir=False,
        )

    return _ParsedSQLiteTarget(
        is_in_memory=False,
        filesystem_path=Path(db).expanduser(),
        should_create_parent_dir=True,
    )


def _apply_dbapi_pragmas(dbapi_connection: Any, *, is_in_memory: bool) -> None:
    """Configure foreign_keys, busy_timeout, and synchronous on a DBAPI SQLite connection."""
    cursor = dbapi_connection.cursor()
    try:
        cursor.execute("PRAGMA foreign_keys = ON")
        cursor.execute(f"PRAGMA busy_timeout = {_SQLITE_BUSY_TIMEOUT_MS}")
        if not is_in_memory:
            cursor.execute("PRAGMA synchronous = NORMAL")
    finally:
        cursor.close()


def _install_sqlite_pragma_listeners(sync_engine: Engine) -> None:
    """Attach stateless SQLite PRAGMA listeners idempotently once per sync_engine."""
    with _PRAGMA_LISTENER_LOCK:
        if sync_engine in _PRAGMA_CONFIGURED_ENGINES:
            return
        _PRAGMA_CONFIGURED_ENGINES.add(sync_engine)

        @event.listens_for(sync_engine, "connect")
        def _on_sqlite_connect(dbapi_connection: Any, connection_record: Any) -> None:
            is_in_memory = _parse_sqlite_url(
                sync_engine.url,
                require_aiosqlite_driver=False,
            ).is_in_memory
            _apply_dbapi_pragmas(dbapi_connection, is_in_memory=is_in_memory)
            connection_record.info["_knowledge_pragmas_applied"] = True

        @event.listens_for(sync_engine, "checkout")
        def _on_sqlite_checkout(
            dbapi_connection: Any,
            connection_record: Any,
            connection_proxy: Any,
        ) -> None:
            if connection_record.info.get("_knowledge_pragmas_applied"):
                return
            inner = getattr(dbapi_connection, "_connection", dbapi_connection)
            if getattr(inner, "in_transaction", False):
                return
            is_in_memory = _parse_sqlite_url(
                sync_engine.url,
                require_aiosqlite_driver=False,
            ).is_in_memory
            _apply_dbapi_pragmas(dbapi_connection, is_in_memory=is_in_memory)
            connection_record.info["_knowledge_pragmas_applied"] = True


async def _exec_raw_pragma(raw_driver: Any, statement: str) -> None:
    """Execute a PRAGMA statement directly on the underlying async SQLite driver."""
    cursor = await raw_driver.execute(statement)
    await cursor.close()


async def _scalar_raw_pragma(raw_driver: Any, statement: str) -> Any:
    """Execute a PRAGMA query directly on the underlying async SQLite driver and return scalar."""
    cursor = await raw_driver.execute(statement)
    try:
        row = await cursor.fetchone()
        return row[0] if row else None
    finally:
        await cursor.close()


def _is_snapshot_pk_conflict(exc: sqlalchemy.exc.IntegrityError) -> bool:
    """Return True strictly when IntegrityError is a repository_snapshots.id PK conflict."""
    orig = getattr(exc, "orig", None)
    if orig is None:
        return False
    code = getattr(orig, "sqlite_errorcode", None)
    name = getattr(orig, "sqlite_errorname", None)
    is_pk_or_unique = (
        code in (_SQLITE_CONSTRAINT_PRIMARYKEY, _SQLITE_CONSTRAINT_UNIQUE)
        or name in ("SQLITE_CONSTRAINT_PRIMARYKEY", "SQLITE_CONSTRAINT_UNIQUE")
    )
    if not is_pk_or_unique:
        return False
    return "repository_snapshots.id" in str(orig)


def _node_indexed_fields(
    entity: KnowledgeNodeEntity,
    mod_by_id: Mapping[str, ModuleEntity],
    fact_hashes_by_id: Mapping[str, str],
) -> Tuple[str, Optional[str], Optional[str], str]:
    """Compute canonical (entity_type, file_path, qualified_name, content_hash) for knowledge_nodes."""
    if isinstance(entity, RepositoryEntity):
        return ("Repository", ".", None, fact_hash(entity))
    if isinstance(entity, DirectoryEntity):
        return ("Directory", entity.path, None, fact_hash(entity))
    if isinstance(entity, ConfigurationEntity):
        return ("Configuration", entity.file_path, None, fact_hash(entity))
    if isinstance(entity, DependencyEntity):
        return ("Dependency", None, None, fact_hash(entity))
    if isinstance(entity, FrameworkEntity):
        return ("Framework", None, None, inference_hash(entity, fact_hashes_by_id))
    if isinstance(entity, ModuleEntity):
        return ("Module", entity.file_path, entity.module_name, fact_hash(entity))
    if isinstance(entity, SymbolEntity):
        owner_mod = mod_by_id.get(entity.module_id)
        if owner_mod is None:
            raise SnapshotPersistenceError(
                f"SymbolEntity '{entity.id}' references missing module_id '{entity.module_id}'"
            )
        return ("Symbol", owner_mod.file_path, entity.qualified_name, fact_hash(entity))
    raise SnapshotPersistenceError(
        f"Unsupported knowledge node entity type: {type(entity).__name__}"
    )


def _summary_from_row(row: Mapping[str, Any]) -> SnapshotSummary:
    """Build a UTC-normalized SnapshotSummary from a repository_snapshots row mapping."""
    return SnapshotSummary(
        id=row["id"],
        repo_id=row["repo_id"],
        commit_sha=row["commit_sha"],
        content_fingerprint=row["content_fingerprint"],
        schema_version=row["schema_version"],
        scanner_version=row["scanner_version"],
        created_at=_normalize_utc_datetime(row["created_at"]),
    )


async def _insert_in_batches(
    conn: AsyncConnection,
    table: Table,
    rows: Sequence[Mapping[str, Any]],
) -> None:
    """Execute chunked Core multi-row inserts safely inside the active transaction."""
    if not rows:
        return
    stmt = insert(table)
    for start in range(0, len(rows), _INSERT_BATCH_SIZE):
        await conn.execute(stmt, rows[start : start + _INSERT_BATCH_SIZE])


class SQLiteKnowledgeStore:
    """Async SQLAlchemy Core SQLite persistence store for validated RepositorySnapshot objects."""

    def __init__(
        self,
        database_url: Optional[str] = None,
        *,
        engine: Optional[AsyncEngine] = None,
        echo: bool = False,
    ) -> None:
        if database_url is not None and engine is not None:
            raise ValueError("Provide either database_url or engine, not both")
        if engine is not None and echo:
            raise ValueError("echo cannot be configured when an external engine is supplied")

        if engine is not None:
            if not isinstance(engine, AsyncEngine):
                raise TypeError(
                    f"engine must be a sqlalchemy.ext.asyncio.AsyncEngine, got {type(engine).__name__}"
                )
            if engine.dialect.name != "sqlite":
                raise ValueError(
                    f"Unsupported database dialect {engine.dialect.name!r}; SQLiteKnowledgeStore requires SQLite"
                )
            target = _parse_sqlite_url(engine.url, require_aiosqlite_driver=False)
            self._engine = engine
            self._owns_engine = False
            self._is_in_memory = target.is_in_memory
        else:
            raw_url = DEFAULT_KNOWLEDGE_DATABASE_URL if database_url is None else database_url
            if not isinstance(raw_url, str) or not raw_url.strip():
                raise ValueError("database_url must be a non-empty SQLite URL string")
            parsed_url = make_url(raw_url)
            target = _parse_sqlite_url(parsed_url, require_aiosqlite_driver=True)
            if (
                not target.is_in_memory
                and target.should_create_parent_dir
                and target.filesystem_path is not None
            ):
                target.filesystem_path.parent.mkdir(parents=True, exist_ok=True)
            self._engine = create_async_engine(parsed_url, echo=echo, future=True)
            self._owns_engine = True
            self._is_in_memory = target.is_in_memory

        _install_sqlite_pragma_listeners(self._engine.sync_engine)

    @property
    def engine(self) -> AsyncEngine:
        """Return the underlying AsyncEngine bound to this store."""
        return self._engine

    @property
    def owns_engine(self) -> bool:
        """Return True when this store created and owns the underlying AsyncEngine."""
        return self._owns_engine

    async def __aenter__(self) -> SQLiteKnowledgeStore:
        await self.initialize()
        return self

    async def __aexit__(
        self,
        exc_type: Optional[type[BaseException]],
        exc: Optional[BaseException],
        tb: Optional[TracebackType],
    ) -> None:
        await self.dispose()

    def _validate_connection_ownership(self, conn: AsyncConnection) -> None:
        """Verify caller-supplied AsyncConnection belongs to this store's AsyncEngine."""
        if not isinstance(conn, AsyncConnection):
            raise TypeError(
                f"Expected AsyncConnection or None, got {type(conn).__name__}"
            )
        if conn.engine is not self._engine or conn.sync_engine is not self._engine.sync_engine:
            raise ValueError(
                "Supplied AsyncConnection does not belong to this SQLiteKnowledgeStore's AsyncEngine"
            )
        if conn.closed:
            raise SnapshotPersistenceError("Supplied AsyncConnection is closed")

    async def _prepare_connection(self, conn: AsyncConnection) -> None:
        """Ensure SQLite PRAGMAs safely without ever enabling foreign_keys inside an active tx."""
        raw_proxy = await conn.get_raw_connection()
        raw_driver = getattr(raw_proxy, "driver_connection", None)
        if raw_driver is None:
            raise SnapshotPersistenceError("Unable to access underlying async SQLite driver connection")

        in_tx = conn.in_transaction() or bool(getattr(raw_driver, "in_transaction", False))
        if in_tx:
            if conn.in_transaction():
                fk_val = (await conn.execute(text("PRAGMA foreign_keys"))).scalar_one()
            else:
                fk_val = await _scalar_raw_pragma(raw_driver, "PRAGMA foreign_keys")
            if fk_val != 1:
                raise SnapshotPersistenceError(
                    "Caller-supplied connection is inside an active transaction with PRAGMA foreign_keys disabled; "
                    "enable foreign_keys before beginning the transaction"
                )
            return

        await _exec_raw_pragma(raw_driver, "PRAGMA foreign_keys = ON")
        await _exec_raw_pragma(raw_driver, f"PRAGMA busy_timeout = {_SQLITE_BUSY_TIMEOUT_MS}")
        if not self._is_in_memory:
            await _exec_raw_pragma(raw_driver, "PRAGMA synchronous = NORMAL")

        fk_val = await _scalar_raw_pragma(raw_driver, "PRAGMA foreign_keys")
        if fk_val != 1:
            raise SnapshotPersistenceError("Failed to enable SQLite PRAGMA foreign_keys = ON")

    @asynccontextmanager
    async def _read_conn(self, conn: Optional[AsyncConnection]) -> AsyncIterator[AsyncConnection]:
        """Yield a verified read connection without closing or committing caller-owned connections."""
        if conn is None:
            async with self._engine.connect() as managed:
                await self._prepare_connection(managed)
                yield managed
            return

        self._validate_connection_ownership(conn)
        await self._prepare_connection(conn)
        yield conn

    @asynccontextmanager
    async def _write_tx(self, conn: Optional[AsyncConnection]) -> AsyncIterator[AsyncConnection]:
        """Yield a transactional write connection using SAVEPOINT for caller-owned active txs."""
        if conn is None:
            async with self._engine.connect() as managed:
                await self._prepare_connection(managed)
                async with managed.begin():
                    yield managed
            return

        self._validate_connection_ownership(conn)
        await self._prepare_connection(conn)
        if conn.in_transaction():
            async with conn.begin_nested():
                yield conn
        else:
            raw_proxy = await conn.get_raw_connection()
            raw_driver = getattr(raw_proxy, "driver_connection", None)
            if raw_driver is not None and getattr(raw_driver, "in_transaction", False):
                raise SnapshotPersistenceError(
                    "Caller-supplied connection has an unmanaged DBAPI transaction open; "
                    "use SQLAlchemy conn.begin() or commit/rollback before calling the store"
                )
            async with conn.begin():
                yield conn

    async def initialize(self) -> None:
        """Configure persistent WAL mode (file-backed DBs) and create knowledge tables idempotently."""
        async with self._engine.connect() as conn:
            await self._prepare_connection(conn)
            if not self._is_in_memory:
                raw_proxy = await conn.get_raw_connection()
                raw_driver = raw_proxy.driver_connection
                current_mode = await _scalar_raw_pragma(raw_driver, "PRAGMA journal_mode")
                if str(current_mode).lower() != "wal":
                    new_mode = await _scalar_raw_pragma(raw_driver, "PRAGMA journal_mode = WAL")
                    if str(new_mode).lower() != "wal":
                        raise SnapshotPersistenceError(
                            f"Failed to enable SQLite WAL journal_mode; active mode is {new_mode!r}"
                        )
            async with conn.begin():
                await conn.run_sync(knowledge_metadata.create_all)

    async def dispose(self) -> None:
        """Dispose internally owned AsyncEngine; no-op for externally supplied engines."""
        if self._owns_engine:
            await self._engine.dispose()

    def _prepare_snapshot_rows(
        self,
        snapshot: RepositorySnapshot,
    ) -> Tuple[
        List[Dict[str, Any]],
        List[Dict[str, Any]],
        List[Dict[str, Any]],
        List[Dict[str, Any]],
        List[Dict[str, Any]],
    ]:
        """Compute canonical hashes and serialized Core insert payloads across child tables."""
        mod_by_id: Dict[str, ModuleEntity] = {m.id: m for m in snapshot.modules}
        obs_owner_mod_id: Dict[str, str] = {}
        fact_hashes_by_id: Dict[str, str] = {}

        fact_entities: List[FactEntity] = [
            snapshot.repository,
            *snapshot.directories,
            *snapshot.configurations,
            *snapshot.dependencies,
            *snapshot.modules,
            *snapshot.symbols,
        ]
        for entity in fact_entities:
            fact_hashes_by_id[entity.id] = fact_hash(entity)

        for mod in snapshot.modules:
            for obs in mod.import_observations:
                obs_owner_mod_id[obs.id] = mod.id
                fact_hashes_by_id[obs.id] = import_observation_hash(obs)

        df_paths = {df.path for df in snapshot.file_inventory}
        fp_paths = {fp.file_path for fp in snapshot.file_fingerprints}
        if df_paths != fp_paths:
            raise SnapshotPersistenceError(
                "RepositorySnapshot file_inventory and file_fingerprints must contain identical file paths"
            )

        discovered_rows = [
            {
                "snapshot_id": snapshot.id,
                "file_path": df.path,
                "size_bytes": df.size_bytes,
                "extension": df.extension,
                "language": df.language,
                "is_binary": df.is_binary,
                "is_test_file": df.is_test_file,
                "skipped_reason": df.skipped_reason,
            }
            for df in sorted(snapshot.file_inventory, key=lambda item: item.path)
        ]

        fingerprint_rows = [
            {
                "snapshot_id": snapshot.id,
                "file_path": fp.file_path,
                "size_bytes": fp.size_bytes,
                "content_status": fp.content_status,
                "file_sha256": fp.file_sha256,
            }
            for fp in sorted(snapshot.file_fingerprints, key=lambda item: item.file_path)
        ]

        node_collections: Tuple[Tuple[str, Sequence[KnowledgeNodeEntity]], ...] = (
            ("Repository", (snapshot.repository,)),
            ("Directory", snapshot.directories),
            ("Configuration", snapshot.configurations),
            ("Dependency", snapshot.dependencies),
            ("Framework", snapshot.frameworks),
            ("Module", snapshot.modules),
            ("Symbol", snapshot.symbols),
        )
        node_rows: List[Dict[str, Any]] = []
        for expected_type, items in node_collections:
            for ordinal, entity in enumerate(items):
                try:
                    entity_type, file_path, qualified_name, content_hash = _node_indexed_fields(
                        entity,
                        mod_by_id,
                        fact_hashes_by_id,
                    )
                except ValueError as exc:
                    raise SnapshotPersistenceError(
                        f"Failed to compute canonical hash for node '{entity.id}': {exc}"
                    ) from exc
                if entity_type != expected_type:
                    raise SnapshotPersistenceError(
                        f"Unexpected entity type '{entity_type}' inside collection '{expected_type}'"
                    )
                node_rows.append(
                    {
                        "snapshot_id": snapshot.id,
                        "entity_id": entity.id,
                        "entity_type": entity_type,
                        "ordinal": ordinal,
                        "file_path": file_path,
                        "qualified_name": qualified_name,
                        "content_hash": content_hash,
                        "payload_json": entity.model_dump_json(),
                    }
                )

        edge_rows = [
            {
                "snapshot_id": snapshot.id,
                "edge_id": edge.id,
                "relation_type": edge.relation_type,
                "source_id": edge.source_id,
                "target_id": edge.target_id,
                "origin": edge.provenance.category,
                "payload_json": edge.model_dump_json(),
            }
            for edge in sorted(snapshot.edges, key=lambda item: item.id)
        ]

        resolution_rows: List[Dict[str, Any]] = []
        for res in sorted(
            snapshot.import_resolutions,
            key=lambda item: (item.observation_id, item.binding_ordinal),
        ):
            source_module_id = obs_owner_mod_id.get(res.observation_id)
            if source_module_id is None:
                raise SnapshotPersistenceError(
                    f"ImportResolution '{res.resolution_id}' references unknown observation_id '{res.observation_id}'"
                )
            resolution_rows.append(
                {
                    "snapshot_id": snapshot.id,
                    "resolution_id": res.resolution_id,
                    "observation_id": res.observation_id,
                    "binding_ordinal": res.binding_ordinal,
                    "imported_name": res.imported_name,
                    "local_name": res.local_name,
                    "local_alias": res.local_alias,
                    "source_module_id": source_module_id,
                    "target_kind": res.target_kind,
                    "target_id": res.target_id,
                    "resolved_symbol_id": res.resolved_symbol_id,
                    "payload_json": res.model_dump_json(),
                }
            )

        return (
            discovered_rows,
            fingerprint_rows,
            node_rows,
            edge_rows,
            resolution_rows,
        )

    async def _delete_snapshot_rows(self, tx_conn: AsyncConnection, snapshot_id: str) -> bool:
        """Delete all rows belonging to snapshot_id in strict leaf-to-root order."""
        await tx_conn.execute(
            delete(import_resolutions_table).where(
                import_resolutions_table.c.snapshot_id == snapshot_id
            )
        )
        await tx_conn.execute(
            delete(knowledge_edges_table).where(
                knowledge_edges_table.c.snapshot_id == snapshot_id
            )
        )
        await tx_conn.execute(
            delete(knowledge_nodes_table).where(
                knowledge_nodes_table.c.snapshot_id == snapshot_id
            )
        )
        await tx_conn.execute(
            delete(file_fingerprints_table).where(
                file_fingerprints_table.c.snapshot_id == snapshot_id
            )
        )
        await tx_conn.execute(
            delete(discovered_files_table).where(
                discovered_files_table.c.snapshot_id == snapshot_id
            )
        )
        result = await tx_conn.execute(
            delete(repository_snapshots_table).where(
                repository_snapshots_table.c.id == snapshot_id
            )
        )
        return (result.rowcount or 0) > 0

    async def save_snapshot(
        self,
        snapshot: RepositorySnapshot,
        *,
        on_conflict: Literal["error", "ignore", "replace"] = "error",
        validate: bool = True,
        conn: Optional[AsyncConnection] = None,
    ) -> SnapshotSummary:
        """Validate and atomically persist a RepositorySnapshot."""
        if on_conflict not in ("error", "ignore", "replace"):
            raise ValueError(
                f"Unsupported on_conflict mode {on_conflict!r}; expected 'error', 'ignore', or 'replace'"
            )

        if validate:
            validate_repository_snapshot(snapshot, raise_on_error=True)

        (
            discovered_rows,
            fingerprint_rows,
            node_rows,
            edge_rows,
            resolution_rows,
        ) = self._prepare_snapshot_rows(snapshot)

        async with self._write_tx(conn) as tx_conn:
            existing_row = (
                await tx_conn.execute(
                    select(repository_snapshots_table).where(
                        repository_snapshots_table.c.id == snapshot.id
                    )
                )
            ).mappings().one_or_none()

            if existing_row is not None:
                if on_conflict == "error":
                    raise DuplicateSnapshotError(
                        f"Snapshot '{snapshot.id}' already exists in repository_snapshots"
                    )
                if on_conflict == "ignore":
                    if (
                        existing_row["repo_id"] != snapshot.repository.id
                        or existing_row["commit_sha"] != snapshot.commit_sha
                        or existing_row["content_fingerprint"] != snapshot.content_fingerprint
                        or existing_row["schema_version"] != snapshot.schema_version
                        or existing_row["scanner_version"] != snapshot.scanner_version
                    ):
                        raise SnapshotPersistenceError(
                            f"Snapshot '{snapshot.id}' already exists with different envelope metadata"
                        )
                    try:
                        existing_snapshot = await self.load_snapshot(
                            snapshot.id,
                            validate=True,
                            conn=tx_conn,
                        )
                    except Exception as exc:
                        raise SnapshotPersistenceError(
                            f"Existing persisted snapshot '{snapshot.id}' failed verification during on_conflict='ignore': {exc}"
                        ) from exc

                    if (
                        existing_snapshot is None
                        or existing_snapshot != snapshot
                        or existing_snapshot.model_dump_json() != snapshot.model_dump_json()
                    ):
                        raise SnapshotPersistenceError(
                            f"Snapshot '{snapshot.id}' already exists with non-equivalent persisted graph content"
                        )
                    return _summary_from_row(existing_row)

                # on_conflict == "replace"
                await self._delete_snapshot_rows(tx_conn, snapshot.id)

            created_at = datetime.now(timezone.utc)
            try:
                await tx_conn.execute(
                    insert(repository_snapshots_table),
                    {
                        "id": snapshot.id,
                        "repo_id": snapshot.repository.id,
                        "commit_sha": snapshot.commit_sha,
                        "content_fingerprint": snapshot.content_fingerprint,
                        "schema_version": snapshot.schema_version,
                        "scanner_version": snapshot.scanner_version,
                        "created_at": created_at,
                    },
                )
            except sqlalchemy.exc.IntegrityError as exc:
                if on_conflict == "error" and _is_snapshot_pk_conflict(exc):
                    raise DuplicateSnapshotError(
                        f"Snapshot '{snapshot.id}' already exists in repository_snapshots"
                    ) from exc
                raise SnapshotPersistenceError(
                    f"Database constraint violation inserting snapshot '{snapshot.id}': {exc}"
                ) from exc

            try:
                await _insert_in_batches(tx_conn, discovered_files_table, discovered_rows)
                await _insert_in_batches(tx_conn, file_fingerprints_table, fingerprint_rows)
                await _insert_in_batches(tx_conn, knowledge_nodes_table, node_rows)
                await _insert_in_batches(tx_conn, knowledge_edges_table, edge_rows)
                await _insert_in_batches(tx_conn, import_resolutions_table, resolution_rows)
            except sqlalchemy.exc.IntegrityError as exc:
                raise SnapshotPersistenceError(
                    f"Database constraint violation persisting snapshot '{snapshot.id}': {exc}"
                ) from exc

            return SnapshotSummary(
                id=snapshot.id,
                repo_id=snapshot.repository.id,
                commit_sha=snapshot.commit_sha,
                content_fingerprint=snapshot.content_fingerprint,
                schema_version=snapshot.schema_version,
                scanner_version=snapshot.scanner_version,
                created_at=created_at,
            )

    def _reconstruct_snapshot(
        self,
        snapshot_row: Mapping[str, Any],
        df_rows: Sequence[Mapping[str, Any]],
        fp_rows: Sequence[Mapping[str, Any]],
        node_rows: Sequence[Mapping[str, Any]],
        edge_rows: Sequence[Mapping[str, Any]],
        resolution_rows: Sequence[Mapping[str, Any]],
    ) -> RepositorySnapshot:
        """Reconstruct RepositorySnapshot from sorted SQL rows and verify all column/hash invariants."""
        snapshot_id = snapshot_row["id"]

        file_inventory: List[DiscoveredFile] = []
        for row in df_rows:
            try:
                file_inventory.append(
                    DiscoveredFile(
                        path=row["file_path"],
                        size_bytes=row["size_bytes"],
                        extension=row["extension"],
                        language=row["language"],
                        is_binary=row["is_binary"],
                        is_test_file=row["is_test_file"],
                        skipped_reason=row["skipped_reason"],
                    )
                )
            except ValidationError as exc:
                raise SnapshotPersistenceError(
                    f"Invalid discovered_files row for snapshot '{snapshot_id}': {exc}"
                ) from exc

        file_fingerprints: List[FileFingerprint] = []
        for row in fp_rows:
            try:
                file_fingerprints.append(
                    FileFingerprint(
                        file_path=row["file_path"],
                        size_bytes=row["size_bytes"],
                        content_status=row["content_status"],
                        file_sha256=row["file_sha256"],
                    )
                )
            except ValidationError as exc:
                raise SnapshotPersistenceError(
                    f"Invalid file_fingerprints row for snapshot '{snapshot_id}': {exc}"
                ) from exc

        if {df.path for df in file_inventory} != {fp.file_path for fp in file_fingerprints}:
            raise SnapshotPersistenceError(
                f"Persisted discovered_files and file_fingerprints paths differ for snapshot '{snapshot_id}'"
            )

        rows_by_type: Dict[str, List[Mapping[str, Any]]] = {t: [] for t in _ENTITY_TYPE_ORDER}
        for row in node_rows:
            etype = row["entity_type"]
            if etype not in rows_by_type:
                raise SnapshotPersistenceError(
                    f"Unknown entity_type {etype!r} in knowledge_nodes for snapshot '{snapshot_id}'"
                )
            rows_by_type[etype].append(row)

        entities_by_type: Dict[str, List[KnowledgeNodeEntity]] = {t: [] for t in _ENTITY_TYPE_ORDER}
        for etype in _ENTITY_TYPE_ORDER:
            type_rows = rows_by_type[etype]
            ordinals = [r["ordinal"] for r in type_rows]
            if ordinals != list(range(len(type_rows))):
                raise SnapshotPersistenceError(
                    f"Non-contiguous ordinals for entity_type '{etype}' in snapshot '{snapshot_id}': {ordinals}"
                )
            model_cls = _ENTITY_MODEL_BY_TYPE[etype]
            for row in type_rows:
                try:
                    entity: KnowledgeNodeEntity = model_cls.model_validate_json(row["payload_json"])  # type: ignore[assignment]
                except (ValidationError, json.JSONDecodeError, ValueError) as exc:
                    raise SnapshotPersistenceError(
                        f"Invalid payload_json for {etype} '{row['entity_id']}' in snapshot '{snapshot_id}': {exc}"
                    ) from exc
                if entity.id != row["entity_id"]:
                    raise SnapshotPersistenceError(
                        f"knowledge_nodes.entity_id {row['entity_id']!r} != payload id {entity.id!r}"
                    )
                entities_by_type[etype].append(entity)

        repo_list = entities_by_type["Repository"]
        if len(repo_list) != 1:
            raise SnapshotPersistenceError(
                f"Expected exactly 1 Repository node in snapshot '{snapshot_id}', found {len(repo_list)}"
            )
        repository = repo_list[0]
        assert isinstance(repository, RepositoryEntity)

        if repository.id != snapshot_row["repo_id"]:
            raise SnapshotPersistenceError(
                f"repository_snapshots.repo_id {snapshot_row['repo_id']!r} != RepositoryEntity.id {repository.id!r}"
            )
        if repository.commit_sha != snapshot_row["commit_sha"]:
            raise SnapshotPersistenceError(
                f"repository_snapshots.commit_sha {snapshot_row['commit_sha']!r} != RepositoryEntity.commit_sha {repository.commit_sha!r}"
            )

        directories = entities_by_type["Directory"]
        configurations = entities_by_type["Configuration"]
        dependencies = entities_by_type["Dependency"]
        frameworks = entities_by_type["Framework"]
        modules = entities_by_type["Module"]
        symbols = entities_by_type["Symbol"]

        mod_by_id: Dict[str, ModuleEntity] = {}
        obs_owner_mod_id: Dict[str, str] = {}
        fact_hashes_by_id: Dict[str, str] = {}

        for mod in modules:
            assert isinstance(mod, ModuleEntity)
            mod_by_id[mod.id] = mod
            for obs in mod.import_observations:
                obs_owner_mod_id[obs.id] = mod.id
                fact_hashes_by_id[obs.id] = import_observation_hash(obs)

        for etype in ("Repository", "Directory", "Configuration", "Dependency", "Module", "Symbol"):
            for entity in entities_by_type[etype]:
                fact_hashes_by_id[entity.id] = fact_hash(entity)  # type: ignore[arg-type]

        for etype in _ENTITY_TYPE_ORDER:
            for row, entity in zip(rows_by_type[etype], entities_by_type[etype]):
                try:
                    exp_type, exp_path, exp_qname, exp_hash = _node_indexed_fields(
                        entity,
                        mod_by_id,
                        fact_hashes_by_id,
                    )
                except ValueError as exc:
                    raise SnapshotPersistenceError(
                        f"Failed canonical hash verification for node '{entity.id}': {exc}"
                    ) from exc

                if (
                    row["entity_type"] != exp_type
                    or row["file_path"] != exp_path
                    or row["qualified_name"] != exp_qname
                    or row["content_hash"] != exp_hash
                ):
                    raise SnapshotPersistenceError(
                        f"Indexed column or content_hash mismatch for node '{entity.id}' ({etype}) "
                        f"in snapshot '{snapshot_id}'"
                    )

        edges: List[KnowledgeEdge] = []
        for row in edge_rows:
            try:
                edge = KnowledgeEdge.model_validate_json(row["payload_json"])
            except (ValidationError, json.JSONDecodeError, ValueError) as exc:
                raise SnapshotPersistenceError(
                    f"Invalid knowledge_edges payload_json for edge '{row['edge_id']}' in snapshot '{snapshot_id}': {exc}"
                ) from exc

            if (
                edge.id != row["edge_id"]
                or edge.relation_type != row["relation_type"]
                or edge.source_id != row["source_id"]
                or edge.target_id != row["target_id"]
                or edge.provenance.category != row["origin"]
            ):
                raise SnapshotPersistenceError(
                    f"knowledge_edges indexed columns mismatch payload for edge '{row['edge_id']}' "
                    f"in snapshot '{snapshot_id}'"
                )
            edges.append(edge)

        import_resolutions: List[ImportResolution] = []
        for row in resolution_rows:
            try:
                res = ImportResolution.model_validate_json(row["payload_json"])
            except (ValidationError, json.JSONDecodeError, ValueError) as exc:
                raise SnapshotPersistenceError(
                    f"Invalid import_resolutions payload_json for resolution '{row['resolution_id']}' "
                    f"in snapshot '{snapshot_id}': {exc}"
                ) from exc

            expected_source_mod = obs_owner_mod_id.get(res.observation_id)
            if expected_source_mod is None:
                raise SnapshotPersistenceError(
                    f"Persisted ImportResolution '{res.resolution_id}' references missing observation_id '{res.observation_id}'"
                )
            if (
                res.resolution_id != row["resolution_id"]
                or res.observation_id != row["observation_id"]
                or res.binding_ordinal != row["binding_ordinal"]
                or res.imported_name != row["imported_name"]
                or res.local_name != row["local_name"]
                or res.local_alias != row["local_alias"]
                or row["source_module_id"] != expected_source_mod
                or res.target_kind != row["target_kind"]
                or res.target_id != row["target_id"]
                or res.resolved_symbol_id != row["resolved_symbol_id"]
            ):
                raise SnapshotPersistenceError(
                    f"import_resolutions indexed columns mismatch payload for resolution '{row['resolution_id']}' "
                    f"in snapshot '{snapshot_id}'"
                )
            import_resolutions.append(res)

        try:
            return RepositorySnapshot(
                id=snapshot_id,
                schema_version=snapshot_row["schema_version"],
                scanner_version=snapshot_row["scanner_version"],
                commit_sha=snapshot_row["commit_sha"],
                content_fingerprint=snapshot_row["content_fingerprint"],
                repository=repository,
                directories=directories,  # type: ignore[arg-type]
                configurations=configurations,  # type: ignore[arg-type]
                dependencies=dependencies,  # type: ignore[arg-type]
                frameworks=frameworks,  # type: ignore[arg-type]
                modules=modules,  # type: ignore[arg-type]
                symbols=symbols,  # type: ignore[arg-type]
                file_inventory=file_inventory,
                file_fingerprints=file_fingerprints,
                import_resolutions=import_resolutions,
                edges=edges,
            )
        except ValidationError as exc:
            raise SnapshotPersistenceError(
                f"Failed to construct RepositorySnapshot '{snapshot_id}': {exc}"
            ) from exc

    async def load_snapshot(
        self,
        snapshot_id: str,
        *,
        validate: bool = True,
        conn: Optional[AsyncConnection] = None,
    ) -> Optional[RepositorySnapshot]:
        """Load, verify columns/hashes, reconstruct, and optionally validate a RepositorySnapshot."""
        async with self._read_conn(conn) as read_conn:
            snapshot_row = (
                await read_conn.execute(
                    select(repository_snapshots_table).where(
                        repository_snapshots_table.c.id == snapshot_id
                    )
                )
            ).mappings().one_or_none()
            if snapshot_row is None:
                return None

            df_rows = (
                await read_conn.execute(
                    select(discovered_files_table)
                    .where(discovered_files_table.c.snapshot_id == snapshot_id)
                    .order_by(discovered_files_table.c.file_path.asc())
                )
            ).mappings().all()

            fp_rows = (
                await read_conn.execute(
                    select(file_fingerprints_table)
                    .where(file_fingerprints_table.c.snapshot_id == snapshot_id)
                    .order_by(file_fingerprints_table.c.file_path.asc())
                )
            ).mappings().all()

            node_rows = (
                await read_conn.execute(
                    select(knowledge_nodes_table)
                    .where(knowledge_nodes_table.c.snapshot_id == snapshot_id)
                    .order_by(
                        knowledge_nodes_table.c.entity_type.asc(),
                        knowledge_nodes_table.c.ordinal.asc(),
                    )
                )
            ).mappings().all()

            edge_rows = (
                await read_conn.execute(
                    select(knowledge_edges_table)
                    .where(knowledge_edges_table.c.snapshot_id == snapshot_id)
                    .order_by(knowledge_edges_table.c.edge_id.asc())
                )
            ).mappings().all()

            resolution_rows = (
                await read_conn.execute(
                    select(import_resolutions_table)
                    .where(import_resolutions_table.c.snapshot_id == snapshot_id)
                    .order_by(
                        import_resolutions_table.c.observation_id.asc(),
                        import_resolutions_table.c.binding_ordinal.asc(),
                    )
                )
            ).mappings().all()

        snapshot = self._reconstruct_snapshot(
            snapshot_row,
            df_rows,
            fp_rows,
            node_rows,
            edge_rows,
            resolution_rows,
        )
        if validate:
            validate_repository_snapshot(snapshot, raise_on_error=True)
        return snapshot

    async def get_latest_snapshot(
        self,
        repo_id: str,
        *,
        commit_sha: Optional[str] = None,
        validate: bool = True,
        conn: Optional[AsyncConnection] = None,
    ) -> Optional[RepositorySnapshot]:
        """Load the most recently persisted snapshot for repo_id (optionally filtered by commit_sha)."""
        stmt = select(repository_snapshots_table.c.id).where(
            repository_snapshots_table.c.repo_id == repo_id
        )
        if commit_sha is not None:
            stmt = stmt.where(repository_snapshots_table.c.commit_sha == commit_sha)
        stmt = stmt.order_by(
            repository_snapshots_table.c.created_at.desc(),
            repository_snapshots_table.c.id.asc(),
        ).limit(1)

        async with self._read_conn(conn) as read_conn:
            latest_id = (await read_conn.execute(stmt)).scalar_one_or_none()
            if latest_id is None:
                return None
            return await self.load_snapshot(
                latest_id,
                validate=validate,
                conn=read_conn,
            )

    async def list_snapshots(
        self,
        repo_id: Optional[str] = None,
        *,
        limit: int = 50,
        offset: int = 0,
        conn: Optional[AsyncConnection] = None,
    ) -> List[SnapshotSummary]:
        """List persisted snapshots ordered deterministically by (created_at DESC, id ASC)."""
        if limit < 0:
            raise ValueError(f"limit must be >= 0, got {limit}")
        if offset < 0:
            raise ValueError(f"offset must be >= 0, got {offset}")

        stmt = select(repository_snapshots_table)
        if repo_id is not None:
            stmt = stmt.where(repository_snapshots_table.c.repo_id == repo_id)
        stmt = (
            stmt.order_by(
                repository_snapshots_table.c.created_at.desc(),
                repository_snapshots_table.c.id.asc(),
            )
            .limit(limit)
            .offset(offset)
        )

        async with self._read_conn(conn) as read_conn:
            rows = (await read_conn.execute(stmt)).mappings().all()

        return [_summary_from_row(row) for row in rows]

    async def delete_snapshot(
        self,
        snapshot_id: str,
        *,
        conn: Optional[AsyncConnection] = None,
    ) -> bool:
        """Atomically delete an entire snapshot in strict leaf-to-root order."""
        async with self._write_tx(conn) as tx_conn:
            return await self._delete_snapshot_rows(tx_conn, snapshot_id)


__all__ = [
    "DEFAULT_KNOWLEDGE_DATABASE_URL",
    "DuplicateSnapshotError",
    "SQLiteKnowledgeStore",
    "SnapshotPersistenceError",
    "SnapshotSummary",
]
