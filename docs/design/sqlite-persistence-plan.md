# M2C Implementation Plan — SQLite Persistence Layer (`docs/design/sqlite-persistence-plan.md`)

**Status**: Revised Design Proposal (No Code Implemented)
**Target Milestone**: M2C — SQLite Persistence
**Baseline**: M2B.2f (`66c1f73860cfb2a41b50ba217daae29741aa2074`, 164 passing tests)
**Primary References**:
- [`docs/design/repository-knowledge-schema.md`](repository-knowledge-schema.md) (Sections 6.1, 9, 10, 13)
- [`app/knowledge/schema.py`](../../app/knowledge/schema.py)
- [`app/knowledge/builder.py`](../../app/knowledge/builder.py)
- [`app/knowledge/validator.py`](../../app/knowledge/validator.py)
- [`app/database/session.py`](../../app/database/session.py)
- [`app/models/db_models.py`](../../app/models/db_models.py)

---

## 1. Current Architecture Findings

Inspecting the repository directly establishes the following facts:

1. **Knowledge Domain Layer (`app/knowledge/`)**
   - [`schema.py`](../../app/knowledge/schema.py) defines the frozen M2A.11/M2B.1 Pydantic v2 models (`RepositorySnapshot`, `RepositoryEntity`, `DirectoryEntity`, `ConfigurationEntity`, `DependencyEntity`, `FrameworkEntity`, `ModuleEntity`, `ImportObservation`, `SymbolEntity`, `FileFingerprint`, `ImportResolution`, `KnowledgeEdge`, `TestEvidenceRecord`, `FactProvenance`, `InferenceProvenance`).
   - [`builder.py`](../../app/knowledge/builder.py) orchestrates synchronous deterministic assembly (`KnowledgeGraphBuilder`, `build_repository_snapshot`), returning a validated `RepositorySnapshot` with canonical ordering:
     - `directories` sorted by `path`
     - `configurations` sorted by `file_path`
     - `dependencies` sorted by `id`
     - `frameworks` sorted by `id`
     - `modules` sorted by `file_path` (each carrying source-ordered `import_observations`)
     - `symbols` grouped contiguously by `modules` order and ordered in AST DFS preorder within each module
     - `file_inventory` sorted by `path`
     - `file_fingerprints` sorted by `file_path`
     - `import_resolutions` sorted by `(observation_id, binding_ordinal)`
     - `edges` sorted by `id`
   - [`validator.py`](../../app/knowledge/validator.py) enforces global entity/edge ID uniqueness, referential integrity, `CONTAINS`/`DEFINES`/`DECLARES`/`IMPORTS`/`USES_FRAMEWORK`/`TESTS` parity & metadata contracts, `supporting_fact_ids` fact-universe closure, and canonical ordering (`validate_repository_snapshot`, `GraphValidationError`).
   - **Gap for M2C**: Section 6.1 of [`repository-knowledge-schema.md`](repository-knowledge-schema.md#L311-L329) specifies deterministic `content_hash` projections (`import_observation_hash`, `fact_hash`, `inference_hash`) stored in `knowledge_nodes.content_hash`, which are not yet implemented in `app/knowledge/`.

2. **Existing Application Database Layer (`app/database/`, `app/models/`, `app/config/`)**
   - Installed dependencies in [`pyproject.toml`](../../pyproject.toml) already include `sqlalchemy>=2.0.28` and `aiosqlite>=0.20.0` (`pytest-asyncio` uses `asyncio: mode=Mode.AUTO`).
   - [`app/config/settings.py`](../../app/config/settings.py) defaults `database_url` to `sqlite+aiosqlite:///./data/agent_tasks.db`.
   - [`app/models/db_models.py`](../../app/models/db_models.py) defines task-execution ORM tables (`tasks`, `task_steps`, `tool_calls`, `approval_requests`) on a task `DeclarativeBase`.
   - [`app/database/session.py`](../../app/database/session.py) manages singleton `AsyncEngine` / `async_sessionmaker[AsyncSession]` and `init_db()`; it does **not** set `PRAGMA foreign_keys = ON` on SQLite connections.
   - [`tests/conftest.py`](../../tests/conftest.py) and [`tests/unit/test_database.py`](../../tests/unit/test_database.py) test async persistence against isolated `tmp_path` SQLite databases (`sqlite+aiosqlite:///...`).
   - [`app/graph/nodes.py`](../../app/graph/nodes.py) workflow nodes are `async def` functions.

---

## 2. Proposed SQLite Architecture

### Core Architecture Decisions

| Dimension | Decision | Justification |
|---|---|---|
| **SQLAlchemy API** | **SQLAlchemy Core (`MetaData` + `Table` + batch `insert`/`select`/`delete`)** | Canonical domain entities are already Pydantic v2 (`schema.py`). Adding parallel SQLAlchemy ORM classes creates redundant object mapping and row-by-row unit-of-work overhead across large `SymbolEntity` and `KnowledgeEdge` sets. SQLAlchemy Core provides clean DDL, batch inserts inside one transaction, explicit SQL ordering, and direct projection back into Pydantic models. |
| **Execution Model** | **Async-only persistence (`sqlalchemy.ext.asyncio.AsyncEngine` + `aiosqlite`)** | Matches [`app/database/`](../../app/database/session.py), [`app/graph/nodes.py`](../../app/graph/nodes.py), and `pytest-asyncio`. Avoids introducing a duplicate synchronous SQLite driver stack or sync wrapper. |
| **Database Isolation & Config** | **Independent `MetaData` and `SQLiteKnowledgeStore`; default `./data/knowledge.db`; `settings.py` untouched** | Knowledge tables live under dedicated `MetaData` (`app/knowledge/db_schema.py`) and store (`app/knowledge/sqlite_store.py`), leaving [`db_models.py`](../../app/models/db_models.py), [`session.py`](../../app/database/session.py), [`repository.py`](../../app/database/repository.py), and [`settings.py`](../../app/config/settings.py) completely untouched in M2C. Defaults to `"sqlite+aiosqlite:///./data/knowledge.db"`, while accepting an explicit `database_url` or caller-supplied `AsyncEngine`. |
| **Transaction & Connection Model** | **`AsyncConnection` atomic transactions + explicit `PRAGMA` configuration** | Every multi-table mutation (`save_snapshot`, `delete_snapshot`) runs atomically inside `async with engine.begin() as conn:` (or an explicit caller-provided `AsyncConnection`). |

### Constructor, Engine Ownership, & Public API (`app/knowledge/sqlite_store.py`)

```python
DEFAULT_KNOWLEDGE_DATABASE_URL = "sqlite+aiosqlite:///./data/knowledge.db"

class SnapshotPersistenceError(RuntimeError):
    """Base error for SQLite knowledge snapshot persistence/reconstruction failures."""

class DuplicateSnapshotError(SnapshotPersistenceError):
    """Raised when saving a snapshot ID that already exists with on_conflict='error'."""

@dataclass(frozen=True)
class SnapshotSummary:
    id: str
    repo_id: str
    commit_sha: Optional[str]
    content_fingerprint: str
    schema_version: str
    scanner_version: str
    created_at: datetime

class SQLiteKnowledgeStore:
    def __init__(
        self,
        database_url: Optional[str] = None,
        *,
        engine: Optional[AsyncEngine] = None,
        echo: bool = False,
    ) -> None: ...

    async def __aenter__(self) -> SQLiteKnowledgeStore: ...
    async def __aexit__(self, exc_type, exc, tb) -> None: ...

    async def initialize(self) -> None:
        """Create tables/indexes idempotently and configure persistent DB journal mode."""

    async def dispose(self) -> None:
        """Dispose internally created AsyncEngine; no-op when engine was externally supplied."""

    async def save_snapshot(
        self,
        snapshot: RepositorySnapshot,
        *,
        on_conflict: Literal["error", "ignore", "replace"] = "error",
        validate: bool = True,
        conn: Optional[AsyncConnection] = None,
    ) -> SnapshotSummary:
        """Validate and atomically persist a RepositorySnapshot."""

    async def load_snapshot(
        self,
        snapshot_id: str,
        *,
        validate: bool = True,
        conn: Optional[AsyncConnection] = None,
    ) -> Optional[RepositorySnapshot]:
        """Load, column-verify, reconstruct, and optionally validate a RepositorySnapshot."""

    async def get_latest_snapshot(
        self,
        repo_id: str,
        *,
        commit_sha: Optional[str] = None,
        validate: bool = True,
        conn: Optional[AsyncConnection] = None,
    ) -> Optional[RepositorySnapshot]:
        """Load the most recently persisted snapshot for repo_id (optionally filtered by commit_sha)."""

    async def list_snapshots(
        self,
        repo_id: Optional[str] = None,
        *,
        limit: int = 50,
        offset: int = 0,
        conn: Optional[AsyncConnection] = None,
    ) -> List[SnapshotSummary]:
        """List persisted snapshots ordered deterministically by (created_at DESC, id ASC)."""

    async def delete_snapshot(
        self,
        snapshot_id: str,
        *,
        conn: Optional[AsyncConnection] = None,
    ) -> bool:
        """Atomically delete an entire snapshot in leaf-to-root order."""
```

#### Ambiguous Constructor Rejection & Engine Ownership Rules
1. If both `database_url is not None` and `engine is not None` are provided -> raise `ValueError("Provide either database_url or engine, not both")`.
2. If `engine is not None` and `echo is True` -> raise `ValueError("echo cannot be configured when an external engine is supplied")`.
3. If neither is provided -> use `DEFAULT_KNOWLEDGE_DATABASE_URL` (`"sqlite+aiosqlite:///./data/knowledge.db"`).
4. Validate URL uses a SQLite dialect (`"sqlite"` in dialect name; raise `ValueError` otherwise).
5. **Internally created engine** (`engine is None`): `self._owns_engine = True`; creates parent directory if file-backed SQLite URL; attaches SQLite `connect` listener; `await store.dispose()` disposes the engine.
6. **Externally supplied engine** (`engine is not None`): `self._owns_engine = False`; attaches SQLite `connect` PRAGMA listener idempotently (keyed on `id(sync_engine)` or `getattr(sync_engine, "_knowledge_pragmas_configured", False)`) so caller engines still enforce `PRAGMA foreign_keys = ON`; `await store.dispose()` does **not** dispose the caller-owned engine.

### SQLite Connection Configuration (`PRAGMA` & In-Memory Behavior)
1. **Per-connection (`@event.listens_for(sync_engine, "connect")`)**:
   - Unconditionally execute `PRAGMA foreign_keys = ON`.
   - Unconditionally execute `PRAGMA busy_timeout = 5000`.
   - For file-backed SQLite DBs (non-in-memory), execute `PRAGMA synchronous = NORMAL`.
   - **Do not** execute `PRAGMA journal_mode = WAL` on every pooled connection (switching journal modes acquires an exclusive DB lock and fails or deadlocks under concurrent connections).
2. **During `await store.initialize()`** (one-time DB setup outside the `"connect"` hook):
   - For file-backed SQLite DBs, execute `PRAGMA journal_mode = WAL` once if not already `"wal"`, alongside `MetaData.create_all`.
3. **In-memory SQLite behavior** (`:memory:` or `mode=memory`):
   - In-memory databases keep SQLite's default `journal_mode = MEMORY` (WAL and `synchronous=NORMAL` setup are skipped cleanly).
   - `sqlite+aiosqlite:///:memory:` uses SQLAlchemy's default `SingletonThreadPool`/`StaticPool` within a single `AsyncEngine`, so schema and rows live for the lifetime of that engine and reset when disposed; persistence across close/reopen requires a file-backed SQLite URL.

---

## 3. Proposed SQLite Table Design (`app/knowledge/db_schema.py`)

Aligned with [`docs/design/repository-knowledge-schema.md` Section 10](repository-knowledge-schema.md#L1175-L1272), adding `CHECK` constraints, `ordinal` ordering on `knowledge_nodes`, and `ON DELETE RESTRICT` on intra-snapshot cross-entity FKs.

### 3.1 `repository_snapshots`
- `id TEXT PRIMARY KEY`
- `repo_id TEXT NOT NULL`
- `commit_sha TEXT NULL`
- `content_fingerprint TEXT NOT NULL CHECK (length(content_fingerprint) = 64)`
- `schema_version TEXT NOT NULL`
- `scanner_version TEXT NOT NULL`
- `created_at DATETIME NOT NULL` *(persistence audit timestamp; excluded from reconstructed `RepositorySnapshot`)*
- Indexes: `ix_snapshots_repo_commit(repo_id, commit_sha)`, `ix_snapshots_repo_created(repo_id, created_at, id)`.

### 3.2 `discovered_files`
- `snapshot_id TEXT NOT NULL REFERENCES repository_snapshots(id) ON DELETE CASCADE`
- `file_path TEXT NOT NULL`
- `size_bytes INTEGER NOT NULL CHECK (size_bytes >= 0)`
- `extension TEXT NOT NULL`
- `language TEXT NULL`
- `is_binary BOOLEAN NOT NULL`
- `is_test_file BOOLEAN NOT NULL`
- `skipped_reason TEXT NULL`
- `PRIMARY KEY (snapshot_id, file_path)`
- Index: `ix_discovered_files_lang(snapshot_id, language)`.

### 3.3 `file_fingerprints`
- `snapshot_id TEXT NOT NULL REFERENCES repository_snapshots(id) ON DELETE CASCADE`
- `file_path TEXT NOT NULL`
- `size_bytes INTEGER NOT NULL CHECK (size_bytes >= 0)`
- `content_status TEXT NOT NULL CHECK (content_status IN ('hashed', 'skipped_oversized', 'skipped_binary', 'unreadable'))`
- `file_sha256 TEXT NULL`
- `CHECK ((content_status = 'hashed' AND file_sha256 IS NOT NULL AND length(file_sha256) = 64) OR (content_status != 'hashed' AND file_sha256 IS NULL))`
- `PRIMARY KEY (snapshot_id, file_path)`
- Composite FK: `FOREIGN KEY (snapshot_id, file_path) REFERENCES discovered_files(snapshot_id, file_path) ON DELETE RESTRICT` *(prevents deleting an individual `discovered_files` row while referenced by a fingerprint)*.

### 3.4 `knowledge_nodes`
- `snapshot_id TEXT NOT NULL REFERENCES repository_snapshots(id) ON DELETE CASCADE`
- `entity_id TEXT NOT NULL`
- `entity_type TEXT NOT NULL CHECK (entity_type IN ('Repository', 'Directory', 'Configuration', 'Dependency', 'Framework', 'Module', 'Symbol'))`
- `ordinal INTEGER NOT NULL CHECK (ordinal >= 0)`
- `file_path TEXT NULL`
- `qualified_name TEXT NULL`
- `content_hash TEXT NOT NULL CHECK (length(content_hash) = 64)`
- `payload_json TEXT NOT NULL`
- `PRIMARY KEY (snapshot_id, entity_id)`
- `UNIQUE (snapshot_id, entity_type, ordinal)`
- Indexes: `ix_nodes_type_path(snapshot_id, entity_type, file_path)`, `ix_nodes_type_qname(snapshot_id, entity_type, qualified_name)`.
- `ImportObservation` records are preserved inside `ModuleEntity.import_observations` in `payload_json` per Section 10.

### 3.5 `knowledge_edges`
- `snapshot_id TEXT NOT NULL REFERENCES repository_snapshots(id) ON DELETE CASCADE`
- `edge_id TEXT NOT NULL`
- `relation_type TEXT NOT NULL CHECK (relation_type IN ('CONTAINS', 'DEFINES', 'IMPORTS', 'DECLARES', 'USES_FRAMEWORK', 'TESTS'))`
- `source_id TEXT NOT NULL`
- `target_id TEXT NOT NULL`
- `origin TEXT NOT NULL CHECK (origin IN ('FACT', 'INFERENCE'))`
- `payload_json TEXT NOT NULL`
- `PRIMARY KEY (snapshot_id, edge_id)`
- Composite FKs with `ON DELETE RESTRICT`:
  - `FOREIGN KEY (snapshot_id, source_id) REFERENCES knowledge_nodes(snapshot_id, entity_id) ON DELETE RESTRICT`
  - `FOREIGN KEY (snapshot_id, target_id) REFERENCES knowledge_nodes(snapshot_id, entity_id) ON DELETE RESTRICT`
- Indexes: `ix_edges_source(snapshot_id, source_id, relation_type)`, `ix_edges_target(snapshot_id, target_id, relation_type)`.

### 3.6 `import_resolutions`
- `snapshot_id TEXT NOT NULL REFERENCES repository_snapshots(id) ON DELETE CASCADE`
- `resolution_id TEXT NOT NULL`
- `observation_id TEXT NOT NULL`
- `binding_ordinal INTEGER NOT NULL CHECK (binding_ordinal >= 0)`
- `imported_name TEXT NOT NULL`
- `local_name TEXT NOT NULL`
- `local_alias TEXT NULL`
- `source_module_id TEXT NOT NULL`
- `target_kind TEXT NOT NULL CHECK (target_kind IN ('internal_module', 'stdlib', 'external_dependency', 'ambiguous', 'unresolved'))`
- `target_id TEXT NULL`
- `resolved_symbol_id TEXT NULL`
- `payload_json TEXT NOT NULL`
- `CHECK ((target_kind IN ('internal_module', 'external_dependency') AND target_id IS NOT NULL) OR (target_kind NOT IN ('internal_module', 'external_dependency') AND target_id IS NULL))`
- `CHECK (resolved_symbol_id IS NULL OR target_kind = 'internal_module')`
- `PRIMARY KEY (snapshot_id, observation_id, binding_ordinal)`
- `UNIQUE (snapshot_id, resolution_id)`
- Composite FKs with `ON DELETE RESTRICT`:
  - `FOREIGN KEY (snapshot_id, source_module_id) REFERENCES knowledge_nodes(snapshot_id, entity_id) ON DELETE RESTRICT`
  - `FOREIGN KEY (snapshot_id, target_id) REFERENCES knowledge_nodes(snapshot_id, entity_id) ON DELETE RESTRICT` *(SQLite `MATCH SIMPLE` validates non-`NULL` targets while allowing `NULL` for `stdlib`/`ambiguous`/`unresolved`)*
  - `FOREIGN KEY (snapshot_id, resolved_symbol_id) REFERENCES knowledge_nodes(snapshot_id, entity_id) ON DELETE RESTRICT`
- Indexes: `ix_import_resolutions_kind(snapshot_id, target_kind)`, `ix_import_resolutions_module(snapshot_id, source_module_id)`.

### 3.7 `generated_annotations` *(Empty M2D/M2E Table)*
- `entity_id TEXT NOT NULL`
- `content_hash TEXT NOT NULL`
- `summary TEXT NOT NULL`
- `provider TEXT NOT NULL`
- `model TEXT NOT NULL`
- `generated_at DATETIME NOT NULL`
- `PRIMARY KEY (entity_id, content_hash)`
- Created in DDL now per [`repository-knowledge-schema.md` Section 13](repository-knowledge-schema.md#L1305); left empty with **no** annotation-generation API in M2C.

### Foreign-Key Guarantees & Limitations (Explicit)
- Composite FKs (`(snapshot_id, source_id)`, `(snapshot_id, target_id)`, `(snapshot_id, source_module_id)`, `(snapshot_id, resolved_symbol_id)`) enforce **existence within the same `snapshot_id`** and block accidental single-node deletion via `ON DELETE RESTRICT`.
- Because `knowledge_edges` and `import_resolutions` reference polymorphic `entity_type`s in `knowledge_nodes`, ordinary composite FKs do **not** enforce entity-type correctness (e.g. `DEFINES` must link `Module -> Symbol`, `TESTS` must link `Symbol(test_case) -> Symbol|Module`). Entity-type and relation semantics are strictly enforced by Pydantic models (`schema.py`) and [`validate_repository_snapshot`](../../app/knowledge/validator.py) on both `save_snapshot()` and `load_snapshot()`.
- Snapshot-level ownership (`repository_snapshots.repo_id`) is verified during `load_snapshot()` by asserting `snapshot_row.repo_id == repository_entity.id`.

---

## 4. Canonical Hashing, Serialization, & Reconstruction Strategy

### 4.1 Canonical Node Hashing (`app/knowledge/hashing.py`)
Implements **exact** [`docs/design/repository-knowledge-schema.md` Section 6.1](repository-knowledge-schema.md#L311-L329) projections serialized with `json.dumps(projection, sort_keys=True, separators=(",", ":"), ensure_ascii=False)` and hashed via SHA-256 (never substituting complete Pydantic JSON payloads):

1. `import_observation_hash(obs: ImportObservation) -> str`:
   `[obs.module, [[b.binding_ordinal, b.imported_name, b.local_alias] for b in obs.bindings], obs.is_from_import, obs.level]`
   *(excludes `id`, `line_number`, `provenance`)*.
2. `fact_hash(entity) -> str`:
   - `RepositoryEntity`: `{"type": "Repository", "id": id, "name": name, "language_stats": sorted([[s.language, s.file_count, s.total_bytes] for s in language_stats])}` *(excludes `root_path`, `remote_url`, `default_branch`, `commit_sha`, `provenance`)*.
   - `DirectoryEntity`: `{"type": "Directory", "id": id, "path": path, "name": name, "parent_dir_id": parent_dir_id}` *(excludes `repo_id`, `role_hint`, `provenance`)*.
   - `ModuleEntity`: `{"type": "Module", "id": id, "file_path": file_path, "module_name": module_name, "language": language, "is_test_file": is_test_file, "docstring": docstring, "parse_error": parse_error, "import_hashes": sorted([import_observation_hash(i) for i in import_observations])}` *(excludes `repo_id`, `directory_id`, `size_bytes`, `line_count`, `test_framework`, `provenance`)*.
   - `SymbolEntity`: `{"type": "Symbol", "id": id, "module_id": module_id, "parent_symbol_id": parent_symbol_id, "kind": kind, "name": name, "qualified_name": qualified_name, "signature": signature, "parameters": list(parameters), "return_annotation": return_annotation, "is_async": is_async, "bases": list(bases), "decorators": list(decorators), "docstring": docstring}` *(preserves `parameters`, `bases`, `decorators` order; excludes `repo_id`, `start_line`, `end_line`, `roles`, `provenance`)*.
   - `ConfigurationEntity`: `{"type": "Configuration", "id": id, "file_path": file_path, "file_type": file_type, "project_name": project_name, "project_version": project_version, "requires_python": requires_python, "metadata": metadata}` *(excludes `repo_id`, `provenance`)*.
   - `DependencyEntity`: `{"type": "Dependency", "id": id, "normalized_name": normalized_name, "ecosystem": ecosystem, "specifiers": sorted([[s.source_file, s.group, s.specifier] for s in specifiers])}` *(excludes `repo_id`, `known_import_roots`, `provenance`)*.
3. `inference_hash(entity: FrameworkEntity, fact_hashes_by_id: Mapping[str, str]) -> str`:
   - `fact_hashes_by_id` is precomputed for the snapshot from **both** all `FACT` entities (`fact_hash`) **and** all `ImportObservation` records across `snapshot.modules` (`import_observation_hash`).
   - Raises `ValueError` if any ID in `entity.provenance.supporting_fact_ids` cannot be resolved in `fact_hashes_by_id`.
   - Hashes `{"type": "Framework", "id": entity.id, "name": entity.name, "category": entity.category, "rule": entity.provenance.rule, "confidence": entity.provenance.confidence, "supporting_fact_hashes": sorted(fact_hashes_by_id[fid] for fid in entity.provenance.supporting_fact_ids)}` *(excludes `repo_id`, `commit_sha`, `scanner_version`)*.

### 4.2 Ordinal Assignment, Serialization, & Reconstruction
1. **Ordinal Assignment on Save (`knowledge_nodes`)**:
   Every entity type receives contiguous `0`-based `ordinal` values matching its validated snapshot list order:
   - `Repository`: `[snapshot.repository]` -> `ordinal = 0`
   - `Directory`: `enumerate(snapshot.directories)` -> `ordinal = 0..N-1`
   - `Configuration`: `enumerate(snapshot.configurations)` -> `ordinal = 0..N-1`
   - `Dependency`: `enumerate(snapshot.dependencies)` -> `ordinal = 0..N-1`
   - `Framework`: `enumerate(snapshot.frameworks)` -> `ordinal = 0..N-1`
   - `Module`: `enumerate(snapshot.modules)` -> `ordinal = 0..N-1`
   - `Symbol`: `enumerate(snapshot.symbols)` -> `ordinal = 0..N-1` (preserves contiguous module-grouped AST DFS preorder)
2. **Serialization**: Nodes, edges, and resolutions serialize via Pydantic `model_dump_json()`, preserving explicit `None` vs non-`None` optional fields, `FactProvenance` vs `InferenceProvenance` union discrimination, `Literal` values, ordered lists, and nested `TestEvidenceRecord` / metadata structures.
3. **Strict Reconstruction Checks (`load_snapshot`)**:
   - Query each table with deterministic `ORDER BY` (`discovered_files` by `file_path`; `file_fingerprints` by `file_path`; `knowledge_nodes` by `entity_type, ordinal`; `knowledge_edges` by `edge_id`; `import_resolutions` by `observation_id, binding_ordinal`).
   - Verify `[row.ordinal for row in type_rows] == list(range(len(type_rows)))` for every present `entity_type` (even if `validate=False`).
   - Deserialize `payload_json` with Pydantic `model_validate_json()`, wrapping `json.JSONDecodeError` / `ValidationError` into `SnapshotPersistenceError`.
   - Verify **all indexed columns match deserialized payloads**:
     - `knowledge_nodes`: `entity_id`, `entity_type`, `file_path` (`"."` for `Repository`, `dir.path`, `cfg.file_path`, `mod.file_path`, owning module `file_path` for `Symbol`, `None` for `Dependency`/`Framework`), `qualified_name`.
     - `knowledge_edges`: `edge_id`, `relation_type`, `source_id`, `target_id`, `origin == edge.provenance.category`.
     - `import_resolutions`: `resolution_id`, `observation_id`, `binding_ordinal`, `imported_name`, `local_name`, `local_alias`, `source_module_id` (matching owning `ModuleEntity`), `target_kind`, `target_id`, `resolved_symbol_id`.
   - Verify exactly 1 `RepositoryEntity` row exists and `repository_entity.id == snapshot_row.repo_id`.
   - Verify `file_inventory` vs `file_fingerprints` path parity (`{df.path} == {fp.file_path}`) before constructing `RepositorySnapshot`.
   - Construct `RepositorySnapshot(...)` and run `validate_repository_snapshot(snapshot, raise_on_error=True)` when `validate=True`.

---

## 5. Transaction, Conflict, & Deletion Integrity Strategy

1. **Pre-Persistence Validation**: `save_snapshot()` runs `validate_repository_snapshot(snapshot, raise_on_error=True)` when `validate=True` before touching SQLite.
2. **Atomic Write Pipeline** (`async with self._transaction(conn)`):
   - **Conflict handling** (`on_conflict`):
     - `"error"` (default): if `snapshot.id` exists in `repository_snapshots` (or PK `IntegrityError`), raise `DuplicateSnapshotError`.
     - `"ignore"`: if `snapshot.id` exists in `repository_snapshots`, reload the existing persisted snapshot inside the same transaction via `load_snapshot(snapshot.id, validate=True, conn=conn)` and compare `existing == snapshot` AND `existing.model_dump_json() == snapshot.model_dump_json()`. If identical, return the existing `SnapshotSummary`; if **any** snapshot metadata, entity, edge, fingerprint, inventory item, or resolution differs (or if loading/validating the stored row fails), raise `SnapshotPersistenceError`.
     - `"replace"`: if `snapshot.id` exists, call explicit ordered deletion (`_delete_snapshot_rows(conn, snapshot.id)`) inside the same transaction before inserting the replacement snapshot.
   - **Insert order** (satisfies all FK parents before children):
     1. `repository_snapshots`
     2. `discovered_files`
     3. `file_fingerprints`
     4. `knowledge_nodes`
     5. `knowledge_edges`
     6. `import_resolutions`
   - Any failure rolls back the entire transaction automatically (`0` partial rows).
3. **Explicit Safe Snapshot Deletion (`delete_snapshot`)**:
   - Because intra-snapshot endpoint and fingerprint FKs use `ON DELETE RESTRICT`, SQLite's parent cascade cannot safely determine child deletion order on `DELETE FROM repository_snapshots`.
   - Therefore, `_delete_snapshot_rows(conn, snapshot_id)` deletes inside one transaction in strict **leaf-to-root order**:
     1. `DELETE FROM import_resolutions WHERE snapshot_id = :sid`
     2. `DELETE FROM knowledge_edges WHERE snapshot_id = :sid`
     3. `DELETE FROM knowledge_nodes WHERE snapshot_id = :sid`
     4. `DELETE FROM file_fingerprints WHERE snapshot_id = :sid`
     5. `DELETE FROM discovered_files WHERE snapshot_id = :sid`
     6. `DELETE FROM repository_snapshots WHERE id = :sid`
   - Deleting an individual `knowledge_nodes` row referenced by an edge/resolution or a `discovered_files` row referenced by a fingerprint fails with `sqlalchemy.exc.IntegrityError` due to `ON DELETE RESTRICT`.

---

## 6. File-by-File Implementation Breakdown

| File | Action | Responsibilities |
|---|---|---|
| `app/knowledge/hashing.py` | **Create** | `import_observation_hash`, `fact_hash`, `inference_hash` implementing Section 6.1 projections and exclusions. |
| `app/knowledge/db_schema.py` | **Create** | Independent `MetaData`, SQLite DDL tables (`repository_snapshots`, `discovered_files`, `file_fingerprints`, `knowledge_nodes`, `knowledge_edges`, `import_resolutions`, `generated_annotations`), PKs, `UNIQUE`, `CHECK`s, `ON DELETE RESTRICT` endpoint FKs, and indexes. |
| `app/knowledge/sqlite_store.py` | **Create** | `DEFAULT_KNOWLEDGE_DATABASE_URL`, `SQLiteKnowledgeStore`, `SnapshotPersistenceError`, `DuplicateSnapshotError`, `SnapshotSummary`, PRAGMA setup, engine ownership, atomic `save_snapshot`/`load_snapshot`/`get_latest_snapshot`/`list_snapshots`/`delete_snapshot`, strict reconstruction & verification. |
| `tests/unit/test_knowledge_hashing.py` | **Create** | Dedicated unit tests for `import_observation_hash`, all 6 `FACT` `fact_hash` projections, and `inference_hash` stability & invalidation. |
| `tests/unit/test_knowledge_sqlite_store.py` | **Create** | Async persistence, integrity, FK restriction, conflict, rollback, reopening, and corruption tests. |

**Existing files modified**: **None** (`app/config/settings.py`, `app/models/db_models.py`, `app/database/`, `app/knowledge/schema.py`, and M2B.2 modules untouched).

---

## 7. Testing Plan

1. **Canonical Hashing Tests (`tests/unit/test_knowledge_hashing.py`)**:
   - Exact projection tests for `ImportObservation`, `RepositoryEntity`, `DirectoryEntity`, `ModuleEntity`, `SymbolEntity`, `ConfigurationEntity`, `DependencyEntity`, and `FrameworkEntity` (combining `DependencyEntity` + `ImportObservation` supporting facts).
   - Verify invariance to excluded fields (`commit_sha`, `scanner_version`, `root_path`, `size_bytes`, `line_count`, `start_line`/`end_line`, `obs.line_number`, `roles`, `test_framework`, `known_import_roots`) vs sensitivity to semantic field changes and list order (`parameters`, `bases`, `decorators`).

2. **Persistence & Integrity Tests (`tests/unit/test_knowledge_sqlite_store.py`)**:
   - **Full round-trip & DB reopen**: Save complex repo snapshot, dispose store, reopen fresh `SQLiteKnowledgeStore` on same file, `load_snapshot`, verify `loaded == snap` and `loaded.model_dump_json() == snap.model_dump_json()`.
   - **Empty & docs-only repositories**: Exact round-trip with empty collections.
   - **Large snapshot**: ~100 modules / ~1,000+ symbols & edges persisted atomically and reconstructed in exact AST DFS preorder.
   - **Constructor & engine ownership**: Reject both `database_url` and `engine`; reject `echo=True` with external `engine`; verify `dispose()` preserves external caller engine and disposes internal engine; verify in-memory `:memory:` works cleanly.
   - **FK restriction & missing targets**: Individual `DELETE` on referenced `knowledge_nodes` or `discovered_files` row raises `IntegrityError`; raw `INSERT` of dangling `knowledge_edges` / `file_fingerprints` / `import_resolutions` raises `IntegrityError`.
   - **Full snapshot deletion**: `delete_snapshot(sid)` removes all child rows cleanly inside one transaction without affecting other snapshots.
   - **Duplicate snapshots & strict `ignore`**: `on_conflict="error"` raises `DuplicateSnapshotError`; `on_conflict="ignore"` succeeds on exact equivalent snapshot and raises `SnapshotPersistenceError` when same `snapshot.id` has altered persisted content or metadata; `on_conflict="replace"` atomically replaces.
   - **Rollback**: Mid-transaction error (e.g. failure on `import_resolutions`) leaves 0 rows across all tables for that snapshot.
   - **Partial DB corruption**: Corrupted `payload_json`, SQL column vs JSON mismatch (`repo_id`, `source_id`, `file_path`, gapped `ordinal`), missing fingerprint/inventory parity, or deleted `DEFINES` edge fail loudly (`SnapshotPersistenceError` / `GraphValidationError`).
   - **Query & determinism**: `list_snapshots` and `get_latest_snapshot` ordering across multiple commits/repos.

---

## 8. Risks, Trade-offs, & Unresolved Questions

- **Trade-offs**:
  1. Strict `on_conflict="ignore"` reloads and compares the full persisted graph (`existing == snapshot`), favoring exact correctness over skipping reads when duplicate IDs are saved.
  2. Keeping `ImportObservation` embedded inside `ModuleEntity.payload_json` follows Section 10 cleanly, relying on `validate_repository_snapshot()` rather than a SQL FK for `observation_id` existence.
  3. Keeping `knowledge_edges` and `import_resolutions` endpoint FKs untyped against `entity_type` avoids polymorphic FK complexity, delegating relation endpoint typing cleanly to `validator.py`.
- **Remaining Unresolved Questions**: None (all architectural questions resolved per review).

---

## 9. Recommended Implementation Milestones

1. **M2C.1 — Canonical Hashing & SQLite DDL Schema**:
   - Implement `app/knowledge/hashing.py` + `tests/unit/test_knowledge_hashing.py`.
   - Implement `app/knowledge/db_schema.py` (`MetaData`, all tables, composite `ON DELETE RESTRICT` FKs, `CHECK` constraints, indexes).
2. **M2C.2 — Core Store & Transaction Integrity**:
   - Implement `app/knowledge/sqlite_store.py` (`SQLiteKnowledgeStore`, constructor/engine ownership checks, PRAGMA & WAL init, atomic `save_snapshot`, strict `on_conflict="ignore"`, leaf-to-root `delete_snapshot`, strict `load_snapshot`, `get_latest_snapshot`, `list_snapshots`).
3. **M2C.3 — Exhaustive Verification**:
   - Implement `tests/unit/test_knowledge_sqlite_store.py` covering every integrity, rollback, FK restriction, reopening, and corruption scenario, and run the full isolated repository test suite.
