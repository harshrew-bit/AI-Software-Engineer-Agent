"""Comprehensive unit and integration test suite for SQLiteKnowledgeStore (M2C.2b)."""

from __future__ import annotations

import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List
from unittest.mock import patch

import pytest
from sqlalchemy import delete, event, insert, select, text, update
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from app.knowledge.builder import KnowledgeGraphBuilder, build_repository_snapshot
from app.knowledge.db_schema import (
    discovered_files_table,
    file_fingerprints_table,
    generated_annotations_table,
    import_resolutions_table,
    knowledge_edges_table,
    knowledge_metadata,
    knowledge_nodes_table,
    repository_snapshots_table,
)
from app.knowledge.hashing import (
    SNAPSHOT_GRAPH_DIGEST_VERSION,
    compute_snapshot_graph_digest,
    fact_hash,
    import_observation_hash,
    inference_hash,
)
from app.knowledge.schema import (
    FactProvenance,
    ImportResolution,
    InferenceProvenance,
    RepositorySnapshot,
)
from app.knowledge.sqlite_store import (
    DEFAULT_KNOWLEDGE_DATABASE_URL,
    DuplicateSnapshotError,
    SQLiteKnowledgeStore,
    SnapshotPersistenceError,
)
from app.knowledge.validator import GraphValidationError


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_committed_repo(
    repo: Path,
    remote_url: str = "https://github.com/example/knowledge-store-demo.git",
) -> str:
    _git(repo, "init")
    _git(repo, "config", "user.email", "ci@example.com")
    _git(repo, "config", "user.name", "CI Runner")
    _git(repo, "remote", "add", "origin", remote_url)
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial commit")
    return _git(repo, "rev-parse", "HEAD")


def _build_complex_snapshot(
    tmp_path: Path,
    name: str = "complex_repo",
    remote_url: str = "https://github.com/example/knowledge-store-demo.git",
) -> RepositorySnapshot:
    repo = tmp_path / name
    (repo / "app" / "sub").mkdir(parents=True)
    (repo / "tests").mkdir()

    (repo / "README.md").write_text("# Complex Knowledge Store Demo\n", encoding="utf-8")
    (repo / "logo.bin").write_bytes(b"\x00\x01\x02\x03PNG")
    (repo / "setup.py").write_text(
        "from setuptools import setup\nsetup(name='demo', install_requires=['uvicorn>=0.29'])\n",
        encoding="utf-8",
    )
    (repo / "pyproject.toml").write_text(
        '[project]\nname = "demo"\nversion = "0.2.0"\n'
        'dependencies = ["fastapi>=0.110", "scikit-learn>=1.4", "pillow>=10.0", "google-genai>=1.0", "google-auth>=2.0"]\n',
        encoding="utf-8",
    )
    (repo / "entry.py").write_text("import os\n", encoding="utf-8")
    (repo / "app" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "app" / "sub" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "app" / "calc.py").write_text(
        '"""Core calculator module."""\n'
        "from fastapi import FastAPI\n"
        "import sklearn, PIL\n"
        "import google\n"
        "import missing_lib\n"
        "\n"
        "class Calculator:\n"
        '    """Calculator class."""\n'
        "    def add(self, a: int, b: int) -> int:\n"
        "        def inner() -> int:\n"
        "            return a + b\n"
        "        return inner()\n"
        "\n"
        "def helper(flag: bool) -> int:\n"
        "    if flag:\n"
        "        def branch_fn() -> int:\n"
        "            return 1\n"
        "        return branch_fn()\n"
        "    def branch_fn() -> int:\n"
        "        return 2\n"
        "    return branch_fn()\n",
        encoding="utf-8",
    )
    (repo / "app" / "other.py").write_text("VALUE = 1\n", encoding="utf-8")
    (repo / "app" / "broken.py").write_text("def broken(:\n    pass\n", encoding="utf-8")
    (repo / "tests" / "test_calc.py").write_text(
        "import pytest\n"
        "from app.calc import Calculator, Calculator as CalcAlias, missing_sym\n"
        "import app.other\n"
        "\n"
        "@pytest.fixture\n"
        "def sample_value():\n"
        "    return 1\n"
        "\n"
        "def test_calculator_paths(sample_value):\n"
        "    c = Calculator()\n"
        "    CalcAlias()\n"
        "    c.add(sample_value, 2)\n"
        "    _ = app.other\n",
        encoding="utf-8",
    )
    _init_committed_repo(repo, remote_url=remote_url)
    return KnowledgeGraphBuilder().build(repo)


def _snapshot_table_counts(sync_conn: Any, snapshot_id: str) -> dict[str, int]:
    tables = (
        ("repository_snapshots", repository_snapshots_table, repository_snapshots_table.c.id),
        ("discovered_files", discovered_files_table, discovered_files_table.c.snapshot_id),
        ("file_fingerprints", file_fingerprints_table, file_fingerprints_table.c.snapshot_id),
        ("knowledge_nodes", knowledge_nodes_table, knowledge_nodes_table.c.snapshot_id),
        ("knowledge_edges", knowledge_edges_table, knowledge_edges_table.c.snapshot_id),
        ("import_resolutions", import_resolutions_table, import_resolutions_table.c.snapshot_id),
    )
    counts: dict[str, int] = {}
    for name, tbl, col in tables:
        rows = sync_conn.execute(select(tbl).where(col == snapshot_id)).all()
        counts[name] = len(rows)
    return counts


# ---------------------------------------------------------------------------
# A. Round-trip and reconstruction
# ---------------------------------------------------------------------------


async def test_roundtrip_complex_snapshot_persist_reopen_and_hashes(tmp_path: Path) -> None:
    """Complex RepositorySnapshot round-trips identically before and after store reopen."""
    snapshot = _build_complex_snapshot(tmp_path)
    assert {r.target_kind for r in snapshot.import_resolutions} == {
        "internal_module",
        "stdlib",
        "external_dependency",
        "ambiguous",
        "unresolved",
    }
    assert {e.relation_type for e in snapshot.edges} == {
        "CONTAINS",
        "DEFINES",
        "IMPORTS",
        "DECLARES",
        "USES_FRAMEWORK",
        "TESTS",
    }

    db_path = tmp_path / "knowledge" / "store.db"
    db_url = f"sqlite+aiosqlite:///{db_path}"

    async with SQLiteKnowledgeStore(db_url) as store:
        summary = await store.save_snapshot(snapshot)
        assert summary.id == snapshot.id
        assert summary.repo_id == snapshot.repository.id
        assert summary.commit_sha == snapshot.commit_sha
        assert summary.content_fingerprint == snapshot.content_fingerprint
        assert summary.schema_version == snapshot.schema_version
        assert summary.scanner_version == snapshot.scanner_version
        assert summary.created_at.tzinfo == timezone.utc

        # Verify SQLite PRAGMA & WAL setup and reserved empty generated_annotations table
        async with store.engine.connect() as conn:
            assert (await conn.execute(text("PRAGMA journal_mode"))).scalar_one() == "wal"
            assert (await conn.execute(text("PRAGMA foreign_keys"))).scalar_one() == 1
            assert (await conn.execute(text("PRAGMA busy_timeout"))).scalar_one() == 5000
            assert (await conn.execute(text("PRAGMA synchronous"))).scalar_one() == 1
            assert (await conn.execute(select(generated_annotations_table))).all() == []

            # Verify canonical content_hash values stored in knowledge_nodes
            node_rows = (
                await conn.execute(
                    select(knowledge_nodes_table).where(
                        knowledge_nodes_table.c.snapshot_id == snapshot.id
                    )
                )
            ).mappings().all()
            hashes_by_id = {row["entity_id"]: row["content_hash"] for row in node_rows}

            fact_hashes: dict[str, str] = {}
            for entity in (
                snapshot.repository,
                *snapshot.directories,
                *snapshot.configurations,
                *snapshot.dependencies,
                *snapshot.modules,
                *snapshot.symbols,
            ):
                expected = fact_hash(entity)
                fact_hashes[entity.id] = expected
                assert hashes_by_id[entity.id] == expected
            for mod in snapshot.modules:
                for obs in mod.import_observations:
                    fact_hashes[obs.id] = import_observation_hash(obs)
            for fw in snapshot.frameworks:
                assert hashes_by_id[fw.id] == inference_hash(fw, fact_hashes)

        loaded = await store.load_snapshot(snapshot.id)
        assert loaded is not None
        assert loaded == snapshot
        assert loaded.model_dump_json() == snapshot.model_dump_json()

    # Reopen a fresh store against the same SQLite database file
    reopened = SQLiteKnowledgeStore(db_url)
    await reopened.initialize()
    try:
        reloaded = await reopened.load_snapshot(snapshot.id)
        assert reloaded is not None
        assert reloaded == snapshot
        assert reloaded.model_dump_json() == snapshot.model_dump_json()
    finally:
        await reopened.dispose()


async def test_roundtrip_empty_and_docs_only_repositories(tmp_path: Path) -> None:
    """Empty and documentation-only repositories persist and reconstruct with zero data loss."""
    empty_repo = tmp_path / "empty_repo"
    empty_repo.mkdir()
    empty_snap = build_repository_snapshot(empty_repo)

    docs_repo = tmp_path / "docs_repo"
    (docs_repo / "docs" / "guides").mkdir(parents=True)
    (docs_repo / "README.md").write_text("# Docs Only\n", encoding="utf-8")
    (docs_repo / "docs" / "guides" / "intro.rst").write_text("Intro\n=====\n", encoding="utf-8")
    (docs_repo / "diagram.bin").write_bytes(b"\x00\x02\x03")
    docs_snap = build_repository_snapshot(docs_repo)

    assert empty_snap.modules == []
    assert docs_snap.modules == []
    assert len(docs_snap.directories) == 2

    db_url = f"sqlite+aiosqlite:///{tmp_path / 'empty_docs.db'}"
    async with SQLiteKnowledgeStore(db_url) as s1:
        await s1.save_snapshot(empty_snap)
        await s1.save_snapshot(docs_snap)

    async with SQLiteKnowledgeStore(db_url) as s2:
        loaded_empty = await s2.load_snapshot(empty_snap.id)
        loaded_docs = await s2.load_snapshot(docs_snap.id)
        assert loaded_empty == empty_snap
        assert loaded_empty is not None
        assert loaded_empty.model_dump_json() == empty_snap.model_dump_json()
        assert loaded_docs == docs_snap
        assert loaded_docs is not None
        assert loaded_docs.model_dump_json() == docs_snap.model_dump_json()


async def test_roundtrip_large_snapshot_preserves_module_grouping_and_dfs_preorder(
    tmp_path: Path,
) -> None:
    """Large ~100-module / 1,000+ symbol+edge snapshot persists atomically and preserves DFS order."""
    repo = tmp_path / "large_repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "__init__.py").write_text("", encoding="utf-8")

    # 100+ modules total (__init__.py + mod_000..mod_099), 11 symbols per module -> 1,100 symbols & >= 1,100 DEFINES edges
    for i in range(100):
        pkg_sub = repo / "pkg" / f"grp_{i // 10}"
        pkg_sub.mkdir(exist_ok=True)
        (pkg_sub / "__init__.py").write_text("", encoding="utf-8")
        mod_file = pkg_sub / f"mod_{i:03d}.py"
        mod_file.write_text(
            f"class Service{i}:\n"
            "    def m1(self) -> int:\n"
            "        def inner_a() -> int:\n"
            "            return 1\n"
            "        return inner_a()\n"
            "    def m2(self) -> int:\n"
            "        return 2\n"
            "    def m3(self) -> int:\n"
            "        return 6\n"
            "    class Nested:\n"
            "        def nm(self) -> int:\n"
            "            return 3\n"
            "def fn_top() -> int:\n"
            "    def fn_nested() -> int:\n"
            "        return 4\n"
            "    return fn_nested()\n"
            "async def fn_async() -> int:\n"
            "    return 5\n"
            "def fn_tail() -> int:\n"
            "    return 7\n",
            encoding="utf-8",
        )

    snapshot = build_repository_snapshot(repo)
    assert len(snapshot.modules) >= 100
    assert len(snapshot.symbols) >= 1000
    assert len(snapshot.edges) >= 1000

    db_url = f"sqlite+aiosqlite:///{tmp_path / 'large.db'}"
    async with SQLiteKnowledgeStore(db_url) as store:
        await store.save_snapshot(snapshot)

    async with SQLiteKnowledgeStore(db_url) as reopened:
        loaded = await reopened.load_snapshot(snapshot.id)
        assert loaded is not None
        assert loaded == snapshot
        assert loaded.model_dump_json() == snapshot.model_dump_json()
        assert [s.id for s in loaded.symbols] == [s.id for s in snapshot.symbols]
        assert [m.id for m in loaded.modules] == [m.id for m in snapshot.modules]


# ---------------------------------------------------------------------------
# B. Constructor and engine ownership
# ---------------------------------------------------------------------------


async def test_constructor_validation_and_engine_ownership_and_in_memory_isolation(
    tmp_path: Path,
) -> None:
    """Validate constructor guards, internal vs external engine disposal, pool PRAGMAs, and :memory: isolation."""
    snap = _build_complex_snapshot(tmp_path)

    ext_db = tmp_path / "ext_owned.db"
    ext_engine = create_async_engine(f"sqlite+aiosqlite:///{ext_db}")

    try:
        # Both database_url and engine rejected
        with pytest.raises(ValueError, match="not both"):
            SQLiteKnowledgeStore("sqlite+aiosqlite:///:memory:", engine=ext_engine)

        # echo=True with external engine rejected
        with pytest.raises(ValueError, match="echo"):
            SQLiteKnowledgeStore(engine=ext_engine, echo=True)

        # Default constructor configuration is valid without initializing ./data/knowledge.db
        default_store = SQLiteKnowledgeStore()
        assert default_store.owns_engine is True
        assert str(default_store.engine.url) == str(DEFAULT_KNOWLEDGE_DATABASE_URL.replace("./", "")) or (
            "knowledge.db" in str(default_store.engine.url)
        )
        await default_store.dispose()

        # Internally owned engine closes its pooled connections when store.dispose() runs
        int_db = tmp_path / "internal_owned.db"
        int_store = SQLiteKnowledgeStore(f"sqlite+aiosqlite:///{int_db}")
        assert int_store.owns_engine is True
        closed_internal: List[int] = []
        event.listen(
            int_store.engine.sync_engine,
            "close",
            lambda dbapi_conn, conn_record: closed_internal.append(1),
        )
        await int_store.initialize()
        await int_store.save_snapshot(snap)
        assert len(closed_internal) == 0
        await int_store.dispose()
        assert len(closed_internal) >= 1

        # Pre-warm external pool connection BEFORE constructing SQLiteKnowledgeStore(engine=ext_engine)
        async with ext_engine.connect() as warm_conn:
            assert (await warm_conn.execute(text("PRAGMA foreign_keys"))).scalar_one() == 0

        closed_external: List[int] = []
        event.listen(
            ext_engine.sync_engine,
            "close",
            lambda dbapi_conn, conn_record: closed_external.append(1),
        )

        ext_store_a = SQLiteKnowledgeStore(engine=ext_engine)
        ext_store_b = SQLiteKnowledgeStore(engine=ext_engine)
        assert ext_store_a.owns_engine is False
        assert ext_store_b.owns_engine is False
        await ext_store_a.initialize()

        # Previously pooled connection receives foreign_keys=ON via checkout listener
        async with ext_engine.connect() as checked_conn:
            assert (await checked_conn.execute(text("PRAGMA foreign_keys"))).scalar_one() == 1
            assert (await checked_conn.execute(text("PRAGMA busy_timeout"))).scalar_one() == 5000
            assert (await checked_conn.execute(text("PRAGMA synchronous"))).scalar_one() == 1

        # dispose() on external store does NOT dispose or close caller-owned engine connections
        await ext_store_a.dispose()
        assert len(closed_external) == 0
        async with ext_engine.connect() as still_alive_conn:
            assert (await still_alive_conn.execute(text("SELECT 1"))).scalar_one() == 1

        await ext_store_b.save_snapshot(snap)
        assert await ext_store_b.load_snapshot(snap.id) == snap
        await ext_store_b.dispose()
    finally:
        await ext_engine.dispose()

    # Independent in-memory engines work and do not share state
    async with SQLiteKnowledgeStore("sqlite+aiosqlite:///:memory:") as mem_a:
        async with SQLiteKnowledgeStore("sqlite+aiosqlite:///:memory:") as mem_b:
            await mem_a.save_snapshot(snap)
            assert await mem_a.load_snapshot(snap.id) == snap
            assert await mem_b.load_snapshot(snap.id) is None
            assert await mem_b.list_snapshots() == []


# ---------------------------------------------------------------------------
# C. Foreign-key integrity
# ---------------------------------------------------------------------------


async def test_foreign_key_restrict_and_dangling_inserts_fail(tmp_path: Path) -> None:
    """Verify ON DELETE RESTRICT and composite FK enforcement on raw SQL operations."""
    snap = _build_complex_snapshot(tmp_path)
    db_url = f"sqlite+aiosqlite:///{tmp_path / 'fk_test.db'}"

    async with SQLiteKnowledgeStore(db_url) as store:
        await store.save_snapshot(snap)
        mod = snap.modules[0]
        sym = snap.symbols[0]
        fp = snap.file_fingerprints[0]
        edge = snap.edges[0]
        res = snap.import_resolutions[0]

        # Deleting a referenced knowledge_nodes row individually violates ON DELETE RESTRICT
        async with store.engine.connect() as conn:
            await conn.execute(text("PRAGMA foreign_keys = ON"))
            with pytest.raises(IntegrityError):
                await conn.execute(
                    delete(knowledge_nodes_table).where(
                        knowledge_nodes_table.c.snapshot_id == snap.id,
                        knowledge_nodes_table.c.entity_id == sym.id,
                    )
                )
            await conn.rollback()

            # Deleting a referenced discovered_files row individually violates ON DELETE RESTRICT
            with pytest.raises(IntegrityError):
                await conn.execute(
                    delete(discovered_files_table).where(
                        discovered_files_table.c.snapshot_id == snap.id,
                        discovered_files_table.c.file_path == fp.file_path,
                    )
                )
            await conn.rollback()

            # Raw INSERT of knowledge_edge with dangling endpoint fails FK check
            with pytest.raises(IntegrityError):
                await conn.execute(
                    insert(knowledge_edges_table),
                    {
                        "snapshot_id": snap.id,
                        "edge_id": "edge:dangling",
                        "relation_type": "CONTAINS",
                        "source_id": snap.repository.id,
                        "target_id": "node:does-not-exist",
                        "origin": "FACT",
                        "payload_json": edge.model_dump_json(),
                    },
                )
            await conn.rollback()

            # Raw INSERT of file_fingerprints referencing non-existent discovered_file fails FK check
            with pytest.raises(IntegrityError):
                await conn.execute(
                    insert(file_fingerprints_table),
                    {
                        "snapshot_id": snap.id,
                        "file_path": "ghost/missing.py",
                        "size_bytes": 10,
                        "content_status": "hashed",
                        "file_sha256": "a" * 64,
                    },
                )
            await conn.rollback()

            # Raw INSERT of import_resolutions with dangling source_module_id / target_id / resolved_symbol_id fails FK check
            with pytest.raises(IntegrityError):
                await conn.execute(
                    insert(import_resolutions_table),
                    {
                        "snapshot_id": snap.id,
                        "resolution_id": "res:dangling-src",
                        "observation_id": res.observation_id,
                        "binding_ordinal": 999,
                        "imported_name": "x",
                        "local_name": "x",
                        "local_alias": None,
                        "source_module_id": "mod:missing",
                        "target_kind": "stdlib",
                        "target_id": None,
                        "resolved_symbol_id": None,
                        "payload_json": res.model_dump_json(),
                    },
                )
            await conn.rollback()

            with pytest.raises(IntegrityError):
                await conn.execute(
                    insert(import_resolutions_table),
                    {
                        "snapshot_id": snap.id,
                        "resolution_id": "res:dangling-target",
                        "observation_id": res.observation_id,
                        "binding_ordinal": 998,
                        "imported_name": "x",
                        "local_name": "x",
                        "local_alias": None,
                        "source_module_id": mod.id,
                        "target_kind": "internal_module",
                        "target_id": "mod:missing",
                        "resolved_symbol_id": None,
                        "payload_json": res.model_dump_json(),
                    },
                )
            await conn.rollback()

            with pytest.raises(IntegrityError):
                await conn.execute(
                    insert(import_resolutions_table),
                    {
                        "snapshot_id": snap.id,
                        "resolution_id": "res:dangling-sym",
                        "observation_id": res.observation_id,
                        "binding_ordinal": 997,
                        "imported_name": "x",
                        "local_name": "x",
                        "local_alias": None,
                        "source_module_id": mod.id,
                        "target_kind": "internal_module",
                        "target_id": mod.id,
                        "resolved_symbol_id": "sym:missing",
                        "payload_json": res.model_dump_json(),
                    },
                )
            await conn.rollback()


# ---------------------------------------------------------------------------
# D. Snapshot deletion
# ---------------------------------------------------------------------------


async def test_delete_snapshot_selective_nonexistent_and_atomic_on_error(tmp_path: Path) -> None:
    """Deleting one snapshot removes all its child rows without affecting siblings and rolls back on failure."""
    snap_a = _build_complex_snapshot(
        tmp_path,
        name="repo_a",
        remote_url="https://github.com/example/repo-a.git",
    )
    snap_b = _build_complex_snapshot(
        tmp_path,
        name="repo_b",
        remote_url="https://github.com/example/repo-b.git",
    )
    assert snap_a.id != snap_b.id

    db_url = f"sqlite+aiosqlite:///{tmp_path / 'delete_test.db'}"
    async with SQLiteKnowledgeStore(db_url) as store:
        await store.save_snapshot(snap_a)
        await store.save_snapshot(snap_b)

        assert await store.delete_snapshot(snap_a.id) is True
        assert await store.delete_snapshot(snap_a.id) is False
        assert await store.delete_snapshot("snap:does-not-exist") is False
        assert await store.load_snapshot(snap_a.id) is None

        # Verify zero remaining rows for snap_a across all 6 snapshot-owned tables
        async with store.engine.connect() as conn:
            counts_a = await conn.run_sync(_snapshot_table_counts, snap_a.id)
            counts_b = await conn.run_sync(_snapshot_table_counts, snap_b.id)
        assert all(count == 0 for count in counts_a.values())
        assert all(count > 0 for count in counts_b.values())
        assert await store.load_snapshot(snap_b.id) == snap_b

        # Inject failure partway through deletion when DELETE reaches repository_snapshots
        # after child tables (import_resolutions..discovered_files) have been deleted.
        def _fail_root_delete(conn, clauseelement, multiparams, params, execution_options):
            if (
                getattr(clauseelement, "is_delete", False)
                and getattr(clauseelement, "table", None) is repository_snapshots_table
            ):
                raise RuntimeError("injected failure deleting repository_snapshots")

        event.listen(store.engine.sync_engine, "before_execute", _fail_root_delete)
        try:
            with pytest.raises(RuntimeError, match="injected failure deleting repository_snapshots"):
                await store.delete_snapshot(snap_b.id)
        finally:
            event.remove(store.engine.sync_engine, "before_execute", _fail_root_delete)

        # Verify entire delete rolled back atomically: snap_b rows and reload remain completely intact
        async with store.engine.connect() as conn:
            counts_b_after = await conn.run_sync(_snapshot_table_counts, snap_b.id)
        assert counts_b_after == counts_b
        assert await store.load_snapshot(snap_b.id) == snap_b


# ---------------------------------------------------------------------------
# E. Conflict handling
# ---------------------------------------------------------------------------


async def test_conflict_error_ignore_and_replace_modes(tmp_path: Path) -> None:
    """Verify error, strict semantic ignore, and atomic replace conflict behaviors."""
    snap = _build_complex_snapshot(tmp_path)
    db_url = f"sqlite+aiosqlite:///{tmp_path / 'conflicts.db'}"

    async with SQLiteKnowledgeStore(db_url) as store:
        summary_orig = await store.save_snapshot(snap)

        # on_conflict="error"
        with pytest.raises(DuplicateSnapshotError):
            await store.save_snapshot(snap, on_conflict="error")
        assert await store.load_snapshot(snap.id) == snap

        # Unrelated CHECK constraint failure (validate=False) must NOT become DuplicateSnapshotError
        bad_fp_snap = snap.model_copy(update={"id": f"{snap.id}:invalid-fp"})
        bad_fp_snap.__dict__["content_fingerprint"] = "too-short"
        with pytest.raises(SnapshotPersistenceError) as exc_info:
            await store.save_snapshot(bad_fp_snap, on_conflict="error", validate=False)
        assert not isinstance(exc_info.value, DuplicateSnapshotError)
        assert isinstance(exc_info.value.__cause__, IntegrityError)
        assert await store.load_snapshot(bad_fp_snap.id) is None

        # on_conflict="ignore" with an exactly equivalent snapshot
        summary_ignored = await store.save_snapshot(snap, on_conflict="ignore")
        assert summary_ignored == summary_orig
        assert await store.load_snapshot(snap.id) == snap

        # on_conflict="ignore" rejects changed repository metadata
        meta_changed = snap.model_copy(update={"scanner_version": "9.9.9"})
        with pytest.raises(SnapshotPersistenceError) as meta_exc:
            await store.save_snapshot(meta_changed, on_conflict="ignore", validate=False)
        assert not isinstance(meta_exc.value, DuplicateSnapshotError)

        repo_name_changed = snap.model_copy(
            update={"repository": snap.repository.model_copy(update={"name": "altered-name"})}
        )
        with pytest.raises(SnapshotPersistenceError):
            await store.save_snapshot(repo_name_changed, on_conflict="ignore", validate=False)

        # on_conflict="ignore" rejects changed entity content
        mutated_mod = snap.modules[0].model_copy(update={"docstring": "Changed docstring"})
        entity_changed = snap.model_copy(update={"modules": [mutated_mod, *snap.modules[1:]]})
        with pytest.raises(SnapshotPersistenceError):
            await store.save_snapshot(entity_changed, on_conflict="ignore", validate=False)

        # on_conflict="ignore" rejects changed edge content
        mutated_edge = snap.edges[0].model_copy(
            update={"metadata": {**snap.edges[0].metadata, "tampered": True}}
        )
        edge_changed = snap.model_copy(update={"edges": [mutated_edge, *snap.edges[1:]]})
        with pytest.raises(SnapshotPersistenceError):
            await store.save_snapshot(edge_changed, on_conflict="ignore", validate=False)

        # on_conflict="ignore" rejects changed file inventory / fingerprint data
        inv_changed_item = snap.file_inventory[0].model_copy(
            update={"is_test_file": not snap.file_inventory[0].is_test_file}
        )
        inv_changed = snap.model_copy(
            update={"file_inventory": [inv_changed_item, *snap.file_inventory[1:]]}
        )
        with pytest.raises(SnapshotPersistenceError):
            await store.save_snapshot(inv_changed, on_conflict="ignore", validate=False)

        fp_changed_item = snap.file_fingerprints[0].model_copy(update={"size_bytes": 999999})
        fp_changed = snap.model_copy(
            update={"file_fingerprints": [fp_changed_item, *snap.file_fingerprints[1:]]}
        )
        with pytest.raises(SnapshotPersistenceError):
            await store.save_snapshot(fp_changed, on_conflict="ignore", validate=False)

        # on_conflict="ignore" rejects changed import-resolution data
        res_changed_item = snap.import_resolutions[0].model_copy(update={"local_alias": "alias_x"})
        res_changed = snap.model_copy(
            update={"import_resolutions": [res_changed_item, *snap.import_resolutions[1:]]}
        )
        with pytest.raises(SnapshotPersistenceError):
            await store.save_snapshot(res_changed, on_conflict="ignore", validate=False)

        # on_conflict="replace" atomically replaces snapshot and removes orphaned child rows
        replaced_repo = snap.repository.model_copy(update={"default_branch": "develop"})
        replaced_snap = snap.model_copy(
            update={
                "repository": replaced_repo,
                "frameworks": [],
                "edges": [e for e in snap.edges if e.relation_type != "USES_FRAMEWORK"],
            }
        )
        await store.save_snapshot(replaced_snap, on_conflict="replace", validate=False)
        loaded_replaced = await store.load_snapshot(snap.id, validate=False)
        assert loaded_replaced == replaced_snap
        assert loaded_replaced is not None
        assert loaded_replaced.frameworks == []
        async with store.engine.connect() as conn:
            fw_rows = (
                await conn.execute(
                    select(knowledge_nodes_table).where(
                        knowledge_nodes_table.c.snapshot_id == snap.id,
                        knowledge_nodes_table.c.entity_type == "Framework",
                    )
                )
            ).all()
        assert fw_rows == []

        # Corrupted existing persisted row must fail loudly under on_conflict="ignore"
        # Intentional raw SQL corruption: break JSON payload of Repository node directly in SQLite.
        async with store.engine.begin() as conn:
            await conn.execute(
                update(knowledge_nodes_table)
                .where(
                    knowledge_nodes_table.c.snapshot_id == snap.id,
                    knowledge_nodes_table.c.entity_type == "Repository",
                )
                .values(payload_json="{not-valid-json")
            )
        with pytest.raises(SnapshotPersistenceError):
            await store.save_snapshot(replaced_snap, on_conflict="ignore", validate=False)


# ---------------------------------------------------------------------------
# F. Transaction rollback
# ---------------------------------------------------------------------------


async def test_save_snapshot_rolls_back_all_tables_on_import_resolution_failure(
    tmp_path: Path,
) -> None:
    """Injected failure during import_resolutions INSERT leaves zero orphan rows across all 6 tables."""
    snap = _build_complex_snapshot(tmp_path)
    assert len(snap.import_resolutions) > 0
    db_url = f"sqlite+aiosqlite:///{tmp_path / 'rollback.db'}"

    async with SQLiteKnowledgeStore(db_url) as store:
        seen_tables: List[str] = []

        def _fail_on_import_resolutions(conn, clauseelement, multiparams, params, execution_options):
            if getattr(clauseelement, "is_insert", False):
                tbl = getattr(clauseelement, "table", None)
                if tbl is not None:
                    seen_tables.append(tbl.name)
                if tbl is import_resolutions_table:
                    raise RuntimeError("injected import_resolutions insert failure")

        event.listen(store.engine.sync_engine, "before_execute", _fail_on_import_resolutions)
        try:
            with pytest.raises(RuntimeError, match="injected import_resolutions insert failure"):
                await store.save_snapshot(snap)
        finally:
            event.remove(store.engine.sync_engine, "before_execute", _fail_on_import_resolutions)

        # Confirm parent and earlier child inserts actually executed before failure was raised
        assert "repository_snapshots" in seen_tables
        assert "discovered_files" in seen_tables
        assert "file_fingerprints" in seen_tables
        assert "knowledge_nodes" in seen_tables
        assert "knowledge_edges" in seen_tables
        assert "import_resolutions" in seen_tables

        # Verify complete atomic rollback across all 6 tables
        async with store.engine.connect() as conn:
            counts = await conn.run_sync(_snapshot_table_counts, snap.id)
        assert counts == {
            "repository_snapshots": 0,
            "discovered_files": 0,
            "file_fingerprints": 0,
            "knowledge_nodes": 0,
            "knowledge_edges": 0,
            "import_resolutions": 0,
        }
        assert await store.load_snapshot(snap.id) is None


async def test_replace_snapshot_rolls_back_preserving_original_on_insert_failure(
    tmp_path: Path,
) -> None:
    """Injected failure mid-replace rolls back deletion + partial inserts, keeping original intact."""
    orig_snap = _build_complex_snapshot(tmp_path, name="replace_rollback_repo")
    replacement_snap = orig_snap.model_copy(
        update={
            "repository": orig_snap.repository.model_copy(
                update={
                    "name": "renamed-replacement-repo",
                    "default_branch": "develop",
                }
            )
        }
    )
    assert replacement_snap.id == orig_snap.id
    assert replacement_snap != orig_snap

    db_url = f"sqlite+aiosqlite:///{tmp_path / 'replace_rollback.db'}"
    async with SQLiteKnowledgeStore(db_url) as store:
        await store.save_snapshot(orig_snap)
        async with store.engine.connect() as conn:
            counts_before = await conn.run_sync(_snapshot_table_counts, orig_snap.id)

        seen_events: List[str] = []

        def _fail_after_replace_delete(conn, clauseelement, multiparams, params, execution_options):
            if getattr(clauseelement, "is_delete", False):
                tbl = getattr(clauseelement, "table", None)
                if tbl is not None:
                    seen_events.append(f"DELETE:{tbl.name}")
            elif getattr(clauseelement, "is_insert", False):
                tbl = getattr(clauseelement, "table", None)
                if tbl is not None:
                    seen_events.append(f"INSERT:{tbl.name}")
                if tbl is knowledge_nodes_table:
                    raise RuntimeError("injected failure during replacement node insert")

        event.listen(store.engine.sync_engine, "before_execute", _fail_after_replace_delete)
        try:
            with pytest.raises(RuntimeError, match="injected failure during replacement node insert"):
                await store.save_snapshot(
                    replacement_snap,
                    on_conflict="replace",
                    validate=True,
                )
        finally:
            event.remove(store.engine.sync_engine, "before_execute", _fail_after_replace_delete)

        # Confirm replacement had deleted original rows and begun re-inserting before failure
        assert "DELETE:repository_snapshots" in seen_events
        assert "INSERT:repository_snapshots" in seen_events
        assert "INSERT:knowledge_nodes" in seen_events

        # Original snapshot must still load identically with zero partial replacement data
        loaded = await store.load_snapshot(orig_snap.id, validate=True)
        assert loaded is not None
        assert loaded == orig_snap
        assert loaded.model_dump_json() == orig_snap.model_dump_json()
        assert loaded.repository.name == orig_snap.repository.name
        assert loaded.repository.default_branch == orig_snap.repository.default_branch

        async with store.engine.connect() as conn:
            counts_after = await conn.run_sync(_snapshot_table_counts, orig_snap.id)
        assert counts_after == counts_before


# ---------------------------------------------------------------------------
# G. Corruption and strict reconstruction
# ---------------------------------------------------------------------------


async def _run_corruption_case(
    tmp_path: Path,
    case_name: str,
    snap: RepositorySnapshot,
    corrupt_fn: Any,
    expected_exc: type[Exception],
    *,
    test_validate_false: bool = True,
) -> None:
    db_url = f"sqlite+aiosqlite:///{tmp_path / f'corrupt_{case_name}.db'}"
    async with SQLiteKnowledgeStore(db_url) as store:
        await store.save_snapshot(snap)

        # Intentional raw SQL corruption executed inside an explicit transaction.
        # PRAGMA foreign_keys = OFF is only used inside corrupt_fn when specifically testing
        # out-of-band DB corruption that SQLite FKs would otherwise block.
        async with store.engine.begin() as conn:
            await corrupt_fn(conn)

        with pytest.raises(expected_exc):
            await store.load_snapshot(snap.id, validate=True)

        if test_validate_false:
            with pytest.raises(expected_exc):
                await store.load_snapshot(snap.id, validate=False)


async def test_corrupted_payload_columns_ordinals_and_graph_invariants_fail_loudly(
    tmp_path: Path,
) -> None:
    """Deliberate database corruptions fail loudly; structural checks run even when validate=False."""
    snap = _build_complex_snapshot(tmp_path)
    first_sym = snap.symbols[0]
    first_mod = snap.modules[0]
    first_edge = snap.edges[0]
    first_res = snap.import_resolutions[0]
    defines_edge = next(e for e in snap.edges if e.relation_type == "DEFINES")

    # 1. Invalid / malformed payload_json
    async def corrupt_json(conn):
        await conn.execute(
            update(knowledge_nodes_table)
            .where(
                knowledge_nodes_table.c.snapshot_id == snap.id,
                knowledge_nodes_table.c.entity_id == first_sym.id,
            )
            .values(payload_json="{malformed")
        )

    await _run_corruption_case(tmp_path, "malformed_json", snap, corrupt_json, SnapshotPersistenceError)

    # 2. repository_snapshots.repo_id inconsistent with RepositoryEntity.id
    async def corrupt_repo_id(conn):
        await conn.execute(
            update(repository_snapshots_table)
            .where(repository_snapshots_table.c.id == snap.id)
            .values(repo_id="repo:wrong")
        )

    await _run_corruption_case(tmp_path, "repo_id_mismatch", snap, corrupt_repo_id, SnapshotPersistenceError)

    # 3. Edge indexed columns inconsistent with edge payload
    async def corrupt_edge_column(conn):
        altered_origin = "INFERENCE" if first_edge.provenance.category == "FACT" else "FACT"
        await conn.execute(
            update(knowledge_edges_table)
            .where(
                knowledge_edges_table.c.snapshot_id == snap.id,
                knowledge_edges_table.c.edge_id == first_edge.id,
            )
            .values(origin=altered_origin)
        )

    await _run_corruption_case(tmp_path, "edge_col_mismatch", snap, corrupt_edge_column, SnapshotPersistenceError)

    # 4. Node indexed columns inconsistent with node payload (qualified_name + content_hash)
    async def corrupt_node_column(conn):
        await conn.execute(
            update(knowledge_nodes_table)
            .where(
                knowledge_nodes_table.c.snapshot_id == snap.id,
                knowledge_nodes_table.c.entity_id == first_sym.id,
            )
            .values(qualified_name="wrong.qualified.name")
        )

    await _run_corruption_case(tmp_path, "node_col_mismatch", snap, corrupt_node_column, SnapshotPersistenceError)

    # 5. Resolution indexed columns inconsistent with resolution payload
    async def corrupt_resolution_column(conn):
        await conn.execute(
            update(import_resolutions_table)
            .where(
                import_resolutions_table.c.snapshot_id == snap.id,
                import_resolutions_table.c.resolution_id == first_res.resolution_id,
            )
            .values(imported_name="__corrupted_name__")
        )

    await _run_corruption_case(tmp_path, "res_col_mismatch", snap, corrupt_resolution_column, SnapshotPersistenceError)

    # 6. Gapped node ordinals must fail even with validate=False
    async def corrupt_ordinal_gap(conn):
        await conn.execute(
            update(knowledge_nodes_table)
            .where(
                knowledge_nodes_table.c.snapshot_id == snap.id,
                knowledge_nodes_table.c.entity_id == first_sym.id,
            )
            .values(ordinal=999)
        )

    await _run_corruption_case(tmp_path, "ordinal_gap", snap, corrupt_ordinal_gap, SnapshotPersistenceError)

    # 7. Missing fingerprint entry must fail even with validate=False
    async def corrupt_missing_fingerprint(conn):
        await conn.execute(
            delete(file_fingerprints_table).where(
                file_fingerprints_table.c.snapshot_id == snap.id,
                file_fingerprints_table.c.file_path == snap.file_fingerprints[0].file_path,
            )
        )

    await _run_corruption_case(
        tmp_path, "missing_fingerprint", snap, corrupt_missing_fingerprint, SnapshotPersistenceError
    )

    # 8. Missing required DEFINES edge raises GraphValidationError under validate=True
    async def corrupt_missing_defines_edge(conn):
        await conn.execute(
            delete(knowledge_edges_table).where(
                knowledge_edges_table.c.snapshot_id == snap.id,
                knowledge_edges_table.c.edge_id == defines_edge.id,
            )
        )

    await _run_corruption_case(
        tmp_path,
        "missing_defines",
        snap,
        corrupt_missing_defines_edge,
        GraphValidationError,
        test_validate_false=False,
    )

    # 9. Out-of-band FK bypass (deleting Module row with FKs disabled inside dedicated connection)
    # causes dangling references on reconstruction / graph validation.
    dangling_db_url = f"sqlite+aiosqlite:///{tmp_path / 'corrupt_dangling_fk_off.db'}"
    async with SQLiteKnowledgeStore(dangling_db_url) as store:
        await store.save_snapshot(snap)
        async with store.engine.connect() as raw_conn:
            raw_proxy = await raw_conn.get_raw_connection()
            raw_driver = raw_proxy.driver_connection
            # Deliberately disable foreign_keys outside transaction to simulate corrupt external write
            await (await raw_driver.execute("PRAGMA foreign_keys = OFF")).close()
            await raw_driver.execute(
                "DELETE FROM knowledge_nodes WHERE snapshot_id = ? AND entity_id = ?",
                (snap.id, first_mod.id),
            )
            await raw_driver.commit()
            await (await raw_driver.execute("PRAGMA foreign_keys = ON")).close()

        with pytest.raises((SnapshotPersistenceError, GraphValidationError)):
            await store.load_snapshot(snap.id, validate=True)
        with pytest.raises(SnapshotPersistenceError):
            await store.load_snapshot(snap.id, validate=False)


async def test_corrupted_missing_discovered_file_with_preserved_fingerprint_fails_loudly(
    tmp_path: Path,
) -> None:
    """Out-of-band deletion of one discovered_files row (with FKs disabled) fails under both validate modes."""
    snap = _build_complex_snapshot(tmp_path, name="missing_df_repo")
    target_path = snap.file_inventory[0].path
    db_url = f"sqlite+aiosqlite:///{tmp_path / 'corrupt_missing_discovered_file.db'}"

    async with SQLiteKnowledgeStore(db_url) as store:
        await store.save_snapshot(snap)

        # Dedicated engine/connection simulating out-of-band SQLite modification with FKs temporarily disabled
        external_engine = create_async_engine(db_url)
        try:
            async with external_engine.connect() as raw_conn:
                raw_proxy = await raw_conn.get_raw_connection()
                raw_driver = raw_proxy.driver_connection
                await (await raw_driver.execute("PRAGMA foreign_keys = OFF")).close()
                try:
                    cursor = await raw_driver.execute(
                        "DELETE FROM discovered_files WHERE snapshot_id = ? AND file_path = ?",
                        (snap.id, target_path),
                    )
                    assert cursor.rowcount == 1
                    await cursor.close()
                    await raw_driver.commit()
                    fp_cursor = await raw_driver.execute(
                        "SELECT COUNT(*) FROM file_fingerprints WHERE snapshot_id = ? AND file_path = ?",
                        (snap.id, target_path),
                    )
                    try:
                        fp_row = await fp_cursor.fetchone()
                        assert fp_row is not None and fp_row[0] == 1
                    finally:
                        await fp_cursor.close()
                finally:
                    await (await raw_driver.execute("PRAGMA foreign_keys = ON")).close()
        finally:
            await external_engine.dispose()

        with pytest.raises(SnapshotPersistenceError):
            await store.load_snapshot(snap.id, validate=True)
        with pytest.raises(SnapshotPersistenceError):
            await store.load_snapshot(snap.id, validate=False)


# ---------------------------------------------------------------------------
# H. Query ordering and determinism
# ---------------------------------------------------------------------------


async def test_list_snapshots_and_get_latest_snapshot_ordering_pagination_and_filters(
    tmp_path: Path,
) -> None:
    """Verify deterministic (created_at DESC, id ASC) ordering, commit filtering, and limit/offset."""
    # Repo 1: commit c1, commit c2, and dirty state c3
    repo1 = tmp_path / "repo1"
    repo1.mkdir()
    (repo1 / "a.py").write_text("X = 1\n", encoding="utf-8")
    c1 = _init_committed_repo(repo1, remote_url="https://github.com/example/repo-one.git")
    snap_r1_c1 = build_repository_snapshot(repo1)

    (repo1 / "a.py").write_text("X = 2\n", encoding="utf-8")
    _git(repo1, "add", ".")
    _git(repo1, "commit", "-m", "second commit")
    c2 = _git(repo1, "rev-parse", "HEAD")
    snap_r1_c2 = build_repository_snapshot(repo1)

    (repo1 / "a.py").write_text("X = 3\n", encoding="utf-8")
    snap_r1_dirty = build_repository_snapshot(repo1)  # latest dirty snapshot still carries commit c2

    # Repo 2: distinct repo_id
    repo2 = tmp_path / "repo2"
    repo2.mkdir()
    (repo2 / "b.py").write_text("Y = 1\n", encoding="utf-8")
    r2_c1 = _init_committed_repo(repo2, remote_url="https://github.com/example/repo-two.git")
    snap_r2_c1 = build_repository_snapshot(repo2)

    db_url = f"sqlite+aiosqlite:///{tmp_path / 'queries.db'}"
    async with SQLiteKnowledgeStore(db_url) as store:
        await store.save_snapshot(snap_r1_c1)
        await store.save_snapshot(snap_r1_c2)
        await store.save_snapshot(snap_r1_dirty)
        await store.save_snapshot(snap_r2_c1)

        # Assign explicit deterministic timestamps including an exact tie between snap_r1_c1 and snap_r1_c2
        t_tie = datetime(2026, 11, 29, 12, 0, 0, tzinfo=timezone.utc)
        t_mid = datetime(2026, 11, 29, 12, 5, 0, tzinfo=timezone.utc)
        t_top = datetime(2026, 11, 29, 12, 10, 0, tzinfo=timezone.utc)

        async with store.engine.begin() as conn:
            await conn.execute(
                update(repository_snapshots_table)
                .where(repository_snapshots_table.c.id == snap_r1_c1.id)
                .values(created_at=t_tie)
            )
            await conn.execute(
                update(repository_snapshots_table)
                .where(repository_snapshots_table.c.id == snap_r1_c2.id)
                .values(created_at=t_tie)
            )
            await conn.execute(
                update(repository_snapshots_table)
                .where(repository_snapshots_table.c.id == snap_r1_dirty.id)
                .values(created_at=t_mid)
            )
            await conn.execute(
                update(repository_snapshots_table)
                .where(repository_snapshots_table.c.id == snap_r2_c1.id)
                .values(created_at=t_top)
            )

        tie_sorted_ids = sorted([snap_r1_c1.id, snap_r1_c2.id])
        expected_all_ids = [snap_r2_c1.id, snap_r1_dirty.id, *tie_sorted_ids]
        assert [s.id for s in await store.list_snapshots()] == expected_all_ids

        # Repo filtering
        r1_listed = await store.list_snapshots(repo_id=snap_r1_c1.repository.id)
        assert [s.id for s in r1_listed] == [snap_r1_dirty.id, *tie_sorted_ids]

        # Pagination: limit and offset
        assert [s.id for s in await store.list_snapshots(limit=2, offset=1)] == [
            snap_r1_dirty.id,
            tie_sorted_ids[0],
        ]
        assert await store.list_snapshots(limit=0) == []
        with pytest.raises(ValueError):
            await store.list_snapshots(limit=-1)
        with pytest.raises(ValueError):
            await store.list_snapshots(offset=-1)

        # get_latest_snapshot
        assert await store.get_latest_snapshot(snap_r1_c1.repository.id) == snap_r1_dirty
        assert await store.get_latest_snapshot(snap_r1_c1.repository.id, commit_sha=c1) == snap_r1_c1
        assert await store.get_latest_snapshot(snap_r2_c1.repository.id, commit_sha=r2_c1) == snap_r2_c1

        # Unknown repositories and commits return None
        assert await store.get_latest_snapshot("repo:unknown") is None
        assert await store.get_latest_snapshot(snap_r1_c1.repository.id, commit_sha="0" * 40) is None
        assert await store.list_snapshots(repo_id="repo:unknown") == []


# ---------------------------------------------------------------------------
# I. Caller-provided connection
# ---------------------------------------------------------------------------


async def test_caller_provided_connection_transactions_savepoints_and_guards(
    tmp_path: Path,
) -> None:
    """Verify caller-owned conn operations, cross-engine rejection, transaction preservation, and FK=0 error."""
    snap = _build_complex_snapshot(tmp_path)
    db_url = f"sqlite+aiosqlite:///{tmp_path / 'caller_conn.db'}"
    other_engine = create_async_engine("sqlite+aiosqlite:///:memory:")

    try:
        async with SQLiteKnowledgeStore(db_url) as store:
            # Cross-engine connection rejected across all conn-accepting methods
            async with other_engine.connect() as foreign_conn:
                for fn in (
                    lambda: store.save_snapshot(snap, conn=foreign_conn),
                    lambda: store.load_snapshot(snap.id, conn=foreign_conn),
                    lambda: store.get_latest_snapshot(snap.repository.id, conn=foreign_conn),
                    lambda: store.list_snapshots(conn=foreign_conn),
                    lambda: store.delete_snapshot(snap.id, conn=foreign_conn),
                ):
                    with pytest.raises(ValueError, match="does not belong"):
                        await fn()

            # 1. Caller-owned active transaction: store reads uncommitted state and does NOT commit outer tx
            async with store.engine.connect() as conn:
                async with conn.begin() as outer_tx:
                    await conn.execute(text("CREATE TABLE caller_audit (note TEXT)"))
                    await conn.execute(text("INSERT INTO caller_audit VALUES ('outer')"))
                    await store.save_snapshot(snap, conn=conn)

                    # Readable via same conn inside uncommitted transaction
                    assert await store.load_snapshot(snap.id, conn=conn) == snap
                    assert await store.get_latest_snapshot(snap.repository.id, conn=conn) == snap
                    assert len(await store.list_snapshots(conn=conn)) == 1
                    assert conn.in_transaction() is True

                    # Explicit caller rollback undoes both caller table and saved snapshot
                    await outer_tx.rollback()

            assert await store.load_snapshot(snap.id) is None

            # 2. Nested SAVEPOINT rollback inside caller-owned active transaction preserves outer writes
            async with store.engine.begin() as conn:
                await conn.execute(text("CREATE TABLE caller_outer (v INT)"))
                await conn.execute(text("INSERT INTO caller_outer VALUES (7)"))
                await store.save_snapshot(snap, conn=conn)

                # Duplicate error runs inside SAVEPOINT; outer transaction stays alive and intact
                with pytest.raises(DuplicateSnapshotError):
                    await store.save_snapshot(snap, on_conflict="error", conn=conn)

                assert (await conn.execute(text("SELECT v FROM caller_outer"))).scalar_one() == 7
                assert await store.load_snapshot(snap.id, conn=conn) == snap

            # Caller's async with engine.begin() committed on clean exit
            assert await store.load_snapshot(snap.id) == snap

            # Delete inside caller transaction, then commit on exit
            async with store.engine.begin() as del_conn:
                assert await store.delete_snapshot(snap.id, conn=del_conn) is True
                assert await store.load_snapshot(snap.id, conn=del_conn) is None
            assert await store.load_snapshot(snap.id) is None
    finally:
        await other_engine.dispose()

    # 3. Caller active transaction created BEFORE store attached listeners with PRAGMA foreign_keys = 0
    # must fail explicitly without enabling foreign_keys inside the active transaction.
    raw_engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with raw_engine.begin() as pre_tx_conn:
            await pre_tx_conn.run_sync(knowledge_metadata.create_all)
            assert (await pre_tx_conn.execute(text("PRAGMA foreign_keys"))).scalar_one() == 0
            late_store = SQLiteKnowledgeStore(engine=raw_engine)
            with pytest.raises(SnapshotPersistenceError, match="foreign_keys disabled"):
                await late_store.save_snapshot(snap, conn=pre_tx_conn)
            assert (await pre_tx_conn.execute(text("PRAGMA foreign_keys"))).scalar_one() == 0
    finally:
        await raw_engine.dispose()


async def test_save_snapshot_persists_canonical_graph_digest_and_checks_on_conflict_ignore(
    tmp_path: Path,
) -> None:
    """save_snapshot stores graph_digest_version/graph_sha256 and detects digest mismatch on ignore."""
    snap = _build_complex_snapshot(tmp_path, name="digest_persist_repo")
    expected_ver, expected_sha = compute_snapshot_graph_digest(snap)
    db_url = f"sqlite+aiosqlite:///{tmp_path / 'digest_persist.db'}"

    async with SQLiteKnowledgeStore(db_url) as store:
        summary = await store.save_snapshot(snap)
        assert summary.graph_digest_version == expected_ver == SNAPSHOT_GRAPH_DIGEST_VERSION
        assert summary.graph_sha256 == expected_sha

        listed = await store.list_snapshots(snap.repository.id)
        assert len(listed) == 1
        assert listed[0].graph_digest_version == expected_ver
        assert listed[0].graph_sha256 == expected_sha

        loaded = await store.load_snapshot(snap.id, validate=True, require_graph_digest=True)
        assert loaded == snap

        # Mutate stored graph_sha256 to a different valid 64-hex string -> on_conflict='ignore' fails
        other_sha = ("f" if expected_sha[0] != "f" else "e") + expected_sha[1:]
        async with store.engine.begin() as conn:
            await conn.execute(
                update(repository_snapshots_table)
                .where(repository_snapshots_table.c.id == snap.id)
                .values(graph_sha256=other_sha)
            )
        with pytest.raises(SnapshotPersistenceError, match="different envelope metadata"):
            await store.save_snapshot(snap, on_conflict="ignore")


async def test_load_snapshot_rejects_swapped_valid_ordinals_even_when_validate_false(
    tmp_path: Path,
) -> None:
    """Swapping two valid ordinals with unchanged payloads is rejected by graph_sha256 and validate."""
    snap = _build_complex_snapshot(tmp_path, name="ordinal_swap_repo")
    assert len(snap.symbols) >= 2
    assert len(snap.modules) >= 2
    sym0, sym1 = snap.symbols[0], snap.symbols[1]
    mod0, mod1 = snap.modules[0], snap.modules[1]

    # Case A: Swap Symbol ordinals 0 <-> 1
    db_sym = f"sqlite+aiosqlite:///{tmp_path / 'swap_sym.db'}"
    async with SQLiteKnowledgeStore(db_sym) as store:
        await store.save_snapshot(snap)
        async with store.engine.begin() as conn:
            await conn.execute(
                update(knowledge_nodes_table)
                .where(knowledge_nodes_table.c.snapshot_id == snap.id, knowledge_nodes_table.c.entity_id == sym0.id)
                .values(ordinal=999_999)
            )
            await conn.execute(
                update(knowledge_nodes_table)
                .where(knowledge_nodes_table.c.snapshot_id == snap.id, knowledge_nodes_table.c.entity_id == sym1.id)
                .values(ordinal=0)
            )
            await conn.execute(
                update(knowledge_nodes_table)
                .where(knowledge_nodes_table.c.snapshot_id == snap.id, knowledge_nodes_table.c.entity_id == sym0.id)
                .values(ordinal=1)
            )

        with pytest.raises(SnapshotPersistenceError, match="graph_sha256"):
            await store.load_snapshot(snap.id, validate=False)
        with pytest.raises((SnapshotPersistenceError, GraphValidationError)):
            await store.load_snapshot(snap.id, validate=True)

    # Case B: Swap Module ordinals 0 <-> 1
    db_mod = f"sqlite+aiosqlite:///{tmp_path / 'swap_mod.db'}"
    async with SQLiteKnowledgeStore(db_mod) as store:
        await store.save_snapshot(snap)
        async with store.engine.begin() as conn:
            await conn.execute(
                update(knowledge_nodes_table)
                .where(knowledge_nodes_table.c.snapshot_id == snap.id, knowledge_nodes_table.c.entity_id == mod0.id)
                .values(ordinal=999_999)
            )
            await conn.execute(
                update(knowledge_nodes_table)
                .where(knowledge_nodes_table.c.snapshot_id == snap.id, knowledge_nodes_table.c.entity_id == mod1.id)
                .values(ordinal=0)
            )
            await conn.execute(
                update(knowledge_nodes_table)
                .where(knowledge_nodes_table.c.snapshot_id == snap.id, knowledge_nodes_table.c.entity_id == mod0.id)
                .values(ordinal=1)
            )

        with pytest.raises(SnapshotPersistenceError, match="graph_sha256"):
            await store.load_snapshot(snap.id, validate=False)
        with pytest.raises((SnapshotPersistenceError, GraphValidationError)):
            await store.load_snapshot(snap.id, validate=True)


async def test_load_snapshot_detects_correlated_deletions_and_unhashed_payload_tampering(
    tmp_path: Path,
) -> None:
    """graph_sha256 catches correlated Symbol+DEFINES/Framework+USES_FRAMEWORK/TESTS deletions and payload edits."""
    repo_dir = tmp_path / "correlated_del_repo"
    (repo_dir / "app").mkdir(parents=True)
    (repo_dir / "tests").mkdir()
    (repo_dir / "pyproject.toml").write_text(
        '[project]\nname = "demo"\nversion = "0.1.0"\ndependencies = ["fastapi>=0.110"]\n',
        encoding="utf-8",
    )
    (repo_dir / "app" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "app" / "core.py").write_text(
        "from fastapi import FastAPI\n\ndef used_fn():\n    return 1\n",
        encoding="utf-8",
    )
    (repo_dir / "tests" / "test_core.py").write_text(
        "from app.core import used_fn\n\ndef test_used():\n    assert used_fn() == 1\n",
        encoding="utf-8",
    )
    (repo_dir / "zzz_extra.py").write_text(
        "def z_unreferenced_leaf():\n    return 42\n",
        encoding="utf-8",
    )
    _init_committed_repo(repo_dir)
    snap = build_repository_snapshot(repo_dir)

    # Confirm last Symbol is unreferenced by anything other than its DEFINES edge
    leaf_last_sym = snap.symbols[-1]
    assert leaf_last_sym.name == "z_unreferenced_leaf"
    leaf_edges = [
        e for e in snap.edges if leaf_last_sym.id in (e.source_id, e.target_id)
    ]
    assert len(leaf_edges) == 1 and leaf_edges[0].relation_type == "DEFINES"
    leaf_defines_edge = leaf_edges[0]

    tests_edge = next(e for e in snap.edges if e.relation_type == "TESTS")
    last_fw = snap.frameworks[-1]
    uses_fw_edge = next(
        e for e in snap.edges if e.relation_type == "USES_FRAMEWORK" and e.target_id == last_fw.id
    )

    # 1. Correlated deletion: last Symbol (contiguous ordinals preserved) + its DEFINES edge
    async def delete_leaf_symbol_and_defines(conn):
        await conn.execute(
            delete(knowledge_edges_table).where(
                knowledge_edges_table.c.snapshot_id == snap.id,
                knowledge_edges_table.c.edge_id == leaf_defines_edge.id,
            )
        )
        await conn.execute(
            delete(knowledge_nodes_table).where(
                knowledge_nodes_table.c.snapshot_id == snap.id,
                knowledge_nodes_table.c.entity_id == leaf_last_sym.id,
            )
        )

    await _run_corruption_case(
        tmp_path, "corr_sym_defines", snap, delete_leaf_symbol_and_defines, SnapshotPersistenceError
    )

    # 2. Deletion of a TESTS edge
    async def delete_tests_edge(conn):
        await conn.execute(
            delete(knowledge_edges_table).where(
                knowledge_edges_table.c.snapshot_id == snap.id,
                knowledge_edges_table.c.edge_id == tests_edge.id,
            )
        )

    await _run_corruption_case(
        tmp_path, "del_tests_edge", snap, delete_tests_edge, SnapshotPersistenceError
    )

    # 3. Correlated deletion: last Framework + its USES_FRAMEWORK edge
    async def delete_fw_and_edge(conn):
        await conn.execute(
            delete(knowledge_edges_table).where(
                knowledge_edges_table.c.snapshot_id == snap.id,
                knowledge_edges_table.c.edge_id == uses_fw_edge.id,
            )
        )
        await conn.execute(
            delete(knowledge_nodes_table).where(
                knowledge_nodes_table.c.snapshot_id == snap.id,
                knowledge_nodes_table.c.entity_id == last_fw.id,
            )
        )

    await _run_corruption_case(
        tmp_path, "corr_fw_edge", snap, delete_fw_and_edge, SnapshotPersistenceError
    )

    # 4. Payload tampering on ModuleEntity.line_count (which is excluded from fact_hash)
    mod0 = snap.modules[0]
    tampered_mod_json = mod0.model_copy(update={"line_count": (mod0.line_count or 0) + 123}).model_dump_json()

    async def tamper_module_payload(conn):
        await conn.execute(
            update(knowledge_nodes_table)
            .where(
                knowledge_nodes_table.c.snapshot_id == snap.id,
                knowledge_nodes_table.c.entity_id == mod0.id,
            )
            .values(payload_json=tampered_mod_json)
        )

    await _run_corruption_case(
        tmp_path, "tamper_mod_payload", snap, tamper_module_payload, SnapshotPersistenceError
    )


async def test_legacy_7_column_schema_migration_compatibility_and_invariant_enforcement(
    tmp_path: Path,
) -> None:
    """initialize() migrates legacy 7-col DBs, preserves legacy loads, upgrades via replace, and rejects bad digests."""
    snap = _build_complex_snapshot(tmp_path, name="legacy_mig_repo")
    db_file = tmp_path / "legacy_m2c.db"
    db_url = f"sqlite+aiosqlite:///{db_file}"

    # 1. Seed authentic pre-M2F.2 database without graph_digest_version / graph_sha256 columns
    seed_store = SQLiteKnowledgeStore(db_url)
    discovered_rows, fingerprint_rows, node_rows, edge_rows, resolution_rows = (
        seed_store._prepare_snapshot_rows(snap)
    )
    await seed_store.dispose()

    legacy_engine = create_async_engine(db_url)
    try:
        async with legacy_engine.begin() as conn:
            await conn.execute(text("PRAGMA foreign_keys = ON"))
            await conn.execute(
                text(
                    "CREATE TABLE repository_snapshots ("
                    "id TEXT PRIMARY KEY, "
                    "repo_id TEXT NOT NULL, "
                    "commit_sha TEXT, "
                    "content_fingerprint TEXT NOT NULL, "
                    "schema_version TEXT NOT NULL, "
                    "scanner_version TEXT NOT NULL, "
                    "created_at DATETIME NOT NULL, "
                    "CONSTRAINT ck_snapshots_content_fingerprint_len CHECK (length(content_fingerprint) = 64))"
                )
            )
            await conn.execute(
                text("CREATE INDEX ix_snapshots_repo_commit ON repository_snapshots (repo_id, commit_sha)")
            )
            await conn.execute(
                text(
                    "CREATE INDEX ix_snapshots_repo_created "
                    "ON repository_snapshots (repo_id, created_at, id)"
                )
            )
            # Create remaining child and auxiliary tables identically to pre-M2F.2 schema (a3c0368)
            for tbl in (
                discovered_files_table,
                file_fingerprints_table,
                knowledge_nodes_table,
                knowledge_edges_table,
                import_resolutions_table,
                generated_annotations_table,
            ):
                await conn.run_sync(tbl.create)

            await conn.execute(
                insert(generated_annotations_table),
                {
                    "entity_id": snap.modules[0].id,
                    "content_hash": "0" * 64,
                    "summary": "Pre-existing legacy annotation",
                    "provider": "test",
                    "model": "test-model",
                    "generated_at": datetime.now(timezone.utc),
                },
            )

            await conn.execute(
                text(
                    "INSERT INTO repository_snapshots "
                    "(id, repo_id, commit_sha, content_fingerprint, schema_version, scanner_version, created_at) "
                    "VALUES (:id, :repo_id, :commit_sha, :content_fingerprint, :schema_version, :scanner_version, :created_at)"
                ),
                {
                    "id": snap.id,
                    "repo_id": snap.repository.id,
                    "commit_sha": snap.commit_sha,
                    "content_fingerprint": snap.content_fingerprint,
                    "schema_version": snap.schema_version,
                    "scanner_version": snap.scanner_version,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                },
            )
            for tbl, rows in (
                (discovered_files_table, discovered_rows),
                (file_fingerprints_table, fingerprint_rows),
                (knowledge_nodes_table, node_rows),
                (knowledge_edges_table, edge_rows),
                (import_resolutions_table, resolution_rows),
            ):
                if rows:
                    await conn.execute(insert(tbl), rows)
    finally:
        await legacy_engine.dispose()

    # 2. Initialize via real SQLiteKnowledgeStore.initialize() migration path
    async with SQLiteKnowledgeStore(db_url) as store:
        # Calling initialize() twice must remain idempotent
        await store.initialize()

        async with store.engine.connect() as conn:
            cols = {
                row["name"]
                for row in (await conn.execute(text("PRAGMA table_info(repository_snapshots)"))).mappings().all()
            }
            index_rows = (
                await conn.execute(text("PRAGMA index_list(repository_snapshots)"))
            ).mappings().all()
            index_cols: dict[str, list[str]] = {}
            for idx_row in index_rows:
                idx_name = str(idx_row["name"])
                info_rows = (
                    await conn.execute(text(f"PRAGMA index_info('{idx_name}')"))
                ).mappings().all()
                index_cols[idx_name] = [str(r["name"]) for r in info_rows]
            ann_rows = (await conn.execute(select(generated_annotations_table))).mappings().all()
        assert {"graph_digest_version", "graph_sha256"} <= cols
        assert index_cols.get("ix_snapshots_repo_commit") == ["repo_id", "commit_sha"]
        assert index_cols.get("ix_snapshots_repo_created") == ["repo_id", "created_at", "id"]
        assert len(ann_rows) == 1
        assert ann_rows[0]["summary"] == "Pre-existing legacy annotation"

        # Original CHECK constraint ck_snapshots_content_fingerprint_len must remain active
        with pytest.raises(IntegrityError):
            async with store.engine.begin() as conn:
                await conn.execute(
                    text(
                        "INSERT INTO repository_snapshots "
                        "(id, repo_id, commit_sha, content_fingerprint, schema_version, scanner_version, created_at) "
                        "VALUES ('bad_fp', 'r1', NULL, 'short', '1.0.0', '0.1.0', '2026-11-29T00:00:00')"
                    )
                )

        # Legacy row loads with require_graph_digest=False, fails with require_graph_digest=True
        summaries = await store.list_snapshots(snap.repository.id)
        assert len(summaries) == 1
        assert summaries[0].graph_digest_version is None
        assert summaries[0].graph_sha256 is None

        loaded_legacy = await store.load_snapshot(
            snap.id, validate=True, require_graph_digest=False
        )
        assert loaded_legacy == snap

        with pytest.raises(SnapshotPersistenceError, match="missing required graph_sha256"):
            await store.load_snapshot(snap.id, validate=True, require_graph_digest=True)

        # on_conflict='ignore' preserves legacy row compatibility
        ignored_summary = await store.save_snapshot(snap, on_conflict="ignore")
        assert ignored_summary.graph_digest_version is None
        assert ignored_summary.graph_sha256 is None

        # Application-level invariant enforcement catches malformed columns on migrated DB (no table CHECK)
        for bad_ver, bad_sha in [
            ("v1", None),
            (None, "a" * 64),
            ("v2", "a" * 64),
            ("v1", "not-64-hex"),
        ]:
            async with store.engine.begin() as conn:
                await conn.execute(
                    update(repository_snapshots_table)
                    .where(repository_snapshots_table.c.id == snap.id)
                    .values(graph_digest_version=bad_ver, graph_sha256=bad_sha)
                )
            with pytest.raises(SnapshotPersistenceError):
                await store.load_snapshot(snap.id, validate=False)
            with pytest.raises(SnapshotPersistenceError):
                await store.list_snapshots(snap.repository.id)
            with pytest.raises(SnapshotPersistenceError):
                await store.save_snapshot(snap, on_conflict="ignore")

        # on_conflict='replace' heals/upgrades row with canonical v1 graph_sha256
        upgraded = await store.save_snapshot(snap, on_conflict="replace")
        _, expected_sha = compute_snapshot_graph_digest(snap)
        assert upgraded.graph_digest_version == SNAPSHOT_GRAPH_DIGEST_VERSION == "v1"
        assert upgraded.graph_sha256 == expected_sha
        loaded_upgraded = await store.load_snapshot(
            snap.id, validate=True, require_graph_digest=True
        )
        assert loaded_upgraded == snap


async def test_roundtrip_unsorted_collections_save_and_load_verifies_graph_digest(
    tmp_path: Path,
) -> None:
    """Unsorted file_inventory, file_fingerprints, import_resolutions, and edges round-trip and verify."""
    snap = _build_complex_snapshot(tmp_path, name="unsorted_cols_repo")
    assert len(snap.file_inventory) >= 2
    assert len(snap.file_fingerprints) >= 2
    assert len(snap.import_resolutions) >= 2
    assert len(snap.edges) >= 2

    unsorted_snap = snap.model_copy(
        update={
            "file_inventory": list(reversed(snap.file_inventory)),
            "file_fingerprints": list(reversed(snap.file_fingerprints)),
            "import_resolutions": list(reversed(snap.import_resolutions)),
            "edges": list(reversed(snap.edges)),
        }
    )
    assert unsorted_snap.file_inventory != snap.file_inventory
    assert unsorted_snap.file_fingerprints != snap.file_fingerprints
    assert unsorted_snap.import_resolutions != snap.import_resolutions
    assert unsorted_snap.edges != snap.edges
    assert compute_snapshot_graph_digest(unsorted_snap) == compute_snapshot_graph_digest(snap)

    db_url = f"sqlite+aiosqlite:///{tmp_path / 'unsorted_roundtrip.db'}"
    async with SQLiteKnowledgeStore(db_url) as store:
        summary = await store.save_snapshot(unsorted_snap, validate=False)
        assert summary.graph_digest_version == "v1"
        loaded = await store.load_snapshot(
            unsorted_snap.id,
            validate=True,
            require_graph_digest=True,
        )
        assert loaded == snap


async def test_load_snapshot_and_on_conflict_ignore_dispatch_stored_digest_version(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Loading and on_conflict='ignore' verify stored v1 digests by persisted version even if current version advances."""
    import app.knowledge.sqlite_store as store_mod

    snap = _build_complex_snapshot(tmp_path, name="dispatch_ver_repo")
    db_url = f"sqlite+aiosqlite:///{tmp_path / 'dispatch_ver.db'}"
    ver_v1, sha_v1 = compute_snapshot_graph_digest(snap, digest_version="v1")

    async with SQLiteKnowledgeStore(db_url) as store:
        saved = await store.save_snapshot(snap)
        assert saved.graph_digest_version == "v1"
        assert saved.graph_sha256 == sha_v1

        # Simulate a future runtime where current default digest version bumped to "v2",
        # while "v1" remains registered in SUPPORTED_SNAPSHOT_GRAPH_DIGEST_VERSIONS.
        calls: list[str] = []

        def _fake_compute(
            target: RepositorySnapshot,
            *,
            digest_version: str = "v2",
        ) -> tuple[str, str]:
            calls.append(digest_version)
            if digest_version == "v1":
                return ver_v1, sha_v1
            return "v2", "f" * 64

        monkeypatch.setattr(store_mod, "SNAPSHOT_GRAPH_DIGEST_VERSION", "v2")
        monkeypatch.setattr(store_mod, "SUPPORTED_SNAPSHOT_GRAPH_DIGEST_VERSIONS", ("v1", "v2"))
        monkeypatch.setattr(store_mod, "compute_snapshot_graph_digest", _fake_compute)

        loaded = await store.load_snapshot(snap.id, validate=True, require_graph_digest=True)
        assert loaded == snap
        assert calls == ["v1"]

        calls.clear()
        ignored = await store.save_snapshot(snap, on_conflict="ignore")
        assert ignored.graph_digest_version == "v1"
        assert ignored.graph_sha256 == sha_v1
        assert calls == ["v2", "v1", "v1"]
