"""Focused regression tests for SQLiteKnowledgeStore URL and query-mode validation."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import create_async_engine

from app.knowledge.sqlite_store import (
    SQLiteKnowledgeStore,
    _parse_sqlite_url,
    _query_param_values,
)


def test_query_param_values_collects_scalar_tuple_and_mixed_case_keys() -> None:
    """_query_param_values inspects every scalar/tuple value across case-insensitive keys."""
    url_dup = make_url("sqlite+aiosqlite:///file:/tmp/demo.db?mode=ro&mode=rw&uri=true")
    assert _query_param_values(url_dup.query, "mode") == ("ro", "rw")

    url_rev = make_url("sqlite+aiosqlite:///file:/tmp/demo.db?mode=rw&mode=RO&uri=true")
    assert _query_param_values(url_rev.query, "mode") == ("rw", "ro")

    url_mixed_case = make_url("sqlite+aiosqlite:///file:/tmp/demo.db?Mode=RO&mode=rw&uri=true")
    assert _query_param_values(url_mixed_case.query, "mode") == ("ro", "rw")
    assert _query_param_values(url_mixed_case.query, "uri") == ("true",)


@pytest.mark.parametrize(
    "query_suffix",
    [
        "mode=ro",
        "mode=RO",
        "mode=ro&mode=rw",
        "mode=rw&mode=ro",
        "mode=rw&mode=RO",
        "Mode=RO&mode=rw",
    ],
)
def test_rejects_read_only_mode_in_file_uri_regardless_of_duplicates_or_case(
    tmp_path: Path,
    query_suffix: str,
) -> None:
    """Reject any occurrence of mode=ro in file: URIs regardless of order or casing."""
    db_file = tmp_path / "ro_uri.db"
    url_str = f"sqlite+aiosqlite:///file:{db_file}?{query_suffix}&uri=true"

    with pytest.raises(ValueError, match="mode=ro"):
        _parse_sqlite_url(make_url(url_str))

    with pytest.raises(ValueError, match="mode=ro"):
        SQLiteKnowledgeStore(url_str)


@pytest.mark.parametrize(
    "query_suffix",
    [
        "mode=ro",
        "mode=RO",
        "mode=ro&mode=rw",
        "mode=rw&mode=ro",
        "Mode=RO&mode=rw",
    ],
)
def test_rejects_read_only_mode_on_ordinary_sqlite_urls(
    tmp_path: Path,
    query_suffix: str,
) -> None:
    """Reject mode=ro occurrences on ordinary relative, absolute, and :memory: SQLite URLs."""
    abs_db = tmp_path / "ordinary.db"
    for url_str in (
        f"sqlite+aiosqlite:///{abs_db}?{query_suffix}",
        f"sqlite+aiosqlite:///./rel_ordinary.db?{query_suffix}",
        f"sqlite+aiosqlite:///:memory:?{query_suffix}",
    ):
        with pytest.raises(ValueError, match="mode=ro"):
            SQLiteKnowledgeStore(url_str)


@pytest.mark.parametrize("query_suffix", ["mode=rw", "mode=rwc", "cache=shared", "mode=memory"])
def test_ordinary_urls_reject_sqlite_uri_parameters_without_uri_true(
    tmp_path: Path,
    query_suffix: str,
) -> None:
    """Do not silently accept SQLite URI query parameters on non-file: URLs."""
    abs_db = tmp_path / "non_uri.db"
    with pytest.raises(ValueError, match="without a 'file:' URI"):
        SQLiteKnowledgeStore(f"sqlite+aiosqlite:///{abs_db}?{query_suffix}")


async def test_external_engine_with_duplicate_ro_mode_rejected(tmp_path: Path) -> None:
    """External engines carrying mode=ro in any duplicate mode param are also rejected."""
    db_file = tmp_path / "ext_ro.db"
    db_file.touch()
    ext_engine = create_async_engine(
        f"sqlite+aiosqlite:///file:{db_file}?mode=rw&mode=ro&uri=true"
    )
    try:
        with pytest.raises(ValueError, match="mode=ro"):
            SQLiteKnowledgeStore(engine=ext_engine)
    finally:
        await ext_engine.dispose()


async def test_writable_file_uri_modes_rw_and_rwc_and_standard_urls_succeed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preserve writable file: URI modes (rw, rwc) and standard relative/abs/:memory:/uri memory URLs."""
    # Writable mode=rwc on new file: URI
    rwc_db = tmp_path / "rwc_dir" / "store.db"
    async with SQLiteKnowledgeStore(
        f"sqlite+aiosqlite:///file:{rwc_db}?mode=rwc&uri=true"
    ) as store_rwc:
        assert rwc_db.is_file()
        assert await store_rwc.list_snapshots() == []

    # Writable mode=rw on existing SQLite file: URI
    rw_db = tmp_path / "rw_existing.db"
    sqlite3.connect(rw_db).close()
    async with SQLiteKnowledgeStore(
        f"sqlite+aiosqlite:///file:{rw_db}?mode=rw&uri=true"
    ) as store_rw:
        assert await store_rw.list_snapshots() == []

    # Standard relative URL
    monkeypatch.chdir(tmp_path)
    async with SQLiteKnowledgeStore("sqlite+aiosqlite:///./rel_dir/rel.db") as store_rel:
        assert (tmp_path / "rel_dir" / "rel.db").is_file()
        assert await store_rel.list_snapshots() == []

    # Standard absolute URL
    abs_db = tmp_path / "abs_dir" / "abs.db"
    async with SQLiteKnowledgeStore(f"sqlite+aiosqlite:///{abs_db}") as store_abs:
        assert abs_db.is_file()
        assert await store_abs.list_snapshots() == []

    # :memory: and file: URI mode=memory
    for mem_url in (
        "sqlite+aiosqlite:///:memory:",
        "sqlite+aiosqlite:///file:mem_url_reg?mode=memory&cache=shared&uri=true",
    ):
        async with SQLiteKnowledgeStore(mem_url) as store_mem:
            assert await store_mem.list_snapshots() == []
