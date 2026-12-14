"""Unit tests for M2F.2 Subtask 3 indexed SQLite query methods and query plans."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Tuple

import pytest
from sqlalchemy import event, select, text, update
from sqlalchemy.ext.asyncio import create_async_engine

from app.knowledge.builder import KnowledgeGraphBuilder, build_repository_snapshot
from app.knowledge.db_schema import knowledge_edges_table, knowledge_nodes_table
from app.knowledge.schema import (
    ConfigurationEntity,
    DependencyEntity,
    FrameworkEntity,
    KnowledgeEdge,
    ModuleEntity,
    RepositorySnapshot,
    SymbolEntity,
    TestEvidenceRecord,
)
from app.knowledge.sqlite_store import (
    ImportResolutionRecord,
    ModuleImportLink,
    RelatedTestMatch,
    SQLiteKnowledgeStore,
    SnapshotPersistenceError,
    SnapshotSummary,
    _unicode_prefix_upper_bound,
)
from tests.unit.test_knowledge_sqlite_store import _build_complex_snapshot, _init_committed_repo


def _build_second_snapshot(tmp_path: Path, name: str = "other_complex_repo") -> RepositorySnapshot:
    """Create a distinct snapshot containing overlapping file/symbol names for isolation checks."""
    return _build_complex_snapshot(
        tmp_path,
        name=name,
        remote_url="https://github.com/example/other-isolated-demo.git",
    )


async def test_get_snapshot_summary_and_missing_snapshot(tmp_path: Path) -> None:
    """get_snapshot_summary returns exact metadata for existing snapshots and None when absent."""
    snap = _build_complex_snapshot(tmp_path)
    db_url = f"sqlite+aiosqlite:///{tmp_path / 'summary.db'}"

    async with SQLiteKnowledgeStore(db_url) as store:
        assert await store.get_snapshot_summary("snap:does-not-exist") is None
        saved = await store.save_snapshot(snap)
        fetched = await store.get_snapshot_summary(snap.id)

        assert fetched is not None
        assert isinstance(fetched, SnapshotSummary)
        assert fetched == saved
        assert fetched.id == snap.id
        assert fetched.repo_id == snap.repository.id
        assert fetched.commit_sha == snap.commit_sha
        assert fetched.content_fingerprint == snap.content_fingerprint
        assert fetched.schema_version == snap.schema_version
        assert fetched.scanner_version == snap.scanner_version
        assert fetched.created_at.tzinfo == timezone.utc
        assert fetched.graph_digest_version == "v1"
        assert fetched.graph_sha256 is not None and len(fetched.graph_sha256) == 64


async def test_get_module_by_path_list_modules_and_snapshot_isolation(tmp_path: Path) -> None:
    """get_module_by_path and list_modules isolate by snapshot_id and filter in SQL before pagination."""
    snap_a = _build_complex_snapshot(tmp_path, name="repo_a")
    snap_b = _build_second_snapshot(tmp_path, name="repo_b")
    assert snap_a.id != snap_b.id
    assert snap_a.repository.id != snap_b.repository.id

    db_url = f"sqlite+aiosqlite:///{tmp_path / 'modules.db'}"
    async with SQLiteKnowledgeStore(db_url) as store:
        await store.save_snapshot(snap_a)
        await store.save_snapshot(snap_b)

        mod_a = await store.get_module_by_path(snap_a.id, "app/calc.py")
        mod_b = await store.get_module_by_path(snap_b.id, "app/calc.py")
        assert mod_a is not None
        assert mod_b is not None
        assert mod_a.repo_id == snap_a.repository.id
        assert mod_b.repo_id == snap_b.repository.id
        assert mod_a.id != mod_b.id
        assert mod_a == next(m for m in snap_a.modules if m.file_path == "app/calc.py")
        assert await store.get_module_by_path(snap_a.id, "nonexistent.py") is None
        assert await store.get_module_by_path("snap:missing", "app/calc.py") is None

        all_mods = await store.list_modules(snap_a.id)
        assert all_mods == snap_a.modules

        # test_only filtering occurs before LIMIT/OFFSET, yielding non-overlapping ordinal pages
        non_test_expected = [m for m in snap_a.modules if not m.is_test_file]
        test_expected = [m for m in snap_a.modules if m.is_test_file]
        assert len(non_test_expected) >= 4
        assert len(test_expected) >= 1

        page1 = await store.list_modules(snap_a.id, test_only=False, limit=2, offset=0)
        page2 = await store.list_modules(snap_a.id, test_only=False, limit=2, offset=2)
        page3 = await store.list_modules(snap_a.id, test_only=False, limit=2, offset=4)
        paged = [*page1, *page2, *page3]
        assert [m.id for m in paged] == [m.id for m in non_test_expected]
        assert paged == non_test_expected
        assert all(not m.is_test_file for m in paged)
        assert len({m.id for m in paged}) == len(paged)

        test_only_mods = await store.list_modules(snap_a.id, test_only=True)
        assert test_only_mods == test_expected
        assert all(m.is_test_file for m in test_only_mods)

        assert await store.list_modules(snap_a.id, limit=2, offset=len(snap_a.modules) + 10) == []


def test_unicode_prefix_upper_bound_edge_cases() -> None:
    """Verify _unicode_prefix_upper_bound across ASCII, non-ASCII, surrogate gap, and U+10FFFF."""
    assert _unicode_prefix_upper_bound("app.calc.") == "app.calc/"
    assert _unicode_prefix_upper_bound("pkg.α") == "pkg.β"
    assert _unicode_prefix_upper_bound("a𝄞") == "a𝄟"
    assert _unicode_prefix_upper_bound("a\ud7ff") == "a\ue000"
    assert _unicode_prefix_upper_bound("a\U0010ffff") == "b"
    assert _unicode_prefix_upper_bound("a.\U0010ffff\U0010ffff") == "a/"
    assert _unicode_prefix_upper_bound("\U0010ffff") is None
    assert _unicode_prefix_upper_bound("\U0010ffff\U0010ffff") is None
    assert _unicode_prefix_upper_bound("") is None

    with pytest.raises(ValueError, match="surrogate"):
        _unicode_prefix_upper_bound("bad\ud800")


async def test_find_symbols_exact_prefix_unicode_absent_and_conflicting_filters(
    tmp_path: Path,
) -> None:
    """find_symbols supports path, exact qname, Unicode binary prefix range, absent, and conflicting filters."""
    repo_dir = tmp_path / "sym_repo"
    (repo_dir / "pkg").mkdir(parents=True)
    (repo_dir / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "pkg" / "mod_a.py").write_text(
        "class Widget:\n"
        "    def run(self) -> None:\n"
        "        pass\n\n"
        "def widget_helper() -> int:\n"
        "    return 1\n",
        encoding="utf-8",
    )
    (repo_dir / "pkg" / "mod_b.py").write_text(
        "def α_first() -> int:\n"
        "    return 1\n\n"
        "def α_second() -> int:\n"
        "    return 2\n\n"
        "def β_other() -> int:\n"
        "    return 3\n",
        encoding="utf-8",
    )
    _init_committed_repo(repo_dir)
    base_snap = build_repository_snapshot(repo_dir)

    # Inject synthetic SymbolEntity rows with U+10FFFF code points to exercise unbounded high-range SQL queries
    mod_b = next(m for m in base_snap.modules if m.file_path == "pkg/mod_b.py")
    max_sym_1 = SymbolEntity(
        id=f"sym:{base_snap.repository.id}:pkg/mod_b.py:\U0010ffffa:99",
        repo_id=base_snap.repository.id,
        module_id=mod_b.id,
        kind="function",
        name="\U0010ffffa",
        qualified_name="pkg.mod_b.\U0010ffffa",
        start_line=99,
        end_line=99,
        provenance=mod_b.provenance,
    )
    max_sym_2 = SymbolEntity(
        id=f"sym:{base_snap.repository.id}:pkg/mod_b.py:\U0010ffff_top:100",
        repo_id=base_snap.repository.id,
        module_id=mod_b.id,
        kind="function",
        name="\U0010ffff_top",
        qualified_name="\U0010ffff\U0010ffff_top",
        start_line=100,
        end_line=100,
        provenance=mod_b.provenance,
    )
    snap = base_snap.model_copy(
        update={"symbols": [*base_snap.symbols, max_sym_1, max_sym_2]}
    )
    other_snap = _build_second_snapshot(tmp_path, name="isolated_sym_repo")

    db_url = f"sqlite+aiosqlite:///{tmp_path / 'symbols.db'}"
    async with SQLiteKnowledgeStore(db_url) as store:
        await store.save_snapshot(snap, validate=False)
        await store.save_snapshot(other_snap)

        # Absent filters -> all symbols in ordinal order, paginated without overlap
        page_a = await store.find_symbols(snap.id, limit=4, offset=0)
        page_b = await store.find_symbols(snap.id, limit=4, offset=4)
        page_c = await store.find_symbols(snap.id, limit=4, offset=8)
        assert [*page_a, *page_b, *page_c] == snap.symbols

        # Exact file_path filter
        mod_a_syms = await store.find_symbols(snap.id, file_path="pkg/mod_a.py")
        assert [s.qualified_name for s in mod_a_syms] == [
            "Widget",
            "Widget.run",
            "widget_helper",
        ]

        # Exact qualified_name + case sensitivity + snapshot isolation
        exact_widget = await store.find_symbols(snap.id, qualified_name="Widget")
        assert [s.id for s in exact_widget] == [
            s.id for s in snap.symbols if s.qualified_name == "Widget"
        ]
        assert await store.find_symbols(snap.id, qualified_name="widget") == []
        assert await store.find_symbols(other_snap.id, qualified_name="Widget") == []

        # Prefix lookup: ASCII dotted boundary (excludes widget_helper and α_*)
        widget_members = await store.find_symbols(
            snap.id, qualified_name_prefix="Widget."
        )
        assert [s.qualified_name for s in widget_members] == ["Widget.run"]

        widget_prefix = await store.find_symbols(snap.id, qualified_name_prefix="Widget")
        assert [s.qualified_name for s in widget_prefix] == ["Widget", "Widget.run"]

        # Unicode prefix lookup
        alpha_syms = await store.find_symbols(snap.id, qualified_name_prefix="α_")
        assert [s.qualified_name for s in alpha_syms] == [
            "α_first",
            "α_second",
        ]

        # Prefix ending in U+10FFFF carrying into '.' -> '/'
        carry_syms = await store.find_symbols(
            snap.id, qualified_name_prefix="pkg.mod_b.\U0010ffff"
        )
        assert [s.qualified_name for s in carry_syms] == ["pkg.mod_b.\U0010ffffa"]

        # Unbounded prefix of all U+10FFFF code points
        unbounded_syms = await store.find_symbols(
            snap.id, qualified_name_prefix="\U0010ffff"
        )
        assert [s.qualified_name for s in unbounded_syms] == ["\U0010ffff\U0010ffff_top"]

        # Empty prefix matches all symbols sorted by (qualified_name, ordinal)
        all_by_empty_prefix = await store.find_symbols(snap.id, qualified_name_prefix="")
        assert len(all_by_empty_prefix) == len(snap.symbols)
        assert [s.qualified_name for s in all_by_empty_prefix] == sorted(
            s.qualified_name for s in snap.symbols
        )

        # Conjunctive mismatch (valid file_path + symbol from another file) -> []
        assert (
            await store.find_symbols(
                snap.id,
                file_path="pkg/mod_b.py",
                qualified_name="Widget",
            )
            == []
        )
        assert (
            await store.find_symbols(
                snap.id,
                file_path="pkg/mod_b.py",
                qualified_name_prefix="Widget",
            )
            == []
        )

        # Conflicting exact vs prefix qualified_name -> explicit ValueError
        with pytest.raises(ValueError, match="Specify at most one"):
            await store.find_symbols(
                snap.id,
                qualified_name="Widget",
                qualified_name_prefix="Widget.",
            )


async def test_get_module_direct_imports_reverse_importers_and_dangling_guards(
    tmp_path: Path,
) -> None:
    """Direct imports resolve Module/Dependency targets, reverse importers deduplicate, and dangling refs fail."""
    repo_dir = tmp_path / "imports_repo"
    (repo_dir / "app").mkdir(parents=True)
    (repo_dir / "tests").mkdir()
    (repo_dir / "pyproject.toml").write_text(
        '[project]\nname = "impdemo"\nversion = "0.1.0"\ndependencies = ["fastapi>=0.110"]\n',
        encoding="utf-8",
    )
    (repo_dir / "app" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "app" / "leaf.py").write_text(
        "def leaf_fn() -> int:\n    return 1\n",
        encoding="utf-8",
    )
    (repo_dir / "app" / "mid.py").write_text(
        "from fastapi import FastAPI\n"
        "from app.leaf import leaf_fn\n"
        "\n"
        "def get_val() -> int:\n"
        "    return leaf_fn()\n",
        encoding="utf-8",
    )
    (repo_dir / "tests" / "test_mid.py").write_text(
        "import app.mid\n"
        "from app.mid import get_val\n"
        "\n"
        "def test_ok() -> None:\n"
        "    assert get_val() == 1\n",
        encoding="utf-8",
    )
    _init_committed_repo(repo_dir)
    snap = build_repository_snapshot(repo_dir)
    other_snap = _build_second_snapshot(tmp_path, name="other_imp_repo")

    db_url = f"sqlite+aiosqlite:///{tmp_path / 'imports.db'}"
    async with SQLiteKnowledgeStore(db_url) as store:
        await store.save_snapshot(snap)
        await store.save_snapshot(other_snap)

        all_links = await store.get_module_direct_imports(snap.id, "app/mid.py")
        assert len(all_links) == 2
        assert all(isinstance(link, ModuleImportLink) for link in all_links)
        dep_links = [link for link in all_links if link.target_entity_type == "Dependency"]
        mod_links = [link for link in all_links if link.target_entity_type == "Module"]
        assert len(dep_links) == 1
        assert dep_links[0].target_dependency is not None
        assert dep_links[0].target_dependency.normalized_name == "fastapi"
        assert dep_links[0].target_module is None
        assert len(mod_links) == 1
        assert mod_links[0].target_module is not None
        assert mod_links[0].target_module.file_path == "app/leaf.py"
        assert mod_links[0].target_dependency is None

        # include_external=False excludes Dependency targets before LIMIT
        internal_only = await store.get_module_direct_imports(
            snap.id, "app/mid.py", include_external=False, limit=1
        )
        assert len(internal_only) == 1
        assert internal_only[0].target_entity_type == "Module"
        assert internal_only[0].target_module is not None
        assert internal_only[0].target_module.file_path == "app/leaf.py"

        # tests/test_mid.py emits 2 IMPORTS edges targeting app/mid.py -> reverse importers deduplicates
        mid_mod = next(m for m in snap.modules if m.file_path == "app/mid.py")
        mid_rev_edges = [
            e
            for e in snap.edges
            if e.relation_type == "IMPORTS" and e.target_id == mid_mod.id
        ]
        assert len(mid_rev_edges) == 2

        rev_importers = await store.get_module_reverse_importers(snap.id, "app/mid.py")
        assert [m.file_path for m in rev_importers] == ["tests/test_mid.py"]
        assert rev_importers[0].repo_id == snap.repository.id

        # Missing paths / wrong snapshot -> []
        assert await store.get_module_direct_imports(snap.id, "missing.py") == []
        assert await store.get_module_direct_imports("snap:missing", "app/mid.py") == []
        assert await store.get_module_reverse_importers(snap.id, "missing.py") == []
        assert await store.get_module_reverse_importers(other_snap.id, "app/mid.py") == []

        # Corrupted/dangling target_id on an IMPORTS edge fails loudly instead of returning dangling data
        dangling_edge = dep_links[0].edge.model_copy(update={"target_id": "dep:nonexistent"})
        async with store.engine.begin() as conn:
            await conn.execute(text("PRAGMA foreign_keys = OFF"))
            await conn.execute(
                update(knowledge_edges_table)
                .where(
                    knowledge_edges_table.c.snapshot_id == snap.id,
                    knowledge_edges_table.c.edge_id == dep_links[0].edge.id,
                )
                .values(
                    target_id="dep:nonexistent",
                    payload_json=dangling_edge.model_dump_json(),
                )
            )
            await conn.execute(text("PRAGMA foreign_keys = ON"))

        with pytest.raises(SnapshotPersistenceError, match="Dangling IMPORTS edge"):
            await store.get_module_direct_imports(snap.id, "app/mid.py")


async def test_get_module_reverse_importers_rejects_corrupted_edge_payload(
    tmp_path: Path,
) -> None:
    """get_module_reverse_importers validates edge payload_json against indexed columns."""
    repo_dir = tmp_path / "rev_corrupt_repo"
    (repo_dir / "app").mkdir(parents=True)
    (repo_dir / "tests").mkdir()
    (repo_dir / "app" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "app" / "target.py").write_text("def target_fn() -> int:\n    return 1\n", encoding="utf-8")
    (repo_dir / "app" / "caller.py").write_text(
        "import app.target\nfrom app.target import target_fn\n\ndef run() -> int:\n    return target_fn()\n",
        encoding="utf-8",
    )
    (repo_dir / "tests" / "test_target.py").write_text(
        "from app.target import target_fn\n\ndef test_ok() -> None:\n    assert target_fn() == 1\n",
        encoding="utf-8",
    )
    _init_committed_repo(repo_dir)
    snap = build_repository_snapshot(repo_dir)

    target_mod = next(m for m in snap.modules if m.file_path == "app/target.py")
    target_edges = [
        e
        for e in snap.edges
        if e.relation_type == "IMPORTS" and e.target_id == target_mod.id
    ]
    assert len(target_edges) == 3  # 2 from app/caller.py + 1 from tests/test_target.py
    edge_to_corrupt = target_edges[0]
    mismatched_payload = edge_to_corrupt.model_copy(
        update={"source_id": "mod:tampered:other"}
    ).model_dump_json()

    db_url = f"sqlite+aiosqlite:///{tmp_path / 'rev_corrupt.db'}"
    async with SQLiteKnowledgeStore(db_url) as store:
        await store.save_snapshot(snap)

        # Deduplication + limit semantics work cleanly across duplicate IMPORTS edges before corruption
        assert [m.file_path for m in await store.get_module_reverse_importers(snap.id, "app/target.py", limit=1)] == [
            "app/caller.py"
        ]
        assert [m.file_path for m in await store.get_module_reverse_importers(snap.id, "app/target.py", limit=2)] == [
            "app/caller.py",
            "tests/test_target.py",
        ]

        # Corrupt only payload_json while leaving all indexed columns untouched
        async with store.engine.begin() as conn:
            await conn.execute(
                update(knowledge_edges_table)
                .where(
                    knowledge_edges_table.c.snapshot_id == snap.id,
                    knowledge_edges_table.c.edge_id == edge_to_corrupt.id,
                )
                .values(payload_json=mismatched_payload)
            )

        with pytest.raises(SnapshotPersistenceError, match="indexed columns mismatch payload"):
            await store.get_module_reverse_importers(snap.id, "app/target.py")


async def test_get_related_tests_for_file_module_and_symbol_targets(tmp_path: Path) -> None:
    """get_related_tests_for_file resolves both Module (import_only) and Symbol (call/method) TESTS targets."""
    snap = _build_complex_snapshot(tmp_path, name="tests_query_repo")
    other_snap = _build_second_snapshot(tmp_path, name="isolated_tests_repo")

    db_url = f"sqlite+aiosqlite:///{tmp_path / 'related_tests.db'}"
    async with SQLiteKnowledgeStore(db_url) as store:
        await store.save_snapshot(snap)
        await store.save_snapshot(other_snap)

        # Symbol-targeted edges on app/calc.py (Calculator class + Calculator.add method)
        calc_matches = await store.get_related_tests_for_file(snap.id, "app/calc.py")
        assert len(calc_matches) == 2
        assert all(isinstance(m, RelatedTestMatch) for m in calc_matches)
        assert {m.target_entity_type for m in calc_matches} == {"Symbol"}
        assert {m.target_qualified_name for m in calc_matches} == {
            "Calculator",
            "Calculator.add",
        }
        evidence_types = {
            rec.evidence_type
            for m in calc_matches
            for rec in m.evidence_records
        }
        assert evidence_types == {"call_and_import", "receiver_method_call"}
        for match in calc_matches:
            assert match.edge.relation_type == "TESTS"
            assert match.test_symbol.module_id == match.test_module.id
            assert match.test_file_path == "tests/test_calc.py"
            assert match.target_file_path == "app/calc.py"
            assert isinstance(match.target_entity, SymbolEntity)
            assert match.confidence == "high"
            assert all(isinstance(r, TestEvidenceRecord) for r in match.evidence_records)

        # Module-targeted edge on app/other.py (import_only)
        other_matches = await store.get_related_tests_for_file(snap.id, "app/other.py")
        assert len(other_matches) == 1
        mod_match = other_matches[0]
        assert mod_match.edge.relation_type == "TESTS"
        assert mod_match.target_entity_type == "Module"
        assert isinstance(mod_match.target_entity, ModuleEntity)
        assert mod_match.target_file_path == "app/other.py"
        assert mod_match.target_qualified_name == "app.other"
        assert mod_match.test_symbol.module_id == mod_match.test_module.id
        assert mod_match.test_file_path == "tests/test_calc.py"
        assert mod_match.confidence == "low"
        assert len(mod_match.evidence_records) == 1
        assert mod_match.evidence_records[0].evidence_type == "import_only"

        # Missing file / isolated empty-match snapshot
        assert await store.get_related_tests_for_file(snap.id, "no_such_file.py") == []
        assert await store.get_related_tests_for_file("snap:missing", "app/calc.py") == []
        iso_matches = await store.get_related_tests_for_file(other_snap.id, "app/calc.py")
        assert all(m.test_module.repo_id == other_snap.repository.id for m in iso_matches)

        # Tamper test_symbol.module_id mismatch -> fails loudly with SnapshotPersistenceError
        test_sym = mod_match.test_symbol
        other_mod = next(m for m in snap.modules if m.id != test_sym.module_id)
        corrupted_sym = test_sym.model_copy(update={"module_id": other_mod.id})
        async with store.engine.begin() as conn:
            await conn.execute(
                update(knowledge_nodes_table)
                .where(
                    knowledge_nodes_table.c.snapshot_id == snap.id,
                    knowledge_nodes_table.c.entity_id == test_sym.id,
                )
                .values(payload_json=corrupted_sym.model_dump_json())
            )
        with pytest.raises(SnapshotPersistenceError, match="file_path|module_id"):
            await store.get_related_tests_for_file(snap.id, "app/other.py")


async def test_get_related_tests_for_file_confidence_filtering_and_missing_null_confidence(
    tmp_path: Path,
) -> None:
    """Verify SQL-side min_confidence filtering, edge_id ASC ordering, validation, and missing/null confidence."""
    snap = _build_complex_snapshot(tmp_path, name="conf_filter_repo")
    calc_sym_ids = {s.id for s in snap.symbols if s.provenance.source_file == "app/calc.py"}
    calc_edges = [
        e for e in snap.edges if e.relation_type == "TESTS" and e.target_id in calc_sym_ids
    ]
    assert len(calc_edges) == 2

    # Promote one app/calc.py TESTS edge to medium, keeping one high, and add an import_only low edge via app/other.py
    calc_edges_sorted = sorted(calc_edges, key=lambda e: e.id)
    edge_medium = calc_edges_sorted[0].model_copy(
        update={
            "provenance": calc_edges_sorted[0].provenance.model_copy(update={"confidence": "medium"}),
            "metadata": {
                **calc_edges_sorted[0].metadata,
                "evidence_records": [
                    r.model_copy(update={"confidence": "medium"})
                    for r in calc_edges_sorted[0].metadata["evidence_records"]
                ],
            },
        }
    )
    edge_high = calc_edges_sorted[1]
    updated_edges = [
        edge_medium if e.id == edge_medium.id else e
        for e in snap.edges
    ]
    snap_mixed = snap.model_copy(update={"edges": updated_edges})

    db_url = f"sqlite+aiosqlite:///{tmp_path / 'conf_filter.db'}"
    async with SQLiteKnowledgeStore(db_url) as store:
        await store.save_snapshot(snap_mixed)

        with pytest.raises(ValueError, match="min_confidence"):
            await store.get_related_tests_for_file(
                snap_mixed.id,
                "app/calc.py",
                min_confidence="invalid",  # type: ignore[arg-type]
            )

        res_high = await store.get_related_tests_for_file(
            snap_mixed.id, "app/calc.py", min_confidence="high", limit=10
        )
        assert [m.edge.id for m in res_high] == [edge_high.id]
        assert [m.confidence for m in res_high] == ["high"]

        res_medium = await store.get_related_tests_for_file(
            snap_mixed.id, "app/calc.py", min_confidence="medium", limit=10
        )
        assert [m.edge.id for m in res_medium] == [edge_medium.id, edge_high.id]
        assert [m.confidence for m in res_medium] == ["medium", "high"]

        res_all = await store.get_related_tests_for_file(
            snap_mixed.id, "app/calc.py", min_confidence="all", limit=10
        )
        assert [m.edge.id for m in res_all] == [edge_medium.id, edge_high.id]

        # SQLite schema permits null or missing $.provenance.confidence inside payload_json text:
        # insert synthetic low/null/missing confidence rows directly in SQLite against app/calc.py
        import json

        null_payload = json.loads(edge_high.model_dump_json())
        null_payload["id"] = "edge:TESTS:synthetic_null"
        null_payload["provenance"]["confidence"] = None

        missing_payload = json.loads(edge_high.model_dump_json())
        missing_payload["id"] = "edge:TESTS:synthetic_missing"
        del missing_payload["provenance"]["confidence"]

        async with store.engine.begin() as conn:
            for syn_id, syn_payload in (
                ("edge:TESTS:synthetic_null", json.dumps(null_payload)),
                ("edge:TESTS:synthetic_missing", json.dumps(missing_payload)),
            ):
                await conn.execute(
                    knowledge_edges_table.insert().values(
                        snapshot_id=snap_mixed.id,
                        edge_id=syn_id,
                        relation_type="TESTS",
                        source_id=edge_high.source_id,
                        target_id=edge_high.target_id,
                        origin="INFERENCE",
                        payload_json=syn_payload,
                    )
                )

        # min_confidence='high' and 'medium' exclude null/missing confidence rows cleanly in SQL
        filtered_high = await store.get_related_tests_for_file(
            snap_mixed.id, "app/calc.py", min_confidence="high", limit=10
        )
        filtered_medium = await store.get_related_tests_for_file(
            snap_mixed.id, "app/calc.py", min_confidence="medium", limit=10
        )
        assert [m.edge.id for m in filtered_high] == [edge_high.id]
        assert [m.edge.id for m in filtered_medium] == [edge_medium.id, edge_high.id]

        # Unfiltered min_confidence='all' fetches the corrupted rows and fails validation loudly
        with pytest.raises(SnapshotPersistenceError):
            await store.get_related_tests_for_file(
                snap_mixed.id, "app/calc.py", min_confidence="all", limit=10
            )


async def test_get_frameworks_dependencies_and_import_resolutions_filters(tmp_path: Path) -> None:
    """get_frameworks_and_dependencies and get_import_resolutions filter accurately across all combinations."""
    snap = _build_complex_snapshot(tmp_path, name="fw_res_repo")
    other_snap = _build_second_snapshot(tmp_path, name="other_fw_res_repo")

    db_url = f"sqlite+aiosqlite:///{tmp_path / 'fw_res.db'}"
    async with SQLiteKnowledgeStore(db_url) as store:
        await store.save_snapshot(snap)
        await store.save_snapshot(other_snap)

        fws, deps, cfgs = await store.get_frameworks_and_dependencies(snap.id)
        assert fws == snap.frameworks
        assert deps == snap.dependencies
        assert cfgs == snap.configurations
        assert all(isinstance(x, FrameworkEntity) for x in fws)
        assert all(isinstance(x, DependencyEntity) for x in deps)
        assert all(isinstance(x, ConfigurationEntity) for x in cfgs)
        assert await store.get_frameworks_and_dependencies("snap:missing") == ([], [], [])

        # All resolutions ordered by (observation_id, binding_ordinal)
        all_records = await store.get_import_resolutions(snap.id)
        assert len(all_records) == len(snap.import_resolutions)
        assert all(isinstance(r, ImportResolutionRecord) for r in all_records)
        assert [r.resolution for r in all_records] == sorted(
            snap.import_resolutions,
            key=lambda item: (item.observation_id, item.binding_ordinal),
        )
        mod_paths_by_id = {m.id: m.file_path for m in snap.modules}
        obs_owner_by_id = {
            obs.id: m.id for m in snap.modules for obs in m.import_observations
        }
        for rec in all_records:
            expected_mod_id = obs_owner_by_id[rec.resolution.observation_id]
            assert rec.source_module_id == expected_mod_id
            assert rec.source_file_path == mod_paths_by_id[expected_mod_id]

        # target_kinds filter alone
        ext_and_unres = await store.get_import_resolutions(
            snap.id, target_kinds=["external_dependency", "unresolved"]
        )
        assert ext_and_unres
        assert all(
            r.resolution.target_kind in {"external_dependency", "unresolved"}
            for r in ext_and_unres
        )

        # source_file_path filter alone
        calc_records = await store.get_import_resolutions(snap.id, source_file_path="app/calc.py")
        assert calc_records
        assert all(r.source_file_path == "app/calc.py" for r in calc_records)

        # Combined source_file_path + target_kinds filter
        test_internal = await store.get_import_resolutions(
            snap.id,
            target_kinds=["internal_module"],
            source_file_path="tests/test_calc.py",
        )
        assert test_internal
        assert all(
            r.source_file_path == "tests/test_calc.py"
            and r.resolution.target_kind == "internal_module"
            for r in test_internal
        )

        # Empty target_kinds sequence / unknown target_kinds / missing file -> []
        assert await store.get_import_resolutions(snap.id, target_kinds=[]) == []
        assert await store.get_import_resolutions(snap.id, target_kinds=["not_a_kind"]) == []
        assert await store.get_import_resolutions(snap.id, source_file_path="missing.py") == []

        with pytest.raises(TypeError, match="target_kinds"):
            await store.get_import_resolutions(snap.id, target_kinds="stdlib")

        # Corrupted import_resolutions payload fails loudly
        bad_res = all_records[0].resolution
        async with store.engine.begin() as conn:
            await conn.execute(
                text(
                    "UPDATE import_resolutions SET payload_json = :bad "
                    "WHERE snapshot_id = :sid AND resolution_id = :rid"
                ),
                {"bad": json.dumps({"broken": True}), "sid": snap.id, "rid": bad_res.resolution_id},
            )
        with pytest.raises(SnapshotPersistenceError, match="import_resolutions"):
            await store.get_import_resolutions(snap.id, limit=1)


async def test_query_limits_validation_and_caller_connection_compatibility(tmp_path: Path) -> None:
    """All paginated queries handle limit=0, reject invalid pagination, support conn, and reject foreign conns."""
    snap = _build_complex_snapshot(tmp_path, name="conn_guard_repo")
    db_url = f"sqlite+aiosqlite:///{tmp_path / 'guards.db'}"
    foreign_engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'foreign.db'}")

    try:
        async with SQLiteKnowledgeStore(db_url) as store:
            # Zero limits return [] cleanly
            assert await store.list_modules(snap.id, limit=0) == []
            assert await store.find_symbols(snap.id, limit=0) == []
            assert await store.get_module_direct_imports(snap.id, "app/calc.py", limit=0) == []
            assert await store.get_module_reverse_importers(snap.id, "app/calc.py", limit=0) == []
            assert await store.get_related_tests_for_file(snap.id, "app/calc.py", limit=0) == []
            assert await store.get_import_resolutions(snap.id, limit=0) == []

            # Negative limit / offset and bool pagination values raise ValueError
            for bad_limit in (-1, True):
                with pytest.raises(ValueError, match="limit"):
                    await store.list_modules(snap.id, limit=bad_limit)
                with pytest.raises(ValueError, match="limit"):
                    await store.find_symbols(snap.id, limit=bad_limit)
                with pytest.raises(ValueError, match="limit"):
                    await store.get_module_direct_imports(snap.id, "app/calc.py", limit=bad_limit)
                with pytest.raises(ValueError, match="limit"):
                    await store.get_module_reverse_importers(snap.id, "app/calc.py", limit=bad_limit)
                with pytest.raises(ValueError, match="limit"):
                    await store.get_related_tests_for_file(snap.id, "app/calc.py", limit=bad_limit)
                with pytest.raises(ValueError, match="limit"):
                    await store.get_import_resolutions(snap.id, limit=bad_limit)

            for bad_offset in (-1, False):
                with pytest.raises(ValueError, match="offset"):
                    await store.list_modules(snap.id, offset=bad_offset)
                with pytest.raises(ValueError, match="offset"):
                    await store.find_symbols(snap.id, offset=bad_offset)
                with pytest.raises(ValueError, match="offset"):
                    await store.get_import_resolutions(snap.id, offset=bad_offset)

            with pytest.raises(ValueError, match="order_by"):
                await store.get_import_resolutions(snap.id, order_by="invalid_order")  # type: ignore[arg-type]

            # Caller-provided transaction sees uncommitted writes before commit
            async with store.engine.begin() as tx_conn:
                await store.save_snapshot(snap, conn=tx_conn)
                summary = await store.get_snapshot_summary(snap.id, conn=tx_conn)
                assert summary is not None and summary.id == snap.id
                mod = await store.get_module_by_path(snap.id, "app/calc.py", conn=tx_conn)
                assert mod is not None
                assert await store.list_modules(snap.id, conn=tx_conn) == snap.modules
                assert await store.find_symbols(snap.id, conn=tx_conn) == snap.symbols
                assert len(await store.get_module_direct_imports(snap.id, "app/calc.py", conn=tx_conn)) > 0
                assert len(await store.get_module_reverse_importers(snap.id, "app/calc.py", conn=tx_conn)) == 1
                assert len(await store.get_related_tests_for_file(snap.id, "app/calc.py", conn=tx_conn)) == 2
                fws, deps, cfgs = await store.get_frameworks_and_dependencies(snap.id, conn=tx_conn)
                assert len(fws) == len(snap.frameworks)
                assert len(deps) == len(snap.dependencies)
                assert len(cfgs) == len(snap.configurations)
                assert len(await store.get_import_resolutions(snap.id, conn=tx_conn)) == len(
                    snap.import_resolutions
                )

            # Foreign AsyncConnection rejected across all query methods
            async with foreign_engine.connect() as foreign_conn:
                for fn in (
                    lambda: store.get_snapshot_summary(snap.id, conn=foreign_conn),
                    lambda: store.get_module_by_path(snap.id, "app/calc.py", conn=foreign_conn),
                    lambda: store.list_modules(snap.id, conn=foreign_conn),
                    lambda: store.find_symbols(snap.id, conn=foreign_conn),
                    lambda: store.get_module_direct_imports(snap.id, "app/calc.py", conn=foreign_conn),
                    lambda: store.get_module_reverse_importers(snap.id, "app/calc.py", conn=foreign_conn),
                    lambda: store.get_related_tests_for_file(snap.id, "app/calc.py", conn=foreign_conn),
                    lambda: store.get_frameworks_and_dependencies(snap.id, conn=foreign_conn),
                    lambda: store.get_import_resolutions(snap.id, conn=foreign_conn),
                ):
                    with pytest.raises(ValueError, match="does not belong"):
                        await fn()
    finally:
        await foreign_engine.dispose()


async def test_query_plans_use_expected_indexes_on_populated_database(tmp_path: Path) -> None:
    """EXPLAIN QUERY PLAN on a multi-snapshot DB confirms planned index usage and bounded query counts."""
    snap_a = _build_complex_snapshot(tmp_path, name="plan_repo_a")
    snap_b = _build_second_snapshot(tmp_path, name="plan_repo_b")
    db_url = f"sqlite+aiosqlite:///{tmp_path / 'query_plans.db'}"

    async with SQLiteKnowledgeStore(db_url) as store:
        await store.save_snapshot(snap_a)
        await store.save_snapshot(snap_b)

        captured: List[Tuple[str, Any]] = []

        def _on_execute(
            _conn: Any,
            _cursor: Any,
            statement: str,
            parameters: Any,
            _context: Any,
            _executemany: bool,
        ) -> None:
            upper = statement.lstrip().upper()
            if not upper.startswith(("PRAGMA", "BEGIN", "COMMIT", "SAVEPOINT", "RELEASE", "EXPLAIN")):
                captured.append((statement, parameters))

        event.listen(store.engine.sync_engine, "before_cursor_execute", _on_execute)
        try:
            async def explain_call(coro: Any) -> List[str]:
                captured.clear()
                await coro
                assert 1 <= len(captured) <= 2, f"Expected <=2 queries (no N+1), got {len(captured)}"
                plans: List[str] = []
                async with store.engine.connect() as explain_conn:
                    raw_proxy = await explain_conn.get_raw_connection()
                    raw_driver = raw_proxy.driver_connection
                    for stmt, params in captured:
                        cursor = await raw_driver.execute("EXPLAIN QUERY PLAN " + stmt, params)
                        rows = await cursor.fetchall()
                        plans.extend(str(row[3]) for row in rows)
                return plans

            # 1. Module lookup -> ix_nodes_type_path
            mod_plans = await explain_call(store.get_module_by_path(snap_a.id, "app/calc.py"))
            assert any("ix_nodes_type_path" in step for step in mod_plans), mod_plans

            # 2. Module listing -> uq_knowledge_nodes_type_ordinal (sqlite_autoindex_knowledge_nodes_2)
            list_plans = await explain_call(store.list_modules(snap_a.id, test_only=True))
            assert any("sqlite_autoindex_knowledge_nodes_2" in step for step in list_plans), list_plans

            # 3a. Exact symbol lookup -> ix_nodes_type_qname
            sym_exact_plans = await explain_call(
                store.find_symbols(snap_a.id, qualified_name="Calculator")
            )
            assert any("ix_nodes_type_qname" in step for step in sym_exact_plans), sym_exact_plans

            # 3b. Prefix symbol lookup -> ix_nodes_type_qname
            sym_prefix_plans = await explain_call(
                store.find_symbols(snap_a.id, qualified_name_prefix="Calculator.")
            )
            assert any("ix_nodes_type_qname" in step for step in sym_prefix_plans), sym_prefix_plans

            # 3c. File-path symbol lookup -> ix_nodes_type_path
            sym_path_plans = await explain_call(
                store.find_symbols(snap_a.id, file_path="app/calc.py")
            )
            assert any("ix_nodes_type_path" in step for step in sym_path_plans), sym_path_plans

            # 4. Direct imports -> ix_edges_source + PK node join
            direct_plans = await explain_call(
                store.get_module_direct_imports(snap_a.id, "app/calc.py")
            )
            assert any("ix_edges_source" in step for step in direct_plans), direct_plans
            assert any("sqlite_autoindex_knowledge_nodes_1" in step for step in direct_plans), direct_plans

            # 5. Reverse importers -> ix_edges_target + PK node join
            rev_plans = await explain_call(
                store.get_module_reverse_importers(snap_a.id, "app/calc.py")
            )
            assert any("ix_edges_target" in step for step in rev_plans), rev_plans
            assert any("sqlite_autoindex_knowledge_nodes_1" in step for step in rev_plans), rev_plans

            # 6. Related tests (all, high, medium) -> target_nodes via ix_nodes_type_path drives e via ix_edges_target
            for conf_mode in ("all", "high", "medium"):
                tests_plans = await explain_call(
                    store.get_related_tests_for_file(
                        snap_a.id,
                        "app/calc.py",
                        min_confidence=conf_mode,  # type: ignore[arg-type]
                    )
                )
                idx_target_lookup = next(
                    (i for i, step in enumerate(tests_plans) if "ix_nodes_type_path" in step),
                    None,
                )
                idx_edge_lookup = next(
                    (i for i, step in enumerate(tests_plans) if "ix_edges_target" in step),
                    None,
                )
                assert idx_target_lookup is not None, (conf_mode, tests_plans)
                assert idx_edge_lookup is not None, (conf_mode, tests_plans)
                assert idx_target_lookup < idx_edge_lookup, (conf_mode, tests_plans)

            # 7a. Import resolutions by target_kinds -> ix_import_resolutions_kind (both orderings)
            ir_kind_plans = await explain_call(
                store.get_import_resolutions(snap_a.id, target_kinds=["internal_module"])
            )
            assert any("ix_import_resolutions_kind" in step for step in ir_kind_plans), ir_kind_plans

            ir_kind_path_plans = await explain_call(
                store.get_import_resolutions(
                    snap_a.id,
                    target_kinds=["internal_module"],
                    offset=0,
                    order_by="source_file_path",
                )
            )
            assert any("ix_import_resolutions_kind" in step for step in ir_kind_path_plans), ir_kind_path_plans

            # 7b. Import resolutions by source_file_path -> ix_nodes_type_path + ix_import_resolutions_module
            ir_mod_plans = await explain_call(
                store.get_import_resolutions(snap_a.id, source_file_path="app/calc.py")
            )
            assert any("ix_nodes_type_path" in step for step in ir_mod_plans), ir_mod_plans
            assert any("ix_import_resolutions_module" in step for step in ir_mod_plans), ir_mod_plans
        finally:
            event.remove(store.engine.sync_engine, "before_cursor_execute", _on_execute)


async def test_get_import_resolutions_source_file_path_ordering_and_pagination(tmp_path: Path) -> None:
    """Verify source_file_path-first SQL ordering resolves percent-encoding inversion across all branches."""
    repo = tmp_path / "ordering_repo"
    (repo / "app").mkdir(parents=True)
    (repo / "app" / "__init__.py").write_text("", encoding="utf-8")
    # '[' (ASCII 91) URL-encodes as '%5B' ('%' ASCII 37 < '0' ASCII 48), inverting observation_id vs file_path
    (repo / "app" / "a[1].py").write_text(
        "from missing_b import b1, b2\n",
        encoding="utf-8",
    )
    (repo / "app" / "a0.py").write_text(
        "from missing_a import a1\n",
        encoding="utf-8",
    )
    (repo / "app" / "c.py").write_text(
        "from missing_c import c1\n",
        encoding="utf-8",
    )
    _init_committed_repo(repo)
    snap = build_repository_snapshot(repo)

    db_url = f"sqlite+aiosqlite:///{tmp_path / 'ir_order.db'}"
    async with SQLiteKnowledgeStore(db_url) as store:
        await store.save_snapshot(snap)

        # 1. Default order_by='observation' preserves observation_id ASC (app/a%5B1%5D.py precedes app/a0.py)
        obs_default = await store.get_import_resolutions(snap.id)
        assert [r.resolution.imported_name for r in obs_default] == ["b1", "b2", "a1", "c1"]

        # 2. order_by='source_file_path' (kinds_filter branch) enforces (source_file_path, observation_id, binding_ordinal)
        by_path_filtered = await store.get_import_resolutions(
            snap.id,
            target_kinds=["unresolved"],
            order_by="source_file_path",
        )
        assert [r.resolution.imported_name for r in by_path_filtered] == ["a1", "b1", "b2", "c1"]
        assert [r.source_file_path for r in by_path_filtered] == [
            "app/a0.py",
            "app/a[1].py",
            "app/a[1].py",
            "app/c.py",
        ]

        # 3. Non-overlapping DB-level offset pagination on kinds_filter branch
        p1 = await store.get_import_resolutions(
            snap.id, target_kinds=["unresolved"], limit=2, offset=0, order_by="source_file_path"
        )
        p2 = await store.get_import_resolutions(
            snap.id, target_kinds=["unresolved"], limit=2, offset=2, order_by="source_file_path"
        )
        p3 = await store.get_import_resolutions(
            snap.id, target_kinds=["unresolved"], limit=2, offset=4, order_by="source_file_path"
        )
        assert [r.resolution.imported_name for r in p1] == ["a1", "b1"]
        assert [r.resolution.imported_name for r in p2] == ["b2", "c1"]
        assert p3 == []

        # 4. Unfiltered (else) branch and source_file_path-filtered branch support offset + source_file_path sort
        else_page = await store.get_import_resolutions(
            snap.id, limit=2, offset=1, order_by="source_file_path"
        )
        assert [r.resolution.imported_name for r in else_page] == ["b1", "b2"]

        mod_page = await store.get_import_resolutions(
            snap.id,
            target_kinds=["unresolved"],
            source_file_path="app/a[1].py",
            limit=1,
            offset=1,
            order_by="source_file_path",
        )
        assert [r.resolution.imported_name for r in mod_page] == ["b2"]

        # 5. Reject invalid offset & order_by
        with pytest.raises(ValueError, match="offset"):
            await store.get_import_resolutions(snap.id, offset=-1, order_by="source_file_path")
        with pytest.raises(ValueError, match="order_by"):
            await store.get_import_resolutions(snap.id, order_by="bad")  # type: ignore[arg-type]
