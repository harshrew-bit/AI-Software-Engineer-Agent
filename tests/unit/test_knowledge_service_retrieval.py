"""Focused unit tests for M2F.4 Subtask 1: KnowledgeService retrieval & freshness facade."""

from __future__ import annotations

import asyncio
import subprocess
import threading
from pathlib import Path
from typing import Any, Optional
from unittest.mock import patch

import pytest
from pydantic import ValidationError
from sqlalchemy import text

from app.config.settings import Settings
from app.knowledge.builder import KnowledgeGraphBuilder
from app.knowledge.db_schema import (
    knowledge_edges_table,
    knowledge_nodes_table,
    repository_snapshots_table,
)
from app.knowledge.fingerprints import SnapshotConsistencyError
from app.knowledge.schema import (
    ModuleEntity,
    RepositorySnapshot,
    SymbolEntity,
)
from app.knowledge.service import (
    KnowledgeService,
    ModuleKnowledgeQueryResult,
    RelatedTestsQueryResult,
    RepoArchitectureQueryResult,
    SymbolQueryResult,
    TargetedRetrievalResult,
    _normalize_and_validate_repo_file_path,
)
from app.knowledge.sqlite_store import SQLiteKnowledgeStore
from app.knowledge.validator import GraphValidationError, ValidationIssue


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_git_repo(repo: Path, remote_url: str = "https://github.com/example/retrieval-demo.git") -> str:
    _git(repo, "init")
    _git(repo, "config", "user.email", "ci@example.com")
    _git(repo, "config", "user.name", "CI Runner")
    _git(repo, "remote", "add", "origin", remote_url)
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial commit")
    return _git(repo, "rev-parse", "HEAD")


def _create_rich_demo_repo(repo: Path) -> None:
    (repo / "app" / "services").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / ".github" / "workflows").mkdir(parents=True)

    (repo / "pyproject.toml").write_text(
        '[project]\nname = "retrieval-demo"\nversion = "0.1.0"\n'
        'dependencies = ["fastapi>=0.110", "pydantic>=2.0"]\n',
        encoding="utf-8",
    )
    (repo / ".github" / "workflows" / "ci.yml").write_text("name: CI\n", encoding="utf-8")
    (repo / "app" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "app" / "services" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "app" / "math_ops.py").write_text(
        '"""Core math operations."""\n\n'
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n\n"
        "def multiply(a: int, b: int) -> int:\n"
        "    return a * b\n\n"
        "class Accumulator:\n"
        "    def __init__(self, initial: int = 0) -> None:\n"
        "        self.value = initial\n\n"
        "    def push(self, amount: int) -> int:\n"
        "        self.value += amount\n"
        "        return self.value\n",
        encoding="utf-8",
    )
    (repo / "app" / "services" / "billing.py").write_text(
        '"""Billing calculations."""\n\n'
        "from fastapi import FastAPI\n"
        "from app.math_ops import add\n"
        "from app.math_ops import multiply\n"
        "from missing_pkg_xyz import helper_fn\n\n"
        "def compute_invoice(x: int, y: int) -> int:\n"
        "    return add(x, multiply(y, 2))\n",
        encoding="utf-8",
    )
    (repo / "app" / "api.py").write_text(
        '"""HTTP routes."""\n\n'
        "from app.math_ops import Accumulator\n"
        "from app.services.billing import compute_invoice\n\n"
        "def handle_request(a: int, b: int) -> int:\n"
        "    acc = Accumulator(compute_invoice(a, b))\n"
        "    return acc.push(1)\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_math_ops.py").write_text(
        "import pytest\n"
        "from app.math_ops import Accumulator, add\n\n"
        "def test_add_numbers():\n"
        "    assert add(2, 3) == 5\n\n"
        "def test_accumulator_push():\n"
        "    acc = Accumulator(10)\n"
        "    assert acc.push(5) == 15\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_billing_import_only.py").write_text(
        "import app.math_ops\n\n"
        "def test_module_loaded():\n"
        "    assert hasattr(app.math_ops, 'add')\n",
        encoding="utf-8",
    )


def _make_settings(
    tmp_path: Path,
    *,
    enabled: bool = True,
    query_timeout: float = 5.0,
    refresh_on_stale: bool = True,
    verify_every_query: bool = False,
    tool_max_chars: int = 6000,
    max_coding_refreshes: int = 3,
    max_enrichment_refreshes: int = 2,
) -> Settings:
    ws_root = tmp_path / "workspaces"
    ws_root.mkdir(parents=True, exist_ok=True)
    return Settings(
        app_env="testing",
        workspaces_root=ws_root,
        knowledge_enabled=enabled,
        knowledge_database_url=f"sqlite+aiosqlite:///{tmp_path / 'knowledge_db' / 'knowledge.db'}",
        knowledge_okf_root=tmp_path / "knowledge_okf",
        knowledge_query_timeout_seconds=query_timeout,
        knowledge_refresh_on_stale=refresh_on_stale,
        knowledge_verify_full_graph_on_every_query=verify_every_query,
        knowledge_tool_max_chars=tool_max_chars,
        knowledge_max_coding_refreshes=max_coding_refreshes,
        knowledge_max_enrichment_refreshes=max_enrichment_refreshes,
        default_llm_provider="mock",
    )


def test_m2f4_settings_defaults_and_bounds(tmp_path: Path) -> None:
    """Verify defaults and inclusive validation boundaries for the six M2F.4 settings."""
    defaults = Settings(
        workspaces_root=tmp_path / "ws",
        database_url=f"sqlite+aiosqlite:///{tmp_path}/app.db",
    )
    assert defaults.knowledge_tool_max_chars == 6000
    assert defaults.knowledge_query_timeout_seconds == 5.0
    assert defaults.knowledge_refresh_on_stale is True
    assert defaults.knowledge_max_coding_refreshes == 3
    assert defaults.knowledge_max_enrichment_refreshes == 2
    assert defaults.knowledge_verify_full_graph_on_every_query is False

    # Valid boundary values
    bounded = Settings(
        workspaces_root=tmp_path / "ws",
        database_url=f"sqlite+aiosqlite:///{tmp_path}/app.db",
        knowledge_tool_max_chars=500,
        knowledge_query_timeout_seconds=60.0,
        knowledge_refresh_on_stale=False,
        knowledge_max_coding_refreshes=0,
        knowledge_max_enrichment_refreshes=10,
        knowledge_verify_full_graph_on_every_query=True,
    )
    assert bounded.knowledge_tool_max_chars == 500
    assert bounded.knowledge_query_timeout_seconds == 60.0
    assert bounded.knowledge_max_coding_refreshes == 0
    assert bounded.knowledge_max_enrichment_refreshes == 10

    upper = Settings(
        workspaces_root=tmp_path / "ws",
        database_url=f"sqlite+aiosqlite:///{tmp_path}/app.db",
        knowledge_tool_max_chars=32_000,
        knowledge_query_timeout_seconds=0.11,
        knowledge_max_coding_refreshes=20,
        knowledge_max_enrichment_refreshes=0,
    )
    assert upper.knowledge_tool_max_chars == 32_000
    assert upper.knowledge_max_coding_refreshes == 20

    invalid_cases = [
        {"knowledge_tool_max_chars": 499},
        {"knowledge_tool_max_chars": 32_001},
        {"knowledge_query_timeout_seconds": 0.1},
        {"knowledge_query_timeout_seconds": 0.0},
        {"knowledge_query_timeout_seconds": 60.1},
        {"knowledge_max_coding_refreshes": -1},
        {"knowledge_max_coding_refreshes": 21},
        {"knowledge_max_enrichment_refreshes": -1},
        {"knowledge_max_enrichment_refreshes": 11},
    ]
    for kwargs in invalid_cases:
        with pytest.raises(ValidationError):
            Settings(
                workspaces_root=tmp_path / "ws",
                database_url=f"sqlite+aiosqlite:///{tmp_path}/app.db",
                **kwargs,
            )


def test_path_validation_and_dotfile_normalization() -> None:
    """Verify path traversal/absolute/null-byte rejection and clean dotfile normalization."""
    assert _normalize_and_validate_repo_file_path("app/main.py") == "app/main.py"
    assert _normalize_and_validate_repo_file_path("./app/main.py") == "app/main.py"
    assert _normalize_and_validate_repo_file_path(".github/workflows/ci.yml") == ".github/workflows/ci.yml"
    assert _normalize_and_validate_repo_file_path("./.github/workflows/ci.yml") == ".github/workflows/ci.yml"

    for bad_path in ("", "   ", ".", "./", "../secret.py", "app/../secret.py", "/etc/passwd", "a\x00b.py", r"app\main.py"):
        with pytest.raises(ValueError):
            _normalize_and_validate_repo_file_path(bad_path)


@pytest.mark.asyncio
async def test_retrieval_methods_return_accurate_deterministic_data(tmp_path: Path) -> None:
    """Verify all 4 structured retrieval methods against a built repository snapshot."""
    settings = _make_settings(tmp_path)
    repo = settings.workspaces_root / "task-repo"
    _create_rich_demo_repo(repo)
    _init_git_repo(repo)

    service = KnowledgeService(settings)
    try:
        analysis = await service.analyze_repository(repo, task_id="task-1")
        snap_id = analysis.metadata.snapshot_id
        assert snap_id is not None

        # 1. query_repo_architecture: summary
        arch_summary = await service.query_repo_architecture(repo, snap_id, section="summary")
        assert isinstance(arch_summary, RepoArchitectureQueryResult)
        assert arch_summary.success is True
        assert arch_summary.freshness == "verified_live"
        assert arch_summary.refreshes_consumed == 0
        assert arch_summary.repository is not None
        assert arch_summary.repository.name == "task-repo"
        assert arch_summary.total_files == analysis.metadata.total_files
        assert arch_summary.total_modules == 7
        assert arch_summary.prod_module_count == 5
        assert arch_summary.test_module_count == 2
        assert arch_summary.total_symbols > 0
        assert any(fw.name == "FastAPI" for fw in arch_summary.frameworks)

        # 2. query_repo_architecture: modules + pagination
        mods_p1 = await service.query_repo_architecture(
            repo, snap_id, section="modules", test_only=False, limit=2, offset=0
        )
        mods_p2 = await service.query_repo_architecture(
            repo, snap_id, section="modules", test_only=False, limit=2, offset=2
        )
        assert mods_p1.returned == 2
        assert mods_p1.truncated is True
        assert all(not m.is_test_file for m in mods_p1.modules)
        assert mods_p2.returned == 2
        assert {m.id for m in mods_p1.modules}.isdisjoint(m.id for m in mods_p2.modules)

        test_mods = await service.query_repo_architecture(
            repo, snap_id, section="modules", test_only=True, limit=10
        )
        assert test_mods.returned == 2
        assert test_mods.truncated is False
        assert all(m.is_test_file for m in test_mods.modules)

        # 3. query_repo_architecture: dependencies & unresolved_imports
        deps_res = await service.query_repo_architecture(repo, snap_id, section="dependencies", limit=1, offset=0)
        assert deps_res.success is True
        assert deps_res.returned == 1
        assert deps_res.total_available == 2
        assert deps_res.truncated is True

        unresolved_res = await service.query_repo_architecture(repo, snap_id, section="unresolved_imports")
        assert unresolved_res.success is True
        assert any(
            rec.resolution.imported_name == "helper_fn"
            and rec.source_file_path == "app/services/billing.py"
            for rec in unresolved_res.unresolved_imports
        )

        # 4. inspect_module_knowledge: grouped direct imports (multiple IMPORTS edges to app/math_ops.py)
        billing_mod = await service.inspect_module_knowledge(repo, snap_id, "./app/services/billing.py")
        assert isinstance(billing_mod, ModuleKnowledgeQueryResult)
        assert billing_mod.success is True
        assert billing_mod.freshness == "verified_live"
        assert billing_mod.module is not None
        assert billing_mod.module.file_path == "app/services/billing.py"
        assert [s.name for s in billing_mod.symbols] == ["compute_invoice"]
        math_imp = [g for g in billing_mod.direct_imports if g.target_path_or_name == "app/math_ops.py"]
        assert len(math_imp) == 1
        assert set(math_imp[0].imported_names) == {"add", "multiply"}
        assert len(math_imp[0].edges) == 2
        assert any(g.target_path_or_name == "fastapi" for g in billing_mod.direct_imports)
        assert any(r.resolution.imported_name == "helper_fn" for r in billing_mod.unresolved_imports)
        assert [m.file_path for m in billing_mod.reverse_importers] == ["app/api.py"]

        # Without external imports
        billing_internal = await service.inspect_module_knowledge(
            repo, snap_id, "app/services/billing.py", include_external_imports=False
        )
        assert all(g.target_entity_type == "Module" for g in billing_internal.direct_imports)

        # Missing or non-Python module returns clear module_not_found result
        missing_mod = await service.inspect_module_knowledge(repo, snap_id, "./.github/workflows/ci.yml")
        assert missing_mod.success is False
        assert missing_mod.reason == "module_not_found"
        assert missing_mod.file_path == ".github/workflows/ci.yml"
        assert "not found in tracked Python modules" in (missing_mod.error or "")

        # 5. query_symbols: exact, prefix, and file_path + determinism
        exact_sym = await service.query_symbols(repo, snap_id, qualified_name="Accumulator.push")
        assert isinstance(exact_sym, SymbolQueryResult)
        assert exact_sym.success is True
        assert exact_sym.returned == 1
        assert exact_sym.symbols[0].qualified_name == "Accumulator.push"

        prefix_sym_1 = await service.query_symbols(repo, snap_id, qualified_name_prefix="Accumulator")
        prefix_sym_2 = await service.query_symbols(repo, snap_id, qualified_name_prefix="Accumulator")
        assert prefix_sym_1 == prefix_sym_2
        assert [s.qualified_name for s in prefix_sym_1.symbols] == [
            "Accumulator",
            "Accumulator.__init__",
            "Accumulator.push",
        ]

        empty_sym = await service.query_symbols(repo, snap_id, qualified_name="DoesNotExist")
        assert empty_sym.success is True
        assert empty_sym.symbols == ()
        assert empty_sym.returned == 0

        # 6. query_related_tests + min_confidence filtering
        all_tests = await service.query_related_tests(repo, snap_id, "app/math_ops.py", min_confidence="all")
        high_tests = await service.query_related_tests(repo, snap_id, "app/math_ops.py", min_confidence="high")
        assert isinstance(all_tests, RelatedTestsQueryResult)
        assert all_tests.success is True
        assert any(m.test_file_path == "tests/test_math_ops.py" and m.confidence == "high" for m in all_tests.matches)
        assert any(m.test_file_path == "tests/test_billing_import_only.py" and m.confidence == "low" for m in all_tests.matches)
        assert all(m.confidence == "high" for m in high_tests.matches)
        assert len(high_tests.matches) < len(all_tests.matches)
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_input_validation_and_path_traversal_on_retrieval_methods(tmp_path: Path) -> None:
    """Reject traversal, absolute paths, invalid bounds, and conflicting filters before querying."""
    settings = _make_settings(tmp_path)
    repo = settings.workspaces_root / "task-repo"
    _create_rich_demo_repo(repo)
    service = KnowledgeService(settings)
    try:
        analysis = await service.analyze_repository(repo, task_id="task-val")
        snap_id = analysis.metadata.snapshot_id

        with pytest.raises(ValueError):
            await service.inspect_module_knowledge(repo, snap_id, "../secret.py")
        with pytest.raises(ValueError):
            await service.inspect_module_knowledge(repo, snap_id, "/etc/passwd")
        with pytest.raises(ValueError):
            await service.inspect_module_knowledge(repo, snap_id, "app\x00.py")
        with pytest.raises(ValueError):
            await service.query_symbols(repo, snap_id)
        with pytest.raises(ValueError):
            await service.query_symbols(
                repo, snap_id, qualified_name="a", qualified_name_prefix="b"
            )
        with pytest.raises(ValueError):
            await service.query_repo_architecture(repo, snap_id, limit=0)
        with pytest.raises(ValueError):
            await service.query_repo_architecture(repo, snap_id, limit=51)
        with pytest.raises(ValueError):
            await service.query_repo_architecture(repo, snap_id, offset=-1)
        with pytest.raises(ValueError):
            await service.query_related_tests(repo, snap_id, "../tests.py")
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_identity_mismatch_missing_and_disabled_fail_closed(tmp_path: Path) -> None:
    """Distinguish workspace identity mismatch, missing snapshot, and disabled retrieval without refresh."""
    settings = _make_settings(tmp_path)
    repo_a = settings.workspaces_root / "repo-a"
    repo_b = settings.workspaces_root / "repo-b"
    _create_rich_demo_repo(repo_a)
    _create_rich_demo_repo(repo_b)
    _init_git_repo(repo_a, remote_url="https://github.com/example/repo-a.git")
    _init_git_repo(repo_b, remote_url="https://github.com/example/repo-b.git")

    service = KnowledgeService(settings)
    try:
        analysis_a = await service.analyze_repository(repo_a, task_id="task-a")
        snap_a = analysis_a.metadata.snapshot_id
        assert snap_a is not None

        # Cross-workspace snapshot ID must fail closed with workspace_identity_mismatch (never rebuilds)
        with patch.object(
            service,
            "_analyze_repository_unlocked",
            side_effect=AssertionError("must not refresh on identity mismatch"),
        ):
            mismatch = await service.inspect_module_knowledge(
                repo_b, snap_a, "app/math_ops.py", refresh_on_stale=True
            )
        assert mismatch.success is False
        assert mismatch.reason == "workspace_identity_mismatch"
        assert mismatch.freshness == "unavailable"
        assert mismatch.refreshes_consumed == 0

        # Missing / None / empty snapshot_id fails closed with snapshot_missing (never falls back)
        for bad_snap in (None, "", "snap:does-not-exist"):
            missing = await service.query_repo_architecture(repo_a, bad_snap)
            assert missing.success is False
            assert missing.reason == "snapshot_missing"
            assert missing.refreshes_consumed == 0
    finally:
        await service.close()

    disabled_settings = _make_settings(tmp_path, enabled=False)
    disabled_service = KnowledgeService(disabled_settings)
    try:
        disabled_res = await disabled_service.query_repo_architecture(repo_a, "snap:any")
        assert disabled_res.success is False
        assert disabled_res.reason == "knowledge_disabled"
        disabled_target = await disabled_service.build_targeted_retrieval_context(
            repo_a, "snap:any", ["app/math_ops.py"]
        )
        assert disabled_target.context == ""
        assert disabled_target.freshness == "unavailable"
        assert disabled_target.refreshes_consumed == 0
    finally:
        await disabled_service.close()


@pytest.mark.asyncio
async def test_content_drift_refresh_and_stale_exhaustion(tmp_path: Path) -> None:
    """Verify content drift triggers single refresh when allowed and fails closed when disabled/exhausted."""
    settings = _make_settings(tmp_path)
    repo = settings.workspaces_root / "task-repo"
    _create_rich_demo_repo(repo)
    _init_git_repo(repo)

    service = KnowledgeService(settings)
    try:
        analysis0 = await service.analyze_repository(repo, task_id="task-drift")
        snap0 = analysis0.metadata.snapshot_id
        assert snap0 is not None

        # Modify workspace source file -> content_fingerprint drifts while repo_id stays identical
        (repo / "app" / "math_ops.py").write_text(
            '"""Core math operations."""\n\n'
            "def add(a: int, b: int) -> int:\n"
            "    return a + b\n\n"
            "def subtract(a: int, b: int) -> int:\n"
            "    return a - b\n",
            encoding="utf-8",
        )

        # When refresh_on_stale=False -> fail closed as stale_exhausted with 0 refreshes consumed
        stale_res = await service.inspect_module_knowledge(
            repo, snap0, "app/math_ops.py", refresh_on_stale=False
        )
        assert stale_res.success is False
        assert stale_res.freshness == "stale_exhausted"
        assert stale_res.reason == "stale_exhausted"
        assert stale_res.refreshes_consumed == 0
        assert stale_res.module is None

        # When refresh_on_stale=True -> refreshes once, returns new snapshot_id and new symbol
        refreshed_res = await service.inspect_module_knowledge(
            repo, snap0, "app/math_ops.py", task_id="task-drift", refresh_on_stale=True
        )
        assert refreshed_res.success is True
        assert refreshed_res.freshness == "refreshed"
        assert refreshed_res.refreshed is True
        assert refreshed_res.refreshes_consumed == 1
        assert refreshed_res.snapshot_id is not None
        assert refreshed_res.snapshot_id != snap0
        assert any(s.name == "subtract" for s in refreshed_res.symbols)
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_three_level_graph_integrity_verification_and_cache(tmp_path: Path) -> None:
    """Verify Level A/B/C integrity checks, _verified_snapshot_digests cache, and strict mode."""
    settings = _make_settings(tmp_path, verify_every_query=False)
    repo = settings.workspaces_root / "task-repo"
    _create_rich_demo_repo(repo)
    _init_git_repo(repo)

    service = KnowledgeService(settings)
    try:
        analysis = await service.analyze_repository(repo, task_id="task-int")
        snap_id = analysis.metadata.snapshot_id
        assert snap_id is not None
    finally:
        await service.close()

    # Fresh service without warmed cache must run full Level C verification once and then cache it
    service2 = KnowledgeService(settings)
    try:
        assert not service2._verified_snapshot_digests
        first = await service2.query_symbols(repo, snap_id, qualified_name="add")
        assert first.success is True
        assert any(key[0] == snap_id for key in service2._verified_snapshot_digests)

        # Second call hits cache and does not re-run load_snapshot when verify_full_graph_on_every_query=False
        store = await service2._ensure_store_initialized()
        assert store is not None
        with patch.object(
            store,
            "load_snapshot",
            side_effect=AssertionError("cached snapshot should skip full load_snapshot"),
        ):
            second = await service2.query_symbols(repo, snap_id, qualified_name="multiply")
            assert second.success is True

        # Level B tampering on queried row IS detected even when digest is cached, and evicts cache!
        async with store._engine.begin() as conn:  # type: ignore[union-attr]
            await conn.execute(
                text(
                    "UPDATE knowledge_nodes SET payload_json = '{\"bad\": true}' "
                    "WHERE snapshot_id = :sid AND entity_type = 'Symbol' AND qualified_name = 'add'"
                ),
                {"sid": snap_id},
            )
        tampered_b = await service2.query_symbols(repo, snap_id, qualified_name="add")
        assert tampered_b.success is False
        assert tampered_b.reason == "integrity_verification_failed"
        assert not any(key[0] == snap_id for key in service2._verified_snapshot_digests)
    finally:
        await service2.close()

    # Now restore clean snapshot and test unqueried row tampering caught by uncached service and strict mode
    settings_strict = _make_settings(tmp_path / "strict", verify_every_query=True)
    repo_strict = settings_strict.workspaces_root / "repo-strict"
    _create_rich_demo_repo(repo_strict)
    _init_git_repo(repo_strict)
    svc_strict = KnowledgeService(settings_strict)
    try:
        analysis_s = await svc_strict.analyze_repository(repo_strict, task_id="task-strict")
        snap_s = analysis_s.metadata.snapshot_id
        assert snap_s is not None
        store_s = await svc_strict._ensure_store_initialized()
        assert store_s is not None

        # First query succeeds & populates cache
        assert (await svc_strict.query_symbols(repo_strict, snap_s, qualified_name="add")).success is True

        # Delete an unrelated, unreferenced symbol + its DEFINES edge in SQLite (another file!)
        syms_bill = await store_s.find_symbols(snap_s, file_path="app/math_ops.py")
        target_sym = next(s for s in syms_bill if s.qualified_name == "Accumulator.__init__")
        async with store_s._engine.begin() as conn:  # type: ignore[union-attr]
            await conn.execute(
                text(
                    "DELETE FROM knowledge_edges WHERE snapshot_id = :sid AND (source_id = :sid_id OR target_id = :sid_id)"
                ),
                {"sid": snap_s, "sid_id": target_sym.id},
            )
            await conn.execute(
                text(
                    "DELETE FROM knowledge_nodes WHERE snapshot_id = :sid AND entity_id = :eid"
                ),
                {"sid": snap_s, "eid": target_sym.id},
            )

        # In verify_full_graph_on_every_query=True mode, querying 'compute_invoice' (unrelated file) fails closed on Level C!
        res_strict = await svc_strict.query_symbols(repo_strict, snap_s, qualified_name="compute_invoice")
        assert res_strict.success is False
        assert res_strict.reason == "integrity_verification_failed"
        assert not any(key[0] == snap_s for key in svc_strict._verified_snapshot_digests)

        # Level A legacy snapshot (NULL digest columns) fails closed as legacy_snapshot_unverified
        async with store_s._engine.begin() as conn:  # type: ignore[union-attr]
            await conn.execute(
                text(
                    "UPDATE repository_snapshots SET graph_digest_version = NULL, graph_sha256 = NULL "
                    "WHERE id = :sid"
                ),
                {"sid": snap_s},
            )
        legacy_res = await svc_strict.query_repo_architecture(repo_strict, snap_s)
        assert legacy_res.success is False
        assert legacy_res.reason == "legacy_snapshot_unverified"

        # Corruption / legacy unverified MUST fail closed without triggering refresh even if workspace drifted
        (repo_strict / "app" / "math_ops.py").write_text("def add(a, b): return a + b\n", encoding="utf-8")
        with patch.object(
            svc_strict,
            "_analyze_repository_unlocked",
            side_effect=AssertionError("must never refresh corrupt/legacy snapshot"),
        ):
            corrupt_drift_res = await svc_strict.query_repo_architecture(repo_strict, snap_s, refresh_on_stale=True)
        assert corrupt_drift_res.success is False
        assert corrupt_drift_res.reason == "legacy_snapshot_unverified"
    finally:
        await svc_strict.close()


@pytest.mark.asyncio
async def test_targeted_retrieval_context_and_refresh_attempt_accounting(tmp_path: Path) -> None:
    """Verify enrichment formatting, bounding, safe path filtering, and failed-rebuild budget accounting."""
    settings = _make_settings(tmp_path)
    repo = settings.workspaces_root / "task-repo"
    _create_rich_demo_repo(repo)
    _init_git_repo(repo)

    service = KnowledgeService(settings)
    try:
        analysis0 = await service.analyze_repository(repo, task_id="task-enr")
        snap0 = analysis0.metadata.snapshot_id
        assert snap0 is not None

        # Clean read: consumes 0 refreshes, excludes unsafe traversal entries cleanly
        clean = await service.build_targeted_retrieval_context(
            repo,
            snap0,
            ["../evil.py", "app/services/billing.py"],
            max_chars=2000,
            task_id="task-enr",
        )
        assert isinstance(clean, TargetedRetrievalResult)
        assert clean.freshness == "verified_live"
        assert clean.refreshes_consumed == 0
        assert clean.snapshot_id == snap0
        assert "app/services/billing.py" in clean.context
        assert "app/api.py" in clean.context
        assert "helper_fn" in clean.context
        assert len(clean.context) <= 2000

        # Empty / missing target files -> 0 refreshes
        empty_res = await service.build_targeted_retrieval_context(repo, snap0, [])
        assert empty_res.context == ""
        assert empty_res.refreshes_consumed == 0

        # Modify workspace -> stale_exhausted when refresh_on_stale=False (0 refreshes consumed)
        (repo / "app" / "math_ops.py").write_text(
            '"""Modified math ops."""\n\n'
            "def add(a: int, b: int) -> int:\n"
            "    return a + b + 1\n",
            encoding="utf-8",
        )
        stale_enr = await service.build_targeted_retrieval_context(
            repo, snap0, ["app/math_ops.py"], refresh_on_stale=False
        )
        assert stale_enr.context == ""
        assert stale_enr.freshness == "stale_exhausted"
        assert stale_enr.refreshes_consumed == 0

        # Failed rebuild attempt when stale & refresh_on_stale=True MUST return refreshes_consumed=1!
        with patch.object(
            service._builder,
            "build_with_report",
            side_effect=GraphValidationError(
                [
                    ValidationIssue(
                        code="SIM_ERR",
                        severity="error",
                        message="simulated validation failure",
                    )
                ]
            ),
        ):
            failed_rebuild = await service.build_targeted_retrieval_context(
                repo, snap0, ["app/math_ops.py"], refresh_on_stale=True, task_id="task-enr"
            )
        assert failed_rebuild.context == ""
        assert failed_rebuild.freshness == "unavailable"
        assert failed_rebuild.refreshes_consumed == 1
        assert failed_rebuild.snapshot_id is None
        assert "simulated validation failure" in (failed_rebuild.error or "")

        # Successful SQLite save failure during rebuild also consumes 1 refresh and fails closed cleanly
        store = await service._ensure_store_initialized()
        assert store is not None
        with patch.object(
            store,
            "save_snapshot",
            side_effect=OSError("disk full"),
        ):
            unpersisted_rebuild = await service.build_targeted_retrieval_context(
                repo, snap0, ["app/math_ops.py"], refresh_on_stale=True, task_id="task-enr"
            )
        assert unpersisted_rebuild.context == ""
        assert unpersisted_rebuild.freshness == "unavailable"
        assert unpersisted_rebuild.refreshes_consumed == 1
        assert unpersisted_rebuild.snapshot_id is None

        # Successful rebuild consumes 1 refresh and returns updated snapshot_id + context
        ok_rebuild = await service.build_targeted_retrieval_context(
            repo, snap0, ["app/math_ops.py"], refresh_on_stale=True, task_id="task-enr"
        )
        assert ok_rebuild.freshness == "refreshed"
        assert ok_rebuild.refreshes_consumed == 1
        assert ok_rebuild.snapshot_id is not None
        assert ok_rebuild.snapshot_id != snap0
        assert "app/math_ops.py" in ok_rebuild.context
        assert "tests/test_math_ops.py" in ok_rebuild.context
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_timeout_worker_tracking_step_b_exemption_and_shutdown(tmp_path: Path) -> None:
    """Verify Step A/C query timeouts vs Step B exemption, worker tracking, cancellation, and close() draining."""
    # 1. Step A timeout leaves running worker thread tracked until exit and close() drains it
    timeout_settings = _make_settings(tmp_path / "t1", query_timeout=0.15)
    repo1 = timeout_settings.workspaces_root / "repo1"
    _create_rich_demo_repo(repo1)
    _init_git_repo(repo1)

    svc1 = KnowledgeService(timeout_settings, close_drain_timeout_seconds=2.0)
    analysis1 = await svc1.analyze_repository(repo1, task_id="task-t1")
    snap1 = analysis1.metadata.snapshot_id
    assert snap1 is not None

    worker_entered = threading.Event()
    release_worker = threading.Event()
    orig_compute = __import__(
        "app.knowledge.service", fromlist=["_compute_live_workspace_identity"]
    )._compute_live_workspace_identity

    def _slow_identity(ws: Any, builder: KnowledgeGraphBuilder) -> Any:
        worker_entered.set()
        release_worker.wait(timeout=3.0)
        return orig_compute(ws, builder)

    with patch("app.knowledge.service._compute_live_workspace_identity", side_effect=_slow_identity):
        timed_out_res = await svc1.query_symbols(repo1, snap1, qualified_name="add")

    assert worker_entered.is_set()
    assert timed_out_res.success is False
    assert timed_out_res.reason == "query_timeout"
    assert timed_out_res.freshness == "unavailable"
    # Active async op unwound, but worker thread remains tracked until thread exits
    assert svc1._active_ops == 0
    assert svc1._active_threads >= 1
    assert not svc1._threads_drained.is_set()

    close_task = asyncio.create_task(svc1.close())
    await asyncio.sleep(0.05)
    assert not close_task.done()
    release_worker.set()
    await asyncio.wait_for(close_task, timeout=10.0)
    assert svc1._active_threads == 0
    assert svc1._closed is True

    # 2. Step B (_analyze_repository_unlocked) exceeding query_timeout is NOT aborted by Step A timeout,
    #    and retrieval accepted before close() finishes cleanly inside single _track_active_op()
    # Use a comfortable Step A timeout (1.5s) while making Step B exceed that query_timeout (>1.5s)
    # OR mock _slow_step_b wait cleanly; using query_timeout=1.0s avoids false Step A git-CLI timeouts.
    svc2_settings = _make_settings(tmp_path / "t2", query_timeout=1.0)
    repo2 = svc2_settings.workspaces_root / "repo2"
    _create_rich_demo_repo(repo2)
    _init_git_repo(repo2)
    svc2 = KnowledgeService(svc2_settings, close_drain_timeout_seconds=10.0)
    analysis2 = await svc2.analyze_repository(repo2, task_id="task-t2")
    snap2 = analysis2.metadata.snapshot_id
    assert snap2 is not None

    # Mutate file so Step B triggers
    (repo2 / "app" / "math_ops.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a + b\n\ndef extra() -> int:\n    return 42\n",
        encoding="utf-8",
    )

    step_b_entered = asyncio.Event()
    step_b_release = asyncio.Event()
    orig_unlocked = svc2._analyze_repository_unlocked

    async def _slow_step_b(*args: Any, **kwargs: Any) -> Any:
        step_b_entered.set()
        await step_b_release.wait()
        # Sleep longer than knowledge_query_timeout_seconds (1.0s) inside Step B to prove exemption
        await asyncio.sleep(1.2)
        return await orig_unlocked(*args, **kwargs)

    with patch.object(svc2, "_analyze_repository_unlocked", side_effect=_slow_step_b):
        query_task = asyncio.create_task(
            svc2.query_symbols(repo2, snap2, qualified_name="extra", task_id="task-t2")
        )
        # Never wait unboundedly: fail fast if Step A exited or timed out before Step B began
        step_b_wait_task = asyncio.create_task(step_b_entered.wait())
        try:
            await asyncio.wait(
                {step_b_wait_task, query_task},
                timeout=5.0,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            if not step_b_wait_task.done():
                step_b_wait_task.cancel()
        if not step_b_entered.is_set():
            if query_task.done():
                unexpected = query_task.result()
                pytest.fail(
                    f"Step B was never entered because Step A returned early: {unexpected}"
                )
            query_task.cancel()
            pytest.fail("Timed out waiting for Step B to enter")

        # Initiate shutdown while Step B is active: new ops must reject, existing op MUST complete!
        close_task2 = asyncio.create_task(svc2.close())
        await asyncio.sleep(0.02)
        with pytest.raises(RuntimeError, match="closing or closed"):
            await svc2.query_symbols(repo2, snap2, qualified_name="add")

        step_b_release.set()
        res2 = await asyncio.wait_for(query_task, timeout=10.0)
        await asyncio.wait_for(close_task2, timeout=10.0)

    assert res2.success is True
    assert res2.freshness == "refreshed"
    assert res2.refreshes_consumed == 1
    assert res2.returned == 1

    # 3. Step C SQLite query timeout + external CancelledError propagation
    # Use 1.0s query timeout so fast Step A identity verification never false-triggers before Step C.
    svc3 = KnowledgeService(_make_settings(tmp_path / "t3", query_timeout=1.0))
    try:
        analysis3 = await svc3.analyze_repository(repo1, task_id="task-t3")
        snap3 = analysis3.metadata.snapshot_id
        assert snap3 is not None
        store3 = await svc3._ensure_store_initialized()
        assert store3 is not None

        step_c_entered = asyncio.Event()

        async def _slow_find(*args: Any, **kwargs: Any) -> Any:
            step_c_entered.set()
            await asyncio.sleep(2.0)
            return []

        with patch.object(store3, "find_symbols", side_effect=_slow_find):
            step_c_timeout = await svc3.query_symbols(repo1, snap3, qualified_name="add")
        assert step_c_entered.is_set()
        assert step_c_timeout.success is False
        assert step_c_timeout.reason == "query_timeout"
        assert svc3._active_ops == 0

        # External CancelledError MUST propagate uncaught from build_targeted_retrieval_context & retrieval methods
        cancel_entered = asyncio.Event()

        async def _block_for_cancel(*args: Any, **kwargs: Any) -> Any:
            cancel_entered.set()
            await asyncio.sleep(5.0)
            return []

        with patch.object(store3, "find_symbols", side_effect=_block_for_cancel):
            t_cancel = asyncio.create_task(
                svc3.query_symbols(repo1, snap3, qualified_name="add")
            )
            await asyncio.wait_for(cancel_entered.wait(), timeout=5.0)
            t_cancel.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(t_cancel, timeout=5.0)
        assert svc3._active_ops == 0

        cancel_target_entered = asyncio.Event()

        async def _block_target_cancel(*args: Any, **kwargs: Any) -> Any:
            cancel_target_entered.set()
            await asyncio.sleep(5.0)
            return None

        with patch.object(store3, "get_module_by_path", side_effect=_block_target_cancel):
            t_target_cancel = asyncio.create_task(
                svc3.build_targeted_retrieval_context(repo1, snap3, ["app/math_ops.py"])
            )
            await asyncio.wait_for(cancel_target_entered.wait(), timeout=5.0)
            t_target_cancel.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(t_target_cancel, timeout=5.0)
        assert svc3._active_ops == 0
    finally:
        await asyncio.wait_for(svc3.close(), timeout=5.0)


@pytest.mark.asyncio
async def test_bounded_pagination_offset_and_unresolved_imports_fetch_cap(tmp_path: Path) -> None:
    """Enforce bounded offset and DB-level source_file_path pagination with accurate truncation."""
    import app.knowledge.service as svc_mod

    settings = _make_settings(tmp_path)
    repo = settings.workspaces_root / "repo-page"
    (repo / "app").mkdir(parents=True)
    (repo / "app" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "app" / "b_file.py").write_text(
        "from missing_b1 import b1\nfrom missing_b2 import b2\n",
        encoding="utf-8",
    )
    (repo / "app" / "a_file.py").write_text(
        "from missing_a1 import a1\nfrom missing_a2 import a2\nfrom missing_a3 import a3\n",
        encoding="utf-8",
    )
    _init_git_repo(repo)

    service = KnowledgeService(settings)
    try:
        analysis = await service.analyze_repository(repo, task_id="task-page")
        snap_id = analysis.metadata.snapshot_id
        assert snap_id is not None

        # 1. Excessive offset is rejected up front across paginated methods
        for too_large in (svc_mod._RETRIEVAL_MAX_OFFSET + 1, 10_000_000):
            with pytest.raises(ValueError, match="offset must be an integer in"):
                await service.query_repo_architecture(
                    repo, snap_id, section="unresolved_imports", offset=too_large
                )
            with pytest.raises(ValueError, match="offset must be an integer in"):
                await service.query_repo_architecture(
                    repo, snap_id, section="modules", offset=too_large
                )
            with pytest.raises(ValueError, match="offset must be an integer in"):
                await service.query_symbols(
                    repo, snap_id, file_path="app/a_file.py", offset=too_large
                )

        # 2. Boundary offset (_RETRIEVAL_MAX_OFFSET) fetches limit + 1 via DB-level offset/sort
        store = await service._ensure_store_initialized()
        assert store is not None
        recorded_calls: list[dict[str, Any]] = []
        orig_get_res = store.get_import_resolutions

        async def _spy_get_res(*args: Any, **kwargs: Any) -> Any:
            recorded_calls.append(dict(kwargs))
            return await orig_get_res(*args, **kwargs)

        with patch.object(store, "get_import_resolutions", side_effect=_spy_get_res):
            max_offset_res = await service.query_repo_architecture(
                repo,
                snap_id,
                section="unresolved_imports",
                limit=50,
                offset=svc_mod._RETRIEVAL_MAX_OFFSET,
            )
        assert max_offset_res.success is True
        assert max_offset_res.returned == 0
        assert max_offset_res.total_available is None
        assert max_offset_res.truncated is False
        assert recorded_calls == [
            {
                "target_kinds": ("ambiguous", "unresolved"),
                "limit": 51,
                "offset": svc_mod._RETRIEVAL_MAX_OFFSET,
                "order_by": "source_file_path",
            }
        ]

        # 3. Deterministic (source_file_path, observation_id, binding_ordinal) order & page boundary truncation
        p1 = await service.query_repo_architecture(
            repo, snap_id, section="unresolved_imports", limit=3, offset=0
        )
        p2 = await service.query_repo_architecture(
            repo, snap_id, section="unresolved_imports", limit=3, offset=3
        )
        exact_end = await service.query_repo_architecture(
            repo, snap_id, section="unresolved_imports", limit=5, offset=0
        )
        assert [r.resolution.imported_name for r in p1.unresolved_imports] == ["a1", "a2", "a3"]
        assert [r.resolution.imported_name for r in p2.unresolved_imports] == ["b1", "b2"]
        assert p1.truncated is True
        assert p1.total_available is None
        assert p2.truncated is False
        assert p2.total_available is None
        assert exact_end.returned == 5
        assert exact_end.truncated is False
        assert exact_end.total_available is None
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_unresolved_imports_global_ordering_above_2000_records(tmp_path: Path) -> None:
    """Prove >2000 unresolved imports paginate globally in (source_file_path, obs_id, ordinal) order."""
    settings = _make_settings(tmp_path)
    repo = settings.workspaces_root / "repo-2k"
    (repo / "app").mkdir(parents=True)
    (repo / "app" / "__init__.py").write_text("", encoding="utf-8")
    # 2,001 unresolved bindings in app/a[1].py sort BEFORE app/a0.py in observation_id (%5B < 0),
    # yet app/a0.py sorts BEFORE app/a[1].py in global source_file_path order ('0' < '[').
    imports_a_bracket = "from missing_mod import " + ", ".join(f"sym_{i}" for i in range(2001))
    (repo / "app" / "a[1].py").write_text(imports_a_bracket + "\n", encoding="utf-8")
    (repo / "app" / "a0.py").write_text("from missing_anchor import anchor\n", encoding="utf-8")
    _init_git_repo(repo)

    service = KnowledgeService(settings)
    try:
        analysis = await service.analyze_repository(repo, task_id="task-2k", export_okf=False)
        snap_id = analysis.metadata.snapshot_id
        assert snap_id is not None

        store = await service._ensure_store_initialized()
        assert store is not None

        # Baseline proof: default observation order places all 2,001 a[1].py rows before a0.py
        obs_first_2001 = await store.get_import_resolutions(
            snap_id,
            target_kinds=("ambiguous", "unresolved"),
            limit=2001,
        )
        assert len(obs_first_2001) == 2001
        assert all(r.source_file_path == "app/a[1].py" for r in obs_first_2001)

        # Service retrieval must fetch only limit + 1 rows and return app/a0.py FIRST on page 1!
        recorded_calls: list[dict[str, Any]] = []
        orig_get_res = store.get_import_resolutions

        async def _spy_get_res(*args: Any, **kwargs: Any) -> Any:
            recorded_calls.append(dict(kwargs))
            return await orig_get_res(*args, **kwargs)

        with patch.object(store, "get_import_resolutions", side_effect=_spy_get_res):
            page1 = await service.query_repo_architecture(
                repo,
                snap_id,
                section="unresolved_imports",
                limit=5,
                offset=0,
            )
            page2 = await service.query_repo_architecture(
                repo,
                snap_id,
                section="unresolved_imports",
                limit=5,
                offset=5,
            )
            mod_info = await service.inspect_module_knowledge(
                repo,
                snap_id,
                "app/a[1].py",
                include_symbols=False,
                include_reverse_importers=False,
                limit=5,
            )

        assert page1.success is True
        assert page1.returned == 5
        assert page1.total_available is None
        assert page1.truncated is True
        assert page1.unresolved_imports[0].source_file_path == "app/a0.py"
        assert page1.unresolved_imports[0].resolution.imported_name == "anchor"
        assert all(r.source_file_path == "app/a[1].py" for r in page1.unresolved_imports[1:])

        assert page2.success is True
        assert page2.returned == 5
        assert page2.truncated is True
        assert all(r.source_file_path == "app/a[1].py" for r in page2.unresolved_imports)
        assert {
            r.resolution.resolution_id for r in page1.unresolved_imports
        }.isdisjoint(r.resolution.resolution_id for r in page2.unresolved_imports)

        assert mod_info.success is True
        assert len(mod_info.unresolved_imports) == 5
        assert mod_info.unresolved_imports_truncated is True

        assert recorded_calls == [
            {
                "target_kinds": ("ambiguous", "unresolved"),
                "limit": 6,
                "offset": 0,
                "order_by": "source_file_path",
            },
            {
                "target_kinds": ("ambiguous", "unresolved"),
                "limit": 6,
                "offset": 5,
                "order_by": "source_file_path",
            },
            {
                "target_kinds": ("ambiguous", "unresolved"),
                "source_file_path": "app/a[1].py",
                "limit": 6,
                "order_by": "source_file_path",
            },
        ]
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_direct_import_grouping_preserves_edges_and_truncation_metadata(tmp_path: Path) -> None:
    """Ensure direct-import grouping preserves raw edges/bindings (>200) and reports cap truncation accurately."""
    import app.knowledge.service as svc_mod

    settings = _make_settings(tmp_path)
    repo = settings.workspaces_root / "repo-group"
    (repo / "app").mkdir(parents=True)
    (repo / "app" / "__init__.py").write_text("", encoding="utf-8")

    # Generate 210 functions in target_a and import each via its own statement in importer.py (> 200 raw IMPORTS edges)
    target_a_lines = [f"def fn_{i}() -> int:\n    return {i}\n" for i in range(210)]
    (repo / "app" / "target_a.py").write_text("\n".join(target_a_lines), encoding="utf-8")
    (repo / "app" / "target_b.py").write_text("def extra() -> int:\n    return 1\n", encoding="utf-8")

    importer_lines = [f"from app.target_a import fn_{i}" for i in range(210)]
    importer_lines.append("from app.target_b import extra")
    (repo / "app" / "importer.py").write_text("\n".join(importer_lines) + "\n", encoding="utf-8")
    _init_git_repo(repo)

    service = KnowledgeService(settings)
    try:
        analysis = await service.analyze_repository(repo, task_id="task-group")
        snap_id = analysis.metadata.snapshot_id
        assert snap_id is not None

        # 1. Under default bounded cap (500), all 210 raw edges to target_a + 1 edge to target_b are preserved intact
        full_mod = await service.inspect_module_knowledge(
            repo, snap_id, "app/importer.py", limit=25
        )
        assert full_mod.success is True
        assert full_mod.direct_imports_truncated is False
        assert len(full_mod.direct_imports) == 2
        by_target = {g.target_path_or_name: g for g in full_mod.direct_imports}
        assert len(by_target["app/target_a.py"].edges) == 210
        assert len(by_target["app/target_a.py"].imported_names) == 210
        assert set(by_target["app/target_a.py"].imported_names) == {
            f"fn_{i}" for i in range(210)
        }
        assert len(by_target["app/target_b.py"].edges) == 1

        # 2. Target-count truncation (limit=1 with 2 distinct targets) preserves all raw edges of kept target
        target_capped = await service.inspect_module_knowledge(
            repo, snap_id, "app/importer.py", limit=1
        )
        assert target_capped.success is True
        assert len(target_capped.direct_imports) == 1
        assert target_capped.direct_imports_truncated is True
        assert len(target_capped.direct_imports[0].edges) == 210

        # 3. Raw fetch-cap overflow MUST set direct_imports_truncated=True even when grouped target count <= limit!
        store = await service._ensure_store_initialized()
        assert store is not None
        recorded_limits: list[int] = []
        orig_get_imports = store.get_module_direct_imports

        async def _spy_get_imports(*args: Any, **kwargs: Any) -> Any:
            recorded_limits.append(int(kwargs["limit"]))
            return await orig_get_imports(*args, **kwargs)

        with patch.object(svc_mod, "_DIRECT_IMPORTS_RAW_CAP", 150), patch.object(
            store, "get_module_direct_imports", side_effect=_spy_get_imports
        ):
            raw_capped = await service.inspect_module_knowledge(
                repo, snap_id, "app/importer.py", limit=25
            )
        assert recorded_limits == [151]
        assert raw_capped.success is True
        # Only 1 grouped target fell within first 150 edges (< limit=25), yet raw_capped truncated must be True!
        assert len(raw_capped.direct_imports) <= 25
        assert raw_capped.direct_imports_truncated is True
    finally:
        await service.close()
