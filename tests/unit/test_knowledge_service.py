"""Unit, lifecycle, cancellation, integrity, and multiprocessing tests for KnowledgeService (M2F.2)."""

from __future__ import annotations

import asyncio
import logging
import multiprocessing
import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, List, Optional
from unittest.mock import patch

import pytest
from sqlalchemy import text

from app.config.settings import Settings
from app.knowledge.builder import (
    DEFAULT_SCANNER_VERSION,
    SCHEMA_VERSION,
    KnowledgeGraphBuilder,
)
from app.knowledge.db_schema import repository_snapshots_table
from app.knowledge.fingerprints import SnapshotConsistencyError
from app.knowledge.okf_serializer import (
    OKFSerializationError,
    OKFSerializer,
    _artifact_prefix_for_target,
    validate_okf_directory,
)
from app.knowledge.schema import RepositorySnapshot
from app.knowledge.service import (
    KnowledgeService,
    RepositoryKnowledgeAnalysis,
    _extract_context_data_from_snapshot,
    _normalize_focus_paths,
)
from app.knowledge.sqlite_store import SnapshotPersistenceError, SQLiteKnowledgeStore
from app.repository_scanner.models import ScanConfig


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_git_repo(repo: Path) -> str:
    _git(repo, "init")
    _git(repo, "config", "user.email", "ci@example.com")
    _git(repo, "config", "user.name", "CI Runner")
    _git(repo, "remote", "add", "origin", "https://github.com/example/service-demo.git")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial commit")
    return _git(repo, "rev-parse", "HEAD")


def _create_mixed_demo_repo(repo: Path) -> None:
    (repo / "app").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "docs").mkdir()
    (repo / "README.md").write_text("# Demo Service\n", encoding="utf-8")
    (repo / "docs" / "notes.txt").write_text("architecture notes\n", encoding="utf-8")
    (repo / "logo.bin").write_bytes(b"\x00\x01\x02\x03PNG")
    (repo / "pyproject.toml").write_text(
        '[project]\nname = "demo-service"\nversion = "0.1.0"\n'
        'dependencies = ["fastapi>=0.110"]\n',
        encoding="utf-8",
    )
    (repo / "app" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "app" / "calc.py").write_text(
        "from fastapi import FastAPI\n\n"
        "class Calculator:\n"
        "    def add(self, a: int, b: int) -> int:\n"
        "        return a + b\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_calc.py").write_text(
        "import pytest\n"
        "from app.calc import Calculator\n\n"
        "def test_add():\n"
        "    assert Calculator().add(1, 2) == 3\n",
        encoding="utf-8",
    )


def _make_settings(
    tmp_path: Path,
    *,
    enabled: bool = True,
    db_url: Optional[str] = None,
    okf_root: Optional[Path] = None,
    workspaces_root: Optional[Path] = None,
    max_chars: int = 8000,
) -> Settings:
    ws_root = workspaces_root or (tmp_path / "workspaces")
    ws_root.mkdir(parents=True, exist_ok=True)
    actual_okf = okf_root or (tmp_path / "knowledge_okf")
    actual_db = db_url or f"sqlite+aiosqlite:///{tmp_path / 'knowledge_db' / 'knowledge.db'}"
    return Settings(
        app_env="testing",
        workspaces_root=ws_root,
        knowledge_enabled=enabled,
        knowledge_database_url=actual_db,
        knowledge_okf_root=actual_okf,
        knowledge_context_max_chars=max_chars,
        default_llm_provider="mock",
    )


def _mp_okf_export_loop(
    workspace_str: str,
    target_dir_str: str,
    iterations: int,
    error_queue: multiprocessing.Queue[str],
) -> None:
    """Top-level picklable multiprocessing worker contending on OKF export locks."""
    try:
        snapshot = KnowledgeGraphBuilder().build(Path(workspace_str))
        serializer = OKFSerializer()
        target_dir = Path(target_dir_str)
        for _ in range(iterations):
            res = serializer.serialize_incremental(
                snapshot,
                target_dir,
                validate=True,
                lock_timeout_seconds=10.0,
                allow_fallback=True,
            )
            if res.output_dir is not None and not validate_okf_directory(res.output_dir, raise_on_error=False).is_valid:
                error_queue.put("Export produced an invalid OKF directory")
                return
    except BaseException as exc:  # pragma: no cover - surfaced via queue assertion
        error_queue.put(f"{type(exc).__name__}: {exc}")


# ---------------------------------------------------------------------------
# Category 1: Complete Inventory, End-to-End Analysis & Dual Context Builders
# ---------------------------------------------------------------------------


async def test_analyze_repository_end_to_end_complete_inventory_persistence_and_okf(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "workspaces" / "task-e2e"
    _create_mixed_demo_repo(repo)
    commit_sha = _init_git_repo(repo)
    settings = _make_settings(tmp_path)

    async with KnowledgeService(settings=settings) as service:
        analysis = await service.analyze_repository(
            repo,
            task_id="task-e2e",
        )
        assert isinstance(analysis, RepositoryKnowledgeAnalysis)
        assert analysis.fallback_used is False
        assert analysis.error is None
        assert analysis.metadata.enabled is True
        assert analysis.metadata.reused_snapshot is False
        assert analysis.metadata.reuse_reason == "snapshot_missing"
        assert analysis.metadata.persisted is True
        assert analysis.metadata.snapshot_id is not None
        assert analysis.metadata.commit_sha == commit_sha
        assert analysis.metadata.graph_digest_version == "v1"
        assert analysis.metadata.graph_sha256 is not None
        assert len(analysis.metadata.graph_sha256) == 64
        assert analysis.metadata.verified_at is not None

        # Complete file_list includes non-Python and binary files.
        assert "README.md" in analysis.file_list
        assert "docs/notes.txt" in analysis.file_list
        assert "logo.bin" in analysis.file_list
        assert "pyproject.toml" in analysis.file_list
        assert "app/calc.py" in analysis.file_list
        assert "tests/test_calc.py" in analysis.file_list

        assert analysis.detected_framework == "FastAPI"
        assert analysis.detected_test_command == "pytest -v"
        assert "FastAPI" in analysis.metadata.framework_names
        assert "pytest" in analysis.metadata.framework_names

        assert analysis.metadata.okf_dir is not None
        assert analysis.metadata.okf_dir.exists()
        assert (analysis.metadata.okf_dir / "okf_manifest.json").is_file()
        assert "Repository contains" in analysis.repo_summary
        assert "Calculator" in analysis.architectural_context or "app/calc.py" in analysis.architectural_context


async def test_build_repo_summary_complete_load_vs_authoritative_file_list(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "workspaces" / "task-summary"
    _create_mixed_demo_repo(repo)
    _init_git_repo(repo)
    settings = _make_settings(tmp_path)

    async with KnowledgeService(settings=settings) as service:
        analysis = await service.analyze_repository(repo, task_id="task-summary", export_okf=False)
        snapshot_id = analysis.metadata.snapshot_id
        assert snapshot_id is not None
        assert service._store is not None

        loaded = await service._store.load_snapshot(snapshot_id, validate=True)
        assert loaded is not None

        summary_from_snapshot = await service.build_repo_summary(snapshot=loaded)
        summary_from_id = await service.build_repo_summary(snapshot_id=snapshot_id)
        assert summary_from_id == summary_from_snapshot
        assert "logo.bin" in summary_from_id or f"Repository contains {len(loaded.file_inventory)} files." in summary_from_id

        # Authoritative caller-supplied file_list must NOT call load_snapshot().
        with patch.object(
            service._store,
            "load_snapshot",
            side_effect=AssertionError("load_snapshot should not be called when file_list is supplied"),
        ):
            custom_summary = await service.build_repo_summary(
                snapshot_id=snapshot_id,
                file_list=["custom_only.txt"],
            )
        assert "Repository contains 1 files." in custom_summary
        assert "custom_only.txt" in custom_summary

        with pytest.raises(ValueError, match="requires at least one"):
            await service.build_repo_summary()


async def test_build_architectural_context_snapshot_vs_sqlite_and_max_chars(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "workspaces" / "task-ctx"
    _create_mixed_demo_repo(repo)
    _init_git_repo(repo)
    settings = _make_settings(tmp_path)

    async with KnowledgeService(settings=settings) as service:
        analysis = await service.analyze_repository(repo, task_id="task-ctx", export_okf=False)
        snapshot_id = analysis.metadata.snapshot_id
        assert snapshot_id is not None
        assert service._store is not None

        loaded = await service._store.load_snapshot(snapshot_id, validate=True)
        assert loaded is not None

        ctx_mem = await service.build_architectural_context(
            snapshot=loaded,
            focus_paths=["app/calc.py"],
        )
        ctx_sql = await service.build_architectural_context(
            snapshot_id=snapshot_id,
            focus_paths=["app/calc.py"],
        )
        for ctx in (ctx_mem, ctx_sql):
            assert snapshot_id in ctx
            assert "FastAPI" in ctx
            assert "app/calc.py" in ctx
            assert "Calculator" in ctx
            assert "tests/test_calc.py" in ctx

        bounded = await service.build_architectural_context(
            snapshot_id=snapshot_id,
            focus_paths=["app/calc.py"],
            max_chars=180,
        )
        assert len(bounded) <= 180
        assert bounded.endswith("...[truncated]")

        tight = await service.build_architectural_context(snapshot=loaded, max_chars=5)
        assert len(tight) == 5

        with pytest.raises(ValueError, match="positive integer"):
            await service.build_architectural_context(snapshot=loaded, max_chars=0)
        with pytest.raises(ValueError, match="requires either snapshot_id or snapshot"):
            await service.build_architectural_context()


# ---------------------------------------------------------------------------
# Category 2: Disabled Mode (knowledge_enabled=False)
# ---------------------------------------------------------------------------


async def test_disabled_mode_skips_builder_sqlite_and_okf(tmp_path: Path) -> None:
    repo = tmp_path / "workspaces" / "task-disabled"
    _create_mixed_demo_repo(repo)
    settings = _make_settings(tmp_path, enabled=False)

    builder = KnowledgeGraphBuilder()
    serializer = OKFSerializer()
    service = KnowledgeService(settings=settings, builder=builder, okf_serializer=serializer)

    try:
        with patch.object(builder, "build_with_report", side_effect=AssertionError("builder must not run")), \
             patch.object(serializer, "serialize_incremental", side_effect=AssertionError("OKF must not run")):
            analysis = await service.analyze_repository(repo, task_id="task-disabled")

        assert service._store is None
        assert service._initialized is False
        assert not (tmp_path / "knowledge_okf").exists()
        assert not (tmp_path / "knowledge_db").exists()

        assert analysis.metadata.enabled is False
        assert analysis.metadata.reuse_reason == "disabled"
        assert analysis.metadata.snapshot_id is None
        assert analysis.metadata.persisted is False
        assert analysis.metadata.okf_dir is None
        assert analysis.architectural_context == ""
        assert "README.md" in analysis.file_list
        assert "logo.bin" in analysis.file_list
        assert analysis.detected_framework == "Python"
        assert analysis.detected_test_command == "pytest -v"
        assert "Repository contains" in analysis.repo_summary

        with pytest.raises(ValueError, match="Unsafe task_id"):
            await service.analyze_repository(repo, task_id="../escape")
    finally:
        await service.close()


# ---------------------------------------------------------------------------
# Category 3: Mixed-Language Framework & Test-Command Precedence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("files", "expected_fw", "expected_cmd", "expected_fw_names"),
    [
        (
            {
                "pyproject.toml": '[project]\nname="x"\ndependencies=["fastapi"]\n',
                "app.py": "import fastapi\n",
                "tests/test_app.py": "import pytest\ndef test_ok(): pass\n",
            },
            "FastAPI",
            "pytest -v",
            ("FastAPI", "pytest"),
        ),
        (
            {
                "app.py": "def fn(): return 1\n",
                "tests/test_fn.py": "import pytest\ndef test_fn(): pass\n",
            },
            "Python",
            "pytest -v",
            ("pytest",),
        ),
        (
            {
                "app.py": "def fn(): return 1\n",
                "frontend/package.json": '{"name": "ui", "scripts": {"test": "jest"}}',
                "tests/test_fn.py": "def test_fn(): pass\n",
            },
            "Python",
            "pytest -v",
            (),
        ),
        (
            {
                "app.py": "def fn(): return 1\n",
                "package.json": '{"name": "mixed", "scripts": {"test": "jest"}}',
            },
            "Python",
            "npm test",
            (),
        ),
        (
            {
                "package.json": '{"name": "web", "scripts": {"test": "vitest"}}',
                "src/index.js": "export const x = 1;\n",
            },
            "Node.js",
            "npm test",
            (),
        ),
        (
            {
                "Cargo.toml": '[package]\nname = "r"\nversion = "0.1.0"\n',
                "src/main.rs": "fn main() {}\n",
            },
            "Rust",
            "cargo test",
            (),
        ),
        (
            {
                "go.mod": "module example.com/demo\n\ngo 1.22\n",
                "main.go": "package main\nfunc main() {}\n",
            },
            "Go",
            "go test ./...",
            (),
        ),
    ],
)
async def test_mixed_language_framework_and_test_command_precedence(
    tmp_path: Path,
    files: dict[str, str],
    expected_fw: str,
    expected_cmd: str,
    expected_fw_names: tuple[str, ...],
) -> None:
    repo = tmp_path / "workspaces" / "task-lang"
    for rel, content in files.items():
        fpath = repo / rel
        fpath.parent.mkdir(parents=True, exist_ok=True)
        fpath.write_text(content, encoding="utf-8")

    settings = _make_settings(tmp_path)
    async with KnowledgeService(settings=settings) as service:
        analysis = await service.analyze_repository(
            repo,
            task_id="task-lang",
            export_okf=False,
        )
        assert analysis.detected_framework == expected_fw
        assert analysis.detected_test_command == expected_cmd
        assert analysis.metadata.framework_names == expected_fw_names


# ---------------------------------------------------------------------------
# Category 4: Three-Part Lazy Init Cleanup, External Cancellations & Races
# ---------------------------------------------------------------------------


async def test_lazy_init_failure_and_cleanup_failure_preserves_original_exception(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = _make_settings(tmp_path)
    service = KnowledgeService(settings=settings)

    created_instances: List[Any] = []
    dispose_completed = False
    should_fail = True
    fail_dispose = True

    class FakeOwnedStore:
        def __init__(self, _url: str) -> None:
            created_instances.append(self)

        async def initialize(self) -> None:
            if should_fail:
                raise RuntimeError("init boom")

        async def dispose(self) -> None:
            nonlocal dispose_completed
            await asyncio.sleep(0)
            dispose_completed = True
            if fail_dispose:
                raise OSError("dispose boom")

    try:
        with patch("app.knowledge.service.SQLiteKnowledgeStore", FakeOwnedStore):
            with caplog.at_level(logging.WARNING):
                with pytest.raises(RuntimeError, match="init boom"):
                    await service.initialize()

            assert dispose_completed is True
            assert service._store is None
            assert service._initialized is False
            assert service._init_cleanup_store is None
            assert service._init_disposal_task is None
            assert service._init_cleanup_task is None
            assert any("dispose boom" in rec.message for rec in caplog.records)

            # Subsequent retry constructs a new store and succeeds cleanly.
            should_fail = False
            fail_dispose = False
            await service.initialize()
            assert len(created_instances) == 2
            assert service._store is created_instances[1]
            assert service._initialized is True
    finally:
        fail_dispose = False
        await service.close()


async def test_lazy_init_caller_cancelled_during_cleanup_preserves_cancellation_and_blocks_retry(
    tmp_path: Path,
) -> None:
    settings = _make_settings(tmp_path)
    service = KnowledgeService(settings=settings)

    dispose_started = asyncio.Event()
    release_dispose = asyncio.Event()
    dispose_completed = asyncio.Event()
    created_stores: List[Any] = []
    should_fail = True

    class FakeOwnedStore:
        def __init__(self, _url: str) -> None:
            created_stores.append(self)

        async def initialize(self) -> None:
            if should_fail:
                raise RuntimeError("init boom")

        async def dispose(self) -> None:
            dispose_started.set()
            await release_dispose.wait()
            dispose_completed.set()

    try:
        with patch("app.knowledge.service.SQLiteKnowledgeStore", FakeOwnedStore):
            first_task = asyncio.create_task(service.initialize())
            await dispose_started.wait()
            first_task.cancel()

            with pytest.raises(asyncio.CancelledError):
                await first_task

            assert service._store is None
            assert service._initialized is False
            assert service._init_cleanup_store is created_stores[0]
            assert service._init_disposal_task is not None
            assert service._init_cleanup_task is not None
            assert not service._init_disposal_task.cancelled()

            # Retry must stay blocked behind active disposal and must NOT create a second store yet.
            should_fail = False
            retry_task = asyncio.create_task(service.initialize())
            for _ in range(5):
                await asyncio.sleep(0)
            assert not retry_task.done()
            assert len(created_stores) == 1

            release_dispose.set()
            await dispose_completed.wait()
            await retry_task

            assert len(created_stores) == 2
            assert service._store is created_stores[1]
            assert service._initialized is True
            assert service._init_cleanup_store is None
            assert service._init_disposal_task is None
            assert service._init_cleanup_task is None
    finally:
        release_dispose.set()
        await service.close()


async def test_lazy_init_cancelled_during_initialize_cleans_up_before_propagating_cancellation(
    tmp_path: Path,
) -> None:
    settings = _make_settings(tmp_path)
    service = KnowledgeService(settings=settings)

    init_started = asyncio.Event()
    dispose_finished = False
    created_stores: List[Any] = []
    block_init = True

    class FakeOwnedStore:
        def __init__(self, _url: str) -> None:
            created_stores.append(self)

        async def initialize(self) -> None:
            if block_init:
                init_started.set()
                await asyncio.sleep(10)

        async def dispose(self) -> None:
            nonlocal dispose_finished
            await asyncio.sleep(0)
            dispose_finished = True

    try:
        with patch("app.knowledge.service.SQLiteKnowledgeStore", FakeOwnedStore):
            task = asyncio.create_task(service.initialize())
            await init_started.wait()
            task.cancel()

            with pytest.raises(asyncio.CancelledError):
                await task

            assert dispose_finished is True
            assert service._store is None
            assert service._initialized is False
            assert service._init_cleanup_store is None
            assert service._init_disposal_task is None
            assert service._init_cleanup_task is None

            block_init = False
            await service.initialize()
            assert len(created_stores) == 2
            assert service._initialized is True
    finally:
        await service.close()


async def test_external_cancel_of_cleanup_task_detached_blocks_retry_until_disposal_completes(
    tmp_path: Path,
) -> None:
    settings = _make_settings(tmp_path)
    service = KnowledgeService(settings=settings)

    dispose_started = asyncio.Event()
    release_dispose = asyncio.Event()
    dispose_calls = 0
    created_stores: List[Any] = []
    should_fail = True

    class FakeOwnedStore:
        def __init__(self, _url: str) -> None:
            created_stores.append(self)

        async def initialize(self) -> None:
            if should_fail:
                raise RuntimeError("init boom")

        async def dispose(self) -> None:
            nonlocal dispose_calls
            dispose_calls += 1
            dispose_started.set()
            await release_dispose.wait()

    try:
        with patch("app.knowledge.service.SQLiteKnowledgeStore", FakeOwnedStore):
            first_task = asyncio.create_task(service.initialize())
            await dispose_started.wait()
            first_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first_task

            cleanup_task = service._init_cleanup_task
            disposal_task = service._init_disposal_task
            assert cleanup_task is not None
            assert disposal_task is not None

            # Externally cancel the cleanup coordinator task while underlying dispose() is blocked.
            cleanup_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await cleanup_task

            assert service._init_cleanup_task is cleanup_task
            assert service._init_disposal_task is disposal_task
            assert service._init_cleanup_store is created_stores[0]
            assert not disposal_task.done()
            assert dispose_calls == 1

            # Retry attaches to the still-running disposal_task and cannot create a second store yet.
            should_fail = False
            retry_task = asyncio.create_task(service.initialize())
            for _ in range(5):
                await asyncio.sleep(0)
            assert not retry_task.done()
            assert len(created_stores) == 1
            assert dispose_calls == 1

            release_dispose.set()
            await retry_task

            assert len(created_stores) == 2
            assert dispose_calls == 1
            assert service._store is created_stores[1]
            assert service._initialized is True
            assert service._init_cleanup_store is None
            assert service._init_disposal_task is None
            assert service._init_cleanup_task is None
    finally:
        release_dispose.set()
        await service.close()


async def test_external_cancel_of_cleanup_and_disposal_restarts_disposal_and_preserves_init_error(
    tmp_path: Path,
) -> None:
    settings = _make_settings(tmp_path)
    service = KnowledgeService(settings=settings)

    first_dispose_started = asyncio.Event()
    second_dispose_started = asyncio.Event()
    release_second_dispose = asyncio.Event()
    dispose_calls = 0
    created_stores: List[Any] = []
    should_fail = True

    class FakeOwnedStore:
        def __init__(self, _url: str) -> None:
            created_stores.append(self)

        async def initialize(self) -> None:
            if should_fail:
                raise RuntimeError("init boom")

        async def dispose(self) -> None:
            nonlocal dispose_calls
            dispose_calls += 1
            if dispose_calls == 1:
                first_dispose_started.set()
                await asyncio.sleep(10)
            else:
                second_dispose_started.set()
                await release_second_dispose.wait()

    try:
        with patch("app.knowledge.service.SQLiteKnowledgeStore", FakeOwnedStore):
            # Uncancelled initialize() awaiting failed cleanup.
            init_task = asyncio.create_task(service.initialize())
            await first_dispose_started.wait()

            assert service._init_cleanup_task is not None
            assert service._init_disposal_task is not None

            # Externally cancel BOTH coordinator and disposal task before disposal reaches terminal state.
            service._init_cleanup_task.cancel()
            service._init_disposal_task.cancel()

            # Recovery restarts disposal on the same store; init_task must NOT finish prematurely.
            await second_dispose_started.wait()
            for _ in range(3):
                await asyncio.sleep(0)
            assert not init_task.done()
            assert dispose_calls == 2
            assert len(created_stores) == 1

            release_second_dispose.set()
            with pytest.raises(RuntimeError, match="init boom"):
                await init_task

            assert service._init_cleanup_store is None
            assert service._init_disposal_task is None
            assert service._init_cleanup_task is None

            should_fail = False
            await service.initialize()
            assert len(created_stores) == 2
            assert service._initialized is True
    finally:
        release_second_dispose.set()
        await service.close()


async def test_external_cancel_of_cleanup_task_drains_with_close_shared_deadline(
    tmp_path: Path,
) -> None:
    settings = _make_settings(tmp_path)
    service = KnowledgeService(settings=settings, close_drain_timeout_seconds=0.05)

    dispose_started = asyncio.Event()
    release_dispose = asyncio.Event()
    dispose_completed = asyncio.Event()
    dispose_calls = 0

    class FakeOwnedStore:
        def __init__(self, _url: str) -> None:
            pass

        async def initialize(self) -> None:
            raise RuntimeError("init boom")

        async def dispose(self) -> None:
            nonlocal dispose_calls
            dispose_calls += 1
            dispose_started.set()
            await release_dispose.wait()
            dispose_completed.set()

    with patch("app.knowledge.service.SQLiteKnowledgeStore", FakeOwnedStore):
        first_task = asyncio.create_task(service.initialize())
        await dispose_started.wait()
        first_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first_task

        assert service._init_cleanup_task is not None
        service._init_cleanup_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await service._init_cleanup_task

        # close() times out against shared deadline without closing or cancelling underlying disposal.
        with pytest.raises(TimeoutError, match="failed-init store disposal remained pending"):
            await service.close()
        assert service._closed is False
        assert service._closing is True
        assert service._init_disposal_task is not None
        assert not service._init_disposal_task.done()

        # Unblock disposal -> retry close() finishes draining using a fresh deadline? Wait: shared
        # deadline already expired, yet _drain_init_cleanup checks remaining <= 0 unless _has_pending_init_cleanup()
        # clears once dispose finishes! Once release_dispose is set, disposal_task finishes BEFORE close() retry:
        release_dispose.set()
        await dispose_completed.wait()
        await asyncio.sleep(0)

        await service.close()
        assert service._closed is True
        assert dispose_calls == 1
        assert service._init_cleanup_store is None
        assert service._init_disposal_task is None
        assert service._init_cleanup_task is None


async def test_scheduling_race_coordinator_cancelled_before_body_starts_while_disposal_pending(
    tmp_path: Path,
) -> None:
    """Deterministic scheduling race: coordinator task cancelled before first step executes."""
    settings = _make_settings(tmp_path)
    service = KnowledgeService(settings=settings)

    dispose_started = asyncio.Event()
    release_dispose = asyncio.Event()
    dispose_completed = asyncio.Event()
    created_stores: List[Any] = []
    should_fail = True

    class FakeOwnedStore:
        def __init__(self, _url: str) -> None:
            created_stores.append(self)

        async def initialize(self) -> None:
            if should_fail:
                raise RuntimeError("init boom")

        async def dispose(self) -> None:
            dispose_started.set()
            await release_dispose.wait()
            dispose_completed.set()

    try:
        with patch("app.knowledge.service.SQLiteKnowledgeStore", FakeOwnedStore):
            init_task = asyncio.create_task(service.initialize())
            await dispose_started.wait()
            init_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await init_task

            # Simulate a retry creating/cancelling a new coordinator on the SAME tick before it runs.
            async with service._init_lock:
                coord = service._ensure_init_cleanup_task()
                assert coord is not None
            # Explicitly force a fresh coordinator queued on the loop, then cancel before loop yields.
            disposal_task = service._init_disposal_task
            assert disposal_task is not None
            fresh_coord = asyncio.create_task(
                service._run_store_cleanup(created_stores[0], disposal_task)
            )
            service._init_cleanup_task = fresh_coord
            fresh_coord.cancel()

            # Let cancelled fresh_coord settle without letting disposal finish yet.
            with pytest.raises(asyncio.CancelledError):
                await fresh_coord

            assert service._init_cleanup_task is fresh_coord
            assert service._init_disposal_task is disposal_task
            assert service._init_cleanup_store is created_stores[0]

            should_fail = False
            retry_task = asyncio.create_task(service.initialize())
            for _ in range(4):
                await asyncio.sleep(0)
            assert not retry_task.done()
            assert len(created_stores) == 1

            release_dispose.set()
            await dispose_completed.wait()
            await retry_task
            assert len(created_stores) == 2
            assert service._init_cleanup_task is None
            assert service._init_disposal_task is None
            assert service._init_cleanup_store is None
    finally:
        release_dispose.set()
        await service.close()


async def test_scheduling_race_disposal_completes_same_tick_as_coordinator_cancel(
    tmp_path: Path,
) -> None:
    """Deterministic race: disposal completes right as coordinator is cancelled on the same tick."""
    settings = _make_settings(tmp_path)
    service = KnowledgeService(settings=settings)

    dispose_started = asyncio.Event()
    release_dispose = asyncio.Event()
    created_stores: List[Any] = []
    should_fail = True

    class FakeOwnedStore:
        def __init__(self, _url: str) -> None:
            created_stores.append(self)

        async def initialize(self) -> None:
            if should_fail:
                raise RuntimeError("init boom")

        async def dispose(self) -> None:
            dispose_started.set()
            await release_dispose.wait()

    try:
        with patch("app.knowledge.service.SQLiteKnowledgeStore", FakeOwnedStore):
            init_task = asyncio.create_task(service.initialize())
            await dispose_started.wait()
            cleanup_task = service._init_cleanup_task
            disposal_task = service._init_disposal_task
            assert cleanup_task is not None
            assert disposal_task is not None

            # On the same event-loop turn: unblock disposal AND cancel the coordinator,
            # while init_task itself was NOT cancelled by its caller!
            release_dispose.set()
            cleanup_task.cancel()

            with pytest.raises(RuntimeError, match="init boom"):
                await init_task

            assert disposal_task.done() and not disposal_task.cancelled()
            assert service._init_cleanup_store is None
            assert service._init_disposal_task is None
            assert service._init_cleanup_task is None

            should_fail = False
            await service.initialize()
            assert len(created_stores) == 2
            assert service._initialized is True
    finally:
        release_dispose.set()
        await service.close()


async def test_injected_store_init_failure_never_disposes_external_store(
    tmp_path: Path,
) -> None:
    settings = _make_settings(tmp_path)

    class ExternalStore:
        def __init__(self) -> None:
            self.dispose_calls = 0
            self.fail = True

        async def initialize(self) -> None:
            if self.fail:
                raise RuntimeError("external init boom")

        async def dispose(self) -> None:
            self.dispose_calls += 1

    ext_store = ExternalStore()
    service = KnowledgeService(settings=settings, store=ext_store)  # type: ignore[arg-type]
    try:
        with pytest.raises(RuntimeError, match="external init boom"):
            await service.initialize()
        assert ext_store.dispose_calls == 0
        assert service._store is ext_store
        assert service._initialized is False

        ext_store.fail = False
        await service.initialize()
        assert service._initialized is True
    finally:
        await service.close()
        assert ext_store.dispose_calls == 0


async def test_sqlite_save_failure_preserves_snapshot_id_exports_okf_and_builds_fallback_context(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "workspaces" / "task-db-fail"
    _create_mixed_demo_repo(repo)
    _init_git_repo(repo)
    settings = _make_settings(tmp_path)

    service = KnowledgeService(settings=settings)
    await service.initialize()
    assert service._store is not None

    try:
        with patch.object(
            service._store,
            "save_snapshot",
            side_effect=SnapshotPersistenceError("disk write error"),
        ), patch.object(
            service._store,
            "get_frameworks_and_dependencies",
            side_effect=AssertionError("must not query SQLite when persisted=False"),
        ):
            analysis = await service.analyze_repository(repo, task_id="task-db-fail")

        assert analysis.fallback_used is False
        assert analysis.metadata.enabled is True
        assert analysis.metadata.persisted is False
        assert analysis.metadata.snapshot_id is not None
        assert analysis.metadata.snapshot_id.startswith("snap:")
        assert analysis.metadata.graph_digest_version is None
        assert analysis.metadata.graph_sha256 is None
        assert analysis.metadata.okf_dir is not None
        assert analysis.metadata.okf_dir.exists()
        assert "Calculator" in analysis.architectural_context
        assert "Repository contains" in analysis.repo_summary
        assert any("SQLite persistence failed" in w for w in analysis.metadata.warnings)
    finally:
        await service.close()


# ---------------------------------------------------------------------------
# Category 5: Freshness Parity, Integrity & Healing
# ---------------------------------------------------------------------------


async def test_verify_snapshot_freshness_custom_builder_config_parity(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "workspaces" / "task-parity"
    _create_mixed_demo_repo(repo)
    (repo / "ignored_dir").mkdir()
    (repo / "ignored_dir" / "secret.py").write_text("X = 1\n", encoding="utf-8")
    _init_git_repo(repo)

    custom_config = ScanConfig(
        max_file_size_bytes=256_000,
        excluded_dirs=[*ScanConfig().excluded_dirs, "ignored_dir"],
    )
    custom_builder = KnowledgeGraphBuilder(
        scan_config=custom_config,
        schema_version="1.0.0",
        scanner_version="0.9.9-custom",
    )
    settings = _make_settings(tmp_path)

    async with KnowledgeService(settings=settings, builder=custom_builder) as service:
        first = await service.analyze_repository(repo, task_id="task-parity", export_okf=False)
        assert first.metadata.snapshot_id is not None
        assert ":0.9.9-custom" in first.metadata.snapshot_id
        assert "ignored_dir/secret.py" not in first.file_list

        freshness = await service.verify_snapshot_freshness(repo)
        assert freshness.is_reusable is True
        assert freshness.reason == "verified_reuse"
        assert freshness.live_snapshot_id == first.metadata.snapshot_id

        # Second analysis verifies and reuses persisted snapshot cleanly without rebuilding.
        with patch.object(
            custom_builder,
            "build_with_report",
            side_effect=AssertionError("expected snapshot reuse instead of rebuild"),
        ):
            second = await service.analyze_repository(repo, task_id="task-parity")
        assert second.metadata.reused_snapshot is True
        assert second.metadata.reuse_reason == "verified_reuse"
        assert second.metadata.snapshot_id == first.metadata.snapshot_id


async def test_verify_snapshot_freshness_states_and_integrity_healing(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "workspaces" / "task-heal"
    _create_mixed_demo_repo(repo)
    _init_git_repo(repo)
    settings = _make_settings(tmp_path)

    async with KnowledgeService(settings=settings) as service:
        initial = await service.analyze_repository(repo, task_id="task-heal", export_okf=False)
        snap_id = initial.metadata.snapshot_id
        assert snap_id is not None
        assert service._store is not None

        no_cand = await service.verify_snapshot_freshness(repo, allow_live_id_lookup=False)
        assert no_cand.is_reusable is False
        assert no_cand.reason == "no_candidate"

        mismatch = await service.verify_snapshot_freshness(
            repo, expected_snapshot_id="snap:wrong"
        )
        assert mismatch.is_reusable is False
        assert mismatch.reason == "fingerprint_mismatch"

        # Null out digest columns to simulate a pre-M2F.2 legacy snapshot row.
        async with service._store.engine.begin() as conn:
            await conn.execute(
                repository_snapshots_table.update()
                .where(repository_snapshots_table.c.id == snap_id)
                .values(graph_digest_version=None, graph_sha256=None)
            )
        legacy_res = await service.verify_snapshot_freshness(repo)
        assert legacy_res.is_reusable is False
        assert legacy_res.reason == "legacy_snapshot_unverified"

        # Re-analyzing heals the legacy snapshot with v1 digest.
        healed = await service.analyze_repository(repo, task_id="task-heal", export_okf=False)
        assert healed.metadata.reused_snapshot is False
        assert healed.metadata.reuse_reason == "legacy_snapshot_unverified"
        assert healed.metadata.persisted is True
        assert healed.metadata.graph_sha256 is not None

        # Tamper graph_sha256 -> integrity_verification_failed, healed via replace.
        async with service._store.engine.begin() as conn:
            await conn.execute(
                repository_snapshots_table.update()
                .where(repository_snapshots_table.c.id == snap_id)
                .values(graph_sha256="0" * 64)
            )
        tamper_res = await service.verify_snapshot_freshness(repo)
        assert tamper_res.is_reusable is False
        assert tamper_res.reason == "integrity_verification_failed"

        healed2 = await service.analyze_repository(repo, task_id="task-heal", export_okf=False)
        assert healed2.metadata.reuse_reason == "integrity_verification_failed"
        assert healed2.metadata.persisted is True
        assert (await service.verify_snapshot_freshness(repo)).is_reusable is True

        # File edit -> fingerprint_mismatch
        (repo / "README.md").write_text("# Edited\n", encoding="utf-8")
        edited = await service.verify_snapshot_freshness(repo, expected_snapshot_id=snap_id)
        assert edited.is_reusable is False
        assert edited.reason == "fingerprint_mismatch"

    # Git drift between before/after checks -> freshness_check_failed
    async with KnowledgeService(settings=settings) as service2:
        from app.knowledge.fingerprints import GitMetadata

        git_seq = [
            GitMetadata(True, "https://github.com/example/service-demo", "main", "a" * 40, "a" * 40, False),
            GitMetadata(True, "https://github.com/example/service-demo", "main", "b" * 40, "dirty", True),
        ]
        with patch("app.knowledge.service.extract_git_metadata", side_effect=git_seq):
            drift = await service2.verify_snapshot_freshness(repo)
        assert drift.is_reusable is False
        assert drift.reason == "freshness_check_failed"
        assert drift.error and "Git repository state changed" in drift.error


# ---------------------------------------------------------------------------
# Category 6 & 7: Active-Op Non-Nesting & Cancellation-Safe Worker Accounting
# ---------------------------------------------------------------------------


async def test_non_nesting_active_op_completes_after_close_sets_closing(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "workspaces" / "task-nonnest"
    _create_mixed_demo_repo(repo)
    _init_git_repo(repo)
    settings = _make_settings(tmp_path)
    service = KnowledgeService(settings=settings, close_drain_timeout_seconds=5.0)
    await service.initialize()

    entered = asyncio.Event()
    release = asyncio.Event()
    orig_build = service._builder.build_with_report

    def blocking_build(*args: Any, **kwargs: Any) -> Any:
        entered.set()
        while not release.is_set():
            time.sleep(0.01)
        return orig_build(*args, **kwargs)

    with patch.object(service._builder, "build_with_report", side_effect=blocking_build):
        op_task = asyncio.create_task(
            service.analyze_repository(repo, task_id="task-nonnest")
        )
        await asyncio.to_thread(lambda: None)
        while not entered.is_set():
            await asyncio.sleep(0.005)

        close_task = asyncio.create_task(service.close())
        await asyncio.sleep(0)
        assert service._closing is True

        # New top-level calls must reject while _closing=True.
        with pytest.raises(RuntimeError, match="closing or closed"):
            await service.verify_snapshot_freshness(repo)

        # In-flight operation continues through SQLite save, OKF export, and context build cleanly.
        release.set()
        result = await op_task
        await close_task

    assert result.metadata.persisted is True
    assert result.metadata.okf_dir is not None
    assert service._closed is True


async def test_worker_drain_event_semantics_concurrent_workers_and_reregistration(
    tmp_path: Path,
) -> None:
    service = KnowledgeService(settings=_make_settings(tmp_path))
    assert service._active_threads == 0
    assert service._threads_drained.is_set()

    w1_started = threading.Event()
    w1_release = threading.Event()
    w2_started = threading.Event()
    w2_release = threading.Event()

    t1 = asyncio.create_task(
        service._run_in_tracked_thread(lambda: (w1_started.set(), w1_release.wait(), 1)[-1])
    )
    t2 = asyncio.create_task(
        service._run_in_tracked_thread(lambda: (w2_started.set(), w2_release.wait(), 2)[-1])
    )
    while not (w1_started.is_set() and w2_started.is_set()):
        await asyncio.sleep(0.005)

    assert service._active_threads == 2
    assert not service._threads_drained.is_set()

    w1_release.set()
    assert await t1 == 1
    assert service._active_threads == 1
    assert not service._threads_drained.is_set()

    # Stale callback protection: finishing 1->0 then immediate 0->1 must leave event unset.
    w3_started = threading.Event()
    w3_release = threading.Event()
    w2_release.set()
    t3 = asyncio.create_task(
        service._run_in_tracked_thread(lambda: (w3_started.set(), w3_release.wait(), 3)[-1])
    )
    assert await t2 == 2
    while not w3_started.is_set():
        await asyncio.sleep(0.005)
    assert service._active_threads == 1
    assert not service._threads_drained.is_set()

    w3_release.set()
    assert await t3 == 3
    await service._threads_drained.wait()
    assert service._active_threads == 0
    await service.close()


async def test_worker_queued_cancellation_running_cancellation_and_exactly_once_races(
    tmp_path: Path,
) -> None:
    service = KnowledgeService(settings=_make_settings(tmp_path), close_drain_timeout_seconds=5.0)
    loop = asyncio.get_running_loop()

    # Dedicated 1-worker pool to deterministically queue a second submission.
    single_pool = ThreadPoolExecutor(max_workers=1)
    orig_run_in_executor = loop.run_in_executor
    try:
        blocker_started = threading.Event()
        blocker_release = threading.Event()
        queued_ran = threading.Event()

        def _routed_run_in_executor(executor: Any, func: Any, *args: Any) -> Any:
            return orig_run_in_executor(
                single_pool if executor is None else executor, func, *args
            )

        with patch.object(loop, "run_in_executor", side_effect=_routed_run_in_executor):
            blocker_task = asyncio.create_task(
                service._run_in_tracked_thread(
                    lambda: (blocker_started.set(), blocker_release.wait())
                )
            )
            while not blocker_started.is_set():
                await asyncio.sleep(0.005)

            queued_task = asyncio.create_task(
                service._run_in_tracked_thread(lambda: queued_ran.set())
            )
            await asyncio.sleep(0)
            assert service._active_threads == 2

            # Cancel queued job before execution starts -> target must NOT run, decrement occurs once.
            queued_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await queued_task

            assert service._active_threads == 1
            assert not queued_ran.is_set()
            assert not service._threads_drained.is_set()

            # Cancel awaiting coroutine while blocker IS running -> thread keeps _active_threads == 1.
            blocker_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await blocker_task
            assert service._active_threads == 1
            assert not service._threads_drained.is_set()

            # close() waits for the still-running OS thread cleanly.
            close_task = asyncio.create_task(service.close())
            await asyncio.sleep(0.02)
            assert not close_task.done()

            blocker_release.set()
            await close_task
            assert service._active_threads == 0
            assert service._threads_drained.is_set()
            assert not queued_ran.is_set()
            assert service._closed is True
    finally:
        single_pool.shutdown(wait=True)


async def test_worker_submit_failure_and_late_worker_isolation_after_close(
    tmp_path: Path,
) -> None:
    service = KnowledgeService(settings=_make_settings(tmp_path), close_drain_timeout_seconds=0.05)

    loop = asyncio.get_running_loop()
    with patch.object(loop, "run_in_executor", side_effect=RuntimeError("executor down")):
        with pytest.raises(RuntimeError, match="executor down"):
            await service._run_in_tracked_thread(lambda: 1)
    assert service._active_threads == 0
    assert service._threads_drained.is_set()

    # Late worker finishing after close() timeout cannot touch store or submit new work.
    worker_started = threading.Event()
    worker_release = threading.Event()
    task = asyncio.create_task(
        service._run_in_tracked_thread(lambda: (worker_started.set(), worker_release.wait()))
    )
    while not worker_started.is_set():
        await asyncio.sleep(0.005)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    await service.close()
    assert service._closed is True
    assert service._incomplete_thread_drain_count == 1
    with pytest.raises(RuntimeError, match="closed"):
        await service._run_in_tracked_thread(lambda: 1)

    worker_release.set()
    await asyncio.sleep(0.05)
    assert service._active_threads == 0


# ---------------------------------------------------------------------------
# Category 8: Deadlock-Free Three-Phase close(), Concurrency, Timeouts & Retry
# ---------------------------------------------------------------------------


async def test_close_concurrent_callers_cancellation_timeouts_and_idempotency(
    tmp_path: Path,
) -> None:
    # 1. Concurrent close + disposal cancellation + retry-safe single dispose()
    dispose_started = asyncio.Event()
    release_dispose = asyncio.Event()
    dispose_calls = 0

    class FakeStore:
        def __init__(self, _url: str) -> None:
            pass

        async def initialize(self) -> None:
            pass

        async def dispose(self) -> None:
            nonlocal dispose_calls
            dispose_calls += 1
            dispose_started.set()
            await release_dispose.wait()

    with patch("app.knowledge.service.SQLiteKnowledgeStore", FakeStore):
        svc = KnowledgeService(settings=_make_settings(tmp_path), close_drain_timeout_seconds=5.0)
        await svc.initialize()

        c1 = asyncio.create_task(svc.close())
        c2 = asyncio.create_task(svc.close())
        await dispose_started.wait()
        c1.cancel()
        with pytest.raises(asyncio.CancelledError):
            await c1
        assert svc._closed is False

        release_dispose.set()
        await c2
        await svc.close()  # idempotent repeated close
        assert svc._closed is True
        assert dispose_calls == 1

    # 2. Timeout with active_ops > 0 MUST refuse store disposal and raise TimeoutError
    svc_active = KnowledgeService(settings=_make_settings(tmp_path), close_drain_timeout_seconds=0.05)
    fake_store = FakeStore("sqlite+aiosqlite:///:memory:")
    svc_active._store = fake_store  # type: ignore[assignment]
    svc_active._owns_store = True
    svc_active._initialized = True
    dispose_calls_before = dispose_calls

    op_entered = asyncio.Event()
    op_release = asyncio.Event()

    async def stuck_op() -> None:
        async with svc_active._track_active_op():
            op_entered.set()
            await op_release.wait()

    stuck = asyncio.create_task(stuck_op())
    await op_entered.wait()
    with pytest.raises(TimeoutError, match="active async operation"):
        await svc_active.close()
    assert dispose_calls == dispose_calls_before
    assert svc_active._closed is False

    op_release.set()
    await stuck
    # Reset close deadline not needed? Same deadline expired -> ops=0 so wait_for(ops_drained) skipped!
    release_dispose.set()
    await svc_active.close()
    assert svc_active._closed is True
    assert dispose_calls == dispose_calls_before + 1


# ---------------------------------------------------------------------------
# Category 9: OKF Path Safety, Default Retention & Multiprocessing Purge Contention
# ---------------------------------------------------------------------------


def test_resolve_task_okf_dir_rejects_unsafe_ids_symlinks_and_workspace_overlap(
    tmp_path: Path,
) -> None:
    ws_root = tmp_path / "workspaces"
    ws_root.mkdir()
    okf_root = tmp_path / "okf_root"
    okf_root.mkdir()

    service = KnowledgeService(
        settings=_make_settings(tmp_path, okf_root=okf_root, workspaces_root=ws_root)
    )
    resolved = service.resolve_task_okf_dir("task-1.2_ok")
    assert resolved == okf_root.resolve() / "task-1.2_ok"

    for bad_id in ("", ".", "..", "a/b", "a\\b", "a\x00b", "task..escape", "-leading"):
        with pytest.raises(ValueError):
            service.resolve_task_okf_dir(bad_id)

    # Target inside workspaces_root (via okf_root inside workspaces_root) rejected
    nested_service = KnowledgeService(
        settings=_make_settings(
            tmp_path, okf_root=ws_root / "nested_okf", workspaces_root=ws_root
        )
    )
    with pytest.raises(ValueError, match="workspaces_root"):
        nested_service.resolve_task_okf_dir("t1")

    # Symlinked task target rejected
    outside = tmp_path / "outside_dir"
    outside.mkdir()
    (okf_root / "sym_task").symlink_to(outside, target_is_directory=True)
    with pytest.raises(OKFSerializationError, match="symlink"):
        service.resolve_task_okf_dir("sym_task")

    # Symlinked okf_root rejected
    sym_root = tmp_path / "sym_okf_root"
    sym_root.symlink_to(okf_root, target_is_directory=True)
    sym_root_service = KnowledgeService(
        settings=_make_settings(tmp_path, okf_root=sym_root, workspaces_root=ws_root)
    )
    with pytest.raises(ValueError, match="symlink"):
        sym_root_service.resolve_task_okf_dir("t1")


async def test_okf_retained_by_default_and_purge_preserves_lock_recovers_artifacts(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "workspaces" / "task-purge"
    _create_mixed_demo_repo(repo)
    _init_git_repo(repo)
    settings = _make_settings(tmp_path)

    async with KnowledgeService(settings=settings) as service:
        analysis = await service.analyze_repository(repo, task_id="task-purge")
        okf_dir = analysis.metadata.okf_dir
        assert okf_dir is not None and okf_dir.exists()

        prefix = _artifact_prefix_for_target(okf_dir)
        lock_path = okf_dir.parent / f"{prefix}.lock"
        assert lock_path.exists()

        # Simulate interrupted purge artifacts (.staging, .backup, .corrupt.purge)
        staging = okf_dir.parent / f"{prefix}.staging.123"
        backup = okf_dir.parent / f"{prefix}.backup.123"
        corrupt = okf_dir.parent / f"{prefix}.corrupt.purge.99.abcd1234"
        for d in (staging, backup, corrupt):
            d.mkdir()
            (d / "leftover.txt").write_text("x", encoding="utf-8")

        removed = await service.purge_task_okf("task-purge")
        assert removed is True
        assert not okf_dir.exists()
        assert not staging.exists()
        assert not backup.exists()
        assert not corrupt.exists()
        # Persistent per-target lockfile must NEVER be unlinked.
        assert lock_path.exists()

        # Repeated purge is clean no-op -> False, lockfile untouched.
        assert await service.purge_task_okf("task-purge") is False
        assert lock_path.exists()


async def test_okf_export_and_purge_multiprocessing_contention(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "workspaces" / "task-mp"
    _create_mixed_demo_repo(repo)
    _init_git_repo(repo)
    settings = _make_settings(tmp_path)

    ctx = multiprocessing.get_context("spawn")
    error_queue: multiprocessing.Queue[str] = ctx.Queue()

    async with KnowledgeService(settings=settings) as service:
        target_dir = service.resolve_task_okf_dir("task-mp")
        proc = ctx.Process(
            target=_mp_okf_export_loop,
            args=(str(repo), str(target_dir), 4, error_queue),
        )
        proc.start()
        try:
            for _ in range(4):
                await service.purge_task_okf("task-mp", lock_timeout_seconds=10.0)
                await asyncio.sleep(0.01)
            await asyncio.to_thread(proc.join, 30.0)
        finally:
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=5.0)

        assert proc.exitcode == 0
        assert error_queue.empty(), error_queue.get_nowait()

        # Final purge leaves no target or recovery dirs while preserving lockfile.
        await service.purge_task_okf("task-mp", lock_timeout_seconds=10.0)
        prefix = _artifact_prefix_for_target(target_dir)
        assert not target_dir.exists()
        assert list(target_dir.parent.glob(f"{prefix}.corrupt.*")) == []
        assert (target_dir.parent / f"{prefix}.lock").exists()


async def test_okf_export_failure_keeps_sqlite_and_summaries_intact(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "workspaces" / "task-okf-err"
    _create_mixed_demo_repo(repo)
    _init_git_repo(repo)
    settings = _make_settings(tmp_path)

    async with KnowledgeService(settings=settings) as service:
        with patch.object(
            service._okf_serializer,
            "serialize_incremental",
            side_effect=OKFSerializationError("okf write failure"),
        ):
            analysis = await service.analyze_repository(repo, task_id="task-okf-err")

        assert analysis.metadata.persisted is True
        assert analysis.metadata.snapshot_id is not None
        assert analysis.metadata.okf_dir is None
        assert analysis.metadata.okf_fallback_reason == "okf write failure"
        assert "Repository contains" in analysis.repo_summary
        assert "Calculator" in analysis.architectural_context
        assert any("OKF export failed" in w for w in analysis.metadata.warnings)


# ---------------------------------------------------------------------------
# Category 10: Builder Fallback & CancelledError Propagation
# ---------------------------------------------------------------------------


async def test_builder_consistency_failure_falls_back_to_lightweight_discovery(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "workspaces" / "task-fb"
    _create_mixed_demo_repo(repo)
    settings = _make_settings(tmp_path)

    async with KnowledgeService(settings=settings) as service:
        with patch.object(
            service._builder,
            "build_with_report",
            side_effect=SnapshotConsistencyError("file mutated mid-scan"),
        ):
            analysis = await service.analyze_repository(repo, task_id="task-fb")

        assert analysis.fallback_used is True
        assert analysis.error and "file mutated mid-scan" in analysis.error
        assert analysis.metadata.persisted is False
        assert analysis.metadata.snapshot_id is None
        assert analysis.architectural_context == ""
        assert "README.md" in analysis.file_list
        assert "Repository contains" in analysis.repo_summary


async def test_analyze_repository_propagates_cancelled_error(tmp_path: Path) -> None:
    repo = tmp_path / "workspaces" / "task-cancel"
    _create_mixed_demo_repo(repo)
    settings = _make_settings(tmp_path)

    async with KnowledgeService(settings=settings) as service:
        with patch.object(
            service._builder,
            "build_with_report",
            side_effect=asyncio.CancelledError(),
        ):
            with pytest.raises(asyncio.CancelledError):
                await service.analyze_repository(repo, task_id="task-cancel")


# ---------------------------------------------------------------------------
# Regression Tests: Focus-Path Normalization, Test-Cmd Inference & SQL Metadata
# ---------------------------------------------------------------------------


async def test_focus_path_normalization_preserves_hidden_paths_in_both_modes(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "workspaces" / "task-focus-norm"
    _create_mixed_demo_repo(repo)
    (repo / ".github" / "workflows").mkdir(parents=True)
    (repo / ".github" / "workflows" / "ci.yml").write_text("name: CI\n", encoding="utf-8")
    (repo / "app" / "main.py").write_text("VALUE = 42\n", encoding="utf-8")
    _init_git_repo(repo)

    assert _normalize_focus_paths(
        [".github/workflows/ci.yml", "./app/main.py", "app/main.py", "././.github/workflows/ci.yml"]
    ) == (".github/workflows/ci.yml", "app/main.py")

    settings = _make_settings(tmp_path)
    async with KnowledgeService(settings=settings) as service:
        analysis = await service.analyze_repository(
            repo, task_id="task-focus-norm", export_okf=False
        )
        snapshot_id = analysis.metadata.snapshot_id
        assert snapshot_id is not None
        assert service._store is not None
        loaded = await service._store.load_snapshot(snapshot_id, validate=True)
        assert loaded is not None

        inputs = [".github/workflows/ci.yml", "./app/main.py", "app/main.py"]
        mem_data = _extract_context_data_from_snapshot(loaded, focus_paths=inputs)
        sql_data = await service._collect_context_data_from_store(
            service._store, snapshot_id, focus_paths=inputs
        )
        assert mem_data.focus_paths == (".github/workflows/ci.yml", "app/main.py")
        assert sql_data.focus_paths == (".github/workflows/ci.yml", "app/main.py")

        ctx_mem = await service.build_architectural_context(snapshot=loaded, focus_paths=inputs)
        ctx_sql = await service.build_architectural_context(snapshot_id=snapshot_id, focus_paths=inputs)
        for ctx in (ctx_mem, ctx_sql):
            assert "### .github/workflows/ci.yml" in ctx
            assert "### app/main.py (app.main)" in ctx
            assert "github/workflows/ci.yml" not in ctx.replace(".github/workflows/ci.yml", "")


@pytest.mark.parametrize(
    ("enabled", "files", "expected_fw", "expected_cmd"),
    [
        (
            True,
            {
                "package.json": '{"name": "ts-svc", "scripts": {"test": "vitest"}}',
                "src/index.ts": "export const x = 1;\n",
                "tests/example.test.ts": "test('ok', () => {});\n",
            },
            "Node.js",
            "npm test",
        ),
        (
            False,
            {
                "package.json": '{"name": "ts-svc", "scripts": {"test": "vitest"}}',
                "src/index.ts": "export const x = 1;\n",
                "tests/example.test.ts": "test('ok', () => {});\n",
            },
            "Node.js",
            "npm test",
        ),
        (
            True,
            {
                "pyproject.toml": '[project]\nname = "no-pytest-pkg"\nversion = "0.1.0"\n',
                "package.json": '{"name": "web", "scripts": {"test": "jest"}}',
                "src/tool.py": "VALUE = 1\n",
            },
            "Python",
            "npm test",
        ),
        (
            False,
            {
                "pyproject.toml": '[project]\nname = "no-pytest-pkg"\nversion = "0.1.0"\n',
                "package.json": '{"name": "web", "scripts": {"test": "jest"}}',
                "src/tool.py": "VALUE = 1\n",
            },
            "Python",
            "npm test",
        ),
        (
            True,
            {
                "pyproject.toml": (
                    '[project]\nname = "with-pytest-ini"\nversion = "0.1.0"\n'
                    '[tool.pytest.ini_options]\ntestpaths = ["spec"]\n'
                ),
                "package.json": '{"name": "web", "scripts": {"test": "jest"}}',
                "src/tool.py": "VALUE = 1\n",
            },
            "Python",
            "pytest -v",
        ),
        (
            False,
            {
                "pyproject.toml": (
                    '[project]\nname = "with-pytest-ini"\nversion = "0.1.0"\n'
                    '[tool.pytest.ini_options]\ntestpaths = ["spec"]\n'
                ),
                "package.json": '{"name": "web", "scripts": {"test": "jest"}}',
                "src/tool.py": "VALUE = 1\n",
            },
            "Python",
            "pytest -v",
        ),
        (
            True,
            {
                "pyproject.toml": '[project]\nname = "py-tests"\nversion = "0.1.0"\n',
                "app/mod.py": "def fn(): return 1\n",
                "tests/test_mod.py": "def test_fn(): assert True\n",
            },
            "Python",
            "pytest -v",
        ),
    ],
)
async def test_command_inference_regression_for_tests_dir_and_pyproject_without_pytest(
    tmp_path: Path,
    enabled: bool,
    files: dict[str, str],
    expected_fw: str,
    expected_cmd: str,
) -> None:
    repo = tmp_path / "workspaces" / "task-cmd-reg"
    for rel, content in files.items():
        fpath = repo / rel
        fpath.parent.mkdir(parents=True, exist_ok=True)
        fpath.write_text(content, encoding="utf-8")

    settings = _make_settings(tmp_path, enabled=enabled)
    async with KnowledgeService(settings=settings) as service:
        analysis = await service.analyze_repository(
            repo, task_id="task-cmd-reg", export_okf=False
        )
        assert analysis.detected_framework == expected_fw
        assert analysis.detected_test_command == expected_cmd


async def test_sqlite_architectural_context_metadata_matches_snapshot_exactly(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "workspaces" / "my-real-repo-name"
    _create_mixed_demo_repo(repo)
    (repo / "extra_text.txt").write_text("more text\n", encoding="utf-8")
    _init_git_repo(repo)
    # Set refs/remotes/origin/HEAD -> refs/remotes/origin/main so default_branch='main'.
    head_sha = _git(repo, "rev-parse", "HEAD")
    _git(repo, "update-ref", "refs/remotes/origin/main", head_sha)
    _git(repo, "symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/main")

    settings = _make_settings(tmp_path)
    async with KnowledgeService(settings=settings) as service:
        analysis = await service.analyze_repository(
            repo, task_id="task-sql-meta", export_okf=False
        )
        snapshot_id = analysis.metadata.snapshot_id
        assert snapshot_id is not None
        assert service._store is not None

        loaded = await service._store.load_snapshot(snapshot_id, validate=True)
        assert loaded is not None
        assert loaded.repository.name == "my-real-repo-name"
        assert loaded.repository.default_branch == "main"
        assert len(loaded.file_inventory) == 8  # README, notes.txt, logo.bin, pyproject, __init__, calc, test_calc, extra_text

        with patch.object(
            service._store,
            "load_snapshot",
            side_effect=AssertionError("must use lightweight indexed queries, not load_snapshot"),
        ):
            sql_data = await service._collect_context_data_from_store(
                service._store, snapshot_id, focus_paths=["app/calc.py"]
            )
            ctx_sql = await service.build_architectural_context(
                snapshot_id=snapshot_id, focus_paths=["app/calc.py"]
            )

        mem_data = _extract_context_data_from_snapshot(loaded, focus_paths=["app/calc.py"])
        ctx_mem = await service.build_architectural_context(
            snapshot=loaded, focus_paths=["app/calc.py"]
        )

        assert sql_data.total_files == len(loaded.file_inventory) == mem_data.total_files == 8
        assert sql_data.repo_name == loaded.repository.name == mem_data.repo_name == "my-real-repo-name"
        assert sql_data.default_branch == loaded.repository.default_branch == mem_data.default_branch == "main"
        assert sql_data.total_modules == mem_data.total_modules
        assert sql_data.total_symbols == mem_data.total_symbols
        assert ctx_sql == ctx_mem

        # Verify query plans for new indexed helper queries use indexes (no full table scans).
        async with service._store.engine.connect() as conn:
            repo_plan = (
                await conn.execute(
                    text(
                        "EXPLAIN QUERY PLAN "
                        "SELECT * FROM knowledge_nodes "
                        "WHERE snapshot_id = :sid AND entity_type = 'Repository'"
                    ),
                    {"sid": snapshot_id},
                )
            ).all()
            count_plan = (
                await conn.execute(
                    text(
                        "EXPLAIN QUERY PLAN "
                        "SELECT count(*) FROM discovered_files WHERE snapshot_id = :sid"
                    ),
                    {"sid": snapshot_id},
                )
            ).all()
        repo_plan_str = " ".join(str(row) for row in repo_plan)
        count_plan_str = " ".join(str(row) for row in count_plan)
        assert "uq_knowledge_nodes_type_ordinal" in repo_plan_str or "ix_nodes_" in repo_plan_str
        assert "SCAN" not in repo_plan_str
        assert "USING COVERING INDEX" in count_plan_str
        assert "SCAN" not in count_plan_str
