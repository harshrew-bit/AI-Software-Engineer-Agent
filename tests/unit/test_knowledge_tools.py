"""Unit tests for M2F.4 Subtask 2: Knowledge retrieval tools and registry filtering."""

from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path
from typing import Any, Optional
from unittest.mock import patch

import pytest
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.config.settings import Settings
from app.database.repository import TaskRepository
from app.knowledge.service import KnowledgeService
from app.knowledge.validator import GraphValidationError, ValidationIssue
from app.llm.gemini import GeminiLLMClient
from app.llm.openai import OpenAILLMClient
from app.models.db_models import ToolCallModel
from app.models.enums import ApprovalStatus, ToolCategory
from app.repository.git_manager import GitWorkspaceManager
from app.sandbox.local import LocalSubprocessSandbox
from app.tools.base import CodingKnowledgeState, ToolExecutionContext
from app.tools.registry import create_default_tool_registry


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_git_repo(
    repo: Path,
    remote_url: str = "https://github.com/example/knowledge-tools-demo.git",
) -> str:
    _git(repo, "init")
    _git(repo, "config", "user.email", "ci@example.com")
    _git(repo, "config", "user.name", "CI Runner")
    _git(repo, "remote", "add", "origin", remote_url)
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial commit")
    return _git(repo, "rev-parse", "HEAD")


def _create_demo_repo(repo: Path) -> None:
    (repo / "app" / "services").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / ".github" / "workflows").mkdir(parents=True)

    (repo / "pyproject.toml").write_text(
        '[project]\nname = "tools-demo"\nversion = "0.1.0"\n'
        'dependencies = ["fastapi>=0.110", "pydantic>=2.0"]\n',
        encoding="utf-8",
    )
    (repo / ".github" / "workflows" / "ci.yml").write_text("name: CI\n", encoding="utf-8")
    (repo / "app" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "app" / "services" / "__init__.py").write_text("", encoding="utf-8")

    long_doc = "Line1 " + ("details " * 40)
    many_params = ", ".join(f"p{i}: int" for i in range(10))
    (repo / "app" / "core.py").write_text(
        f'"""{long_doc}"""\n\n'
        f"def compute({many_params}) -> int:\n"
        "    return p0 + p1\n\n"
        "def helper(x: int) -> int:\n"
        "    return x * 2\n\n"
        "class Engine:\n"
        "    def run(self, value: int) -> int:\n"
        "        return compute(value, 1, 2, 3, 4, 5, 6, 7, 8, 9)\n",
        encoding="utf-8",
    )
    (repo / "app" / "services" / "worker.py").write_text(
        "from fastapi import FastAPI\n"
        "from app.core import Engine\n"
        "from app.core import helper\n"
        "from missing_external_mod import ghost_fn\n\n"
        "def execute_job(v: int) -> int:\n"
        "    return Engine().run(helper(v))\n",
        encoding="utf-8",
    )
    (repo / "app" / "cli.py").write_text(
        "from app.services.worker import execute_job\n\n"
        "def main() -> int:\n"
        "    return execute_job(3)\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_core.py").write_text(
        "import pytest\n"
        "from app.core import Engine, helper\n\n"
        "def test_engine_run():\n"
        "    assert Engine().run(2) > 0\n\n"
        "def test_helper():\n"
        "    assert helper(3) == 6\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_core_import_only.py").write_text(
        "import app.core\n\n"
        "def test_core_attr():\n"
        "    assert hasattr(app.core, 'Engine')\n",
        encoding="utf-8",
    )


def _make_settings(
    tmp_path: Path,
    *,
    enabled: bool = True,
    tool_max_chars: int = 6000,
    query_timeout: float = 5.0,
    refresh_on_stale: bool = True,
    max_coding_refreshes: int = 3,
) -> Settings:
    ws_root = tmp_path / "workspaces"
    ws_root.mkdir(parents=True, exist_ok=True)
    return Settings(
        app_env="testing",
        workspaces_root=ws_root,
        knowledge_enabled=enabled,
        knowledge_database_url=f"sqlite+aiosqlite:///{tmp_path / 'knowledge_db' / 'knowledge.db'}",
        knowledge_okf_root=tmp_path / "knowledge_okf",
        knowledge_tool_max_chars=tool_max_chars,
        knowledge_query_timeout_seconds=query_timeout,
        knowledge_refresh_on_stale=refresh_on_stale,
        knowledge_max_coding_refreshes=max_coding_refreshes,
        require_human_approval_for_destructive_actions=True,
        default_llm_provider="mock",
    )


def _make_tool_context(
    settings: Settings,
    workspace: Path,
    *,
    task_id: str = "task-ktools-1",
    knowledge_service: Optional[KnowledgeService] = None,
    snapshot_id: Optional[str] = None,
    knowledge_state: Optional[CodingKnowledgeState] = None,
    repository: Optional[TaskRepository] = None,
) -> ToolExecutionContext:
    return ToolExecutionContext(
        task_id=task_id,
        workspace_path=workspace,
        git_manager=GitWorkspaceManager(task_id=task_id, workspace_path=workspace),
        sandbox=LocalSubprocessSandbox(workspace_path=workspace),
        settings=settings,
        repository=repository,
        knowledge_service=knowledge_service,
        knowledge_snapshot_id=snapshot_id,
        knowledge_state=knowledge_state,
    )


def test_registry_category_filtering_and_default_exclusion() -> None:
    """Zero-arg discovery omits KNOWLEDGE tools while explicit include/exclude filters work accurately."""
    registry = create_default_tool_registry()
    knowledge_names = {
        "get_repo_architecture",
        "inspect_module_knowledge",
        "find_symbols",
        "find_related_tests",
    }

    # Zero-arg get_tool_definitions() & list_tools() preserve baseline exposure (exclude KNOWLEDGE)
    default_defs = registry.get_tool_definitions()
    default_tools = registry.list_tools()
    default_names = {d.name for d in default_defs}
    assert default_names == {t.name for t in default_tools}
    assert "list_files" in default_names
    assert "modify_file" in default_names
    assert default_names.isdisjoint(knowledge_names)
    assert all(t.category != ToolCategory.KNOWLEDGE for t in default_tools)

    # Excluding another category or passing empty exclude_categories does NOT leak KNOWLEDGE tools
    no_github = {d.name for d in registry.get_tool_definitions(exclude_categories={ToolCategory.GITHUB})}
    assert "create_pull_request" not in no_github
    assert no_github.isdisjoint(knowledge_names)
    assert {d.name for d in registry.get_tool_definitions(exclude_categories=set())} == default_names
    assert {t.name for t in registry.list_tools(exclude_categories=set())} == default_names

    # Explicit include_categories opts into KNOWLEDGE tools cleanly
    k_only_defs = registry.get_tool_definitions(include_categories=[ToolCategory.KNOWLEDGE])
    assert {d.name for d in k_only_defs} == knowledge_names
    assert {t.name for t in registry.list_tools(include_categories=[ToolCategory.KNOWLEDGE])} == knowledge_names

    all_defs = registry.get_tool_definitions(include_categories=list(ToolCategory))
    assert knowledge_names.issubset({d.name for d in all_defs})
    assert len(all_defs) == len(default_defs) + 4

    # Combined include + exclude
    no_edit = {
        d.name
        for d in registry.get_tool_definitions(
            include_categories=list(ToolCategory),
            exclude_categories={ToolCategory.EDITING},
        )
    }
    assert knowledge_names.issubset(no_edit)
    assert "modify_file" not in no_edit

    # Empty include_categories yields []
    assert registry.get_tool_definitions(include_categories=[]) == []
    assert registry.list_tools(include_categories=[]) == []

    # Invalid category arguments fail cleanly
    with pytest.raises(TypeError, match="include_categories"):
        registry.get_tool_definitions(include_categories="knowledge")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ToolCategory"):
        registry.get_tool_definitions(exclude_categories=["knowledge"])  # type: ignore[list-item]

    # Discovery filtering never disables get_tool lookup by name
    for name in knowledge_names:
        tool = registry.get_tool(name)
        assert tool is not None
        assert tool.category == ToolCategory.KNOWLEDGE
        assert tool.is_dangerous is False


def test_knowledge_tool_schemas_gemini_and_openai_compatible(tmp_path: Path) -> None:
    """Verify schemas omit server-controlled IDs and avoid $ref, $defs, and additionalProperties."""
    registry = create_default_tool_registry()
    k_defs = registry.get_tool_definitions(include_categories=[ToolCategory.KNOWLEDGE])
    assert len(k_defs) == 4

    forbidden_props = {
        "snapshot_id",
        "repo_id",
        "workspace_path",
        "database_url",
        "knowledge_database_url",
    }
    for td in k_defs:
        serialized = json.dumps(td.parameters)
        assert "$ref" not in serialized
        assert "$defs" not in serialized
        assert "additionalProperties" not in serialized
        assert td.parameters.get("type") == "object"
        prop_names = set(td.parameters.get("properties", {}).keys())
        assert prop_names.isdisjoint(forbidden_props)

    gemini = GeminiLLMClient(api_key="test-key")
    gemini_formatted = gemini._format_tools_for_gemini(k_defs)
    assert len(gemini_formatted) == 4
    assert all(item["type"] == "function" and "parameters" in item for item in gemini_formatted)

    openai = OpenAILLMClient(api_key="test-key")
    openai_formatted = openai._format_tools_for_openai(k_defs)
    assert len(openai_formatted) == 4
    assert all(item["type"] == "function" and "function" in item for item in openai_formatted)

    # Verify global BaseTool.to_tool_definition() preserves all existing non-knowledge tool schemas
    default_defs = registry.get_tool_definitions()
    assert len(default_defs) == 15
    for td in default_defs:
        serialized = json.dumps(td.parameters)
        assert "$ref" not in serialized
        assert "$defs" not in serialized
        assert "additionalProperties" not in serialized
        assert td.parameters.get("type") == "object"

    modify_def = next(d for d in default_defs if d.name == "modify_file")
    repl_schema = modify_def.parameters["properties"]["replacements"]
    assert repl_schema["type"] == "array"
    assert repl_schema["items"]["type"] == "object"
    assert set(repl_schema["items"]["required"]) == {"old_content", "new_content"}

    assert len(gemini._format_tools_for_gemini(default_defs)) == 15
    assert len(openai._format_tools_for_openai(default_defs)) == 15


@pytest.mark.asyncio
async def test_knowledge_tools_reject_unexpected_args_and_invalid_inputs(tmp_path: Path) -> None:
    """Reject LLM-controlled snapshot/repo args, traversal paths, invalid bounds, and bad filters."""
    settings = _make_settings(tmp_path)
    repo = settings.workspaces_root / "demo-repo"
    _create_demo_repo(repo)
    _init_git_repo(repo)

    service = KnowledgeService(settings)
    registry = create_default_tool_registry()
    try:
        analysis = await service.analyze_repository(repo, task_id="task-val")
        snap_id = analysis.metadata.snapshot_id
        assert snap_id is not None
        ctx = _make_tool_context(
            settings, repo, task_id="task-val", knowledge_service=service, snapshot_id=snap_id
        )

        # Reject server-controlled / unexpected kwargs on all 4 tools
        for tool_name, base_args in (
            ("get_repo_architecture", {"section": "summary"}),
            ("inspect_module_knowledge", {"file_path": "app/core.py"}),
            ("find_symbols", {"qualified_name": "compute"}),
            ("find_related_tests", {"file_path": "app/core.py"}),
        ):
            for forbidden_key in ("snapshot_id", "repo_id", "workspace_path", "unknown_arg"):
                bad_args = {**base_args, forbidden_key: "injected"}
                res = await registry.dispatch(tool_name, bad_args, ctx)
                assert res.success is False
                assert "Invalid arguments" in (res.error or "")

        # Traversal, absolute, and null-byte file_path rejection
        for unsafe_path in ("../secret.py", "app/../core.py", "/etc/passwd", "app\x00.py"):
            res_mod = await registry.dispatch(
                "inspect_module_knowledge", {"file_path": unsafe_path}, ctx
            )
            assert res_mod.success is False
            assert "Unsafe file_path" in (res_mod.error or "")

            res_test = await registry.dispatch(
                "find_related_tests", {"file_path": unsafe_path}, ctx
            )
            assert res_test.success is False
            assert "Unsafe file_path" in (res_test.error or "")

        # Dotfile path normalizes safely (not rejected as traversal; reported as non-Python module)
        dot_res = await registry.dispatch(
            "inspect_module_knowledge",
            {"file_path": "./.github/workflows/ci.yml"},
            ctx,
        )
        assert dot_res.success is False
        assert dot_res.metadata.get("reason") == "module_not_found"
        assert ".github/workflows/ci.yml" in (dot_res.error or "")

        # find_symbols cross-field validation
        no_filter = await registry.dispatch("find_symbols", {}, ctx)
        assert no_filter.success is False
        assert "Invalid arguments" in (no_filter.error or "")

        conflict = await registry.dispatch(
            "find_symbols",
            {"qualified_name": "compute", "qualified_name_prefix": "Engine"},
            ctx,
        )
        assert conflict.success is False
        assert "Invalid arguments" in (conflict.error or "")

        # Bounds checks on limit / offset
        bad_limit = await registry.dispatch("get_repo_architecture", {"limit": 51}, ctx)
        assert bad_limit.success is False
        bad_offset = await registry.dispatch("get_repo_architecture", {"offset": 1001}, ctx)
        assert bad_offset.success is False
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_knowledge_tools_end_to_end_outputs_determinism_and_char_budget(tmp_path: Path) -> None:
    """Verify formatting, grouping, missing guidance, determinism, and max_chars bounding across all 4 tools."""
    settings = _make_settings(tmp_path)
    repo = settings.workspaces_root / "demo-repo"
    _create_demo_repo(repo)
    _init_git_repo(repo)

    service = KnowledgeService(settings)
    registry = create_default_tool_registry()
    try:
        analysis = await service.analyze_repository(repo, task_id="task-e2e")
        snap_id = analysis.metadata.snapshot_id
        assert snap_id is not None
        ctx = _make_tool_context(
            settings, repo, task_id="task-e2e", knowledge_service=service, snapshot_id=snap_id
        )

        # 1. get_repo_architecture across all 4 sections
        s_summary = await registry.dispatch("get_repo_architecture", {"section": "summary"}, ctx)
        assert s_summary.success is True
        assert "Repository Architecture (summary)" in (s_summary.output or "")
        assert "FastAPI" in (s_summary.output or "")
        assert s_summary.metadata["total_available"] == 1

        s_mods = await registry.dispatch(
            "get_repo_architecture", {"section": "modules", "test_only": True}, ctx
        )
        assert s_mods.success is True
        assert "tests/test_core.py" in (s_mods.output or "")
        assert "app/core.py" not in (s_mods.output or "")
        assert "total_available" not in s_mods.metadata

        s_deps = await registry.dispatch(
            "get_repo_architecture", {"section": "dependencies", "limit": 1, "offset": 0}, ctx
        )
        assert s_deps.success is True
        assert s_deps.metadata["truncated"] is True
        assert s_deps.metadata["total_available"] == 2

        s_unres = await registry.dispatch(
            "get_repo_architecture", {"section": "unresolved_imports"}, ctx
        )
        assert s_unres.success is True
        assert "ghost_fn" in (s_unres.output or "")
        assert "app/services/worker.py" in (s_unres.output or "")

        # 2. inspect_module_knowledge: docstring preview, param cap, grouped imports, reverse importers
        m_core_1 = await registry.dispatch(
            "inspect_module_knowledge", {"file_path": "app/core.py"}, ctx
        )
        m_core_2 = await registry.dispatch(
            "inspect_module_knowledge", {"file_path": "app/core.py"}, ctx
        )
        assert m_core_1.success is True
        assert m_core_1.output == m_core_2.output  # deterministic repeated output
        assert "Docstring:" in (m_core_1.output or "")
        assert "... (+2 more)" in (m_core_1.output or "")  # 10 params capped to 8
        assert "app/services/worker.py" in (m_core_1.output or "")

        m_worker = await registry.dispatch(
            "inspect_module_knowledge", {"file_path": "app/services/worker.py"}, ctx
        )
        assert m_worker.success is True
        assert "app/core.py" in (m_worker.output or "")
        assert "Engine" in (m_worker.output or "")
        assert "helper" in (m_worker.output or "")
        assert "fastapi" in (m_worker.output or "")
        assert "ghost_fn" in (m_worker.output or "")

        m_worker_internal = await registry.dispatch(
            "inspect_module_knowledge",
            {"file_path": "app/services/worker.py", "include_external_imports": False},
            ctx,
        )
        assert m_worker_internal.success is True
        assert "fastapi" not in (m_worker_internal.output or "")

        m_missing = await registry.dispatch(
            "inspect_module_knowledge", {"file_path": "app/does_not_exist.py"}, ctx
        )
        assert m_missing.success is False
        assert "Use list_files/read_file" in (m_missing.error or "")

        # 3. find_symbols (prefix, exact qualified_name, file_path, combined, empty)
        sym_prefix = await registry.dispatch(
            "find_symbols", {"qualified_name_prefix": "Engine"}, ctx
        )
        assert sym_prefix.success is True
        assert "Engine.run" in (sym_prefix.output or "")
        assert "app/core.py" in (sym_prefix.output or "")

        sym_exact = await registry.dispatch(
            "find_symbols", {"qualified_name": "compute"}, ctx
        )
        assert sym_exact.success is True
        assert "function compute(" in (sym_exact.output or "")
        assert "helper(" not in (sym_exact.output or "")
        assert "Engine" not in (sym_exact.output or "")

        sym_exact_method = await registry.dispatch(
            "find_symbols", {"qualified_name": "Engine.run"}, ctx
        )
        assert sym_exact_method.success is True
        assert "Engine.run(" in (sym_exact_method.output or "")

        sym_file = await registry.dispatch(
            "find_symbols", {"file_path": "app/services/worker.py"}, ctx
        )
        assert sym_file.success is True
        assert "execute_job" in (sym_file.output or "")
        assert "app/core.py" not in (sym_file.output or "")

        sym_empty = await registry.dispatch(
            "find_symbols", {"qualified_name": "NonExistentSymbol"}, ctx
        )
        assert sym_empty.success is True
        assert "No matching symbols found." in (sym_empty.output or "")

        # 4. find_related_tests (all, medium excludes low while keeping high, high)
        tests_all = await registry.dispatch(
            "find_related_tests", {"file_path": "app/core.py", "min_confidence": "all"}, ctx
        )
        tests_medium = await registry.dispatch(
            "find_related_tests", {"file_path": "app/core.py", "min_confidence": "medium"}, ctx
        )
        tests_high = await registry.dispatch(
            "find_related_tests", {"file_path": "app/core.py", "min_confidence": "high"}, ctx
        )
        assert tests_all.success is True
        assert tests_medium.success is True
        assert tests_high.success is True
        assert "tests/test_core.py" in (tests_all.output or "")
        assert "tests/test_core_import_only.py" in (tests_all.output or "")
        assert "tests/test_core.py" in (tests_medium.output or "")
        assert "tests/test_core_import_only.py" not in (tests_medium.output or "")
        assert "tests/test_core_import_only.py" not in (tests_high.output or "")

        tests_empty = await registry.dispatch(
            "find_related_tests", {"file_path": "app/cli.py"}, ctx
        )
        assert tests_empty.success is True
        assert "No matching related tests found." in (tests_empty.output or "")

        # 5. Output capping via knowledge_tool_max_chars
        tight_settings = _make_settings(tmp_path / "tight", tool_max_chars=500)
        tight_ctx = _make_tool_context(
            tight_settings,
            repo,
            task_id="task-e2e",
            knowledge_service=service,
            snapshot_id=snap_id,
        )
        capped = await registry.dispatch(
            "inspect_module_knowledge", {"file_path": "app/core.py"}, tight_ctx
        )
        assert capped.success is True
        assert len(capped.output or "") <= 500
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_knowledge_tools_fail_closed_and_coding_refresh_budget(tmp_path: Path) -> None:
    """Verify fail-closed context/integrity/mismatch handling and CodingKnowledgeState refresh budget."""
    settings = _make_settings(tmp_path, max_coding_refreshes=2)
    repo_a = settings.workspaces_root / "repo-a"
    repo_b = settings.workspaces_root / "repo-b"
    _create_demo_repo(repo_a)
    _create_demo_repo(repo_b)
    _init_git_repo(repo_a, remote_url="https://github.com/example/a.git")
    _init_git_repo(repo_b, remote_url="https://github.com/example/b.git")

    service = KnowledgeService(settings)
    registry = create_default_tool_registry()
    try:
        analysis_a = await service.analyze_repository(repo_a, task_id="task-a")
        snap_a = analysis_a.metadata.snapshot_id
        assert snap_a is not None

        # Disabled / missing service / missing snapshot / wrong workspace fail closed cleanly
        disabled_settings = _make_settings(tmp_path / "dis", enabled=False)
        res_disabled = await registry.dispatch(
            "get_repo_architecture",
            {"section": "summary"},
            _make_tool_context(disabled_settings, repo_a, knowledge_service=service, snapshot_id=snap_a),
        )
        assert res_disabled.success is False
        assert res_disabled.metadata["reason"] == "knowledge_disabled"

        res_no_svc = await registry.dispatch(
            "find_symbols",
            {"qualified_name": "compute"},
            _make_tool_context(settings, repo_a, knowledge_service=None, snapshot_id=snap_a),
        )
        assert res_no_svc.success is False
        assert res_no_svc.metadata["reason"] == "knowledge_unavailable"

        res_no_snap = await registry.dispatch(
            "find_related_tests",
            {"file_path": "app/core.py"},
            _make_tool_context(settings, repo_a, knowledge_service=service, snapshot_id=None),
        )
        assert res_no_snap.success is False
        assert res_no_snap.metadata["reason"] == "snapshot_missing"

        res_mismatch = await registry.dispatch(
            "inspect_module_knowledge",
            {"file_path": "app/core.py"},
            _make_tool_context(settings, repo_b, knowledge_service=service, snapshot_id=snap_a),
        )
        assert res_mismatch.success is False
        assert res_mismatch.metadata["reason"] == "workspace_identity_mismatch"

        # CodingKnowledgeState budget flow: clean read -> edit -> refresh (1/2) -> failed edit -> blocked (2/2)
        kstate = CodingKnowledgeState(
            snapshot_id=snap_a,
            content_fingerprint=analysis_a.metadata.content_fingerprint,
            coding_refreshes_used=0,
            max_coding_refreshes=2,
        )
        ctx = _make_tool_context(
            settings,
            repo_a,
            task_id="task-a",
            knowledge_service=service,
            snapshot_id=snap_a,
            knowledge_state=kstate,
        )

        # Clean read consumes 0 refreshes
        clean_res = await registry.dispatch("find_symbols", {"qualified_name": "helper"}, ctx)
        assert clean_res.success is True
        assert kstate.coding_refreshes_used == 0

        # Mutate workspace -> next tool call refreshes once, updates snapshot_id & consumes 1 refresh
        (repo_a / "app" / "core.py").write_text(
            "def helper(x: int) -> int:\n    return x * 3\n\n"
            "def new_added_fn(y: int) -> int:\n    return y + 1\n",
            encoding="utf-8",
        )
        refreshed_res = await registry.dispatch(
            "find_symbols", {"qualified_name": "new_added_fn"}, ctx
        )
        assert refreshed_res.success is True
        assert "new_added_fn" in (refreshed_res.output or "")
        assert kstate.coding_refreshes_used == 1
        assert kstate.snapshot_id is not None and kstate.snapshot_id != snap_a
        assert ctx.knowledge_snapshot_id == kstate.snapshot_id
        snap_a1 = kstate.snapshot_id

        # Second read on updated snapshot_a1 consumes 0 refreshes
        clean_after = await registry.dispatch(
            "inspect_module_knowledge", {"file_path": "app/core.py"}, ctx
        )
        assert clean_after.success is True
        assert kstate.coding_refreshes_used == 1

        # Mutate again & simulate failed rebuild -> consumes slot 2/2 and sets refresh_blocked=True
        (repo_a / "app" / "core.py").write_text(
            "def helper(x: int) -> int:\n    return x * 4\n",
            encoding="utf-8",
        )
        with patch.object(
            service._builder,
            "build_with_report",
            side_effect=GraphValidationError(
                [ValidationIssue(code="SIM", severity="error", message="broken edit")]
            ),
        ):
            failed_refresh = await registry.dispatch(
                "find_symbols", {"qualified_name": "helper"}, ctx
            )
        assert failed_refresh.success is False
        assert failed_refresh.metadata["reason"] == "refresh_failed"
        assert kstate.coding_refreshes_used == 2
        assert kstate.refresh_blocked is True

        # Subsequent stale call refuses rebuild cleanly without calling _analyze_repository_unlocked
        with patch.object(
            service,
            "_analyze_repository_unlocked",
            side_effect=AssertionError("must not rebuild once blocked or budget exhausted"),
        ):
            blocked_res = await registry.dispatch(
                "find_symbols", {"qualified_name": "helper"}, ctx
            )
        assert blocked_res.success is False
        assert blocked_res.metadata["reason"] == "stale_exhausted"

        # DB corruption on live snapshot fails closed immediately without silent refresh
        rebuilt_live = await service.analyze_repository(repo_a, task_id="task-a")
        snap_live = rebuilt_live.metadata.snapshot_id
        assert snap_live is not None
        store = await service._ensure_store_initialized()
        assert store is not None
        async with store._engine.begin() as conn:  # type: ignore[union-attr]
            await conn.execute(
                text(
                    "UPDATE knowledge_nodes SET payload_json = '{\"corrupt\": 1}' "
                    "WHERE snapshot_id = :sid AND entity_type = 'Symbol'"
                ),
                {"sid": snap_live},
            )
        fresh_ctx = _make_tool_context(
            settings, repo_a, task_id="task-a", knowledge_service=service, snapshot_id=snap_live
        )
        corrupt_res = await registry.dispatch(
            "inspect_module_knowledge", {"file_path": "app/core.py"}, fresh_ctx
        )
        assert corrupt_res.success is False
        assert corrupt_res.metadata["reason"] == "integrity_verification_failed"
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_knowledge_tools_cancellation_safety_no_approval_and_db_audit(
    tmp_path: Path,
    async_db_session: AsyncSession,
) -> None:
    """Verify non-dangerous execution, DB auditing via TaskRepository, and CancelledError propagation."""
    settings = _make_settings(tmp_path)
    repo_dir = settings.workspaces_root / "audit-repo"
    _create_demo_repo(repo_dir)
    _init_git_repo(repo_dir)

    repo_db = TaskRepository(async_db_session)
    await repo_db.create_task(
        task_id="task-audit-k1",
        owner_id="test-owner",
        repository_url="https://github.com/example/knowledge-tools-demo.git",
        user_instruction="Inspect knowledge tools",
        workspace_path=str(repo_dir),
    )

    service = KnowledgeService(settings)
    registry = create_default_tool_registry()
    try:
        analysis = await service.analyze_repository(repo_dir, task_id="task-audit-k1")
        snap_id = analysis.metadata.snapshot_id
        assert snap_id is not None

        ctx = _make_tool_context(
            settings,
            repo_dir,
            task_id="task-audit-k1",
            knowledge_service=service,
            snapshot_id=snap_id,
            repository=repo_db,
        )

        # Executes without approval pause and creates ToolCallModel audit row
        res = await registry.dispatch(
            "find_related_tests",
            {"file_path": "app/core.py", "min_confidence": "high"},
            ctx,
        )
        assert res.success is True
        assert res.requires_approval is False
        assert res.approval_status == ApprovalStatus.NOT_REQUIRED

        rows = (
            await async_db_session.execute(
                select(ToolCallModel).where(ToolCallModel.task_id == "task-audit-k1")
            )
        ).scalars().all()
        assert len(rows) == 1
        assert rows[0].tool_name == "find_related_tests"
        assert rows[0].requires_approval is False
        assert rows[0].approval_status == ApprovalStatus.NOT_REQUIRED.value
        assert "tests/test_core.py" in (rows[0].output_result or "")

        # CancelledError MUST propagate out of both tool.execute() and registry.dispatch()
        cancel_entered = asyncio.Event()

        async def _slow_query(*args: Any, **kwargs: Any) -> Any:
            cancel_entered.set()
            await asyncio.sleep(5.0)

        with patch.object(service, "query_symbols", side_effect=_slow_query):
            task = asyncio.create_task(
                registry.dispatch("find_symbols", {"qualified_name": "compute"}, ctx)
            )
            await asyncio.wait_for(cancel_entered.wait(), timeout=5.0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5.0)
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_knowledge_tools_authoritative_state_timeout_and_medium_confidence(
    tmp_path: Path,
) -> None:
    """Verify authoritative CodingKnowledgeState selection, TimeoutError handling, and medium confidence."""
    settings = _make_settings(tmp_path)
    repo = settings.workspaces_root / "corr-repo"
    _create_demo_repo(repo)
    (repo / "tests" / "test_core_medium.py").write_text(
        "import app.core\n\ndef test_core_medium_ref():\n    assert app.core is not None\n",
        encoding="utf-8",
    )
    _init_git_repo(repo)

    service = KnowledgeService(settings)
    registry = create_default_tool_registry()
    try:
        analysis = await service.analyze_repository(repo, task_id="task-corr-1")
        snap_id = analysis.metadata.snapshot_id
        assert snap_id is not None

        # 1. Present CodingKnowledgeState with snapshot_id=None/blank MUST fail closed
        # even when context.knowledge_snapshot_id still holds an older snapshot ID.
        for empty_state_snap in (None, "", "   "):
            ctx_stale_fallback_trap = _make_tool_context(
                settings,
                repo,
                task_id="task-corr-1",
                knowledge_service=service,
                snapshot_id=snap_id,
                knowledge_state=CodingKnowledgeState(snapshot_id=empty_state_snap),
            )
            with (
                patch.object(
                    service,
                    "query_repo_architecture",
                    side_effect=AssertionError("must not call KnowledgeService"),
                ),
                patch.object(
                    service,
                    "inspect_module_knowledge",
                    side_effect=AssertionError("must not call KnowledgeService"),
                ),
                patch.object(
                    service,
                    "query_symbols",
                    side_effect=AssertionError("must not call KnowledgeService"),
                ),
                patch.object(
                    service,
                    "query_related_tests",
                    side_effect=AssertionError("must not call KnowledgeService"),
                ),
            ):
                for tname, targs in (
                    ("get_repo_architecture", {"section": "summary"}),
                    ("inspect_module_knowledge", {"file_path": "app/core.py"}),
                    ("find_symbols", {"qualified_name": "compute"}),
                    ("find_related_tests", {"file_path": "app/core.py"}),
                ):
                    res = await registry.dispatch(tname, targs, ctx_stale_fallback_trap)
                    assert res.success is False
                    assert res.metadata.get("reason") == "snapshot_missing"

        # 2. Explicit TimeoutError from a KnowledgeService query returns failed ToolResult
        ctx_valid = _make_tool_context(
            settings,
            repo,
            task_id="task-corr-1",
            knowledge_service=service,
            snapshot_id=snap_id,
        )
        with patch.object(
            service, "query_symbols", side_effect=TimeoutError("sqlite read timed out")
        ):
            timeout_res = await registry.dispatch(
                "find_symbols", {"qualified_name": "compute"}, ctx_valid
            )
        assert timeout_res.success is False
        assert timeout_res.metadata.get("reason") == "query_timeout"
        assert "timed out" in (timeout_res.error or "").lower()

        with patch.object(service, "query_repo_architecture", side_effect=TimeoutError()):
            timeout_bare = await registry.dispatch(
                "get_repo_architecture", {"section": "summary"}, ctx_valid
            )
        assert timeout_bare.success is False
        assert timeout_bare.metadata.get("reason") == "query_timeout"
        assert "timed out" in (timeout_bare.error or "").lower()

        # 3. Real persisted snapshot containing high + medium + low TESTS edges:
        # promote tests/test_core_medium.py TESTS edge to confidence="medium" and verify filtering
        store = await service._ensure_store_initialized()
        assert store is not None
        snapshot = await store.load_snapshot(snap_id)
        medium_test_sym_ids = {
            sym.id
            for sym in snapshot.symbols
            if sym.qualified_name == "test_core_medium_ref"
        }
        assert medium_test_sym_ids
        updated_edges = []
        promoted = False
        for edge in snapshot.edges:
            if edge.relation_type == "TESTS" and edge.source_id in medium_test_sym_ids:
                promoted = True
                new_records = [
                    rec.model_copy(update={"confidence": "medium"})
                    for rec in edge.metadata["evidence_records"]
                ]
                updated_edges.append(
                    edge.model_copy(
                        update={
                            "provenance": edge.provenance.model_copy(
                                update={"confidence": "medium"}
                            ),
                            "metadata": {**edge.metadata, "evidence_records": new_records},
                        }
                    )
                )
            else:
                updated_edges.append(edge)
        assert promoted is True

        edited_snapshot = snapshot.model_copy(update={"edges": updated_edges})
        await store.save_snapshot(edited_snapshot, on_conflict="replace", validate=True)
        service._evict_verified_snapshot(snap_id)

        med_all = await registry.dispatch(
            "find_related_tests",
            {"file_path": "app/core.py", "min_confidence": "all"},
            ctx_valid,
        )
        med_only = await registry.dispatch(
            "find_related_tests",
            {"file_path": "app/core.py", "min_confidence": "medium"},
            ctx_valid,
        )
        high_only = await registry.dispatch(
            "find_related_tests",
            {"file_path": "app/core.py", "min_confidence": "high"},
            ctx_valid,
        )

        assert med_all.success is True
        assert "tests/test_core.py" in (med_all.output or "")
        assert "tests/test_core_medium.py" in (med_all.output or "")
        assert "tests/test_core_import_only.py" in (med_all.output or "")

        assert med_only.success is True
        assert "tests/test_core.py" in (med_only.output or "")
        assert "tests/test_core_medium.py" in (med_only.output or "")
        assert "tests/test_core_import_only.py" not in (med_only.output or "")

        assert high_only.success is True
        assert "tests/test_core.py" in (high_only.output or "")
        assert "tests/test_core_medium.py" not in (high_only.output or "")
        assert "tests/test_core_import_only.py" not in (high_only.output or "")
    finally:
        await service.close()
