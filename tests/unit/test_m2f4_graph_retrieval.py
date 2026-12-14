"""Tests for M2F.4 Subtask 3: LangGraph knowledge-retrieval integration."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List, Optional
from unittest.mock import AsyncMock, patch

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.agents.prompts import CODER_SYSTEM_PROMPT
from app.agents.schemas import (
    DebugAnalysisOutput,
    PlanGenerationOutput,
    ReviewSummaryOutput,
)
from app.config.settings import Settings
from app.database.repository import TaskRepository
from app.database.session import init_db
from app.graph.builder import build_agent_graph
from app.graph.nodes import (
    WorkflowContext,
    _classify_tool_workspace_effect,
    _is_readonly_shell_command,
    _select_enrichment_target_files,
    coding_node,
    debugging_node,
    repository_analysis_node,
    review_node,
)
from app.graph.state import GraphState
from app.knowledge.service import KnowledgeService, TargetedRetrievalResult
from app.knowledge.validator import GraphValidationError, ValidationIssue
from app.llm.base import LLMResponse, ToolCallRequest
from app.llm.mock import MockLLMClient
from app.models.enums import TaskStatus, ToolCategory
from app.models.state import PlanStep
from app.repository.git_manager import GitWorkspaceManager
from app.services.task_service import TaskManagerService
from app.tools.base import ToolExecutionContext
from app.tools.registry import create_default_tool_registry


def _make_settings(
    tmp_path: Path,
    test_settings: Settings,
    *,
    enabled: bool = True,
    max_coding_refreshes: int = 3,
    max_enrichment_refreshes: int = 2,
    refresh_on_stale: bool = True,
) -> Settings:
    ws_root = tmp_path / "workspaces"
    remotes_root = tmp_path / "remotes"
    ws_root.mkdir(parents=True, exist_ok=True)
    remotes_root.mkdir(parents=True, exist_ok=True)
    return test_settings.model_copy(
        update={
            "app_env": "testing",
            "workspaces_root": ws_root,
            "allow_local_git_repositories": True,
            "allowed_local_git_roots": [remotes_root],
            "knowledge_enabled": enabled,
            "knowledge_database_url": f"sqlite+aiosqlite:///{tmp_path / 'knowledge.db'}",
            "knowledge_okf_root": tmp_path / "knowledge_okf",
            "knowledge_max_coding_refreshes": max_coding_refreshes,
            "knowledge_max_enrichment_refreshes": max_enrichment_refreshes,
            "knowledge_refresh_on_stale": refresh_on_stale,
        }
    )


def _create_python_project(
    ws: Path,
    *,
    failing_test: bool = False,
    settings: Optional[Settings] = None,
) -> GitWorkspaceManager:
    git_mgr = GitWorkspaceManager(task_id="task-m2f4-s3", workspace_path=ws, settings=settings)
    git_mgr.init_local_empty_repo(default_branch="main")
    (ws / "demo_pkg").mkdir(parents=True, exist_ok=True)
    (ws / "tests").mkdir(parents=True, exist_ok=True)
    (ws / "pyproject.toml").write_text(
        '[project]\nname = "demo-proj"\nversion = "0.1.0"\n'
        '[tool.pytest.ini_options]\npythonpath = ["."]\n',
        encoding="utf-8",
    )
    (ws / "demo_pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "demo_pkg" / "core.py").write_text(
        "def compute(x: int) -> int:\n    return x * 2\n",
        encoding="utf-8",
    )
    (ws / "demo_pkg" / "caller.py").write_text(
        "from demo_pkg.core import compute\n\ndef run_caller(x: int) -> int:\n    return compute(x)\n",
        encoding="utf-8",
    )
    assert_line = "assert compute(3) == 99" if failing_test else "assert compute(3) == 6"
    (ws / "tests" / "test_core.py").write_text(
        f"from demo_pkg.core import compute\n\ndef test_compute():\n    {assert_line}\n",
        encoding="utf-8",
    )
    git_mgr.commit("Initial repo setup")
    return git_mgr


@pytest.mark.asyncio
async def test_coding_node_activation_gating_and_context_propagation(
    tmp_path: Path,
    test_settings: Settings,
) -> None:
    """KNOWLEDGE tools and context propagate iff enabled=True, service exists, and snapshot_id is valid."""
    settings = _make_settings(tmp_path, test_settings, enabled=True)
    ws = settings.workspaces_root / "gate-repo"
    _create_python_project(ws, settings=settings)

    knowledge_names = {
        "get_repo_architecture",
        "inspect_module_knowledge",
        "find_symbols",
        "find_related_tests",
    }

    service = KnowledgeService(settings)
    try:
        analysis = await service.analyze_repository(ws, task_id="task-gate")
        snap_id = analysis.metadata.snapshot_id
        assert snap_id is not None

        # 1. All conditions satisfied -> KNOWLEDGE tools exposed + ToolExecutionContext populated
        llm_on = MockLLMClient()
        llm_on.add_canned_response(
            LLMResponse(
                content="Look up symbols",
                tool_calls=[
                    ToolCallRequest(
                        id="c_sym",
                        name="find_symbols",
                        arguments={"qualified_name": "compute"},
                    )
                ],
            )
        )
        llm_on.add_canned_response(LLMResponse(content="Done", tool_calls=[]))

        captured_ctx: List[ToolExecutionContext] = []
        registry = create_default_tool_registry()
        orig_dispatch = registry.dispatch

        async def spy_dispatch(
            tool_name,
            arguments,
            context,
            bypass_approval=False,
            *,
            approved_approval_id=None,
            allowed_categories=None,
        ):
            captured_ctx.append(context)
            return await orig_dispatch(
                tool_name,
                arguments,
                context,
                bypass_approval=bypass_approval,
                approved_approval_id=approved_approval_id,
                allowed_categories=allowed_categories,
            )

        with patch.object(registry, "dispatch", side_effect=spy_dispatch):
            ctx_on = WorkflowContext(
                llm_client=llm_on,
                tool_registry=registry,
                settings=settings,
                knowledge_service=service,
            )
            state_on: GraphState = {
                "task_id": "task-gate",
                "workspace_path": str(ws),
                "user_instruction": "Inspect compute",
                "plan": {"objective": "Inspect", "steps": []},
                "knowledge_snapshot_id": snap_id,
                "knowledge_content_fingerprint": analysis.metadata.content_fingerprint,
                "knowledge_coding_refreshes_used": 0,
                "knowledge_refresh_blocked": False,
            }
            out_on = await coding_node(state_on, ctx_on)

        exposed_on = {td.name for td in llm_on.call_history[0]["tools"]}
        assert knowledge_names.issubset(exposed_on)
        assert len(exposed_on) == 19
        assert len(captured_ctx) == 1
        assert captured_ctx[0].knowledge_service is service
        assert captured_ctx[0].knowledge_snapshot_id == snap_id
        assert captured_ctx[0].knowledge_state is not None
        assert captured_ctx[0].knowledge_state.snapshot_id == snap_id
        assert out_on["tool_history"][0]["success"] is True
        assert out_on["knowledge_coding_refreshes_used"] == 0

        # 2. Inactive scenarios -> retain default 15-tool discovery without knowledge context
        disabled_settings = _make_settings(tmp_path / "dis", test_settings, enabled=False)
        missing_flag_settings = SimpleNamespace(
            require_human_approval_for_destructive_actions=False,
            knowledge_max_coding_refreshes=3,
        )
        inactive_cases = [
            ("disabled", disabled_settings, service, snap_id),
            ("missing_flag", missing_flag_settings, service, snap_id),
            ("no_service", settings, None, snap_id),
            ("none_snap", settings, service, None),
            ("blank_snap", settings, service, "   "),
        ]
        for label, case_settings, case_svc, case_snap in inactive_cases:
            llm_off = MockLLMClient()
            llm_off.add_canned_response(
                LLMResponse(
                    content="List files",
                    tool_calls=[
                        ToolCallRequest(
                            id=f"c_{label}",
                            name="list_files",
                            arguments={"directory": ".", "recursive": False},
                        )
                    ],
                )
            )
            llm_off.add_canned_response(LLMResponse(content="Done", tool_calls=[]))

            off_ctxs: List[ToolExecutionContext] = []
            reg_off = create_default_tool_registry()
            orig_off_dispatch = reg_off.dispatch

            async def spy_off(
                tool_name,
                arguments,
                context,
                bypass_approval=False,
                *,
                approved_approval_id=None,
                allowed_categories=None,
            ):
                off_ctxs.append(context)
                return await orig_off_dispatch(
                    tool_name,
                    arguments,
                    context,
                    bypass_approval=bypass_approval,
                    approved_approval_id=approved_approval_id,
                    allowed_categories=allowed_categories,
                )

            with patch.object(reg_off, "dispatch", side_effect=spy_off):
                ctx_off = WorkflowContext(
                    llm_client=llm_off,
                    tool_registry=reg_off,
                    settings=case_settings,
                    knowledge_service=case_svc,
                )
                state_off: GraphState = {
                    "task_id": f"task-{label}",
                    "workspace_path": str(ws),
                    "user_instruction": "Inspect files",
                    "plan": {"objective": "Inspect", "steps": []},
                    "knowledge_snapshot_id": case_snap,
                }
                await coding_node(state_off, ctx_off)

            exposed_off = {td.name for td in llm_off.call_history[0]["tools"]}
            assert exposed_off.isdisjoint(knowledge_names), label
            assert len(exposed_off) == 15, label
            assert off_ctxs[0].knowledge_service is None
            assert off_ctxs[0].knowledge_snapshot_id is None
            assert off_ctxs[0].knowledge_state is None
    finally:
        await service.close()


def test_conservative_shell_and_tool_mutation_classification() -> None:
    """Read-only allowlist passes safely; redirects, chaining, substitution, and writes are uncertain/mutated."""
    for ro in (
        "ls -la",
        "cat demo_pkg/core.py",
        "head -n 20 demo_pkg/core.py",
        "tail -n 5 demo_pkg/core.py",
        "grep -rn compute demo_pkg/",
        "rg compute demo_pkg/",
        "wc -l demo_pkg/core.py",
        "pwd",
        "which python3",
        "git status",
        "git diff --cached",
        "git log -n 5",
        "git show HEAD",
        "find . -name '*.py'",
    ):
        assert _is_readonly_shell_command(ro) is True, ro
        assert _classify_tool_workspace_effect("run_command", {"command": ro}) is None, ro

    for non_ro in (
        "",
        "python -c 'print(1)'",
        "pytest -q",
        "bash -c 'ls'",
        "echo hi > out.txt",
        "cat demo_pkg/core.py | grep compute",
        "ls; rm -rf tmp",
        "git status && touch foo.py",
        "git -C . log -n 5",
        "git -c core.editor=vim status",
        "ls $(pwd)",
        "ls `pwd`",
        "find . -delete",
        "find . -exec rm {} +",
        "git diff --output=patch.diff",
        "git checkout -- demo_pkg/core.py",
        "ls\nrm foo",
    ):
        assert _is_readonly_shell_command(non_ro) is False, non_ro
        assert _classify_tool_workspace_effect("run_command", {"command": non_ro}) == "uncertain", non_ro

    assert _classify_tool_workspace_effect("create_file", {"file_path": "a.py"}) == "mutated"
    assert _classify_tool_workspace_effect("modify_file", {"file_path": "a.py"}) == "mutated"
    assert _classify_tool_workspace_effect("delete_file", {"file_path": "a.py"}) == "mutated"
    assert _classify_tool_workspace_effect("git_commit", {"message": "msg"}) == "mutated"
    assert _classify_tool_workspace_effect("run_tests", {}) == "uncertain"
    assert _classify_tool_workspace_effect("read_file", {"file_path": "a.py"}) is None
    assert _classify_tool_workspace_effect("find_symbols", {"qualified_name": "x"}) is None


@pytest.mark.asyncio
async def test_coding_node_mutation_hints_single_batch_refresh_and_blocked_recovery(
    tmp_path: Path,
    test_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Uncertain non-mutating commands avoid rebuilds; batched edits coalesce to 1 refresh; failed rebuilds block until next edit."""
    from app.sandbox.local import LocalSubprocessSandbox

    settings = _make_settings(tmp_path, test_settings, max_coding_refreshes=3).model_copy(
        update={"require_human_approval_for_destructive_actions": False}
    )
    monkeypatch.setattr("app.repository.git_manager.get_settings", lambda: settings)
    monkeypatch.setattr("app.graph.nodes.get_sandbox", lambda workspace_path: LocalSubprocessSandbox(workspace_path=workspace_path))
    ws = settings.workspaces_root / "mut-repo"
    _create_python_project(ws, settings=settings)

    service = KnowledgeService(settings)
    try:
        analysis = await service.analyze_repository(ws, task_id="task-mut")
        s0 = analysis.metadata.snapshot_id
        assert s0 is not None

        # Round 1: git status (ro -> clean), python -c (uncertain but non-mutating)
        # Round 2: find_symbols (0 rebuilds!), plus modify_file + create_file (batched mutation)
        # Round 3: find_symbols for newly added symbol -> single coalesced rebuild S0 -> S1
        llm = MockLLMClient()
        llm.add_canned_response(
            LLMResponse(
                content="Check workspace",
                tool_calls=[
                    ToolCallRequest(id="t1", name="run_command", arguments={"command": "git status"}),
                    ToolCallRequest(
                        id="t2", name="run_command", arguments={"command": "python3 -c 'print(1)'"}
                    ),
                ],
            )
        )
        llm.add_canned_response(
            LLMResponse(
                content="Inspect & edit",
                tool_calls=[
                    ToolCallRequest(id="t3", name="find_symbols", arguments={"qualified_name": "compute"}),
                    ToolCallRequest(
                        id="t4",
                        name="modify_file",
                        arguments={
                            "file_path": "demo_pkg/core.py",
                            "replacements": [
                                {"old_content": "return x * 2", "new_content": "return x * 3"}
                            ],
                        },
                    ),
                    ToolCallRequest(
                        id="t5",
                        name="create_file",
                        arguments={"file_path": "demo_pkg/extra.py", "content": "def brand_new():\n    return 7\n"},
                    ),
                ],
            )
        )
        llm.add_canned_response(
            LLMResponse(
                content="Query refreshed graph",
                tool_calls=[
                    ToolCallRequest(
                        id="t6", name="find_symbols", arguments={"qualified_name": "brand_new"}
                    )
                ],
            )
        )
        llm.add_canned_response(LLMResponse(content="Finished", tool_calls=[]))

        orig_analyze_unlocked = service._analyze_repository_unlocked
        rebuild_calls = 0

        async def spy_unlocked(*args, **kwargs):
            nonlocal rebuild_calls
            rebuild_calls += 1
            return await orig_analyze_unlocked(*args, **kwargs)

        with patch.object(service, "_analyze_repository_unlocked", side_effect=spy_unlocked):
            out = await coding_node(
                {
                    "task_id": "task-mut",
                    "workspace_path": str(ws),
                    "user_instruction": "Edit and query",
                    "plan": {"objective": "Edit", "steps": []},
                    "knowledge_snapshot_id": s0,
                    "knowledge_content_fingerprint": analysis.metadata.content_fingerprint,
                    "knowledge_coding_refreshes_used": 0,
                    "knowledge_refresh_blocked": False,
                },
                WorkflowContext(
                    llm_client=llm,
                    tool_registry=create_default_tool_registry(),
                    settings=settings,
                    knowledge_service=service,
                ),
            )

        assert rebuild_calls == 1
        assert out["knowledge_coding_refreshes_used"] == 1
        assert out["knowledge_snapshot_id"] is not None and out["knowledge_snapshot_id"] != s0
        assert out["knowledge_refresh_blocked"] is False
        assert "brand_new" in (out["tool_history"][-1]["output"] or "")
        # tool_defs stayed constant (19 tools) across all 4 LLM turns
        assert all(len(c["tools"]) == 19 for c in llm.call_history)

        # Next: broken edit causes refresh_failed -> sets knowledge_refresh_blocked=True while preserving snapshot_id
        s1 = out["knowledge_snapshot_id"]
        (ws / "demo_pkg" / "core.py").write_text("def compute(x: int) -> int:\n    return x * 4\n", encoding="utf-8")

        llm_fail = MockLLMClient()
        llm_fail.add_canned_response(
            LLMResponse(
                content="Query after edit",
                tool_calls=[
                    ToolCallRequest(id="f1", name="find_symbols", arguments={"qualified_name": "compute"})
                ],
            )
        )
        llm_fail.add_canned_response(LLMResponse(content="Stopped", tool_calls=[]))

        with patch.object(
            service._builder,
            "build_with_report",
            side_effect=GraphValidationError(
                [ValidationIssue(code="BROKEN", severity="error", message="failed build")]
            ),
        ):
            blocked_state = await coding_node(
                out,
                WorkflowContext(
                    llm_client=llm_fail,
                    tool_registry=create_default_tool_registry(),
                    settings=settings,
                    knowledge_service=service,
                ),
            )
        assert blocked_state["knowledge_refresh_blocked"] is True
        assert blocked_state["knowledge_coding_refreshes_used"] == 2
        assert blocked_state["knowledge_snapshot_id"] == s1

        # Subsequent edit clears refresh_blocked so recovery succeeds on slot 3/3
        llm_recover = MockLLMClient()
        llm_recover.add_canned_response(
            LLMResponse(
                content="Fix and re-query",
                tool_calls=[
                    ToolCallRequest(
                        id="r1",
                        name="modify_file",
                        arguments={
                            "file_path": "demo_pkg/core.py",
                            "replacements": [
                                {"old_content": "return x * 4", "new_content": "return x * 5"}
                            ],
                        },
                    ),
                    ToolCallRequest(id="r2", name="find_symbols", arguments={"qualified_name": "compute"}),
                ],
            )
        )
        llm_recover.add_canned_response(LLMResponse(content="Recovered", tool_calls=[]))

        recovered_state = await coding_node(
            blocked_state,
            WorkflowContext(
                llm_client=llm_recover,
                tool_registry=create_default_tool_registry(),
                settings=settings,
                knowledge_service=service,
            ),
        )
        assert recovered_state["knowledge_refresh_blocked"] is False
        assert recovered_state["knowledge_coding_refreshes_used"] == 3
        assert recovered_state["knowledge_snapshot_id"] != s1
        assert recovered_state["tool_history"][-1]["success"] is True
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_run_cumulative_budgets_persist_across_graph_retries_and_enrich_nodes(
    tmp_path: Path,
    test_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Budgets persist across coding->testing->debugging->coding->review retries without resetting."""
    from app.sandbox.local import LocalSubprocessSandbox

    settings = _make_settings(
        tmp_path,
        test_settings,
        max_coding_refreshes=1,
        max_enrichment_refreshes=1,
    )
    monkeypatch.setattr("app.repository.git_manager.get_settings", lambda: settings)
    monkeypatch.setattr("app.graph.nodes.get_sandbox", lambda workspace_path: LocalSubprocessSandbox(workspace_path=workspace_path))
    ws = settings.workspaces_root / "retry-repo"
    _create_python_project(ws, failing_test=True, settings=settings)
    # Fix test to assert compute(3) == 9, while coder initially implements x * 2 -> x * 4 -> x * 3
    (ws / "tests" / "test_core.py").write_text(
        "from demo_pkg.core import compute\n\ndef test_compute():\n    assert compute(3) == 9\n",
        encoding="utf-8",
    )
    GitWorkspaceManager(task_id="t-retry", workspace_path=ws, settings=settings).commit("Expect 9")

    llm = MockLLMClient()
    llm.set_structured_response(
        "PlanGenerationOutput",
        PlanGenerationOutput(
            objective="Return x * 3",
            architecture_overview="Update demo_pkg/core.py",
            steps=[PlanStep(step_id=1, title="Edit core", description="Update compute")],
        ),
    )
    # Coding attempt 1: bad edit (x * 4), then find_symbols consumes coding budget 1/1
    llm.add_canned_response(
        LLMResponse(
            content="Edit compute first",
            tool_calls=[
                ToolCallRequest(
                    id="c1",
                    name="modify_file",
                    arguments={
                        "file_path": "demo_pkg/core.py",
                        "replacements": [{"old_content": "return x * 2", "new_content": "return x * 4"}],
                    },
                ),
                ToolCallRequest(id="c2", name="find_symbols", arguments={"qualified_name": "compute"}),
            ],
        )
    )
    llm.add_canned_response(LLMResponse(content="Done attempt 1", tool_calls=[]))

    llm.set_structured_response(
        "DebugAnalysisOutput",
        DebugAnalysisOutput(
            root_cause="Wrong multiplier",
            proposed_fix="Change to x * 3",
            files_to_modify=["demo_pkg/core.py"],
        ),
    )

    # Coding attempt 2: edits to x * 3; find_symbols hits exhausted coding budget (1/1),
    # fails closed gracefully, and filesystem tools finish the fix!
    llm.add_canned_response(
        LLMResponse(
            content="Fix compute and try knowledge lookup",
            tool_calls=[
                ToolCallRequest(
                    id="c3",
                    name="modify_file",
                    arguments={
                        "file_path": "demo_pkg/core.py",
                        "replacements": [{"old_content": "return x * 4", "new_content": "return x * 3"}],
                    },
                ),
                ToolCallRequest(id="c4", name="find_symbols", arguments={"qualified_name": "compute"}),
            ],
        )
    )
    llm.add_canned_response(LLMResponse(content="Done attempt 2", tool_calls=[]))

    llm.set_structured_response(
        "ReviewSummaryOutput",
        ReviewSummaryOutput(
            summary="Fixed compute",
            commit_message="fix(core): compute x * 3",
            is_ready_for_commit=True,
        ),
    )

    service = KnowledgeService(settings)
    try:
        app = build_agent_graph(
            llm_client=llm,
            tool_registry=create_default_tool_registry(),
            settings=settings,
            knowledge_service=service,
            allow_ephemeral_knowledge=False,
        )
        final_state = await app.ainvoke(
            {
                "task_id": "task-retry-budget",
                "repository_url": "https://github.com/example/retry",
                "base_branch": "main",
                "working_branch": "agent-fix/retry",
                "workspace_path": str(ws),
                "user_instruction": "Fix compute multiplier",
                "max_retries": 2,
                "retry_count": 0,
            }
        )

        assert final_state["latest_test_passed"] is True
        assert final_state["retry_count"] == 1
        assert final_state["knowledge_coding_refreshes_used"] == 1
        assert final_state["knowledge_enrichment_refreshes_used"] == 1

        # Second find_symbols hit exhausted coding budget without bypassing via retry reset
        second_sym_res = next(
            item
            for item in final_state["tool_history"]
            if item["tool_name"] == "find_symbols" and item["success"] is False
        )
        assert second_sym_res["metadata"]["reason"] == "stale_exhausted"

        # Verify debugger and reviewer structured calls received KNOWLEDGE IMPACT CONTEXT
        # and avoided duplicating architectural_context / repo_summary
        structured_calls = [c for c in llm.call_history if c["type"] == "generate_structured"]
        dbg_prompt = next(c["prompt"] for c in structured_calls if c["schema"] == "DebugAnalysisOutput")
        rev_prompt = next(c["prompt"] for c in structured_calls if c["schema"] == "ReviewSummaryOutput")
        for p in (dbg_prompt, rev_prompt):
            assert "KNOWLEDGE IMPACT CONTEXT:" in p
            assert "demo_pkg/caller.py" in p
            assert "tests/test_core.py" in p
            assert "ARCHITECTURAL CONTEXT:" not in p
            assert "REPOSITORY CONTEXT:" not in p
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_enrichment_limits_skips_graceful_failures_and_cancellation(
    tmp_path: Path,
    test_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify <=5 target file limit, <=2000 char bound, empty-target skips, graceful failure, and CancelledError propagation."""
    settings = _make_settings(tmp_path, test_settings)
    monkeypatch.setattr("app.repository.git_manager.get_settings", lambda: settings)
    ws = settings.workspaces_root / "enrich-repo"
    _create_python_project(ws, settings=settings)

    # Prioritization: Python files come before non-Python files and max is 5
    raw_modified = [
        "CHANGELOG.md",
        "README.md",
        "docs/notes.txt",
        "demo_pkg/core.py",
        "demo_pkg/core.py",  # duplicate
        "demo_pkg/caller.py",
        "tests/test_core.py",
        "demo_pkg/z_other.py",
    ]
    selected = _select_enrichment_target_files(raw_modified, max_files=5)
    assert selected == [
        "demo_pkg/core.py",
        "demo_pkg/caller.py",
        "tests/test_core.py",
        "demo_pkg/z_other.py",
        "CHANGELOG.md",
    ]
    assert len(selected) == 5

    service = KnowledgeService(settings)
    llm = MockLLMClient()
    llm.set_structured_response(
        "DebugAnalysisOutput",
        DebugAnalysisOutput(root_cause="rc", proposed_fix="pf", files_to_modify=[]),
    )
    llm.set_structured_response(
        "ReviewSummaryOutput",
        ReviewSummaryOutput(summary="sum", commit_message="chore: ok", is_ready_for_commit=True),
    )
    ctx = WorkflowContext(llm_client=llm, settings=settings, knowledge_service=service)

    try:
        # 1. Empty modified_files -> build_targeted_retrieval_context is NOT called at all
        with patch.object(
            service,
            "build_targeted_retrieval_context",
            side_effect=AssertionError("must not call retrieval when modified_files is empty"),
        ):
            dbg_empty = await debugging_node(
                {
                    "task_id": "t-e1",
                    "workspace_path": str(ws),
                    "user_instruction": "Fix",
                    "modified_files": [],
                    "test_results": [{"output": "failed"}],
                    "knowledge_snapshot_id": "snap-existing",
                },
                ctx,
            )
            rev_empty = await review_node(
                {
                    "task_id": "t-e1",
                    "workspace_path": str(ws),
                    "user_instruction": "Fix",
                    "modified_files": [],
                    "knowledge_snapshot_id": "snap-existing",
                },
                ctx,
            )
        assert dbg_empty["knowledge_snapshot_id"] == "snap-existing"
        assert rev_empty["knowledge_snapshot_id"] == "snap-existing"

        # 2. Failed rebuild result (refreshes_consumed=1, snapshot_id=None) preserves snapshot_id and consumes budget
        failed_res = TargetedRetrievalResult(
            context="",
            snapshot_id=None,
            content_fingerprint=None,
            refreshes_consumed=1,
            freshness="unavailable",
            error="Simulated refresh failure",
        )
        with patch.object(
            service, "build_targeted_retrieval_context", AsyncMock(return_value=failed_res)
        ):
            dbg_fail = await debugging_node(
                {
                    "task_id": "t-e2",
                    "workspace_path": str(ws),
                    "user_instruction": "Fix",
                    "modified_files": raw_modified,
                    "test_results": [{"output": "failed"}],
                    "knowledge_snapshot_id": "snap-keep-me",
                    "knowledge_enrichment_refreshes_used": 0,
                },
                ctx,
            )
        assert dbg_fail["knowledge_snapshot_id"] == "snap-keep-me"
        assert dbg_fail["knowledge_enrichment_refreshes_used"] == 1
        assert "KNOWLEDGE IMPACT CONTEXT:" not in llm.call_history[-1]["prompt"]

        # 3. Oversized context is strictly bounded <= 2000 chars and target_files capped at 5
        captured_calls = []

        async def mock_oversized(workspace_path, snapshot_id, target_files, **kwargs):
            captured_calls.append((list(target_files), kwargs.get("max_chars")))
            return TargetedRetrievalResult(
                context="Z" * 2600,
                snapshot_id="snap-new-1",
                content_fingerprint="fp-new-1",
                refreshes_consumed=0,
                freshness="verified_live",
            )

        with patch.object(service, "build_targeted_retrieval_context", side_effect=mock_oversized):
            rev_bounded = await review_node(
                {
                    "task_id": "t-e3",
                    "workspace_path": str(ws),
                    "user_instruction": "Review",
                    "modified_files": raw_modified,
                    "knowledge_snapshot_id": "snap-keep-me",
                    "knowledge_enrichment_refreshes_used": 1,
                },
                ctx,
            )
        assert len(captured_calls[0][0]) == 5
        assert captured_calls[0][1] == 2000
        assert rev_bounded["knowledge_snapshot_id"] == "snap-new-1"
        assert rev_bounded["knowledge_content_fingerprint"] == "fp-new-1"
        prompt_text = llm.call_history[-1]["prompt"]
        ctx_block = prompt_text.split("KNOWLEDGE IMPACT CONTEXT:\n", 1)[1].split("\n\nGIT DIFF:", 1)[0]
        assert len(ctx_block) <= 2000

        # 4. Unexpected non-CancelledError exception degrades gracefully without breaking review
        with patch.object(
            service, "build_targeted_retrieval_context", AsyncMock(side_effect=RuntimeError("db boom"))
        ):
            rev_err = await review_node(
                {
                    "task_id": "t-e4",
                    "workspace_path": str(ws),
                    "user_instruction": "Review",
                    "modified_files": ["demo_pkg/core.py"],
                    "knowledge_snapshot_id": "snap-keep-me",
                },
                ctx,
            )
        assert rev_err["knowledge_snapshot_id"] == "snap-keep-me"
        assert rev_err["commit_message"] == "chore: ok"

        # 5. CancelledError MUST propagate from debugging_node, review_node, and coding_node
        with patch.object(
            service,
            "build_targeted_retrieval_context",
            AsyncMock(side_effect=asyncio.CancelledError("cancelled enrich")),
        ):
            with pytest.raises(asyncio.CancelledError):
                await debugging_node(
                    {
                        "task_id": "t-cancel-dbg",
                        "workspace_path": str(ws),
                        "user_instruction": "Debug",
                        "modified_files": ["demo_pkg/core.py"],
                        "test_results": [{"output": "fail"}],
                        "knowledge_snapshot_id": "snap-keep-me",
                    },
                    ctx,
                )
            with pytest.raises(asyncio.CancelledError):
                await review_node(
                    {
                        "task_id": "t-cancel-rev",
                        "workspace_path": str(ws),
                        "user_instruction": "Review",
                        "modified_files": ["demo_pkg/core.py"],
                        "knowledge_snapshot_id": "snap-keep-me",
                    },
                    ctx,
                )

        llm_cancel = MockLLMClient()
        llm_cancel.add_canned_response(
            LLMResponse(
                content="Call tool",
                tool_calls=[
                    ToolCallRequest(
                        id="ck1", name="find_symbols", arguments={"qualified_name": "compute"}
                    )
                ],
            )
        )
        with patch.object(
            service, "query_symbols", AsyncMock(side_effect=asyncio.CancelledError("cancelled tool"))
        ):
            with pytest.raises(asyncio.CancelledError):
                await coding_node(
                    {
                        "task_id": "t-cancel-code",
                        "workspace_path": str(ws),
                        "user_instruction": "Code",
                        "plan": {"objective": "Code", "steps": []},
                        "knowledge_snapshot_id": "snap-keep-me",
                    },
                    WorkflowContext(
                        llm_client=llm_cancel,
                        tool_registry=create_default_tool_registry(),
                        settings=settings,
                        knowledge_service=service,
                    ),
                )
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_prompt_guidance_and_approval_pause_resume_resets_counters(
    tmp_path: Path,
    test_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prompt guides optional knowledge usage; approval snapshot stays minimal and resume resets counters."""
    # Verify CODER_SYSTEM_PROMPT guidance without forcing trivial lookups
    lowered = CODER_SYSTEM_PROMPT.lower()
    assert "get_repo_architecture" in CODER_SYSTEM_PROMPT
    assert "find_symbols" in CODER_SYSTEM_PROMPT
    assert "inspect_module_knowledge" in CODER_SYSTEM_PROMPT
    assert "find_related_tests" in CODER_SYSTEM_PROMPT
    assert "trivial" in lowered
    assert "staleness" in lowered or "stale" in lowered

    import git

    db_path = tmp_path / "approval_m2f4.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}", echo=False)
    sf = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False, autoflush=False)

    class _SfWrap:
        def __call__(self):
            return sf()

    monkeypatch.setattr("app.services.task_service.get_session_factory", lambda: _SfWrap())

    try:
        await init_db(engine)
        from app.sandbox.local import LocalSubprocessSandbox

        settings = _make_settings(tmp_path, test_settings, max_coding_refreshes=1)
        monkeypatch.setattr("app.repository.git_manager.get_settings", lambda: settings)
        monkeypatch.setattr("app.graph.nodes.get_sandbox", lambda workspace_path: LocalSubprocessSandbox(workspace_path=workspace_path))
        monkeypatch.setattr("app.services.task_service.get_sandbox", lambda workspace_path: LocalSubprocessSandbox(workspace_path=workspace_path))
        remote_dir = tmp_path / "remotes" / "remote_appr.git"
        git.Repo.init(str(remote_dir), bare=True)
        seed_dir = tmp_path / "seed_appr"
        seed = git.Repo.init(str(seed_dir))
        (seed_dir / "app.py").write_text("def a():\n    return 1\n", encoding="utf-8")
        (seed_dir / "obsolete.py").write_text("# drop\n", encoding="utf-8")
        (seed_dir / "test_app.py").write_text("from app import a\ndef test_a():\n    assert a() == 1\n", encoding="utf-8")
        seed.git.add(A=True)
        seed.index.commit("Initial commit")
        seed.create_head("main")
        seed.create_remote("origin", str(remote_dir))
        seed.git.push("origin", "main:main")

        ws = settings.workspaces_root / "task-m2f4-appr"

        async with sf() as s:
            await TaskRepository(s).create_task(
                task_id="task-m2f4-appr",
                owner_id="test-owner",
                repository_url=str(remote_dir),
                user_instruction="Edit app.py then delete obsolete.py",
                workspace_path=str(ws),
            )

        llm = MockLLMClient()
        llm.set_structured_response(
            "PlanGenerationOutput",
            PlanGenerationOutput(
                objective="Edit and delete",
                architecture_overview="Edit app.py and remove obsolete.py",
                steps=[PlanStep(step_id=1, title="Work", description="Edit and delete")],
            ),
        )
        # Pre-pause coding turn: edits app.py, queries find_symbols (uses 1/1 coding refresh!), then requests delete_file
        llm.add_canned_response(
            LLMResponse(
                content="Edit app.py",
                tool_calls=[
                    ToolCallRequest(
                        id="p1",
                        name="modify_file",
                        arguments={
                            "file_path": "app.py",
                            "replacements": [{"old_content": "return 1", "new_content": "return 2 - 1"}],
                        },
                    )
                ],
            )
        )
        llm.add_canned_response(
            LLMResponse(
                content="Check symbol on updated workspace",
                tool_calls=[
                    ToolCallRequest(id="p2", name="find_symbols", arguments={"qualified_name": "a"})
                ],
            )
        )
        llm.add_canned_response(
            LLMResponse(
                content="Request delete_file approval",
                tool_calls=[
                    ToolCallRequest(id="p3", name="delete_file", arguments={"file_path": "obsolete.py"})
                ],
            )
        )
        # Post-resume turn: confirm resumed run still allows find_symbols (budget was reset to 0!)
        llm.add_canned_response(
            LLMResponse(
                content="Query symbol after resume",
                tool_calls=[
                    ToolCallRequest(id="r1", name="find_symbols", arguments={"qualified_name": "a"})
                ],
            )
        )
        llm.add_canned_response(LLMResponse(content="All done", tool_calls=[]))
        llm.set_structured_response(
            "ReviewSummaryOutput",
            ReviewSummaryOutput(
                summary="Deleted obsolete.py safely",
                commit_message="chore: delete obsolete file",
                is_ready_for_commit=True,
            ),
        )

        svc = TaskManagerService(llm_client=llm, settings=settings)
        ks = await svc.startup_knowledge_runtime()
        assert ks is not None

        orig_analyze_node = repository_analysis_node
        resumed_coding_inputs = []

        # Also spy on coding_node entry state on resume
        import app.graph.builder as builder_mod

        orig_coding = builder_mod.coding_node

        async def spy_coding(st: GraphState, ctx: WorkflowContext) -> GraphState:
            resumed_coding_inputs.append(
                {
                    "coding_used": st.get("knowledge_coding_refreshes_used"),
                    "enrich_used": st.get("knowledge_enrichment_refreshes_used"),
                    "blocked": st.get("knowledge_refresh_blocked"),
                }
            )
            return await orig_coding(st, ctx)

        monkeypatch.setattr(builder_mod, "coding_node", spy_coding)
        _ = orig_analyze_node

        try:
            await svc._execute_workflow(
                task_id="task-m2f4-appr",
                repository_url=str(remote_dir),
                user_instruction="Edit app.py then delete obsolete.py",
                workspace_path=str(ws),
                base_branch="main",
                working_branch="agent-fix/task-m2f4-appr",
                max_retries=1,
            )

            async with sf() as check_s:
                db_task = await TaskRepository(check_s).get_task(
                    "task-m2f4-appr", include_relations=True
                )
                assert db_task is not None
                assert db_task.status == TaskStatus.PAUSED_FOR_APPROVAL.value
                assert len(db_task.steps) == 1
                raw_snap = json.loads(db_task.steps[0].state_snapshot)
                # Existing M2F.3 minimal approval snapshot invariant preserved
                assert set(raw_snap.keys()) == {"knowledge_snapshot_id"}
                approval_id = db_task.approval_requests[0].id

            async with sf() as res_s:
                ok = await svc.resolve_approval(
                    task_id="task-m2f4-appr",
                    approval_id=approval_id,
                    approved=True,
                    feedback="Approved",
                    session=res_s,

                    owner_id="test-owner",                )
                assert ok is True

            bg = svc._active_tasks.get("task-m2f4-appr")
            if bg is not None:
                await bg

            async with sf() as done_s:
                done_task = await TaskRepository(done_s).get_task(
                    "task-m2f4-appr", include_relations=True
                )
                assert done_task is not None
                assert done_task.status == TaskStatus.COMPLETED.value

            # H1: Resumed run preserves coding_used budget instead of resetting it to 0
            assert resumed_coding_inputs == [
                {"coding_used": 0, "enrich_used": 0, "blocked": False},
                {"coding_used": 1, "enrich_used": 0, "blocked": False},
            ]
        finally:
            await svc.shutdown_knowledge_runtime()
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_repository_analysis_missing_knowledge_enabled_defaults_disabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing settings.knowledge_enabled must treat knowledge as disabled without calling KnowledgeService."""
    ws = tmp_path / "workspaces" / "repo_missing_setting"
    _create_python_project(ws, settings=Settings(workspaces_root=tmp_path / "workspaces"))

    # Settings object deliberately omits 'knowledge_enabled'
    minimal_settings = SimpleNamespace(
        workspaces_root=tmp_path / "workspaces",
        require_human_approval_for_destructive_actions=False,
    )

    def forbid_ks(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("KnowledgeService must not be instantiated or called when knowledge_enabled is missing")

    monkeypatch.setattr("app.graph.nodes.KnowledgeService", forbid_ks)

    class _FakeService:
        async def analyze_repository(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("analyze_repository must not be called when knowledge_enabled is missing")

    base_state: GraphState = {
        "task_id": "task-missing-setting",
        "repository_url": "https://github.com/example/missing",
        "base_branch": "main",
        "working_branch": "agent-fix/missing",
        "workspace_path": str(ws),
        "user_instruction": "Inspect repository",
    }

    # Check both default allow_ephemeral_knowledge=True (no service) and injected service paths
    for ks_arg in (None, _FakeService()):
        ctx = WorkflowContext(
            llm_client=MockLLMClient(),
            tool_registry=create_default_tool_registry(),
            settings=minimal_settings,
            knowledge_service=ks_arg,  # type: ignore[arg-type]
        )
        res = await repository_analysis_node(base_state, ctx)
        assert res["current_phase"] == "repository_analysis"
        assert res["knowledge_snapshot_id"] is None
        assert res["knowledge_content_fingerprint"] is None
        assert res["knowledge_okf_dir"] is None
        assert res["architectural_context"] == ""
        assert res["knowledge_metadata"]["enabled"] is False
        assert res["knowledge_metadata"]["reuse_reason"] == "disabled"
        assert res["knowledge_metadata"]["fallback_used"] is False
        assert res["knowledge_coding_refreshes_used"] == 0
        assert res["knowledge_enrichment_refreshes_used"] == 0
        assert res["knowledge_refresh_blocked"] is False
        assert "demo_pkg/core.py" in res["file_list"]
        assert res["detected_framework"] == "Python"
        assert res["detected_test_command"] == "pytest -v"
        assert "Repository contains" in res["repo_summary"]
