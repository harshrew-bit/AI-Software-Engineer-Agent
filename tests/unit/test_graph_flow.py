"""Unit & Integration tests for LangGraph Workflow execution."""

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock
import pytest

from app.agents.schemas import (
    DebugAnalysisOutput,
    PlanGenerationOutput,
    ReviewSummaryOutput,
)
from app.graph.builder import build_agent_graph
from app.graph.edges import should_continue_testing
from app.graph.nodes import WorkflowContext, planning_node, repository_analysis_node
from app.graph.state import GraphState
from app.knowledge.okf_serializer import OKFSerializationError, OKFSerializer
from app.knowledge.service import KnowledgeService
from app.knowledge.sqlite_store import SQLiteKnowledgeStore, SnapshotPersistenceError
from app.llm.base import LLMResponse, ToolCallRequest
from app.llm.mock import MockLLMClient
from app.models.state import PlanStep
from app.repository.git_manager import GitWorkspaceManager
from app.tools.registry import create_default_tool_registry


def _isolated_knowledge_settings(test_settings, tmp_path: Path, *, enabled: bool = True):
    return test_settings.model_copy(
        update={
            "app_env": "testing",
            "workspaces_root": tmp_path,
            "knowledge_enabled": enabled,
            "knowledge_database_url": f"sqlite+aiosqlite:///{tmp_path / 'knowledge.db'}",
            "knowledge_okf_root": tmp_path.parent / f"{tmp_path.name}_knowledge_okf",
        }
    )


@pytest.fixture(autouse=True)
def _isolated_graph_flow_env(tmp_path, test_settings, monkeypatch):
    """Ensure GitWorkspaceManager and sandboxes in graph flow tests use isolated tmp_path settings."""
    from app.sandbox.local import LocalSubprocessSandbox

    scoped = test_settings.model_copy(
        update={
            "app_env": "testing",
            "workspaces_root": tmp_path,
        }
    )
    monkeypatch.setattr("app.repository.git_manager.get_settings", lambda: scoped)
    monkeypatch.setattr(
        "app.graph.nodes.get_sandbox",
        lambda workspace_path, **kwargs: LocalSubprocessSandbox(workspace_path=workspace_path),
    )
    return scoped


def test_should_continue_testing_edges():
    """Test conditional edge routing logic."""
    # 1. Tests passed -> route to review
    state_pass: GraphState = {"latest_test_passed": True, "retry_count": 0, "max_retries": 3}
    assert should_continue_testing(state_pass) == "review"

    # 2. Tests failed & retry < max -> route to debugging
    state_fail: GraphState = {"latest_test_passed": False, "retry_count": 1, "max_retries": 3}
    assert should_continue_testing(state_fail) == "debugging"

    # 3. Tests failed & retry >= max -> route to END (__end__)
    state_max_retry: GraphState = {"latest_test_passed": False, "retry_count": 3, "max_retries": 3}
    assert should_continue_testing(state_max_retry) == "__end__"


@pytest.mark.asyncio
async def test_full_graph_workflow_single_pass(tmp_path, test_settings):
    """Test end-to-end execution of compiled LangGraph with single pass."""
    ws = tmp_path / "workspace"
    git_manager = GitWorkspaceManager(task_id="task-graph-1", workspace_path=ws)
    git_manager.init_local_empty_repo()

    # Initial sample test file that passes
    (ws / "test_calc.py").write_text("def test_add():\n    assert 1 + 1 == 2\n")
    git_manager.commit("Initial test setup")

    mock_llm = MockLLMClient()

    # 1. Planner Output
    mock_llm.set_structured_response(
        "PlanGenerationOutput",
        PlanGenerationOutput(
            objective="Add calculator feature",
            architecture_overview="Add calc.py with add function",
            steps=[PlanStep(step_id=1, title="Create calc", description="Create calc.py")],
        ),
    )

    # 2. Coder Tool Call
    mock_llm.add_canned_response(
        LLMResponse(
            content="Creating calc.py",
            tool_calls=[
                ToolCallRequest(
                    id="call_1",
                    name="create_file",
                    arguments={"file_path": "calc.py", "content": "def add(a, b):\n    return a + b\n"},
                )
            ],
        )
    )

    # 3. Reviewer Output
    mock_llm.set_structured_response(
        "ReviewSummaryOutput",
        ReviewSummaryOutput(
            summary="Added calc.py with add function",
            commit_message="feat: add calculator function",
            is_ready_for_commit=True,
        ),
    )

    isolated_settings = _isolated_knowledge_settings(test_settings, tmp_path)
    app = build_agent_graph(
        llm_client=mock_llm,
        tool_registry=create_default_tool_registry(),
        settings=isolated_settings,
    )

    initial_state: GraphState = {
        "task_id": "task-graph-1",
        "repository_url": "https://github.com/example/calc",
        "base_branch": "main",
        "working_branch": "agent-fix/task-graph-1",
        "workspace_path": str(ws),
        "user_instruction": "Add calculator add function",
        "max_retries": 3,
        "retry_count": 0,
    }

    final_state = await app.ainvoke(initial_state)

    assert final_state["current_phase"] in ("commit", "pull_request")
    assert final_state["latest_test_passed"] is True
    assert final_state["commit_sha"] is not None
    assert (ws / "calc.py").exists()
    assert final_state["knowledge_snapshot_id"] is not None
    assert final_state["architectural_context"]


@pytest.mark.asyncio
async def test_graph_workflow_with_debug_retry_loop(tmp_path, test_settings):
    """Test iterative self-healing test & debug loop."""
    ws = tmp_path / "workspace_debug"
    git_manager = GitWorkspaceManager(task_id="task-graph-debug", workspace_path=ws)
    git_manager.init_local_empty_repo()

    # Initial test file expecting multiply function
    (ws / "test_multiply.py").write_text("import multiply\ndef test_mult():\n    assert multiply.multiply(3, 4) == 12\n")
    git_manager.commit("Initial multiply test")

    mock_llm = MockLLMClient()

    # 1. Planner Output
    mock_llm.set_structured_response(
        "PlanGenerationOutput",
        PlanGenerationOutput(
            objective="Implement multiply",
            architecture_overview="Create multiply.py",
            steps=[PlanStep(step_id=1, title="Create multiply.py", description="Write function")],
        ),
    )

    # 2. Coder Turn 1 (Buggy implementation: return a + b instead of a * b)
    mock_llm.add_canned_response(
        LLMResponse(
            content="Creating multiply.py with bug",
            tool_calls=[
                ToolCallRequest(
                    id="call_bug",
                    name="create_file",
                    arguments={"file_path": "multiply.py", "content": "def multiply(a, b):\n    return a + b\n"},
                )
            ],
        )
    )
    # Turn 1 completes coding
    mock_llm.add_canned_response(LLMResponse(content="Completed initial implementation", tool_calls=[]))

    # 3. Debugger Output (Analyzing failure: 7 != 12)
    mock_llm.set_structured_response(
        "DebugAnalysisOutput",
        DebugAnalysisOutput(
            root_cause="Used addition '+' instead of multiplication '*'",
            proposed_fix="Change return a + b to return a * b",
            files_to_modify=["multiply.py"],
        ),
    )

    # 4. Coder Turn 2 (Fixing the bug)
    mock_llm.add_canned_response(
        LLMResponse(
            content="Fixing multiply.py",
            tool_calls=[
                ToolCallRequest(
                    id="call_fix",
                    name="modify_file",
                    arguments={
                        "file_path": "multiply.py",
                        "replacements": [
                            {"old_content": "return a + b", "new_content": "return a * b"}
                        ],
                    },
                )
            ],
        )
    )
    # Turn 2 completes coding
    mock_llm.add_canned_response(LLMResponse(content="Completed fix", tool_calls=[]))

    # 5. Reviewer Output
    mock_llm.set_structured_response(
        "ReviewSummaryOutput",
        ReviewSummaryOutput(
            summary="Implemented and fixed multiply function",
            commit_message="feat: implement multiply function",
            is_ready_for_commit=True,
        ),
    )

    isolated_settings = _isolated_knowledge_settings(test_settings, tmp_path)
    app = build_agent_graph(
        llm_client=mock_llm,
        tool_registry=create_default_tool_registry(),
        settings=isolated_settings,
    )

    initial_state: GraphState = {
        "task_id": "task-graph-debug",
        "repository_url": "https://github.com/example/math",
        "base_branch": "main",
        "working_branch": "agent-fix/task-graph-debug",
        "workspace_path": str(ws),
        "user_instruction": "Implement multiply module",
        "max_retries": 3,
        "retry_count": 0,
    }

    final_state = await app.ainvoke(initial_state)

    # Verified that it entered debugging, looped back to coding, and succeeded on second test pass!
    assert final_state["retry_count"] == 1
    assert final_state["latest_test_passed"] is True
    assert final_state["current_phase"] in ("commit", "pull_request")
    assert "return a * b" in (ws / "multiply.py").read_text()


@pytest.mark.asyncio
async def test_repository_analysis_injects_knowledge_service_and_reuses_snapshot(
    tmp_path, test_settings
):
    """Injected KnowledgeService populates GraphState knowledge fields and supports verified reuse."""
    ws = tmp_path / "repo_knowledge"
    git_manager = GitWorkspaceManager(task_id="task-know-1", workspace_path=ws)
    git_manager.init_local_empty_repo()
    (ws / "app.py").write_text("def greet(name: str) -> str:\n    return f'hi {name}'\n")
    (ws / "test_app.py").write_text("from app import greet\ndef test_greet():\n    assert greet('x') == 'hi x'\n")
    git_manager.commit("Initial python files")

    settings = _isolated_knowledge_settings(test_settings, tmp_path, enabled=True)
    ks = KnowledgeService(settings=settings)
    try:
        context = WorkflowContext(
            llm_client=MockLLMClient(),
            tool_registry=create_default_tool_registry(),
            settings=settings,
            knowledge_service=ks,
        )
        base_state: GraphState = {
            "task_id": "task-know-1",
            "repository_url": "https://github.com/example/know",
            "base_branch": "main",
            "working_branch": "agent-fix/task-know-1",
            "workspace_path": str(ws),
            "user_instruction": "Inspect repository",
        }

        first_state = await repository_analysis_node(base_state, context)

        assert first_state["current_phase"] == "repository_analysis"
        assert "app.py" in first_state["file_list"]
        assert "test_app.py" in first_state["file_list"]
        assert first_state["detected_framework"] == "Python"
        assert first_state["detected_test_command"] == "pytest -v"
        assert first_state["repo_summary"]
        assert first_state["architectural_context"]
        assert first_state["knowledge_snapshot_id"] is not None
        assert first_state["knowledge_content_fingerprint"] is not None
        assert first_state["knowledge_okf_dir"] is not None
        assert Path(first_state["knowledge_okf_dir"]).is_dir()
        meta1 = first_state["knowledge_metadata"]
        assert isinstance(meta1, dict)
        assert meta1["enabled"] is True
        assert meta1["persisted"] is True
        assert meta1["reused_snapshot"] is False
        assert meta1["fallback_used"] is False

        # Passing prior knowledge_snapshot_id triggers verified_reuse on unchanged workspace
        second_state = await repository_analysis_node(first_state, context)
        meta2 = second_state["knowledge_metadata"]
        assert second_state["knowledge_snapshot_id"] == first_state["knowledge_snapshot_id"]
        assert meta2["reused_snapshot"] is True
        assert meta2["reuse_reason"] == "verified_reuse"
        # External KnowledgeService must remain open after node execution
        assert ks._closed is False
    finally:
        await ks.close()


@pytest.mark.asyncio
async def test_repository_analysis_knowledge_disabled_uses_lightweight_discovery(
    tmp_path, test_settings
):
    """When knowledge_enabled=False, repository_analysis_node runs lightweight discovery without SQLite or OKF."""
    ws = tmp_path / "repo_disabled"
    git_manager = GitWorkspaceManager(task_id="task-disabled", workspace_path=ws)
    git_manager.init_local_empty_repo()
    (ws / "package.json").write_text('{"name": "demo", "scripts": {"test": "jest"}}')
    (ws / "index.js").write_text("module.exports = () => 1;\n")
    git_manager.commit("Add JS project")

    settings = _isolated_knowledge_settings(test_settings, tmp_path, enabled=False)
    context = WorkflowContext(
        llm_client=MockLLMClient(),
        tool_registry=create_default_tool_registry(),
        settings=settings,
    )
    state: GraphState = {
        "task_id": "task-disabled",
        "repository_url": "https://github.com/example/disabled",
        "base_branch": "main",
        "working_branch": "agent-fix/task-disabled",
        "workspace_path": str(ws),
        "user_instruction": "Inspect JS repo",
    }

    result = await repository_analysis_node(state, context)

    assert result["current_phase"] == "repository_analysis"
    assert "package.json" in result["file_list"]
    assert "index.js" in result["file_list"]
    assert result["detected_framework"] == "Node.js"
    assert result["detected_test_command"] == "npm test"
    assert result["repo_summary"]
    assert result["architectural_context"] == ""
    assert result["knowledge_snapshot_id"] is None
    assert result["knowledge_okf_dir"] is None
    assert result["knowledge_metadata"]["enabled"] is False
    assert result["knowledge_metadata"]["reuse_reason"] == "disabled"
    assert result["knowledge_metadata"]["persisted"] is False
    assert not (tmp_path / "knowledge.db").exists()
    assert not (tmp_path / "knowledge_okf").exists()


@pytest.mark.asyncio
async def test_repository_analysis_sqlite_failure_preserves_in_memory_context(
    tmp_path, test_settings, monkeypatch
):
    """SQLite persistence failure preserves in-memory snapshot identity and architectural_context."""
    ws = tmp_path / "repo_sqlite_fail"
    git_manager = GitWorkspaceManager(task_id="task-sqlite-fail", workspace_path=ws)
    git_manager.init_local_empty_repo()
    (ws / "service.py").write_text("def compute():\n    return 42\n")
    git_manager.commit("Add service module")

    async def failing_save(self, snapshot, *, on_conflict="error"):
        raise SnapshotPersistenceError("simulated sqlite disk full")

    monkeypatch.setattr(SQLiteKnowledgeStore, "save_snapshot", failing_save)

    settings = _isolated_knowledge_settings(test_settings, tmp_path, enabled=True)
    ks = KnowledgeService(settings=settings)
    try:
        context = WorkflowContext(
            llm_client=MockLLMClient(),
            tool_registry=create_default_tool_registry(),
            settings=settings,
            knowledge_service=ks,
        )
        state: GraphState = {
            "task_id": "task-sqlite-fail",
            "repository_url": "https://github.com/example/sqlite-fail",
            "base_branch": "main",
            "working_branch": "agent-fix/task-sqlite-fail",
            "workspace_path": str(ws),
            "user_instruction": "Inspect despite SQLite failure",
        }

        result = await repository_analysis_node(state, context)

        assert result["knowledge_snapshot_id"] is not None
        assert result["architectural_context"]
        assert "service.py" in result["repo_summary"]
        assert "service.py" in result["file_list"]
        assert result["knowledge_metadata"]["persisted"] is False
        assert result["knowledge_metadata"]["fallback_used"] is False
        assert any("simulated sqlite disk full" in w for w in result["knowledge_metadata"]["warnings"])
    finally:
        await ks.close()


@pytest.mark.asyncio
async def test_repository_analysis_okf_failure_preserves_sqlite_and_context(
    tmp_path, test_settings, monkeypatch
):
    """OKF export failure preserves persisted SQLite snapshot and architectural_context."""
    ws = tmp_path / "repo_okf_fail"
    git_manager = GitWorkspaceManager(task_id="task-okf-fail", workspace_path=ws)
    git_manager.init_local_empty_repo()
    (ws / "module.py").write_text("def run():\n    return True\n")
    git_manager.commit("Add module")

    def failing_export(self, snapshot, output_dir, **kwargs):
        raise OKFSerializationError("simulated okf write failure")

    monkeypatch.setattr(OKFSerializer, "serialize_incremental", failing_export)

    settings = _isolated_knowledge_settings(test_settings, tmp_path, enabled=True)
    ks = KnowledgeService(settings=settings)
    try:
        context = WorkflowContext(
            llm_client=MockLLMClient(),
            tool_registry=create_default_tool_registry(),
            settings=settings,
            knowledge_service=ks,
        )
        state: GraphState = {
            "task_id": "task-okf-fail",
            "repository_url": "https://github.com/example/okf-fail",
            "base_branch": "main",
            "working_branch": "agent-fix/task-okf-fail",
            "workspace_path": str(ws),
            "user_instruction": "Inspect despite OKF failure",
        }

        result = await repository_analysis_node(state, context)

        assert result["knowledge_snapshot_id"] is not None
        assert result["architectural_context"]
        assert result["knowledge_okf_dir"] is None
        assert result["knowledge_metadata"]["persisted"] is True
        assert "simulated okf write failure" in (result["knowledge_metadata"]["okf_fallback_reason"] or "")
        assert any("simulated okf write failure" in w for w in result["knowledge_metadata"]["warnings"])
    finally:
        await ks.close()


@pytest.mark.asyncio
async def test_repository_analysis_unexpected_error_falls_back_to_legacy(
    tmp_path, test_settings
):
    """Unexpected KnowledgeService exceptions fall back to legacy list_files analysis."""
    ws = tmp_path / "repo_unexpected"
    ws.mkdir()
    (ws / "main.py").write_text("print('hello')\n")

    mock_ks = AsyncMock(spec=KnowledgeService)
    mock_ks.analyze_repository = AsyncMock(side_effect=RuntimeError("unexpected crash"))

    settings = _isolated_knowledge_settings(test_settings, tmp_path, enabled=True)
    context = WorkflowContext(
        llm_client=MockLLMClient(),
        tool_registry=create_default_tool_registry(),
        settings=settings,
        knowledge_service=mock_ks,
    )
    state: GraphState = {
        "task_id": "task-unexpected",
        "repository_url": "https://github.com/example/unexpected",
        "base_branch": "main",
        "working_branch": "agent-fix/task-unexpected",
        "workspace_path": str(ws),
        "user_instruction": "Recover cleanly",
    }

    result = await repository_analysis_node(state, context)

    assert result["current_phase"] == "repository_analysis"
    assert "main.py" in result["file_list"]
    assert result["detected_framework"] == "Python"
    assert result["detected_test_command"] == "pytest -v"
    assert "main.py" in result["repo_summary"]
    assert result["architectural_context"] == ""
    assert result["knowledge_snapshot_id"] is None
    assert result["knowledge_metadata"]["reuse_reason"] == "legacy_fallback"
    assert result["knowledge_metadata"]["fallback_used"] is True
    assert result["knowledge_metadata"]["error"] == "unexpected crash"


@pytest.mark.asyncio
async def test_repository_analysis_propagates_cancelled_error_and_closes_local_ks(
    tmp_path, test_settings, monkeypatch
):
    """asyncio.CancelledError always propagates without legacy fallback and closes local KnowledgeService."""
    ws = tmp_path / "repo_cancel"
    ws.mkdir()
    (ws / "main.py").write_text("print('hi')\n")

    # 1. Injected KnowledgeService cancellation
    mock_ks = AsyncMock(spec=KnowledgeService)
    mock_ks.analyze_repository = AsyncMock(side_effect=asyncio.CancelledError())
    registry = create_default_tool_registry()
    dispatch_spy = AsyncMock(wraps=registry.dispatch)
    monkeypatch.setattr(registry, "dispatch", dispatch_spy)

    settings = _isolated_knowledge_settings(test_settings, tmp_path, enabled=True)
    injected_ctx = WorkflowContext(
        llm_client=MockLLMClient(),
        tool_registry=registry,
        settings=settings,
        knowledge_service=mock_ks,
    )
    state: GraphState = {
        "task_id": "task-cancel",
        "repository_url": "https://github.com/example/cancel",
        "base_branch": "main",
        "working_branch": "agent-fix/task-cancel",
        "workspace_path": str(ws),
        "user_instruction": "Cancel check",
    }

    with pytest.raises(asyncio.CancelledError):
        await repository_analysis_node(state, injected_ctx)
    dispatch_spy.assert_not_called()
    mock_ks.close.assert_not_called()

    # 2. Locally instantiated KnowledgeService still closes cleanly before re-raising
    close_spy = AsyncMock()
    monkeypatch.setattr(
        KnowledgeService,
        "analyze_repository",
        AsyncMock(side_effect=asyncio.CancelledError()),
    )
    monkeypatch.setattr(KnowledgeService, "close", close_spy)

    local_ctx = WorkflowContext(
        llm_client=MockLLMClient(),
        tool_registry=registry,
        settings=settings,
    )
    with pytest.raises(asyncio.CancelledError):
        await repository_analysis_node(state, local_ctx)
    close_spy.assert_awaited_once()


def test_build_agent_graph_accepts_injected_knowledge_service(test_settings):
    """build_agent_graph wires optional knowledge_service without breaking existing signatures."""
    mock_ks = KnowledgeService(settings=test_settings)
    compiled_with_ks = build_agent_graph(
        llm_client=MockLLMClient(),
        tool_registry=create_default_tool_registry(),
        settings=test_settings,
        knowledge_service=mock_ks,
        allow_ephemeral_knowledge=False,
    )
    compiled_without_ks = build_agent_graph(llm_client=MockLLMClient())
    assert compiled_with_ks is not None
    assert compiled_without_ks is not None


@pytest.mark.asyncio
async def test_planning_node_consumes_and_bounds_architectural_context(test_settings):
    """planning_node forwards architectural_context when present, bounds it, and keeps empty behavior intact."""
    captured_prompts = []

    class CapturingMockLLM(MockLLMClient):
        async def generate_structured(self, prompt, response_schema, system_instruction=None, **kwargs):
            captured_prompts.append(prompt)
            return await super().generate_structured(
                prompt=prompt,
                response_schema=response_schema,
                system_instruction=system_instruction,
                **kwargs,
            )

    llm = CapturingMockLLM()
    llm.set_structured_response(
        "PlanGenerationOutput",
        PlanGenerationOutput(
            objective="Test planning context",
            architecture_overview="Overview",
            steps=[PlanStep(step_id=1, title="Step", description="Desc")],
        ),
    )

    bounded_settings = test_settings.model_copy(update={"knowledge_context_max_chars": 500})
    context = WorkflowContext(llm_client=llm, settings=bounded_settings)

    # 1. Empty / missing architectural_context -> omitted cleanly
    empty_state: GraphState = {
        "task_id": "task-plan-empty",
        "user_instruction": "Do work",
        "repo_summary": "Summary text",
        "file_list": ["a.py"],
        "architectural_context": "   ",
    }
    await planning_node(empty_state, context)
    assert "ARCHITECTURAL CONTEXT:" not in captured_prompts[-1]

    # 2. Non-empty architectural_context within budget -> included verbatim
    short_ctx = "## Modules\n- app/main.py"
    short_state: GraphState = {
        "task_id": "task-plan-short",
        "user_instruction": "Do work",
        "repo_summary": "Summary text",
        "file_list": ["app/main.py"],
        "architectural_context": short_ctx,
    }
    await planning_node(short_state, context)
    assert f"ARCHITECTURAL CONTEXT:\n{short_ctx}\n\n" in captured_prompts[-1]

    # 3. Oversized architectural_context -> bounded strictly to knowledge_context_max_chars (500)
    oversized_ctx = "X" * 1200
    large_state: GraphState = {
        "task_id": "task-plan-large",
        "user_instruction": "Do work",
        "repo_summary": "Summary text",
        "file_list": ["app/main.py"],
        "architectural_context": oversized_ctx,
    }
    await planning_node(large_state, context)
    last_prompt = captured_prompts[-1]
    marker = "ARCHITECTURAL CONTEXT:\n"
    section = last_prompt.split(marker, 1)[1].split("\n\nAVAILABLE FILES:", 1)[0]
    assert len(section) == 500
    assert section.endswith("\n...[truncated]")


@pytest.mark.asyncio
async def test_allow_ephemeral_knowledge_false_skips_temporary_service_and_uses_legacy(
    tmp_path, test_settings, monkeypatch
):
    """When allow_ephemeral_knowledge=False and no KS is injected, use legacy discovery without constructing KS."""
    ws = tmp_path / "repo_no_ephemeral"
    ws.mkdir()
    (ws / "app.py").write_text("print('ok')\n")

    def forbid_ks_init(*args, **kwargs):
        raise AssertionError("Ephemeral KnowledgeService must not be instantiated")

    monkeypatch.setattr("app.graph.nodes.KnowledgeService", forbid_ks_init)

    # 1. Disallowed ephemeral with knowledge_enabled=True
    enabled_settings = _isolated_knowledge_settings(test_settings, tmp_path, enabled=True)
    ctx_enabled = WorkflowContext(
        llm_client=MockLLMClient(),
        tool_registry=create_default_tool_registry(),
        settings=enabled_settings,
        knowledge_service=None,
        allow_ephemeral_knowledge=False,
    )
    state: GraphState = {
        "task_id": "task-no-eph-1",
        "repository_url": "https://github.com/example/no-eph",
        "base_branch": "main",
        "working_branch": "agent-fix/task-no-eph-1",
        "workspace_path": str(ws),
        "user_instruction": "Inspect",
    }
    res1 = await repository_analysis_node(state, ctx_enabled)
    assert "app.py" in res1["file_list"]
    assert res1["architectural_context"] == ""
    assert res1["knowledge_snapshot_id"] is None
    assert res1["knowledge_metadata"]["reuse_reason"] == "ephemeral_disallowed"
    assert res1["knowledge_metadata"]["fallback_used"] is True

    # 2. Disallowed ephemeral with knowledge_enabled=False
    disabled_settings = _isolated_knowledge_settings(test_settings, tmp_path, enabled=False)
    ctx_disabled = WorkflowContext(
        llm_client=MockLLMClient(),
        tool_registry=create_default_tool_registry(),
        settings=disabled_settings,
        knowledge_service=None,
        allow_ephemeral_knowledge=False,
    )
    res2 = await repository_analysis_node(state, ctx_disabled)
    assert res2["knowledge_metadata"]["enabled"] is False
    assert res2["knowledge_metadata"]["reuse_reason"] == "disabled"
    assert res2["knowledge_metadata"]["fallback_used"] is False

    # 3. With allow_ephemeral_knowledge=False and an injected KnowledgeService, injected KS is still used
    monkeypatch.setattr("app.graph.nodes.KnowledgeService", KnowledgeService)
    injected_ks = KnowledgeService(settings=disabled_settings)
    try:
        ctx_injected = WorkflowContext(
            llm_client=MockLLMClient(),
            tool_registry=create_default_tool_registry(),
            settings=disabled_settings,
            knowledge_service=injected_ks,
            allow_ephemeral_knowledge=False,
        )
        res3 = await repository_analysis_node(state, ctx_injected)
        assert res3["knowledge_metadata"]["reuse_reason"] == "disabled"
        assert res3["knowledge_metadata"]["enabled"] is False
    finally:
        await injected_ks.close()

    # 4. Full graph execution with allow_ephemeral_knowledge=False works end-to-end without KS instantiation
    monkeypatch.setattr("app.graph.nodes.KnowledgeService", forbid_ks_init)
    git_mgr = GitWorkspaceManager(task_id="task-no-eph-graph", workspace_path=ws, settings=disabled_settings)
    git_mgr.init_local_empty_repo()
    (ws / "test_app.py").write_text("def test_ok():\n    assert True\n")
    git_mgr.commit("Init")
    llm = MockLLMClient()
    llm.set_structured_response(
        "PlanGenerationOutput",
        PlanGenerationOutput(
            objective="Simple",
            architecture_overview="Overview",
            steps=[PlanStep(step_id=1, title="Modify", description="Edit")],
        ),
    )
    llm.add_canned_response(
        LLMResponse(
            content="Create helper",
            tool_calls=[
                ToolCallRequest(
                    id="c1",
                    name="create_file",
                    arguments={"file_path": "helper.py", "content": "X = 1\n"},
                )
            ],
        )
    )
    llm.set_structured_response(
        "ReviewSummaryOutput",
        ReviewSummaryOutput(
            summary="Done",
            commit_message="feat: add helper",
            is_ready_for_commit=True,
        ),
    )
    graph = build_agent_graph(
        llm_client=llm,
        tool_registry=create_default_tool_registry(),
        settings=enabled_settings,
        allow_ephemeral_knowledge=False,
    )
    final_state = await graph.ainvoke(state)
    assert final_state["knowledge_metadata"]["reuse_reason"] == "ephemeral_disallowed"
    assert (ws / "helper.py").exists()


@pytest.mark.asyncio
async def test_local_knowledge_cleanup_failure_propagates_and_is_observable(
    tmp_path, test_settings, monkeypatch, caplog
):
    """Cleanup failure on locally owned KnowledgeService propagates on success and is observable on errors."""
    ws = tmp_path / "repo_cleanup_fail"
    git_mgr = GitWorkspaceManager(task_id="task-cleanup", workspace_path=ws)
    git_mgr.init_local_empty_repo()
    (ws / "mod.py").write_text("x = 1\n")
    git_mgr.commit("Init")

    settings = _isolated_knowledge_settings(test_settings, tmp_path, enabled=True)
    ctx = WorkflowContext(
        llm_client=MockLLMClient(),
        tool_registry=create_default_tool_registry(),
        settings=settings,
    )
    state: GraphState = {
        "task_id": "task-cleanup",
        "repository_url": "https://github.com/example/cleanup",
        "base_branch": "main",
        "working_branch": "agent-fix/task-cleanup",
        "workspace_path": str(ws),
        "user_instruction": "Inspect",
    }

    # 1. Clean analysis followed by close() failure must raise (not swallow leak)
    orig_close = KnowledgeService.close

    async def failing_close_after_cleanup(self):
        await orig_close(self)
        raise TimeoutError("local close timed out")

    monkeypatch.setattr(KnowledgeService, "close", failing_close_after_cleanup)
    with caplog.at_level("ERROR"):
        with pytest.raises(TimeoutError, match="local close timed out"):
            await repository_analysis_node(state, ctx)
    assert "Failed closing temporary KnowledgeService" in caplog.text

    # 2. Analysis exception + close() failure preserves original error in fallback and exposes cleanup_error
    caplog.clear()
    monkeypatch.setattr(
        KnowledgeService,
        "analyze_repository",
        AsyncMock(side_effect=RuntimeError("analysis boom")),
    )
    monkeypatch.setattr(
        KnowledgeService,
        "close",
        AsyncMock(side_effect=OSError("close leaked")),
    )
    with caplog.at_level("ERROR"):
        fallback_state = await repository_analysis_node(state, ctx)
    meta = fallback_state["knowledge_metadata"]
    assert meta["reuse_reason"] == "legacy_fallback"
    assert meta["fallback_used"] is True
    assert meta["error"] == "analysis boom"
    assert meta["cleanup_error"] == "close leaked"
    assert any("Cleanup error: close leaked" in w for w in meta["warnings"])
    assert "Failed closing temporary KnowledgeService" in caplog.text

    # 3. CancelledError + close() failure preserves CancelledError and logs ERROR
    caplog.clear()
    monkeypatch.setattr(
        KnowledgeService,
        "analyze_repository",
        AsyncMock(side_effect=asyncio.CancelledError("task cancelled")),
    )
    monkeypatch.setattr(
        KnowledgeService,
        "close",
        AsyncMock(side_effect=TimeoutError("stuck close on cancel")),
    )
    with caplog.at_level("ERROR"):
        with pytest.raises(asyncio.CancelledError, match="task cancelled"):
            await repository_analysis_node(state, ctx)
    assert "stuck close on cancel" in caplog.text
