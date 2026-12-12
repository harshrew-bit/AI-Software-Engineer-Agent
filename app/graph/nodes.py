"""LangGraph Node Implementations with Agentic Tool Execution Loop & DB Auditing."""

import asyncio
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from app.agents.prompts import (
    CODER_SYSTEM_PROMPT,
    DEBUGGER_SYSTEM_PROMPT,
    PLANNER_SYSTEM_PROMPT,
    REVIEWER_SYSTEM_PROMPT,
)
from app.agents.schemas import (
    DebugAnalysisOutput,
    PlanGenerationOutput,
    ReviewSummaryOutput,
)
from app.config import get_settings
from app.graph.state import GraphState
from app.knowledge.service import KnowledgeService, RepositoryKnowledgeAnalysis
from app.llm.base import BaseLLMClient, LLMMessage
from app.models.enums import TaskStatus, WorkflowPhase
from app.models.state import AgentPlan, PlanStep
from app.models.task import TaskEvent
from app.repository.git_manager import GitWorkspaceManager
from app.sandbox.factory import get_sandbox
from app.services.event_bus import global_event_bus
from app.tools.base import ToolExecutionContext
from app.tools.registry import ToolRegistry, create_default_tool_registry

logger = logging.getLogger(__name__)


class WorkflowContext:
    """Dependency container passed to nodes during graph execution."""

    def __init__(
        self,
        llm_client: BaseLLMClient,
        tool_registry: Optional[ToolRegistry] = None,
        repository: Optional[Any] = None,
        settings: Optional[Any] = None,
        knowledge_service: Optional[KnowledgeService] = None,
        allow_ephemeral_knowledge: bool = True,
    ):
        self.llm_client = llm_client
        self.tool_registry = tool_registry or create_default_tool_registry()
        self.repository = repository
        self.settings = settings or get_settings()
        self.knowledge_service = knowledge_service
        self.allow_ephemeral_knowledge = allow_ephemeral_knowledge


def _serialize_knowledge_metadata(
    analysis: RepositoryKnowledgeAnalysis,
) -> Dict[str, Any]:
    """Convert RepositoryKnowledgeAnalysis metadata into a JSON-serializable dict."""
    meta = analysis.metadata
    return {
        "enabled": meta.enabled,
        "reused_snapshot": meta.reused_snapshot,
        "reuse_reason": meta.reuse_reason,
        "snapshot_id": meta.snapshot_id,
        "persisted": meta.persisted,
        "repo_id": meta.repo_id,
        "commit_sha": meta.commit_sha,
        "content_fingerprint": meta.content_fingerprint,
        "graph_digest_version": meta.graph_digest_version,
        "graph_sha256": meta.graph_sha256,
        "verified_at": meta.verified_at.isoformat() if meta.verified_at is not None else None,
        "okf_dir": str(meta.okf_dir) if meta.okf_dir is not None else None,
        "okf_mode_executed": meta.okf_mode_executed,
        "okf_fallback_reason": meta.okf_fallback_reason,
        "total_files": meta.total_files,
        "total_modules": meta.total_modules,
        "total_symbols": meta.total_symbols,
        "framework_names": list(meta.framework_names),
        "warnings": list(meta.warnings),
        "fallback_used": analysis.fallback_used,
        "error": analysis.error,
        "cleanup_error": None,
    }


async def _legacy_repository_analysis(
    state: GraphState,
    context: WorkflowContext,
    tool_context: ToolExecutionContext,
    *,
    fallback_error: Optional[str] = None,
    cleanup_error: Optional[str] = None,
    knowledge_enabled: bool = True,
    reuse_reason: Optional[str] = None,
    fallback_used: Optional[bool] = None,
) -> GraphState:
    """Fallback repository discovery using list_files and heuristic framework detection."""
    list_res = await context.tool_registry.dispatch(
        "list_files",
        {"directory": ".", "recursive": True},
        tool_context,
    )
    file_list = list_res.output.splitlines() if list_res.success and list_res.output else []

    detected_framework = "Python"
    test_command = "pytest -v"
    if any(f.endswith(".py") for f in file_list):
        detected_framework = "Python"
        test_command = "pytest -v"
    elif any(f.endswith("package.json") for f in file_list):
        detected_framework = "Node.js"
        test_command = "npm test"
    elif any(f.endswith("Cargo.toml") for f in file_list):
        detected_framework = "Rust"
        test_command = "cargo test"

    summary = (
        f"Repository contains {len(file_list)} files.\n"
        f"Detected Framework: {detected_framework}\n"
        f"Detected Test Command: {test_command}\n"
        f"Key files:\n" + "\n".join(f"  - {f}" for f in file_list[:15])
    )

    resolved_reason = reuse_reason or (
        "legacy_fallback" if fallback_error is not None else "disabled"
    )
    resolved_fallback_used = (
        fallback_used if fallback_used is not None else (fallback_error is not None)
    )
    warnings: List[str] = []
    if fallback_error:
        warnings.append(fallback_error)
    if cleanup_error:
        warnings.append(f"Cleanup error: {cleanup_error}")

    return {
        **state,
        "current_phase": WorkflowPhase.REPOSITORY_ANALYSIS.value,
        "file_list": file_list,
        "detected_framework": detected_framework,
        "detected_test_command": test_command,
        "repo_summary": summary,
        "architectural_context": "",
        "knowledge_snapshot_id": None,
        "knowledge_content_fingerprint": None,
        "knowledge_okf_dir": None,
        "knowledge_metadata": {
            "enabled": knowledge_enabled,
            "reused_snapshot": False,
            "reuse_reason": resolved_reason,
            "snapshot_id": None,
            "persisted": False,
            "repo_id": None,
            "commit_sha": None,
            "content_fingerprint": None,
            "graph_digest_version": None,
            "graph_sha256": None,
            "verified_at": None,
            "okf_dir": None,
            "okf_mode_executed": None,
            "okf_fallback_reason": None,
            "total_files": len(file_list),
            "total_modules": 0,
            "total_symbols": 0,
            "framework_names": [],
            "warnings": warnings,
            "fallback_used": resolved_fallback_used,
            "error": fallback_error,
            "cleanup_error": cleanup_error,
        },
    }


# --- Node 1: Repository Analysis ---
async def repository_analysis_node(state: GraphState, context: WorkflowContext) -> GraphState:
    """Analyze repo structure via KnowledgeService with deterministic legacy fallback."""
    task_id = state["task_id"]
    logger.info(f"[{task_id}] Running Repository Analysis Node")
    workspace_path = Path(state["workspace_path"])
    git_manager = GitWorkspaceManager(task_id=task_id, workspace_path=workspace_path)
    sandbox = get_sandbox(workspace_path=workspace_path)

    tool_context = ToolExecutionContext(
        task_id=task_id,
        workspace_path=workspace_path,
        git_manager=git_manager,
        sandbox=sandbox,
        settings=context.settings,
        repository=context.repository,
    )

    await global_event_bus.publish(
        task_id,
        TaskEvent(
            task_id=task_id,
            event_type="repository_analysis",
            phase=WorkflowPhase.REPOSITORY_ANALYSIS,
            message="Analyzing repository files and test configurations...",
        ),
    )

    knowledge_enabled = bool(getattr(context.settings, "knowledge_enabled", True))
    ks = context.knowledge_service
    owns_local_ks = False
    if ks is None:
        if not context.allow_ephemeral_knowledge:
            logger.info(
                f"[{task_id}] Ephemeral KnowledgeService creation disallowed; using lightweight legacy discovery."
            )
            return await _legacy_repository_analysis(
                state,
                context,
                tool_context,
                knowledge_enabled=knowledge_enabled,
                reuse_reason="ephemeral_disallowed" if knowledge_enabled else "disabled",
                fallback_used=knowledge_enabled,
            )
        ks = KnowledgeService(settings=context.settings)
        owns_local_ks = True

    analysis: Optional[RepositoryKnowledgeAnalysis] = None
    analysis_error: Optional[Exception] = None
    outer_exc: Optional[BaseException] = None
    cleanup_error: Optional[BaseException] = None

    try:
        analysis = await ks.analyze_repository(
            workspace_path,
            task_id=task_id,
            expected_snapshot_id=state.get("knowledge_snapshot_id"),
        )
    except Exception as exc:
        analysis_error = exc
        outer_exc = exc
        logger.warning(
            f"[{task_id}] KnowledgeService analysis failed; falling back to legacy repository analysis: {exc}",
            exc_info=True,
        )
    except BaseException as base_exc:
        outer_exc = base_exc
        raise
    finally:
        if owns_local_ks and ks is not None:
            try:
                await ks.close()
            except BaseException as close_exc:
                cleanup_error = close_exc
                logger.error(
                    f"[{task_id}] Failed closing temporary KnowledgeService; resources may remain open: {close_exc}",
                    exc_info=True,
                )
                if outer_exc is None:
                    raise
                try:
                    outer_exc.add_note(
                        f"Temporary KnowledgeService cleanup also failed: {close_exc!r}"
                    )
                except Exception:
                    pass

    if analysis_error is not None:
        return await _legacy_repository_analysis(
            state,
            context,
            tool_context,
            fallback_error=str(analysis_error),
            cleanup_error=str(cleanup_error) if cleanup_error is not None else None,
            knowledge_enabled=knowledge_enabled,
            reuse_reason="legacy_fallback",
            fallback_used=True,
        )

    assert analysis is not None
    meta = analysis.metadata
    okf_dir_str = str(meta.okf_dir) if meta.okf_dir is not None else None

    return {
        **state,
        "current_phase": WorkflowPhase.REPOSITORY_ANALYSIS.value,
        "file_list": list(analysis.file_list),
        "detected_framework": analysis.detected_framework,
        "detected_test_command": analysis.detected_test_command,
        "repo_summary": analysis.repo_summary,
        "architectural_context": analysis.architectural_context,
        "knowledge_snapshot_id": meta.snapshot_id,
        "knowledge_content_fingerprint": meta.content_fingerprint,
        "knowledge_okf_dir": okf_dir_str,
        "knowledge_metadata": _serialize_knowledge_metadata(analysis),
    }


# --- Node 2: Implementation Planning ---
async def planning_node(state: GraphState, context: WorkflowContext) -> GraphState:
    """Generate structured implementation plan."""
    task_id = state["task_id"]
    logger.info(f"[{task_id}] Running Planning Node")

    if state.get("plan"):
        logger.info(f"[{task_id}] Reusing existing plan from state.")
        return {
            **state,
            "current_phase": WorkflowPhase.PLANNING.value,
        }

    await global_event_bus.publish(
        task_id,
        TaskEvent(
            task_id=task_id,
            event_type="planning",
            phase=WorkflowPhase.PLANNING,
            message="Generating implementation plan...",
        ),
    )

    raw_arch_ctx = state.get("architectural_context")
    arch_ctx = raw_arch_ctx.strip() if isinstance(raw_arch_ctx, str) else ""
    if arch_ctx:
        raw_budget = getattr(context.settings, "knowledge_context_max_chars", 8000)
        try:
            budget = int(raw_budget)
        except (TypeError, ValueError):
            budget = 8000
        if budget <= 0:
            arch_ctx = ""
        elif len(arch_ctx) > budget:
            suffix = "\n...[truncated]"
            if budget > len(suffix):
                arch_ctx = arch_ctx[: budget - len(suffix)] + suffix
            else:
                arch_ctx = arch_ctx[:budget]

    arch_section = f"ARCHITECTURAL CONTEXT:\n{arch_ctx}\n\n" if arch_ctx else ""

    prompt = (
        f"USER INSTRUCTION:\n{state['user_instruction']}\n\n"
        f"REPOSITORY CONTEXT:\n{state.get('repo_summary', '')}\n\n"
        f"{arch_section}"
        f"AVAILABLE FILES:\n" + "\n".join(state.get("file_list", [])[:30])
    )

    plan_output: PlanGenerationOutput = await context.llm_client.generate_structured(
        prompt=prompt,
        response_schema=PlanGenerationOutput,
        system_instruction=PLANNER_SYSTEM_PROMPT,
    )

    agent_plan = AgentPlan(
        objective=plan_output.objective,
        architecture_overview=plan_output.architecture_overview,
        steps=plan_output.steps,
    )

    await global_event_bus.publish(
        task_id,
        TaskEvent(
            task_id=task_id,
            event_type="planning_completed",
            phase=WorkflowPhase.PLANNING,
            message=f"Plan generated: {agent_plan.objective}",
            data={"objective": agent_plan.objective, "steps_count": len(agent_plan.steps)},
        ),
    )

    return {
        **state,
        "current_phase": WorkflowPhase.PLANNING.value,
        "plan": agent_plan.model_dump(),
    }


# --- Node 3: Coding (Agentic Multi-Turn Tool Execution Loop) ---
async def coding_node(state: GraphState, context: WorkflowContext) -> GraphState:
    """Apply file creations, modifications, and shell operations via iterative agentic tool loop."""
    task_id = state["task_id"]
    retry_num = state.get("retry_count", 0)
    logger.info(f"[{task_id}] Running Coding Node (Attempt #{retry_num + 1})")
    workspace_path = Path(state["workspace_path"])
    git_manager = GitWorkspaceManager(task_id=task_id, workspace_path=workspace_path)
    sandbox = get_sandbox(workspace_path=workspace_path)

    tool_context = ToolExecutionContext(
        task_id=task_id,
        workspace_path=workspace_path,
        git_manager=git_manager,
        sandbox=sandbox,
        settings=context.settings,
        repository=context.repository,
    )

    await global_event_bus.publish(
        task_id,
        TaskEvent(
            task_id=task_id,
            event_type="coding",
            phase=WorkflowPhase.CODING,
            message=f"Agent starting coding phase (Attempt #{retry_num + 1})...",
        ),
    )

    plan_data = state.get("plan", {})
    debug_guidance = state.get("debug_guidance")

    coder_prompt = (
        f"USER INSTRUCTION:\n{state['user_instruction']}\n\n"
        f"IMPLEMENTATION PLAN:\n{plan_data}\n\n"
    )
    if debug_guidance:
        coder_prompt += f"DEBUGGER GUIDANCE & REQUIRED FIX:\n{debug_guidance}\n\n"

    tool_defs = context.tool_registry.get_tool_definitions()
    tool_history = list(state.get("tool_history", []))
    modified_files: Set[str] = set(state.get("modified_files", []))
    pending_approval: Optional[Dict[str, Any]] = None

    current_turn_messages: List[LLMMessage] = [LLMMessage(role="user", content=coder_prompt)]
    last_interaction_id: Optional[str] = None
    max_tool_rounds = 10

    for round_idx in range(max_tool_rounds):
        logger.info(f"[{task_id}] Coding round {round_idx + 1}/{max_tool_rounds}")
        response = await context.llm_client.generate(
            messages=current_turn_messages,
            system_instruction=CODER_SYSTEM_PROMPT if not last_interaction_id else None,
            tools=tool_defs,
            previous_interaction_id=last_interaction_id,
        )

        last_interaction_id = response.interaction_id

        if not response.has_tool_calls:
            logger.info(f"[{task_id}] Model finished coding turn without additional tool calls.")
            break

        round_tool_messages: List[LLMMessage] = []

        # Execute each requested tool call through ToolRegistry (which performs safety checks & DB auditing)
        for tool_call in response.tool_calls:
            logger.info(f"[{task_id}] Executing tool '{tool_call.name}' with args {tool_call.arguments}")

            tool_res = await context.tool_registry.dispatch(
                tool_name=tool_call.name,
                arguments=tool_call.arguments,
                context=tool_context,
            )

            tool_history.append(tool_res.model_dump())

            await global_event_bus.publish(
                task_id,
                TaskEvent(
                    task_id=task_id,
                    event_type="tool_execution",
                    phase=WorkflowPhase.CODING,
                    message=f"Executed {tool_call.name} (success={tool_res.success})",
                    data={
                        "tool_name": tool_call.name,
                        "success": tool_res.success,
                        "requires_approval": tool_res.requires_approval,
                        "execution_time_ms": tool_res.execution_time_ms,
                    },
                ),
            )

            # Check if intercepted by safety gate
            if tool_res.requires_approval:
                logger.warning(f"[{task_id}] Action '{tool_call.name}' paused for human approval.")
                pending_approval = {
                    "approval_id": f"appr_{task_id}_{tool_call.name}",
                    "action_type": "tool_execution",
                    "tool_name": tool_call.name,
                    "action_payload": tool_call.arguments,
                    "payload": tool_call.arguments,
                    "reason": f"Action '{tool_call.name}' requires human approval before execution.",
                    "status": "pending",
                }
                await global_event_bus.publish(
                    task_id,
                    TaskEvent(
                        task_id=task_id,
                        event_type="approval_required",
                        phase=WorkflowPhase.CODING,
                        message=f"Human approval required for action: {tool_call.name}",
                        data=pending_approval,
                    ),
                )
                break

            # Track modified files
            if tool_call.name in ("create_file", "modify_file", "delete_file"):
                target_f = tool_call.arguments.get("file_path")
                if target_f:
                    modified_files.add(target_f)

            # Send function output or error back to the model
            if tool_res.success:
                result_str = tool_res.output if tool_res.output else "Tool executed successfully."
            else:
                result_str = f"Error executing {tool_call.name}: {tool_res.error}"

            round_tool_messages.append(
                LLMMessage(
                    role="tool",
                    content=result_str,
                    name=tool_call.name,
                    tool_call_id=tool_call.id,
                )
            )

        if pending_approval:
            break

        current_turn_messages = round_tool_messages

    # Inspect git status for all modified and untracked files
    try:
        status = git_manager.get_status()
        for f in status.get("modified", []) + status.get("untracked", []):
            modified_files.add(f)
    except Exception as e:
        logger.debug(f"Git status inspection note: {e}")

    return {
        **state,
        "current_phase": WorkflowPhase.CODING.value,
        "tool_history": tool_history,
        "modified_files": sorted(list(modified_files)),
        "pending_approval": pending_approval,
    }


# --- Node 4: Testing ---
async def testing_node(state: GraphState, context: WorkflowContext) -> GraphState:
    """Execute tests inside the sandbox and evaluate results."""
    task_id = state["task_id"]
    logger.info(f"[{task_id}] Running Testing Node")
    workspace_path = Path(state["workspace_path"])
    git_manager = GitWorkspaceManager(task_id=task_id, workspace_path=workspace_path)
    sandbox = get_sandbox(workspace_path=workspace_path)

    tool_context = ToolExecutionContext(
        task_id=task_id,
        workspace_path=workspace_path,
        git_manager=git_manager,
        sandbox=sandbox,
        settings=context.settings,
        repository=context.repository,
    )

    test_cmd = state.get("detected_test_command") or "pytest -v"

    await global_event_bus.publish(
        task_id,
        TaskEvent(
            task_id=task_id,
            event_type="testing",
            phase=WorkflowPhase.TESTING,
            message=f"Running tests in sandbox: '{test_cmd}'...",
        ),
    )

    test_res = await context.tool_registry.dispatch(
        "run_tests",
        {"test_command": test_cmd},
        tool_context,
    )

    test_passed = test_res.success
    test_results = list(state.get("test_results", []))
    test_results.append({
        "command": test_cmd,
        "is_success": test_passed,
        "passed": test_passed,
        "output": test_res.output or test_res.error or "",
        "stdout": test_res.output or "",
        "stderr": test_res.error or "",
        "exit_code": test_res.exit_code,
        "metadata": test_res.metadata,
    })

    await global_event_bus.publish(
        task_id,
        TaskEvent(
            task_id=task_id,
            event_type="testing_completed",
            phase=WorkflowPhase.TESTING,
            message=f"Tests completed: {'PASSED' if test_passed else 'FAILED'}",
            data={"passed": test_passed, "exit_code": test_res.exit_code},
        ),
    )

    return {
        **state,
        "current_phase": WorkflowPhase.TESTING.value,
        "latest_test_passed": test_passed,
        "test_results": test_results,
    }


# --- Node 5: Debugging ---
async def debugging_node(state: GraphState, context: WorkflowContext) -> GraphState:
    """Diagnose test failures and generate targeted corrective fix instructions."""
    task_id = state["task_id"]
    retry_count = state.get("retry_count", 0) + 1
    logger.info(f"[{task_id}] Running Debugging Node (Starting attempt #{retry_count})")

    await global_event_bus.publish(
        task_id,
        TaskEvent(
            task_id=task_id,
            event_type="debugging",
            phase=WorkflowPhase.DEBUGGING,
            message=f"Diagnosing test failure (Attempt #{retry_count})...",
        ),
    )

    latest_test = state["test_results"][-1] if state.get("test_results") else {}
    test_output = latest_test.get("output", "No test output available.")

    prompt = (
        f"TEST FAILURE OUTPUT:\n{test_output}\n\n"
        f"RECENT MODIFICATIONS:\n{state.get('modified_files', [])}\n\n"
        f"USER GOAL:\n{state['user_instruction']}"
    )

    debug_output: DebugAnalysisOutput = await context.llm_client.generate_structured(
        prompt=prompt,
        response_schema=DebugAnalysisOutput,
        system_instruction=DEBUGGER_SYSTEM_PROMPT,
    )

    guidance = (
        f"ROOT CAUSE: {debug_output.root_cause}\n"
        f"PROPOSED FIX: {debug_output.proposed_fix}\n"
        f"TARGET FILES: {', '.join(debug_output.files_to_modify)}"
    )

    await global_event_bus.publish(
        task_id,
        TaskEvent(
            task_id=task_id,
            event_type="debugging_completed",
            phase=WorkflowPhase.DEBUGGING,
            message=f"Root cause diagnosed: {debug_output.root_cause}",
            data={
                "root_cause": debug_output.root_cause,
                "proposed_fix": debug_output.proposed_fix,
                "files_to_modify": debug_output.files_to_modify,
            },
        ),
    )

    return {
        **state,
        "current_phase": WorkflowPhase.DEBUGGING.value,
        "retry_count": retry_count,
        "debug_guidance": guidance,
    }


# --- Node 6: Review ---
async def review_node(state: GraphState, context: WorkflowContext) -> GraphState:
    """Audit diff, formulate summary, and craft commit message."""
    task_id = state["task_id"]
    logger.info(f"[{task_id}] Running Review Node")
    workspace_path = Path(state["workspace_path"])
    git_manager = GitWorkspaceManager(task_id=task_id, workspace_path=workspace_path)

    await global_event_bus.publish(
        task_id,
        TaskEvent(
            task_id=task_id,
            event_type="review",
            phase=WorkflowPhase.REVIEW,
            message="Reviewing code changes and formulating git commit...",
        ),
    )

    diff_text = git_manager.get_diff(against_branch=state.get("base_branch", "main"))

    prompt = (
        f"USER INSTRUCTION:\n{state['user_instruction']}\n\n"
        f"MODIFIED FILES:\n{state.get('modified_files', [])}\n\n"
        f"GIT DIFF:\n{diff_text or '(No diff)'}"
    )

    review_output: ReviewSummaryOutput = await context.llm_client.generate_structured(
        prompt=prompt,
        response_schema=ReviewSummaryOutput,
        system_instruction=REVIEWER_SYSTEM_PROMPT,
    )

    await global_event_bus.publish(
        task_id,
        TaskEvent(
            task_id=task_id,
            event_type="review_completed",
            phase=WorkflowPhase.REVIEW,
            message=f"Review completed: {review_output.commit_message}",
        ),
    )

    return {
        **state,
        "current_phase": WorkflowPhase.REVIEW.value,
        "review_summary": review_output.summary,
        "commit_message": review_output.commit_message,
    }


# --- Node 7: Commit ---
async def commit_node(state: GraphState, context: WorkflowContext) -> GraphState:
    """Create local git commit."""
    task_id = state["task_id"]
    logger.info(f"[{task_id}] Running Commit Node")
    workspace_path = Path(state["workspace_path"])
    git_manager = GitWorkspaceManager(task_id=task_id, workspace_path=workspace_path)

    await global_event_bus.publish(
        task_id,
        TaskEvent(
            task_id=task_id,
            event_type="commit",
            phase=WorkflowPhase.COMMIT,
            message="Committing verified changes...",
        ),
    )

    commit_msg = state.get("commit_message") or f"feat: {state['user_instruction']}"
    commit_sha = git_manager.commit(message=commit_msg)

    await global_event_bus.publish(
        task_id,
        TaskEvent(
            task_id=task_id,
            event_type="commit_completed",
            phase=WorkflowPhase.COMMIT,
            message=f"Committed changes with SHA: {commit_sha[:7] if commit_sha else 'N/A'}",
            data={"commit_sha": commit_sha},
        ),
    )

    return {
        **state,
        "current_phase": WorkflowPhase.COMMIT.value,
        "commit_sha": commit_sha,
    }


# --- Node 8: Pull Request ---
async def pull_request_node(state: GraphState, context: WorkflowContext) -> GraphState:
    """Push committed working branch and generate GitHub Pull Request."""
    task_id = state["task_id"]
    logger.info(f"[{task_id}] Running Pull Request Node")
    from app.github.client import GitHubManager

    gh = GitHubManager(token=context.settings.github_token)
    repo_url = state.get("repository_url", "")
    commit_sha = state.get("commit_sha", "")
    review_summary = state.get("review_summary", "")
    working_branch = state.get("working_branch") or f"agent-fix/{task_id}"
    base_branch = state.get("base_branch", "main")

    workspace_path = Path(state["workspace_path"])
    git_manager = GitWorkspaceManager(task_id=task_id, workspace_path=workspace_path)

    is_github_repo = repo_url.startswith("http://") or repo_url.startswith("https://") or repo_url.startswith("git@")
    is_dry_run = not bool(context.settings.github_token) or not is_github_repo
    if not is_dry_run:
        logger.info(f"[{task_id}] Pushing working branch '{working_branch}' to remote origin...")
        try:
            git_manager.push(branch_name=working_branch, token=context.settings.github_token)
        except Exception as push_err:
            logger.error(f"[{task_id}] Failed to push branch '{working_branch}' to remote origin: {push_err}")
            raise

    pr_title = state.get("commit_message") or f"feat: {state['user_instruction']}"
    pr_body = (
        f"## Autonomous Software Engineer Summary\n\n"
        f"**Task Description**: {state['user_instruction']}\n"
        f"**Commit SHA**: `{commit_sha[:7] if commit_sha else 'N/A'}`\n\n"
        f"### Changes\n{review_summary}\n\n"
        f"---\n*Generated autonomously by AI Software Engineer Agent.*"
    )

    pr_url = None
    try:
        pr_result = await gh.create_pull_request(
            repository_url=repo_url,
            title=pr_title,
            body=pr_body,
            head_branch=working_branch,
            base_branch=base_branch,
            dry_run=is_dry_run,
        )
        if not pr_result.get("is_dry_run"):
            pr_url = pr_result.get("html_url")
    except Exception as e:
        logger.warning(f"Pull Request creation failed or was skipped: {e}")
        pr_url = None

    if pr_url:
        await global_event_bus.publish(
            task_id,
            TaskEvent(
                task_id=task_id,
                event_type="pull_request_completed",
                phase=WorkflowPhase.PULL_REQUEST,
                message=f"Created Pull Request: {pr_url}",
                data={"pull_request_url": pr_url},
            ),
        )

    return {
        **state,
        "current_phase": WorkflowPhase.PULL_REQUEST.value,
        "pull_request_url": pr_url,
    }

