"""LangGraph Node Implementations with Agentic Tool Execution Loop & DB Auditing."""

import asyncio
import logging
import shlex
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Optional, Set, Tuple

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
from app.knowledge.service import (
    KnowledgeService,
    RepositoryKnowledgeAnalysis,
    _bound_context_text,
)
from app.llm.base import BaseLLMClient, LLMMessage, ToolCallRequest
from app.models.enums import TaskStatus, ToolCategory, WorkflowPhase
from app.models.state import AgentPlan, PlanStep
from app.models.task import TaskEvent
from app.repository.git_manager import GitWorkspaceManager
from app.sandbox.factory import get_sandbox
from app.services.event_bus import global_event_bus
from app.tools.base import CodingKnowledgeState, ToolExecutionContext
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
    knowledge_enabled: bool = False,
    reuse_reason: Optional[str] = None,
    fallback_used: Optional[bool] = None,
) -> GraphState:
    """Fallback repository discovery using list_files and heuristic framework detection."""
    list_res = await context.tool_registry.dispatch(
        "list_files",
        {"directory": ".", "recursive": True},
        tool_context,
        allowed_categories={ToolCategory.REPOSITORY},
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
        "knowledge_coding_refreshes_used": 0,
        "knowledge_enrichment_refreshes_used": 0,
        "knowledge_refresh_blocked": False,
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
    sandbox = await asyncio.to_thread(get_sandbox, workspace_path=workspace_path)
    try:
        return await _repository_analysis_node_inner(
            state=state,
            context=context,
            task_id=task_id,
            workspace_path=workspace_path,
            git_manager=git_manager,
            sandbox=sandbox,
        )
    finally:
        await _cleanup_sandbox_safely(sandbox, task_id=task_id)


async def _repository_analysis_node_inner(
    *,
    state: GraphState,
    context: WorkflowContext,
    task_id: str,
    workspace_path: Path,
    git_manager: GitWorkspaceManager,
    sandbox: Any,
) -> GraphState:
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

    knowledge_enabled = getattr(context.settings, "knowledge_enabled", False) is True
    if not knowledge_enabled:
        logger.info(
            f"[{task_id}] Knowledge disabled or unconfigured; using lightweight legacy repository discovery."
        )
        return await _legacy_repository_analysis(
            state,
            context,
            tool_context,
            knowledge_enabled=False,
            reuse_reason="disabled",
            fallback_used=False,
        )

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
        "knowledge_coding_refreshes_used": 0,
        "knowledge_enrichment_refreshes_used": 0,
        "knowledge_refresh_blocked": False,
        "knowledge_metadata": _serialize_knowledge_metadata(analysis),
    }


_READONLY_SHELL_COMMANDS: frozenset[str] = frozenset(
    {"ls", "cat", "head", "tail", "grep", "rg", "wc", "pwd", "which", "stat", "file"}
)
_READONLY_GIT_SUBCOMMANDS: frozenset[str] = frozenset(
    {"status", "diff", "log", "show", "rev-parse"}
)
_UNSAFE_FIND_FLAGS: frozenset[str] = frozenset(
    {"-delete", "-exec", "-execdir", "-ok", "-okdir", "-fprint", "-fprint0", "-fprintf", "-fls"}
)
_SHELL_META_SUBSTRINGS: Tuple[str, ...] = (">", "<", "|", ";", "&", "`", "$(", "\n", "\r", "\x00")
_TARGETED_ENRICHMENT_MAX_FILES = 5
_TARGETED_ENRICHMENT_MAX_CHARS = 2000


def _is_readonly_shell_command(command: Any) -> bool:
    """Return True only when command is unambiguously a single read-only inspection command."""
    if not isinstance(command, str) or not command.strip():
        return False
    if any(meta in command for meta in _SHELL_META_SUBSTRINGS):
        return False
    try:
        tokens = shlex.split(command)
    except ValueError:
        return False
    if not tokens:
        return False

    cmd = Path(tokens[0]).name.lower()
    args = tokens[1:]

    if cmd in _READONLY_SHELL_COMMANDS:
        return True
    if cmd == "find":
        return not any(tok.lower() in _UNSAFE_FIND_FLAGS for tok in args)
    if cmd == "git":
        if not args or args[0].lower() not in _READONLY_GIT_SUBCOMMANDS:
            return False
        for tok in args[1:]:
            if tok == "--output" or tok.startswith("--output=") or tok == "-o":
                return False
        return True
    return False


def _classify_tool_workspace_effect(
    tool_name: str,
    arguments: Any,
) -> Optional[Literal["mutated", "uncertain"]]:
    """Conservatively classify whether a tool call may have altered workspace files or Git HEAD."""
    if tool_name in ("create_file", "modify_file", "delete_file", "git_commit"):
        return "mutated"
    if tool_name == "run_tests":
        return "uncertain"
    if tool_name == "run_command":
        cmd = arguments.get("command", "") if isinstance(arguments, dict) else ""
        return None if _is_readonly_shell_command(cmd) else "uncertain"
    return None


def _resolve_active_snapshot_id(
    settings: Any,
    knowledge_service: Any,
    snapshot_id: Any,
) -> Optional[str]:
    """Return stripped snapshot ID iff knowledge is explicitly true, service exists, and ID is valid."""
    if getattr(settings, "knowledge_enabled", False) is not True:
        return None
    if knowledge_service is None:
        return None
    if not isinstance(snapshot_id, str) or not snapshot_id.strip():
        return None
    return snapshot_id.strip()


def _select_enrichment_target_files(
    modified_files: Any,
    *,
    max_files: int = _TARGETED_ENRICHMENT_MAX_FILES,
) -> List[str]:
    """Deterministically deduplicate and prioritize up to max_files targets (Python files first)."""
    if not isinstance(modified_files, (list, tuple)):
        return []
    py_targets: List[str] = []
    other_targets: List[str] = []
    seen: Set[str] = set()
    for raw in modified_files:
        if not isinstance(raw, str):
            continue
        cleaned = raw.strip()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        if cleaned.endswith((".py", ".pyi")):
            py_targets.append(cleaned)
        else:
            other_targets.append(cleaned)
    return (py_targets + other_targets)[:max_files]


async def _gather_targeted_enrichment(
    state: GraphState,
    context: WorkflowContext,
    *,
    node_label: str,
) -> Tuple[str, Dict[str, Any]]:
    """Collect bounded targeted knowledge context for debugging/review nodes with budget tracking."""
    task_id = state["task_id"]
    snap_id = _resolve_active_snapshot_id(
        context.settings,
        context.knowledge_service,
        state.get("knowledge_snapshot_id"),
    )
    if snap_id is None:
        return "", {}

    targets = _select_enrichment_target_files(
        state.get("modified_files", []),
        max_files=_TARGETED_ENRICHMENT_MAX_FILES,
    )
    if not targets:
        return "", {}

    used = max(0, int(state.get("knowledge_enrichment_refreshes_used") or 0))
    raw_budget = getattr(context.settings, "knowledge_max_enrichment_refreshes", 2)
    try:
        max_budget = max(0, int(raw_budget))
    except (TypeError, ValueError):
        max_budget = 2
    refresh_setting = bool(getattr(context.settings, "knowledge_refresh_on_stale", True))
    allow_refresh = refresh_setting and used < max_budget

    assert context.knowledge_service is not None
    try:
        result = await context.knowledge_service.build_targeted_retrieval_context(
            Path(state["workspace_path"]),
            snap_id,
            targets,
            max_chars=_TARGETED_ENRICHMENT_MAX_CHARS,
            task_id=task_id,
            refresh_on_stale=allow_refresh,
        )
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.warning(
            "[%s] Targeted knowledge retrieval failed in %s; continuing without enrichment: %s",
            task_id,
            node_label,
            exc,
            exc_info=True,
        )
        return "", {}

    consumed = max(0, int(getattr(result, "refreshes_consumed", 0) or 0))
    updates: Dict[str, Any] = {
        "knowledge_enrichment_refreshes_used": used + consumed,
    }
    res_snapshot_id = getattr(result, "snapshot_id", None)
    res_fingerprint = getattr(result, "content_fingerprint", None)
    if isinstance(res_snapshot_id, str) and res_snapshot_id.strip():
        updates["knowledge_snapshot_id"] = res_snapshot_id.strip()
        if isinstance(res_fingerprint, str) and res_fingerprint.strip():
            updates["knowledge_content_fingerprint"] = res_fingerprint.strip()

    if getattr(result, "error", None) or getattr(result, "freshness", None) == "stale_exhausted":
        logger.info(
            "[%s] Targeted knowledge enrichment note in %s (freshness=%s): %s",
            task_id,
            node_label,
            getattr(result, "freshness", None),
            getattr(result, "error", None) or "stale_exhausted",
        )

    raw_ctx = getattr(result, "context", "")
    ctx_text = raw_ctx.strip() if isinstance(raw_ctx, str) else ""
    if not ctx_text:
        return "", updates
    if len(ctx_text) > _TARGETED_ENRICHMENT_MAX_CHARS:
        ctx_text = _bound_context_text([ctx_text], _TARGETED_ENRICHMENT_MAX_CHARS)

    return f"KNOWLEDGE IMPACT CONTEXT:\n{ctx_text}\n\n", updates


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


async def _execute_tool_calls_batch(
    tool_calls: List[ToolCallRequest],
    *,
    task_id: str,
    context: WorkflowContext,
    tool_context: ToolExecutionContext,
    tool_history: List[Dict[str, Any]],
    modified_files: Set[str],
    kstate: Optional[CodingKnowledgeState],
    round_tool_messages: List[LLMMessage],
    allowed_categories: Optional[Iterable[ToolCategory]] = None,
) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
    """Execute a batch of tool calls in order, pausing on first approval gate and returning remaining calls."""
    for idx, tool_call in enumerate(tool_calls):
        logger.info(f"[{task_id}] Executing tool '{tool_call.name}' with args {tool_call.arguments}")

        tool_res = await context.tool_registry.dispatch(
            tool_name=tool_call.name,
            arguments=tool_call.arguments,
            context=tool_context,
            allowed_categories=allowed_categories,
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

        if tool_res.requires_approval:
            logger.warning(f"[{task_id}] Action '{tool_call.name}' paused for human approval.")
            resolved_approval_id = (
                (tool_res.metadata or {}).get("approval_id")
                or f"appr_{task_id}_{tool_call.name}"
            )
            pending_approval: Dict[str, Any] = {
                "approval_id": resolved_approval_id,
                "action_type": "tool_execution",
                "tool_name": tool_call.name,
                "tool_call_id": tool_call.id,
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
            remaining = [
                {"id": tc.id, "name": tc.name, "arguments": dict(tc.arguments)}
                for tc in tool_calls[idx + 1 :]
            ]
            return pending_approval, remaining

        if tool_call.name in ("create_file", "modify_file", "delete_file"):
            target_f = tool_call.arguments.get("file_path")
            if target_f:
                modified_files.add(target_f)

        if kstate is not None:
            effect = _classify_tool_workspace_effect(tool_call.name, tool_call.arguments)
            if effect is not None:
                kstate.workspace_hint = effect
                if tool_res.success:
                    kstate.refresh_blocked = False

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

    return None, []


async def _cleanup_sandbox_safely(sandbox: Any, *, task_id: str) -> None:
    """Clean up sandbox resources without masking the primary node exception or CancelledError."""
    if sandbox is None:
        return
    try:
        await sandbox.cleanup()
    except asyncio.CancelledError:
        # Preserve caller cancellation while allowing any shielded cleanup task to finish.
        raise
    except Exception as exc:
        logger.warning(f"[{task_id}] Sandbox cleanup failed: {exc}", exc_info=True)


# --- Node 3: Coding (Agentic Multi-Turn Tool Execution Loop) ---
async def coding_node(state: GraphState, context: WorkflowContext) -> GraphState:
    """Apply file creations, modifications, and shell operations via iterative agentic tool loop."""
    task_id = state["task_id"]
    retry_num = state.get("retry_count", 0)
    logger.info(f"[{task_id}] Running Coding Node (Attempt #{retry_num + 1})")
    workspace_path = Path(state["workspace_path"])
    git_manager = GitWorkspaceManager(task_id=task_id, workspace_path=workspace_path)
    sandbox = await asyncio.to_thread(get_sandbox, workspace_path=workspace_path)
    try:
        return await _coding_node_inner(
            state=state,
            context=context,
            task_id=task_id,
            retry_num=retry_num,
            workspace_path=workspace_path,
            git_manager=git_manager,
            sandbox=sandbox,
        )
    finally:
        await _cleanup_sandbox_safely(sandbox, task_id=task_id)


async def _coding_node_inner(
    *,
    state: GraphState,
    context: WorkflowContext,
    task_id: str,
    retry_num: int,
    workspace_path: Path,
    git_manager: GitWorkspaceManager,
    sandbox: Any,
) -> GraphState:

    resumed_snapshot_id = state.get("knowledge_snapshot_id")
    resumed_fingerprint = state.get("knowledge_content_fingerprint")
    knowledge_enabled = getattr(context.settings, "knowledge_enabled", False) is True

    # On approval resumption, verify knowledge snapshot freshness without rerunning planning or resetting budgets.
    if state.get("is_resumption") and knowledge_enabled and context.knowledge_service is not None:
        try:
            analysis = await context.knowledge_service.analyze_repository(
                workspace_path,
                task_id=task_id,
                expected_snapshot_id=resumed_snapshot_id,
            )
            resumed_snapshot_id = analysis.metadata.snapshot_id
            resumed_fingerprint = analysis.metadata.content_fingerprint
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                f"[{task_id}] Knowledge freshness verification on resume failed; "
                f"continuing with existing snapshot '{resumed_snapshot_id}': {exc}",
                exc_info=True,
            )

    active_snap_id = _resolve_active_snapshot_id(
        context.settings,
        context.knowledge_service,
        resumed_snapshot_id,
    )
    kstate: Optional[CodingKnowledgeState] = None
    if active_snap_id is not None:
        raw_max = getattr(context.settings, "knowledge_max_coding_refreshes", 3)
        try:
            max_coding_refreshes = max(0, int(raw_max))
        except (TypeError, ValueError):
            max_coding_refreshes = 3
        kstate = CodingKnowledgeState(
            snapshot_id=active_snap_id,
            content_fingerprint=(
                resumed_fingerprint.strip()
                if isinstance(resumed_fingerprint, str) and resumed_fingerprint.strip()
                else None
            ),
            workspace_hint="clean",
            coding_refreshes_used=max(0, int(state.get("knowledge_coding_refreshes_used") or 0)),
            max_coding_refreshes=max_coding_refreshes,
            refresh_blocked=bool(state.get("knowledge_refresh_blocked", False)),
        )

    tool_context = ToolExecutionContext(
        task_id=task_id,
        workspace_path=workspace_path,
        git_manager=git_manager,
        sandbox=sandbox,
        settings=context.settings,
        repository=context.repository,
        knowledge_service=context.knowledge_service if active_snap_id is not None else None,
        knowledge_snapshot_id=active_snap_id,
        knowledge_state=kstate,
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

    if active_snap_id is not None:
        allowed_categories: Set[ToolCategory] = set(ToolCategory)
        tool_defs = context.tool_registry.get_tool_definitions(
            include_categories=list(ToolCategory)
        )
    else:
        allowed_categories = {cat for cat in ToolCategory if cat != ToolCategory.KNOWLEDGE}
        tool_defs = context.tool_registry.get_tool_definitions()
    tool_history = list(state.get("tool_history", []))
    modified_files: Set[str] = set(state.get("modified_files", []))
    pending_approval: Optional[Dict[str, Any]] = None

    last_interaction_id: Optional[str] = state.get("coding_last_interaction_id")
    pending_messages_raw = list(state.get("coding_pending_messages") or [])
    resumed_tool_messages: List[LLMMessage] = [
        LLMMessage.model_validate(m) for m in pending_messages_raw
    ]
    unprocessed_raw = list(state.get("coding_unprocessed_tool_calls") or [])
    unprocessed_calls: List[ToolCallRequest] = [
        ToolCallRequest.model_validate(tc) for tc in unprocessed_raw
    ]
    round_offset = max(0, int(state.get("coding_round_offset") or 0))
    max_tool_rounds = 10

    saved_pending_messages: List[Dict[str, Any]] = []
    saved_unprocessed_calls: List[Dict[str, Any]] = []
    saved_round_offset = round_offset

    if unprocessed_calls:
        pending_approval, saved_unprocessed_calls = await _execute_tool_calls_batch(
            unprocessed_calls,
            task_id=task_id,
            context=context,
            tool_context=tool_context,
            tool_history=tool_history,
            modified_files=modified_files,
            kstate=kstate,
            round_tool_messages=resumed_tool_messages,
            allowed_categories=allowed_categories,
        )
        if pending_approval:
            saved_pending_messages = [m.model_dump() for m in resumed_tool_messages]

    if not pending_approval:
        if last_interaction_id and resumed_tool_messages:
            current_turn_messages: List[LLMMessage] = resumed_tool_messages
        else:
            if resumed_tool_messages:
                resumed_summary = "\n".join(
                    f"- {m.name or 'tool'} ({m.tool_call_id or 'resumed'}): {m.content}"
                    for m in resumed_tool_messages
                )
                coder_prompt += f"PREVIOUS TOOL RESULTS:\n{resumed_summary}\n\n"
            current_turn_messages = [LLMMessage(role="user", content=coder_prompt)]

        for round_idx in range(round_offset, max_tool_rounds):
            logger.info(f"[{task_id}] Coding round {round_idx + 1}/{max_tool_rounds}")
            response = await context.llm_client.generate(
                messages=current_turn_messages,
                system_instruction=CODER_SYSTEM_PROMPT if not last_interaction_id else None,
                tools=tool_defs,
                previous_interaction_id=last_interaction_id,
            )

            if response.interaction_id is not None:
                last_interaction_id = response.interaction_id

            if not response.has_tool_calls:
                logger.info(f"[{task_id}] Model finished coding turn without additional tool calls.")
                break

            round_tool_messages: List[LLMMessage] = []
            pending_approval, saved_unprocessed_calls = await _execute_tool_calls_batch(
                response.tool_calls,
                task_id=task_id,
                context=context,
                tool_context=tool_context,
                tool_history=tool_history,
                modified_files=modified_files,
                kstate=kstate,
                round_tool_messages=round_tool_messages,
                allowed_categories=allowed_categories,
            )

            if pending_approval:
                saved_pending_messages = [m.model_dump() for m in round_tool_messages]
                saved_round_offset = round_idx + 1
                break

            current_turn_messages = round_tool_messages

    # Inspect git status for all modified and untracked files
    try:
        status = await git_manager.aget_status()
        for f in status.get("modified", []) + status.get("untracked", []):
            modified_files.add(f)
    except Exception as e:
        logger.debug(f"Git status inspection note: {e}")

    result_state: GraphState = {
        **state,
        "current_phase": WorkflowPhase.CODING.value,
        "is_resumption": False,
        "tool_history": tool_history,
        "modified_files": sorted(list(modified_files)),
        "pending_approval": pending_approval,
        "coding_last_interaction_id": last_interaction_id if pending_approval else None,
        "coding_pending_messages": saved_pending_messages if pending_approval else [],
        "coding_unprocessed_tool_calls": saved_unprocessed_calls if pending_approval else [],
        "coding_round_offset": saved_round_offset if pending_approval else 0,
    }
    if kstate is not None:
        if isinstance(kstate.snapshot_id, str) and kstate.snapshot_id.strip():
            result_state["knowledge_snapshot_id"] = kstate.snapshot_id.strip()
        if (
            isinstance(kstate.content_fingerprint, str)
            and kstate.content_fingerprint.strip()
        ):
            result_state["knowledge_content_fingerprint"] = kstate.content_fingerprint.strip()
        result_state["knowledge_coding_refreshes_used"] = int(kstate.coding_refreshes_used)
        result_state["knowledge_refresh_blocked"] = bool(kstate.refresh_blocked)

    return result_state


# --- Node 4: Testing ---
async def testing_node(state: GraphState, context: WorkflowContext) -> GraphState:
    """Execute tests inside the sandbox and evaluate results."""
    task_id = state["task_id"]
    logger.info(f"[{task_id}] Running Testing Node")
    workspace_path = Path(state["workspace_path"])
    git_manager = GitWorkspaceManager(task_id=task_id, workspace_path=workspace_path)
    sandbox = await asyncio.to_thread(get_sandbox, workspace_path=workspace_path)
    try:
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
            allowed_categories={ToolCategory.EXECUTION},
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
    finally:
        await _cleanup_sandbox_safely(sandbox, task_id=task_id)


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

    enrichment_block, enrichment_updates = await _gather_targeted_enrichment(
        state, context, node_label="debugging"
    )

    prompt = (
        f"TEST FAILURE OUTPUT:\n{test_output}\n\n"
        f"RECENT MODIFICATIONS:\n{state.get('modified_files', [])}\n\n"
        f"{enrichment_block}"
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
        **enrichment_updates,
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

    diff_text = await git_manager.aget_diff(against_branch=state.get("base_branch", "main"))

    enrichment_block, enrichment_updates = await _gather_targeted_enrichment(
        state, context, node_label="review"
    )

    prompt = (
        f"USER INSTRUCTION:\n{state['user_instruction']}\n\n"
        f"MODIFIED FILES:\n{state.get('modified_files', [])}\n\n"
        f"{enrichment_block}"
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
        **enrichment_updates,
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
    commit_sha = await git_manager.acommit(message=commit_msg)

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

    if state.get("pull_request_approved") is False:
        logger.info(f"[{task_id}] Remote push and Pull Request creation skipped due to human rejection.")
        return {
            **state,
            "current_phase": WorkflowPhase.PULL_REQUEST.value,
            "pending_approval": None,
            "pull_request_url": None,
        }

    if (
        not is_dry_run
        and getattr(context.settings, "require_human_approval_for_destructive_actions", True)
        and state.get("pull_request_approved") is not True
    ):
        if context.repository is None:
            raise RuntimeError(
                f"Cannot request human approval for pull_request on task '{task_id}': "
                "WorkflowContext.repository is required to persist approval requests."
            )

        from app.database.repository import canonical_payload_hash

        pr_payload = {
            "repository_url": repo_url,
            "working_branch": working_branch,
            "base_branch": base_branch,
            "commit_sha": commit_sha or "",
        }
        pr_payload_hash = canonical_payload_hash(pr_payload)
        existing = await context.repository.get_pending_approval_request(
            task_id=task_id,
            action_type="pull_request",
            tool_name="pull_request",
            payload_hash=pr_payload_hash,
        )
        if existing is not None:
            approval_id = existing.id
        else:
            approval_id = f"appr_{task_id}_pull_request_{uuid.uuid4().hex[:8]}"
            await context.repository.create_approval_request(
                approval_id=approval_id,
                task_id=task_id,
                action_type="pull_request",
                tool_name="pull_request",
                action_payload=pr_payload,
            )

        pending_approval: Dict[str, Any] = {
            "approval_id": approval_id,
            "action_type": "pull_request",
            "tool_name": "pull_request",
            "action_payload": pr_payload,
            "payload": pr_payload,
            "reason": (
                f"Pushing branch '{working_branch}' to '{repo_url}' and creating a Pull Request "
                "requires human approval."
            ),
            "status": "pending",
        }
        await global_event_bus.publish(
            task_id,
            TaskEvent(
                task_id=task_id,
                event_type="approval_required",
                phase=WorkflowPhase.PULL_REQUEST,
                message=f"Human approval required to push branch '{working_branch}' and create PR",
                data=pending_approval,
            ),
        )
        return {
            **state,
            "current_phase": WorkflowPhase.PULL_REQUEST.value,
            "pending_approval": pending_approval,
        }

    if not is_dry_run:
        logger.info(f"[{task_id}] Pushing working branch '{working_branch}' to remote origin...")
        try:
            await git_manager.apush(branch_name=working_branch, token=context.settings.github_token)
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

