"""Tool Registry and Dispatcher with Safety Interception and Database Auditing."""

import logging
import uuid
from typing import Any, Dict, Iterable, List, Optional, Set
from pydantic import BaseModel

from app.llm.base import ToolDefinition
from app.models.enums import ApprovalStatus, ToolCategory
from app.tools.base import BaseTool, ToolExecutionContext, ToolResult
from app.tools.edit_tools import CreateFileTool, DeleteFileTool, ModifyFileTool
from app.tools.execution_tools import RunCommandTool, RunTestsTool
from app.tools.git_tools import GitCommitTool, GitDiffTool, GitStatusTool
from app.tools.knowledge_tools import (
    FindRelatedTestsTool,
    FindSymbolsTool,
    GetRepoArchitectureTool,
    InspectModuleKnowledgeTool,
)
from app.tools.repo_tools import (
    InspectDirectoryTool,
    ListFilesTool,
    ReadFileTool,
    SearchCodeTool,
)

logger = logging.getLogger(__name__)


_DEFAULT_EXCLUDED_CATEGORIES: frozenset[ToolCategory] = frozenset(
    {ToolCategory.KNOWLEDGE}
)


def _normalize_category_filter(
    categories: Optional[Iterable[ToolCategory]],
    *,
    param_name: str,
) -> Optional[Set[ToolCategory]]:
    """Validate optional category collections used for tool discovery filtering."""
    if categories is None:
        return None
    if isinstance(categories, (str, bytes)):
        raise TypeError(
            f"{param_name} must be an iterable of ToolCategory, not str/bytes"
        )
    normalized: Set[ToolCategory] = set()
    for item in categories:
        if not isinstance(item, ToolCategory):
            raise ValueError(
                f"Invalid entry in {param_name}: expected ToolCategory, got {item!r}"
            )
        normalized.add(item)
    return normalized


class ToolRegistry:
    """Central registry and execution dispatcher for agent tools."""

    def __init__(self):
        self._tools: Dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        """Register a tool instance."""
        self._tools[tool.name] = tool

    def get_tool(self, name: str) -> Optional[BaseTool]:
        """Retrieve tool by name."""
        return self._tools.get(name)

    def _filter_tools(
        self,
        *,
        include_categories: Optional[Iterable[ToolCategory]] = None,
        exclude_categories: Optional[Iterable[ToolCategory]] = None,
    ) -> List[BaseTool]:
        """Filter registered tools for discovery (excluding KNOWLEDGE by default)."""
        inc = _normalize_category_filter(
            include_categories, param_name="include_categories"
        )
        exc = _normalize_category_filter(
            exclude_categories, param_name="exclude_categories"
        )
        if inc is None:
            excluded = (
                _DEFAULT_EXCLUDED_CATEGORIES
                if exc is None
                else (_DEFAULT_EXCLUDED_CATEGORIES | exc)
            )
            return [
                tool for tool in self._tools.values() if tool.category not in excluded
            ]
        excluded = set() if exc is None else exc
        return [
            tool
            for tool in self._tools.values()
            if tool.category in inc and tool.category not in excluded
        ]

    def list_tools(
        self,
        *,
        include_categories: Optional[Iterable[ToolCategory]] = None,
        exclude_categories: Optional[Iterable[ToolCategory]] = None,
    ) -> List[BaseTool]:
        """List registered tools matching category filters (KNOWLEDGE excluded by default)."""
        return self._filter_tools(
            include_categories=include_categories,
            exclude_categories=exclude_categories,
        )

    def get_tool_definitions(
        self,
        *,
        include_categories: Optional[Iterable[ToolCategory]] = None,
        exclude_categories: Optional[Iterable[ToolCategory]] = None,
    ) -> List[ToolDefinition]:
        """Export filtered registered tools as ToolDefinitions (KNOWLEDGE excluded by default)."""
        return [
            tool.to_tool_definition()
            for tool in self._filter_tools(
                include_categories=include_categories,
                exclude_categories=exclude_categories,
            )
        ]

    async def dispatch(
        self,
        tool_name: str,
        arguments: Dict[str, Any] | BaseModel,
        context: ToolExecutionContext,
        bypass_approval: bool = False,
        *,
        approved_approval_id: Optional[str] = None,
        allowed_categories: Optional[Iterable[ToolCategory]] = None,
    ) -> ToolResult:
        """Execute a tool with category, parameter validation, security checks, and database audit logging."""
        tool = self.get_tool(tool_name)
        if not tool:
            result = ToolResult(
                tool_name=tool_name,
                success=False,
                error=f"Tool '{tool_name}' is not registered in the tool registry.",
            )
            return result

        if allowed_categories is not None:
            allowed = _normalize_category_filter(
                allowed_categories, param_name="allowed_categories"
            )
            if allowed is not None and tool.category not in allowed:
                return ToolResult(
                    tool_name=tool_name,
                    success=False,
                    error=(
                        f"Tool '{tool_name}' (category '{tool.category.value}') "
                        "is not permitted in the current execution phase."
                    ),
                )

        logger.info(f"Dispatching tool '{tool_name}' for task '{context.task_id}'")
        raw_args = arguments if isinstance(arguments, dict) else arguments.model_dump()

        # Validate arguments early so conditional danger checks and canonical payload hashing match.
        validated_args: Optional[BaseModel] = None
        try:
            validated_args = (
                arguments
                if isinstance(arguments, BaseModel)
                else tool.args_schema.model_validate(arguments)
            )
        except Exception:
            validated_args = None

        # Check if the tool invocation is dangerous and requires approval.
        # Note: bypass_approval=True alone never authorizes execution without approved_approval_id.
        if (
            validated_args is not None
            and not approved_approval_id
            and tool.requires_approval(validated_args, context)
            and context.settings.require_human_approval_for_destructive_actions
        ):
            approval_id = f"appr_{context.task_id}_{tool_name}_{uuid.uuid4().hex[:8]}"
            canonical_payload = validated_args.model_dump()
            logger.warning(
                f"Action '{tool_name}' requires approval. Creating approval request '{approval_id}' for task '{context.task_id}'."
            )
            if context.repository:
                await context.repository.create_approval_request(
                    approval_id=approval_id,
                    task_id=context.task_id,
                    action_type="tool_execution",
                    tool_name=tool_name,
                    action_payload=canonical_payload,
                )
            return ToolResult(
                tool_name=tool_name,
                success=False,
                requires_approval=True,
                approval_status=ApprovalStatus.PENDING,
                error=f"Action '{tool_name}' requires human approval before execution.",
                metadata={"approval_id": approval_id},
            )

        # Run tool (BaseTool.execute independently enforces and atomically consumes approved_approval_id)
        result = await tool.execute(
            arguments,
            context,
            approved_approval_id=approved_approval_id,
        )

        # Audit log in database
        if context.repository:
            try:
                await context.repository.record_tool_call(
                    task_id=context.task_id,
                    call_id=result.call_id,
                    tool_name=result.tool_name,
                    input_args=raw_args,
                    output=result.output,
                    error=result.error,
                    exit_code=result.exit_code,
                    execution_time_ms=result.execution_time_ms,
                    requires_approval=result.requires_approval,
                    approval_status=result.approval_status,
                )
            except Exception as audit_err:
                logger.error(f"Failed to record tool call audit log: {audit_err}")

        return result


from app.tools.github_tools import (
    AddPullRequestCommentTool,
    CreatePullRequestTool,
    GetPullRequestTool,
)


def create_default_tool_registry() -> ToolRegistry:
    """Factory helper creating the standard suite of software engineering tools."""
    registry = ToolRegistry()

    # Repository Tools
    registry.register(ListFilesTool())
    registry.register(ReadFileTool())
    registry.register(SearchCodeTool())
    registry.register(InspectDirectoryTool())

    # Editing Tools
    registry.register(CreateFileTool())
    registry.register(ModifyFileTool())
    registry.register(DeleteFileTool())

    # Execution Tools
    registry.register(RunCommandTool())
    registry.register(RunTestsTool())

    # Git Tools
    registry.register(GitStatusTool())
    registry.register(GitDiffTool())
    registry.register(GitCommitTool())

    # GitHub Tools
    registry.register(CreatePullRequestTool())
    registry.register(GetPullRequestTool())
    registry.register(AddPullRequestCommentTool())

    # Knowledge Tools (opt-in via include_categories in discovery)
    registry.register(GetRepoArchitectureTool())
    registry.register(InspectModuleKnowledgeTool())
    registry.register(FindSymbolsTool())
    registry.register(FindRelatedTestsTool())

    return registry
