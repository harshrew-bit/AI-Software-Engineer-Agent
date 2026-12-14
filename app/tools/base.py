"""Base Tool Interface and Execution Context."""

import time
from abc import ABC, abstractmethod
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Type, TypeVar
import uuid
from pydantic import BaseModel, Field

from app.config.settings import Settings
from app.database.repository import TaskRepository, canonical_payload_hash
from app.llm.base import ToolDefinition
from app.models.enums import ApprovalStatus, ToolCategory
from app.repository.git_manager import GitWorkspaceManager
from app.sandbox.base import BaseSandbox

T = TypeVar("T", bound=BaseModel)
_CURRENT_EXECUTION_APPROVED: ContextVar[bool] = ContextVar(
    "_CURRENT_EXECUTION_APPROVED", default=False
)


@dataclass
class CodingKnowledgeState:
    """Mutable per-node/per-run knowledge coordination state attached to ToolExecutionContext."""

    snapshot_id: Optional[str] = None
    content_fingerprint: Optional[str] = None
    workspace_hint: Literal["clean", "mutated", "uncertain"] = "clean"
    coding_refreshes_used: int = 0
    max_coding_refreshes: int = 3
    refresh_blocked: bool = False


@dataclass
class ToolExecutionContext:
    """Runtime context passed to tools during execution."""
    task_id: str
    workspace_path: Path
    git_manager: GitWorkspaceManager
    sandbox: BaseSandbox
    settings: Settings
    repository: Optional[TaskRepository] = None
    knowledge_service: Optional[Any] = None
    knowledge_snapshot_id: Optional[str] = None
    knowledge_state: Optional[CodingKnowledgeState] = None


class ToolResult(BaseModel):
    """Normalized result returned from tool execution."""
    call_id: str = Field(default_factory=lambda: f"call_{uuid.uuid4().hex[:8]}")
    tool_name: str
    success: bool
    output: Optional[str] = None
    error: Optional[str] = None
    exit_code: Optional[int] = None
    execution_time_ms: float = 0.0
    requires_approval: bool = False
    approval_status: ApprovalStatus = ApprovalStatus.NOT_REQUIRED
    metadata: Dict[str, Any] = Field(default_factory=dict)


class BaseTool(ABC):
    """Abstract Base Class for all agent tools."""

    name: str
    description: str
    category: ToolCategory
    args_schema: Type[BaseModel]
    is_dangerous: bool = False

    @abstractmethod
    async def _run(self, args: Any, context: ToolExecutionContext) -> ToolResult:
        """Internal execution method implemented by specific tools."""
        pass

    def requires_approval(self, args: Any, context: ToolExecutionContext) -> bool:
        """Return whether this specific invocation is dangerous and requires approval."""
        return bool(self.is_dangerous)

    async def execute(
        self,
        input_data: Dict[str, Any] | BaseModel,
        context: ToolExecutionContext,
        *,
        approved_approval_id: Optional[str] = None,
    ) -> ToolResult:
        """Validate input arguments, enforce server-side approval gates, measure timing, and run tool."""
        start_time = time.perf_counter()
        call_id = f"call_{uuid.uuid4().hex[:8]}"

        # 1. Parse and validate arguments against Pydantic schema
        try:
            if isinstance(input_data, BaseModel):
                validated_args = input_data
            else:
                validated_args = self.args_schema.model_validate(input_data)
        except Exception as e:
            return ToolResult(
                call_id=call_id,
                tool_name=self.name,
                success=False,
                error=f"Invalid arguments for tool '{self.name}': {str(e)}",
                execution_time_ms=0.0,
            )

        # 2. Enforce dangerous action policy at the execution boundary (fail closed)
        requires_approval = (
            self.requires_approval(validated_args, context)
            and context.settings.require_human_approval_for_destructive_actions
        )
        if requires_approval:
            if not approved_approval_id or context.repository is None:
                return ToolResult(
                    call_id=call_id,
                    tool_name=self.name,
                    success=False,
                    error=f"Action '{self.name}' requires verified human approval before execution.",
                    execution_time_ms=(time.perf_counter() - start_time) * 1000.0,
                    requires_approval=True,
                    approval_status=ApprovalStatus.PENDING,
                )
            payload_hash = canonical_payload_hash(validated_args.model_dump())
            consumed = await context.repository.consume_approved_request(
                approval_id=approved_approval_id,
                task_id=context.task_id,
                tool_name=self.name,
                payload_hash=payload_hash,
            )
            if not consumed:
                return ToolResult(
                    call_id=call_id,
                    tool_name=self.name,
                    success=False,
                    error=f"Approval verification failed or approval already consumed for '{self.name}'.",
                    execution_time_ms=(time.perf_counter() - start_time) * 1000.0,
                    requires_approval=True,
                    approval_status=ApprovalStatus.REJECTED,
                )

        # 3. Execute tool (consumed approval is single-use and never rolled back on failure)
        approval_ctx_token = _CURRENT_EXECUTION_APPROVED.set(requires_approval)
        try:
            result = await self._run(validated_args, context)
            result.call_id = call_id
            result.tool_name = self.name
            result.requires_approval = requires_approval
            result.approval_status = (
                ApprovalStatus.APPROVED if requires_approval else ApprovalStatus.NOT_REQUIRED
            )
            result.execution_time_ms = (time.perf_counter() - start_time) * 1000.0
            return result
        except Exception as e:
            return ToolResult(
                call_id=call_id,
                tool_name=self.name,
                success=False,
                error=f"Tool execution failed: {str(e)}",
                execution_time_ms=(time.perf_counter() - start_time) * 1000.0,
                requires_approval=requires_approval,
                approval_status=(
                    ApprovalStatus.APPROVED if requires_approval else ApprovalStatus.NOT_REQUIRED
                ),
            )
        finally:
            _CURRENT_EXECUTION_APPROVED.reset(approval_ctx_token)

    def to_tool_definition(self) -> ToolDefinition:
        """Export tool metadata into LLM function declaration format."""
        schema = self.args_schema.model_json_schema()

        # Resolve local JSON Schema $ref references generated by Pydantic.
        defs = schema.get("$defs", {})

        def resolve_refs(value: Any) -> Any:
            if isinstance(value, dict):
                if "$ref" in value:
                    ref = value["$ref"]

                    if ref.startswith("#/$defs/"):
                        definition_name = ref.split("/")[-1]
                        definition = defs.get(definition_name)

                        if definition is not None:
                            return resolve_refs(definition)

                return {
                    key: resolve_refs(val)
                    for key, val in value.items()
                    if key not in ("$defs", "additionalProperties")
                }

            if isinstance(value, list):
                return [resolve_refs(item) for item in value]

            return value

        parameters = resolve_refs(schema)

        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=parameters,
        )
