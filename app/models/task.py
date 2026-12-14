"""API Request, Response, and Event Models."""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.models.enums import ApprovalStatus, TaskStatus, WorkflowPhase
from app.models.state import (
    AgentPlan,
    PendingApproval,
    TestExecutionSummary,
    ToolExecutionRecord,
)
from app.repository.git_manager import (
    _SCP_STYLE_RE,
    GitWorkspaceError,
    validate_git_ref_name,
)


def utc_now() -> datetime:
    """Return timezone-aware current UTC datetime."""
    return datetime.now(timezone.utc)


class CreateTaskRequest(BaseModel):
    """Payload to launch a new software engineering task."""

    model_config = ConfigDict(extra="forbid")

    repository_url: str = Field(
        ...,
        min_length=1,
        max_length=512,
        description="Public or authenticated Git/GitHub repository URL",
        examples=["https://github.com/fastapi/fastapi"],
    )
    user_instruction: str = Field(
        ...,
        description="Natural language instruction for the agent",
        min_length=5,
        max_length=10_000,
        examples=["Add JWT authentication endpoints and write unit tests."],
    )
    base_branch: str = Field(default="main", description="Target base branch")
    working_branch: Optional[str] = Field(
        default=None,
        description="Custom branch name (auto-generated if omitted)",
    )
    max_retries: int = Field(
        default=5,
        ge=1,
        le=15,
        description="Maximum test & debug retry loops before asking human input",
    )

    @field_validator("repository_url")
    @classmethod
    def _validate_repository_url_syntax(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or "\x00" in value or any(ch.isspace() for ch in cleaned):
            raise ValueError("repository_url must be a non-empty value without whitespace")
        if cleaned.startswith("-"):
            raise ValueError("repository_url cannot start with '-'")
        if _SCP_STYLE_RE.match(cleaned):
            raise ValueError("SCP-style Git URLs are not permitted")
        try:
            parsed = urlsplit(cleaned)
        except ValueError as exc:
            raise ValueError("Malformed repository_url") from exc
        if parsed.scheme or "://" in cleaned:
            if parsed.scheme.lower() not in ("https", "http"):
                raise ValueError("Unsupported repository URL protocol")
            if parsed.username or parsed.password:
                raise ValueError("repository_url must not contain embedded credentials")
            if parsed.query or parsed.fragment:
                raise ValueError("repository_url must not contain query or fragment components")
            if not parsed.hostname:
                raise ValueError("repository_url must include a valid host")
        return cleaned

    @field_validator("base_branch")
    @classmethod
    def _validate_base_branch_ref(cls, value: str) -> str:
        try:
            return validate_git_ref_name(value, kind="base_branch")
        except GitWorkspaceError as exc:
            raise ValueError("Invalid Git base_branch name") from exc

    @field_validator("working_branch")
    @classmethod
    def _validate_working_branch_ref(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        try:
            return validate_git_ref_name(value, kind="working_branch")
        except GitWorkspaceError as exc:
            raise ValueError("Invalid Git working_branch name") from exc


class TaskResponse(BaseModel):
    """Summary of an engineering task."""
    id: str
    owner_id: Optional[str] = None
    repository_url: str
    user_instruction: str
    status: TaskStatus
    current_phase: WorkflowPhase
    base_branch: str
    working_branch: str
    commit_sha: Optional[str] = None
    pull_request_url: Optional[str] = None
    plan: Optional[AgentPlan] = None
    retry_count: int = 0
    created_at: datetime
    updated_at: datetime
    error_message: Optional[str] = None


class TaskDetailResponse(TaskResponse):
    """Comprehensive task details including full execution history."""
    tool_history: List[ToolExecutionRecord] = Field(default_factory=list)
    modified_files: List[str] = Field(default_factory=list)
    test_results: List[TestExecutionSummary] = Field(default_factory=list)
    pending_approval: Optional[PendingApproval] = None


class ApprovalDecisionRequest(BaseModel):
    """Payload to approve or reject a paused action."""

    model_config = ConfigDict(extra="forbid")

    approved: bool
    feedback: Optional[str] = Field(
        default=None,
        max_length=4_000,
        description="Feedback or corrective guidance if rejecting or adjusting",
    )


class TaskEvent(BaseModel):
    """Event emitted over SSE/WebSocket streams."""
    task_id: str
    event_type: str
    phase: WorkflowPhase
    message: str
    data: Dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=utc_now)
