"""LangGraph Graph State Definition."""

from typing import Annotated, Any, Dict, List, Optional, TypedDict
from pydantic import BaseModel, Field

from app.models.enums import WorkflowPhase
from app.models.state import (
    AgentPlan,
    PendingApproval,
    TestExecutionSummary,
    ToolExecutionRecord,
)


class GraphState(TypedDict, total=False):
    """LangGraph State representation across all graph nodes."""
    task_id: str
    repository_url: str
    base_branch: str
    working_branch: str
    workspace_path: str
    user_instruction: str

    # Workflow Status
    current_phase: str

    # Analysis
    file_list: List[str]
    detected_framework: Optional[str]
    detected_test_command: Optional[str]
    repo_summary: str
    architectural_context: Optional[str]
    knowledge_snapshot_id: Optional[str]
    knowledge_content_fingerprint: Optional[str]
    knowledge_okf_dir: Optional[str]
    knowledge_metadata: Optional[Dict[str, Any]]
    knowledge_coding_refreshes_used: int
    knowledge_enrichment_refreshes_used: int
    knowledge_refresh_blocked: bool

    # Planning
    plan: Optional[Dict[str, Any]]

    # Coding & Tools
    is_resumption: bool
    tool_history: List[Dict[str, Any]]
    modified_files: List[str]
    coding_last_interaction_id: Optional[str]
    coding_pending_messages: List[Dict[str, Any]]
    coding_unprocessed_tool_calls: List[Dict[str, Any]]
    coding_round_offset: int

    # Testing & Debugging Loop
    test_results: List[Dict[str, Any]]
    latest_test_passed: bool
    retry_count: int
    max_retries: int
    debug_guidance: Optional[str]
    pending_approval: Optional[Dict[str, Any]]

    # Review & Final Deliverables
    review_summary: Optional[str]
    commit_message: Optional[str]
    commit_sha: Optional[str]
    pull_request_approved: Optional[bool]
    pull_request_url: Optional[str]
    error_message: Optional[str]
