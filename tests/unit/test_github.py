"""Unit tests for GitHub Client, Pull Request Tools, and HITL Checkpoints."""

import pytest
from app.config.settings import Settings
from app.database.repository import TaskRepository
from app.github.client import GitHubError, GitHubManager
from app.models.enums import ApprovalStatus
from app.repository.git_manager import GitWorkspaceManager
from app.sandbox.local import LocalSubprocessSandbox
from app.tools.base import ToolExecutionContext
from app.tools.github_tools import (
    AddPullRequestCommentTool,
    CreatePullRequestTool,
    GetPullRequestTool,
)
from app.tools.registry import create_default_tool_registry


def test_github_url_parsing():
    """Verify repo name parsing across multiple URL formats."""
    assert (
        GitHubManager.extract_repo_full_name("https://github.com/fastapi/fastapi.git")
        == "fastapi/fastapi"
    )
    assert (
        GitHubManager.extract_repo_full_name("https://github.com/torvalds/linux")
        == "torvalds/linux"
    )
    assert (
        GitHubManager.extract_repo_full_name("git@github.com:pydantic/pydantic.git")
        == "pydantic/pydantic"
    )
    assert (
        GitHubManager.extract_repo_full_name("psf/black")
        == "psf/black"
    )

    with pytest.raises(GitHubError, match="Could not parse"):
        GitHubManager.extract_repo_full_name("invalid_url_without_slashes")


@pytest.mark.asyncio
async def test_github_manager_dry_run():
    """Verify GitHubManager operations in dry-run mode without real tokens."""
    gh = GitHubManager(token="")

    # 1. Create PR
    pr_result = await gh.create_pull_request(
        repository_url="https://github.com/example/demo-app",
        title="feat: Add JWT auth",
        body="Added login endpoints",
        head_branch="agent-fix/task-1",
        base_branch="main",
        dry_run=True,
    )
    assert pr_result["is_dry_run"] is True
    assert pr_result["html_url"] is None
    assert pr_result["pr_number"] is None

    # 2. Get PR
    pr_info = await gh.get_pull_request("https://github.com/example/demo-app", 999)
    assert pr_info["pr_number"] == 999
    assert pr_info["is_dry_run"] is True

    # 3. Add Comment
    comment_info = await gh.add_pull_request_comment(
        "https://github.com/example/demo-app", 999, "Automated tests passed."
    )
    assert comment_info["is_dry_run"] is True
    assert comment_info["comment_id"] == 12345


@pytest.mark.asyncio
async def test_create_pull_request_tool_approval_gate(tmp_path, async_db_session):
    """Verify CreatePullRequestTool triggers dangerous action safety gate."""
    ws = tmp_path / "workspace"
    pr_settings = Settings(
        workspaces_root=tmp_path,
        require_human_approval_for_destructive_actions=True,
    )
    git_manager = GitWorkspaceManager(task_id="task-pr-gate", workspace_path=ws, settings=pr_settings)
    git_manager.init_local_empty_repo()

    repo = TaskRepository(async_db_session)
    await repo.create_task(
        task_id="task-pr-gate",
        owner_id="test-owner",
        repository_url="https://github.com/example/demo",
        user_instruction="Create PR for new feature",
        workspace_path=str(ws),
    )

    context = ToolExecutionContext(
        task_id="task-pr-gate",
        workspace_path=ws,
        git_manager=git_manager,
        sandbox=LocalSubprocessSandbox(workspace_path=ws),
        settings=pr_settings,
        repository=repo,
    )

    registry = create_default_tool_registry()

    # Dispatch create_pull_request tool -> should be paused for human approval!
    res = await registry.dispatch(
        "create_pull_request",
        {
            "title": "feat: new feature",
            "body": "PR description",
            "base_branch": "main",
        },
        context,
    )
    assert res.requires_approval is True
    assert res.approval_status == ApprovalStatus.PENDING
    assert "requires human approval" in res.error


@pytest.mark.asyncio
async def test_h4_github_manager_offloads_blocking_calls_with_timeout_and_per_call_client(monkeypatch):
    """H4: GitHubManager runs PyGithub off the event loop with explicit timeout and isolated per-call clients."""
    import asyncio
    import threading
    from unittest.mock import MagicMock
    import app.github.client as gh_mod

    entered = threading.Event()
    release = threading.Event()
    created_clients: list[tuple[str, int, MagicMock]] = []

    def fake_github(token, timeout=None):
        client = MagicMock()
        created_clients.append((token, timeout, client))

        def _get_repo(name):
            entered.set()
            release.wait(timeout=5.0)
            repo = MagicMock()
            pr = MagicMock(number=7, html_url="https://github.com/org/repo/pull/7", title="T", state="open", body="B")
            pr.user = MagicMock(login="octo")
            repo.create_pull.return_value = pr
            repo.get_pull.return_value = pr
            pr.create_issue_comment.return_value = MagicMock(id=99, body="ok")
            return repo

        client.get_repo.side_effect = _get_repo
        return client

    monkeypatch.setattr(gh_mod, "Github", fake_github)

    mgr = gh_mod.GitHubManager(token="ghp_test_token", timeout_seconds=12)

    ticks = 0

    async def _heartbeat():
        nonlocal ticks
        while not entered.is_set():
            await asyncio.sleep(0.01)
        for _ in range(5):
            ticks += 1
            await asyncio.sleep(0.01)
        release.set()

    hb = asyncio.create_task(_heartbeat())
    pr_res = await mgr.create_pull_request(
        repository_url="https://github.com/org/repo.git",
        title="T",
        body="B",
        head_branch="feat",
        base_branch="main",
    )
    await hb
    assert ticks == 5
    assert pr_res["pr_number"] == 7

    # Second call uses a separate client instance (no shared requests.Session) and closes both
    get_res = await mgr.get_pull_request("https://github.com/org/repo.git", 7)
    assert get_res["pr_number"] == 7
    assert len(created_clients) == 2
    assert created_clients[0][1] == 12
    assert created_clients[1][1] == 12
    assert created_clients[0][2] is not created_clients[1][2]
    assert created_clients[0][2].close.call_count == 1
    assert created_clients[1][2].close.call_count == 1


@pytest.mark.asyncio
async def test_h6_pull_request_node_approval_reject_resume_dedup_and_dry_run(tmp_path, monkeypatch):
    """H6: pull_request_node pauses for approval, avoids duplicate pending rows, resumes directly at PR, respects rejection, and keeps dry-run unchanged."""
    from unittest.mock import AsyncMock
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
    from app.config.settings import Settings
    from app.database.repository import TaskRepository
    from app.database.session import init_db
    from app.graph.nodes import WorkflowContext, pull_request_node
    from app.llm.mock import MockLLMClient
    from app.models.enums import ApprovalStatus, TaskStatus
    from app.repository.git_manager import GitWorkspaceManager
    from app.services.task_service import TaskManagerService

    db_path = tmp_path / "h6_pr_appr.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")
    sf = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    class _SFWrapper:
        def __call__(self):
            return sf()

    try:
        await init_db(engine)
        monkeypatch.setattr("app.services.task_service.get_session_factory", lambda: _SFWrapper())

        ws_root = tmp_path / "workspaces"
        ws_root.mkdir(parents=True, exist_ok=True)
        settings = Settings(
            app_env="testing",
            workspaces_root=ws_root,
            github_token="ghp_h6_test_token",
            require_human_approval_for_destructive_actions=True,
            knowledge_enabled=False,
        )
        monkeypatch.setattr("app.repository.git_manager.get_settings", lambda: settings)

        push_calls: list[str] = []
        pr_calls: list[dict] = []

        async def spy_apush(self, branch_name=None, **kw):
            push_calls.append(branch_name)
            return branch_name

        async def spy_create_pr(self, **kw):
            pr_calls.append(kw)
            if kw.get("dry_run"):
                return {"pr_number": None, "html_url": None, "is_dry_run": True}
            return {"pr_number": 42, "html_url": "https://github.com/org/repo/pull/42", "is_dry_run": False}

        monkeypatch.setattr(GitWorkspaceManager, "apush", spy_apush)
        monkeypatch.setattr("app.github.client.GitHubManager.create_pull_request", spy_create_pr)

        # 1. Dry-run behavior remains unchanged (no token -> executes dry-run immediately without pause)
        ws_dry = ws_root / "ws_dry"
        GitWorkspaceManager(task_id="task-dry", workspace_path=ws_dry, settings=settings).init_local_empty_repo()
        dry_settings = settings.model_copy(update={"github_token": None})
        dry_out = await pull_request_node(
            {
                "task_id": "task-dry",
                "workspace_path": str(ws_dry),
                "repository_url": "https://github.com/org/repo.git",
                "working_branch": "agent-fix/task-dry",
                "base_branch": "main",
                "commit_sha": "abc1234",
                "user_instruction": "Dry run",
            },
            WorkflowContext(llm_client=MockLLMClient(), settings=dry_settings),
        )
        assert dry_out.get("pending_approval") is None
        assert len(push_calls) == 0
        assert len(pr_calls) == 1 and pr_calls[0]["dry_run"] is True
        pr_calls.clear()

        # 2. Live push/PR pauses for approval and retries do not create duplicate pending approvals
        ws_live = ws_root / "ws_live"
        GitWorkspaceManager(task_id="task-pr-dedup", workspace_path=ws_live, settings=settings).init_local_empty_repo()
        async with sf() as s:
            repo = TaskRepository(s)
            await repo.create_task(
                task_id="task-pr-dedup",
                owner_id="owner-h6",
                repository_url="https://github.com/org/repo.git",
                user_instruction="Add feature",
                workspace_path=str(ws_live),
                working_branch="agent-fix/task-pr-dedup",
            )
            ctx_live = WorkflowContext(llm_client=MockLLMClient(), settings=settings, repository=repo)
            state_live = {
                "task_id": "task-pr-dedup",
                "workspace_path": str(ws_live),
                "repository_url": "https://github.com/org/repo.git",
                "working_branch": "agent-fix/task-pr-dedup",
                "base_branch": "main",
                "commit_sha": "deadbeef",
                "user_instruction": "Add feature",
                "review_summary": "Summary",
                "commit_message": "feat: add feature",
            }
            paused1 = await pull_request_node(state_live, ctx_live)
            paused2 = await pull_request_node(state_live, ctx_live)
            assert paused1["pending_approval"]["action_type"] == "pull_request"
            assert paused2["pending_approval"]["approval_id"] == paused1["pending_approval"]["approval_id"]
            assert len(push_calls) == 0
            assert len(pr_calls) == 0
            t_row = await repo.get_task("task-pr-dedup", include_relations=True)
            assert t_row is not None and len(t_row.approval_requests) == 1

        # 3. Full resume after approval enters pull_request directly without rerunning coding/commit
        import app.graph.nodes as nodes_mod
        coding_calls = 0
        orig_coding = nodes_mod.coding_node

        async def spy_coding(*a, **kw):
            nonlocal coding_calls
            coding_calls += 1
            return await orig_coding(*a, **kw)

        monkeypatch.setattr("app.graph.builder.coding_node", spy_coding)

        async def _run_to_pr_pause_and_resolve(task_id: str, approved: bool):
            from app.sandbox.base import ExecutionResult

            class FakePassSandbox:
                async def run_command(self, command, **kw):
                    return ExecutionResult(command=str(command), exit_code=0, stdout="=== 1 passed in 0.10s ===", stderr="", timed_out=False)

                async def cleanup(self):
                    pass

            monkeypatch.setattr("app.graph.nodes.get_sandbox", lambda **kw: FakePassSandbox())

            ws = ws_root / f"ws_{task_id}"
            gm = GitWorkspaceManager(task_id=task_id, workspace_path=ws, settings=settings)
            gm.init_local_empty_repo()
            (ws / "feat.py").write_text("X = 1\n", encoding="utf-8")
            (ws / "test_ok.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")

            mock_llm = MockLLMClient()
            from app.agents.schemas import PlanGenerationOutput, ReviewSummaryOutput
            from app.models.state import PlanStep
            mock_llm.set_structured_response(
                "PlanGenerationOutput",
                PlanGenerationOutput(
                    objective="Add feat",
                    architecture_overview="Create feat.py",
                    steps=[PlanStep(step_id=1, title="Done", description="Done")],
                ),
            )
            mock_llm.set_structured_response(
                "ReviewSummaryOutput",
                ReviewSummaryOutput(summary="Reviewed", commit_message="feat: x", is_ready_for_commit=True),
            )
            svc = TaskManagerService(llm_client=mock_llm, settings=settings)

            async with sf() as s_create:
                await TaskRepository(s_create).create_task(
                    task_id=task_id,
                    owner_id="owner-h6",
                    repository_url="https://github.com/org/repo.git",
                    user_instruction="Add feat",
                    workspace_path=str(ws),
                    working_branch=f"agent-fix/{task_id}",
                )

            # Skip git clone in _execute_workflow by patching ainitialize_workspace
            monkeypatch.setattr(GitWorkspaceManager, "ainitialize_workspace", AsyncMock(return_value=f"agent-fix/{task_id}"))
            await svc._execute_workflow(
                task_id=task_id,
                repository_url="https://github.com/org/repo.git",
                user_instruction="Add feat",
                workspace_path=str(ws),
                base_branch="main",
                working_branch=f"agent-fix/{task_id}",
                max_retries=1,
            )

            async with sf() as s_chk:
                paused = await TaskRepository(s_chk).get_task(task_id, include_relations=True)
                assert paused is not None
                assert paused.status == TaskStatus.PAUSED_FOR_APPROVAL.value
                assert len(paused.approval_requests) == 1
                appr_id = paused.approval_requests[0].id

            coding_before_resume = coding_calls
            async with sf() as s_res:
                ok = await svc.resolve_approval(
                    task_id=task_id,
                    approval_id=appr_id,
                    approved=approved,
                    feedback="ok" if approved else "no push",
                    session=s_res,
                    owner_id="owner-h6",
                )
                assert ok is True
            bg = svc._active_tasks.get(task_id)
            if bg is not None:
                await bg
            assert coding_calls == coding_before_resume  # Resumed directly at pull_request
            async with sf() as s_fin:
                return await TaskRepository(s_fin).get_task(task_id, include_relations=True)

        # Approved -> pushes and creates PR
        fin_ok = await _run_to_pr_pause_and_resolve("task-pr-ok", approved=True)
        assert fin_ok is not None
        assert fin_ok.status == TaskStatus.COMPLETED.value
        assert fin_ok.pull_request_url == "https://github.com/org/repo/pull/42"
        assert fin_ok.approval_requests[0].status == ApprovalStatus.CONSUMED.value
        assert push_calls == ["agent-fix/task-pr-ok"]
        assert len(pr_calls) == 1 and pr_calls[0]["dry_run"] is False

        push_calls.clear()
        pr_calls.clear()

        # Rejected -> completes without pushing or creating PR
        fin_rej = await _run_to_pr_pause_and_resolve("task-pr-rej", approved=False)
        assert fin_rej is not None
        assert fin_rej.status == TaskStatus.COMPLETED.value
        assert fin_rej.pull_request_url is None
        assert fin_rej.approval_requests[0].status == ApprovalStatus.REJECTED.value
        assert push_calls == []
        assert pr_calls == []
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_h6_pull_request_node_requires_repository_for_approval(tmp_path, monkeypatch):
    """H6: Real remote PR approval fails closed with RuntimeError and publishes no event if repository is None."""
    from unittest.mock import MagicMock
    from app.config import Settings
    from app.graph.nodes import WorkflowContext, pull_request_node

    published_events = []

    async def _capture_publish(task_id: str, event) -> None:
        published_events.append((task_id, event))

    monkeypatch.setattr("app.graph.nodes.global_event_bus.publish", _capture_publish)

    settings = Settings(
        github_token="ghp_test_token_123",
        require_human_approval_for_destructive_actions=True,
        workspaces_root=tmp_path / "workspaces",
    )
    ctx = WorkflowContext(
        llm_client=MagicMock(),
        settings=settings,
        repository=None,
    )
    state = {
        "task_id": "task-pr-no-repo",
        "repository_url": "https://github.com/org/repo.git",
        "base_branch": "main",
        "working_branch": "agent-fix/task-pr-no-repo",
        "workspace_path": str(tmp_path / "workspaces" / "task-pr-no-repo"),
        "commit_sha": "abc123",
        "review_summary": "Ready",
    }

    with pytest.raises(RuntimeError, match="WorkflowContext.repository is required"):
        await pull_request_node(state, ctx)

    assert published_events == []


@pytest.mark.asyncio
async def test_h6_pr_approval_payload_hash_mismatch_fails_closed(tmp_path, monkeypatch):
    """H6: Tampering with commit_sha after PR approval creation fails payload verification without consuming or pushing."""
    from unittest.mock import AsyncMock
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
    from app.config.settings import Settings
    from app.database.repository import TaskRepository
    from app.database.session import init_db
    from app.graph.nodes import WorkflowContext, pull_request_node
    from app.llm.mock import MockLLMClient
    from app.models.enums import ApprovalStatus, TaskStatus, WorkflowPhase
    from app.repository.git_manager import GitWorkspaceManager
    from app.services.task_service import TaskManagerService

    db_path = tmp_path / "h6_pr_mismatch.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")
    sf = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    class _SFWrapper:
        def __call__(self):
            return sf()

    push_calls: list[str] = []
    pr_calls: list[dict] = []

    async def spy_apush(self, **kw):
        push_calls.append(kw.get("branch_name", ""))

    async def spy_create_pr(self, **kw):
        pr_calls.append(kw)
        return {"pr_number": 99, "html_url": "https://github.com/org/repo/pull/99", "is_dry_run": False}

    try:
        await init_db(engine)
        monkeypatch.setattr("app.services.task_service.get_session_factory", lambda: _SFWrapper())
        monkeypatch.setattr(GitWorkspaceManager, "apush", spy_apush)
        monkeypatch.setattr("app.github.client.GitHubManager.create_pull_request", spy_create_pr)

        ws_root = tmp_path / "workspaces"
        ws = ws_root / "ws_pr_mismatch"
        settings = Settings(
            app_env="testing",
            workspaces_root=ws_root,
            github_token="ghp_h6_test_token",
            require_human_approval_for_destructive_actions=True,
            knowledge_enabled=False,
        )
        monkeypatch.setattr("app.repository.git_manager.get_settings", lambda: settings)
        GitWorkspaceManager(task_id="task-pr-mismatch", workspace_path=ws, settings=settings).init_local_empty_repo()

        # 1. Create SQLite-backed task and trigger PR approval pause
        async with sf() as s:
            repo = TaskRepository(s)
            await repo.create_task(
                task_id="task-pr-mismatch",
                owner_id="owner-h6",
                repository_url="https://github.com/org/repo.git",
                user_instruction="PR payload integrity",
                workspace_path=str(ws),
                base_branch="main",
                working_branch="agent-fix/task-pr-mismatch",
            )
            paused = await pull_request_node(
                {
                    "task_id": "task-pr-mismatch",
                    "workspace_path": str(ws),
                    "repository_url": "https://github.com/org/repo.git",
                    "working_branch": "agent-fix/task-pr-mismatch",
                    "base_branch": "main",
                    "commit_sha": "deadbeef",
                    "user_instruction": "PR payload integrity",
                    "review_summary": "Ready",
                },
                WorkflowContext(llm_client=MockLLMClient(), settings=settings, repository=repo),
            )
            appr_id = paused["pending_approval"]["approval_id"]
            await repo.update_task_phase(
                "task-pr-mismatch",
                WorkflowPhase.PULL_REQUEST,
                status=TaskStatus.PAUSED_FOR_APPROVAL,
                commit_sha="deadbeef",
                resumable_state={"plan": {"objective": "x", "steps": []}, "coding_pending_messages": []},
            )

        # 2. Confirm approval is PENDING, then tamper with task.commit_sha
        async with sf() as s:
            repo = TaskRepository(s)
            t = await repo.get_task("task-pr-mismatch", include_relations=True)
            assert t is not None
            assert len(t.approval_requests) == 1
            assert t.approval_requests[0].status == ApprovalStatus.PENDING.value
            t.commit_sha = "tampered_sha"
            await s.commit()

        # 3. Attempt resolve_approval(approved=True) -> fails payload verification
        svc = TaskManagerService(llm_client=MockLLMClient(), settings=settings)
        exec_spy = AsyncMock(return_value=None)
        monkeypatch.setattr(svc, "_execute_workflow", exec_spy)

        async with sf() as s_res:
            with pytest.raises(ValueError, match="Pull request approval verification failed"):
                await svc.resolve_approval(
                    task_id="task-pr-mismatch",
                    approval_id=appr_id,
                    approved=True,
                    feedback="ship",
                    session=s_res,
                    owner_id="owner-h6",
                )

        # 4. Approval remains unconsumed and no push/PR/resume occurred
        async with sf() as s_chk:
            t_after = await TaskRepository(s_chk).get_task("task-pr-mismatch", include_relations=True)
            assert t_after is not None
            assert t_after.approval_requests[0].status != ApprovalStatus.CONSUMED.value
            assert t_after.pull_request_url is None
        assert push_calls == []
        assert pr_calls == []
        assert exec_spy.await_count == 0
    finally:
        await engine.dispose()
