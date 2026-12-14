"""Unit tests for Agent Tool Suite and Registry."""

from pathlib import Path
import pytest

from app.config.settings import Settings
from app.database.repository import TaskRepository
from app.models.enums import ApprovalStatus
from app.repository.git_manager import GitWorkspaceManager
from app.sandbox.local import LocalSubprocessSandbox
from app.tools.base import ToolExecutionContext
from app.tools.edit_tools import CreateFileTool, DeleteFileTool, ModifyFileTool
from app.tools.execution_tools import RunCommandTool, RunTestsTool
from app.tools.git_tools import GitCommitTool, GitDiffTool, GitStatusTool
from app.tools.registry import ToolRegistry, create_default_tool_registry
from app.tools.repo_tools import (
    InspectDirectoryTool,
    ListFilesTool,
    ReadFileTool,
    SearchCodeTool,
)


@pytest.fixture
def tool_context(tmp_path):
    """Fixture providing an active tool execution context."""
    ws = tmp_path / "workspace"
    settings = Settings(
        workspaces_root=tmp_path,
        require_human_approval_for_destructive_actions=True,
    )
    git_manager = GitWorkspaceManager(task_id="task-tools-1", workspace_path=ws, settings=settings)
    git_manager.init_local_empty_repo(default_branch="main")

    sandbox = LocalSubprocessSandbox(workspace_path=ws)

    return ToolExecutionContext(
        task_id="task-tools-1",
        workspace_path=ws,
        git_manager=git_manager,
        sandbox=sandbox,
        settings=settings,
    )


@pytest.mark.asyncio
async def test_repo_tools(tool_context):
    """Test ListFiles, ReadFile, SearchCode, and InspectDirectory."""
    ws = tool_context.workspace_path

    # Create dummy files
    (ws / "src").mkdir(parents=True, exist_ok=True)
    (ws / "src" / "main.py").write_text("def hello():\n    return 'world'\n")
    (ws / "src" / "utils.py").write_text("def add(a, b):\n    return a + b\n")

    # 1. List Files
    list_tool = ListFilesTool()
    res = await list_tool.execute({"directory": ".", "pattern": "*.py"}, tool_context)
    assert res.success is True
    assert "src/main.py" in res.output
    assert "src/utils.py" in res.output

    # 2. Read File (Slice lines 1 to 2)
    read_tool = ReadFileTool()
    res = await read_tool.execute(
        {"file_path": "src/main.py", "start_line": 1, "end_line": 2},
        tool_context,
    )
    assert res.success is True
    assert "def hello():" in res.output
    assert "return 'world'" in res.output

    # 3. Search Code
    search_tool = SearchCodeTool()
    res = await search_tool.execute({"query": "def add"}, tool_context)
    assert res.success is True
    assert "src/utils.py:1:" in res.output

    # 4. Inspect Directory
    inspect_tool = InspectDirectoryTool()
    res = await inspect_tool.execute({"directory": "."}, tool_context)
    assert res.success is True
    assert "src/" in res.output


@pytest.mark.asyncio
async def test_edit_tools(tool_context):
    """Test CreateFile, ModifyFile, and DeleteFile."""
    ws = tool_context.workspace_path

    # 1. Create File
    create_tool = CreateFileTool()
    res = await create_tool.execute(
        {
            "file_path": "src/auth/jwt.py",
            "content": "SECRET_KEY = 'secret'\nALGORITHM = 'HS256'\n",
        },
        tool_context,
    )
    assert res.success is True
    assert (ws / "src/auth/jwt.py").exists()

    # 2. Modify File with surgical replacement
    modify_tool = ModifyFileTool()
    res = await modify_tool.execute(
        {
            "file_path": "src/auth/jwt.py",
            "replacements": [
                {
                    "old_content": "SECRET_KEY = 'secret'",
                    "new_content": "SECRET_KEY = 'env_secret_key'",
                }
            ],
        },
        tool_context,
    )
    assert res.success is True
    content = (ws / "src/auth/jwt.py").read_text()
    assert "env_secret_key" in content
    assert "HS256" in content

    # 3. Modify File Failure on mismatch
    res_fail = await modify_tool.execute(
        {
            "file_path": "src/auth/jwt.py",
            "replacements": [
                {
                    "old_content": "NON_EXISTENT_CONTENT",
                    "new_content": "foo",
                }
            ],
        },
        tool_context,
    )
    assert res_fail.success is False
    assert "not found" in res_fail.error


@pytest.mark.asyncio
async def test_execution_and_git_tools(tool_context):
    """Test RunCommand, RunTests, GitStatus, and GitCommit."""
    ws = tool_context.workspace_path

    # 1. Run Command in sandbox (requires approval when require_human_approval_for_destructive_actions=True)
    run_tool = RunCommandTool()
    blocked = await run_tool.execute(
        {"command": "python3 -c \"print('Sandbox execution passed')\""},
        tool_context,
    )
    assert blocked.success is False
    assert blocked.requires_approval is True

    prev_flag = tool_context.settings.require_human_approval_for_destructive_actions
    tool_context.settings.require_human_approval_for_destructive_actions = False
    try:
        res = await run_tool.execute(
            {"command": "python3 -c \"print('Sandbox execution passed')\""},
            tool_context,
        )
        assert res.success is True
        assert "Sandbox execution passed" in res.output
    finally:
        tool_context.settings.require_human_approval_for_destructive_actions = prev_flag

    # 2. Run Tests
    test_file = ws / "test_sample.py"
    test_file.write_text("def test_ok():\n    assert 1 == 1\n")

    run_tests_tool = RunTestsTool()
    res = await run_tests_tool.execute(
        {"test_command": "pytest test_sample.py -v"},
        tool_context,
    )
    assert res.success is True
    assert "PASSED" in res.output

    # 3. Git Status & Commit
    status_tool = GitStatusTool()
    res = await status_tool.execute({}, tool_context)
    assert res.success is True
    assert "test_sample.py" in res.output

    commit_tool = GitCommitTool()
    res = await commit_tool.execute({"message": "Add test_sample.py"}, tool_context)
    assert res.success is True
    assert "Committed changes with SHA:" in res.output


@pytest.mark.asyncio
async def test_tool_registry_and_dangerous_action_gate(tmp_path, async_db_session):
    """Test registry dispatch and dangerous action approval gate interception."""
    ws = tmp_path / "workspace"
    gate_settings = Settings(
        workspaces_root=tmp_path,
        require_human_approval_for_destructive_actions=True,
    )
    git_manager = GitWorkspaceManager(task_id="task-gate-1", workspace_path=ws, settings=gate_settings)
    git_manager.init_local_empty_repo()

    target_file = ws / "critical.py"
    target_file.write_text("# Critical file")

    repo = TaskRepository(async_db_session)
    await repo.create_task(
        task_id="task-gate-1",
        owner_id="test-owner",
        repository_url="https://github.com/example/demo",
        user_instruction="Delete critical file",
        workspace_path=str(ws),
    )

    context = ToolExecutionContext(
        task_id="task-gate-1",
        workspace_path=ws,
        git_manager=git_manager,
        sandbox=LocalSubprocessSandbox(workspace_path=ws),
        settings=gate_settings,
        repository=repo,
    )

    registry = create_default_tool_registry()

    # Verify tool definitions export
    defs = registry.get_tool_definitions()
    assert len(defs) >= 10
    names = [d.name for d in defs]
    assert "list_files" in names
    assert "modify_file" in names
    assert "run_tests" in names
    assert "delete_file" in names

    # Dispatch delete_file -> Should be intercepted by safety gate!
    res = await registry.dispatch(
        "delete_file",
        {"file_path": "critical.py"},
        context,
    )
    assert res.requires_approval is True
    assert res.approval_status == ApprovalStatus.PENDING
    assert target_file.exists()  # File was NOT deleted because approval is required


@pytest.mark.asyncio
async def test_edit_tools_reject_git_metadata_paths(tmp_path):
    """create_file, modify_file, and delete_file cannot access or modify .git/ metadata."""
    ws = tmp_path / "ws_tools_git"
    tools_settings = Settings(
        workspaces_root=tmp_path,
        require_human_approval_for_destructive_actions=False,
    )
    git_manager = GitWorkspaceManager(task_id="task-tools-git", workspace_path=ws, settings=tools_settings)
    git_manager.init_local_empty_repo()
    orig_cfg = (ws / ".git" / "config").read_text(encoding="utf-8")

    context = ToolExecutionContext(
        task_id="task-tools-git",
        workspace_path=ws,
        git_manager=git_manager,
        sandbox=LocalSubprocessSandbox(workspace_path=ws),
        settings=tools_settings,
    )
    registry = create_default_tool_registry()

    create_res = await registry.dispatch(
        "create_file",
        {"file_path": ".git/hooks/pre-push", "content": "#!/bin/sh\necho pwn\n"},
        context,
    )
    assert create_res.success is False
    assert not (ws / ".git" / "hooks" / "pre-push").exists()

    mod_res = await registry.dispatch(
        "modify_file",
        {"file_path": ".git/config", "target_text": "[core]", "replacement_text": "[core]\n\tfsmonitor=pwn"},
        context,
    )
    assert mod_res.success is False
    assert (ws / ".git" / "config").read_text(encoding="utf-8") == orig_cfg

    del_res = await registry.dispatch("delete_file", {"file_path": ".git/config"}, context)
    assert del_res.success is False
    assert (ws / ".git" / "config").exists()


@pytest.mark.asyncio
async def test_direct_basetool_execute_fails_closed_for_dangerous_tools(tmp_path, async_db_session):
    """Direct BaseTool.execute() fails closed without executing _run() when approval is required."""
    from app.tools.github_tools import AddPullRequestCommentTool, CreatePullRequestTool

    ws = tmp_path / "ws_direct"
    s = Settings(workspaces_root=tmp_path, require_human_approval_for_destructive_actions=True)
    gm = GitWorkspaceManager(task_id="task-direct", workspace_path=ws, settings=s)
    gm.init_local_empty_repo()
    gm.repo.create_remote("origin", "https://github.com/org/repo.git")
    target = ws / "keep.py"
    target.write_text("keep = True\n", encoding="utf-8")

    repo = TaskRepository(async_db_session)
    await repo.create_task(
        task_id="task-direct",
        owner_id="alice",
        repository_url="https://github.com/org/repo.git",
        user_instruction="Test direct execute gate",
        workspace_path=str(ws),
    )

    ctx = ToolExecutionContext(
        task_id="task-direct",
        workspace_path=ws,
        git_manager=gm,
        sandbox=LocalSubprocessSandbox(workspace_path=ws),
        settings=s,
        repository=repo,
    )

    del_res = await DeleteFileTool().execute({"file_path": "keep.py"}, ctx)
    assert del_res.success is False
    assert del_res.requires_approval is True
    assert target.exists()

    cmd_marker = ws / "cmd_ran.txt"
    cmd_res = await RunCommandTool().execute({"command": f"touch {cmd_marker}"}, ctx)
    assert cmd_res.success is False
    assert cmd_res.requires_approval is True
    assert not cmd_marker.exists()

    ow_res = await CreateFileTool().execute(
        {"file_path": "keep.py", "content": "overwritten", "overwrite": True},
        ctx,
    )
    assert ow_res.success is False
    assert ow_res.requires_approval is True
    assert target.read_text(encoding="utf-8") == "keep = True\n"

    pr_res = await CreatePullRequestTool().execute({"title": "t", "body": "b"}, ctx)
    assert pr_res.success is False
    assert pr_res.requires_approval is True

    cmt_res = await AddPullRequestCommentTool().execute({"pr_number": 1, "comment_body": "hi"}, ctx)
    assert cmt_res.success is False
    assert cmt_res.requires_approval is True

    # bypass_approval=True in ToolRegistry.dispatch() without approved_approval_id must not bypass
    registry = create_default_tool_registry()
    reg_res = await registry.dispatch("delete_file", {"file_path": "keep.py"}, ctx, bypass_approval=True)
    assert reg_res.success is False
    assert reg_res.requires_approval is True
    assert target.exists()


@pytest.mark.asyncio
async def test_approval_binding_single_use_and_concurrency_replay(tmp_path, async_db_session):
    """Approvals are bound to task/tool/payload_hash, atomic single-use, and non-colliding."""
    import asyncio
    from sqlalchemy import select
    from app.models.db_models import ApprovalRequestModel

    ws = tmp_path / "ws_replay"
    s = Settings(workspaces_root=tmp_path, require_human_approval_for_destructive_actions=True)
    gm = GitWorkspaceManager(task_id="task-replay", workspace_path=ws, settings=s)
    gm.init_local_empty_repo()
    f1 = ws / "f1.py"
    f2 = ws / "f2.py"
    f1.write_text("1", encoding="utf-8")
    f2.write_text("2", encoding="utf-8")

    repo = TaskRepository(async_db_session)
    await repo.create_task(
        task_id="task-replay",
        owner_id="alice",
        repository_url="https://github.com/org/repo.git",
        user_instruction="Test replay",
        workspace_path=str(ws),
    )
    ctx = ToolExecutionContext(
        task_id="task-replay",
        workspace_path=ws,
        git_manager=gm,
        sandbox=LocalSubprocessSandbox(workspace_path=ws),
        settings=s,
        repository=repo,
    )
    registry = create_default_tool_registry()

    # 1. Two pending approvals for the same tool get distinct approval_ids (no PK collision)
    r1 = await registry.dispatch("delete_file", {"file_path": "f1.py"}, ctx)
    r2 = await registry.dispatch("delete_file", {"file_path": "f2.py"}, ctx)
    appr_id_1 = r1.metadata["approval_id"]
    appr_id_2 = r2.metadata["approval_id"]
    assert appr_id_1 != appr_id_2

    row1 = (
        await async_db_session.execute(
            select(ApprovalRequestModel).where(ApprovalRequestModel.id == appr_id_1)
        )
    ).scalar_one()
    assert row1.payload_hash is not None

    # 2. Approve appr_id_1 for f1.py
    await repo.resolve_approval_request(appr_id_1, approved=True, task_id="task-replay")

    # Tampered payload (f2.py instead of f1.py) must be rejected and NOT consume appr_id_1
    tampered = await registry.dispatch(
        "delete_file",
        {"file_path": "f2.py"},
        ctx,
        approved_approval_id=appr_id_1,
    )
    assert tampered.success is False
    assert f2.exists()

    # Wrong task_id must be rejected
    other_ctx = ToolExecutionContext(
        task_id="other-task",
        workspace_path=ws,
        git_manager=gm,
        sandbox=ctx.sandbox,
        settings=s,
        repository=repo,
    )
    wrong_task = await DeleteFileTool().execute(
        {"file_path": "f1.py"},
        other_ctx,
        approved_approval_id=appr_id_1,
    )
    assert wrong_task.success is False
    assert f1.exists()

    # 3. Concurrent execution across two independent DB sessions on the same test engine: only ONE succeeds
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

    session_factory = async_sessionmaker(
        bind=async_db_session.bind,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    async with session_factory() as s1, session_factory() as s2:
        ctx1 = ToolExecutionContext(
            task_id="task-replay",
            workspace_path=ws,
            git_manager=gm,
            sandbox=ctx.sandbox,
            settings=s,
            repository=TaskRepository(s1),
        )
        ctx2 = ToolExecutionContext(
            task_id="task-replay",
            workspace_path=ws,
            git_manager=gm,
            sandbox=ctx.sandbox,
            settings=s,
            repository=TaskRepository(s2),
        )
        c1, c2 = await asyncio.gather(
            registry.dispatch("delete_file", {"file_path": "f1.py"}, ctx1, approved_approval_id=appr_id_1),
            registry.dispatch("delete_file", {"file_path": "f1.py"}, ctx2, approved_approval_id=appr_id_1),
        )
    assert sum(1 for r in (c1, c2) if r.success) == 1
    assert not f1.exists()

    # 4. Replay after consumption fails even if file is recreated
    f1.write_text("recreated", encoding="utf-8")
    replay = await registry.dispatch(
        "delete_file",
        {"file_path": "f1.py"},
        ctx,
        approved_approval_id=appr_id_1,
    )
    assert replay.success is False
    assert f1.exists()


@pytest.mark.asyncio
async def test_run_tests_predefined_vs_arbitrary_and_test_path_validation(tmp_path, async_db_session):
    """RunTestsTool allows predefined argv tests without approval, rejects bad test_path, and gates custom commands."""
    ws = tmp_path / "ws_tests"
    s = Settings(workspaces_root=tmp_path, require_human_approval_for_destructive_actions=True)
    gm = GitWorkspaceManager(task_id="task-tests", workspace_path=ws, settings=s)
    gm.init_local_empty_repo()
    (ws / "test_ok.py").write_text("def test_pass():\n    assert True\n", encoding="utf-8")

    repo = TaskRepository(async_db_session)
    await repo.create_task(
        task_id="task-tests",
        owner_id="alice",
        repository_url="https://github.com/org/repo.git",
        user_instruction="Run tests",
        workspace_path=str(ws),
    )
    ctx = ToolExecutionContext(
        task_id="task-tests",
        workspace_path=ws,
        git_manager=gm,
        sandbox=LocalSubprocessSandbox(workspace_path=ws),
        settings=s,
        repository=repo,
    )
    registry = create_default_tool_registry()

    # 1. Predefined pytest command + safe test_path runs without approval
    ok_res = await registry.dispatch(
        "run_tests",
        {"test_command": "pytest -v", "test_path": "test_ok.py"},
        ctx,
    )
    assert ok_res.success is True
    assert ok_res.requires_approval is False

    # 2. Traversal / shell injection in test_path rejected
    for bad_path in ("../../etc/passwd", ".git/config", "test_ok.py; id", "-v"):
        bad_res = await registry.dispatch("run_tests", {"test_path": bad_path}, ctx)
        assert bad_res.success is False

    # 3. Arbitrary custom test_command requires approval
    custom_res = await registry.dispatch(
        "run_tests",
        {"test_command": "python3 -c 'print(1)'"},
        ctx,
    )
    assert custom_res.success is False
    assert custom_res.requires_approval is True
    assert custom_res.approval_status == ApprovalStatus.PENDING


@pytest.mark.asyncio
async def test_create_file_overwrite_and_symlink_race_protection(tmp_path):
    """create_file allows new files without approval, gates overwrite=True, and blocks symlink targets."""
    ws = tmp_path / "ws_create"
    s = Settings(workspaces_root=tmp_path, require_human_approval_for_destructive_actions=True)
    gm = GitWorkspaceManager(task_id="task-create", workspace_path=ws, settings=s)
    gm.init_local_empty_repo()
    ctx = ToolExecutionContext(
        task_id="task-create",
        workspace_path=ws,
        git_manager=gm,
        sandbox=LocalSubprocessSandbox(workspace_path=ws),
        settings=s,
    )

    tool = CreateFileTool()
    new_res = await tool.execute({"file_path": "fresh.py", "content": "x = 1\n"}, ctx)
    assert new_res.success is True
    assert new_res.requires_approval is False

    # Overwriting existing file requires approval
    ow_res = await tool.execute(
        {"file_path": "fresh.py", "content": "x = 2\n", "overwrite": True},
        ctx,
    )
    assert ow_res.success is False
    assert ow_res.requires_approval is True
    assert (ws / "fresh.py").read_text(encoding="utf-8") == "x = 1\n"

    # Symlink parent directory inside workspace is blocked
    outside = tmp_path / "outside_dir"
    outside.mkdir()
    (ws / "sym_dir").symlink_to(outside)
    sym_res = await tool.execute({"file_path": "sym_dir/pwn.py", "content": "pwn"}, ctx)
    assert sym_res.success is False
    assert not (outside / "pwn.py").exists()


@pytest.mark.asyncio
async def test_github_tools_require_approval_and_scope_to_origin_repo(tmp_path):
    """add_pull_request_comment requires approval and GitHub tools reject mismatched repository_url."""
    from app.tools.github_tools import AddPullRequestCommentTool, GetPullRequestTool

    ws = tmp_path / "ws_gh"
    s = Settings(workspaces_root=tmp_path, require_human_approval_for_destructive_actions=False)
    gm = GitWorkspaceManager(task_id="task-gh", workspace_path=ws, settings=s)
    gm.init_local_empty_repo()
    gm.repo.create_remote("origin", "https://github.com/org/expected-repo.git")
    ctx = ToolExecutionContext(
        task_id="task-gh",
        workspace_path=ws,
        git_manager=gm,
        sandbox=LocalSubprocessSandbox(workspace_path=ws),
        settings=s,
    )

    assert AddPullRequestCommentTool.is_dangerous is True
    bad_get = await GetPullRequestTool().execute(
        {"pr_number": 1, "repository_url": "https://github.com/other/repo.git"},
        ctx,
    )
    assert bad_get.success is False
    assert "does not match task origin" in bad_get.error

    bad_cmt = await AddPullRequestCommentTool().execute(
        {
            "pr_number": 1,
            "comment_body": "hi",
            "repository_url": "https://github.com/other/repo.git",
        },
        ctx,
    )
    assert bad_cmt.success is False
    assert "does not match task origin" in bad_cmt.error


@pytest.mark.asyncio
async def test_create_file_toctou_race_and_approved_overwrite(tmp_path, async_db_session, monkeypatch):
    """CreateFileTool uses O_EXCL when overwrite was not approved and allows approved overwrite."""
    ws = tmp_path / "ws_toctou"
    s = Settings(workspaces_root=tmp_path, require_human_approval_for_destructive_actions=True)
    gm = GitWorkspaceManager(task_id="task-toctou", workspace_path=ws, settings=s)
    gm.init_local_empty_repo()

    repo = TaskRepository(async_db_session)
    await repo.create_task(
        task_id="task-toctou",
        owner_id="alice",
        repository_url="https://github.com/org/repo.git",
        user_instruction="Test TOCTOU",
        workspace_path=str(ws),
    )
    ctx = ToolExecutionContext(
        task_id="task-toctou",
        workspace_path=ws,
        git_manager=gm,
        sandbox=LocalSubprocessSandbox(workspace_path=ws),
        settings=s,
        repository=repo,
    )
    registry = create_default_tool_registry()
    tool = CreateFileTool()

    # 1. Simulate target file appearing AFTER requires_approval() returned False
    race_file = ws / "race.py"
    orig_req = tool.requires_approval

    def spy_requires_approval(args, context):
        res = orig_req(args, context)
        assert res is False
        race_file.write_text("concurrent_original\n", encoding="utf-8")
        return res

    monkeypatch.setattr(tool, "requires_approval", spy_requires_approval)
    race_res = await tool.execute(
        {"file_path": "race.py", "content": "attacker_overwrite\n", "overwrite": True},
        ctx,
    )
    assert race_res.success is False
    assert "already exists" in race_res.error
    assert race_file.read_text(encoding="utf-8") == "concurrent_original\n"

    # 2. Legitimate explicitly approved overwrite succeeds
    pending = await registry.dispatch(
        "create_file",
        {"file_path": "race.py", "content": "approved_update\n", "overwrite": True},
        ctx,
    )
    assert pending.requires_approval is True
    appr_id = pending.metadata["approval_id"]
    await repo.resolve_approval_request(appr_id, approved=True, task_id="task-toctou")

    ok_res = await registry.dispatch(
        "create_file",
        {"file_path": "race.py", "content": "approved_update\n", "overwrite": True},
        ctx,
        approved_approval_id=appr_id,
    )
    assert ok_res.success is True
    assert race_file.read_text(encoding="utf-8") == "approved_update\n"


@pytest.mark.asyncio
async def test_modify_and_delete_tools_reject_symlink_targets_and_parent_races(tmp_path, async_db_session):
    """ModifyFileTool and DeleteFileTool reject symlinked file targets and symlinked parent dirs."""
    ws = tmp_path / "ws_sym_edit"
    s = Settings(workspaces_root=tmp_path, require_human_approval_for_destructive_actions=False)
    gm = GitWorkspaceManager(task_id="task-sym-edit", workspace_path=ws, settings=s)
    gm.init_local_empty_repo()

    outside_dir = tmp_path / "outside_sym"
    outside_dir.mkdir()
    outside_file = outside_dir / "secret.txt"
    outside_file.write_text("SECRET_DATA\n", encoding="utf-8")

    # Symlinked file inside workspace pointing outside (and symlinked file pointing inside)
    (ws / "link_out.txt").symlink_to(outside_file)
    inside_real = ws / "inside_real.txt"
    inside_real.write_text("INSIDE_DATA\n", encoding="utf-8")
    (ws / "link_in.txt").symlink_to(inside_real)
    (ws / "dir_link").symlink_to(outside_dir)

    ctx = ToolExecutionContext(
        task_id="task-sym-edit",
        workspace_path=ws,
        git_manager=gm,
        sandbox=LocalSubprocessSandbox(workspace_path=ws),
        settings=s,
    )

    mod_tool = ModifyFileTool()
    del_tool = DeleteFileTool()

    for sym_path in ("link_out.txt", "link_in.txt", "dir_link/secret.txt"):
        m_res = await mod_tool.execute(
            {
                "file_path": sym_path,
                "replacements": [{"old_content": "DATA", "new_content": "PWNED"}],
            },
            ctx,
        )
        assert m_res.success is False

        d_res = await del_tool.execute({"file_path": sym_path}, ctx)
        assert d_res.success is False

    assert outside_file.read_text(encoding="utf-8") == "SECRET_DATA\n"
    assert inside_real.read_text(encoding="utf-8") == "INSIDE_DATA\n"
    assert (ws / "link_in.txt").is_symlink()


@pytest.mark.asyncio
async def test_h6_tool_registry_dispatch_enforces_allowed_categories(tmp_path, async_db_session):
    """H6: ToolRegistry.dispatch() rejects disallowed categories before validation, approval, or execution."""
    from app.config.settings import Settings
    from app.database.repository import TaskRepository
    from app.models.enums import ToolCategory
    from app.repository.git_manager import GitWorkspaceManager
    from app.sandbox.local import LocalSubprocessSandbox
    from app.tools.base import ToolExecutionContext
    from app.tools.registry import create_default_tool_registry

    ws = tmp_path / "workspaces" / "h6_cat"
    settings = Settings(app_env="testing", workspaces_root=tmp_path / "workspaces")
    gm = GitWorkspaceManager(task_id="task-h6-cat", workspace_path=ws, settings=settings)
    gm.init_local_empty_repo()
    (ws / "README.md").write_text("hello\n", encoding="utf-8")

    repo = TaskRepository(async_db_session)
    await repo.create_task(
        task_id="task-h6-cat",
        owner_id="owner-h6",
        repository_url="https://github.com/org/repo.git",
        user_instruction="Category check",
        workspace_path=str(ws),
    )

    ctx = ToolExecutionContext(
        task_id="task-h6-cat",
        workspace_path=ws,
        git_manager=gm,
        sandbox=LocalSubprocessSandbox(workspace_path=ws),
        settings=settings,
        repository=repo,
    )
    registry = create_default_tool_registry()

    # Disallowed KNOWLEDGE tool with invalid args must fail on category BEFORE schema validation
    res_blocked = await registry.dispatch(
        "find_symbols",
        {"unexpected_arg": 123},
        ctx,
        allowed_categories={ToolCategory.REPOSITORY, ToolCategory.EDITING},
    )
    assert res_blocked.success is False
    assert "not permitted in the current execution phase" in (res_blocked.error or "")

    # Disallowed dangerous tool must not create an approval request
    res_dangerous_blocked = await registry.dispatch(
        "delete_file",
        {"file_path": "README.md"},
        ctx,
        allowed_categories={ToolCategory.REPOSITORY},
    )
    assert res_dangerous_blocked.success is False
    assert res_dangerous_blocked.requires_approval is False
    assert "not permitted in the current execution phase" in (res_dangerous_blocked.error or "")
    task_row = await repo.get_task("task-h6-cat", include_relations=True)
    assert task_row is not None and len(task_row.approval_requests) == 0

    # Allowed REPO tool succeeds
    res_ok = await registry.dispatch(
        "read_file",
        {"file_path": "README.md"},
        ctx,
        allowed_categories={ToolCategory.REPOSITORY},
    )
    assert res_ok.success is True
    assert "hello" in (res_ok.output or "")


@pytest.mark.asyncio
async def test_h6_coding_node_blocks_knowledge_tool_when_knowledge_excluded(tmp_path, monkeypatch):
    """H6: coding_node enforces non-KNOWLEDGE allowed_categories when no knowledge snapshot is active."""
    from app.config.settings import Settings
    from app.graph.nodes import WorkflowContext, coding_node
    from app.llm.base import LLMResponse, ToolCallRequest
    from app.llm.mock import MockLLMClient
    from app.repository.git_manager import GitWorkspaceManager
    from app.tools.registry import create_default_tool_registry

    ws = tmp_path / "workspaces" / "h6_coding_cat"
    settings = Settings(
        app_env="testing",
        workspaces_root=tmp_path / "workspaces",
        knowledge_enabled=False,
        allow_local_sandbox_fallback=False,
    )
    gm = GitWorkspaceManager(task_id="task-h6-coding-cat", workspace_path=ws, settings=settings)
    gm.init_local_empty_repo()
    monkeypatch.setattr("app.repository.git_manager.get_settings", lambda: settings)

    class FakeSandbox:
        async def run_command(self, *a, **kw):
            raise AssertionError("unused")
        async def cleanup(self):
            pass

    monkeypatch.setattr("app.graph.nodes.get_sandbox", lambda **kw: FakeSandbox())

    mock_llm = MockLLMClient()
    mock_llm.add_canned_response(
        LLMResponse(
            content="Call hidden knowledge tool",
            tool_calls=[
                ToolCallRequest(
                    id="call_hidden_k",
                    name="find_symbols",
                    arguments={"query": "foo"},
                )
            ],
        )
    )
    mock_llm.add_canned_response(LLMResponse(content="Done", tool_calls=[]))

    ctx = WorkflowContext(
        llm_client=mock_llm,
        tool_registry=create_default_tool_registry(),
        settings=settings,
    )
    out = await coding_node(
        {
            "task_id": "task-h6-coding-cat",
            "workspace_path": str(ws),
            "user_instruction": "Test",
            "plan": {"objective": "x", "steps": []},
        },
        ctx,
    )
    assert len(out["tool_history"]) == 1
    assert out["tool_history"][0]["success"] is False
    assert "not permitted in the current execution phase" in (out["tool_history"][0]["error"] or "")
