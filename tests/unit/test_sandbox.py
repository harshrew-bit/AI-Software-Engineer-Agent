"""Unit tests for Sandbox execution, policies, and isolation."""

import logging
import pytest
from pydantic import SecretStr, ValidationError
from app.api.auth import hash_api_credential
from app.config.settings import ProvisionedCredential, Settings
from app.sandbox.docker import DockerSandbox
from app.sandbox.factory import SandboxUnavailableError, get_sandbox, is_docker_available
from app.sandbox.local import LocalSubprocessSandbox
from app.sandbox.policies import (
    sanitize_environment,
    truncate_output,
    validate_command_safety,
)


def test_sanitize_environment():
    """Verify that sensitive host API keys and database credentials are excluded."""
    dirty_env = {
        "GEMINI_API_KEY": "test-gemini-api-key",
        "GITHUB_TOKEN": "ghp_super_secret_token",
        "DATABASE_URL": "postgresql://user:pass@host/db",
        "AWS_SECRET_ACCESS_KEY": "secret_aws",
        "CUSTOM_VAR": "safe_value",
    }
    cleaned = sanitize_environment(dirty_env)

    assert "GEMINI_API_KEY" not in cleaned
    assert "GITHUB_TOKEN" not in cleaned
    assert "DATABASE_URL" not in cleaned
    assert "AWS_SECRET_ACCESS_KEY" not in cleaned
    assert cleaned.get("CUSTOM_VAR") == "safe_value"
    assert cleaned.get("PYTHONUNBUFFERED") == "1"


def test_validate_command_safety():
    """Verify that dangerous patterns raise ValueError."""
    with pytest.raises(ValueError, match="forbidden pattern"):
        validate_command_safety("shutdown -h now")

    with pytest.raises(ValueError, match="forbidden pattern"):
        validate_command_safety("rm -rf /")

    with pytest.raises(ValueError, match="forbidden pattern"):
        validate_command_safety(":(){ :|:& };:")

    # Safe commands should not raise
    validate_command_safety("pytest tests/ -v")
    validate_command_safety("python -m unittest")


def test_truncate_output():
    """Test output length truncation."""
    short_text = "Standard output line"
    assert truncate_output(short_text, max_bytes=100) == short_text

    long_text = "A" * 500
    truncated = truncate_output(long_text, max_bytes=100)
    assert len(truncated) < 500
    assert "Output truncated by Sandbox Guard" in truncated


@pytest.mark.asyncio
async def test_local_subprocess_sandbox_success(tmp_path):
    """Test standard successful command execution."""
    sandbox = LocalSubprocessSandbox(workspace_path=tmp_path)
    result = await sandbox.run_command("python3 -c \"print('Hello from Sandbox')\"")

    assert result.is_success is True
    assert result.exit_code == 0
    assert "Hello from Sandbox" in result.stdout
    assert result.timed_out is False
    assert result.execution_time_ms > 0


@pytest.mark.asyncio
async def test_local_subprocess_sandbox_failure(tmp_path):
    """Test non-zero exit code capture."""
    sandbox = LocalSubprocessSandbox(workspace_path=tmp_path)
    result = await sandbox.run_command("python3 -c \"import sys; sys.exit(42)\"")

    assert result.is_success is False
    assert result.exit_code == 42


@pytest.mark.asyncio
async def test_local_subprocess_sandbox_timeout(tmp_path):
    """Test hard timeout enforcement."""
    sandbox = LocalSubprocessSandbox(workspace_path=tmp_path)
    result = await sandbox.run_command(
        "python3 -c \"import time; time.sleep(5)\"",
        timeout_seconds=1,
    )

    assert result.is_success is False
    assert result.timed_out is True
    assert result.exit_code == 124
    assert "timed out after 1 seconds" in result.stderr


@pytest.mark.asyncio
async def test_local_subprocess_sandbox_working_dir_escape(tmp_path):
    """Test rejection of working_dir outside workspace."""
    sandbox = LocalSubprocessSandbox(workspace_path=tmp_path)
    result = await sandbox.run_command("ls", working_dir="../../")

    assert result.is_success is False
    assert "escapes workspace boundary" in result.stderr


def test_sanitize_environment_blocks_path_loader_git_and_startup_overrides(monkeypatch):
    """Verify PATH, loader vars, Git overrides, and shell/Python startup vars cannot be injected."""
    monkeypatch.setenv("PATH", "/usr/local/bin:/usr/bin:/bin")
    dirty_env = {
        "PATH": "/tmp/evil_bin",
        "path": "/tmp/evil_bin_lower",
        "LD_PRELOAD": "/tmp/evil.so",
        "LD_LIBRARY_PATH": "/tmp/evil_lib",
        "DYLD_INSERT_LIBRARIES": "/tmp/evil.dylib",
        "DYLD_LIBRARY_PATH": "/tmp/evil_dylib",
        "PYTHONPATH": "/tmp/evil_py",
        "PYTHONSTARTUP": "/tmp/evil_startup.py",
        "PYTHONHOME": "/tmp/evil_pyhome",
        "BASH_ENV": "/tmp/evil_bash.sh",
        "ENV": "/tmp/evil_sh.sh",
        "ZDOTDIR": "/tmp/evil_zsh",
        "IFS": ":",
        "GIT_SSH_COMMAND": "evil_cmd",
        "GIT_ASKPASS": "/tmp/evil_askpass",
        "GIT_EXEC_PATH": "/tmp/evil_git",
        "GIT_CONFIG_PARAMETERS": "'core.fsmonitor=evil'",
        "GIT_EXTERNAL_DIFF": "/tmp/evil_diff",
        "SSH_ASKPASS": "/tmp/evil_ssh_askpass",
        "CUSTOM_VAR": "safe_value",
    }
    cleaned = sanitize_environment(dirty_env)

    assert "/tmp/evil_bin" not in cleaned["PATH"]
    assert cleaned["PATH"].endswith("/usr/local/bin:/usr/bin:/bin")
    for blocked in (
        "path",
        "LD_PRELOAD",
        "LD_LIBRARY_PATH",
        "DYLD_INSERT_LIBRARIES",
        "DYLD_LIBRARY_PATH",
        "PYTHONPATH",
        "PYTHONSTARTUP",
        "PYTHONHOME",
        "BASH_ENV",
        "ENV",
        "ZDOTDIR",
        "IFS",
        "GIT_SSH_COMMAND",
        "GIT_ASKPASS",
        "GIT_EXEC_PATH",
        "GIT_CONFIG_PARAMETERS",
        "GIT_EXTERNAL_DIFF",
        "SSH_ASKPASS",
    ):
        assert blocked not in cleaned
    assert cleaned.get("CUSTOM_VAR") == "safe_value"


def _valid_prod_auth_kwargs() -> dict:
    return {
        "debug": False,
        "auth_secret_key": SecretStr("prod-test-secret-0123456789abcdef0123456789abcdef"),
        "api_credentials": [
            ProvisionedCredential(
                principal_id="prod-user",
                secret_hash=hash_api_credential("prod-secret", iterations=100_000),
            )
        ],
    }


def test_sandbox_factory_docker_available(monkeypatch, tmp_path):
    """When Docker is available, factory returns DockerSandbox in any environment."""
    monkeypatch.setattr("app.sandbox.factory.is_docker_available", lambda: True)
    prod_settings = Settings(
        app_env="production",
        workspaces_root=tmp_path / "workspaces",
        database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
        **_valid_prod_auth_kwargs(),
    )
    sandbox = get_sandbox(workspace_path=tmp_path, settings=prod_settings)
    assert isinstance(sandbox, DockerSandbox)


def test_sandbox_factory_fails_closed_in_production_when_docker_unavailable(monkeypatch, tmp_path):
    """Production must fail closed when Docker is unavailable."""
    monkeypatch.setattr("app.sandbox.factory.is_docker_available", lambda: False)
    prod_settings = Settings(
        app_env="production",
        workspaces_root=tmp_path / "workspaces",
        database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
        **_valid_prod_auth_kwargs(),
    )
    with pytest.raises(SandboxUnavailableError, match="Docker daemon is unavailable"):
        get_sandbox(workspace_path=tmp_path, settings=prod_settings)


def test_sandbox_factory_fails_closed_in_development_by_default(monkeypatch, tmp_path):
    """Development must fail closed when Docker is unavailable and fallback is disabled."""
    monkeypatch.setattr("app.sandbox.factory.is_docker_available", lambda: False)
    dev_settings = Settings(
        app_env="development",
        allow_local_sandbox_fallback=False,
        workspaces_root=tmp_path / "workspaces",
        database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
    )
    with pytest.raises(SandboxUnavailableError, match="local subprocess fallback is disabled"):
        get_sandbox(workspace_path=tmp_path, settings=dev_settings)

    with pytest.raises(SandboxUnavailableError, match="local subprocess fallback is not permitted"):
        get_sandbox(workspace_path=tmp_path, prefer_docker=False, settings=dev_settings)


def test_sandbox_factory_explicit_development_opt_in_with_warning(monkeypatch, tmp_path, caplog):
    """Explicit development opt-in allows LocalSubprocessSandbox and emits a security warning."""
    monkeypatch.setattr("app.sandbox.factory.is_docker_available", lambda: False)
    dev_settings = Settings(
        app_env="development",
        allow_local_sandbox_fallback=True,
        workspaces_root=tmp_path / "workspaces",
        database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
    )
    with caplog.at_level(logging.WARNING, logger="app.sandbox.factory"):
        sandbox = get_sandbox(workspace_path=tmp_path, prefer_docker=False, settings=dev_settings)

    assert isinstance(sandbox, LocalSubprocessSandbox)
    assert any("SECURITY WARNING" in rec.message for rec in caplog.records)


def test_sandbox_settings_reject_unsafe_or_conflicting_config(tmp_path):
    """Invalid or conflicting sandbox configurations are rejected at validation time."""
    with pytest.raises(ValidationError, match="allow_local_sandbox_fallback"):
        Settings(
            app_env="production",
            allow_local_sandbox_fallback=True,
            workspaces_root=tmp_path / "workspaces",
            database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
        )

    with pytest.raises(ValidationError, match="allow_local_sandbox_fallback"):
        Settings(
            app_env="testing",
            allow_local_sandbox_fallback=True,
            workspaces_root=tmp_path / "workspaces",
            database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
        )

    with pytest.raises(ValidationError, match="require_docker_sandbox"):
        Settings(
            app_env="production",
            require_docker_sandbox=False,
            workspaces_root=tmp_path / "workspaces",
            database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
        )

    with pytest.raises(ValidationError, match="Conflicting sandbox configuration"):
        Settings(
            app_env="development",
            require_docker_sandbox=False,
            allow_local_sandbox_fallback=False,
            workspaces_root=tmp_path / "workspaces",
            database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
        )


def test_docker_sandbox_mounts_git_readonly_and_rejects_symlink(monkeypatch, tmp_path):
    """DockerSandbox adds nested ro mount for .git dir, omits when absent, and rejects symlinked .git."""
    captured_volumes = []

    class _FakeContainer:
        id = "fake_container_123456"
        status = "running"

    class _FakeContainers:
        def run(self, **kwargs):
            captured_volumes.append(kwargs["volumes"])
            return _FakeContainer()

        def get(self, cid):
            return _FakeContainer()

    class _FakeClient:
        containers = _FakeContainers()

    # 1. Workspace with real .git directory -> nested ro mount
    ws_git = tmp_path / "ws_git"
    (ws_git / ".git").mkdir(parents=True)
    sb_git = DockerSandbox(workspace_path=ws_git)
    monkeypatch.setattr(sb_git, "_get_docker_client", lambda: _FakeClient())
    sb_git._ensure_container_running()
    assert captured_volumes[-1][str(ws_git.resolve())] == {"bind": "/workspace", "mode": "rw"}
    assert captured_volumes[-1][str((ws_git / ".git").resolve())] == {
        "bind": "/workspace/.git",
        "mode": "ro",
    }

    # 2. Non-git workspace -> only /workspace rw mount (no .git created)
    ws_plain = tmp_path / "ws_plain"
    ws_plain.mkdir()
    sb_plain = DockerSandbox(workspace_path=ws_plain)
    monkeypatch.setattr(sb_plain, "_get_docker_client", lambda: _FakeClient())
    sb_plain._ensure_container_running()
    assert list(captured_volumes[-1].keys()) == [str(ws_plain.resolve())]
    assert not (ws_plain / ".git").exists()

    # 3. Symlinked .git -> rejected before container creation
    ws_sym = tmp_path / "ws_sym"
    ws_sym.mkdir()
    target_dir = tmp_path / "outside_git"
    target_dir.mkdir()
    (ws_sym / ".git").symlink_to(target_dir)
    sb_sym = DockerSandbox(workspace_path=ws_sym)
    monkeypatch.setattr(sb_sym, "_get_docker_client", lambda: _FakeClient())
    with pytest.raises(ValueError, match="Unsafe .git entry"):
        sb_sym._ensure_container_running()


@pytest.mark.asyncio
@pytest.mark.skipif(not is_docker_available(), reason="Docker daemon unavailable")
async def test_docker_sandbox_runtime_git_readonly_isolation(tmp_path):
    """Live Docker container cannot write .git/, write via symlink, or rename/delete .git/."""
    from app.repository.git_manager import GitWorkspaceManager

    ws = tmp_path / "docker_git_ws"
    GitWorkspaceManager(
        task_id="docker-ro-test",
        workspace_path=ws,
        settings=Settings(workspaces_root=tmp_path),
    ).init_local_empty_repo()
    sandbox = DockerSandbox(workspace_path=ws)
    try:
        res_write = await sandbox.run_command("echo '[core]' >> /workspace/.git/config")
        assert res_write.is_success is False

        res_sym = await sandbox.run_command(
            "ln -s /workspace/.git/config /workspace/evil_cfg && echo x >> /workspace/evil_cfg"
        )
        assert res_sym.is_success is False

        res_mv = await sandbox.run_command("mv /workspace/.git /workspace/.git.bak")
        assert res_mv.is_success is False

        res_ok = await sandbox.run_command("echo 'ok' > /workspace/normal.txt")
        assert res_ok.is_success is True
        assert (ws / "normal.txt").read_text().strip() == "ok"
    finally:
        await sandbox.cleanup()


# ---------------------------------------------------------------------------
# H3: Docker Cleanup, Process-Tree Termination, & Workspace Containment Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_docker_sandbox_cleanup_on_cancel_startup_exec_caller_and_race(tmp_path):
    """H3: DockerSandbox cleans up on startup/exec cancellation, caller cancellation, repeated calls, and startup races."""
    import asyncio
    import threading
    from unittest.mock import MagicMock

    # 1. Cancellation during container startup + startup/cleanup race removes superseded container
    ws = tmp_path / "ws_docker_race"
    ws.mkdir()
    sandbox = DockerSandbox(workspace_path=ws)

    startup_entered = threading.Event()
    release_startup = threading.Event()
    removed_ids: list[str] = []

    mock_container = MagicMock()
    mock_container.id = "cid_startup_race_123456"
    mock_container.status = "running"

    def fake_remove(force=True):
        removed_ids.append(mock_container.id)

    mock_container.remove.side_effect = fake_remove

    mock_client = MagicMock()

    def gated_run(**kwargs):
        startup_entered.set()
        release_startup.wait(timeout=5.0)
        return mock_container

    mock_client.containers.run.side_effect = gated_run
    mock_client.containers.get.return_value = mock_container
    sandbox._docker_client = mock_client

    cmd_task = asyncio.create_task(sandbox.run_command("echo hi"))
    while not startup_entered.is_set():
        await asyncio.sleep(0.01)

    # Cancel run_command while containers.run() is still blocked in worker thread
    cmd_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cmd_task

    # Now let containers.run() return -> _ensure_container_running must immediately remove it
    release_startup.set()
    for _ in range(100):
        if removed_ids:
            break
        await asyncio.sleep(0.01)

    assert removed_ids == ["cid_startup_race_123456"]
    assert sandbox.container_id is None

    # 2. Cancellation during exec_run triggers cleanup and removes container
    sandbox2 = DockerSandbox(workspace_path=ws)
    removed_ids_2: list[str] = []
    exec_entered = threading.Event()
    release_exec = threading.Event()

    mock_container2 = MagicMock()
    mock_container2.id = "cid_exec_cancel_123456"
    mock_container2.status = "running"
    mock_container2.exec_run.side_effect = lambda **kw: (
        exec_entered.set(),
        release_exec.wait(timeout=5.0),
        MagicMock(exit_code=0, output=(b"", b"")),
    )[2]
    mock_container2.remove.side_effect = lambda force=True: removed_ids_2.append(mock_container2.id)

    mock_client2 = MagicMock()
    mock_client2.containers.run.return_value = mock_container2
    mock_client2.containers.get.return_value = mock_container2
    sandbox2._docker_client = mock_client2

    exec_task = asyncio.create_task(sandbox2.run_command("sleep 10"))
    while not exec_entered.is_set():
        await asyncio.sleep(0.01)

    exec_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await exec_task

    release_exec.set()
    assert removed_ids_2 == ["cid_exec_cancel_123456"]
    assert sandbox2.container_id is None

    # Repeated cleanup is safe
    await sandbox2.cleanup()
    await sandbox2.cleanup()
    assert len(removed_ids_2) == 1

    # 3. Cancelling a caller of cleanup() does not abort removal
    sandbox3 = DockerSandbox(workspace_path=ws)
    sandbox3.container_id = "cid_caller_cancel_123456"
    rm_entered = threading.Event()
    release_rm = threading.Event()
    removed_ids_3: list[str] = []

    mock_container3 = MagicMock()
    mock_container3.id = "cid_caller_cancel_123456"
    mock_container3.remove.side_effect = lambda force=True: (
        rm_entered.set(),
        release_rm.wait(timeout=5.0),
        removed_ids_3.append(mock_container3.id),
    )
    mock_client3 = MagicMock()
    mock_client3.containers.get.return_value = mock_container3
    sandbox3._docker_client = mock_client3

    cleanup_caller = asyncio.create_task(sandbox3.cleanup(timeout_seconds=5.0))
    while not rm_entered.is_set():
        await asyncio.sleep(0.01)

    cleanup_caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cleanup_caller

    release_rm.set()
    assert sandbox3._cleanup_task is not None
    await asyncio.wait_for(sandbox3._cleanup_task, timeout=2.0)
    assert removed_ids_3 == ["cid_caller_cancel_123456"]
    assert sandbox3.container_id is None


@pytest.mark.asyncio
async def test_nodes_always_cleanup_sandbox_on_completion_and_failure(tmp_path, monkeypatch):
    """H3: coding_node and testing_node always call sandbox.cleanup() in finally."""
    from unittest.mock import AsyncMock, MagicMock
    from app.graph.nodes import WorkflowContext, coding_node, testing_node
    from app.llm.mock import MockLLMClient
    from app.repository.git_manager import GitWorkspaceManager
    from app.tools.registry import create_default_tool_registry
    from app.config.settings import Settings

    ws = tmp_path / "workspaces" / "ws_node_cleanup"
    settings = Settings(app_env="testing", workspaces_root=tmp_path / "workspaces")
    gm = GitWorkspaceManager(task_id="task-node-clean", workspace_path=ws, settings=settings)
    gm.init_local_empty_repo()

    cleanup_calls = 0

    class SpySandbox:
        async def run_command(self, *args, **kwargs):
            raise RuntimeError("boom during command")

        async def cleanup(self):
            nonlocal cleanup_calls
            cleanup_calls += 1

    monkeypatch.setattr("app.graph.nodes.get_sandbox", lambda **kw: SpySandbox())
    monkeypatch.setattr("app.repository.git_manager.get_settings", lambda: settings)

    # 1. coding_node cleans up on normal completion
    ctx_ok = WorkflowContext(
        llm_client=MockLLMClient(default_response="done"),
        tool_registry=create_default_tool_registry(),
        settings=settings,
    )
    await coding_node(
        {
            "task_id": "task-node-clean",
            "workspace_path": str(ws),
            "user_instruction": "Do nothing",
            "plan": {"objective": "x", "steps": []},
        },
        ctx_ok,
    )
    assert cleanup_calls == 1

    # 2. coding_node cleans up even when LLM raises
    failing_llm = MagicMock()
    failing_llm.generate = AsyncMock(side_effect=RuntimeError("llm boom"))
    ctx_fail = WorkflowContext(
        llm_client=failing_llm,
        tool_registry=create_default_tool_registry(),
        settings=settings,
    )
    with pytest.raises(RuntimeError, match="llm boom"):
        await coding_node(
            {
                "task_id": "task-node-clean",
                "workspace_path": str(ws),
                "user_instruction": "Fail",
                "plan": {"objective": "x", "steps": []},
            },
            ctx_fail,
        )
    assert cleanup_calls == 2

    # 3. testing_node cleans up on completion/failure
    await testing_node(
        {
            "task_id": "task-node-clean",
            "workspace_path": str(ws),
            "detected_test_command": "pytest -v",
            "test_results": [],
        },
        ctx_ok,
    )
    assert cleanup_calls == 3


@pytest.mark.asyncio
async def test_local_subprocess_kills_entire_process_group_on_timeout_and_cancel(tmp_path):
    """H3: Timeout and cancellation kill both parent and spawned child processes."""
    import asyncio
    import os
    import sys

    def _is_alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    sandbox = LocalSubprocessSandbox(workspace_path=tmp_path)

    # 1. Timeout kills parent and grandchild
    pid_file_to = tmp_path / "child_to.pid"
    script_to = (
        "import subprocess, sys, time; "
        f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
        f"open({str(pid_file_to)!r}, 'w').write(str(p.pid)); "
        "time.sleep(30)"
    )
    res = await sandbox.run_command([sys.executable, "-c", script_to], timeout_seconds=1)
    assert res.timed_out is True
    assert res.exit_code == 124
    child_pid_to = int(pid_file_to.read_text().strip())
    for _ in range(50):
        if not _is_alive(child_pid_to):
            break
        await asyncio.sleep(0.05)
    assert not _is_alive(child_pid_to)

    # 2. Cancellation kills parent and grandchild
    pid_file_cancel = tmp_path / "child_cancel.pid"
    script_cancel = (
        "import subprocess, sys, time; "
        f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
        f"open({str(pid_file_cancel)!r}, 'w').write(str(p.pid)); "
        "time.sleep(30)"
    )
    task = asyncio.create_task(
        sandbox.run_command([sys.executable, "-c", script_cancel], timeout_seconds=30)
    )
    for _ in range(100):
        if pid_file_cancel.exists() and pid_file_cancel.read_text().strip():
            break
        await asyncio.sleep(0.02)
    child_pid_cancel = int(pid_file_cancel.read_text().strip())
    assert _is_alive(child_pid_cancel)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    for _ in range(50):
        if not _is_alive(child_pid_cancel):
            break
        await asyncio.sleep(0.05)
    assert not _is_alive(child_pid_cancel)


def test_workspace_service_containment_and_validation(tmp_path):
    """H3: WorkspaceService rejects traversal/malformed task IDs and allows valid IDs inside root."""
    from app.services.workspace_service import WorkspaceService

    root = tmp_path / "workspaces"
    outside_target = tmp_path / "outside_dir"
    outside_target.mkdir()
    (outside_target / "keep.txt").write_text("do not delete")

    ws_svc = WorkspaceService(root_dir=root)

    for bad_id in ["../outside_dir", "../../etc", "/etc/passwd", "", "   ", "a/b", "bad\\id", "task\x00id", "."]:
        with pytest.raises(ValueError):
            ws_svc.get_task_workspace_path(bad_id)
        with pytest.raises(ValueError):
            ws_svc.purge_workspace(bad_id)

    assert (outside_target / "keep.txt").exists()

    valid_path = ws_svc.allocate_workspace("task_0123456789")
    assert valid_path.is_dir()
    assert valid_path.is_relative_to(root.resolve())
    ws_svc.purge_workspace("task_0123456789")
    assert not valid_path.exists()


@pytest.mark.asyncio
async def test_local_subprocess_kills_sigterm_ignoring_grandchild_when_parent_exits(tmp_path):
    """H3: Even if parent exits on SIGTERM, a SIGTERM-ignoring grandchild is killed via SIGKILL."""
    import asyncio
    import os
    import sys

    def _is_alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    sandbox = LocalSubprocessSandbox(workspace_path=tmp_path)

    # Grandchild ignores SIGTERM; parent exits immediately on SIGTERM.
    grandchild_code = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)"
    parent_script_template = (
        "import signal, subprocess, sys, time; "
        "signal.signal(signal.SIGTERM, lambda *a: sys.exit(0)); "
        f"p = subprocess.Popen([sys.executable, '-c', {grandchild_code!r}]); "
        "open({pid_file!r}, 'w').write(str(p.pid)); "
        "time.sleep(30)"
    )

    # 1. Timeout
    pid_file_to = tmp_path / "sigign_to.pid"
    res = await sandbox.run_command(
        [sys.executable, "-c", parent_script_template.format(pid_file=str(pid_file_to))],
        timeout_seconds=1,
    )
    assert res.timed_out is True
    assert res.exit_code == 124
    gc_pid_to = int(pid_file_to.read_text().strip())
    for _ in range(50):
        if not _is_alive(gc_pid_to):
            break
        await asyncio.sleep(0.05)
    assert not _is_alive(gc_pid_to)

    # 2. Cancellation
    pid_file_cancel = tmp_path / "sigign_cancel.pid"
    task = asyncio.create_task(
        sandbox.run_command(
            [sys.executable, "-c", parent_script_template.format(pid_file=str(pid_file_cancel))],
            timeout_seconds=30,
        )
    )
    for _ in range(100):
        if pid_file_cancel.exists() and pid_file_cancel.read_text().strip():
            break
        await asyncio.sleep(0.02)
    gc_pid_cancel = int(pid_file_cancel.read_text().strip())
    assert _is_alive(gc_pid_cancel)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    for _ in range(50):
        if not _is_alive(gc_pid_cancel):
            break
        await asyncio.sleep(0.05)
    assert not _is_alive(gc_pid_cancel)


@pytest.mark.asyncio
async def test_docker_sandbox_cleanup_timeout_reuse_concurrency_failure_and_loop_guard(tmp_path, caplog):
    """H3: DockerSandbox handles cleanup timeout on command timeout, reuse-during-cleanup, concurrent cleanup, failure, and cross-loop use."""
    import asyncio
    import threading
    from unittest.mock import MagicMock

    ws = tmp_path / "ws_docker_h3_edges"
    ws.mkdir()

    # 1. Cleanup timeout during command timeout preserves timed-out ExecutionResult
    sandbox1 = DockerSandbox(workspace_path=ws)
    mock_c1 = MagicMock()
    mock_c1.id = "cid_timeout_cleanup_1"
    mock_c1.status = "running"
    mock_c1.exec_run.side_effect = lambda **kw: (
        threading.Event().wait(0.3),
        MagicMock(exit_code=0, output=(b"", b"")),
    )[1]

    async def slow_cleanup(*, timeout_seconds=10.0):
        raise asyncio.TimeoutError("cleanup timed out")

    mock_client1 = MagicMock()
    mock_client1.containers.run.return_value = mock_c1
    mock_client1.containers.get.return_value = mock_c1
    sandbox1._docker_client = mock_client1
    sandbox1.cleanup = slow_cleanup  # type: ignore[method-assign]

    with caplog.at_level("WARNING"):
        res = await sandbox1.run_command("echo slow", timeout_seconds=0.05)
    assert res.timed_out is True
    assert res.exit_code == 124
    assert "cleanup failed after timeout" in caplog.text.lower()

    # 2. Sandbox reuse while cleanup is still running cannot start a second container
    # 3. Concurrent cleanup calls do not trigger conflicting removals
    sandbox2 = DockerSandbox(workspace_path=ws)
    sandbox2.container_id = "cid_reuse_concurrent_2"
    rm_entered = threading.Event()
    release_rm = threading.Event()
    remove_count = 0

    mock_c2 = MagicMock()
    mock_c2.id = "cid_reuse_concurrent_2"
    mock_c2.status = "running"

    def gated_remove(force=True):
        nonlocal remove_count
        remove_count += 1
        rm_entered.set()
        release_rm.wait(timeout=5.0)

    mock_c2.remove.side_effect = gated_remove
    mock_client2 = MagicMock()
    mock_client2.containers.get.return_value = mock_c2
    sandbox2._docker_client = mock_client2

    c_task_a = asyncio.create_task(sandbox2.cleanup(timeout_seconds=5.0))
    while not rm_entered.is_set():
        await asyncio.sleep(0.01)

    c_task_b = asyncio.create_task(sandbox2.cleanup(timeout_seconds=5.0))
    reuse_res = await sandbox2.run_command("echo should_not_start")
    assert reuse_res.exit_code == 1
    assert "cleanup is still in progress" in reuse_res.stderr
    assert mock_client2.containers.run.call_count == 0

    release_rm.set()
    await asyncio.gather(c_task_a, c_task_b)
    assert remove_count == 1
    assert sandbox2.container_id is None

    # 4. Cleanup failure preserves container_id and is observable
    sandbox3 = DockerSandbox(workspace_path=ws)
    sandbox3.container_id = "cid_fail_preserve_3"
    mock_c3 = MagicMock()
    mock_c3.id = "cid_fail_preserve_3"
    mock_c3.remove.side_effect = RuntimeError("docker daemon unavailable")
    mock_client3 = MagicMock()
    mock_client3.containers.get.return_value = mock_c3
    sandbox3._docker_client = mock_client3

    with pytest.raises(RuntimeError, match="docker daemon unavailable"):
        await sandbox3.cleanup(timeout_seconds=5.0)
    assert sandbox3.container_id == "cid_fail_preserve_3"

    # 5. Cross-event-loop access is rejected safely without replacing active cleanup task
    sandbox4 = DockerSandbox(workspace_path=ws)
    sandbox4.container_id = "cid_cross_loop_4"
    rm_entered4 = threading.Event()
    release_rm4 = threading.Event()
    mock_c4 = MagicMock()
    mock_c4.id = "cid_cross_loop_4"
    mock_c4.remove.side_effect = lambda force=True: (
        rm_entered4.set(),
        release_rm4.wait(timeout=5.0),
    )
    mock_client4 = MagicMock()
    mock_client4.containers.get.return_value = mock_c4
    sandbox4._docker_client = mock_client4

    c_task_4 = asyncio.create_task(sandbox4.cleanup(timeout_seconds=5.0))
    while not rm_entered4.is_set():
        await asyncio.sleep(0.01)
    original_cleanup_task = sandbox4._cleanup_task

    cross_loop_errors: list[Exception] = []

    def _run_in_other_loop():
        loop2 = asyncio.new_event_loop()
        try:
            loop2.run_until_complete(sandbox4.cleanup(timeout_seconds=1.0))
        except Exception as exc:
            cross_loop_errors.append(exc)
        finally:
            loop2.close()

    t = threading.Thread(target=_run_in_other_loop)
    t.start()
    t.join(timeout=5.0)

    assert len(cross_loop_errors) == 1
    assert isinstance(cross_loop_errors[0], RuntimeError)
    assert "different event loops" in str(cross_loop_errors[0])
    assert sandbox4._cleanup_task is original_cleanup_task

    release_rm4.set()
    await c_task_4
    assert sandbox4.container_id is None


@pytest.mark.asyncio
async def test_nodes_cleanup_sandbox_on_cancellation_and_repo_analysis(tmp_path, monkeypatch):
    """H3: repository_analysis_node (success/exception/cancel) and coding_node/testing_node (cancel) clean up sandbox."""
    import asyncio
    from unittest.mock import AsyncMock, MagicMock
    from app.config.settings import Settings
    from app.graph.nodes import (
        WorkflowContext,
        coding_node,
        repository_analysis_node,
        testing_node,
    )
    from app.llm.mock import MockLLMClient
    from app.repository.git_manager import GitWorkspaceManager
    from app.tools.registry import create_default_tool_registry

    ws = tmp_path / "workspaces" / "ws_node_cancel_cleanup"
    settings = Settings(app_env="testing", workspaces_root=tmp_path / "workspaces", knowledge_enabled=False)
    gm = GitWorkspaceManager(task_id="task-node-cancel", workspace_path=ws, settings=settings)
    gm.init_local_empty_repo()

    cleanup_calls = 0

    class SpySandbox:
        async def run_command(self, *args, **kwargs):
            raise asyncio.CancelledError()

        async def cleanup(self):
            nonlocal cleanup_calls
            cleanup_calls += 1

    monkeypatch.setattr("app.graph.nodes.get_sandbox", lambda **kw: SpySandbox())
    monkeypatch.setattr("app.repository.git_manager.get_settings", lambda: settings)

    # 1. repository_analysis_node cleans up on success
    ctx_ok = WorkflowContext(
        llm_client=MockLLMClient(default_response="done"),
        tool_registry=create_default_tool_registry(),
        settings=settings,
    )
    await repository_analysis_node(
        {"task_id": "task-node-cancel", "workspace_path": str(ws)},
        ctx_ok,
    )
    assert cleanup_calls == 1

    # 2. repository_analysis_node cleans up on exception and cancellation
    async def raise_boom(*args, **kwargs):
        raise RuntimeError("analysis boom")

    monkeypatch.setattr("app.graph.nodes._legacy_repository_analysis", raise_boom)
    with pytest.raises(RuntimeError, match="analysis boom"):
        await repository_analysis_node(
            {"task_id": "task-node-cancel", "workspace_path": str(ws)},
            ctx_ok,
        )
    assert cleanup_calls == 2

    async def raise_cancel(*args, **kwargs):
        raise asyncio.CancelledError()

    monkeypatch.setattr("app.graph.nodes._legacy_repository_analysis", raise_cancel)
    with pytest.raises(asyncio.CancelledError):
        await repository_analysis_node(
            {"task_id": "task-node-cancel", "workspace_path": str(ws)},
            ctx_ok,
        )
    assert cleanup_calls == 3

    # 3. coding_node cleans up on CancelledError
    cancelling_llm = MagicMock()
    cancelling_llm.generate = AsyncMock(side_effect=asyncio.CancelledError())
    ctx_cancel = WorkflowContext(
        llm_client=cancelling_llm,
        tool_registry=create_default_tool_registry(),
        settings=settings,
    )
    with pytest.raises(asyncio.CancelledError):
        await coding_node(
            {
                "task_id": "task-node-cancel",
                "workspace_path": str(ws),
                "user_instruction": "Cancel",
                "plan": {"objective": "x", "steps": []},
            },
            ctx_cancel,
        )
    assert cleanup_calls == 4

    # 4. testing_node cleans up on CancelledError
    with pytest.raises(asyncio.CancelledError):
        await testing_node(
            {
                "task_id": "task-node-cancel",
                "workspace_path": str(ws),
                "detected_test_command": "pytest -v",
                "test_results": [],
            },
            ctx_ok,
        )
    assert cleanup_calls == 5


@pytest.mark.asyncio
async def test_h4_aget_sandbox_offloads_docker_ping_with_timeout(tmp_path, monkeypatch):
    """H4: aget_sandbox runs Docker daemon ping off the event loop and passes a bounded timeout."""
    import asyncio
    import sys
    import threading
    from types import ModuleType
    from unittest.mock import MagicMock
    from app.config.settings import Settings
    from app.sandbox.docker import DockerSandbox
    from app.sandbox.factory import aget_sandbox

    ping_entered = threading.Event()
    release_ping = threading.Event()
    recorded_timeouts: list[object] = []

    fake_docker_mod = ModuleType("docker")

    def fake_from_env(*, timeout=None):
        recorded_timeouts.append(timeout)
        client = MagicMock()

        def _ping():
            ping_entered.set()
            release_ping.wait(timeout=5.0)
            return True

        client.ping.side_effect = _ping
        return client

    fake_docker_mod.from_env = fake_from_env  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "docker", fake_docker_mod)

    settings = Settings(app_env="testing", workspaces_root=tmp_path)
    ticks = 0

    async def _heartbeat():
        nonlocal ticks
        while not ping_entered.is_set():
            await asyncio.sleep(0.01)
        for _ in range(5):
            ticks += 1
            await asyncio.sleep(0.01)
        release_ping.set()

    hb = asyncio.create_task(_heartbeat())
    sb = await aget_sandbox(workspace_path=tmp_path, settings=settings)
    await hb

    assert ticks == 5
    assert isinstance(sb, DockerSandbox)
    assert recorded_timeouts and recorded_timeouts[0] is not None and recorded_timeouts[0] > 0
