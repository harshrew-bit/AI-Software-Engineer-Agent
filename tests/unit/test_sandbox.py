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
