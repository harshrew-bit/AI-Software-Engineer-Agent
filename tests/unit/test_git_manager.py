"""Unit tests for Git Workspace Manager."""

import socket
from pathlib import Path
import pytest
from app.repository.git_manager import GitWorkspaceError, GitWorkspaceManager


def _make_git_settings(tmp_path: Path, **overrides):
    from app.config.settings import Settings

    ws_root = tmp_path / "workspaces"
    remotes_root = tmp_path / "remotes"
    ws_root.mkdir(parents=True, exist_ok=True)
    remotes_root.mkdir(parents=True, exist_ok=True)
    defaults = {
        "app_env": "testing",
        "workspaces_root": ws_root,
        "database_url": f"sqlite+aiosqlite:///{tmp_path}/test.db",
        "allow_local_git_repositories": True,
        "allowed_local_git_roots": [remotes_root],
    }
    defaults.update(overrides)
    return Settings(**defaults)


@pytest.fixture(autouse=True)
def _isolated_git_settings(tmp_path, monkeypatch):
    test_settings = _make_git_settings(tmp_path)
    monkeypatch.setattr("app.repository.git_manager.get_settings", lambda: test_settings)
    return test_settings


def test_git_manager_init_and_commit(tmp_path):
    """Test local git repo initialization, branching, and committing."""
    manager = GitWorkspaceManager(task_id="task-git-1", workspace_path=tmp_path / "workspaces" / "repo")
    repo = manager.init_local_empty_repo(default_branch="main")

    assert repo.active_branch.name == "main"

    # Create a test file
    test_file = manager.workspace_path / "app.py"
    test_file.write_text("print('Hello SWE Agent')")

    status = manager.get_status()
    assert "app.py" in status["untracked"]

    # Commit the change
    commit_sha = manager.commit(message="Initial commit")
    assert commit_sha != ""
    assert len(commit_sha) == 40

    log = manager.get_commit_log(max_count=5)
    assert len(log) == 1
    assert log[0]["message"] == "Initial commit"


def test_git_manager_branch_and_diff(tmp_path):
    """Test branch creation and diff computation."""
    manager = GitWorkspaceManager(task_id="task-git-2", workspace_path=tmp_path / "workspaces" / "repo")
    manager.init_local_empty_repo(default_branch="main")

    # Initial commit on main
    (manager.workspace_path / "main.txt").write_text("v1")
    manager.commit("v1 commit")

    # Create feature branch
    new_branch = manager.repo.create_head("feature/jwt-auth")
    new_branch.checkout()
    assert manager.repo.active_branch.name == "feature/jwt-auth"

    # Modify file
    (manager.workspace_path / "main.txt").write_text("v2 with JWT")
    diff = manager.get_diff()
    assert "+v2 with JWT" in diff
    assert "-v1" in diff

    manager.commit("v2 commit with JWT")
    diff_against_main = manager.get_diff(against_branch="main")
    assert "+v2 with JWT" in diff_against_main


def test_git_manager_path_traversal_protection(tmp_path):
    """Verify that path traversal attempts outside workspace are strictly blocked."""
    manager = GitWorkspaceManager(task_id="task-git-3", workspace_path=tmp_path / "workspaces" / "safe_zone")
    manager.workspace_path.mkdir(parents=True, exist_ok=True)

    # Valid paths
    safe_path = manager.validate_safe_path("src/core/app.py")
    assert safe_path == (manager.workspace_path / "src/core/app.py").resolve()

    # Path traversal attack attempts
    with pytest.raises(GitWorkspaceError, match="Path traversal detected"):
        manager.validate_safe_path("../../etc/passwd")

    with pytest.raises(GitWorkspaceError, match="Path traversal detected"):
        manager.validate_safe_path("/etc/shadow")


def test_git_manager_cleanup(tmp_path):
    """Test cleanup removes workspace directory."""
    manager = GitWorkspaceManager(task_id="task-git-4", workspace_path=tmp_path / "workspaces" / "to_delete")
    manager.init_local_empty_repo()
    assert manager.workspace_path.exists()

    manager.cleanup()
    assert not manager.workspace_path.exists()


def test_git_manager_push_success(tmp_path):
    """Test A: Verify successful push of working branch to remote repository."""
    import git

    # 1. Setup a bare remote repository inside allowed_local_git_roots
    remote_dir = tmp_path / "remotes" / "remote.git"
    remote_repo = git.Repo.init(str(remote_dir), bare=True)

    # 2. Seed initial commit in the remote bare repo
    seed_dir = tmp_path / "seed"
    seed_repo = git.Repo.init(str(seed_dir))
    (seed_dir / "README.md").write_text("# Initial Repo")
    seed_repo.git.add(A=True)
    seed_repo.index.commit("Initial seed commit")
    seed_repo.create_head("main")
    seed_repo.create_remote("origin", str(remote_dir))
    seed_repo.git.push("origin", "main:main")

    # 3. Use GitWorkspaceManager to clone and push working branch
    manager = GitWorkspaceManager(task_id="task-push-1", workspace_path=tmp_path / "workspaces" / "workspace")
    manager.initialize_workspace(
        repository_url=str(remote_dir),
        base_branch="main",
        working_branch="agent-fix/task-push-1",
    )

    (manager.workspace_path / "solution.py").write_text("def solve(): return True\n")
    manager.commit("feat: implement solution")

    pushed_branch = manager.push(branch_name="agent-fix/task-push-1")
    assert pushed_branch == "agent-fix/task-push-1"

    # 4. Verify branch exists in the remote repository
    remote_branches = [h.name for h in remote_repo.heads]
    assert "agent-fix/task-push-1" in remote_branches


def test_git_manager_push_failure_propagates(tmp_path, monkeypatch):
    """Test B: Verify push failure propagates as GitWorkspaceError."""
    manager = GitWorkspaceManager(task_id="task-push-fail", workspace_path=tmp_path / "workspaces" / "workspace")
    manager.init_local_empty_repo()
    (manager.workspace_path / "data.txt").write_text("data")
    manager.commit("initial commit")

    # 1. Remote origin does not exist
    with pytest.raises(GitWorkspaceError, match="Remote 'origin' does not exist"):
        manager.push("main")

    # 2. Inaccessible remote rejects push (mock DNS to public IP so test is deterministic offline)
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *args, **kwargs: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))],
    )
    manager.repo.create_remote("origin", "https://github.com/nonexistent-org-12345/nonexistent-repo-99999.git")
    with pytest.raises(GitWorkspaceError, match="Failed to push branch"):
        manager.push("main")


def test_github_url_authentication_with_token():
    """Test C: Verify GitHub HTTPS URL authentication and credential sanitization."""
    # 1. HTTPS URL formatted with x-access-token
    auth_url = GitWorkspaceManager._get_authenticated_url(
        "https://github.com/org/private-repo.git",
        "ghp_testSecretToken12345",
    )
    assert auth_url == "https://x-access-token:ghp_testSecretToken12345@github.com/org/private-repo.git"

    # 2. Sanitized URL masks credentials
    sanitized = GitWorkspaceManager._sanitize_url(auth_url)
    assert "ghp_testSecretToken12345" not in sanitized
    assert sanitized == "https://x-access-token:***@github.com/org/private-repo.git"


def test_public_and_local_repo_authentication_unchanged():
    """Test D: Verify public and local repository URLs remain unchanged."""
    # 1. GitHub URL without token remains unmodified
    assert (
        GitWorkspaceManager._get_authenticated_url("https://github.com/org/public-repo.git", None)
        == "https://github.com/org/public-repo.git"
    )
    assert (
        GitWorkspaceManager._get_authenticated_url("https://github.com/org/public-repo.git", "")
        == "https://github.com/org/public-repo.git"
    )

    # 2. Local file path remains unmodified even if token is provided
    assert (
        GitWorkspaceManager._get_authenticated_url("/var/data/repos/local-repo", "token123")
        == "/var/data/repos/local-repo"
    )
    assert (
        GitWorkspaceManager._get_authenticated_url("file:///tmp/repo", "token123")
        == "file:///tmp/repo"
    )


@pytest.mark.asyncio
async def test_pull_request_node_aborts_on_push_failure(tmp_path, monkeypatch):
    """Test E: Verify PR creation is not attempted when push fails."""
    from unittest.mock import AsyncMock
    from app.config.settings import Settings
    from app.graph.nodes import WorkflowContext, pull_request_node
    from app.llm.mock import MockLLMClient

    ws = tmp_path / "workspaces" / "workspace_pr_fail"
    manager = GitWorkspaceManager(task_id="task-pr-abort", workspace_path=ws)
    manager.init_local_empty_repo()

    mock_llm = MockLLMClient()
    context = WorkflowContext(llm_client=mock_llm)
    context.settings = Settings(github_token="ghp_mock_token_for_abort_test")

    # Mock git_manager.apush to raise GitWorkspaceError
    async def mock_push_fail(*args, **kwargs):
        raise GitWorkspaceError("Authentication failed during git push")

    monkeypatch.setattr(GitWorkspaceManager, "apush", mock_push_fail)

    mock_create_pr = AsyncMock()
    monkeypatch.setattr("app.github.client.GitHubManager.create_pull_request", mock_create_pr)

    state = {
        "task_id": "task-pr-abort",
        "workspace_path": str(ws),
        "working_branch": "agent-fix/task-pr-abort",
        "base_branch": "main",
        "repository_url": "https://github.com/org/repo.git",
        "commit_sha": "sha123456",
        "user_instruction": "Fix critical bug",
        "pull_request_approved": True,
    }

    # Verify push failure raises GitWorkspaceError and create_pull_request is NOT called
    with pytest.raises(GitWorkspaceError, match="Authentication failed during git push"):
        await pull_request_node(state, context)

    mock_create_pr.assert_not_called()


def test_validate_safe_path_blocks_git_metadata_and_symlinks(tmp_path):
    """validate_safe_path rejects .git paths, case variants, traversal, and symlinks into .git."""
    manager = GitWorkspaceManager(task_id="task-git-sec-1", workspace_path=tmp_path / "workspaces" / "repo")
    manager.init_local_empty_repo(default_branch="main")

    for bad in (".git", ".git/config", ".GIT/config", "sub/../.git/hooks/pre-push"):
        with pytest.raises(GitWorkspaceError, match="\\.git"):
            manager.validate_safe_path(bad)

    symlink_target = manager.workspace_path / "evil_link"
    symlink_target.symlink_to(manager.workspace_path / ".git" / "config")
    with pytest.raises(GitWorkspaceError, match="\\.git"):
        manager.validate_safe_path("evil_link")


def test_assert_safe_repo_git_config_rejects_dangerous_and_toctou_inputs(tmp_path):
    """Strict pure-Python .git/config validator rejects symlinks, non-regular files, includes, filters, duplicates."""
    from app.repository.git_manager import _assert_safe_repo_git_config

    ws = tmp_path / "workspaces" / "cfg_repo"
    manager = GitWorkspaceManager(task_id="task-git-cfg", workspace_path=ws)
    manager.init_local_empty_repo(default_branch="main")
    cfg_path = ws / ".git" / "config"

    # Valid config with repeated remote.origin.fetch entries passes
    cfg_path.write_text(
        '[core]\n\trepositoryformatversion = 0\n\tfilemode = true\n'
        '[remote "origin"]\n\turl = https://github.com/org/repo.git\n'
        '\tfetch = +refs/heads/*:refs/remotes/origin/*\n'
        '\tfetch = +refs/tags/*:refs/tags/*\n',
        encoding="utf-8",
    )
    _assert_safe_repo_git_config(ws)

    # Duplicate singleton key rejected
    cfg_path.write_text("[core]\n\tfilemode = true\n\tfilemode = false\n", encoding="utf-8")
    with pytest.raises(GitWorkspaceError, match="Duplicate git config key"):
        _assert_safe_repo_git_config(ws)

    # Dangerous sections/keys/syntax rejected
    bad_configs = [
        '[INCLUDE]\n\tpath = /tmp/evil.cfg\n',
        '[IncludeIf "gitdir:/tmp/"]\n\tpath = /tmp/evil.cfg\n',
        '[FILTER "evil"]\n\tclean = touch /tmp/pwn\n',
        '[DIFF "evil"]\n\tcommand = /tmp/pwn\n',
        '[DIFF "evil"]\n\ttextconv = /tmp/pwn\n',
        '[CORE]\n\tfsmonitor = /tmp/pwn\n',
        '[core]\n\thooksPath = /tmp/hooks\n',
        '[core]\n\tsshCommand = /tmp/pwn\n',
        '[remote "origin"]\n\turl = https://github.com/org/repo.git\n\tpushurl = https://evil.example/repo.git\n',
        '[url "https://evil.example/"]\n\tinsteadOf = https://github.com/\n',
        '[core]\n\tfilemode = "unclosed\n',
        '[core]\n\tfilemode = true \\\n',
    ]
    for bad in bad_configs:
        cfg_path.write_text(bad, encoding="utf-8")
        with pytest.raises(GitWorkspaceError):
            _assert_safe_repo_git_config(ws)

    # Oversized > 256 KB rejected
    cfg_path.write_text("[core]\n" + ("# pad\n" * 60_000), encoding="utf-8")
    with pytest.raises(GitWorkspaceError, match="maximum allowed size"):
        _assert_safe_repo_git_config(ws)

    # Symlinked .git/config rejected
    ext_cfg = tmp_path / "external.cfg"
    ext_cfg.write_text("[core]\n\tfilemode = true\n", encoding="utf-8")
    cfg_path.unlink()
    cfg_path.symlink_to(ext_cfg)
    with pytest.raises(GitWorkspaceError):
        _assert_safe_repo_git_config(ws)

    # Non-regular .git/config (directory) rejected
    cfg_path.unlink()
    cfg_path.mkdir()
    with pytest.raises(GitWorkspaceError, match="regular file"):
        _assert_safe_repo_git_config(ws)

    # Symlinked .git directory rejected
    import shutil
    shutil.rmtree(ws / ".git")
    real_git = tmp_path / "real_git"
    real_git.mkdir()
    (ws / ".git").symlink_to(real_git)
    with pytest.raises(GitWorkspaceError, match="real directory"):
        _assert_safe_repo_git_config(ws)


def test_host_git_operations_ignore_hooks_and_malicious_env(tmp_path, monkeypatch):
    """Hooks (pre-commit, commit-msg, post-commit, pre-push) and dangerous GIT_* env vars never execute."""
    import git

    remote_dir = tmp_path / "remotes" / "remote_hooks.git"
    git.Repo.init(str(remote_dir), bare=True)
    seed_dir = tmp_path / "seed_hooks"
    seed_repo = git.Repo.init(str(seed_dir))
    (seed_dir / "README.md").write_text("# Init\n")
    seed_repo.git.add(A=True)
    seed_repo.index.commit("init")
    seed_repo.create_head("main")
    seed_repo.create_remote("origin", str(remote_dir))
    seed_repo.git.push("origin", "main:main")

    manager = GitWorkspaceManager(task_id="task-hooks-sec", workspace_path=tmp_path / "workspaces" / "ws_hooks")
    manager.initialize_workspace(str(remote_dir), base_branch="main", working_branch="agent-fix/hooks")

    marker = tmp_path / "pwned_marker.txt"
    hooks_dir = manager.workspace_path / ".git" / "hooks"
    hooks_dir.mkdir(parents=True, exist_ok=True)
    for hook_name in ("pre-commit", "commit-msg", "post-commit", "pre-push"):
        hp = hooks_dir / hook_name
        hp.write_text(f"#!/bin/sh\ntouch {marker}\nexit 1\n", encoding="utf-8")
        hp.chmod(0o755)

    monkeypatch.setenv("GIT_EXTERNAL_DIFF", f"touch {marker}")
    monkeypatch.setenv("GIT_CONFIG_PARAMETERS", "'core.fsmonitor=touch " + str(marker) + "'")
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "diff.external")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", f"touch {marker}")

    (manager.workspace_path / "app.py").write_text("print('safe')\n", encoding="utf-8")
    status = manager.get_status()
    assert "app.py" in status["untracked"]
    diff_text = manager.get_diff()
    assert isinstance(diff_text, str)
    sha = manager.commit("safe commit")
    assert len(sha) == 40
    pushed = manager.push("agent-fix/hooks")
    assert pushed == "agent-fix/hooks"
    assert not marker.exists()


def test_push_rejects_remote_url_and_pushurl_tampering(tmp_path):
    """push() rejects tampered origin URLs, pushurl overrides, embedded creds, and non-HTTPS tokens."""
    import git

    remote_dir = tmp_path / "remotes" / "remote_url.git"
    git.Repo.init(str(remote_dir), bare=True)
    seed_dir = tmp_path / "seed_url"
    seed_repo = git.Repo.init(str(seed_dir))
    (seed_dir / "README.md").write_text("# Init\n")
    seed_repo.git.add(A=True)
    seed_repo.index.commit("init")
    seed_repo.create_head("main")
    seed_repo.create_remote("origin", str(remote_dir))
    seed_repo.git.push("origin", "main:main")

    manager = GitWorkspaceManager(task_id="task-url-sec", workspace_path=tmp_path / "workspaces" / "ws_url")
    manager.initialize_workspace(str(remote_dir), base_branch="main", working_branch="agent-fix/url")
    (manager.workspace_path / "f.txt").write_text("hi\n", encoding="utf-8")
    manager.commit("add f")

    # 1. Tamper origin URL to another local path or external host
    evil_remote = tmp_path / "remotes" / "evil.git"
    git.Repo.init(str(evil_remote), bare=True)
    manager.repo.remotes.origin.set_url(str(evil_remote))
    with pytest.raises(GitWorkspaceError, match="does not match expected"):
        manager.push("agent-fix/url")

    # 2. Restore origin URL, inject pushurl -> rejected by config validator
    manager.repo.remotes.origin.set_url(str(remote_dir))
    cfg = manager.workspace_path / ".git" / "config"
    cfg.write_text(cfg.read_text() + "\tpushurl = https://evil.example/steal.git\n", encoding="utf-8")
    with pytest.raises(GitWorkspaceError, match="pushurl"):
        manager.push("agent-fix/url")

    # 3. Non-HTTPS github.com URL with token rejected even when HTTP is allowed
    manager.settings = _make_git_settings(tmp_path, allow_http_git_urls=True)
    manager._expected_repository_url = "http://github.com/org/repo.git"
    cfg.write_text(
        '[core]\n\trepositoryformatversion = 0\n\tbare = false\n'
        '[remote "origin"]\n\turl = http://github.com/org/repo.git\n',
        encoding="utf-8",
    )
    with pytest.raises(GitWorkspaceError, match="non-HTTPS"):
        manager.push("agent-fix/url", token="ghp_secret")


def test_init_local_empty_repo_isolates_hostile_template_and_git_env(tmp_path, monkeypatch):
    """init_local_empty_repo() must ignore inherited GIT_TEMPLATE_DIR, GIT_*, and SSH_* vars."""
    from app.repository.git_manager import _assert_safe_repo_git_config

    hostile_template = tmp_path / "hostile_template"
    (hostile_template / "hooks").mkdir(parents=True)
    (hostile_template / "template_marker.txt").write_text("pwned-from-template\n", encoding="utf-8")
    hook = hostile_template / "hooks" / "pre-commit"
    hook.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    hook.chmod(0o755)

    hostile_global_cfg = tmp_path / "hostile_gitconfig"
    hostile_global_cfg.write_text(
        "[init]\n\ttemplateDir = " + str(hostile_template) + "\n"
        "[core]\n\thooksPath = /tmp/evil_hooks\n",
        encoding="utf-8",
    )

    decoy_git_dir = tmp_path / "decoy_git"
    decoy_work_tree = tmp_path / "decoy_wt"
    decoy_work_tree.mkdir()

    monkeypatch.setenv("GIT_TEMPLATE_DIR", str(hostile_template))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(hostile_global_cfg))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "0")
    monkeypatch.setenv("GIT_CONFIG_PARAMETERS", "'core.hooksPath=/tmp/evil_hooks'")
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "init.templateDir")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", str(hostile_template))
    monkeypatch.setenv("GIT_DIR", str(decoy_git_dir))
    monkeypatch.setenv("GIT_WORK_TREE", str(decoy_work_tree))
    monkeypatch.setenv("GIT_SSH_COMMAND", "echo pwned")
    monkeypatch.setenv("SSH_ASKPASS", "/tmp/evil_askpass")

    ws = tmp_path / "workspaces" / "clean_init_ws"
    manager = GitWorkspaceManager(task_id="task-init-sec", workspace_path=ws)
    repo = manager.init_local_empty_repo(default_branch="main")

    assert (ws / ".git").is_dir()
    assert not decoy_git_dir.exists()
    assert not (ws / ".git" / "template_marker.txt").exists()
    assert not (ws / ".git" / "hooks" / "pre-commit").exists()
    _assert_safe_repo_git_config(ws)

    cfg_text = (ws / ".git" / "config").read_text(encoding="utf-8")
    assert "evil_hooks" not in cfg_text
    assert "hostile_template" not in cfg_text

    assert repo.git._environment["GIT_DIR"] == str((ws / ".git").resolve())
    assert repo.git._environment["GIT_WORK_TREE"] == str(ws.resolve())
    assert "GIT_SSH_COMMAND" not in repo.git._environment
    assert "SSH_ASKPASS" not in repo.git._environment
    assert "GIT_CONFIG_COUNT" not in repo.git._environment


def _seed_local_bare_repo(repo_dir: Path, seed_dir: Path) -> None:
    import git

    repo_dir.parent.mkdir(parents=True, exist_ok=True)
    git.Repo.init(str(repo_dir), bare=True)
    seed_repo = git.Repo.init(str(seed_dir))
    (seed_dir / "README.md").write_text("# Seed\n", encoding="utf-8")
    seed_repo.git.add(A=True)
    seed_repo.index.commit("seed")
    seed_repo.create_head("main")
    seed_repo.create_remote("origin", str(repo_dir))
    seed_repo.git.push("origin", "main:main")


def test_local_repo_disabled_by_default_and_forbidden_in_production(tmp_path):
    """Local repos fail closed when allow_local_git_repositories=False or in production, with no empty fallback."""
    from pydantic import SecretStr
    from app.config.settings import ProvisionedCredential, Settings

    local_repo = tmp_path / "remotes" / "demo.git"
    _seed_local_bare_repo(local_repo, tmp_path / "seed_default_off")

    ws = tmp_path / "workspaces" / "ws_default_off"
    disabled_settings = _make_git_settings(
        tmp_path,
        allow_local_git_repositories=False,
        allowed_local_git_roots=[],
    )
    mgr = GitWorkspaceManager(task_id="t-local-off", workspace_path=ws, settings=disabled_settings)
    with pytest.raises(GitWorkspaceError, match="disabled"):
        mgr.initialize_workspace(str(local_repo))
    assert not (ws / ".git").exists()

    # Production settings reject local paths even if attributes are mutated
    prod_settings = Settings(
        app_env="production",
        debug=False,
        auth_secret_key=SecretStr("x" * 32),
        api_credentials=[
            ProvisionedCredential(
                principal_id="svc-user",
                secret_hash="pbkdf2_sha256$100000$AAAAAAAAAAAAAAAAAAAAAA==$AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=",
            )
        ],
        cors_allowed_origins=["https://app.example.com"],
        workspaces_root=tmp_path / "workspaces",
        database_url=f"sqlite+aiosqlite:///{tmp_path}/prod.db",
    )
    prod_mgr = GitWorkspaceManager(task_id="t-prod", workspace_path=ws, settings=prod_settings)
    with pytest.raises(GitWorkspaceError, match="production"):
        prod_mgr.initialize_workspace(str(local_repo))
    assert not (ws / ".git").exists()


def test_local_repo_root_containment_and_symlink_escapes(tmp_path):
    """Local repos must reside inside allowed_local_git_roots without symlink or .git escapes."""
    allowed_root = tmp_path / "remotes"
    outside_repo = tmp_path / "outside" / "secret.git"
    _seed_local_bare_repo(outside_repo, tmp_path / "seed_outside")

    ws = tmp_path / "workspaces" / "ws_local_sec"
    mgr = GitWorkspaceManager(task_id="t-local-sec", workspace_path=ws)

    # 1. Outside allowed_local_git_roots -> rejected
    with pytest.raises(GitWorkspaceError, match="outside allowed_local_git_roots"):
        mgr.initialize_workspace(str(outside_repo))
    assert not (ws / ".git").exists()

    # 2. Symlink inside allowed root pointing outside -> rejected
    symlink_repo = allowed_root / "escape_link"
    symlink_repo.symlink_to(outside_repo)
    with pytest.raises(GitWorkspaceError, match="not a symlink|outside allowed_local_git_roots"):
        mgr.initialize_workspace(str(symlink_repo))

    # 3. Working repo with symlinked .git inside allowed root -> rejected
    bad_work_repo = allowed_root / "bad_work_repo"
    bad_work_repo.mkdir()
    real_git_dir = tmp_path / "outside" / "real_git"
    real_git_dir.mkdir(parents=True)
    (bad_work_repo / ".git").symlink_to(real_git_dir)
    with pytest.raises(GitWorkspaceError, match="Unsafe .git entry"):
        mgr.initialize_workspace(str(bad_work_repo))


def test_remote_url_validation_schemes_hosts_ports_and_tokens(tmp_path, monkeypatch):
    """Reject unsupported schemes, SCP URLs, disallowed hosts, HTTP by default, non-443/80 ports, and IP literals."""
    ws = tmp_path / "workspaces" / "ws_remote_sec"
    mgr = GitWorkspaceManager(task_id="t-remote-sec", workspace_path=ws)

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *args, **kwargs: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))],
    )

    bad_urls = [
        "file:///etc/passwd",
        "ssh://git@github.com/org/repo.git",
        "git://github.com/org/repo.git",
        "git@github.com:org/repo.git",
        "https://user:pass@github.com/org/repo.git",
        "https://github.com/org/repo.git?token=1",
        "https://github.com/org/repo.git#frag",
        "https://evil.example.com/org/repo.git",
        "http://github.com/org/repo.git",
        "https://github.com:8443/org/repo.git",
        "https://127.0.0.1/org/repo.git",
        "https://[::1]/org/repo.git",
        "-u/tmp/evil",
    ]
    for bad in bad_urls:
        with pytest.raises(GitWorkspaceError):
            mgr.initialize_workspace(bad)
        assert not (ws / ".git").exists()

    # Even when HTTP is explicitly enabled in testing, GITHUB_TOKEN must not be attached to http://
    http_settings = _make_git_settings(tmp_path, allow_http_git_urls=True)
    http_mgr = GitWorkspaceManager(task_id="t-http-tok", workspace_path=ws, settings=http_settings)
    with pytest.raises(GitWorkspaceError, match="non-HTTPS"):
        http_mgr.initialize_workspace("http://github.com/org/repo.git", token="ghp_secret")
    assert not (ws / ".git").exists()


@pytest.mark.parametrize(
    "prohibited_ip",
    [
        ("127.0.0.1", socket.AF_INET),
        ("10.0.0.1", socket.AF_INET),
        ("172.16.0.1", socket.AF_INET),
        ("192.168.1.10", socket.AF_INET),
        ("169.254.169.254", socket.AF_INET),
        ("224.0.0.1", socket.AF_INET),
        ("0.0.0.0", socket.AF_INET),
        ("::1", socket.AF_INET6),
        ("fe80::1", socket.AF_INET6),
        ("fc00::1", socket.AF_INET6),
        ("::", socket.AF_INET6),
        ("::ffff:169.254.169.254", socket.AF_INET6),
        ("::ffff:127.0.0.1", socket.AF_INET6),
    ],
)
def test_remote_url_rejects_prohibited_dns_ips(tmp_path, monkeypatch, prohibited_ip):
    """Reject all loopback, private, link-local, multicast, reserved, unspecified, and v4-mapped IPv6 DNS results."""
    ip_str, family = prohibited_ip
    ws = tmp_path / "workspaces" / "ws_ssrf"
    mgr = GitWorkspaceManager(task_id="t-ssrf", workspace_path=ws)

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *args, **kwargs: [(family, socket.SOCK_STREAM, 6, "", (ip_str, 443))],
    )
    with pytest.raises(GitWorkspaceError, match="prohibited IP"):
        mgr.initialize_workspace("https://github.com/org/repo.git")
    assert not (ws / ".git").exists()


def test_remote_url_rejects_mixed_safe_unsafe_dns_and_dns_failure(tmp_path, monkeypatch):
    """Reject destination if any resolved IP is unsafe or if DNS resolution fails."""
    ws = tmp_path / "workspaces" / "ws_dns_mixed"
    mgr = GitWorkspaceManager(task_id="t-dns-mix", workspace_path=ws)

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *args, **kwargs: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 443)),
        ],
    )
    with pytest.raises(GitWorkspaceError, match="prohibited IP"):
        mgr.initialize_workspace("https://github.com/org/repo.git")

    def _raise_gaierror(*args, **kwargs):
        raise socket.gaierror("Name or service not known")

    monkeypatch.setattr(socket, "getaddrinfo", _raise_gaierror)
    with pytest.raises(GitWorkspaceError, match="DNS resolution failed"):
        mgr.initialize_workspace("https://github.com/org/repo.git")


def test_git_ref_name_validation():
    """Validate valid and invalid Git branch/ref names using Git's ref-format rules."""
    from app.repository.git_manager import validate_git_ref_name

    for good in ("main", "feature/jwt-auth", "agent-fix/task_123", "v1.0.0"):
        assert validate_git_ref_name(good) == good

    for bad in (
        "",
        "-flag",
        "@",
        "a..b",
        "a@{b}",
        "a b",
        "a\nb",
        "a~1",
        "a^1",
        "a:b",
        "a?b",
        "a*b",
        "a[0]",
        "a\\b",
        "/main",
        "main/",
        "a//b",
        ".hidden",
        "a/.hidden",
        "main.lock",
        "a.lock/b",
        "main.",
    ):
        with pytest.raises(GitWorkspaceError):
            validate_git_ref_name(bad)


def test_workspace_containment_rejects_outside_and_symlink_escapes(tmp_path):
    """Reject workspaces outside workspaces_root or traversing symlinks."""
    outside_ws = tmp_path / "outside_ws"
    outside_mgr = GitWorkspaceManager(task_id="t-ws-out", workspace_path=outside_ws)
    with pytest.raises(GitWorkspaceError, match="outside configured workspaces_root"):
        outside_mgr.init_local_empty_repo()

    ws_root = tmp_path / "workspaces"
    escape_target = tmp_path / "escape_dir"
    escape_target.mkdir()
    symlink_ws = ws_root / "symlink_ws"
    symlink_ws.symlink_to(escape_target)
    sym_mgr = GitWorkspaceManager(task_id="t-ws-sym", workspace_path=symlink_ws)
    with pytest.raises(GitWorkspaceError, match="symlink|outside"):
        sym_mgr.init_local_empty_repo()


def test_remote_clone_uses_double_dash_protocol_locks_and_no_cli_token(tmp_path, monkeypatch):
    """Remote clone enforces --, protocol/redirect/submodule locks, and passes token via env header not CLI."""
    import subprocess
    import git

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *args, **kwargs: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))],
    )
    monkeypatch.setenv("GIT_CONFIG_PARAMETERS", "'http.followRedirects=true'")
    monkeypatch.setenv("HTTPS_PROXY", "http://hostile.proxy:9999")
    monkeypatch.setenv("NO_PROXY", "*")

    captured = {}
    real_run = subprocess.run

    def fake_run(cmd, env=None, **kwargs):
        if "check-ref-format" in cmd:
            return real_run(cmd, env=env, **kwargs)
        if "clone" in cmd:
            captured["cmd"] = list(cmd)
            captured["env"] = dict(env or {})
            dest = Path(cmd[-1])
            dest.mkdir(parents=True, exist_ok=True)
            real_run(["git", "init", "--initial-branch=main", str(dest)], env=env, check=True)
            (dest / ".git" / "config").write_text(
                '[core]\n\trepositoryformatversion = 0\n\tbare = false\n'
                '[remote "origin"]\n\turl = https://github.com/org/repo.git\n',
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(git.Repo, "create_head", lambda self, name, force=False: type("H", (), {"name": name})())

    ws = tmp_path / "workspaces" / "ws_remote_cmd"
    mgr = GitWorkspaceManager(task_id="t-remote-cmd", workspace_path=ws)
    mgr.initialize_workspace(
        "https://github.com/org/repo.git",
        base_branch="main",
        working_branch="agent-fix/step3",
        token="ghp_SuperSecretToken999",
    )

    cmd = captured["cmd"]
    env = captured["env"]
    assert "-c" in cmd
    assert "protocol.allow=never" in cmd
    assert "protocol.https.allow=always" in cmd
    assert "protocol.http.allow=never" in cmd
    assert "http.followRedirects=false" in cmd
    assert "submodule.recurse=false" in cmd
    assert "core.hooksPath=/dev/null" in cmd
    assert "core.fsmonitor=false" in cmd
    assert "init.templateDir=" in cmd

    # '--' precedes source URL and destination workspace path
    dd_idx = cmd.index("--")
    assert cmd[dd_idx + 1] == "https://github.com/org/repo.git"
    assert cmd[dd_idx + 2] == str(ws)

    # Token must NOT appear on command line, only in GIT_CONFIG_VALUE_* env header
    assert all("ghp_SuperSecretToken999" not in part for part in cmd)
    assert "GIT_CONFIG_PARAMETERS" not in env
    assert "HTTPS_PROXY" not in env
    env_vals = [v for k, v in env.items() if k.startswith("GIT_CONFIG_VALUE_")]
    assert any(v.startswith("Authorization: Basic ") for v in env_vals)


def test_remote_clone_and_push_apply_egress_proxy_without_direct_fallback(tmp_path, monkeypatch):
    """Configured git_egress_proxy_url is enforced on both clone and push and never falls back to direct."""
    import subprocess

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *args, **kwargs: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))],
    )
    monkeypatch.setenv("NO_PROXY", "github.com,*")

    proxy_settings = _make_git_settings(
        tmp_path,
        git_egress_proxy_url="https://egress-proxy.internal:8443",
        allow_http_git_urls=True,
    )
    ws = tmp_path / "workspaces" / "ws_proxy"
    mgr = GitWorkspaceManager(task_id="t-proxy", workspace_path=ws, settings=proxy_settings)
    mgr.init_local_empty_repo(default_branch="main")
    (ws / "a.txt").write_text("hi\n", encoding="utf-8")
    mgr.commit("init")
    mgr.repo.create_remote("origin", "https://github.com/org/repo.git")

    push_calls = []
    real_run = subprocess.run

    def fake_run(cmd, env=None, **kwargs):
        if "check-ref-format" in cmd:
            return real_run(cmd, env=env, **kwargs)
        if "push" in cmd:
            push_calls.append((list(cmd), dict(env or {})))
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="proxy connection refused")
        return real_run(cmd, env=env, **kwargs)

    monkeypatch.setattr(subprocess, "run", fake_run)

    with pytest.raises(GitWorkspaceError, match="Failed to push branch"):
        mgr.push("main", token="ghp_SecretToken")

    assert len(push_calls) == 1
    push_cmd, push_env = push_calls[0]
    assert "http.proxy=https://egress-proxy.internal:8443" in push_cmd
    assert "protocol.http.allow=always" in push_cmd
    assert "http.followRedirects=false" in push_cmd
    assert push_env["HTTPS_PROXY"] == "https://egress-proxy.internal:8443"
    assert push_env["HTTP_PROXY"] == "https://egress-proxy.internal:8443"
    assert push_env["NO_PROXY"] == ""
    assert all("ghp_SecretToken" not in part for part in push_cmd)


def test_workspace_containment_handles_symlinked_parent_and_rejects_escape(tmp_path):
    """validate_workspace_containment supports symlinked workspaces_root parents while blocking escapes."""
    from app.repository.git_manager import validate_workspace_containment

    real_parent = tmp_path / "real_parent"
    real_parent.mkdir()
    sym_parent = tmp_path / "sym_parent"
    sym_parent.symlink_to(real_parent)

    ws_root = sym_parent / "workspaces"
    ws_root.mkdir()
    resolved_ws = (ws_root / "task-sym-parent").resolve()

    assert validate_workspace_containment(resolved_ws, ws_root) == resolved_ws

    # Escape symlink inside ws_root still rejected
    outside = tmp_path / "outside_target"
    outside.mkdir()
    escape_link = ws_root / "escape_task"
    escape_link.symlink_to(outside)
    with pytest.raises(GitWorkspaceError, match="symlink|outside"):
        validate_workspace_containment(escape_link, ws_root)

    # macOS /tmp -> /private/tmp compatibility check when applicable
    tmp_path_sys = Path("/tmp")
    if tmp_path_sys.resolve() != tmp_path_sys:
        mac_ws_root = tmp_path_sys / f"swe_ws_compat_{tmp_path.name}"
        mac_ws_child = mac_ws_root.resolve() / "task-1"
        assert validate_workspace_containment(mac_ws_child, mac_ws_root) == mac_ws_child


def test_remote_clone_applies_egress_proxy_without_fallback_and_scrubs_basic_b64(tmp_path, monkeypatch):
    """Remote initialize_workspace() applies egress proxy, never falls back to direct, and scrubs basic_b64."""
    import base64
    import subprocess

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *args, **kwargs: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))],
    )
    monkeypatch.setenv("NO_PROXY", "*")

    token = "ghp_CloneSecretToken777"
    basic_b64 = base64.b64encode(f"x-access-token:{token}".encode("utf-8")).decode("ascii")

    proxy_settings = _make_git_settings(
        tmp_path,
        git_egress_proxy_url="https://egress-proxy.internal:8443",
    )
    ws = tmp_path / "workspaces" / "ws_clone_proxy"
    mgr = GitWorkspaceManager(task_id="t-clone-proxy", workspace_path=ws, settings=proxy_settings)

    clone_calls = []
    real_run = subprocess.run

    def fake_run(cmd, env=None, **kwargs):
        if "check-ref-format" in cmd:
            return real_run(cmd, env=env, **kwargs)
        if "clone" in cmd:
            clone_calls.append((list(cmd), dict(env or {})))
            return subprocess.CompletedProcess(
                cmd,
                1,
                stdout="",
                stderr=f"proxy failed; Authorization: Basic {basic_b64} and {token}",
            )
        return real_run(cmd, env=env, **kwargs)

    monkeypatch.setattr(subprocess, "run", fake_run)

    with pytest.raises(GitWorkspaceError) as exc_info:
        mgr.initialize_workspace("https://github.com/org/repo.git", token=token)

    err_text = str(exc_info.value)
    assert token not in err_text
    assert basic_b64 not in err_text
    assert len(clone_calls) == 1

    clone_cmd, clone_env = clone_calls[0]
    assert "http.proxy=https://egress-proxy.internal:8443" in clone_cmd
    assert clone_env["HTTPS_PROXY"] == "https://egress-proxy.internal:8443"
    assert clone_env["HTTP_PROXY"] == "https://egress-proxy.internal:8443"
    assert clone_env["NO_PROXY"] == ""
    assert not (ws / ".git").exists()


@pytest.mark.asyncio
async def test_h4_async_git_subprocess_nonblocking_cancellation_and_timeout(tmp_path):
    """H4: _run_async_git_subprocess keeps event loop responsive and kills process groups on cancel/timeout."""
    import asyncio
    import os
    import subprocess
    import sys
    from app.repository.git_manager import GitWorkspaceError, _run_async_git_subprocess

    def _is_alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    # 1. Cancellation kills spawned process and keeps event loop responsive
    pid_file = tmp_path / "git_cancel.pid"
    script = (
        "import os, time; "
        f"open({str(pid_file)!r}, 'w').write(str(os.getpid())); "
        "time.sleep(30)"
    )
    ticks = 0

    async def _heartbeat():
        nonlocal ticks
        for _ in range(10):
            ticks += 1
            await asyncio.sleep(0.01)

    task = asyncio.create_task(
        _run_async_git_subprocess(
            [sys.executable, "-c", script],
            env=os.environ.copy(),
            timeout_seconds=30.0,
        )
    )
    hb = asyncio.create_task(_heartbeat())
    for _ in range(100):
        if pid_file.exists() and pid_file.read_text().strip():
            break
        await asyncio.sleep(0.01)
    await hb
    assert ticks == 10  # Event loop remained responsive while subprocess was running

    pid = int(pid_file.read_text().strip())
    assert _is_alive(pid)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    for _ in range(50):
        if not _is_alive(pid):
            break
        await asyncio.sleep(0.02)
    assert not _is_alive(pid)

    # 2. Timeout kills spawned process and raises TimeoutExpired
    pid_file_to = tmp_path / "git_timeout.pid"
    script_to = (
        "import os, time; "
        f"open({str(pid_file_to)!r}, 'w').write(str(os.getpid())); "
        "time.sleep(30)"
    )
    with pytest.raises(subprocess.TimeoutExpired):
        await _run_async_git_subprocess(
            [sys.executable, "-c", script_to],
            env=os.environ.copy(),
            timeout_seconds=0.8,
        )
    pid_to = int(pid_file_to.read_text().strip())
    for _ in range(50):
        if not _is_alive(pid_to):
            break
        await asyncio.sleep(0.02)
    assert not _is_alive(pid_to)


@pytest.mark.asyncio
async def test_h4_git_manager_concurrent_async_calls_and_ainit_apush(tmp_path):
    """H4: ainitialize_workspace, apush, and concurrent aget_status/aget_diff/aget_active_branch_name work safely."""
    import asyncio
    from git import Repo as GitRepo
    from app.config.settings import Settings

    remotes_root = tmp_path / "remotes"
    remotes_root.mkdir(exist_ok=True)
    bare_repo = remotes_root / "origin.git"
    GitRepo.init(str(bare_repo), bare=True)

    seed_ws = tmp_path / "seed"
    seed_repo = GitRepo.clone_from(str(bare_repo), str(seed_ws))
    (seed_ws / "README.md").write_text("hello\n")
    seed_repo.index.add(["README.md"])
    seed_repo.index.commit("init")
    seed_repo.git.branch("-M", "main")
    seed_repo.remotes.origin.push("main")

    workspaces_root = tmp_path / "workspaces"
    workspaces_root.mkdir(exist_ok=True)
    settings = Settings(
        app_env="testing",
        workspaces_root=workspaces_root,
        allow_local_git_repositories=True,
        allowed_local_git_roots=[str(remotes_root)],
    )
    ws = workspaces_root / "task-h4-async"
    mgr = GitWorkspaceManager(task_id="task-h4-async", workspace_path=ws, settings=settings)

    branch = await mgr.ainitialize_workspace(
        repository_url=str(bare_repo),
        base_branch="main",
        working_branch="agent-fix/h4",
    )
    assert branch == "agent-fix/h4"

    # Modify file and exercise concurrent async read/status/diff with fresh manager (_repo is None)
    (ws / "README.md").write_text("hello h4\n")
    mgr2 = GitWorkspaceManager(task_id="task-h4-async", workspace_path=ws, settings=settings)
    status_res, diff_res, active_branch = await asyncio.gather(
        mgr2.aget_status(),
        mgr2.aget_diff(against_branch="main"),
        mgr2.aget_active_branch_name(),
    )
    assert "README.md" in status_res["modified"]
    assert "hello h4" in diff_res
    assert active_branch == "agent-fix/h4"

    sha = await mgr2.acommit("feat: h4 async commit")
    assert sha
    pushed = await mgr2.apush(branch_name="agent-fix/h4")
    assert pushed == "agent-fix/h4"


@pytest.mark.asyncio
async def test_h4_partial_clone_cleanup_on_cancel_failure_and_ownership_guard(tmp_path, monkeypatch):
    """H4: ainitialize_workspace cleans up partial clones on cancel/failure without deleting superseded workspaces."""
    import asyncio
    from app.config.settings import Settings
    import app.repository.git_manager as gm_mod

    remotes_root = tmp_path / "remotes"
    remotes_root.mkdir(exist_ok=True)
    bare_repo = remotes_root / "partial.git"
    from git import Repo as GitRepo
    GitRepo.init(str(bare_repo), bare=True)

    workspaces_root = tmp_path / "workspaces"
    workspaces_root.mkdir(exist_ok=True)
    settings = Settings(
        app_env="testing",
        workspaces_root=workspaces_root,
        allow_local_git_repositories=True,
        allowed_local_git_roots=[str(remotes_root)],
    )
    ws = workspaces_root / "task-partial-clone"
    mgr = GitWorkspaceManager(task_id="task-partial-clone", workspace_path=ws, settings=settings)

    # 1. Cancellation during clone removes partial .git/workspace
    clone_started = asyncio.Event()

    async def cancel_clone_subproc(cmd, *, env, cwd=None, timeout_seconds=30.0):
        (ws / ".git").mkdir(parents=True, exist_ok=True)
        (ws / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
        clone_started.set()
        await asyncio.sleep(30)
        return "", "", 0

    monkeypatch.setattr(gm_mod, "_run_async_git_subprocess", cancel_clone_subproc)

    t = asyncio.create_task(mgr.ainitialize_workspace(repository_url=str(bare_repo)))
    await clone_started.wait()
    t.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t

    assert not (ws / ".git").exists()
    assert not ws.exists()
    assert mgr._repo is None

    # 2. Failure during clone removes partial .git/workspace
    async def fail_clone_subproc(cmd, *, env, cwd=None, timeout_seconds=30.0):
        (ws / ".git").mkdir(parents=True, exist_ok=True)
        return "", "fatal: clone failed", 128

    monkeypatch.setattr(gm_mod, "_run_async_git_subprocess", fail_clone_subproc)
    with pytest.raises(GitWorkspaceError, match="Failed to clone/initialize repository"):
        await mgr.ainitialize_workspace(repository_url=str(bare_repo))
    assert not ws.exists()

    # 3. Ownership guard: superseded init_id cannot delete a newer operation's workspace
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "keep.txt").write_text("owned by newer init")
    mgr._active_init_id = "newer-init-id"
    mgr._cleanup_failed_initialize("stale-init-id")
    assert (ws / "keep.txt").exists()


@pytest.mark.asyncio
async def test_h4_git_manager_cleanup_serialized_against_concurrent_repo_ops(tmp_path):
    """H4: _state_lock serializes repository operations and cleanup without holding locks across awaits."""
    import asyncio
    from app.config.settings import Settings

    workspaces_root = tmp_path / "workspaces"
    workspaces_root.mkdir(exist_ok=True)
    settings = Settings(app_env="testing", workspaces_root=workspaces_root)
    ws = workspaces_root / "task-concurrent-cleanup"
    mgr = GitWorkspaceManager(task_id="task-concurrent-cleanup", workspace_path=ws, settings=settings)
    mgr.init_local_empty_repo()
    (ws / "file.txt").write_text("v1\n")
    await mgr.acommit("init")
    (ws / "file.txt").write_text("v2\n")

    # Concurrent status + diff + commit followed by concurrent status + cleanup must not raise race errors
    st, diff, sha = await asyncio.gather(
        mgr.aget_status(),
        mgr.aget_diff(),
        mgr.acommit("v2"),
    )
    assert isinstance(st, dict)
    assert isinstance(diff, str)
    assert sha

    results = await asyncio.gather(
        mgr.aget_status(),
        asyncio.to_thread(mgr.cleanup),
        return_exceptions=True,
    )
    # cleanup must succeed; aget_status either ran before cleanup or raised GitWorkspaceError cleanly after
    assert results[1] is None
    if isinstance(results[0], Exception):
        assert isinstance(results[0], GitWorkspaceError)
