"""Unit tests for configuration loading and validation."""

from pathlib import Path
import pytest
from pydantic import ValidationError

from app.config.settings import Settings


def test_settings_default_values(tmp_path):
    """Test standard settings initialization."""
    settings = Settings(
        workspaces_root=tmp_path / "workspaces",
        database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
    )
    assert settings.app_name == "AI Software Engineer Agent"
    assert settings.app_env in ["development", "testing", "production"]
    assert settings.sandbox_execution_timeout_seconds == 120
    assert settings.require_human_approval_for_destructive_actions is True
    assert settings.knowledge_enabled is True
    assert settings.knowledge_database_url == "sqlite+aiosqlite:///./data/knowledge.db"
    assert settings.knowledge_okf_root == Path("./data/knowledge_okf")
    assert settings.knowledge_context_max_chars == 8000


def test_knowledge_settings_env_overrides(monkeypatch, tmp_path):
    """Test environment variable overrides for knowledge settings."""
    okf_dir = tmp_path / "env_okf"
    db_url = f"sqlite+aiosqlite:///{tmp_path}/env_db/knowledge.db"
    monkeypatch.setenv("KNOWLEDGE_ENABLED", "false")
    monkeypatch.setenv("KNOWLEDGE_DATABASE_URL", db_url)
    monkeypatch.setenv("KNOWLEDGE_OKF_ROOT", str(okf_dir))
    monkeypatch.setenv("KNOWLEDGE_CONTEXT_MAX_CHARS", "12000")

    settings = Settings(
        workspaces_root=tmp_path / "workspaces",
        database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
    )
    assert settings.knowledge_enabled is False
    assert settings.knowledge_database_url == db_url
    assert settings.knowledge_okf_root == okf_dir
    assert settings.knowledge_context_max_chars == 12000


@pytest.mark.parametrize("valid_chars", [500, 8000, 100_000])
def test_knowledge_context_max_chars_valid_boundaries(tmp_path, valid_chars):
    """Verify inclusive bounds [500, 100_000] succeed."""
    settings = Settings(
        workspaces_root=tmp_path / "workspaces",
        database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
        knowledge_context_max_chars=valid_chars,
    )
    assert settings.knowledge_context_max_chars == valid_chars


@pytest.mark.parametrize("invalid_chars", [0, 499, 100_001, -1])
def test_knowledge_context_max_chars_invalid_boundaries(tmp_path, invalid_chars):
    """Verify out-of-range knowledge_context_max_chars values raise ValidationError."""
    with pytest.raises(ValidationError):
        Settings(
            workspaces_root=tmp_path / "workspaces",
            database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
            knowledge_context_max_chars=invalid_chars,
        )


def test_settings_ensure_directories(tmp_path):
    """Test directory creation helper for app and knowledge storage."""
    workspace_dir = tmp_path / "custom_workspaces"
    knowledge_okf_dir = tmp_path / "knowledge_okf"
    settings = Settings(
        workspaces_root=workspace_dir,
        database_url=f"sqlite+aiosqlite:///{tmp_path}/data/test.db",
        knowledge_database_url=f"sqlite+aiosqlite:///{tmp_path}/knowledge_db/knowledge.db",
        knowledge_okf_root=knowledge_okf_dir,
    )
    settings.ensure_directories()
    assert workspace_dir.exists()
    assert (tmp_path / "data").exists()
    assert (tmp_path / "knowledge_db").is_dir()
    assert knowledge_okf_dir.is_dir()


def test_ensure_directories_skips_knowledge_when_disabled(tmp_path):
    """Verify knowledge directories are not created when knowledge_enabled=False."""
    knowledge_db_dir = tmp_path / "disabled_kdb"
    knowledge_okf_dir = tmp_path / "disabled_okf"
    settings = Settings(
        workspaces_root=tmp_path / "workspaces",
        database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
        knowledge_enabled=False,
        knowledge_database_url=f"sqlite+aiosqlite:///{knowledge_db_dir}/knowledge.db",
        knowledge_okf_root=knowledge_okf_dir,
    )
    settings.ensure_directories()
    assert not knowledge_db_dir.exists()
    assert not knowledge_okf_dir.exists()


@pytest.mark.parametrize(
    "memory_url",
    [
        "sqlite+aiosqlite:///:memory:",
        "sqlite:///:memory:",
        "sqlite+aiosqlite:///file::memory:?cache=shared&uri=true",
        "sqlite+aiosqlite:///file:mem_test?mode=memory&cache=shared&uri=true",
    ],
)
def test_ensure_directories_skips_memory_knowledge_databases(tmp_path, monkeypatch, memory_url):
    """Verify :memory: and mode=memory SQLite URLs do not create spurious directories."""
    monkeypatch.chdir(tmp_path)
    okf_dir = tmp_path / "okf_root"
    settings = Settings(
        workspaces_root=tmp_path / "workspaces",
        database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
        knowledge_database_url=memory_url,
        knowledge_okf_root=okf_dir,
    )
    settings.ensure_directories()
    assert okf_dir.is_dir()
    assert not (tmp_path / ":memory:").exists()
    assert not (tmp_path / "file:").exists()
    assert not (tmp_path / "file:mem_test").exists()


def test_ensure_directories_creates_parent_for_file_uri_sqlite(tmp_path):
    """Verify file: URI file-backed SQLite URLs create their parent directory."""
    kdb_dir = tmp_path / "uri_db_dir"
    okf_dir = tmp_path / "okf_root"
    settings = Settings(
        workspaces_root=tmp_path / "workspaces",
        database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
        knowledge_database_url=f"sqlite+aiosqlite:///file:{kdb_dir}/knowledge.db?uri=true",
        knowledge_okf_root=okf_dir,
    )
    settings.ensure_directories()
    assert kdb_dir.is_dir()
    assert okf_dir.is_dir()


@pytest.mark.parametrize("bad_okf", ["", "   ", "bad\x00path"])
def test_knowledge_okf_root_rejects_empty_or_null(tmp_path, bad_okf):
    """Verify empty, whitespace, and null-byte knowledge_okf_root strings fail validation."""
    with pytest.raises(ValidationError):
        Settings(
            workspaces_root=tmp_path / "workspaces",
            database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
            knowledge_okf_root=bad_okf,
        )


def test_ensure_directories_rejects_filesystem_root_okf(tmp_path, monkeypatch):
    """Verify filesystem root '/' is rejected without creating fallback dirs."""
    monkeypatch.chdir(tmp_path)
    settings = Settings(
        workspaces_root=tmp_path / "workspaces",
        database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
        knowledge_database_url="sqlite+aiosqlite:///:memory:",
        knowledge_okf_root=Path("/"),
    )
    with pytest.raises(ValueError, match="filesystem root"):
        settings.ensure_directories()
    assert not (tmp_path / "data" / "knowledge_okf").exists()


def test_ensure_directories_rejects_regular_file_at_okf_root(tmp_path):
    """Verify regular file existing at knowledge_okf_root is rejected."""
    not_a_dir = tmp_path / "okf_file"
    not_a_dir.write_text("occupied", encoding="utf-8")
    settings = Settings(
        workspaces_root=tmp_path / "workspaces",
        database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
        knowledge_database_url="sqlite+aiosqlite:///:memory:",
        knowledge_okf_root=not_a_dir,
    )
    with pytest.raises(ValueError, match="not a directory"):
        settings.ensure_directories()


def test_ensure_directories_rejects_symlink_and_broken_symlink_okf_root(tmp_path):
    """Verify both valid and broken symlinks at knowledge_okf_root are rejected."""
    real_dir = tmp_path / "real_okf"
    real_dir.mkdir()
    okf_symlink = tmp_path / "okf_symlink"
    okf_symlink.symlink_to(real_dir)

    settings_valid_link = Settings(
        workspaces_root=tmp_path / "workspaces",
        database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
        knowledge_database_url="sqlite+aiosqlite:///:memory:",
        knowledge_okf_root=okf_symlink,
    )
    with pytest.raises(ValueError, match="symlink"):
        settings_valid_link.ensure_directories()

    broken_symlink = tmp_path / "broken_okf_symlink"
    broken_symlink.symlink_to(tmp_path / "nonexistent_target")
    settings_broken_link = Settings(
        workspaces_root=tmp_path / "workspaces",
        database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
        knowledge_database_url="sqlite+aiosqlite:///:memory:",
        knowledge_okf_root=broken_symlink,
    )
    with pytest.raises(ValueError, match="symlink"):
        settings_broken_link.ensure_directories()


def test_ensure_directories_rejects_okf_root_inside_workspaces_root(tmp_path):
    """Verify OKF root equal to, nested under, or symlink-resolving into workspaces_root is rejected."""
    ws_root = tmp_path / "workspaces"
    ws_root.mkdir()

    # Equal to workspaces_root
    with pytest.raises(ValueError, match="must not be inside workspaces_root"):
        Settings(
            workspaces_root=ws_root,
            database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
            knowledge_database_url="sqlite+aiosqlite:///:memory:",
            knowledge_okf_root=ws_root,
        ).ensure_directories()

    # Nested inside workspaces_root
    nested_okf = ws_root / "okf_inside"
    with pytest.raises(ValueError, match="must not be inside workspaces_root"):
        Settings(
            workspaces_root=ws_root,
            database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
            knowledge_database_url="sqlite+aiosqlite:///:memory:",
            knowledge_okf_root=nested_okf,
        ).ensure_directories()
    assert not nested_okf.exists()

    # Parent symlink pointing inside workspaces_root
    ws_sub = ws_root / "task_dir"
    ws_sub.mkdir()
    parent_link = tmp_path / "link_to_ws"
    parent_link.symlink_to(ws_sub)
    via_symlink = parent_link / "okf"
    with pytest.raises(ValueError, match="must not be inside workspaces_root"):
        Settings(
            workspaces_root=ws_root,
            database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
            knowledge_database_url="sqlite+aiosqlite:///:memory:",
            knowledge_okf_root=via_symlink,
        ).ensure_directories()
    assert not (ws_sub / "okf").exists()

    # Symlink inside workspaces_root pointing outside workspaces_root must still be rejected
    outside_target = tmp_path / "outside_dir"
    outside_target.mkdir()
    ws_escape_link = ws_root / "escape_link"
    ws_escape_link.symlink_to(outside_target)
    with pytest.raises(ValueError, match="must not be inside workspaces_root"):
        Settings(
            workspaces_root=ws_root,
            database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
            knowledge_database_url="sqlite+aiosqlite:///:memory:",
            knowledge_okf_root=ws_escape_link / "okf",
        ).ensure_directories()
    assert not (outside_target / "okf").exists()


def test_ensure_directories_rejects_broken_ancestor_and_symlink_loop_okf_root(tmp_path):
    """Verify broken ancestor symlinks and symlink loops fail before directory creation."""
    ws_root = tmp_path / "workspaces"
    broken_ancestor = tmp_path / "broken_ancestor"
    missing_target = tmp_path / "missing_target"
    broken_ancestor.symlink_to(missing_target)

    with pytest.raises(ValueError, match="broken or unreadable symlink"):
        Settings(
            workspaces_root=ws_root,
            database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
            knowledge_database_url="sqlite+aiosqlite:///:memory:",
            knowledge_okf_root=broken_ancestor / "sub" / "okf",
        ).ensure_directories()
    assert not missing_target.exists()

    loop_a = tmp_path / "loop_a"
    loop_b = tmp_path / "loop_b"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)
    with pytest.raises(
        ValueError,
        match="Too many levels of symbolic links|broken or unreadable symlink|Failed resolving",
    ):
        Settings(
            workspaces_root=ws_root,
            database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
            knowledge_database_url="sqlite+aiosqlite:///:memory:",
            knowledge_okf_root=loop_a / "sub" / "okf",
        ).ensure_directories()


@pytest.mark.parametrize(
    "bad_sqlite_url",
    [
        "",
        "   ",
        "sqlite+aiosqlite://[invalid",
        "sqlite+aiosqlite://somehost/knowledge.db",
        "sqlite+aiosqlite:///file:/tmp/knowledge.db",
        "sqlite+aiosqlite:///./data/knowledge.db?uri=true",
        "sqlite+aiosqlite:///./data/knowledge.db?mode=memory",
        "sqlite+aiosqlite:///file:memdb?mode=ro&uri=true",
        "sqlite+aiosqlite:///:unknown_special:",
    ],
)
def test_ensure_directories_rejects_malformed_sqlite_urls_without_creating_okf_dir(
    tmp_path, bad_sqlite_url
):
    """Verify malformed SQLite URLs raise ValueError and do not leave OKF directory created."""
    okf_dir = tmp_path / "should_not_exist_okf"
    settings = Settings(
        workspaces_root=tmp_path / "workspaces",
        database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
        knowledge_database_url=bad_sqlite_url,
        knowledge_okf_root=okf_dir,
    )
    with pytest.raises(ValueError):
        settings.ensure_directories()
    assert not okf_dir.exists()


def test_ensure_directories_does_not_create_db_dir_when_okf_root_invalid(tmp_path):
    """Verify invalid knowledge_okf_root prevents creating knowledge_database_url parent directory."""
    ws_root = tmp_path / "workspaces"
    kdb_dir = tmp_path / "should_not_exist_kdb"
    settings = Settings(
        workspaces_root=ws_root,
        database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
        knowledge_database_url=f"sqlite+aiosqlite:///{kdb_dir}/knowledge.db",
        knowledge_okf_root=ws_root / "invalid_okf",
    )
    with pytest.raises(ValueError, match="must not be inside workspaces_root"):
        settings.ensure_directories()
    assert not kdb_dir.exists()
    assert not (ws_root / "invalid_okf").exists()


def test_ensure_directories_allows_non_sqlite_knowledge_url(tmp_path):
    """Verify unsupported/non-SQLite backends skip SQLite dir creation without erroring."""
    okf_dir = tmp_path / "okf_non_sqlite"
    settings = Settings(
        workspaces_root=tmp_path / "workspaces",
        database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
        knowledge_database_url="postgresql+asyncpg://localhost/knowledge",
        knowledge_okf_root=okf_dir,
    )
    settings.ensure_directories()
    assert okf_dir.is_dir()


def test_sandbox_fallback_defaults_and_non_dev_rejection(tmp_path):
    """Verify local sandbox fallback defaults to False and cannot be enabled outside development."""
    default_settings = Settings(
        workspaces_root=tmp_path / "workspaces",
        database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
    )
    assert default_settings.require_docker_sandbox is True
    assert default_settings.allow_local_sandbox_fallback is False

    with pytest.raises(ValidationError, match="allow_local_sandbox_fallback"):
        Settings(
            app_env="production",
            allow_local_sandbox_fallback=True,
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


def _prod_base_kwargs(tmp_path: Path) -> dict:
    from pydantic import SecretStr
    from app.config.settings import ProvisionedCredential

    return {
        "app_env": "production",
        "debug": False,
        "auth_secret_key": SecretStr("x" * 32),
        "api_credentials": [
            ProvisionedCredential(
                principal_id="svc-user",
                secret_hash="pbkdf2_sha256$100000$AAAAAAAAAAAAAAAAAAAAAA==$AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=",
            )
        ],
        "cors_allowed_origins": ["https://app.example.com"],
        "workspaces_root": tmp_path / "workspaces",
        "database_url": f"sqlite+aiosqlite:///{tmp_path}/test.db",
    }


def test_git_repository_security_defaults(tmp_path):
    """Verify C3 repository security settings default to fail-closed values."""
    settings = Settings(
        workspaces_root=tmp_path / "workspaces",
        database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
    )
    assert settings.allow_local_git_repositories is False
    assert settings.allowed_local_git_roots == []
    assert settings.allowed_git_hosts == ["github.com"]
    assert settings.allow_arbitrary_git_hosts is False
    assert settings.allow_http_git_urls is False
    assert settings.git_follow_redirects is False
    assert settings.git_egress_proxy_url is None


def test_git_repository_production_restrictions(tmp_path):
    """Verify production forbids local repos, HTTP git URLs, and arbitrary hosts without proxy."""
    base = _prod_base_kwargs(tmp_path)
    prod_ok = Settings(**base)
    assert prod_ok.app_env == "production"

    local_root = tmp_path / "local_repos"
    local_root.mkdir()
    with pytest.raises(ValidationError, match="allow_local_git_repositories"):
        Settings(
            **base,
            allow_local_git_repositories=True,
            allowed_local_git_roots=[local_root],
        )

    with pytest.raises(ValidationError, match="allow_http_git_urls"):
        Settings(**base, allow_http_git_urls=True)

    with pytest.raises(ValidationError, match="git_egress_proxy_url"):
        Settings(**base, allow_arbitrary_git_hosts=True)

    prod_with_proxy = Settings(
        **base,
        allow_arbitrary_git_hosts=True,
        git_egress_proxy_url="https://egress-proxy.internal:8443",
    )
    assert prod_with_proxy.allow_arbitrary_git_hosts is True
    assert prod_with_proxy.git_egress_proxy_url == "https://egress-proxy.internal:8443"


def test_allowed_local_git_roots_validation(tmp_path):
    """Verify local repo access requires non-empty, narrow, valid directory roots."""
    import tempfile

    with pytest.raises(ValidationError, match="allowed_local_git_roots must be non-empty"):
        Settings(
            app_env="testing",
            allow_local_git_repositories=True,
            allowed_local_git_roots=[],
            workspaces_root=tmp_path / "workspaces",
            database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
        )

    file_root = tmp_path / "not_a_dir.txt"
    file_root.write_text("x", encoding="utf-8")

    for bad_root in (
        Path("/"),
        Path.home(),
        Path(tempfile.gettempdir()),
        Path("/tmp"),
        Path("/etc"),
        Path("/usr"),
        Path("/opt"),
        Path("/private/var"),
        tmp_path / "workspaces",
        tmp_path / "workspaces" / "nested",
        file_root,
        "",
        "   ",
        ".",
        "bad\x00root",
    ):
        with pytest.raises(ValidationError):
            Settings(
                app_env="testing",
                allow_local_git_repositories=True,
                allowed_local_git_roots=[bad_root],
                workspaces_root=tmp_path / "workspaces",
                database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
            )

    # Symlink to a broad root or to workspaces_root is rejected
    ws_dir = tmp_path / "workspaces"
    ws_dir.mkdir(exist_ok=True)
    ws_symlink = tmp_path / "ws_alias"
    ws_symlink.symlink_to(ws_dir)
    etc_symlink = tmp_path / "etc_alias"
    etc_symlink.symlink_to(Path("/etc"))
    for symlink_root in (ws_symlink, etc_symlink):
        with pytest.raises(ValidationError):
            Settings(
                app_env="testing",
                allow_local_git_repositories=True,
                allowed_local_git_roots=[symlink_root],
                workspaces_root=ws_dir,
                database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
            )

    scoped_root = tmp_path / "allowed_repos"
    scoped_root.mkdir()
    ok = Settings(
        app_env="testing",
        allow_local_git_repositories=True,
        allowed_local_git_roots=[scoped_root],
        workspaces_root=tmp_path / "workspaces",
        database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
    )
    assert ok.allowed_local_git_roots == [scoped_root.resolve()]


def test_allowed_git_hosts_normalization_and_rejection(tmp_path):
    """Verify allowed_git_hosts normalizes valid hosts and rejects wildcards/malformed entries."""
    ok = Settings(
        allowed_git_hosts=[" GitHub.COM. ", "git.corp.example", "github.com"],
        workspaces_root=tmp_path / "workspaces",
        database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
    )
    assert ok.allowed_git_hosts == ["github.com", "git.corp.example"]

    for bad_host in (
        "*",
        "*.github.com",
        "",
        "   ",
        "localhost",
        "intranet",
        "127.0.0.1",
        "169.254.169.254",
        "::1",
        "[::1]",
        "2001:db8::1",
        "https://github.com",
        "github.com/org",
        "github.com:443",
        "user@github.com",
        "-bad.example.com",
        "bad..example.com",
    ):
        with pytest.raises(ValidationError):
            Settings(
                allowed_git_hosts=[bad_host],
                workspaces_root=tmp_path / "workspaces",
                database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
            )


def test_git_egress_proxy_url_validation(tmp_path):
    """Verify git_egress_proxy_url accepts clean HTTP/HTTPS proxies and rejects unsafe URLs."""
    for good_proxy in ("http://proxy.internal:8080", "https://proxy.internal:8443/"):
        s = Settings(
            git_egress_proxy_url=good_proxy,
            workspaces_root=tmp_path / "workspaces",
            database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
        )
        assert s.git_egress_proxy_url == good_proxy

    for bad_proxy in (
        "",
        "   ",
        "socks5://proxy.internal:1080",
        "http://user:pass@proxy.internal:8080",
        "http://proxy.internal:8080?foo=bar",
        "http://proxy.internal:8080#frag",
        "http://proxy.internal:8080/subpath",
        "http://:8080",
        "http://proxy.internal:99999",
    ):
        with pytest.raises(ValidationError):
            Settings(
                git_egress_proxy_url=bad_proxy,
                workspaces_root=tmp_path / "workspaces",
                database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
            )


@pytest.mark.parametrize("env_name", ["development", "testing", "production"])
def test_git_follow_redirects_rejected_in_all_environments(tmp_path, env_name):
    """Verify git_follow_redirects=True is rejected across development, testing, and production."""
    kwargs = (
        _prod_base_kwargs(tmp_path)
        if env_name == "production"
        else {
            "app_env": env_name,
            "workspaces_root": tmp_path / "workspaces",
            "database_url": f"sqlite+aiosqlite:///{tmp_path}/test.db",
        }
    )
    with pytest.raises(ValidationError, match="git_follow_redirects"):
        Settings(**kwargs, git_follow_redirects=True)
