"""Application Settings using Pydantic Settings."""

import base64
import binascii
import ipaddress
import os
import re
import stat
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional
from urllib.parse import unquote, urlsplit
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import make_url

MIN_PBKDF2_ITERATIONS = 100_000
MAX_PBKDF2_ITERATIONS = 2_000_000


class ProvisionedCredential(BaseModel):
    """Server-provisioned API credential mapped to a principal ID (salted PBKDF2 hash only)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    principal_id: str = Field(..., min_length=1, max_length=128)
    secret_hash: str = Field(..., min_length=1)
    is_admin: bool = False

    @field_validator("principal_id")
    @classmethod
    def _validate_principal_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("principal_id must be a non-empty string")
        if cleaned == "legacy":
            raise ValueError("principal_id cannot be reserved value 'legacy'")
        return cleaned

    @field_validator("secret_hash")
    @classmethod
    def _validate_secret_hash(cls, value: str) -> str:
        parts = value.split("$")
        if len(parts) != 4 or parts[0] != "pbkdf2_sha256":
            raise ValueError(
                "secret_hash must use salted PBKDF2 format 'pbkdf2_sha256$<iterations>$<salt_b64>$<digest_b64>'"
            )
        if not parts[1].isdigit():
            raise ValueError("Malformed pbkdf2_sha256 iteration count")
        try:
            iterations = int(parts[1])
            salt = base64.urlsafe_b64decode(parts[2].encode("ascii"))
            digest = base64.urlsafe_b64decode(parts[3].encode("ascii"))
        except (ValueError, UnicodeEncodeError, binascii.Error) as exc:
            raise ValueError("Malformed pbkdf2_sha256 secret_hash encoding") from exc
        if iterations < MIN_PBKDF2_ITERATIONS or iterations > MAX_PBKDF2_ITERATIONS:
            raise ValueError(
                f"PBKDF2 iterations must be between {MIN_PBKDF2_ITERATIONS} and {MAX_PBKDF2_ITERATIONS}"
            )
        if len(salt) < 16 or len(digest) != 32:
            raise ValueError("secret_hash salt must be >=16 bytes and SHA-256 digest must be 32 bytes")
        return value

    def __repr__(self) -> str:
        return (
            f"ProvisionedCredential(principal_id={self.principal_id!r}, "
            f"is_admin={self.is_admin!r}, secret_hash='***')"
        )


class Settings(BaseSettings):
    """Central configuration for AI Software Engineer Agent."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # General App Settings
    app_name: str = "AI Software Engineer Agent"
    app_env: Literal["development", "testing", "production"] = "development"
    debug: bool = True
    port: int = 8000
    host: str = "0.0.0.0"
    reload_dirs: list[str] = ["app"]
    reload_excludes: list[str] = ["temp_workspaces*", "tests*", "data*", "*.db*"]

    # LLM Settings
    default_llm_provider: Literal["gemini", "mock", "openai", "anthropic"] = Field(
        default="gemini", alias="LLM_PROVIDER"
    )
    gemini_api_key: Optional[str] = Field(default=None, alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-2.5-pro", alias="GEMINI_MODEL")
    openai_api_key: Optional[str] = Field(default=None, alias="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-4o-mini", alias="OPENAI_MODEL")
    openai_max_retries: int = 3
    openai_retry_delay_seconds: float = 2.0
    llm_temperature: float = 0.2
    llm_max_tokens: int = 8192
    llm_timeout_seconds: int = Field(default=60, gt=0)
    # Gemini API Retry & Concurrency Settings
    gemini_max_retries: int = 2
    gemini_retry_delay_seconds: float = 5.0
    gemini_max_concurrency: int = Field(default=8, gt=0, alias="GEMINI_MAX_CONCURRENCY")

    # Database Settings
    database_url: str = "sqlite+aiosqlite:///./data/agent_tasks.db"
    db_echo: bool = False

    # Workspace & File Management
    workspaces_root: Path = Field(default=Path("./temp_workspaces"))
    max_file_read_bytes: int = 100_000  # 100 KB max to avoid overloading context
    max_search_results: int = 50

    # Execution & Sandbox
    docker_sandbox_image: str = "python:3.12-slim"
    sandbox_execution_timeout_seconds: int = 120
    sandbox_memory_limit: str = "2g"
    sandbox_cpu_limit: float = 2.0
    require_docker_sandbox: bool = True
    allow_local_sandbox_fallback: bool = False
    require_human_approval_for_destructive_actions: bool = True

    @model_validator(mode="after")
    def _validate_sandbox_settings(self) -> "Settings":
        """Enforce fail-closed sandbox settings and disallow unsafe fallback outside development."""
        if self.allow_local_sandbox_fallback and self.app_env != "development":
            raise ValueError(
                "allow_local_sandbox_fallback can only be enabled when app_env='development'"
            )
        if not self.require_docker_sandbox and self.app_env != "development":
            raise ValueError(
                "require_docker_sandbox cannot be disabled outside app_env='development'"
            )
        if not self.require_docker_sandbox and not self.allow_local_sandbox_fallback:
            raise ValueError(
                "Conflicting sandbox configuration: require_docker_sandbox=False requires allow_local_sandbox_fallback=True"
            )
        return self

    # Workflow Constraints
    max_debug_retries: int = 5

    # Knowledge Pipeline Settings (M2F)
    knowledge_enabled: bool = True
    knowledge_database_url: str = "sqlite+aiosqlite:///./data/knowledge.db"
    knowledge_okf_root: Path = Field(default=Path("./data/knowledge_okf"))
    knowledge_context_max_chars: int = Field(default=8000, ge=500, le=100_000)
    knowledge_tool_max_chars: int = Field(default=6000, ge=500, le=32_000)
    knowledge_query_timeout_seconds: float = Field(default=5.0, gt=0.1, le=60.0)
    knowledge_refresh_on_stale: bool = True
    knowledge_max_coding_refreshes: int = Field(default=3, ge=0, le=20)
    knowledge_max_enrichment_refreshes: int = Field(default=2, ge=0, le=10)
    knowledge_verify_full_graph_on_every_query: bool = False

    # Authentication & CORS
    auth_enabled: bool = True
    auth_secret_key: Optional[SecretStr] = None
    auth_token_ttl_seconds: int = Field(default=1800, ge=60, le=3600)
    api_credentials: list[ProvisionedCredential] = Field(default_factory=list)
    auth_rate_limit_max_attempts: int = Field(default=10, ge=1, le=1000)
    auth_rate_limit_window_seconds: int = Field(default=60, ge=1, le=3600)
    cors_allowed_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ]
    )
    cors_allow_credentials: bool = False

    # GitHub Settings
    github_token: Optional[str] = Field(default=None, alias="GITHUB_TOKEN")

    # Repository & Git Security Settings (C3)
    allow_local_git_repositories: bool = False
    allowed_local_git_roots: list[Path] = Field(default_factory=list)
    allowed_git_hosts: list[str] = Field(default_factory=lambda: ["github.com"])
    allow_arbitrary_git_hosts: bool = False
    allow_http_git_urls: bool = False
    git_follow_redirects: bool = False
    git_egress_proxy_url: Optional[str] = None

    @field_validator("allowed_local_git_roots", mode="before")
    @classmethod
    def _validate_local_git_roots_input(cls, value: object) -> object:
        if value is None:
            return []
        if not isinstance(value, list):
            return value
        for item in value:
            if isinstance(item, str):
                cleaned = item.strip()
                if not cleaned or cleaned in (".", "..") or "\x00" in item:
                    raise ValueError(
                        f"allowed_local_git_roots entry must be a specific non-empty path: {item!r}"
                    )
            elif isinstance(item, Path):
                raw = os.fspath(item)
                if not raw or not raw.strip() or raw.strip() in (".", "..") or "\x00" in raw:
                    raise ValueError(
                        f"allowed_local_git_roots entry must be a specific non-empty path: {item!r}"
                    )
        return value

    @field_validator("allowed_git_hosts")
    @classmethod
    def _validate_allowed_git_hosts(cls, value: list[str]) -> list[str]:
        hostname_re = re.compile(
            r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)+$"
        )
        normalized: list[str] = []
        seen: set[str] = set()
        for raw_host in value:
            if not isinstance(raw_host, str):
                raise ValueError("allowed_git_hosts entries must be strings")
            cleaned = raw_host.strip().lower()
            if cleaned.endswith("."):
                cleaned = cleaned[:-1]
            if not cleaned or "*" in cleaned:
                raise ValueError(
                    f"Invalid or wildcard entry in allowed_git_hosts: {raw_host!r}"
                )
            ip_candidate = cleaned.strip("[]")
            try:
                ipaddress.ip_address(ip_candidate)
            except ValueError:
                pass
            else:
                raise ValueError(
                    f"IP address literals are not permitted in allowed_git_hosts: {raw_host!r}"
                )
            if not hostname_re.match(cleaned) or len(cleaned) > 253:
                raise ValueError(
                    f"Malformed or single-label hostname in allowed_git_hosts: {raw_host!r}"
                )
            if cleaned not in seen:
                seen.add(cleaned)
                normalized.append(cleaned)
        return normalized

    @field_validator("git_egress_proxy_url")
    @classmethod
    def _validate_git_egress_proxy_url(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("git_egress_proxy_url must be a string")
        cleaned = value.strip()
        if not cleaned or "\x00" in cleaned or any(ch.isspace() for ch in cleaned):
            raise ValueError("git_egress_proxy_url must be a non-empty URL without whitespace")
        parsed = urlsplit(cleaned)
        scheme = parsed.scheme.lower()
        if scheme not in ("http", "https"):
            raise ValueError(
                f"Unsupported scheme in git_egress_proxy_url: {parsed.scheme!r}"
            )
        if parsed.username or parsed.password:
            raise ValueError("git_egress_proxy_url must not contain embedded credentials")
        if parsed.query or parsed.fragment:
            raise ValueError("git_egress_proxy_url must not contain query or fragment components")
        if not parsed.hostname:
            raise ValueError("git_egress_proxy_url must include a valid hostname")
        try:
            _ = parsed.port
        except ValueError as exc:
            raise ValueError(f"Invalid port in git_egress_proxy_url: {value!r}") from exc
        if parsed.path not in ("", "/"):
            raise ValueError("git_egress_proxy_url must not include a path component")
        return cleaned

    @staticmethod
    def _resolve_and_validate_local_git_root(
        root: Path, workspaces_root: Optional[Path] = None
    ) -> Path:
        raw_str = os.fspath(root)
        if not raw_str or not raw_str.strip() or "\x00" in raw_str:
            raise ValueError("allowed_local_git_roots entries must be non-empty paths")
        abs_root = Path(os.path.abspath(raw_str))
        resolved = abs_root.resolve(strict=False)

        broad_candidates = (
            Path(resolved.anchor),
            Path.home(),
            Path(tempfile.gettempdir()),
            Path("/tmp"),
            Path("/var/tmp"),
            Path("/private/tmp"),
            Path("/private/var/tmp"),
            Path("/private/var"),
            Path("/private"),
            Path("/var"),
            Path("/etc"),
            Path("/usr"),
            Path("/bin"),
            Path("/sbin"),
            Path("/opt"),
            Path("/lib"),
            Path("/lib64"),
            Path("/System"),
            Path("/Library"),
            Path("/Applications"),
            Path("/Users"),
            Path("/home"),
        )
        broad_roots = {p.resolve(strict=False) for p in broad_candidates}
        if resolved in broad_roots or resolved.parent == resolved or not resolved.name:
            raise ValueError(
                f"allowed_local_git_roots entry is overly broad or unsafe: {root!r}"
            )
        if workspaces_root is not None:
            ws_resolved = Path(os.path.abspath(os.fspath(workspaces_root))).resolve(strict=False)
            if resolved == ws_resolved or resolved.is_relative_to(ws_resolved) or ws_resolved.is_relative_to(resolved):
                raise ValueError(
                    f"allowed_local_git_roots entry cannot overlap workspaces_root: {root!r}"
                )
        if resolved.exists() and not resolved.is_dir():
            raise ValueError(
                f"allowed_local_git_roots entry must be a directory: {root!r}"
            )
        return resolved

    @model_validator(mode="after")
    def _validate_git_repository_settings(self) -> "Settings":
        """Enforce fail-closed repository URL, local root, redirect, and egress proxy policies."""
        if self.git_follow_redirects:
            raise ValueError(
                "git_follow_redirects=True is not permitted; Git HTTP redirects must remain disabled"
            )

        if self.app_env == "production":
            if self.allow_local_git_repositories:
                raise ValueError(
                    "allow_local_git_repositories cannot be enabled when app_env='production'"
                )
            if self.allow_http_git_urls:
                raise ValueError(
                    "allow_http_git_urls cannot be enabled when app_env='production'"
                )
            if self.allow_arbitrary_git_hosts and not self.git_egress_proxy_url:
                raise ValueError(
                    "allow_arbitrary_git_hosts=True in production requires git_egress_proxy_url"
                )

        if self.allow_local_git_repositories and not self.allowed_local_git_roots:
            raise ValueError(
                "allowed_local_git_roots must be non-empty when allow_local_git_repositories=True"
            )

        self.allowed_local_git_roots = [
            self._resolve_and_validate_local_git_root(root, self.workspaces_root)
            for root in self.allowed_local_git_roots
        ]
        return self

    @field_validator("cors_allowed_origins")
    @classmethod
    def _normalize_cors_origins(cls, value: list[str]) -> list[str]:
        normalized: list[str] = []
        for origin in value:
            cleaned = origin.strip()
            if not cleaned:
                raise ValueError("cors_allowed_origins cannot contain empty entries")
            if "*" in cleaned and cleaned != "*":
                raise ValueError(
                    f"Malformed wildcard origin in cors_allowed_origins: {origin!r}"
                )
            normalized.append(cleaned)
        return normalized

    @model_validator(mode="after")
    def _validate_auth_and_cors_settings(self) -> "Settings":
        """Enforce fail-closed auth, signing key, credential, and CORS rules."""
        seen_principals: set[str] = set()
        for cred in self.api_credentials:
            if cred.principal_id in seen_principals:
                raise ValueError(
                    f"Duplicate principal_id in api_credentials: {cred.principal_id!r}"
                )
            seen_principals.add(cred.principal_id)

        if self.cors_allow_credentials and "*" in self.cors_allowed_origins:
            raise ValueError(
                "cors_allow_credentials=True cannot be combined with wildcard '*' in cors_allowed_origins"
            )
        if not self.auth_enabled and self.app_env != "development":
            raise ValueError(
                "auth_enabled=False is only permitted when app_env='development'"
            )
        if self.app_env == "production":
            if self.debug:
                raise ValueError("debug=True is not permitted when app_env='production'")
            secret = (
                self.auth_secret_key.get_secret_value()
                if self.auth_secret_key is not None
                else ""
            )
            if len(secret.encode("utf-8")) < 32:
                raise ValueError(
                    "auth_secret_key must be at least 32 bytes when app_env='production'"
                )
            if not self.api_credentials:
                raise ValueError(
                    "At least one provisioned credential in api_credentials is required when app_env='production'"
                )
            if "*" in self.cors_allowed_origins:
                raise ValueError(
                    "Wildcard '*' in cors_allowed_origins is not permitted when app_env='production'"
                )
        return self

    @field_validator("knowledge_okf_root", mode="before")
    @classmethod
    def _validate_okf_root_input(cls, value: object) -> object:
        """Reject empty, whitespace-only, or null-byte knowledge_okf_root inputs."""
        if isinstance(value, str):
            if not value.strip() or "\x00" in value:
                raise ValueError("knowledge_okf_root must be a non-empty filesystem path")
        elif isinstance(value, Path):
            raw = os.fspath(value)
            if not raw or not raw.strip() or "\x00" in raw:
                raise ValueError("knowledge_okf_root must be a non-empty filesystem path")
        return value

    @staticmethod
    def _sqlite_parent_dir(database_url: str) -> Optional[Path]:
        """Validate SQLite URLs and return parent directory for file-backed DBs, else None."""
        if not isinstance(database_url, str) or not database_url.strip() or "\x00" in database_url:
            raise ValueError("knowledge_database_url must be a non-empty URL string")

        try:
            url = make_url(database_url)
        except Exception as exc:
            raise ValueError(
                f"Malformed knowledge_database_url {database_url!r}: {exc}"
            ) from exc

        if url.get_backend_name() != "sqlite":
            return None

        if url.host:
            raise ValueError(
                f"Malformed SQLite knowledge_database_url {database_url!r}: unexpected host {url.host!r}"
            )

        def _qvals(key: str) -> list[str]:
            vals: list[str] = []
            target = key.lower()
            for raw_k, raw_v in url.query.items():
                if raw_k.lower() == target:
                    if isinstance(raw_v, (tuple, list)):
                        vals.extend(str(item).lower() for item in raw_v)
                    else:
                        vals.append(str(raw_v).lower())
            return vals

        db = url.database
        if db is not None and "\x00" in db:
            raise ValueError(f"Malformed SQLite knowledge_database_url {database_url!r}: null byte")

        uri_vals = _qvals("uri")
        uri_flag = uri_vals[-1] if uri_vals else None
        mode_vals = _qvals("mode")
        mode = mode_vals[-1] if mode_vals else None
        if "ro" in mode_vals:
            raise ValueError("knowledge_database_url cannot use read-only mode=ro")

        if db is not None and db.startswith("file:"):
            if uri_flag != "true":
                raise ValueError(
                    "SQLite URI filenames starting with 'file:' require '?uri=true'"
                )
            parts = urlsplit(db)
            if parts.scheme.lower() != "file" or parts.fragment:
                raise ValueError(f"Malformed SQLite file URI in knowledge_database_url: {db!r}")
            if parts.netloc.lower() not in ("", "localhost"):
                raise ValueError(
                    f"Unsupported host {parts.netloc!r} in SQLite file URI"
                )
            if mode == "memory" or parts.path == ":memory:":
                return None
            decoded = unquote(parts.path)
            if not decoded or decoded.startswith(":"):
                raise ValueError(f"Unsupported or empty path in SQLite file URI: {db!r}")
            return Path(decoded).expanduser().parent

        if uri_flag == "true":
            raise ValueError(
                "SQLite URLs with '?uri=true' must use the 'file:' URI filename scheme"
            )

        sqlite_uri_params = {"mode", "cache", "vfs", "psow", "nolock", "immutable"}
        bad_params = sorted({k for k in url.query if k.lower() in sqlite_uri_params})
        if bad_params:
            raise ValueError(
                f"SQLite URI parameter(s) {bad_params} require a 'file:' URI and '?uri=true'"
            )

        if db in (None, "", ":memory:"):
            return None
        if db.startswith(":"):
            raise ValueError(f"Unsupported SQLite special target in knowledge_database_url: {db!r}")

        return Path(db).expanduser().parent

    @staticmethod
    def _validate_okf_root_path(okf_root: Path, workspaces_root: Path) -> Path:
        """Validate knowledge_okf_root safety and reject symlinks, roots, or workspace nesting."""
        raw_str = os.fspath(okf_root)
        if not raw_str or not raw_str.strip() or "\x00" in raw_str:
            raise ValueError("knowledge_okf_root must be a non-empty filesystem path")

        def _check_candidate(path: Path) -> None:
            if path == Path(path.anchor) or path.parent == path or not path.name:
                raise ValueError(f"knowledge_okf_root cannot be a filesystem root: '{okf_root}'")
            if path.is_symlink():
                raise ValueError(f"knowledge_okf_root cannot be a symlink: '{path}'")
            try:
                st = os.lstat(path)
            except FileNotFoundError:
                return
            except OSError as exc:
                raise ValueError(f"Failed inspecting knowledge_okf_root '{path}': {exc}") from exc
            if stat.S_ISLNK(st.st_mode):
                raise ValueError(f"knowledge_okf_root cannot be a symlink: '{path}'")
            if not stat.S_ISDIR(st.st_mode):
                raise ValueError(f"knowledge_okf_root exists and is not a directory: '{path}'")

        okf_abs = Path(os.path.abspath(raw_str))
        _check_candidate(okf_abs)

        # Inspect existing ancestor components so broken symlinks, loops, or file ancestors fail early.
        for ancestor in reversed(okf_abs.parents):
            if ancestor == Path(ancestor.anchor) or ancestor.parent == ancestor:
                continue
            try:
                anc_lstat = os.lstat(ancestor)
            except FileNotFoundError:
                break
            except OSError as exc:
                raise ValueError(
                    f"Failed inspecting knowledge_okf_root ancestor '{ancestor}': {exc}"
                ) from exc
            if stat.S_ISLNK(anc_lstat.st_mode):
                try:
                    anc_stat = os.stat(ancestor)
                except OSError as exc:
                    raise ValueError(
                        f"knowledge_okf_root traverses broken or unreadable symlink '{ancestor}': {exc}"
                    ) from exc
                if not stat.S_ISDIR(anc_stat.st_mode):
                    raise ValueError(
                        f"knowledge_okf_root ancestor symlink '{ancestor}' does not point to a directory"
                    )
            elif not stat.S_ISDIR(anc_lstat.st_mode):
                raise ValueError(
                    f"knowledge_okf_root ancestor '{ancestor}' exists and is not a directory"
                )

        try:
            canonical_parent = okf_abs.parent.resolve(strict=False)
            ws_abs = Path(os.path.abspath(os.fspath(workspaces_root)))
            ws_canonical = ws_abs.resolve(strict=False)
        except (OSError, RuntimeError) as exc:
            raise ValueError(
                f"Failed resolving path for knowledge_okf_root '{okf_root}': {exc}"
            ) from exc

        if canonical_parent.exists() and not canonical_parent.is_dir():
            raise ValueError(
                f"knowledge_okf_root parent exists and is not a directory: '{canonical_parent}'"
            )

        okf_canonical = canonical_parent / okf_abs.name
        _check_candidate(okf_canonical)

        if (
            okf_abs.is_relative_to(ws_abs)
            or okf_abs.is_relative_to(ws_canonical)
            or okf_canonical.is_relative_to(ws_abs)
            or okf_canonical.is_relative_to(ws_canonical)
        ):
            raise ValueError(
                f"knowledge_okf_root '{okf_canonical}' must not be inside workspaces_root '{ws_canonical}'"
            )

        return okf_canonical

    def ensure_directories(self) -> None:
        """Ensure necessary local directories exist."""
        self.workspaces_root.mkdir(parents=True, exist_ok=True)
        if "sqlite" in self.database_url:
            # Parse directory path from sqlite URL
            clean_url = self.database_url.split("sqlite+aiosqlite:///")[-1].split("sqlite:///")[-1]
            if clean_url and clean_url != ":memory:":
                db_file = Path(clean_url)
                if db_file.parent and str(db_file.parent) != ".":
                    db_file.parent.mkdir(parents=True, exist_ok=True)
                else:
                    Path("./data").mkdir(parents=True, exist_ok=True)

        if self.knowledge_enabled:
            # Validate all knowledge paths before creating any knowledge directories.
            knowledge_db_parent = self._sqlite_parent_dir(self.knowledge_database_url)
            okf_dir = self._validate_okf_root_path(
                self.knowledge_okf_root,
                self.workspaces_root,
            )
            if knowledge_db_parent is not None:
                knowledge_db_parent.mkdir(parents=True, exist_ok=True)
            okf_dir.mkdir(parents=True, exist_ok=True)


@lru_cache()
def get_settings() -> Settings:
    """Singleton getter for configuration settings."""
    settings = Settings()
    settings.ensure_directories()
    return settings
