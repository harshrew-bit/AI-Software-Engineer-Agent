"""Application Settings using Pydantic Settings."""

import os
import stat
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional
from urllib.parse import unquote, urlsplit
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import make_url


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
    llm_timeout_seconds: int = 60
    # Gemini API Retry Settings
    gemini_max_retries: int = 2
    gemini_retry_delay_seconds: float = 5.0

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
    require_human_approval_for_destructive_actions: bool = True

    # Workflow Constraints
    max_debug_retries: int = 5

    # Knowledge Pipeline Settings (M2F)
    knowledge_enabled: bool = True
    knowledge_database_url: str = "sqlite+aiosqlite:///./data/knowledge.db"
    knowledge_okf_root: Path = Field(default=Path("./data/knowledge_okf"))
    knowledge_context_max_chars: int = Field(default=8000, ge=500, le=100_000)

    # GitHub Settings
    github_token: Optional[str] = Field(default=None, alias="GITHUB_TOKEN")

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
