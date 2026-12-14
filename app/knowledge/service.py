"""Orchestration service for repository knowledge graph construction, persistence, and OKF export (M2F.2)."""

from __future__ import annotations

import asyncio
import contextvars
import functools
import logging
import math
import os
import re
import shutil
import stat
import threading
import time
import tomllib
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from types import TracebackType
from typing import (
    Any,
    AsyncIterator,
    Awaitable,
    Callable,
    Dict,
    Iterable,
    List,
    Literal,
    Optional,
    Sequence,
    Set,
    Tuple,
    TypeVar,
    Union,
)
from uuid import uuid4

import sqlalchemy.exc

from app.config.settings import Settings
from app.knowledge.builder import KnowledgeGraphBuilder
from app.knowledge.fingerprints import (
    GitMetadata,
    SnapshotConsistencyError,
    compute_content_fingerprint,
    compute_file_fingerprints,
    extract_git_metadata,
)
from app.knowledge.ids import make_repository_id, make_snapshot_id
from app.knowledge.okf_serializer import (
    OKFExportResult,
    OKFSerializationError,
    OKFSerializer,
    _acquire_export_lock,
    _artifact_prefix_for_target,
    _discover_recovery_artifacts,
    _remove_recovery_dir,
    _target_exists_as_dir,
    _validate_and_resolve_output_dir,
    _validate_lock_timeout,
)
from app.knowledge.schema import (
    ConfigurationEntity,
    DependencyEntity,
    FrameworkEntity,
    KnowledgeEdge,
    ModuleEntity,
    RepositoryEntity,
    RepositorySnapshot,
    SymbolEntity,
)
from app.knowledge.sqlite_store import (
    ImportResolutionRecord,
    ModuleImportLink,
    RelatedTestMatch,
    SnapshotPersistenceError,
    SnapshotSummary,
    SQLiteKnowledgeStore,
)
from app.knowledge.validator import GraphValidationError
from app.repository_scanner.file_discovery import UnsafePathError, discover_files
from app.repository_scanner.models import DiscoveredFile, ScanFileIdentity

logger = logging.getLogger(__name__)

_T = TypeVar("_T")

_TASK_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_REQUIREMENTS_FILE_RE = re.compile(r"^requirements(?:[-_.][A-Za-z0-9._-]+)?\.txt$")

ReuseReason = Literal[
    "disabled",
    "no_candidate",
    "verified_reuse",
    "fingerprint_mismatch",
    "snapshot_missing",
    "legacy_snapshot_unverified",
    "integrity_verification_failed",
    "freshness_check_failed",
]

FreshnessReason = Literal[
    "verified_reuse",
    "no_candidate",
    "fingerprint_mismatch",
    "snapshot_missing",
    "legacy_snapshot_unverified",
    "integrity_verification_failed",
    "freshness_check_failed",
]

RetrievalFreshness = Literal[
    "verified_live",
    "refreshed",
    "stale_exhausted",
    "unavailable",
]

_RETRIEVAL_MAX_LIMIT = 50
_RETRIEVAL_MAX_OFFSET = 1000
_DIRECT_IMPORTS_RAW_CAP = 500
_TARGETED_ENRICHMENT_MAX_FILES = 5
_TARGETED_ENRICHMENT_ITEM_CAP = 10


@dataclass(frozen=True)
class GroupedImportTarget:
    """Grouped outgoing IMPORTS relationship targeting a unique Module or Dependency."""

    target_entity_type: Literal["Module", "Dependency"]
    target_id: str
    target_path_or_name: str
    target_module: Optional[ModuleEntity] = None
    target_dependency: Optional[DependencyEntity] = None
    imported_names: Tuple[str, ...] = ()
    edges: Tuple[KnowledgeEdge, ...] = ()


@dataclass(frozen=True)
class RepoArchitectureQueryResult:
    """Typed result returned by KnowledgeService.query_repo_architecture()."""

    success: bool
    snapshot_id: Optional[str]
    content_fingerprint: Optional[str] = None
    freshness: RetrievalFreshness = "verified_live"
    section: Literal["summary", "modules", "dependencies", "unresolved_imports"] = "summary"
    refreshed: bool = False
    refreshes_consumed: int = 0
    reason: Optional[str] = None
    error: Optional[str] = None
    repository: Optional[RepositoryEntity] = None
    total_files: int = 0
    total_modules: int = 0
    prod_module_count: int = 0
    test_module_count: int = 0
    total_symbols: int = 0
    modules: Tuple[ModuleEntity, ...] = ()
    frameworks: Tuple[FrameworkEntity, ...] = ()
    dependencies: Tuple[DependencyEntity, ...] = ()
    configurations: Tuple[ConfigurationEntity, ...] = ()
    unresolved_imports: Tuple[ImportResolutionRecord, ...] = ()
    limit: int = 30
    offset: int = 0
    returned: int = 0
    total_available: Optional[int] = None
    truncated: bool = False


@dataclass(frozen=True)
class ModuleKnowledgeQueryResult:
    """Typed result returned by KnowledgeService.inspect_module_knowledge()."""

    success: bool
    snapshot_id: Optional[str]
    content_fingerprint: Optional[str] = None
    freshness: RetrievalFreshness = "verified_live"
    file_path: str = ""
    refreshed: bool = False
    refreshes_consumed: int = 0
    reason: Optional[str] = None
    error: Optional[str] = None
    module: Optional[ModuleEntity] = None
    symbols: Tuple[SymbolEntity, ...] = ()
    symbols_truncated: bool = False
    direct_imports: Tuple[GroupedImportTarget, ...] = ()
    direct_imports_truncated: bool = False
    unresolved_imports: Tuple[ImportResolutionRecord, ...] = ()
    unresolved_imports_truncated: bool = False
    reverse_importers: Tuple[ModuleEntity, ...] = ()
    reverse_importers_truncated: bool = False
    limit: int = 25


@dataclass(frozen=True)
class SymbolQueryResult:
    """Typed result returned by KnowledgeService.query_symbols()."""

    success: bool
    snapshot_id: Optional[str]
    content_fingerprint: Optional[str] = None
    freshness: RetrievalFreshness = "verified_live"
    refreshed: bool = False
    refreshes_consumed: int = 0
    reason: Optional[str] = None
    error: Optional[str] = None
    symbols: Tuple[SymbolEntity, ...] = ()
    limit: int = 25
    offset: int = 0
    returned: int = 0
    truncated: bool = False


@dataclass(frozen=True)
class RelatedTestsQueryResult:
    """Typed result returned by KnowledgeService.query_related_tests()."""

    success: bool
    snapshot_id: Optional[str]
    content_fingerprint: Optional[str] = None
    freshness: RetrievalFreshness = "verified_live"
    file_path: str = ""
    min_confidence: Literal["all", "high", "medium"] = "all"
    refreshed: bool = False
    refreshes_consumed: int = 0
    reason: Optional[str] = None
    error: Optional[str] = None
    matches: Tuple[RelatedTestMatch, ...] = ()
    limit: int = 25
    returned: int = 0
    truncated: bool = False


@dataclass(frozen=True)
class TargetedRetrievalResult:
    """Bounded impact/test enrichment bundle returned for debugging and review nodes."""

    context: str
    snapshot_id: Optional[str]
    content_fingerprint: Optional[str] = None
    refreshes_consumed: int = 0
    freshness: RetrievalFreshness = "verified_live"
    error: Optional[str] = None


@dataclass(frozen=True)
class _SnapshotCheckOutcome:
    """Internal result of bounded Step A retrieval snapshot verification."""

    status: Literal[
        "verified_live",
        "stale",
        "knowledge_disabled",
        "snapshot_missing",
        "legacy_snapshot_unverified",
        "integrity_verification_failed",
        "workspace_identity_mismatch",
        "sqlite_error",
        "freshness_check_failed",
    ]
    store: Optional[SQLiteKnowledgeStore] = None
    snapshot_id: Optional[str] = None
    content_fingerprint: Optional[str] = None
    error: Optional[str] = None


@dataclass(frozen=True)
class _VerifiedOrRefreshedSnapshot:
    """Internal result after Step A verification and optional Step B refresh."""

    ok: bool
    store: Optional[SQLiteKnowledgeStore] = None
    snapshot_id: Optional[str] = None
    content_fingerprint: Optional[str] = None
    freshness: RetrievalFreshness = "verified_live"
    refreshed: bool = False
    refreshes_consumed: int = 0
    reason: Optional[str] = None
    error: Optional[str] = None


@dataclass(frozen=True)
class KnowledgeBuildMetadata:
    """Structured metadata describing how a repository analysis result was built or reused."""

    enabled: bool
    reused_snapshot: bool
    reuse_reason: ReuseReason
    snapshot_id: Optional[str]
    persisted: bool
    repo_id: Optional[str]
    commit_sha: Optional[str]
    content_fingerprint: Optional[str]
    graph_digest_version: Optional[str]
    graph_sha256: Optional[str]
    verified_at: Optional[datetime]
    okf_dir: Optional[Path]
    okf_mode_executed: Optional[Literal["full", "incremental", "no_op"]]
    okf_fallback_reason: Optional[str]
    total_files: int
    total_modules: int
    total_symbols: int
    framework_names: Tuple[str, ...]
    warnings: Tuple[str, ...] = ()


@dataclass(frozen=True)
class SnapshotFreshnessResult:
    """Result of best-effort workspace freshness and persisted graph integrity verification."""

    is_reusable: bool
    reason: FreshnessReason
    live_snapshot_id: Optional[str]
    live_repo_id: Optional[str]
    live_content_fingerprint: Optional[str]
    git_metadata: Optional[GitMetadata]
    verified_snapshot: Optional[RepositorySnapshot]
    verified_at: datetime
    error: Optional[str] = None


@dataclass(frozen=True)
class RepositoryKnowledgeAnalysis:
    """Complete deterministic knowledge analysis bundle returned for a task workspace."""

    file_list: Tuple[str, ...]
    detected_framework: str
    detected_test_command: Optional[str]
    repo_summary: str
    architectural_context: str
    metadata: KnowledgeBuildMetadata
    fallback_used: bool = False
    error: Optional[str] = None


@dataclass(frozen=True)
class _LiveWorkspaceIdentity:
    """Synchronous workspace scan/fingerprint identity using the builder's exact configuration."""

    resolved_root: Path
    git_metadata: GitMetadata
    content_fingerprint: str
    repo_id: str
    snapshot_id: str
    discovered_files: Tuple[DiscoveredFile, ...]


@dataclass(frozen=True)
class _ArchitecturalContextData:
    """Unified architectural context projection built from either SQLite queries or an in-memory snapshot."""

    snapshot_id: str
    repo_name: str
    repo_id: str
    commit_sha: Optional[str]
    default_branch: Optional[str]
    total_files: int
    total_modules: int
    total_symbols: int
    frameworks: Tuple[FrameworkEntity, ...]
    dependencies: Tuple[DependencyEntity, ...]
    configurations: Tuple[ConfigurationEntity, ...]
    prod_modules: Tuple[ModuleEntity, ...]
    test_modules: Tuple[ModuleEntity, ...]
    focus_paths: Tuple[str, ...]
    focus_modules: Dict[str, Optional[ModuleEntity]]
    focus_symbols: Dict[str, Tuple[SymbolEntity, ...]]
    focus_direct_imports: Dict[str, Tuple[ModuleImportLink, ...]]
    focus_reverse_importers: Dict[str, Tuple[ModuleEntity, ...]]
    focus_related_tests: Dict[str, Tuple[RelatedTestMatch, ...]]
    unresolved_resolutions: Tuple[ImportResolutionRecord, ...]


def _validate_task_id(task_id: str) -> str:
    """Validate task_id before any path joining or filesystem operation."""
    if not isinstance(task_id, str) or not task_id:
        raise ValueError("task_id must be a non-empty string")
    if "\x00" in task_id or "/" in task_id or "\\" in task_id:
        raise ValueError(f"Unsafe task_id {task_id!r}: path separators and null bytes are prohibited")
    if task_id in (".", "..") or ".." in task_id:
        raise ValueError(f"Unsafe task_id {task_id!r}: path traversal segments are prohibited")
    if not _TASK_ID_RE.fullmatch(task_id):
        raise ValueError(
            f"Invalid task_id {task_id!r}: must match {_TASK_ID_RE.pattern!r}"
        )
    return task_id


def _validate_close_timeout(close_drain_timeout_seconds: float) -> float:
    """Validate close_drain_timeout_seconds as a finite non-negative float."""
    if isinstance(close_drain_timeout_seconds, bool) or not isinstance(
        close_drain_timeout_seconds, (int, float)
    ):
        raise ValueError(
            f"close_drain_timeout_seconds must be a finite non-negative number, got {close_drain_timeout_seconds!r}"
        )
    try:
        value = float(close_drain_timeout_seconds)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(
            f"close_drain_timeout_seconds must be a finite non-negative number, got {close_drain_timeout_seconds!r}"
        ) from exc
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(
            f"close_drain_timeout_seconds must be a finite non-negative number, got {close_drain_timeout_seconds!r}"
        )
    return value


def _validate_positive_max_chars(value: int, *, name: str) -> int:
    """Validate positive integer character budget inputs."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _validate_retrieval_pagination(
    limit: int,
    *,
    offset: Optional[int] = None,
    max_limit: int = _RETRIEVAL_MAX_LIMIT,
    max_offset: int = _RETRIEVAL_MAX_OFFSET,
) -> Tuple[int, int]:
    """Validate retrieval pagination bounds (1 <= limit <= max_limit, 0 <= offset <= max_offset)."""
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1 or limit > max_limit:
        raise ValueError(f"limit must be an integer in [1, {max_limit}], got {limit!r}")
    validated_offset = 0 if offset is None else offset
    if (
        isinstance(validated_offset, bool)
        or not isinstance(validated_offset, int)
        or validated_offset < 0
        or validated_offset > max_offset
    ):
        raise ValueError(
            f"offset must be an integer in [0, {max_offset}], got {validated_offset!r}"
        )
    return limit, validated_offset


def _normalize_and_validate_repo_file_path(file_path: str) -> str:
    """Validate and normalize a workspace-relative POSIX file path for SQLite queries."""
    if not isinstance(file_path, str):
        raise ValueError("file_path must be a non-empty string")
    if "\x00" in file_path:
        raise ValueError(f"Unsafe file_path {file_path!r}: null bytes are prohibited")
    if "\\" in file_path:
        raise ValueError(f"Unsafe file_path {file_path!r}: backslashes are prohibited")

    cleaned = file_path.strip()
    if not cleaned:
        raise ValueError("file_path must be a non-empty string")

    while cleaned.startswith("./"):
        cleaned = cleaned[2:]

    if (
        not cleaned
        or cleaned == "."
        or cleaned.startswith("/")
        or os.path.isabs(cleaned)
        or re.match(r"^[A-Za-z]:", cleaned) is not None
    ):
        raise ValueError(
            f"Unsafe file_path {file_path!r}: path must be relative to the workspace root"
        )

    parts = [part for part in cleaned.split("/") if part]
    if not parts or any(part in (".", "..") for part in parts):
        raise ValueError(
            f"Unsafe file_path {file_path!r}: path traversal segments are prohibited"
        )

    return PurePosixPath(*parts).as_posix()


def _normalize_target_files_safe(target_files: Sequence[str]) -> Tuple[str, ...]:
    """Normalize, validate, deduplicate, and cap target_files safely for enrichment."""
    normalized: List[str] = []
    seen: Set[str] = set()
    for raw in target_files:
        if not isinstance(raw, str):
            continue
        try:
            rel = _normalize_and_validate_repo_file_path(raw)
        except ValueError:
            continue
        if rel not in seen:
            seen.add(rel)
            normalized.append(rel)
        if len(normalized) >= _TARGETED_ENRICHMENT_MAX_FILES:
            break
    return tuple(normalized)


def _group_direct_imports(
    links: Sequence[ModuleImportLink],
    *,
    limit: int,
) -> Tuple[Tuple[GroupedImportTarget, ...], bool]:
    """Group multiple IMPORTS edges to the same target entity deterministically."""
    order: List[Tuple[Literal["Module", "Dependency"], str]] = []
    buckets: Dict[Tuple[Literal["Module", "Dependency"], str], Dict[str, Any]] = {}

    for link in links:
        if link.target_entity_type == "Module" and link.target_module is not None:
            target_id = link.target_module.id
            target_name = link.target_module.file_path
        elif link.target_dependency is not None:
            target_id = link.target_dependency.id
            target_name = link.target_dependency.normalized_name
        else:
            continue

        key: Tuple[Literal["Module", "Dependency"], str] = (
            link.target_entity_type,
            target_id,
        )
        bucket = buckets.get(key)
        if bucket is None:
            bucket = {
                "target_entity_type": link.target_entity_type,
                "target_id": target_id,
                "target_path_or_name": target_name,
                "target_module": link.target_module,
                "target_dependency": link.target_dependency,
                "imported_names": [],
                "seen_names": set(),
                "edges": [],
            }
            buckets[key] = bucket
            order.append(key)

        bucket["edges"].append(link.edge)
        bindings = link.edge.metadata.get("bindings", ())
        if isinstance(bindings, list):
            for binding in bindings:
                if not isinstance(binding, dict):
                    continue
                raw_name = binding.get("imported_name") or binding.get("local_name")
                if isinstance(raw_name, str) and raw_name and raw_name not in bucket["seen_names"]:
                    bucket["seen_names"].add(raw_name)
                    bucket["imported_names"].append(raw_name)

    truncated = len(order) > limit
    grouped: List[GroupedImportTarget] = []
    for key in order[:limit]:
        bucket = buckets[key]
        grouped.append(
            GroupedImportTarget(
                target_entity_type=bucket["target_entity_type"],
                target_id=bucket["target_id"],
                target_path_or_name=bucket["target_path_or_name"],
                target_module=bucket["target_module"],
                target_dependency=bucket["target_dependency"],
                imported_names=tuple(bucket["imported_names"]),
                edges=tuple(bucket["edges"]),
            )
        )
    return tuple(grouped), truncated


def _canonical_abs_path(path: Path) -> Tuple[Path, Path]:
    """Return (abspath, resolved_path) for containment verification."""
    raw = os.fspath(path)
    abs_path = Path(os.path.abspath(raw))
    return abs_path, abs_path.resolve(strict=False)


def _normalize_focus_path(path: str) -> str:
    """Strip leading './' prefixes without corrupting hidden paths such as '.github/...'."""
    cleaned = path.strip()
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned


def _normalize_focus_paths(focus_paths: Sequence[str]) -> Tuple[str, ...]:
    """Normalize and deduplicate focus paths while preserving order."""
    normalized: List[str] = []
    for raw in focus_paths:
        if not raw:
            continue
        item = _normalize_focus_path(raw)
        if item and item not in normalized:
            normalized.append(item)
    return tuple(normalized)


def _pyproject_has_pytest_signal(
    *,
    configurations: Sequence[ConfigurationEntity] = (),
    workspace_path: Optional[Path] = None,
    file_list: Sequence[str] = (),
) -> bool:
    """Return True only when pyproject.toml configures pytest or declares pytest dependencies."""
    for cfg in configurations:
        if cfg.file_type == "pyproject.toml" or cfg.file_path == "pyproject.toml":
            tools = cfg.metadata.get("configured_tools")
            if isinstance(tools, (list, tuple, set)) and any(
                str(t).lower() == "pytest" for t in tools
            ):
                return True

    if workspace_path is not None and "pyproject.toml" in file_list:
        pp_file = workspace_path / "pyproject.toml"
        try:
            if pp_file.is_file() and not pp_file.is_symlink():
                parsed = tomllib.loads(
                    pp_file.read_text(encoding="utf-8", errors="ignore")
                )
                tool = parsed.get("tool")
                if isinstance(tool, dict) and "pytest" in tool:
                    return True
                project = parsed.get("project")
                raw_deps: List[Any] = []
                if isinstance(project, dict):
                    raw_deps.extend(project.get("dependencies") or [])
                    opt = project.get("optional-dependencies")
                    if isinstance(opt, dict):
                        for grp in opt.values():
                            if isinstance(grp, list):
                                raw_deps.extend(grp)
                dep_groups = parsed.get("dependency-groups")
                if isinstance(dep_groups, dict):
                    for grp in dep_groups.values():
                        if isinstance(grp, list):
                            raw_deps.extend(grp)
                for item in raw_deps:
                    if isinstance(item, str) and re.match(
                        r"^\s*pytest(?:-asyncio|-mock)?(?:\b|\[|[<>=!~;])",
                        item,
                        re.IGNORECASE,
                    ):
                        return True
                poetry = tool.get("poetry") if isinstance(tool, dict) else None
                if isinstance(poetry, dict):
                    for key in ("dependencies", "dev-dependencies"):
                        sec = poetry.get(key)
                        if isinstance(sec, dict) and any(
                            k.lower() in ("pytest", "pytest-asyncio", "pytest-mock")
                            for k in sec
                        ):
                            return True
                    groups = poetry.get("group")
                    if isinstance(groups, dict):
                        for grp in groups.values():
                            if isinstance(grp, dict) and isinstance(
                                grp.get("dependencies"), dict
                            ):
                                if any(
                                    k.lower()
                                    in ("pytest", "pytest-asyncio", "pytest-mock")
                                    for k in grp["dependencies"]
                                ):
                                    return True
        except (OSError, tomllib.TOMLDecodeError, ValueError):
            pass

    return False


def _infer_framework_from_files(file_list: Sequence[str]) -> str:
    """Determine fallback language/platform label matching app/graph/nodes.py conventions."""
    has_python = any(
        f.endswith(".py")
        or f == "pyproject.toml"
        or f.endswith("/pyproject.toml")
        or f == "setup.py"
        or f.endswith("/setup.py")
        or _REQUIREMENTS_FILE_RE.fullmatch(Path(f).name) is not None
        for f in file_list
    )
    if has_python:
        return "Python"

    has_node = any(
        f.endswith("package.json")
        or f.endswith((".js", ".ts", ".jsx", ".tsx", ".mjs", ".cjs"))
        for f in file_list
    )
    if has_node:
        return "Node.js"

    has_rust = any(f.endswith("Cargo.toml") or f.endswith(".rs") for f in file_list)
    if has_rust:
        return "Rust"

    has_go = any(f.endswith("go.mod") or f.endswith(".go") for f in file_list)
    if has_go:
        return "Go"

    return "Python"


def _has_root_or_python_test_signals(
    file_list: Sequence[str],
    *,
    frameworks: Sequence[FrameworkEntity] = (),
    dependencies: Sequence[DependencyEntity] = (),
    modules: Sequence[ModuleEntity] = (),
    configurations: Sequence[ConfigurationEntity] = (),
    workspace_path: Optional[Path] = None,
) -> Optional[str]:
    """Infer deterministic test command preserving app/graph/nodes.py and RunTestsTool precedence."""
    fw_names_lower = {fw.name.lower() for fw in frameworks}
    dep_names_lower = {dep.normalized_name.lower() for dep in dependencies}

    has_pytest_framework = "pytest" in fw_names_lower or any(
        mod.test_framework == "pytest" for mod in modules
    )
    has_python_test_modules = any(mod.is_test_file and mod.language == "python" for mod in modules)
    has_pytest_dep = any(
        pkg in dep_names_lower for pkg in ("pytest", "pytest-asyncio", "pytest-mock")
    )

    has_python_test_files = any(
        (
            f == "pytest.ini"
            or (
                f.endswith(".py")
                and (
                    f.startswith("tests/")
                    or "/tests/" in f
                    or (
                        "/" not in f
                        and (f.startswith("test_") or f.endswith("_test.py"))
                    )
                )
            )
        )
        for f in file_list
    )

    has_pyproject_pytest = _pyproject_has_pytest_signal(
        configurations=configurations,
        workspace_path=workspace_path,
        file_list=file_list,
    )

    has_req_pytest = False
    if (
        not (
            has_pytest_framework
            or has_python_test_modules
            or has_pytest_dep
            or has_python_test_files
            or has_pyproject_pytest
        )
        and workspace_path is not None
        and "requirements.txt" in file_list
    ):
        req_file = workspace_path / "requirements.txt"
        try:
            if req_file.is_file() and not req_file.is_symlink():
                if "pytest" in req_file.read_text(encoding="utf-8", errors="ignore"):
                    has_req_pytest = True
        except OSError:
            pass

    if (
        has_pytest_framework
        or has_python_test_modules
        or has_pytest_dep
        or has_python_test_files
        or has_pyproject_pytest
        or has_req_pytest
    ):
        return "pytest -v"

    has_python_files = any(f.endswith(".py") for f in file_list) or bool(modules)
    has_root_package_json = "package.json" in file_list
    has_any_package_json = any(f.endswith("package.json") for f in file_list)
    if has_root_package_json or (not has_python_files and has_any_package_json):
        return "npm test"

    has_root_cargo_toml = "Cargo.toml" in file_list
    has_any_cargo_toml = any(f.endswith("Cargo.toml") for f in file_list)
    if has_root_cargo_toml or (not has_python_files and has_any_cargo_toml):
        return "cargo test"

    has_root_go_mod = "go.mod" in file_list
    has_any_go_mod = any(f.endswith("go.mod") for f in file_list)
    if has_root_go_mod or (not has_python_files and has_any_go_mod):
        return "go test ./..."

    if has_python_files:
        return "pytest -v"

    return "pytest -v"


def _infer_framework_and_test_command(
    file_list: Sequence[str],
    *,
    frameworks: Sequence[FrameworkEntity] = (),
    dependencies: Sequence[DependencyEntity] = (),
    modules: Sequence[ModuleEntity] = (),
    configurations: Sequence[ConfigurationEntity] = (),
    workspace_path: Optional[Path] = None,
) -> Tuple[str, Optional[str], Tuple[str, ...]]:
    """Deterministically infer detected_framework, detected_test_command, and sorted framework_names."""
    sorted_frameworks = sorted(frameworks, key=lambda fw: (fw.name.lower(), fw.id))
    framework_names = tuple(dict.fromkeys(fw.name for fw in sorted_frameworks))

    non_testing = [fw for fw in sorted_frameworks if fw.category != "testing"]
    if non_testing:
        detected_framework = non_testing[0].name
    else:
        detected_framework = _infer_framework_from_files(file_list)

    detected_test_command = _has_root_or_python_test_signals(
        file_list,
        frameworks=sorted_frameworks,
        dependencies=dependencies,
        modules=modules,
        configurations=configurations,
        workspace_path=workspace_path,
    )
    return detected_framework, detected_test_command, framework_names


def _format_repo_summary(
    *,
    file_list: Sequence[str],
    detected_framework: str,
    detected_test_command: Optional[str],
    framework_names: Sequence[str] = (),
    total_modules: Optional[int] = None,
    test_module_count: Optional[int] = None,
    total_symbols: Optional[int] = None,
    dependency_count: Optional[int] = None,
    configuration_count: Optional[int] = None,
) -> str:
    """Format repository summary preserving legacy header lines expected downstream."""
    lines: List[str] = [
        f"Repository contains {len(file_list)} files.",
        f"Detected Framework: {detected_framework}",
        f"Detected Test Command: {detected_test_command or 'None'}",
        "Key files:",
        *[f"  - {path}" for path in file_list[:15]],
    ]
    if total_modules is not None:
        detail_parts = [f"Modules: {total_modules}"]
        if test_module_count is not None:
            detail_parts.append(f"Test Modules: {test_module_count}")
        if total_symbols is not None:
            detail_parts.append(f"Symbols: {total_symbols}")
        if dependency_count is not None:
            detail_parts.append(f"Dependencies: {dependency_count}")
        if configuration_count is not None:
            detail_parts.append(f"Configurations: {configuration_count}")
        lines.append("Knowledge Graph Stats: " + ", ".join(detail_parts))
    if framework_names:
        lines.append("Detected Frameworks: " + ", ".join(framework_names))
    return "\n".join(lines)


def _bound_context_text(sections: Sequence[str], max_chars: int) -> str:
    """Join formatted sections cleanly without exceeding max_chars."""
    joined = "\n\n".join(s for s in sections if s.strip())
    if len(joined) <= max_chars:
        return joined

    marker = "\n...[truncated]"
    if max_chars <= len(marker):
        return joined[:max_chars]

    cutoff = max_chars - len(marker)
    head = joined[:cutoff].rstrip()
    return f"{head}{marker}"[:max_chars]


def _format_architectural_context(
    data: _ArchitecturalContextData,
    *,
    max_chars: int,
) -> str:
    """Format deterministic bounded architectural context from _ArchitecturalContextData."""
    sections: List[str] = []

    header_lines = [
        f"# Repository Architectural Context: {data.repo_name}",
        f"- Snapshot ID: {data.snapshot_id}",
        f"- Repository ID: {data.repo_id}",
        f"- Commit SHA: {data.commit_sha or 'uncommitted'}",
        f"- Default Branch: {data.default_branch or 'unknown'}",
        (
            f"- Counts: files={data.total_files}, modules={data.total_modules} "
            f"(prod={len(data.prod_modules)}, test={len(data.test_modules)}), "
            f"symbols={data.total_symbols}, dependencies={len(data.dependencies)}, "
            f"configurations={len(data.configurations)}"
        ),
    ]
    sections.append("\n".join(header_lines))

    stack_lines = ["## Frameworks, Configurations & Dependencies"]
    if data.frameworks:
        fw_desc = ", ".join(f"{fw.name} ({fw.category})" for fw in data.frameworks[:20])
        stack_lines.append(f"- Frameworks: {fw_desc}")
    else:
        stack_lines.append("- Frameworks: none detected")

    if data.configurations:
        cfg_desc = ", ".join(
            f"{cfg.file_path} [{cfg.file_type}]" for cfg in data.configurations[:20]
        )
        stack_lines.append(f"- Configurations: {cfg_desc}")
    else:
        stack_lines.append("- Configurations: none")

    if data.dependencies:
        dep_desc = ", ".join(
            f"{dep.normalized_name} ({dep.ecosystem})" for dep in data.dependencies[:30]
        )
        if len(data.dependencies) > 30:
            dep_desc += f", ... (+{len(data.dependencies) - 30} more)"
        stack_lines.append(f"- External Dependencies: {dep_desc}")
    else:
        stack_lines.append("- External Dependencies: none")
    sections.append("\n".join(stack_lines))

    mod_lines = ["## Module Inventory"]
    if data.prod_modules:
        mod_lines.append("- Production Modules:")
        for mod in data.prod_modules[:25]:
            sym_count = len(data.focus_symbols.get(mod.file_path, ()))
            extra = f", focus_symbols={sym_count}" if mod.file_path in data.focus_symbols else ""
            err_note = f", parse_error={mod.parse_error}" if mod.parse_error else ""
            mod_lines.append(
                f"  - {mod.file_path} ({mod.module_name}, lines={mod.line_count or 0}{extra}{err_note})"
            )
    else:
        mod_lines.append("- Production Modules: none")

    if data.test_modules:
        mod_lines.append("- Test Modules:")
        for mod in data.test_modules[:20]:
            mod_lines.append(f"  - {mod.file_path} ({mod.module_name})")
    else:
        mod_lines.append("- Test Modules: none")
    sections.append("\n".join(mod_lines))

    focus_targets = list(data.focus_paths)
    if not focus_targets and data.prod_modules:
        focus_targets = [mod.file_path for mod in data.prod_modules[:5]]

    if focus_targets:
        focus_lines = ["## Module Details, Imports & Test Coverage"]
        for path in focus_targets:
            mod = data.focus_modules.get(path)
            if mod is None:
                focus_lines.append(f"### {path} (not a tracked Python module)")
            else:
                focus_lines.append(f"### {mod.file_path} ({mod.module_name})")
            syms = data.focus_symbols.get(path, ())
            if syms:
                sym_desc = ", ".join(
                    f"{sym.kind}:{sym.qualified_name}@L{sym.start_line}" for sym in syms[:15]
                )
                focus_lines.append(f"  - Symbols: {sym_desc}")
            imports = data.focus_direct_imports.get(path, ())
            if imports:
                imp_targets: List[str] = []
                for link in imports[:15]:
                    if link.target_module is not None:
                        imp_targets.append(link.target_module.file_path)
                    elif link.target_dependency is not None:
                        imp_targets.append(f"pkg:{link.target_dependency.normalized_name}")
                if imp_targets:
                    focus_lines.append("  - Direct Imports: " + ", ".join(imp_targets))
            rev_imps = data.focus_reverse_importers.get(path, ())
            if rev_imps:
                focus_lines.append(
                    "  - Reverse Importers: " + ", ".join(m.file_path for m in rev_imps[:15])
                )
            tests = data.focus_related_tests.get(path, ())
            if tests:
                test_desc = ", ".join(
                    f"{t.test_symbol.qualified_name} [{t.test_file_path}, {t.confidence}]"
                    for t in tests[:15]
                )
                focus_lines.append(f"  - Related Tests: {test_desc}")
        sections.append("\n".join(focus_lines))

    if data.unresolved_resolutions:
        res_lines = ["## Ambiguous & Unresolved Imports"]
        for rec in data.unresolved_resolutions[:20]:
            reason = rec.resolution.unresolved_reason or rec.resolution.target_kind
            res_lines.append(
                f"- {rec.source_file_path}: {rec.resolution.imported_name} "
                f"({rec.resolution.target_kind}: {reason})"
            )
        sections.append("\n".join(res_lines))

    return _bound_context_text(sections, max_chars)


def _extract_context_data_from_snapshot(
    snapshot: RepositorySnapshot,
    *,
    focus_paths: Sequence[str],
) -> _ArchitecturalContextData:
    """Build _ArchitecturalContextData directly from an in-memory RepositorySnapshot (no SQLite calls)."""
    modules_by_id: Dict[str, ModuleEntity] = {m.id: m for m in snapshot.modules}
    modules_by_path: Dict[str, ModuleEntity] = {m.file_path: m for m in snapshot.modules}
    deps_by_id: Dict[str, DependencyEntity] = {d.id: d for d in snapshot.dependencies}
    syms_by_id: Dict[str, SymbolEntity] = {s.id: s for s in snapshot.symbols}

    syms_by_module_id: Dict[str, List[SymbolEntity]] = {}
    for sym in snapshot.symbols:
        syms_by_module_id.setdefault(sym.module_id, []).append(sym)

    prod_modules = tuple(m for m in snapshot.modules if not m.is_test_file)
    test_modules = tuple(m for m in snapshot.modules if m.is_test_file)

    normalized_focus = _normalize_focus_paths(focus_paths)
    inspection_paths = list(normalized_focus[:10])
    if not inspection_paths:
        inspection_paths = [m.file_path for m in prod_modules[:5]]

    imports_from_mod: Dict[str, List[KnowledgeEdge]] = {}
    imports_to_mod: Dict[str, List[KnowledgeEdge]] = {}
    tests_by_target_id: Dict[str, List[KnowledgeEdge]] = {}
    for edge in snapshot.edges:
        if edge.relation_type == "IMPORTS":
            imports_from_mod.setdefault(edge.source_id, []).append(edge)
            imports_to_mod.setdefault(edge.target_id, []).append(edge)
        elif edge.relation_type == "TESTS":
            tests_by_target_id.setdefault(edge.target_id, []).append(edge)

    focus_modules: Dict[str, Optional[ModuleEntity]] = {}
    focus_symbols: Dict[str, Tuple[SymbolEntity, ...]] = {}
    focus_direct_imports: Dict[str, Tuple[ModuleImportLink, ...]] = {}
    focus_reverse_importers: Dict[str, Tuple[ModuleEntity, ...]] = {}
    focus_related_tests: Dict[str, Tuple[RelatedTestMatch, ...]] = {}

    mod_ordinal = {m.id: idx for idx, m in enumerate(snapshot.modules)}

    for path in inspection_paths:
        mod = modules_by_path.get(path)
        focus_modules[path] = mod
        if mod is None:
            focus_symbols[path] = ()
            focus_direct_imports[path] = ()
            focus_reverse_importers[path] = ()
        else:
            mod_syms = syms_by_module_id.get(mod.id, [])
            focus_symbols[path] = tuple(mod_syms[:30])

            direct_links: List[ModuleImportLink] = []
            for edge in sorted(imports_from_mod.get(mod.id, ()), key=lambda e: e.id)[:30]:
                target_mod = modules_by_id.get(edge.target_id)
                if target_mod is not None:
                    direct_links.append(
                        ModuleImportLink(
                            edge=edge,
                            target_entity_type="Module",
                            target_module=target_mod,
                            target_dependency=None,
                        )
                    )
                    continue
                target_dep = deps_by_id.get(edge.target_id)
                if target_dep is not None:
                    direct_links.append(
                        ModuleImportLink(
                            edge=edge,
                            target_entity_type="Dependency",
                            target_module=None,
                            target_dependency=target_dep,
                        )
                    )
            focus_direct_imports[path] = tuple(direct_links)

            rev_mods_by_id: Dict[str, ModuleEntity] = {}
            for edge in sorted(
                imports_to_mod.get(mod.id, ()),
                key=lambda e: (mod_ordinal.get(e.source_id, 10**9), e.id),
            ):
                src_mod = modules_by_id.get(edge.source_id)
                if src_mod is not None and src_mod.id not in rev_mods_by_id:
                    rev_mods_by_id[src_mod.id] = src_mod
                if len(rev_mods_by_id) >= 20:
                    break
            focus_reverse_importers[path] = tuple(rev_mods_by_id.values())

        target_ids: List[str] = []
        if mod is not None:
            target_ids.append(mod.id)
            target_ids.extend(sym.id for sym in syms_by_module_id.get(mod.id, ()))

        test_edges: List[KnowledgeEdge] = []
        for tid in target_ids:
            test_edges.extend(tests_by_target_id.get(tid, ()))
        test_edges.sort(key=lambda e: e.id)

        related: List[RelatedTestMatch] = []
        for edge in test_edges[:30]:
            test_sym = syms_by_id.get(edge.source_id)
            if test_sym is None:
                continue
            test_mod = modules_by_id.get(test_sym.module_id)
            if test_mod is None:
                continue
            target_entity: Union[ModuleEntity, SymbolEntity, None] = modules_by_id.get(edge.target_id)
            target_type: Literal["Module", "Symbol"] = "Module"
            target_qname: Optional[str] = None
            target_path = path
            if isinstance(target_entity, ModuleEntity):
                target_qname = target_entity.module_name
                target_path = target_entity.file_path
            else:
                target_sym = syms_by_id.get(edge.target_id)
                if target_sym is None:
                    continue
                target_entity = target_sym
                target_type = "Symbol"
                target_qname = target_sym.qualified_name
                owner_mod = modules_by_id.get(target_sym.module_id)
                target_path = owner_mod.file_path if owner_mod is not None else path

            evidence = tuple(edge.metadata.get("evidence_records", ()))
            confidence = getattr(edge.provenance, "confidence", "medium")
            related.append(
                RelatedTestMatch(
                    edge=edge,
                    test_symbol=test_sym,
                    test_module=test_mod,
                    test_file_path=test_mod.file_path,
                    target_entity=target_entity,
                    target_entity_type=target_type,
                    target_file_path=target_path,
                    target_qualified_name=target_qname,
                    confidence=confidence,  # type: ignore[arg-type]
                    evidence_records=evidence,  # type: ignore[arg-type]
                )
            )
        focus_related_tests[path] = tuple(related)

    obs_to_mod: Dict[str, ModuleEntity] = {
        obs.id: mod for mod in snapshot.modules for obs in mod.import_observations
    }
    unresolved: List[ImportResolutionRecord] = []
    for res in sorted(
        snapshot.import_resolutions,
        key=lambda r: (r.observation_id, r.binding_ordinal),
    ):
        if res.target_kind not in ("ambiguous", "unresolved"):
            continue
        owner_mod = obs_to_mod.get(res.observation_id)
        if owner_mod is None:
            continue
        unresolved.append(
            ImportResolutionRecord(
                source_module_id=owner_mod.id,
                source_file_path=owner_mod.file_path,
                resolution=res,
            )
        )
        if len(unresolved) >= 30:
            break

    return _ArchitecturalContextData(
        snapshot_id=snapshot.id,
        repo_name=snapshot.repository.name,
        repo_id=snapshot.repository.id,
        commit_sha=snapshot.commit_sha,
        default_branch=snapshot.repository.default_branch,
        total_files=len(snapshot.file_inventory),
        total_modules=len(snapshot.modules),
        total_symbols=len(snapshot.symbols),
        frameworks=tuple(sorted(snapshot.frameworks, key=lambda fw: (fw.name.lower(), fw.id))),
        dependencies=tuple(
            sorted(snapshot.dependencies, key=lambda d: (d.normalized_name.lower(), d.id))
        ),
        configurations=tuple(sorted(snapshot.configurations, key=lambda c: c.file_path)),
        prod_modules=prod_modules,
        test_modules=test_modules,
        focus_paths=normalized_focus,
        focus_modules=focus_modules,
        focus_symbols=focus_symbols,
        focus_direct_imports=focus_direct_imports,
        focus_reverse_importers=focus_reverse_importers,
        focus_related_tests=focus_related_tests,
        unresolved_resolutions=tuple(unresolved),
    )


def _compute_live_workspace_identity(
    workspace_path: Union[str, Path],
    builder: KnowledgeGraphBuilder,
) -> _LiveWorkspaceIdentity:
    """Compute live workspace snapshot identity matching KnowledgeGraphBuilder configuration."""
    raw_root = Path(workspace_path)
    if not raw_root.exists():
        raise FileNotFoundError(f"Repository path does not exist: {raw_root}")
    if not raw_root.is_dir():
        raise NotADirectoryError(f"Repository path is not a directory: {raw_root}")
    resolved_root = raw_root.resolve()

    scan_config = builder.scan_config
    git_timeout = builder.git_timeout_seconds

    git_before = extract_git_metadata(resolved_root, timeout_seconds=git_timeout)
    file_identities: Dict[str, ScanFileIdentity] = {}
    discovered_files, _ = discover_files(
        resolved_root,
        scan_config,
        out_identities=file_identities,
    )
    fingerprints = compute_file_fingerprints(
        resolved_root,
        discovered_files,
        scan_config,
        file_identities=file_identities,
    )
    git_after = extract_git_metadata(resolved_root, timeout_seconds=git_timeout)
    if git_before != git_after:
        raise SnapshotConsistencyError(
            "Git repository state changed during snapshot freshness verification"
        )

    content_fingerprint = compute_content_fingerprint(fingerprints)
    repo_id = make_repository_id(resolved_root, git_before.remote_url)
    snapshot_id = make_snapshot_id(
        repo_id,
        git_before.commit_or_dirty,
        content_fingerprint,
        builder.schema_version,
        builder.scanner_version,
    )
    return _LiveWorkspaceIdentity(
        resolved_root=resolved_root,
        git_metadata=git_before,
        content_fingerprint=content_fingerprint,
        repo_id=repo_id,
        snapshot_id=snapshot_id,
        discovered_files=tuple(sorted(discovered_files, key=lambda df: df.path)),
    )


def _discover_files_lightweight(
    workspace_path: Union[str, Path],
    builder: KnowledgeGraphBuilder,
) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """Run lightweight file discovery only (used in disabled mode and builder fallback)."""
    raw_root = Path(workspace_path)
    if not raw_root.exists():
        raise FileNotFoundError(f"Repository path does not exist: {raw_root}")
    if not raw_root.is_dir():
        raise NotADirectoryError(f"Repository path is not a directory: {raw_root}")
    resolved_root = raw_root.resolve()
    discovered_files, scan_warnings = discover_files(resolved_root, builder.scan_config)
    file_list = tuple(sorted(df.path for df in discovered_files))
    warnings = tuple(
        f"[{w.stage}] {w.file_path}: {w.message}" for w in scan_warnings
    )
    return file_list, warnings


def _purge_task_okf_sync(
    canonical_target: Path,
    *,
    lock_timeout_seconds: float,
) -> bool:
    """Safely purge a per-task OKF directory under the cross-process lock, preserving lockfiles."""
    validated_target = _validate_and_resolve_output_dir(canonical_target)
    parent = validated_target.parent
    if not parent.exists():
        return False

    artifact_prefix = _artifact_prefix_for_target(validated_target)
    removed = False

    with _acquire_export_lock(
        validated_target,
        artifact_prefix,
        lock_timeout_seconds=lock_timeout_seconds,
    ):
        staging_dirs, backup_dirs, corrupt_dirs = _discover_recovery_artifacts(
            parent, artifact_prefix
        )
        for sdir in staging_dirs:
            _remove_recovery_dir(sdir, kind="staging")
            removed = True
        for bdir in backup_dirs:
            _remove_recovery_dir(bdir, kind="backup")
            removed = True
        for cdir in corrupt_dirs:
            _remove_recovery_dir(cdir, kind="corrupt")
            removed = True

        if _target_exists_as_dir(validated_target):
            quarantine_dir = (
                parent
                / f"{artifact_prefix}.corrupt.purge.{os.getpid()}.{uuid4().hex[:8]}"
            )
            try:
                os.replace(validated_target, quarantine_dir)
            except OSError as exc:
                raise OKFSerializationError(
                    f"Failed quarantining OKF directory '{validated_target}' to "
                    f"'{quarantine_dir}' during purge: {exc}"
                ) from exc
            _remove_recovery_dir(quarantine_dir, kind="purge")
            removed = True

    return removed


class KnowledgeService:
    """High-level async coordinator for knowledge graph build, SQLite storage, and OKF export."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        *,
        store: Optional[SQLiteKnowledgeStore] = None,
        builder: Optional[KnowledgeGraphBuilder] = None,
        okf_serializer: Optional[OKFSerializer] = None,
        close_drain_timeout_seconds: float = 10.0,
    ) -> None:
        self._settings = settings if settings is not None else Settings()
        self._close_drain_timeout_seconds = _validate_close_timeout(
            close_drain_timeout_seconds
        )
        self._store: Optional[SQLiteKnowledgeStore] = store
        self._owns_store: bool = store is None
        self._builder = builder if builder is not None else KnowledgeGraphBuilder()
        self._okf_serializer = (
            okf_serializer if okf_serializer is not None else OKFSerializer()
        )

        self._init_lock = asyncio.Lock()
        self._initialized: bool = False
        self._init_cleanup_store: Optional[SQLiteKnowledgeStore] = None
        self._init_disposal_task: Optional[asyncio.Task[None]] = None
        self._init_cleanup_task: Optional[asyncio.Task[None]] = None

        self._lifecycle_lock = asyncio.Lock()
        self._closing: bool = False
        self._closed: bool = False
        self._close_deadline: Optional[float] = None
        self._dispose_task: Optional[asyncio.Task[None]] = None

        self._active_ops: int = 0
        self._ops_drained = asyncio.Event()
        self._ops_drained.set()

        self._thread_state_lock = threading.Lock()
        self._active_threads: int = 0
        self._threads_drained = asyncio.Event()
        self._threads_drained.set()
        self._incomplete_thread_drain_count: int = 0

        self._task_locks: Dict[str, asyncio.Lock] = {}
        self._task_lock_refs: Dict[str, int] = {}
        self._verified_snapshot_digests: Set[Tuple[str, str, str]] = set()

    async def __aenter__(self) -> KnowledgeService:
        await self.initialize()
        return self

    async def __aexit__(
        self,
        exc_type: Optional[type[BaseException]],
        exc: Optional[BaseException],
        tb: Optional[TracebackType],
    ) -> None:
        await self.close()

    @asynccontextmanager
    async def _track_active_op(self) -> AsyncIterator[None]:
        """Track top-level public async service calls against close() shutdown state."""
        if self._closing or self._closed:
            raise RuntimeError("KnowledgeService is closing or closed")
        if self._active_ops == 0:
            self._ops_drained.clear()
        self._active_ops += 1
        try:
            yield
        finally:
            self._active_ops -= 1
            if self._active_ops == 0:
                self._ops_drained.set()

    @asynccontextmanager
    async def _task_scope(self, task_id: str) -> AsyncIterator[None]:
        """Serialize same-task operations in-process with ref-counted lock eviction."""
        lock = self._task_locks.get(task_id)
        if lock is None:
            lock = asyncio.Lock()
            self._task_locks[task_id] = lock
        self._task_lock_refs[task_id] = self._task_lock_refs.get(task_id, 0) + 1
        try:
            async with lock:
                yield
        finally:
            remaining = self._task_lock_refs.get(task_id, 1) - 1
            if remaining <= 0:
                self._task_lock_refs.pop(task_id, None)
                if not lock.locked():
                    self._task_locks.pop(task_id, None)
            else:
                self._task_lock_refs[task_id] = remaining

    def _signal_threads_drained_if_zero(self) -> None:
        """Set _threads_drained on event loop only if no worker registered in the interim."""
        with self._thread_state_lock:
            if self._active_threads == 0:
                self._threads_drained.set()

    async def _run_in_tracked_thread(
        self,
        func: Callable[..., _T],
        *args: Any,
        **kwargs: Any,
    ) -> _T:
        """Run synchronous work in a tracked executor thread with exactly-once accounting."""
        loop = asyncio.get_running_loop()
        ctx = contextvars.copy_context()
        state: Dict[str, bool] = {"started": False, "released": False}

        with self._thread_state_lock:
            if self._closed:
                raise RuntimeError("KnowledgeService is closed")
            if self._active_threads == 0:
                self._threads_drained.clear()
            self._active_threads += 1

        def _worker_wrapper() -> Any:
            with self._thread_state_lock:
                if state["released"]:
                    return None
                state["started"] = True
            try:
                return ctx.run(functools.partial(func, *args, **kwargs))
            finally:
                with self._thread_state_lock:
                    if not state["released"]:
                        state["released"] = True
                        self._active_threads -= 1
                        if self._active_threads == 0:
                            try:
                                loop.call_soon_threadsafe(
                                    self._signal_threads_drained_if_zero
                                )
                            except RuntimeError:
                                pass

        def _on_future_done(_done_fut: asyncio.Future[Any]) -> None:
            with self._thread_state_lock:
                if state["started"] or state["released"]:
                    return
                state["released"] = True
                self._active_threads -= 1
                if self._active_threads == 0:
                    self._threads_drained.set()

        try:
            fut = loop.run_in_executor(None, _worker_wrapper)
        except BaseException:
            with self._thread_state_lock:
                if not state["released"]:
                    state["released"] = True
                    self._active_threads -= 1
                    if self._active_threads == 0:
                        self._threads_drained.set()
            raise

        fut.add_done_callback(_on_future_done)
        try:
            return await fut
        except asyncio.CancelledError:
            with self._thread_state_lock:
                if (
                    not state["started"]
                    and not state["released"]
                    and fut.cancelled()
                ):
                    state["released"] = True
                    self._active_threads -= 1
                    if self._active_threads == 0:
                        self._threads_drained.set()
            raise

    def _has_pending_init_cleanup(self) -> bool:
        """Return True if any failed init store, disposal task, or coordinator task remains tracked."""
        return (
            self._init_cleanup_store is not None
            or self._init_disposal_task is not None
            or self._init_cleanup_task is not None
        )

    async def _dispose_store_safely(self, store: SQLiteKnowledgeStore) -> None:
        """Execute store.dispose() and clear three-part cleanup state only upon terminal completion."""
        current = asyncio.current_task()
        completed = False
        try:
            await store.dispose()
            completed = True
        except Exception as cleanup_exc:
            logger.warning(
                "Cleanup disposal of partially initialized SQLite store failed: %s",
                cleanup_exc,
            )
            completed = True
        finally:
            if self._store is store:
                self._store = None
            self._initialized = False
            if completed:
                was_current_disposal = self._init_disposal_task is current
                if was_current_disposal:
                    self._init_disposal_task = None
                if self._init_cleanup_store is store:
                    self._init_cleanup_store = None
                if was_current_disposal or (
                    self._init_cleanup_task is not None
                    and self._init_cleanup_task.cancelled()
                ):
                    self._init_cleanup_task = None

    async def _run_store_cleanup(
        self,
        store: Optional[SQLiteKnowledgeStore],
        disposal_task: asyncio.Task[None],
    ) -> None:
        """Shield underlying disposal_task and retain cleanup refs if cancelled before disposal ends."""
        current = asyncio.current_task()
        completed = False
        try:
            try:
                await asyncio.shield(disposal_task)
                completed = True
            except asyncio.CancelledError:
                if disposal_task.done() and not disposal_task.cancelled():
                    completed = True
                raise
            except Exception:
                completed = True
        finally:
            if store is not None and self._store is store:
                self._store = None
            self._initialized = False
            if completed and self._init_cleanup_task is current:
                self._init_cleanup_task = None

    def _ensure_init_cleanup_task(self) -> Optional[asyncio.Task[None]]:
        """Atomically inspect/reconcile three-part cleanup state and return an active coordinator."""
        disposal_task = self._init_disposal_task
        cleanup_task = self._init_cleanup_task
        store = self._init_cleanup_store

        if (
            disposal_task is not None
            and disposal_task.done()
            and not disposal_task.cancelled()
        ):
            self._init_disposal_task = None
            if self._init_cleanup_store is store:
                self._init_cleanup_store = None
            disposal_task = None
            store = None

        if disposal_task is None or disposal_task.cancelled():
            if store is None:
                if disposal_task is not None and disposal_task.cancelled():
                    self._init_disposal_task = None
                if cleanup_task is not None and cleanup_task.done():
                    self._init_cleanup_task = None
                    return None
                return cleanup_task
            disposal_task = asyncio.create_task(
                self._dispose_store_safely(store),
                name="knowledge-init-disposal",
            )
            self._init_disposal_task = disposal_task

        if cleanup_task is None or cleanup_task.done():
            cleanup_task = asyncio.create_task(
                self._run_store_cleanup(store, disposal_task),
                name="knowledge-init-cleanup",
            )
            self._init_cleanup_task = cleanup_task
        return cleanup_task

    async def _await_pending_init_cleanup_loop(self) -> None:
        """Await pending failed-init cleanup to terminal completion unless THIS caller is cancelled."""
        current = asyncio.current_task()
        while self._has_pending_init_cleanup():
            cleanup_task = self._ensure_init_cleanup_task()
            if cleanup_task is None:
                break
            base_cancelling = current.cancelling() if current is not None else 0
            try:
                await asyncio.shield(cleanup_task)
            except asyncio.CancelledError:
                cur_cancelling = current.cancelling() if current is not None else 0
                if cleanup_task.cancelled() and cur_cancelling <= base_cancelling:
                    continue
                raise

    async def _ensure_store_initialized(self) -> Optional[SQLiteKnowledgeStore]:
        """Lazily initialize the SQLiteKnowledgeStore with cancellation-safe failure cleanup."""
        async with self._init_lock:
            if self._closed:
                raise RuntimeError("KnowledgeService is closed")

            await self._await_pending_init_cleanup_loop()

            if self._closed:
                raise RuntimeError("KnowledgeService is closed")
            if not self._settings.knowledge_enabled and self._owns_store:
                return None
            if self._initialized and self._store is not None:
                return self._store

            created_store: Optional[SQLiteKnowledgeStore] = None
            if self._store is None:
                created_store = SQLiteKnowledgeStore(
                    self._settings.knowledge_database_url
                )
                self._store = created_store
                self._owns_store = True

            assert self._store is not None
            try:
                await self._store.initialize()
            except BaseException:
                self._initialized = False
                if self._owns_store and created_store is not None:
                    if self._store is created_store:
                        self._store = None
                    self._init_cleanup_store = created_store
                    disposal_task = asyncio.create_task(
                        self._dispose_store_safely(created_store),
                        name="knowledge-init-disposal",
                    )
                    self._init_disposal_task = disposal_task
                    cleanup_task = asyncio.create_task(
                        self._run_store_cleanup(created_store, disposal_task),
                        name="knowledge-init-cleanup",
                    )
                    self._init_cleanup_task = cleanup_task
                    await self._await_pending_init_cleanup_loop()
                raise

            self._initialized = True
            return self._store

    async def _drain_init_cleanup(self, deadline: float) -> bool:
        """Drain pending failed-init disposal up to the shared monotonic deadline."""
        current = asyncio.current_task()
        while self._has_pending_init_cleanup():
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return False
            cleanup_task = self._ensure_init_cleanup_task()
            if cleanup_task is None:
                break
            base_cancelling = current.cancelling() if current is not None else 0
            try:
                await asyncio.wait_for(asyncio.shield(cleanup_task), timeout=remaining)
            except TimeoutError:
                return not self._has_pending_init_cleanup()
            except asyncio.CancelledError:
                cur_cancelling = current.cancelling() if current is not None else 0
                if cleanup_task.cancelled() and cur_cancelling <= base_cancelling:
                    continue
                raise
        return True

    async def initialize(self) -> None:
        """Eagerly initialize SQLite persistence when knowledge_enabled is True (or injected store)."""
        async with self._track_active_op():
            await self._ensure_store_initialized()

    async def _finalize_dispose(self) -> None:
        """Dispose service-owned SQLite store and mark service closed strictly on success."""
        try:
            if self._owns_store and self._store is not None:
                await self._store.dispose()
        except Exception:
            self._dispose_task = None
            raise
        self._closed = True

    async def close(self) -> None:
        """Deadlock-free, cancellation-safe, retry-safe three-phase service shutdown."""
        async with self._lifecycle_lock:
            if self._closed:
                return
            self._closing = True
            if self._close_deadline is None:
                self._close_deadline = (
                    time.monotonic() + self._close_drain_timeout_seconds
                )
            deadline = self._close_deadline

        if not self._ops_drained.is_set():
            remaining = max(0.0, deadline - time.monotonic())
            try:
                await asyncio.wait_for(self._ops_drained.wait(), timeout=remaining)
            except TimeoutError:
                pass

        init_cleanup_drained = True
        if self._has_pending_init_cleanup():
            init_cleanup_drained = await self._drain_init_cleanup(deadline)

        if not self._threads_drained.is_set():
            remaining = max(0.0, deadline - time.monotonic())
            try:
                await asyncio.wait_for(self._threads_drained.wait(), timeout=remaining)
            except TimeoutError:
                pass

        async with self._lifecycle_lock:
            if self._closed:
                return

            with self._thread_state_lock:
                outstanding_threads = self._active_threads

            if self._active_ops > 0:
                logger.error(
                    "KnowledgeService.close() timed out with active_ops=%d, active_threads=%d; "
                    "refusing to dispose SQLiteKnowledgeStore while async operations remain active",
                    self._active_ops,
                    outstanding_threads,
                )
                raise TimeoutError(
                    f"KnowledgeService.close() timed out with {self._active_ops} active async "
                    f"operation(s) and {outstanding_threads} active worker thread(s)"
                )

            if self._has_pending_init_cleanup() or not init_cleanup_drained:
                logger.error(
                    "KnowledgeService.close() timed out while failed-init SQLite cleanup remained pending "
                    "(active_threads=%d)",
                    outstanding_threads,
                )
                raise TimeoutError(
                    "KnowledgeService.close() timed out while failed-init store disposal remained pending"
                )

            if outstanding_threads > 0:
                self._incomplete_thread_drain_count = outstanding_threads
                logger.error(
                    "KnowledgeService.close() incomplete worker-thread drainage: %d tracked worker "
                    "thread(s) still running after deadline (SQLite disposal remains safe because active_ops=0)",
                    outstanding_threads,
                )

            if self._dispose_task is None:
                self._dispose_task = asyncio.create_task(
                    self._finalize_dispose(),
                    name="knowledge-service-dispose",
                )
            await asyncio.shield(self._dispose_task)

    def resolve_task_okf_dir(self, task_id: str) -> Path:
        """Validate task_id and knowledge_okf_root and return the canonical per-task OKF directory."""
        validated_task_id = _validate_task_id(task_id)
        okf_canonical = Settings._validate_okf_root_path(
            self._settings.knowledge_okf_root,
            self._settings.workspaces_root,
        )
        ws_abs, ws_canonical = _canonical_abs_path(self._settings.workspaces_root)

        raw_target = Path(os.path.abspath(os.fspath(okf_canonical / validated_task_id)))
        canonical_target = _validate_and_resolve_output_dir(raw_target)

        if canonical_target.parent != okf_canonical or canonical_target.name != validated_task_id:
            raise OKFSerializationError(
                f"Resolved task OKF directory '{canonical_target}' escaped canonical OKF root '{okf_canonical}'"
            )

        if (
            raw_target.is_relative_to(ws_abs)
            or raw_target.is_relative_to(ws_canonical)
            or canonical_target.is_relative_to(ws_abs)
            or canonical_target.is_relative_to(ws_canonical)
            or ws_abs.is_relative_to(canonical_target)
            or ws_canonical.is_relative_to(canonical_target)
        ):
            raise OKFSerializationError(
                f"Task OKF directory '{canonical_target}' must not overlap workspaces_root '{ws_canonical}'"
            )

        return canonical_target

    async def purge_task_okf(
        self,
        task_id: str,
        *,
        lock_timeout_seconds: float = 5.0,
    ) -> bool:
        """Explicitly purge a task's OKF directory under export locking, preserving its lockfile."""
        validated_task_id = _validate_task_id(task_id)
        timeout_val = _validate_lock_timeout(lock_timeout_seconds)
        async with self._track_active_op():
            canonical_target = self.resolve_task_okf_dir(validated_task_id)
            async with self._task_scope(validated_task_id):
                return await self._run_in_tracked_thread(
                    _purge_task_okf_sync,
                    canonical_target,
                    lock_timeout_seconds=timeout_val,
                )

    async def _verify_snapshot_freshness_unlocked(
        self,
        workspace_path: Union[str, Path],
        *,
        expected_snapshot_id: Optional[str] = None,
        allow_live_id_lookup: bool = True,
        store: Optional[SQLiteKnowledgeStore] = None,
    ) -> SnapshotFreshnessResult:
        """Best-effort workspace freshness + persisted graph integrity verification (no _track_active_op)."""
        try:
            identity = await self._run_in_tracked_thread(
                _compute_live_workspace_identity,
                workspace_path,
                self._builder,
            )
        except (
            SnapshotConsistencyError,
            UnsafePathError,
            FileNotFoundError,
            NotADirectoryError,
            OSError,
            ValueError,
        ) as exc:
            return SnapshotFreshnessResult(
                is_reusable=False,
                reason="freshness_check_failed",
                live_snapshot_id=None,
                live_repo_id=None,
                live_content_fingerprint=None,
                git_metadata=None,
                verified_snapshot=None,
                verified_at=datetime.now(timezone.utc),
                error=str(exc),
            )

        if (
            expected_snapshot_id is not None
            and expected_snapshot_id != identity.snapshot_id
        ):
            return SnapshotFreshnessResult(
                is_reusable=False,
                reason="fingerprint_mismatch",
                live_snapshot_id=identity.snapshot_id,
                live_repo_id=identity.repo_id,
                live_content_fingerprint=identity.content_fingerprint,
                git_metadata=identity.git_metadata,
                verified_snapshot=None,
                verified_at=datetime.now(timezone.utc),
            )

        if expected_snapshot_id is None and not allow_live_id_lookup:
            return SnapshotFreshnessResult(
                is_reusable=False,
                reason="no_candidate",
                live_snapshot_id=identity.snapshot_id,
                live_repo_id=identity.repo_id,
                live_content_fingerprint=identity.content_fingerprint,
                git_metadata=identity.git_metadata,
                verified_snapshot=None,
                verified_at=datetime.now(timezone.utc),
            )

        active_store = store
        if active_store is None:
            try:
                active_store = await self._ensure_store_initialized()
            except (
                SnapshotPersistenceError,
                sqlalchemy.exc.SQLAlchemyError,
                OSError,
            ) as exc:
                return SnapshotFreshnessResult(
                    is_reusable=False,
                    reason="freshness_check_failed",
                    live_snapshot_id=identity.snapshot_id,
                    live_repo_id=identity.repo_id,
                    live_content_fingerprint=identity.content_fingerprint,
                    git_metadata=identity.git_metadata,
                    verified_snapshot=None,
                    verified_at=datetime.now(timezone.utc),
                    error=str(exc),
                )

        if active_store is None:
            return SnapshotFreshnessResult(
                is_reusable=False,
                reason="no_candidate",
                live_snapshot_id=identity.snapshot_id,
                live_repo_id=identity.repo_id,
                live_content_fingerprint=identity.content_fingerprint,
                git_metadata=identity.git_metadata,
                verified_snapshot=None,
                verified_at=datetime.now(timezone.utc),
                error="Knowledge store is disabled",
            )

        candidate_id = (
            expected_snapshot_id
            if expected_snapshot_id is not None
            else identity.snapshot_id
        )

        try:
            summary = await active_store.get_snapshot_summary(candidate_id)
        except (
            SnapshotPersistenceError,
            sqlalchemy.exc.SQLAlchemyError,
            OSError,
        ) as exc:
            return SnapshotFreshnessResult(
                is_reusable=False,
                reason="integrity_verification_failed",
                live_snapshot_id=identity.snapshot_id,
                live_repo_id=identity.repo_id,
                live_content_fingerprint=identity.content_fingerprint,
                git_metadata=identity.git_metadata,
                verified_snapshot=None,
                verified_at=datetime.now(timezone.utc),
                error=str(exc),
            )

        if summary is None:
            return SnapshotFreshnessResult(
                is_reusable=False,
                reason="snapshot_missing",
                live_snapshot_id=identity.snapshot_id,
                live_repo_id=identity.repo_id,
                live_content_fingerprint=identity.content_fingerprint,
                git_metadata=identity.git_metadata,
                verified_snapshot=None,
                verified_at=datetime.now(timezone.utc),
            )

        if summary.graph_digest_version is None and summary.graph_sha256 is None:
            return SnapshotFreshnessResult(
                is_reusable=False,
                reason="legacy_snapshot_unverified",
                live_snapshot_id=identity.snapshot_id,
                live_repo_id=identity.repo_id,
                live_content_fingerprint=identity.content_fingerprint,
                git_metadata=identity.git_metadata,
                verified_snapshot=None,
                verified_at=datetime.now(timezone.utc),
            )

        try:
            loaded = await active_store.load_snapshot(
                candidate_id,
                validate=True,
                require_graph_digest=True,
            )
        except (
            SnapshotPersistenceError,
            GraphValidationError,
            sqlalchemy.exc.SQLAlchemyError,
            OSError,
        ) as exc:
            return SnapshotFreshnessResult(
                is_reusable=False,
                reason="integrity_verification_failed",
                live_snapshot_id=identity.snapshot_id,
                live_repo_id=identity.repo_id,
                live_content_fingerprint=identity.content_fingerprint,
                git_metadata=identity.git_metadata,
                verified_snapshot=None,
                verified_at=datetime.now(timezone.utc),
                error=str(exc),
            )

        if loaded is None:
            return SnapshotFreshnessResult(
                is_reusable=False,
                reason="snapshot_missing",
                live_snapshot_id=identity.snapshot_id,
                live_repo_id=identity.repo_id,
                live_content_fingerprint=identity.content_fingerprint,
                git_metadata=identity.git_metadata,
                verified_snapshot=None,
                verified_at=datetime.now(timezone.utc),
            )

        if (
            loaded.id != identity.snapshot_id
            or loaded.repository.id != identity.repo_id
            or loaded.content_fingerprint != identity.content_fingerprint
            or loaded.schema_version != self._builder.schema_version
            or loaded.scanner_version != self._builder.scanner_version
            or loaded.commit_sha != identity.git_metadata.commit_sha
        ):
            return SnapshotFreshnessResult(
                is_reusable=False,
                reason="integrity_verification_failed",
                live_snapshot_id=identity.snapshot_id,
                live_repo_id=identity.repo_id,
                live_content_fingerprint=identity.content_fingerprint,
                git_metadata=identity.git_metadata,
                verified_snapshot=None,
                verified_at=datetime.now(timezone.utc),
                error=f"Persisted snapshot '{loaded.id}' identity fields disagree with live workspace",
            )

        return SnapshotFreshnessResult(
            is_reusable=True,
            reason="verified_reuse",
            live_snapshot_id=identity.snapshot_id,
            live_repo_id=identity.repo_id,
            live_content_fingerprint=identity.content_fingerprint,
            git_metadata=identity.git_metadata,
            verified_snapshot=loaded,
            verified_at=datetime.now(timezone.utc),
        )

    def _evict_verified_snapshot(self, snapshot_id: Optional[str]) -> None:
        """Remove cached full-graph verification entries matching snapshot_id."""
        if not snapshot_id:
            return
        stale_keys = [
            key for key in self._verified_snapshot_digests if key[0] == snapshot_id
        ]
        for key in stale_keys:
            self._verified_snapshot_digests.discard(key)

    def _record_verified_snapshot(
        self,
        snapshot_id: Optional[str],
        digest_version: Optional[str],
        graph_sha256: Optional[str],
    ) -> None:
        """Cache a snapshot's verified (id, digest_version, graph_sha256) tuple."""
        if snapshot_id and digest_version and graph_sha256:
            self._verified_snapshot_digests.add(
                (snapshot_id, digest_version, graph_sha256)
            )

    async def verify_snapshot_freshness(
        self,
        workspace_path: Union[str, Path],
        *,
        expected_snapshot_id: Optional[str] = None,
        allow_live_id_lookup: bool = True,
    ) -> SnapshotFreshnessResult:
        """Perform best-effort per-file freshness and full DB integrity check for workspace_path."""
        async with self._track_active_op():
            return await self._verify_snapshot_freshness_unlocked(
                workspace_path,
                expected_snapshot_id=expected_snapshot_id,
                allow_live_id_lookup=allow_live_id_lookup,
            )

    async def _persist_snapshot_with_healing(
        self,
        store: SQLiteKnowledgeStore,
        snapshot: RepositorySnapshot,
        *,
        reuse_reason: ReuseReason,
        warnings: List[str],
    ) -> Tuple[bool, Optional[str], Optional[str]]:
        """Persist snapshot, replacing legacy/corrupt collisions cleanly, returning (persisted, ver, sha)."""
        conflict_mode: Literal["ignore", "replace"] = (
            "replace"
            if reuse_reason
            in ("legacy_snapshot_unverified", "integrity_verification_failed")
            else "ignore"
        )
        if conflict_mode == "replace":
            self._evict_verified_snapshot(snapshot.id)
        try:
            summary = await store.save_snapshot(snapshot, on_conflict=conflict_mode)
            self._record_verified_snapshot(
                snapshot.id,
                summary.graph_digest_version,
                summary.graph_sha256,
            )
            return True, summary.graph_digest_version, summary.graph_sha256
        except SnapshotPersistenceError as exc:
            self._evict_verified_snapshot(snapshot.id)
            if conflict_mode == "ignore":
                warnings.append(
                    f"Existing SQLite snapshot '{snapshot.id}' failed conflict verification; healing via replace: {exc}"
                )
                try:
                    summary = await store.save_snapshot(
                        snapshot, on_conflict="replace"
                    )
                    self._record_verified_snapshot(
                        snapshot.id,
                        summary.graph_digest_version,
                        summary.graph_sha256,
                    )
                    return True, summary.graph_digest_version, summary.graph_sha256
                except (
                    SnapshotPersistenceError,
                    sqlalchemy.exc.SQLAlchemyError,
                    OSError,
                ) as retry_exc:
                    self._evict_verified_snapshot(snapshot.id)
                    warnings.append(
                        f"SQLite persistence failed during replacement for snapshot '{snapshot.id}': {retry_exc}"
                    )
                    return False, None, None
            warnings.append(
                f"SQLite persistence failed for snapshot '{snapshot.id}': {exc}"
            )
            return False, None, None
        except (sqlalchemy.exc.SQLAlchemyError, OSError) as exc:
            self._evict_verified_snapshot(snapshot.id)
            warnings.append(
                f"SQLite persistence failed for snapshot '{snapshot.id}': {exc}"
            )
            return False, None, None

    async def _export_okf_safe(
        self,
        snapshot: RepositorySnapshot,
        task_id: str,
        *,
        validate_okf: bool,
        warnings: List[str],
    ) -> Tuple[
        Optional[Path],
        Optional[Literal["full", "incremental", "no_op"]],
        Optional[str],
    ]:
        """Resolve canonical task OKF dir and run serialize_incremental inside tracked task/worker scopes."""
        try:
            target_dir = self.resolve_task_okf_dir(task_id)
        except (OKFSerializationError, ValueError) as exc:
            warnings.append(f"OKF export skipped due to unsafe output path: {exc}")
            return None, None, str(exc)

        async with self._task_scope(task_id):
            try:
                export_result: OKFExportResult = await self._run_in_tracked_thread(
                    self._okf_serializer.serialize_incremental,
                    snapshot,
                    target_dir,
                    validate=validate_okf,
                    allow_fallback=True,
                )
            except (OKFSerializationError, OSError, ValueError) as exc:
                warnings.append(
                    f"OKF export failed for snapshot '{snapshot.id}': {exc}"
                )
                return None, None, str(exc)

        warnings.extend(export_result.warnings)
        if export_result.incremental_report is not None:
            mode_executed: Optional[Literal["full", "incremental", "no_op"]] = (
                export_result.incremental_report.mode_executed
            )
            fallback_reason = export_result.incremental_report.fallback_reason
        else:
            mode_executed = "full"
            fallback_reason = None
        return export_result.output_dir, mode_executed, fallback_reason

    async def _collect_context_data_from_store(
        self,
        store: SQLiteKnowledgeStore,
        snapshot_id: str,
        *,
        focus_paths: Sequence[str],
    ) -> _ArchitecturalContextData:
        """Gather architectural context sections strictly via indexed SQLiteKnowledgeStore queries."""
        summary = await store.get_snapshot_summary(snapshot_id)
        if summary is None:
            raise SnapshotPersistenceError(
                f"Snapshot '{snapshot_id}' not found in SQLite store"
            )

        repo_entity = await store.get_repository_entity(snapshot_id)
        if repo_entity is None:
            raise SnapshotPersistenceError(
                f"Repository node missing for snapshot '{snapshot_id}' in SQLite store"
            )
        total_files = await store.count_discovered_files(snapshot_id)

        frameworks, dependencies, configurations = (
            await store.get_frameworks_and_dependencies(snapshot_id)
        )
        prod_modules = await store.list_modules(
            snapshot_id, test_only=False, limit=100, offset=0
        )
        test_modules = await store.list_modules(
            snapshot_id, test_only=True, limit=100, offset=0
        )

        # Count totals cleanly via bounded batches when building from SQLite queries alone.
        all_non_test_count = len(prod_modules)
        if all_non_test_count == 100:
            offset = 100
            while True:
                batch = await store.list_modules(
                    snapshot_id, test_only=False, limit=500, offset=offset
                )
                all_non_test_count += len(batch)
                if len(batch) < 500:
                    break
                offset += 500
        all_test_count = len(test_modules)
        if all_test_count == 100:
            offset = 100
            while True:
                batch = await store.list_modules(
                    snapshot_id, test_only=True, limit=500, offset=offset
                )
                all_test_count += len(batch)
                if len(batch) < 500:
                    break
                offset += 500

        normalized_focus = _normalize_focus_paths(focus_paths)
        inspection_paths = list(normalized_focus[:10])
        if not inspection_paths:
            inspection_paths = [m.file_path for m in prod_modules[:5]]

        focus_modules: Dict[str, Optional[ModuleEntity]] = {}
        focus_symbols: Dict[str, Tuple[SymbolEntity, ...]] = {}
        focus_direct_imports: Dict[str, Tuple[ModuleImportLink, ...]] = {}
        focus_reverse_importers: Dict[str, Tuple[ModuleEntity, ...]] = {}
        focus_related_tests: Dict[str, Tuple[RelatedTestMatch, ...]] = {}

        for path in inspection_paths:
            mod = await store.get_module_by_path(snapshot_id, path)
            focus_modules[path] = mod
            if mod is not None:
                syms = await store.find_symbols(
                    snapshot_id, file_path=path, limit=30, offset=0
                )
                focus_symbols[path] = tuple(syms)
                direct = await store.get_module_direct_imports(
                    snapshot_id, path, include_external=True, limit=30
                )
                focus_direct_imports[path] = tuple(direct)
                rev = await store.get_module_reverse_importers(
                    snapshot_id, path, limit=20
                )
                focus_reverse_importers[path] = tuple(rev)
            else:
                focus_symbols[path] = ()
                focus_direct_imports[path] = ()
                focus_reverse_importers[path] = ()

            tests = await store.get_related_tests_for_file(
                snapshot_id, path, limit=30
            )
            focus_related_tests[path] = tuple(tests)

        unresolved = await store.get_import_resolutions(
            snapshot_id,
            target_kinds=("ambiguous", "unresolved"),
            limit=30,
        )

        # Count total symbols deterministically via bounded pagination.
        total_symbols = 0
        sym_offset = 0
        while True:
            sym_batch = await store.find_symbols(
                snapshot_id, limit=500, offset=sym_offset
            )
            total_symbols += len(sym_batch)
            if len(sym_batch) < 500:
                break
            sym_offset += 500

        return _ArchitecturalContextData(
            snapshot_id=summary.id,
            repo_name=repo_entity.name,
            repo_id=repo_entity.id,
            commit_sha=summary.commit_sha,
            default_branch=repo_entity.default_branch,
            total_files=total_files,
            total_modules=all_non_test_count + all_test_count,
            total_symbols=total_symbols,
            frameworks=tuple(sorted(frameworks, key=lambda fw: (fw.name.lower(), fw.id))),
            dependencies=tuple(
                sorted(dependencies, key=lambda d: (d.normalized_name.lower(), d.id))
            ),
            configurations=tuple(sorted(configurations, key=lambda c: c.file_path)),
            prod_modules=tuple(prod_modules),
            test_modules=tuple(test_modules),
            focus_paths=normalized_focus,
            focus_modules=focus_modules,
            focus_symbols=focus_symbols,
            focus_direct_imports=focus_direct_imports,
            focus_reverse_importers=focus_reverse_importers,
            focus_related_tests=focus_related_tests,
            unresolved_resolutions=tuple(unresolved),
        )

    async def _build_repo_summary_impl(
        self,
        *,
        snapshot_id: Optional[str] = None,
        snapshot: Optional[RepositorySnapshot] = None,
        file_list: Optional[Sequence[str]] = None,
        detected_framework: Optional[str] = None,
        detected_test_command: Optional[str] = None,
    ) -> str:
        """Internal unlocked implementation of build_repo_summary."""
        if snapshot is not None:
            resolved_files = (
                tuple(file_list)
                if file_list is not None
                else tuple(sorted(df.path for df in snapshot.file_inventory))
            )
            inferred_fw, inferred_cmd, fw_names = _infer_framework_and_test_command(
                resolved_files,
                frameworks=snapshot.frameworks,
                dependencies=snapshot.dependencies,
                modules=snapshot.modules,
                configurations=snapshot.configurations,
            )
            return _format_repo_summary(
                file_list=resolved_files,
                detected_framework=detected_framework or inferred_fw,
                detected_test_command=(
                    detected_test_command
                    if detected_test_command is not None
                    else inferred_cmd
                ),
                framework_names=fw_names,
                total_modules=len(snapshot.modules),
                test_module_count=sum(1 for m in snapshot.modules if m.is_test_file),
                total_symbols=len(snapshot.symbols),
                dependency_count=len(snapshot.dependencies),
                configuration_count=len(snapshot.configurations),
            )

        if snapshot_id is not None:
            store = await self._ensure_store_initialized()
            if store is None:
                raise SnapshotPersistenceError(
                    "SQLite store is disabled; cannot load snapshot summary by snapshot_id"
                )

            if file_list is None:
                loaded = await store.load_snapshot(
                    snapshot_id,
                    validate=True,
                    require_graph_digest=False,
                )
                if loaded is None:
                    raise SnapshotPersistenceError(
                        f"Snapshot '{snapshot_id}' not found in SQLite store"
                    )
                resolved_files = tuple(sorted(df.path for df in loaded.file_inventory))
                inferred_fw, inferred_cmd, fw_names = _infer_framework_and_test_command(
                    resolved_files,
                    frameworks=loaded.frameworks,
                    dependencies=loaded.dependencies,
                    modules=loaded.modules,
                    configurations=loaded.configurations,
                )
                return _format_repo_summary(
                    file_list=resolved_files,
                    detected_framework=detected_framework or inferred_fw,
                    detected_test_command=(
                        detected_test_command
                        if detected_test_command is not None
                        else inferred_cmd
                    ),
                    framework_names=fw_names,
                    total_modules=len(loaded.modules),
                    test_module_count=sum(1 for m in loaded.modules if m.is_test_file),
                    total_symbols=len(loaded.symbols),
                    dependency_count=len(loaded.dependencies),
                    configuration_count=len(loaded.configurations),
                )

            # Authoritative caller file_list: query indexed metadata without load_snapshot().
            summary = await store.get_snapshot_summary(snapshot_id)
            if summary is None:
                raise SnapshotPersistenceError(
                    f"Snapshot '{snapshot_id}' not found in SQLite store"
                )
            resolved_files = tuple(file_list)
            frameworks, dependencies, configurations = (
                await store.get_frameworks_and_dependencies(snapshot_id)
            )
            modules: List[ModuleEntity] = []
            offset = 0
            while True:
                batch = await store.list_modules(
                    snapshot_id, limit=500, offset=offset
                )
                modules.extend(batch)
                if len(batch) < 500:
                    break
                offset += 500
            total_symbols = 0
            sym_offset = 0
            while True:
                sym_batch = await store.find_symbols(
                    snapshot_id, limit=500, offset=sym_offset
                )
                total_symbols += len(sym_batch)
                if len(sym_batch) < 500:
                    break
                sym_offset += 500

            inferred_fw, inferred_cmd, fw_names = _infer_framework_and_test_command(
                resolved_files,
                frameworks=frameworks,
                dependencies=dependencies,
                modules=modules,
                configurations=configurations,
            )
            return _format_repo_summary(
                file_list=resolved_files,
                detected_framework=detected_framework or inferred_fw,
                detected_test_command=(
                    detected_test_command
                    if detected_test_command is not None
                    else inferred_cmd
                ),
                framework_names=fw_names,
                total_modules=len(modules),
                test_module_count=sum(1 for m in modules if m.is_test_file),
                total_symbols=total_symbols,
                dependency_count=len(dependencies),
                configuration_count=len(configurations),
            )

        if file_list is not None:
            resolved_files = tuple(file_list)
            inferred_fw, inferred_cmd, _ = _infer_framework_and_test_command(
                resolved_files
            )
            return _format_repo_summary(
                file_list=resolved_files,
                detected_framework=detected_framework or inferred_fw,
                detected_test_command=(
                    detected_test_command
                    if detected_test_command is not None
                    else inferred_cmd
                ),
            )

        raise ValueError(
            "build_repo_summary requires at least one of snapshot_id, snapshot, or file_list"
        )

    async def build_repo_summary(
        self,
        snapshot_id: Optional[str] = None,
        *,
        snapshot: Optional[RepositorySnapshot] = None,
        file_list: Optional[Sequence[str]] = None,
        detected_framework: Optional[str] = None,
        detected_test_command: Optional[str] = None,
    ) -> str:
        """Build a deterministic repository summary from an in-memory snapshot, snapshot_id, or file_list."""
        async with self._track_active_op():
            return await self._build_repo_summary_impl(
                snapshot_id=snapshot_id,
                snapshot=snapshot,
                file_list=file_list,
                detected_framework=detected_framework,
                detected_test_command=detected_test_command,
            )

    async def _build_architectural_context_impl(
        self,
        *,
        snapshot_id: Optional[str] = None,
        snapshot: Optional[RepositorySnapshot] = None,
        focus_paths: Sequence[str] = (),
        max_chars: Optional[int] = None,
    ) -> str:
        """Internal unlocked implementation of build_architectural_context."""
        budget = (
            self._settings.knowledge_context_max_chars
            if max_chars is None
            else _validate_positive_max_chars(max_chars, name="max_chars")
        )
        if snapshot is not None:
            data = _extract_context_data_from_snapshot(
                snapshot, focus_paths=focus_paths
            )
            return _format_architectural_context(data, max_chars=budget)

        if snapshot_id is not None:
            store = await self._ensure_store_initialized()
            if store is None:
                raise SnapshotPersistenceError(
                    "SQLite store is disabled; cannot build architectural context from snapshot_id"
                )
            data = await self._collect_context_data_from_store(
                store, snapshot_id, focus_paths=focus_paths
            )
            return _format_architectural_context(data, max_chars=budget)

        raise ValueError(
            "build_architectural_context requires either snapshot_id or snapshot"
        )

    async def build_architectural_context(
        self,
        snapshot_id: Optional[str] = None,
        *,
        snapshot: Optional[RepositorySnapshot] = None,
        focus_paths: Sequence[str] = (),
        max_chars: Optional[int] = None,
    ) -> str:
        """Build bounded deterministic architectural context from snapshot_id or in-memory snapshot."""
        async with self._track_active_op():
            return await self._build_architectural_context_impl(
                snapshot_id=snapshot_id,
                snapshot=snapshot,
                focus_paths=focus_paths,
                max_chars=max_chars,
            )

    async def _analyze_repository_unlocked(
        self,
        workspace_path: Union[str, Path],
        *,
        task_id: Optional[str] = None,
        expected_snapshot_id: Optional[str] = None,
        validate_snapshot: bool = True,
        validate_okf: bool = True,
        export_okf: bool = True,
        max_context_chars: Optional[int] = None,
        _on_rebuild_start: Optional[Callable[[], None]] = None,
    ) -> RepositoryKnowledgeAnalysis:
        """Unlocked repository analysis implementation shared by analyze_repository and retrieval refresh."""
        if export_okf or task_id is not None:
            if task_id is None:
                raise ValueError("task_id is required when export_okf=True")
            validated_task_id: Optional[str] = _validate_task_id(task_id)
        else:
            validated_task_id = None

        effective_max_chars = (
            self._settings.knowledge_context_max_chars
            if max_context_chars is None
            else _validate_positive_max_chars(
                max_context_chars, name="max_context_chars"
            )
        )
        ws_path = Path(workspace_path)

        if not self._settings.knowledge_enabled:
            try:
                file_list, scan_warnings = await self._run_in_tracked_thread(
                    _discover_files_lightweight,
                    ws_path,
                    self._builder,
                )
            except (
                UnsafePathError,
                FileNotFoundError,
                NotADirectoryError,
                OSError,
                ValueError,
            ) as exc:
                fallback_summary = _format_repo_summary(
                    file_list=(),
                    detected_framework="Python",
                    detected_test_command="pytest -v",
                )
                return RepositoryKnowledgeAnalysis(
                    file_list=(),
                    detected_framework="Python",
                    detected_test_command="pytest -v",
                    repo_summary=fallback_summary,
                    architectural_context="",
                    metadata=KnowledgeBuildMetadata(
                        enabled=False,
                        reused_snapshot=False,
                        reuse_reason="disabled",
                        snapshot_id=None,
                        persisted=False,
                        repo_id=None,
                        commit_sha=None,
                        content_fingerprint=None,
                        graph_digest_version=None,
                        graph_sha256=None,
                        verified_at=None,
                        okf_dir=None,
                        okf_mode_executed=None,
                        okf_fallback_reason=None,
                        total_files=0,
                        total_modules=0,
                        total_symbols=0,
                        framework_names=(),
                        warnings=(str(exc),),
                    ),
                    fallback_used=True,
                    error=str(exc),
                )

            fw, cmd, _ = _infer_framework_and_test_command(
                file_list, workspace_path=ws_path
            )
            repo_summary = _format_repo_summary(
                file_list=file_list,
                detected_framework=fw,
                detected_test_command=cmd,
            )
            return RepositoryKnowledgeAnalysis(
                file_list=file_list,
                detected_framework=fw,
                detected_test_command=cmd,
                repo_summary=repo_summary,
                architectural_context="",
                metadata=KnowledgeBuildMetadata(
                    enabled=False,
                    reused_snapshot=False,
                    reuse_reason="disabled",
                    snapshot_id=None,
                    persisted=False,
                    repo_id=None,
                    commit_sha=None,
                    content_fingerprint=None,
                    graph_digest_version=None,
                    graph_sha256=None,
                    verified_at=None,
                    okf_dir=None,
                    okf_mode_executed=None,
                    okf_fallback_reason=None,
                    total_files=len(file_list),
                    total_modules=0,
                    total_symbols=0,
                    framework_names=(),
                    warnings=scan_warnings,
                ),
                fallback_used=False,
                error=None,
            )

        warnings: List[str] = []
        store: Optional[SQLiteKnowledgeStore] = None
        sqlite_available = True
        try:
            store = await self._ensure_store_initialized()
        except (
            SnapshotPersistenceError,
            sqlalchemy.exc.SQLAlchemyError,
            OSError,
        ) as exc:
            sqlite_available = False
            warnings.append(
                f"SQLite persistence unavailable during initialization: {exc}"
            )

        snapshot: Optional[RepositorySnapshot] = None
        reused = False
        reuse_reason: ReuseReason = "no_candidate"
        verified_at: Optional[datetime] = None
        persisted = False
        graph_digest_version: Optional[str] = None
        graph_sha256: Optional[str] = None

        if sqlite_available and store is not None:
            freshness = await self._verify_snapshot_freshness_unlocked(
                ws_path,
                expected_snapshot_id=expected_snapshot_id,
                allow_live_id_lookup=True,
                store=store,
            )
            verified_at = freshness.verified_at
            reuse_reason = freshness.reason
            if freshness.error:
                warnings.append(freshness.error)

            if freshness.is_reusable and freshness.verified_snapshot is not None:
                snapshot = freshness.verified_snapshot
                reused = True
                persisted = True
                try:
                    summary = await store.get_snapshot_summary(snapshot.id)
                    if summary is not None:
                        graph_digest_version = summary.graph_digest_version
                        graph_sha256 = summary.graph_sha256
                        self._record_verified_snapshot(
                            snapshot.id,
                            graph_digest_version,
                            graph_sha256,
                        )
                except (
                    SnapshotPersistenceError,
                    sqlalchemy.exc.SQLAlchemyError,
                    OSError,
                ) as exc:
                    warnings.append(
                        f"Failed reading SnapshotSummary for reused snapshot '{snapshot.id}': {exc}"
                    )
        else:
            reuse_reason = "freshness_check_failed"

        if snapshot is None:
            if _on_rebuild_start is not None:
                _on_rebuild_start()
            try:
                build_result = await self._run_in_tracked_thread(
                    self._builder.build_with_report,
                    ws_path,
                    validate=validate_snapshot,
                )
            except (
                SnapshotConsistencyError,
                GraphValidationError,
                UnsafePathError,
                FileNotFoundError,
                NotADirectoryError,
                OSError,
            ) as exc:
                warnings.append(
                    f"KnowledgeGraphBuilder failed; degrading to lightweight discovery: {exc}"
                )
                fallback_files: Tuple[str, ...] = ()
                try:
                    fallback_files, scan_w = await self._run_in_tracked_thread(
                        _discover_files_lightweight,
                        ws_path,
                        self._builder,
                    )
                    warnings.extend(scan_w)
                    fb_fw, fb_cmd, _ = _infer_framework_and_test_command(
                        fallback_files, workspace_path=ws_path
                    )
                except (
                    UnsafePathError,
                    FileNotFoundError,
                    NotADirectoryError,
                    OSError,
                ):
                    fb_fw = "Python"
                    fb_cmd = "pytest -v"

                fb_summary = _format_repo_summary(
                    file_list=fallback_files,
                    detected_framework=fb_fw,
                    detected_test_command=fb_cmd,
                )
                return RepositoryKnowledgeAnalysis(
                    file_list=fallback_files,
                    detected_framework=fb_fw,
                    detected_test_command=fb_cmd,
                    repo_summary=fb_summary,
                    architectural_context="",
                    metadata=KnowledgeBuildMetadata(
                        enabled=True,
                        reused_snapshot=False,
                        reuse_reason=reuse_reason,
                        snapshot_id=None,
                        persisted=False,
                        repo_id=None,
                        commit_sha=None,
                        content_fingerprint=None,
                        graph_digest_version=None,
                        graph_sha256=None,
                        verified_at=verified_at,
                        okf_dir=None,
                        okf_mode_executed=None,
                        okf_fallback_reason=None,
                        total_files=len(fallback_files),
                        total_modules=0,
                        total_symbols=0,
                        framework_names=(),
                        warnings=tuple(warnings),
                    ),
                    fallback_used=True,
                    error=str(exc),
                )

            snapshot = build_result.snapshot
            warnings.extend(
                f"[{w.stage}] {w.file_path}: {w.message}"
                for w in build_result.scan_warnings
            )

            if sqlite_available and store is not None:
                persisted, graph_digest_version, graph_sha256 = (
                    await self._persist_snapshot_with_healing(
                        store,
                        snapshot,
                        reuse_reason=reuse_reason,
                        warnings=warnings,
                    )
                )

        assert snapshot is not None

        okf_dir: Optional[Path] = None
        okf_mode_executed: Optional[Literal["full", "incremental", "no_op"]] = None
        okf_fallback_reason: Optional[str] = None
        if export_okf and validated_task_id is not None:
            okf_dir, okf_mode_executed, okf_fallback_reason = (
                await self._export_okf_safe(
                    snapshot,
                    validated_task_id,
                    validate_okf=validate_okf,
                    warnings=warnings,
                )
            )

        file_list = tuple(sorted(df.path for df in snapshot.file_inventory))
        fw, cmd, fw_names = _infer_framework_and_test_command(
            file_list,
            frameworks=snapshot.frameworks,
            dependencies=snapshot.dependencies,
            modules=snapshot.modules,
            configurations=snapshot.configurations,
            workspace_path=ws_path,
        )

        repo_summary = await self._build_repo_summary_impl(
            snapshot=snapshot,
            file_list=file_list,
            detected_framework=fw,
            detected_test_command=cmd,
        )

        if persisted and store is not None:
            try:
                architectural_context = await self._build_architectural_context_impl(
                    snapshot_id=snapshot.id,
                    max_chars=effective_max_chars,
                )
            except (
                SnapshotPersistenceError,
                sqlalchemy.exc.SQLAlchemyError,
                OSError,
            ) as exc:
                warnings.append(
                    f"SQLite architectural context query failed; falling back to in-memory snapshot: {exc}"
                )
                architectural_context = await self._build_architectural_context_impl(
                    snapshot=snapshot,
                    max_chars=effective_max_chars,
                )
        else:
            architectural_context = await self._build_architectural_context_impl(
                snapshot=snapshot,
                max_chars=effective_max_chars,
            )

        return RepositoryKnowledgeAnalysis(
            file_list=file_list,
            detected_framework=fw,
            detected_test_command=cmd,
            repo_summary=repo_summary,
            architectural_context=architectural_context,
            metadata=KnowledgeBuildMetadata(
                enabled=True,
                reused_snapshot=reused,
                reuse_reason=reuse_reason,
                snapshot_id=snapshot.id,
                persisted=persisted,
                repo_id=snapshot.repository.id,
                commit_sha=snapshot.commit_sha,
                content_fingerprint=snapshot.content_fingerprint,
                graph_digest_version=graph_digest_version,
                graph_sha256=graph_sha256,
                verified_at=verified_at,
                okf_dir=okf_dir,
                okf_mode_executed=okf_mode_executed,
                okf_fallback_reason=okf_fallback_reason,
                total_files=len(file_list),
                total_modules=len(snapshot.modules),
                total_symbols=len(snapshot.symbols),
                framework_names=fw_names,
                warnings=tuple(warnings),
            ),
            fallback_used=False,
            error=None,
        )

    async def analyze_repository(
        self,
        workspace_path: Union[str, Path],
        *,
        task_id: str,
        expected_snapshot_id: Optional[str] = None,
        validate_snapshot: bool = True,
        validate_okf: bool = True,
        export_okf: bool = True,
        max_context_chars: Optional[int] = None,
    ) -> RepositoryKnowledgeAnalysis:
        """Analyze a task workspace: verify/build snapshot, persist to SQLite, export OKF, and format context."""
        async with self._track_active_op():
            return await self._analyze_repository_unlocked(
                workspace_path,
                task_id=task_id,
                expected_snapshot_id=expected_snapshot_id,
                validate_snapshot=validate_snapshot,
                validate_okf=validate_okf,
                export_okf=export_okf,
                max_context_chars=max_context_chars,
            )

    async def _verify_retrieval_snapshot_unlocked(
        self,
        workspace_path: Path,
        *,
        expected_snapshot_id: Optional[str],
    ) -> _SnapshotCheckOutcome:
        """Step A: Verify snapshot existence, Level A/C digest integrity, and live workspace identity."""
        if not self._settings.knowledge_enabled:
            return _SnapshotCheckOutcome(
                status="knowledge_disabled",
                error="Knowledge retrieval is disabled.",
            )

        if (
            not expected_snapshot_id
            or not isinstance(expected_snapshot_id, str)
            or not expected_snapshot_id.strip()
        ):
            return _SnapshotCheckOutcome(
                status="snapshot_missing",
                error="Snapshot ID is missing; run repository analysis or use filesystem tools.",
            )

        try:
            store = await self._ensure_store_initialized()
        except SnapshotPersistenceError as exc:
            return _SnapshotCheckOutcome(
                status="integrity_verification_failed",
                error=str(exc),
            )
        except (sqlalchemy.exc.SQLAlchemyError, OSError) as exc:
            return _SnapshotCheckOutcome(
                status="sqlite_error",
                error=str(exc),
            )

        if store is None:
            return _SnapshotCheckOutcome(
                status="knowledge_disabled",
                error="Knowledge retrieval is disabled.",
            )

        try:
            summary = await store.get_snapshot_summary(expected_snapshot_id)
        except SnapshotPersistenceError as exc:
            self._evict_verified_snapshot(expected_snapshot_id)
            return _SnapshotCheckOutcome(
                status="integrity_verification_failed",
                error=str(exc),
            )
        except (sqlalchemy.exc.SQLAlchemyError, OSError) as exc:
            return _SnapshotCheckOutcome(
                status="sqlite_error",
                error=str(exc),
            )

        if summary is None:
            self._evict_verified_snapshot(expected_snapshot_id)
            return _SnapshotCheckOutcome(
                status="snapshot_missing",
                error=f"Snapshot '{expected_snapshot_id}' was not found in SQLite store.",
            )

        if summary.graph_digest_version is None or summary.graph_sha256 is None:
            self._evict_verified_snapshot(expected_snapshot_id)
            return _SnapshotCheckOutcome(
                status="legacy_snapshot_unverified",
                error=(
                    f"Snapshot '{expected_snapshot_id}' lacks a verified graph_sha256 digest "
                    "(legacy unverified snapshot)."
                ),
            )

        digest_key = (summary.id, summary.graph_digest_version, summary.graph_sha256)
        must_verify_full = (
            self._settings.knowledge_verify_full_graph_on_every_query
            or digest_key not in self._verified_snapshot_digests
        )
        if must_verify_full:
            try:
                loaded = await store.load_snapshot(
                    summary.id,
                    validate=True,
                    require_graph_digest=True,
                )
            except (SnapshotPersistenceError, GraphValidationError) as exc:
                self._evict_verified_snapshot(summary.id)
                return _SnapshotCheckOutcome(
                    status="integrity_verification_failed",
                    error=str(exc),
                )
            except (sqlalchemy.exc.SQLAlchemyError, OSError) as exc:
                return _SnapshotCheckOutcome(
                    status="sqlite_error",
                    error=str(exc),
                )

            if loaded is None:
                self._evict_verified_snapshot(summary.id)
                return _SnapshotCheckOutcome(
                    status="snapshot_missing",
                    error=f"Snapshot '{summary.id}' was not found during integrity verification.",
                )
            if (
                loaded.id != summary.id
                or loaded.repository.id != summary.repo_id
                or loaded.content_fingerprint != summary.content_fingerprint
                or loaded.schema_version != summary.schema_version
                or loaded.scanner_version != summary.scanner_version
                or loaded.commit_sha != summary.commit_sha
            ):
                self._evict_verified_snapshot(summary.id)
                return _SnapshotCheckOutcome(
                    status="integrity_verification_failed",
                    error=f"Persisted snapshot '{summary.id}' metadata disagrees with reconstructed graph.",
                )
            self._verified_snapshot_digests.add(digest_key)
        else:
            try:
                repo_entity = await store.get_repository_entity(summary.id)
            except SnapshotPersistenceError as exc:
                self._evict_verified_snapshot(summary.id)
                return _SnapshotCheckOutcome(
                    status="integrity_verification_failed",
                    error=str(exc),
                )
            except (sqlalchemy.exc.SQLAlchemyError, OSError) as exc:
                return _SnapshotCheckOutcome(
                    status="sqlite_error",
                    error=str(exc),
                )

            if repo_entity is None or repo_entity.id != summary.repo_id:
                self._evict_verified_snapshot(summary.id)
                return _SnapshotCheckOutcome(
                    status="integrity_verification_failed",
                    error=f"Repository node missing or inconsistent for snapshot '{summary.id}'.",
                )

        try:
            identity = await self._run_in_tracked_thread(
                _compute_live_workspace_identity,
                workspace_path,
                self._builder,
            )
        except (
            SnapshotConsistencyError,
            UnsafePathError,
            FileNotFoundError,
            NotADirectoryError,
            OSError,
            ValueError,
        ) as exc:
            return _SnapshotCheckOutcome(
                status="freshness_check_failed",
                error=str(exc),
            )

        if summary.repo_id != identity.repo_id:
            return _SnapshotCheckOutcome(
                status="workspace_identity_mismatch",
                error=(
                    f"Snapshot '{summary.id}' belongs to repository '{summary.repo_id}', "
                    f"which does not match live workspace repository '{identity.repo_id}'."
                ),
            )

        if summary.id == identity.snapshot_id:
            if (
                summary.content_fingerprint != identity.content_fingerprint
                or summary.schema_version != self._builder.schema_version
                or summary.scanner_version != self._builder.scanner_version
                or summary.commit_sha != identity.git_metadata.commit_sha
            ):
                self._evict_verified_snapshot(summary.id)
                return _SnapshotCheckOutcome(
                    status="integrity_verification_failed",
                    error=f"Persisted snapshot '{summary.id}' identity fields disagree with live workspace.",
                )
            return _SnapshotCheckOutcome(
                status="verified_live",
                store=store,
                snapshot_id=summary.id,
                content_fingerprint=summary.content_fingerprint,
            )

        return _SnapshotCheckOutcome(
            status="stale",
            store=store,
            snapshot_id=summary.id,
            content_fingerprint=identity.content_fingerprint,
            error=(
                f"Snapshot '{summary.id}' is stale relative to live workspace "
                f"(live_snapshot_id='{identity.snapshot_id}')."
            ),
        )

    async def _verify_or_refresh_snapshot_unlocked(
        self,
        workspace_path: Path,
        *,
        expected_snapshot_id: Optional[str],
        task_id: Optional[str],
        refresh_on_stale: Optional[bool],
    ) -> _VerifiedOrRefreshedSnapshot:
        """Execute bounded Step A verification and optional unbounded Step B refresh (no nested _track_active_op)."""
        query_timeout = self._settings.knowledge_query_timeout_seconds
        try:
            check = await asyncio.wait_for(
                self._verify_retrieval_snapshot_unlocked(
                    workspace_path,
                    expected_snapshot_id=expected_snapshot_id,
                ),
                timeout=query_timeout,
            )
        except TimeoutError:
            return _VerifiedOrRefreshedSnapshot(
                ok=False,
                freshness="unavailable",
                refreshed=False,
                refreshes_consumed=0,
                reason="query_timeout",
                error=f"Knowledge freshness verification timed out after {query_timeout:.2f}s.",
            )

        if check.status == "verified_live":
            return _VerifiedOrRefreshedSnapshot(
                ok=True,
                store=check.store,
                snapshot_id=check.snapshot_id,
                content_fingerprint=check.content_fingerprint,
                freshness="verified_live",
                refreshed=False,
                refreshes_consumed=0,
            )

        if check.status != "stale":
            return _VerifiedOrRefreshedSnapshot(
                ok=False,
                freshness="unavailable",
                refreshed=False,
                refreshes_consumed=0,
                reason=check.status,
                error=check.error,
            )

        effective_refresh = bool(self._settings.knowledge_refresh_on_stale) and (
            True if refresh_on_stale is None else bool(refresh_on_stale)
        )
        if not effective_refresh:
            return _VerifiedOrRefreshedSnapshot(
                ok=False,
                freshness="stale_exhausted",
                refreshed=False,
                refreshes_consumed=0,
                reason="stale_exhausted",
                error=(
                    f"{check.error} Stale auto-refresh is disabled or refresh budget is exhausted."
                ),
            )

        rebuild_state: Dict[str, bool] = {"started": False}
        try:
            analysis = await self._analyze_repository_unlocked(
                workspace_path,
                task_id=task_id,
                expected_snapshot_id=None,
                export_okf=(task_id is not None),
                _on_rebuild_start=lambda: rebuild_state.__setitem__("started", True),
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return _VerifiedOrRefreshedSnapshot(
                ok=False,
                freshness="unavailable",
                refreshed=False,
                refreshes_consumed=1 if rebuild_state["started"] else 0,
                reason="refresh_failed",
                error=f"Knowledge refresh failed: {exc}",
            )

        consumed = 1 if rebuild_state["started"] else 0
        if (
            analysis.fallback_used
            or not analysis.metadata.enabled
            or analysis.metadata.snapshot_id is None
            or not analysis.metadata.persisted
        ):
            detail = (
                analysis.error
                or "; ".join(analysis.metadata.warnings)
                or "Knowledge refresh failed to persist a usable snapshot."
            )
            return _VerifiedOrRefreshedSnapshot(
                ok=False,
                freshness="unavailable",
                refreshed=False,
                refreshes_consumed=consumed,
                reason="refresh_failed",
                error=f"Knowledge refresh failed after workspace edits: {detail}",
            )

        new_snapshot_id = analysis.metadata.snapshot_id
        did_refresh = new_snapshot_id != check.snapshot_id
        store = check.store
        if store is None:
            try:
                store = await self._ensure_store_initialized()
            except (
                SnapshotPersistenceError,
                sqlalchemy.exc.SQLAlchemyError,
                OSError,
            ) as exc:
                return _VerifiedOrRefreshedSnapshot(
                    ok=False,
                    snapshot_id=new_snapshot_id,
                    content_fingerprint=analysis.metadata.content_fingerprint,
                    freshness="unavailable",
                    refreshed=False,
                    refreshes_consumed=consumed,
                    reason="sqlite_error",
                    error=str(exc),
                )

        if store is None:
            return _VerifiedOrRefreshedSnapshot(
                ok=False,
                freshness="unavailable",
                refreshed=False,
                refreshes_consumed=consumed,
                reason="knowledge_disabled",
                error="Knowledge retrieval store is unavailable.",
            )

        return _VerifiedOrRefreshedSnapshot(
            ok=True,
            store=store,
            snapshot_id=new_snapshot_id,
            content_fingerprint=analysis.metadata.content_fingerprint,
            freshness="refreshed" if did_refresh else "verified_live",
            refreshed=did_refresh,
            refreshes_consumed=consumed,
        )

    async def _run_structured_retrieval(
        self,
        workspace_path: Union[str, Path],
        snapshot_id: Optional[str],
        *,
        task_id: Optional[str],
        refresh_on_stale: Optional[bool],
        query_fn: Callable[[SQLiteKnowledgeStore, _VerifiedOrRefreshedSnapshot], Awaitable[_T]],
        failure_factory: Callable[..., _T],
    ) -> _T:
        """Execute single-boundary tracked Step A verification, optional Step B refresh, and bounded Step C query."""
        validated_task_id = _validate_task_id(task_id) if task_id is not None else None
        ws_path = Path(workspace_path)
        query_timeout = self._settings.knowledge_query_timeout_seconds

        async with self._track_active_op():
            verified = await self._verify_or_refresh_snapshot_unlocked(
                ws_path,
                expected_snapshot_id=snapshot_id,
                task_id=validated_task_id,
                refresh_on_stale=refresh_on_stale,
            )
            if not verified.ok or verified.store is None or verified.snapshot_id is None:
                return failure_factory(
                    snapshot_id=None,
                    content_fingerprint=None,
                    freshness=verified.freshness,
                    refreshed=False,
                    refreshes_consumed=verified.refreshes_consumed,
                    reason=verified.reason or "unavailable",
                    error=verified.error,
                )

            try:
                return await asyncio.wait_for(
                    query_fn(verified.store, verified),
                    timeout=query_timeout,
                )
            except TimeoutError:
                return failure_factory(
                    snapshot_id=verified.snapshot_id,
                    content_fingerprint=verified.content_fingerprint,
                    freshness="unavailable",
                    refreshed=verified.refreshed,
                    refreshes_consumed=verified.refreshes_consumed,
                    reason="query_timeout",
                    error=f"Knowledge SQLite retrieval timed out after {query_timeout:.2f}s.",
                )
            except (SnapshotPersistenceError, GraphValidationError) as exc:
                self._evict_verified_snapshot(verified.snapshot_id)
                return failure_factory(
                    snapshot_id=None,
                    content_fingerprint=None,
                    freshness="unavailable",
                    refreshed=verified.refreshed,
                    refreshes_consumed=verified.refreshes_consumed,
                    reason="integrity_verification_failed",
                    error=str(exc),
                )
            except (sqlalchemy.exc.SQLAlchemyError, OSError) as exc:
                return failure_factory(
                    snapshot_id=verified.snapshot_id,
                    content_fingerprint=verified.content_fingerprint,
                    freshness="unavailable",
                    refreshed=verified.refreshed,
                    refreshes_consumed=verified.refreshes_consumed,
                    reason="sqlite_error",
                    error=str(exc),
                )

    async def query_repo_architecture(
        self,
        workspace_path: Union[str, Path],
        snapshot_id: Optional[str],
        *,
        section: Literal["summary", "modules", "dependencies", "unresolved_imports"] = "summary",
        test_only: Optional[bool] = None,
        limit: int = 30,
        offset: int = 0,
        task_id: Optional[str] = None,
        refresh_on_stale: Optional[bool] = None,
    ) -> RepoArchitectureQueryResult:
        """Query verified repository overview, paginated modules, dependencies, or unresolved imports."""
        if section not in ("summary", "modules", "dependencies", "unresolved_imports"):
            raise ValueError(
                f"section must be one of 'summary', 'modules', 'dependencies', 'unresolved_imports'; got {section!r}"
            )
        if test_only is not None and not isinstance(test_only, bool):
            raise ValueError(f"test_only must be bool or None, got {test_only!r}")
        validated_limit, validated_offset = _validate_retrieval_pagination(limit, offset=offset)

        def _failure(
            *,
            snapshot_id: Optional[str],
            content_fingerprint: Optional[str],
            freshness: RetrievalFreshness,
            refreshed: bool,
            refreshes_consumed: int,
            reason: str,
            error: Optional[str],
        ) -> RepoArchitectureQueryResult:
            return RepoArchitectureQueryResult(
                success=False,
                snapshot_id=snapshot_id,
                content_fingerprint=content_fingerprint,
                freshness=freshness,
                section=section,
                refreshed=refreshed,
                refreshes_consumed=refreshes_consumed,
                reason=reason,
                error=error,
                limit=validated_limit,
                offset=validated_offset,
            )

        async def _execute(
            store: SQLiteKnowledgeStore,
            verified: _VerifiedOrRefreshedSnapshot,
        ) -> RepoArchitectureQueryResult:
            active_id = verified.snapshot_id
            assert active_id is not None

            if section == "summary":
                repo_entity = await store.get_repository_entity(active_id)
                if repo_entity is None:
                    raise SnapshotPersistenceError(
                        f"Repository node missing for snapshot '{active_id}' in SQLite store"
                    )
                total_files = await store.count_discovered_files(active_id)
                frameworks, dependencies, configurations = (
                    await store.get_frameworks_and_dependencies(active_id)
                )

                prod_count = 0
                prod_offset = 0
                while True:
                    batch = await store.list_modules(
                        active_id, test_only=False, limit=500, offset=prod_offset
                    )
                    prod_count += len(batch)
                    if len(batch) < 500:
                        break
                    prod_offset += 500

                test_count = 0
                test_offset = 0
                while True:
                    batch = await store.list_modules(
                        active_id, test_only=True, limit=500, offset=test_offset
                    )
                    test_count += len(batch)
                    if len(batch) < 500:
                        break
                    test_offset += 500

                total_symbols = 0
                sym_offset = 0
                while True:
                    sym_batch = await store.find_symbols(
                        active_id, limit=500, offset=sym_offset
                    )
                    total_symbols += len(sym_batch)
                    if len(sym_batch) < 500:
                        break
                    sym_offset += 500

                sorted_fw = tuple(sorted(frameworks, key=lambda fw: (fw.name.lower(), fw.id)))
                sorted_deps = tuple(
                    sorted(dependencies, key=lambda d: (d.normalized_name.lower(), d.id))
                )
                sorted_cfgs = tuple(sorted(configurations, key=lambda c: (c.file_path, c.id)))
                return RepoArchitectureQueryResult(
                    success=True,
                    snapshot_id=active_id,
                    content_fingerprint=verified.content_fingerprint,
                    freshness=verified.freshness,
                    section=section,
                    refreshed=verified.refreshed,
                    refreshes_consumed=verified.refreshes_consumed,
                    reason=verified.freshness,
                    repository=repo_entity,
                    total_files=total_files,
                    total_modules=prod_count + test_count,
                    prod_module_count=prod_count,
                    test_module_count=test_count,
                    total_symbols=total_symbols,
                    frameworks=sorted_fw,
                    dependencies=sorted_deps,
                    configurations=sorted_cfgs,
                    limit=validated_limit,
                    offset=validated_offset,
                    returned=1,
                    total_available=1,
                    truncated=False,
                )

            if section == "modules":
                raw_modules = await store.list_modules(
                    active_id,
                    test_only=test_only,
                    limit=validated_limit + 1,
                    offset=validated_offset,
                )
                truncated = len(raw_modules) > validated_limit
                page = tuple(raw_modules[:validated_limit])
                return RepoArchitectureQueryResult(
                    success=True,
                    snapshot_id=active_id,
                    content_fingerprint=verified.content_fingerprint,
                    freshness=verified.freshness,
                    section=section,
                    refreshed=verified.refreshed,
                    refreshes_consumed=verified.refreshes_consumed,
                    reason=verified.freshness,
                    modules=page,
                    limit=validated_limit,
                    offset=validated_offset,
                    returned=len(page),
                    truncated=truncated,
                )

            if section == "dependencies":
                frameworks, dependencies, configurations = (
                    await store.get_frameworks_and_dependencies(active_id)
                )
                sorted_fw = tuple(sorted(frameworks, key=lambda fw: (fw.name.lower(), fw.id)))
                sorted_deps = tuple(
                    sorted(dependencies, key=lambda d: (d.normalized_name.lower(), d.id))
                )
                sorted_cfgs = tuple(sorted(configurations, key=lambda c: (c.file_path, c.id)))
                page_deps = sorted_deps[validated_offset : validated_offset + validated_limit]
                truncated = len(sorted_deps) > validated_offset + validated_limit
                return RepoArchitectureQueryResult(
                    success=True,
                    snapshot_id=active_id,
                    content_fingerprint=verified.content_fingerprint,
                    freshness=verified.freshness,
                    section=section,
                    refreshed=verified.refreshed,
                    refreshes_consumed=verified.refreshes_consumed,
                    reason=verified.freshness,
                    frameworks=sorted_fw,
                    dependencies=page_deps,
                    configurations=sorted_cfgs,
                    limit=validated_limit,
                    offset=validated_offset,
                    returned=len(page_deps),
                    total_available=len(sorted_deps),
                    truncated=truncated,
                )

            # section == "unresolved_imports"
            raw_resolutions = await store.get_import_resolutions(
                active_id,
                target_kinds=("ambiguous", "unresolved"),
                limit=validated_limit + 1,
                offset=validated_offset,
                order_by="source_file_path",
            )
            truncated = len(raw_resolutions) > validated_limit
            page_res = tuple(raw_resolutions[:validated_limit])
            return RepoArchitectureQueryResult(
                success=True,
                snapshot_id=active_id,
                content_fingerprint=verified.content_fingerprint,
                freshness=verified.freshness,
                section=section,
                refreshed=verified.refreshed,
                refreshes_consumed=verified.refreshes_consumed,
                reason=verified.freshness,
                unresolved_imports=page_res,
                limit=validated_limit,
                offset=validated_offset,
                returned=len(page_res),
                total_available=None,
                truncated=truncated,
            )

        return await self._run_structured_retrieval(
            workspace_path,
            snapshot_id,
            task_id=task_id,
            refresh_on_stale=refresh_on_stale,
            query_fn=_execute,
            failure_factory=_failure,
        )

    async def inspect_module_knowledge(
        self,
        workspace_path: Union[str, Path],
        snapshot_id: Optional[str],
        file_path: str,
        *,
        include_symbols: bool = True,
        include_imports: bool = True,
        include_reverse_importers: bool = True,
        include_external_imports: bool = True,
        limit: int = 25,
        task_id: Optional[str] = None,
        refresh_on_stale: Optional[bool] = None,
    ) -> ModuleKnowledgeQueryResult:
        """Inspect a single verified Python module's metadata, symbols, imports, and reverse importers."""
        norm_path = _normalize_and_validate_repo_file_path(file_path)
        validated_limit, _ = _validate_retrieval_pagination(limit)

        def _failure(
            *,
            snapshot_id: Optional[str],
            content_fingerprint: Optional[str],
            freshness: RetrievalFreshness,
            refreshed: bool,
            refreshes_consumed: int,
            reason: str,
            error: Optional[str],
        ) -> ModuleKnowledgeQueryResult:
            return ModuleKnowledgeQueryResult(
                success=False,
                snapshot_id=snapshot_id,
                content_fingerprint=content_fingerprint,
                freshness=freshness,
                file_path=norm_path,
                refreshed=refreshed,
                refreshes_consumed=refreshes_consumed,
                reason=reason,
                error=error,
                limit=validated_limit,
            )

        async def _execute(
            store: SQLiteKnowledgeStore,
            verified: _VerifiedOrRefreshedSnapshot,
        ) -> ModuleKnowledgeQueryResult:
            active_id = verified.snapshot_id
            assert active_id is not None

            mod = await store.get_module_by_path(active_id, norm_path)
            if mod is None:
                return ModuleKnowledgeQueryResult(
                    success=False,
                    snapshot_id=active_id,
                    content_fingerprint=verified.content_fingerprint,
                    freshness=verified.freshness,
                    file_path=norm_path,
                    refreshed=verified.refreshed,
                    refreshes_consumed=verified.refreshes_consumed,
                    reason="module_not_found",
                    error=(
                        f"Module '{norm_path}' not found in tracked Python modules for snapshot "
                        f"'{active_id}'. Use list_files/read_file for non-Python or newly created files."
                    ),
                    limit=validated_limit,
                )

            symbols: Tuple[SymbolEntity, ...] = ()
            symbols_truncated = False
            if include_symbols:
                raw_syms = await store.find_symbols(
                    active_id,
                    file_path=norm_path,
                    limit=validated_limit + 1,
                    offset=0,
                )
                symbols_truncated = len(raw_syms) > validated_limit
                symbols = tuple(raw_syms[:validated_limit])

            direct_imports: Tuple[GroupedImportTarget, ...] = ()
            direct_imports_truncated = False
            unresolved_imports: Tuple[ImportResolutionRecord, ...] = ()
            unresolved_imports_truncated = False
            if include_imports:
                raw_links = await store.get_module_direct_imports(
                    active_id,
                    norm_path,
                    include_external=include_external_imports,
                    limit=_DIRECT_IMPORTS_RAW_CAP + 1,
                )
                raw_imports_omitted = len(raw_links) > _DIRECT_IMPORTS_RAW_CAP
                direct_imports, grouped_targets_truncated = _group_direct_imports(
                    raw_links[:_DIRECT_IMPORTS_RAW_CAP],
                    limit=validated_limit,
                )
                direct_imports_truncated = (
                    grouped_targets_truncated or raw_imports_omitted
                )

                raw_unresolved = await store.get_import_resolutions(
                    active_id,
                    target_kinds=("ambiguous", "unresolved"),
                    source_file_path=norm_path,
                    limit=validated_limit + 1,
                    order_by="source_file_path",
                )
                unresolved_imports_truncated = len(raw_unresolved) > validated_limit
                unresolved_imports = tuple(raw_unresolved[:validated_limit])

            reverse_importers: Tuple[ModuleEntity, ...] = ()
            reverse_importers_truncated = False
            if include_reverse_importers:
                raw_rev = await store.get_module_reverse_importers(
                    active_id,
                    norm_path,
                    limit=validated_limit + 1,
                )
                reverse_importers_truncated = len(raw_rev) > validated_limit
                reverse_importers = tuple(raw_rev[:validated_limit])

            return ModuleKnowledgeQueryResult(
                success=True,
                snapshot_id=active_id,
                content_fingerprint=verified.content_fingerprint,
                freshness=verified.freshness,
                file_path=norm_path,
                refreshed=verified.refreshed,
                refreshes_consumed=verified.refreshes_consumed,
                reason=verified.freshness,
                module=mod,
                symbols=symbols,
                symbols_truncated=symbols_truncated,
                direct_imports=direct_imports,
                direct_imports_truncated=direct_imports_truncated,
                unresolved_imports=unresolved_imports,
                unresolved_imports_truncated=unresolved_imports_truncated,
                reverse_importers=reverse_importers,
                reverse_importers_truncated=reverse_importers_truncated,
                limit=validated_limit,
            )

        return await self._run_structured_retrieval(
            workspace_path,
            snapshot_id,
            task_id=task_id,
            refresh_on_stale=refresh_on_stale,
            query_fn=_execute,
            failure_factory=_failure,
        )

    async def query_symbols(
        self,
        workspace_path: Union[str, Path],
        snapshot_id: Optional[str],
        *,
        file_path: Optional[str] = None,
        qualified_name: Optional[str] = None,
        qualified_name_prefix: Optional[str] = None,
        limit: int = 25,
        offset: int = 0,
        task_id: Optional[str] = None,
        refresh_on_stale: Optional[bool] = None,
    ) -> SymbolQueryResult:
        """Query verified SymbolEntity nodes by file_path, exact qualified_name, or prefix."""
        norm_path = (
            _normalize_and_validate_repo_file_path(file_path)
            if file_path is not None
            else None
        )
        if qualified_name is not None and qualified_name_prefix is not None:
            raise ValueError(
                "Specify at most one of 'qualified_name' or 'qualified_name_prefix'"
            )
        if qualified_name is not None and not qualified_name.strip():
            raise ValueError("qualified_name must be non-empty when provided")
        if qualified_name_prefix is not None and not qualified_name_prefix.strip():
            raise ValueError("qualified_name_prefix must be non-empty when provided")
        if norm_path is None and qualified_name is None and qualified_name_prefix is None:
            raise ValueError(
                "At least one filter (file_path, qualified_name, or qualified_name_prefix) is required"
            )
        validated_limit, validated_offset = _validate_retrieval_pagination(limit, offset=offset)

        def _failure(
            *,
            snapshot_id: Optional[str],
            content_fingerprint: Optional[str],
            freshness: RetrievalFreshness,
            refreshed: bool,
            refreshes_consumed: int,
            reason: str,
            error: Optional[str],
        ) -> SymbolQueryResult:
            return SymbolQueryResult(
                success=False,
                snapshot_id=snapshot_id,
                content_fingerprint=content_fingerprint,
                freshness=freshness,
                refreshed=refreshed,
                refreshes_consumed=refreshes_consumed,
                reason=reason,
                error=error,
                limit=validated_limit,
                offset=validated_offset,
            )

        async def _execute(
            store: SQLiteKnowledgeStore,
            verified: _VerifiedOrRefreshedSnapshot,
        ) -> SymbolQueryResult:
            active_id = verified.snapshot_id
            assert active_id is not None
            rows = await store.find_symbols(
                active_id,
                file_path=norm_path,
                qualified_name=qualified_name,
                qualified_name_prefix=qualified_name_prefix,
                limit=validated_limit + 1,
                offset=validated_offset,
            )
            truncated = len(rows) > validated_limit
            page = tuple(rows[:validated_limit])
            return SymbolQueryResult(
                success=True,
                snapshot_id=active_id,
                content_fingerprint=verified.content_fingerprint,
                freshness=verified.freshness,
                refreshed=verified.refreshed,
                refreshes_consumed=verified.refreshes_consumed,
                reason=verified.freshness,
                symbols=page,
                limit=validated_limit,
                offset=validated_offset,
                returned=len(page),
                truncated=truncated,
            )

        return await self._run_structured_retrieval(
            workspace_path,
            snapshot_id,
            task_id=task_id,
            refresh_on_stale=refresh_on_stale,
            query_fn=_execute,
            failure_factory=_failure,
        )

    async def query_related_tests(
        self,
        workspace_path: Union[str, Path],
        snapshot_id: Optional[str],
        file_path: str,
        *,
        min_confidence: Literal["all", "high", "medium"] = "all",
        limit: int = 25,
        task_id: Optional[str] = None,
        refresh_on_stale: Optional[bool] = None,
    ) -> RelatedTestsQueryResult:
        """Query deterministic TESTS edges and TestEvidenceRecord entries for file_path."""
        norm_path = _normalize_and_validate_repo_file_path(file_path)
        if min_confidence not in ("all", "high", "medium"):
            raise ValueError(
                f"min_confidence must be one of 'all', 'high', 'medium'; got {min_confidence!r}"
            )
        validated_limit, _ = _validate_retrieval_pagination(limit)

        def _failure(
            *,
            snapshot_id: Optional[str],
            content_fingerprint: Optional[str],
            freshness: RetrievalFreshness,
            refreshed: bool,
            refreshes_consumed: int,
            reason: str,
            error: Optional[str],
        ) -> RelatedTestsQueryResult:
            return RelatedTestsQueryResult(
                success=False,
                snapshot_id=snapshot_id,
                content_fingerprint=content_fingerprint,
                freshness=freshness,
                file_path=norm_path,
                min_confidence=min_confidence,
                refreshed=refreshed,
                refreshes_consumed=refreshes_consumed,
                reason=reason,
                error=error,
                limit=validated_limit,
            )

        async def _execute(
            store: SQLiteKnowledgeStore,
            verified: _VerifiedOrRefreshedSnapshot,
        ) -> RelatedTestsQueryResult:
            active_id = verified.snapshot_id
            assert active_id is not None

            raw_matches = await store.get_related_tests_for_file(
                active_id,
                norm_path,
                min_confidence=min_confidence,
                limit=validated_limit + 1,
            )
            truncated = len(raw_matches) > validated_limit
            page = tuple(raw_matches[:validated_limit])
            return RelatedTestsQueryResult(
                success=True,
                snapshot_id=active_id,
                content_fingerprint=verified.content_fingerprint,
                freshness=verified.freshness,
                file_path=norm_path,
                min_confidence=min_confidence,
                refreshed=verified.refreshed,
                refreshes_consumed=verified.refreshes_consumed,
                reason=verified.freshness,
                matches=page,
                limit=validated_limit,
                returned=len(page),
                truncated=truncated,
            )

        return await self._run_structured_retrieval(
            workspace_path,
            snapshot_id,
            task_id=task_id,
            refresh_on_stale=refresh_on_stale,
            query_fn=_execute,
            failure_factory=_failure,
        )

    async def build_targeted_retrieval_context(
        self,
        workspace_path: Union[str, Path],
        snapshot_id: Optional[str],
        target_files: Sequence[str],
        *,
        max_chars: int = 2000,
        task_id: Optional[str] = None,
        refresh_on_stale: Optional[bool] = None,
    ) -> TargetedRetrievalResult:
        """Build bounded reverse-importer and related-test context for debugging/review nodes."""
        budget = _validate_positive_max_chars(max_chars, name="max_chars")
        validated_task_id = _validate_task_id(task_id) if task_id is not None else None
        ws_path = Path(workspace_path)
        targets = _normalize_target_files_safe(target_files)
        query_timeout = self._settings.knowledge_query_timeout_seconds

        async with self._track_active_op():
            if not self._settings.knowledge_enabled:
                return TargetedRetrievalResult(
                    context="",
                    snapshot_id=None,
                    content_fingerprint=None,
                    refreshes_consumed=0,
                    freshness="unavailable",
                    error="Knowledge retrieval is disabled.",
                )

            if not snapshot_id or not isinstance(snapshot_id, str) or not snapshot_id.strip():
                return TargetedRetrievalResult(
                    context="",
                    snapshot_id=None,
                    content_fingerprint=None,
                    refreshes_consumed=0,
                    freshness="unavailable",
                    error="Snapshot ID is missing.",
                )

            if not targets:
                return TargetedRetrievalResult(
                    context="",
                    snapshot_id=snapshot_id,
                    content_fingerprint=None,
                    refreshes_consumed=0,
                    freshness="verified_live",
                    error=None,
                )

            verified = await self._verify_or_refresh_snapshot_unlocked(
                ws_path,
                expected_snapshot_id=snapshot_id,
                task_id=validated_task_id,
                refresh_on_stale=refresh_on_stale,
            )
            if not verified.ok or verified.store is None or verified.snapshot_id is None:
                return TargetedRetrievalResult(
                    context="",
                    snapshot_id=None,
                    content_fingerprint=None,
                    refreshes_consumed=verified.refreshes_consumed,
                    freshness="stale_exhausted"
                    if verified.freshness == "stale_exhausted"
                    else "unavailable",
                    error=verified.error,
                )

            active_id = verified.snapshot_id
            active_store = verified.store

            async def _collect_sections() -> str:
                sections: List[str] = []
                for rel_path in targets:
                    mod = await active_store.get_module_by_path(active_id, rel_path)
                    tests = await active_store.get_related_tests_for_file(
                        active_id,
                        rel_path,
                        limit=_TARGETED_ENRICHMENT_ITEM_CAP,
                    )
                    rev_importers: List[ModuleEntity] = []
                    direct_imports: List[ModuleImportLink] = []
                    unresolved: List[ImportResolutionRecord] = []
                    if mod is not None:
                        rev_importers = await active_store.get_module_reverse_importers(
                            active_id,
                            rel_path,
                            limit=_TARGETED_ENRICHMENT_ITEM_CAP,
                        )
                        direct_imports = await active_store.get_module_direct_imports(
                            active_id,
                            rel_path,
                            include_external=True,
                            limit=_TARGETED_ENRICHMENT_ITEM_CAP,
                        )
                        unresolved = await active_store.get_import_resolutions(
                            active_id,
                            target_kinds=("ambiguous", "unresolved"),
                            source_file_path=rel_path,
                            limit=_TARGETED_ENRICHMENT_ITEM_CAP,
                        )

                    lines: List[str] = []
                    if mod is not None:
                        lines.append(
                            f"### {rel_path} ({mod.module_name}, lines={mod.line_count or 0})"
                        )
                    elif tests:
                        lines.append(f"### {rel_path} (not a tracked Python module)")
                    else:
                        continue

                    if rev_importers:
                        lines.append(
                            "- Reverse Importers: "
                            + ", ".join(m.file_path for m in rev_importers)
                        )
                    if direct_imports:
                        grouped_imports, _ = _group_direct_imports(
                            direct_imports, limit=_TARGETED_ENRICHMENT_ITEM_CAP
                        )
                        lines.append(
                            "- Direct Imports: "
                            + ", ".join(
                                item.target_path_or_name
                                if item.target_entity_type == "Module"
                                else f"pkg:{item.target_path_or_name}"
                                for item in grouped_imports
                            )
                        )
                    if tests:
                        lines.append(
                            "- Related Tests: "
                            + ", ".join(
                                f"{m.test_symbol.qualified_name} [{m.test_file_path}, {m.confidence}]"
                                for m in tests
                            )
                        )
                    if unresolved:
                        lines.append(
                            "- Unresolved/Ambiguous Imports: "
                            + ", ".join(
                                f"{r.resolution.imported_name} "
                                f"({r.resolution.target_kind}: {r.resolution.unresolved_reason or 'unresolved'})"
                                for r in unresolved
                            )
                        )
                    if len(lines) > 1 or mod is not None:
                        sections.append("\n".join(lines))

                if not sections:
                    return ""
                return _bound_context_text(sections, budget)

            try:
                formatted = await asyncio.wait_for(
                    _collect_sections(),
                    timeout=query_timeout,
                )
            except TimeoutError:
                return TargetedRetrievalResult(
                    context="",
                    snapshot_id=active_id if verified.refreshed else None,
                    content_fingerprint=(
                        verified.content_fingerprint if verified.refreshed else None
                    ),
                    refreshes_consumed=verified.refreshes_consumed,
                    freshness="unavailable",
                    error=f"Targeted knowledge retrieval timed out after {query_timeout:.2f}s.",
                )
            except (SnapshotPersistenceError, GraphValidationError) as exc:
                self._evict_verified_snapshot(active_id)
                return TargetedRetrievalResult(
                    context="",
                    snapshot_id=None,
                    content_fingerprint=None,
                    refreshes_consumed=verified.refreshes_consumed,
                    freshness="unavailable",
                    error=str(exc),
                )
            except (sqlalchemy.exc.SQLAlchemyError, OSError) as exc:
                return TargetedRetrievalResult(
                    context="",
                    snapshot_id=active_id if verified.refreshed else None,
                    content_fingerprint=(
                        verified.content_fingerprint if verified.refreshed else None
                    ),
                    refreshes_consumed=verified.refreshes_consumed,
                    freshness="unavailable",
                    error=str(exc),
                )

            return TargetedRetrievalResult(
                context=formatted,
                snapshot_id=active_id,
                content_fingerprint=verified.content_fingerprint,
                refreshes_consumed=verified.refreshes_consumed,
                freshness=verified.freshness,
                error=None,
            )


__all__ = [
    "GroupedImportTarget",
    "KnowledgeBuildMetadata",
    "KnowledgeService",
    "ModuleKnowledgeQueryResult",
    "RelatedTestsQueryResult",
    "RepoArchitectureQueryResult",
    "RepositoryKnowledgeAnalysis",
    "RetrievalFreshness",
    "SnapshotFreshnessResult",
    "SymbolQueryResult",
    "TargetedRetrievalResult",
]
