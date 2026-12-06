"""Core OKF (Open Knowledge Format) Markdown + YAML serializer and validator (M2D.2 / M2D.3)."""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import posixpath
import re
import shutil
import stat
import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import (
    Any,
    Dict,
    Iterator,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)
from uuid import uuid4

import yaml

from app.knowledge.hashing import (
    FactEntity,
    fact_hash,
    import_observation_hash,
    inference_hash,
)
from app.knowledge.schema import (
    ConfigurationEntity,
    DependencyEntity,
    DirectoryEntity,
    FileFingerprint,
    FrameworkEntity,
    ImportObservation,
    ImportResolution,
    InferenceProvenance,
    KnowledgeEdge,
    ModuleEntity,
    RepositoryEntity,
    RepositorySnapshot,
    SymbolEntity,
    TestEvidenceRecord,
)
from app.knowledge.validator import validate_repository_snapshot
from app.repository_scanner.models import DiscoveredFile

OKF_VERSION = "1.0.0"

DocumentType = Literal[
    "repository",
    "configuration",
    "dependency",
    "module",
    "test_module",
]

_SHA256_64_RE = re.compile(r"^[0-9a-f]{64}$")
_ANCHOR_TAG_RE = re.compile(r'<a\s+id="([^"]+)"></a>')
_FENCED_CODE_RE = re.compile(r"(```+|~~~+)[\s\S]*?\1", re.MULTILINE)
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_MD_LINK_RE = re.compile(r"(?<!!)\[(?:[^\[\]\\]|\\.)+\]\(([^)\s]+)\)")
_SLUG_INVALID_RE = re.compile(r"[^a-z0-9_-]+")
_MULTI_UNDERSCORE_RE = re.compile(r"_+")

_REQUIRED_MANIFEST_KEYS = frozenset(
    {
        "okf_version",
        "snapshot_id",
        "repo_id",
        "commit_sha",
        "content_fingerprint",
        "schema_version",
        "scanner_version",
        "entity_registry",
        "documents",
    }
)

_REQUIRED_DOC_RECORD_KEYS = frozenset(
    {
        "doc_id",
        "doc_path",
        "doc_type",
        "entity_ids",
        "primary_entity_content_hash",
        "aggregate_content_hash",
        "document_sha256",
    }
)

_VALID_DOC_TYPES = frozenset(
    {"repository", "configuration", "dependency", "module", "test_module"}
)

_REQUIRED_FRONTMATTER_KEYS = (
    "okf_version",
    "doc_id",
    "doc_type",
    "snapshot_id",
    "repo_id",
    "commit_sha",
    "content_fingerprint",
    "schema_version",
    "scanner_version",
    "entity_id",
    "entity_ids",
    "entity_content_hashes",
    "aggregate_content_hash",
    "primary_entity",
)

_REQUIRED_PRIMARY_ENTITY_KEYS = ("id", "entity_type", "content_hash", "provenance")


class OKFSerializationError(RuntimeError):
    """Raised when OKF serialization fails due to invalid inputs, collisions, or missing targets."""


class OKFValidationError(ValueError):
    """Raised when a serialized OKF bundle or directory fails structural/link/hash validation."""

    def __init__(self, errors: Sequence[str]) -> None:
        self.errors: Tuple[str, ...] = tuple(errors)
        preview = "; ".join(self.errors[:5])
        if len(self.errors) > 5:
            preview = f"{preview}; ... (+{len(self.errors) - 5} more)"
        super().__init__(f"OKF validation failed with {len(self.errors)} error(s): {preview}")


@dataclass(frozen=True)
class EntityTarget:
    """Deterministic target location of a snapshot entity or embedded record."""

    doc_path: str
    anchor: Optional[str] = None


@dataclass(frozen=True)
class KnowledgeDocumentRecord:
    """Manifest index entry for one rendered OKF Markdown document."""

    doc_id: str
    doc_path: str
    doc_type: DocumentType
    entity_ids: Tuple[str, ...]
    primary_entity_content_hash: str
    aggregate_content_hash: str
    document_sha256: str


@dataclass(frozen=True)
class OKFValidationReport:
    """Structured result from validating an OKF export directory or in-memory bundle."""

    is_valid: bool
    errors: Tuple[str, ...]
    checked_documents: int
    checked_links: int


@dataclass(frozen=True)
class OKFExportResult:
    """Complete deterministic output produced by OKFSerializer."""

    snapshot_id: str
    output_dir: Optional[Path]
    manifest_path: Optional[Path]
    documents: Tuple[KnowledgeDocumentRecord, ...]
    entity_registry: Mapping[str, EntityTarget]
    rendered_files: Mapping[str, bytes]
    manifest: Mapping[str, Any]
    validation: OKFValidationReport
    warnings: Tuple[str, ...] = ()


_EXPORT_LOCKS_GUARD = threading.Lock()
_EXPORT_LOCKS_BY_TARGET: Dict[str, threading.Lock] = {}


def _validate_lock_timeout(lock_timeout_seconds: float) -> float:
    """Validate lock_timeout_seconds, raising ValueError on invalid or overflowing inputs."""
    if isinstance(lock_timeout_seconds, bool) or not isinstance(
        lock_timeout_seconds, (int, float)
    ):
        raise ValueError(
            f"lock_timeout_seconds must be a finite non-negative number, got {lock_timeout_seconds!r}"
        )
    try:
        timeout_value = float(lock_timeout_seconds)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(
            f"lock_timeout_seconds must be a finite non-negative number, got {lock_timeout_seconds!r}"
        ) from exc
    if not math.isfinite(timeout_value) or timeout_value < 0.0:
        raise ValueError(
            f"lock_timeout_seconds must be a finite non-negative number, got {lock_timeout_seconds!r}"
        )
    return timeout_value


def _validate_and_resolve_output_dir(output_dir: Union[str, Path]) -> Path:
    """Validate output_dir safety (no root, symlinks, or non-dirs) and return canonical path."""
    if isinstance(output_dir, str) and not output_dir:
        raise OKFSerializationError("OKF output_dir must be a non-empty path")

    raw_str = os.fspath(Path(output_dir))
    if not raw_str:
        raise OKFSerializationError("OKF output_dir must be a non-empty path")

    abs_target = Path(os.path.abspath(raw_str))
    if (
        abs_target == Path(abs_target.anchor)
        or abs_target.parent == abs_target
        or not abs_target.name
    ):
        raise OKFSerializationError(
            f"OKF output_dir cannot be a filesystem root: '{output_dir}'"
        )

    if abs_target.is_symlink():
        raise OKFSerializationError(
            f"OKF output_dir cannot be a symlink: '{output_dir}'"
        )
    try:
        st_abs = os.lstat(abs_target)
    except FileNotFoundError:
        st_abs = None
    except OSError as exc:
        raise OKFSerializationError(
            f"Failed inspecting OKF output_dir '{output_dir}': {exc}"
        ) from exc
    if st_abs is not None and stat.S_ISLNK(st_abs.st_mode):
        raise OKFSerializationError(
            f"OKF output_dir cannot be a symlink: '{output_dir}'"
        )

    try:
        canonical_parent = abs_target.parent.resolve(strict=False)
    except OSError as exc:
        raise OKFSerializationError(
            f"Failed resolving parent directory for OKF output_dir '{output_dir}': {exc}"
        ) from exc

    if canonical_parent.exists() and not canonical_parent.is_dir():
        raise OKFSerializationError(
            f"OKF output_dir parent exists and is not a directory: '{canonical_parent}'"
        )

    canonical_target = canonical_parent / abs_target.name
    if (
        canonical_target == Path(canonical_target.anchor)
        or canonical_target.parent == canonical_target
        or not canonical_target.name
    ):
        raise OKFSerializationError(
            f"OKF output_dir resolves to filesystem root: '{canonical_target}'"
        )
    if canonical_target.is_symlink():
        raise OKFSerializationError(
            f"OKF output_dir cannot be a symlink: '{canonical_target}'"
        )

    try:
        st_target = os.lstat(canonical_target)
    except FileNotFoundError:
        return canonical_target
    except OSError as exc:
        raise OKFSerializationError(
            f"Failed inspecting canonical OKF output_dir '{canonical_target}': {exc}"
        ) from exc

    if stat.S_ISLNK(st_target.st_mode):
        raise OKFSerializationError(
            f"OKF output_dir cannot be a symlink: '{canonical_target}'"
        )
    if not stat.S_ISDIR(st_target.st_mode):
        raise OKFSerializationError(
            f"OKF output_dir exists and is not a directory: '{canonical_target}'"
        )
    return canonical_target


def _artifact_prefix_for_target(canonical_target: Path) -> str:
    """Build the target-scoped artifact prefix from the canonical output_dir path."""
    target_tag = _sha256_bytes(str(canonical_target).encode("utf-8"))
    slug = _sanitize_slug(canonical_target.name, max_len=32)
    return f".okf_{slug}__{target_tag}"


def _get_in_process_export_lock(canonical_target: Path) -> threading.Lock:
    key = str(canonical_target)
    with _EXPORT_LOCKS_GUARD:
        lock = _EXPORT_LOCKS_BY_TARGET.get(key)
        if lock is None:
            lock = threading.Lock()
            _EXPORT_LOCKS_BY_TARGET[key] = lock
        return lock


def _acquire_in_process_lock(
    in_proc_lock: threading.Lock,
    *,
    timeout_value: float,
    deadline: float,
    canonical_target: Path,
) -> None:
    """Acquire the per-target threading.Lock using slices bounded by threading.TIMEOUT_MAX."""
    if timeout_value == 0.0:
        if not in_proc_lock.acquire(blocking=False):
            raise OKFSerializationError(
                f"Timed out acquiring in-process OKF export lock for '{canonical_target}'"
            )
        return

    try:
        timeout_max = float(threading.TIMEOUT_MAX)
    except (OverflowError, TypeError, ValueError) as exc:
        raise OKFSerializationError(
            f"Invalid platform threading.TIMEOUT_MAX while acquiring OKF lock for '{canonical_target}'"
        ) from exc
    if not math.isfinite(timeout_max) or timeout_max <= 0.0:
        raise OKFSerializationError(
            f"Invalid platform threading.TIMEOUT_MAX ({timeout_max!r}) while acquiring OKF lock for '{canonical_target}'"
        )

    half_max = timeout_max * 0.5
    max_slice = half_max if half_max > 0.0 else timeout_max

    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            if in_proc_lock.acquire(blocking=False):
                return
            raise OKFSerializationError(
                f"Timed out acquiring in-process OKF export lock for '{canonical_target}'"
            )
        slice_timeout = min(remaining, max_slice)
        if in_proc_lock.acquire(blocking=True, timeout=slice_timeout):
            return


@contextmanager
def _acquire_export_lock(
    canonical_target: Path,
    artifact_prefix: str,
    *,
    lock_timeout_seconds: float = 5.0,
    warnings: Optional[List[str]] = None,
) -> Iterator[None]:
    """Acquire the two-level single-writer OKF export lock (in-process + advisory flock)."""
    timeout_value = _validate_lock_timeout(lock_timeout_seconds)
    deadline = time.monotonic() + timeout_value

    o_nofollow = getattr(os, "O_NOFOLLOW", None)
    o_nonblock = getattr(os, "O_NONBLOCK", None)
    if o_nofollow is None or o_nonblock is None:
        raise OKFSerializationError(
            "Cannot safely open OKF lockfile without os.O_NOFOLLOW and os.O_NONBLOCK support"
        )

    in_proc_lock = _get_in_process_export_lock(canonical_target)
    _acquire_in_process_lock(
        in_proc_lock,
        timeout_value=timeout_value,
        deadline=deadline,
        canonical_target=canonical_target,
    )

    lock_path = canonical_target.parent / f"{artifact_prefix}.lock"
    fd: Optional[int] = None
    flock_acquired = False
    primary_exc: Optional[BaseException] = None
    cleanup_errors: List[Tuple[str, OSError]] = []

    try:
        try:
            try:
                canonical_target.parent.mkdir(parents=True, exist_ok=True)
                if lock_path.is_symlink():
                    raise OKFSerializationError(
                        f"OKF lockfile path cannot be a symlink: '{lock_path}'"
                    )
                try:
                    pre_st = os.lstat(lock_path)
                except FileNotFoundError:
                    pre_st = None
                if pre_st is not None:
                    if stat.S_ISLNK(pre_st.st_mode):
                        raise OKFSerializationError(
                            f"OKF lockfile path cannot be a symlink: '{lock_path}'"
                        )
                    if not stat.S_ISREG(pre_st.st_mode):
                        raise OKFSerializationError(
                            f"OKF lockfile path exists and is not a regular file: '{lock_path}'"
                        )

                fd = os.open(
                    lock_path,
                    os.O_CREAT | os.O_RDWR | o_nofollow | o_nonblock,
                    0o600,
                )
                fd_st = os.fstat(fd)
                if not stat.S_ISREG(fd_st.st_mode):
                    raise OKFSerializationError(
                        f"Opened OKF lockfile is not a regular file: '{lock_path}'"
                    )

                while True:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        flock_acquired = True
                        break
                    except BlockingIOError as lock_err:
                        remaining = deadline - time.monotonic()
                        if timeout_value == 0.0 or remaining <= 0.0:
                            raise OKFSerializationError(
                                f"Timed out acquiring cross-process OKF lock for '{canonical_target}'"
                            ) from lock_err
                        time.sleep(min(0.05, remaining))
            except OKFSerializationError:
                raise
            except OSError as os_err:
                raise OKFSerializationError(
                    f"Failed acquiring cross-process OKF lock for '{canonical_target}': {os_err}"
                ) from os_err

            yield
        except BaseException as exc:
            primary_exc = exc
            raise
        finally:
            if flock_acquired and fd is not None:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError as unlock_err:
                    cleanup_errors.append(("flock(LOCK_UN)", unlock_err))
            if fd is not None:
                # If os.close(fd) fails, the descriptor may remain open/leaked in this
                # process; if flock(LOCK_UN) also failed, the advisory lock can remain
                # held until the underlying open file description closes or the process exits.
                try:
                    os.close(fd)
                except OSError as close_err:
                    cleanup_errors.append(("os.close", close_err))
    finally:
        in_proc_lock.release()

    if primary_exc is None and cleanup_errors and warnings is not None:
        for step_name, err in cleanup_errors:
            warnings.append(
                f"OKF lock cleanup warning ({step_name}) for '{lock_path}': {err}"
            )


def _discover_recovery_artifacts(
    parent: Path, artifact_prefix: str
) -> Tuple[List[Path], List[Path], List[Path]]:
    """Discover target-scoped recovery artifacts and verify every entry is a real directory."""
    if not parent.exists():
        return [], [], []
    staging_dirs = sorted(parent.glob(f"{artifact_prefix}.staging.*"))
    backup_dirs = sorted(parent.glob(f"{artifact_prefix}.backup.*"))
    corrupt_dirs = sorted(parent.glob(f"{artifact_prefix}.corrupt.*"))

    for candidate in (*staging_dirs, *backup_dirs, *corrupt_dirs):
        try:
            st = os.lstat(candidate)
        except OSError as exc:
            raise OKFSerializationError(
                f"Failed inspecting OKF recovery artifact '{candidate}': {exc}"
            ) from exc
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            raise OKFSerializationError(
                f"Unexpected non-directory OKF recovery artifact '{candidate}' "
                f"(mode={stat.S_IFMT(st.st_mode):#o})"
            )

    return staging_dirs, backup_dirs, corrupt_dirs


def _is_valid_okf_dir(path: Path) -> bool:
    try:
        return validate_okf_directory(path, raise_on_error=False).is_valid
    except OSError:
        return False


def _remove_recovery_dir(path: Path, *, kind: str) -> None:
    try:
        shutil.rmtree(path)
    except OSError as exc:
        raise OKFSerializationError(
            f"Failed cleaning OKF recovery {kind} directory '{path}': {exc}"
        ) from exc


def _target_exists_as_dir(canonical_target: Path) -> bool:
    try:
        st = os.lstat(canonical_target)
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise OKFSerializationError(
            f"Failed inspecting OKF output_dir '{canonical_target}': {exc}"
        ) from exc
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise OKFSerializationError(
            f"OKF output_dir is not a real directory: '{canonical_target}'"
        )
    return True


def _restore_and_verify_backup(
    valid_backup: Path,
    canonical_target: Path,
    *,
    quarantine_dir: Optional[Path] = None,
) -> None:
    """Restore valid_backup to canonical_target and verify it, rolling back on failure."""
    try:
        os.replace(valid_backup, canonical_target)
    except OSError as exc:
        if quarantine_dir is not None:
            raise OKFSerializationError(
                f"Failed restoring OKF backup '{valid_backup}' to '{canonical_target}' "
                f"(corrupt target preserved at '{quarantine_dir}'): {exc}"
            ) from exc
        raise OKFSerializationError(
            f"Failed restoring OKF backup '{valid_backup}' to '{canonical_target}': {exc}"
        ) from exc

    try:
        validate_okf_directory(canonical_target, raise_on_error=True)
    except Exception as val_exc:
        try:
            os.replace(canonical_target, valid_backup)
        except OSError as rb_exc:
            if quarantine_dir is not None:
                raise OKFSerializationError(
                    f"Post-restoration validation failed for '{canonical_target}' and rollback to "
                    f"'{valid_backup}' also failed (corrupt target preserved at '{quarantine_dir}'): "
                    f"validation={val_exc}; rollback={rb_exc}"
                ) from val_exc
            raise OKFSerializationError(
                f"Post-restoration validation failed for '{canonical_target}' and rollback to "
                f"'{valid_backup}' also failed: validation={val_exc}; rollback={rb_exc}"
            ) from val_exc

        if quarantine_dir is not None:
            raise OKFSerializationError(
                f"Post-restoration validation failed for '{canonical_target}'; rolled back backup to "
                f"'{valid_backup}' and preserved corrupt quarantine '{quarantine_dir}': {val_exc}"
            ) from val_exc
        raise OKFSerializationError(
            f"Post-restoration validation failed for '{canonical_target}'; rolled back backup to "
            f"'{valid_backup}': {val_exc}"
        ) from val_exc


def _recover_and_prepare_output_dir(canonical_target: Path, artifact_prefix: str) -> None:
    """Run target-scoped pre-export crash recovery and artifact cleanup."""
    staging_dirs, backup_dirs, corrupt_dirs = _discover_recovery_artifacts(
        canonical_target.parent, artifact_prefix
    )

    valid_backups: List[Path] = []
    invalid_backups: List[Path] = []
    for bdir in backup_dirs:
        if _is_valid_okf_dir(bdir):
            valid_backups.append(bdir)
        else:
            invalid_backups.append(bdir)

    target_present = _target_exists_as_dir(canonical_target)

    if not backup_dirs:
        # Case C (target present) & Case D (target missing): clean stale staging/corrupt dirs first.
        for sdir in staging_dirs:
            _remove_recovery_dir(sdir, kind="staging")
        for cdir in corrupt_dirs:
            _remove_recovery_dir(cdir, kind="corrupt")
        return

    if target_present:
        if _is_valid_okf_dir(canonical_target):
            # Case B-valid: canonical_target is valid; delete obsolete backups and stale artifacts before swap.
            for bdir in backup_dirs:
                _remove_recovery_dir(bdir, kind="obsolete backup")
            for sdir in staging_dirs:
                _remove_recovery_dir(sdir, kind="staging")
            for cdir in corrupt_dirs:
                _remove_recovery_dir(cdir, kind="corrupt")
            return

        # Case B-corrupt: require exactly 1 valid backup before touching anything.
        if len(valid_backups) != 1:
            raise OKFSerializationError(
                f"Cannot recover corrupt OKF output_dir '{canonical_target}': expected 1 valid backup, "
                f"found {len(valid_backups)} valid out of {len(backup_dirs)} backup(s): "
                f"{[str(p) for p in backup_dirs]}"
            )

        valid_backup = valid_backups[0]
        # Clean only stale staging dirs before mutating canonical_target; keep backups & corrupt dirs intact.
        for sdir in staging_dirs:
            _remove_recovery_dir(sdir, kind="staging")

        quarantine_dir = (
            canonical_target.parent
            / f"{artifact_prefix}.corrupt.{os.getpid()}.{uuid4().hex[:8]}"
        )
        try:
            os.replace(canonical_target, quarantine_dir)
        except OSError as exc:
            raise OKFSerializationError(
                f"Failed quarantining corrupt OKF output_dir '{canonical_target}' to '{quarantine_dir}': {exc}"
            ) from exc

        _restore_and_verify_backup(
            valid_backup, canonical_target, quarantine_dir=quarantine_dir
        )

        # Only after canonical_target is restored and verified valid, clean up quarantine and invalid backups.
        _remove_recovery_dir(quarantine_dir, kind="corrupt")
        for cdir in corrupt_dirs:
            _remove_recovery_dir(cdir, kind="corrupt")
        for ibdir in invalid_backups:
            _remove_recovery_dir(ibdir, kind="invalid backup")
        return

    # Case A: canonical_target missing and backup_dirs non-empty.
    if len(valid_backups) != 1:
        raise OKFSerializationError(
            f"Cannot recover missing OKF output_dir '{canonical_target}': expected 1 valid backup, "
            f"found {len(valid_backups)} valid out of {len(backup_dirs)} backup(s): "
            f"{[str(p) for p in backup_dirs]}"
        )

    valid_backup = valid_backups[0]
    for sdir in staging_dirs:
        _remove_recovery_dir(sdir, kind="staging")

    _restore_and_verify_backup(valid_backup, canonical_target)

    for ibdir in invalid_backups:
        _remove_recovery_dir(ibdir, kind="invalid backup")
    for cdir in corrupt_dirs:
        _remove_recovery_dir(cdir, kind="corrupt")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_sha256(projection: Any) -> str:
    payload = json.dumps(
        projection,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return _sha256_bytes(payload.encode("utf-8"))


def _sanitize_slug(raw: str, *, max_len: int = 48) -> str:
    """Normalize arbitrary paths/names into deterministic ASCII filename/anchor slugs."""
    lowered = raw.lower().replace("/", "_").replace("\\", "_").replace(".", "_")
    cleaned = _SLUG_INVALID_RE.sub("_", lowered)
    collapsed = _MULTI_UNDERSCORE_RE.sub("_", cleaned).strip("_-")
    if not collapsed:
        collapsed = "item"
    return collapsed[:max_len].rstrip("_-") or "item"


def _validate_relative_doc_path(path: str) -> PurePosixPath:
    """Validate that path is a normalized relative POSIX document path with no traversal."""
    if not isinstance(path, str) or not path or "\\" in path or path.startswith("/"):
        raise OKFSerializationError(f"Invalid OKF relative document path: {path!r}")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise OKFSerializationError(
            f"Unnormalized or traversing OKF document path: {path!r}"
        )
    posix = PurePosixPath(path)
    if posix.as_posix() != path:
        raise OKFSerializationError(
            f"Unnormalized OKF relative document path: {path!r}"
        )
    return posix


def compute_relative_link(
    source_doc_path: str,
    target_doc_path: str,
    target_anchor: Optional[str] = None,
) -> str:
    """Compute a deterministic POSIX relative Markdown link from source_doc_path to target_doc_path."""
    _validate_relative_doc_path(source_doc_path)
    target_posix = _validate_relative_doc_path(target_doc_path)

    normalized_anchor: Optional[str] = None
    if target_anchor is not None:
        normalized_anchor = (
            target_anchor if target_anchor.startswith("#") else f"#{target_anchor}"
        )
        if len(normalized_anchor) <= 1:
            raise OKFSerializationError(
                f"Empty anchor fragment for target '{target_doc_path}'"
            )

    if source_doc_path == target_doc_path:
        if normalized_anchor is not None:
            return normalized_anchor
        return target_posix.name

    source_dir = PurePosixPath(source_doc_path).parent.as_posix()
    rel_path = posixpath.relpath(target_doc_path, start=source_dir)
    if normalized_anchor is not None:
        return f"{rel_path}{normalized_anchor}"
    return rel_path


def _md_escape_label(text: str) -> str:
    return text.replace("\\", "\\\\").replace("[", "\\[").replace("]", "\\]")


def _fenced_block(content: str, language: str = "text") -> List[str]:
    """Wrap arbitrary multi-line text in a dynamic-length backtick fence so nothing can break out."""
    longest_run = 0
    current = 0
    for ch in content:
        if ch == "`":
            current += 1
            if current > longest_run:
                longest_run = current
        else:
            current = 0
    fence = "`" * max(3, longest_run + 1)
    lines = [f"{fence}{language}"]
    lines.extend(content.splitlines() if content else [""])
    lines.append(fence)
    return lines


def _json_safe(value: Any) -> Any:
    """Convert Pydantic/nested values cleanly into plain JSON/YAML-safe Python primitives."""
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _provenance_dict(prov: Any) -> Dict[str, Any]:
    return prov.model_dump(mode="json")


def _edge_projection(edge: KnowledgeEdge) -> List[Any]:
    prov = edge.provenance
    if isinstance(prov, InferenceProvenance):
        prov_fields: List[Any] = [
            prov.category,
            prov.rule,
            prov.confidence,
            list(prov.supporting_fact_ids),
        ]
    else:
        prov_fields = [
            prov.category,
            prov.extraction_method,
            None,
            [],
        ]
    return [
        edge.id,
        edge.relation_type,
        edge.source_id,
        edge.target_id,
        _json_safe(edge.metadata),
        *prov_fields,
    ]


def _resolution_projection(res: ImportResolution) -> List[Any]:
    return [
        res.resolution_id,
        res.observation_id,
        res.binding_ordinal,
        res.imported_name,
        res.local_name,
        res.local_alias,
        res.target_kind,
        res.target_id,
        res.resolved_symbol_id,
        list(res.candidate_target_ids),
        res.resolved_module_name,
        res.unresolved_reason,
        res.provenance.rule,
        res.provenance.confidence,
        list(res.provenance.supporting_fact_ids),
    ]


@dataclass
class _RegistryState:
    entity_registry: Dict[str, EntityTarget]
    file_inventory_anchors: Dict[str, str]
    anchors_by_doc: Dict[str, Set[str]]
    mod_doc_by_id: Dict[str, str]
    cfg_doc_by_id: Dict[str, str]
    dep_doc_by_id: Dict[str, str]
    obs_owner_mod_id: Dict[str, str]
    obs_by_id: Dict[str, ImportObservation]


def _allocate_doc_path(
    folder: Optional[str],
    slug_source: str,
    canonical_key: str,
    seen_doc_paths: Set[str],
) -> str:
    """Allocate a collision-free normalized relative doc path in canonical order."""
    if folder is None:
        if slug_source in seen_doc_paths:
            raise OKFSerializationError(f"Duplicate standalone document path: {slug_source!r}")
        seen_doc_paths.add(slug_source)
        return slug_source

    slug = _sanitize_slug(slug_source)
    digest_full = _sha256_bytes(canonical_key.encode("utf-8"))
    candidates = [
        f"{folder}/{slug}__{digest_full[:12]}.md",
        f"{folder}/{slug}__{digest_full}.md",
    ]
    for cand in candidates:
        _validate_relative_doc_path(cand)
        if cand not in seen_doc_paths:
            seen_doc_paths.add(cand)
            return cand

    dup_idx = 2
    while True:
        cand = f"{folder}/{slug}__{digest_full}-dup{dup_idx}.md"
        _validate_relative_doc_path(cand)
        if cand not in seen_doc_paths:
            seen_doc_paths.add(cand)
            return cand
        dup_idx += 1


def _allocate_anchor(
    prefix: str,
    slug_source: str,
    canonical_key: str,
    doc_path: str,
    anchors_by_doc: Dict[str, Set[str]],
) -> str:
    """Allocate a collision-free '#anchor' identifier within doc_path."""
    used = anchors_by_doc[doc_path]
    slug = _sanitize_slug(slug_source, max_len=40)
    digest_full = _sha256_bytes(canonical_key.encode("utf-8"))
    for candidate_id in (
        f"{prefix}-{slug}--{digest_full[:12]}",
        f"{prefix}-{slug}--{digest_full}",
    ):
        anchor = f"#{candidate_id}"
        if anchor not in used:
            used.add(anchor)
            return anchor

    dup_idx = 2
    while True:
        anchor = f"#{prefix}-{slug}--{digest_full}-dup{dup_idx}"
        if anchor not in used:
            used.add(anchor)
            return anchor
        dup_idx += 1


def _build_registry(snapshot: RepositorySnapshot) -> _RegistryState:
    """Build deterministic EntityTarget registry and per-doc anchor registry across snapshot."""
    entity_registry: Dict[str, EntityTarget] = {}
    file_inventory_anchors: Dict[str, str] = {}
    seen_doc_paths: Set[str] = set()
    anchors_by_doc: Dict[str, Set[str]] = defaultdict(set)

    repo_doc = _allocate_doc_path(None, "repository.md", snapshot.repository.id, seen_doc_paths)
    entity_registry[snapshot.repository.id] = EntityTarget(doc_path=repo_doc, anchor=None)
    anchors_by_doc[repo_doc].add("#file-inventory")

    for directory in sorted(snapshot.directories, key=lambda item: item.path):
        if directory.id in entity_registry:
            raise OKFSerializationError(f"Duplicate entity ID in snapshot: '{directory.id}'")
        anchor = _allocate_anchor("dir", directory.path, directory.id, repo_doc, anchors_by_doc)
        entity_registry[directory.id] = EntityTarget(doc_path=repo_doc, anchor=anchor)

    for fw in sorted(snapshot.frameworks, key=lambda item: item.id):
        if fw.id in entity_registry:
            raise OKFSerializationError(f"Duplicate entity ID in snapshot: '{fw.id}'")
        anchor = _allocate_anchor("fw", fw.name, fw.id, repo_doc, anchors_by_doc)
        entity_registry[fw.id] = EntityTarget(doc_path=repo_doc, anchor=anchor)

    df_paths = {df.path for df in snapshot.file_inventory}
    fp_paths = {fp.file_path for fp in snapshot.file_fingerprints}
    if df_paths != fp_paths:
        raise OKFSerializationError(
            "RepositorySnapshot file_inventory and file_fingerprints must have identical paths"
        )
    for df in sorted(snapshot.file_inventory, key=lambda item: item.path):
        anchor = _allocate_anchor("file", df.path, df.path, repo_doc, anchors_by_doc)
        file_inventory_anchors[df.path] = anchor

    cfg_doc_by_id: Dict[str, str] = {}
    for cfg in sorted(snapshot.configurations, key=lambda item: item.file_path):
        if cfg.id in entity_registry:
            raise OKFSerializationError(f"Duplicate entity ID in snapshot: '{cfg.id}'")
        doc_path = _allocate_doc_path("configurations", cfg.file_path, cfg.id, seen_doc_paths)
        entity_registry[cfg.id] = EntityTarget(doc_path=doc_path, anchor=None)
        cfg_doc_by_id[cfg.id] = doc_path

    dep_doc_by_id: Dict[str, str] = {}
    for dep in sorted(snapshot.dependencies, key=lambda item: item.id):
        if dep.id in entity_registry:
            raise OKFSerializationError(f"Duplicate entity ID in snapshot: '{dep.id}'")
        doc_path = _allocate_doc_path(
            "dependencies",
            f"{dep.ecosystem}__{dep.normalized_name}",
            dep.id,
            seen_doc_paths,
        )
        entity_registry[dep.id] = EntityTarget(doc_path=doc_path, anchor=None)
        dep_doc_by_id[dep.id] = doc_path

    mod_doc_by_id: Dict[str, str] = {}
    obs_owner_mod_id: Dict[str, str] = {}
    obs_by_id: Dict[str, ImportObservation] = {}
    for mod in sorted(snapshot.modules, key=lambda item: item.file_path):
        if mod.id in entity_registry:
            raise OKFSerializationError(f"Duplicate entity ID in snapshot: '{mod.id}'")
        folder = "tests" if mod.is_test_file else "modules"
        doc_path = _allocate_doc_path(folder, mod.file_path, mod.id, seen_doc_paths)
        entity_registry[mod.id] = EntityTarget(doc_path=doc_path, anchor=None)
        mod_doc_by_id[mod.id] = doc_path

        for obs in mod.import_observations:
            if obs.id in entity_registry or obs.id in obs_by_id:
                raise OKFSerializationError(f"Duplicate ImportObservation ID: '{obs.id}'")
            anchor = _allocate_anchor("imp", f"l{obs.line_number}", obs.id, doc_path, anchors_by_doc)
            entity_registry[obs.id] = EntityTarget(doc_path=doc_path, anchor=anchor)
            obs_owner_mod_id[obs.id] = mod.id
            obs_by_id[obs.id] = obs

    for sym in snapshot.symbols:
        if sym.id in entity_registry:
            raise OKFSerializationError(f"Duplicate entity ID in snapshot: '{sym.id}'")
        owner_doc = mod_doc_by_id.get(sym.module_id)
        if owner_doc is None:
            raise OKFSerializationError(
                f"SymbolEntity '{sym.id}' references missing module_id '{sym.module_id}'"
            )
        anchor = _allocate_anchor("sym", sym.qualified_name, sym.id, owner_doc, anchors_by_doc)
        entity_registry[sym.id] = EntityTarget(doc_path=owner_doc, anchor=anchor)

    for res in sorted(
        snapshot.import_resolutions,
        key=lambda item: (item.observation_id, item.binding_ordinal),
    ):
        if res.resolution_id in entity_registry:
            raise OKFSerializationError(
                f"Duplicate ImportResolution ID: '{res.resolution_id}'"
            )
        obs = obs_by_id.get(res.observation_id)
        if obs is None:
            raise OKFSerializationError(
                f"ImportResolution '{res.resolution_id}' references missing observation '{res.observation_id}'"
            )
        owner_doc = mod_doc_by_id[obs_owner_mod_id[obs.id]]
        anchor = _allocate_anchor(
            "res",
            f"l{obs.line_number}-{res.binding_ordinal}",
            res.resolution_id,
            owner_doc,
            anchors_by_doc,
        )
        entity_registry[res.resolution_id] = EntityTarget(doc_path=owner_doc, anchor=anchor)

    return _RegistryState(
        entity_registry=entity_registry,
        file_inventory_anchors=file_inventory_anchors,
        anchors_by_doc=anchors_by_doc,
        mod_doc_by_id=mod_doc_by_id,
        cfg_doc_by_id=cfg_doc_by_id,
        dep_doc_by_id=dep_doc_by_id,
        obs_owner_mod_id=obs_owner_mod_id,
        obs_by_id=obs_by_id,
    )


def _compute_entity_hashes(snapshot: RepositorySnapshot) -> Dict[str, str]:
    """Compute canonical entity_content_hashes strictly via app/knowledge/hashing.py."""
    hashes: Dict[str, str] = {}
    fact_entities: List[FactEntity] = [
        snapshot.repository,
        *snapshot.directories,
        *snapshot.configurations,
        *snapshot.dependencies,
        *snapshot.modules,
        *snapshot.symbols,
    ]
    for entity in fact_entities:
        hashes[entity.id] = fact_hash(entity)

    for mod in snapshot.modules:
        for obs in mod.import_observations:
            hashes[obs.id] = import_observation_hash(obs)

    for fw in snapshot.frameworks:
        supporting: Dict[str, Union[str, FactEntity, ImportObservation]] = {}
        for fid in fw.provenance.supporting_fact_ids:
            if fid not in hashes:
                raise OKFSerializationError(
                    f"FrameworkEntity '{fw.id}' references missing supporting fact ID '{fid}'"
                )
            supporting[fid] = hashes[fid]
        try:
            hashes[fw.id] = inference_hash(fw, supporting)
        except ValueError as exc:
            raise OKFSerializationError(
                f"Failed computing inference_hash for '{fw.id}': {exc}"
            ) from exc

    return hashes


def _resolve_target(
    registry: Mapping[str, EntityTarget],
    target_id: str,
    *,
    context: str,
) -> EntityTarget:
    target = registry.get(target_id)
    if target is None:
        raise OKFSerializationError(
            f"Missing OKF entity registry target '{target_id}' referenced by {context}"
        )
    return target


def _resolve_link(
    registry: Mapping[str, EntityTarget],
    source_doc_path: str,
    target_id: str,
    *,
    context: str,
) -> str:
    target = _resolve_target(registry, target_id, context=context)
    return compute_relative_link(source_doc_path, target.doc_path, target.anchor)


def _edge_entry(
    edge: KnowledgeEdge,
    *,
    source_doc_path: str,
    registry: Mapping[str, EntityTarget],
    direction: Literal["outgoing", "incoming"],
) -> Dict[str, Any]:
    counterpart_id = edge.target_id if direction == "outgoing" else edge.source_id
    link = _resolve_link(
        registry,
        source_doc_path,
        counterpart_id,
        context=f"{edge.relation_type} edge '{edge.id}'",
    )
    entry: Dict[str, Any] = {
        "edge_id": edge.id,
        "relation_type": edge.relation_type,
        "source_id": edge.source_id,
        "target_id": edge.target_id,
        "link": link,
        "metadata": _json_safe(edge.metadata),
        "provenance": _provenance_dict(edge.provenance),
    }
    if edge.relation_type == "TESTS":
        raw_records = edge.metadata.get("evidence_records", ())
        evidence_links: List[Dict[str, Any]] = []
        for raw_rec in raw_records:
            rec = (
                raw_rec
                if isinstance(raw_rec, TestEvidenceRecord)
                else TestEvidenceRecord.model_validate(raw_rec)
            )
            obs_link = _resolve_link(
                registry,
                source_doc_path,
                rec.import_observation_id,
                context=f"TESTS edge '{edge.id}' evidence observation",
            )
            fact_links = [
                {
                    "fact_id": fid,
                    "link": _resolve_link(
                        registry,
                        source_doc_path,
                        fid,
                        context=f"TESTS edge '{edge.id}' supporting_fact_id",
                    ),
                }
                for fid in rec.supporting_fact_ids
            ]
            evidence_links.append(
                {
                    "evidence_type": rec.evidence_type,
                    "import_observation_id": rec.import_observation_id,
                    "observation_link": obs_link,
                    "rule": rec.rule,
                    "confidence": rec.confidence,
                    "supporting_facts": fact_links,
                }
            )
        entry["evidence_links"] = evidence_links
    elif isinstance(edge.provenance, InferenceProvenance):
        entry["supporting_facts"] = [
            {
                "fact_id": fid,
                "link": _resolve_link(
                    registry,
                    source_doc_path,
                    fid,
                    context=f"{edge.relation_type} edge '{edge.id}' supporting_fact_id",
                ),
            }
            for fid in edge.provenance.supporting_fact_ids
        ]
    return entry


def _render_yaml_document(frontmatter: Mapping[str, Any], body_lines: Sequence[str]) -> bytes:
    """Serialize frontmatter via PyYAML and combine with LF-normalized UTF-8 Markdown body."""
    dumped = yaml.safe_dump(
        dict(frontmatter),
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
        width=1000,
    ).rstrip("\n")
    full_text = f"---\n{dumped}\n---\n\n" + "\n".join(body_lines).rstrip("\n") + "\n"
    normalized = full_text.replace("\r\n", "\n").replace("\r", "\n")
    return normalized.encode("utf-8")


def _strip_code_spans_and_fences(markdown_body: str) -> str:
    without_fences = _FENCED_CODE_RE.sub("", markdown_body)
    return _INLINE_CODE_RE.sub("", without_fences)


def _split_frontmatter_and_body(text: str) -> Tuple[str, str]:
    if not text.startswith("---\n"):
        raise ValueError("Document must begin with YAML frontmatter delimiter '---\\n'")
    end_idx = text.find("\n---\n", 4)
    if end_idx == -1:
        raise ValueError("Unterminated YAML frontmatter block (missing closing '\\n---\\n')")
    yaml_text = text[4:end_idx]
    body_text = text[end_idx + 5 :]
    return yaml_text, body_text


def _validate_manifest_link(
    errors: List[str],
    *,
    source_doc_path: str,
    raw_link: str,
    valid_anchors_by_doc: Mapping[str, Set[str]],
    context: str,
) -> None:
    if not raw_link:
        errors.append(f"{context}: empty link target in '{source_doc_path}'")
        return
    if "\\" in raw_link or "://" in raw_link or raw_link.startswith("/"):
        errors.append(
            f"{context}: disallowed non-relative or backslash link '{raw_link}' in '{source_doc_path}'"
        )
        return

    path_part, sep, frag_part = raw_link.partition("#")
    if sep and not frag_part:
        errors.append(
            f"{context}: link '{raw_link}' in '{source_doc_path}' has empty '#' anchor fragment"
        )
        return

    if not path_part:
        target_doc_path = source_doc_path
    else:
        source_dir = PurePosixPath(source_doc_path).parent.as_posix()
        joined = path_part if source_dir in ("", ".") else f"{source_dir}/{path_part}"
        normalized = posixpath.normpath(joined)
        if normalized.startswith("../") or normalized in ("..", ".") or normalized.startswith("/"):
            errors.append(
                f"{context}: relative link '{raw_link}' escapes OKF root from '{source_doc_path}'"
            )
            return
        target_doc_path = normalized

    target_anchors = valid_anchors_by_doc.get(target_doc_path)
    if target_anchors is None:
        errors.append(
            f"{context}: broken link '{raw_link}' in '{source_doc_path}' -> missing target '{target_doc_path}'"
        )
        return

    if sep:
        expected_anchor = f"#{frag_part}"
        if expected_anchor not in target_anchors:
            errors.append(
                f"{context}: broken anchor '{raw_link}' in '{source_doc_path}' -> missing anchor '{expected_anchor}' in '{target_doc_path}'"
            )


def _validate_rendered_bundle(
    *,
    manifest: Mapping[str, Any],
    file_bytes_by_path: Mapping[str, bytes],
    snapshot: Optional[RepositorySnapshot] = None,
) -> OKFValidationReport:
    """Validate manifest structure, hashes, YAML frontmatter, relative links, and coverage."""
    errors: List[str] = []
    checked_links = 0

    missing_manifest_keys = sorted(_REQUIRED_MANIFEST_KEYS - set(manifest.keys()))
    if missing_manifest_keys:
        errors.append(f"Manifest missing required keys: {missing_manifest_keys}")
        return OKFValidationReport(
            is_valid=False,
            errors=tuple(errors),
            checked_documents=0,
            checked_links=0,
        )

    raw_docs = manifest.get("documents")
    raw_registry = manifest.get("entity_registry")
    if manifest.get("okf_version") != OKF_VERSION:
        errors.append(
            f"Unsupported or mismatched manifest okf_version: {manifest.get('okf_version')!r}"
        )
    for mkey in ("snapshot_id", "repo_id", "schema_version", "scanner_version"):
        if not isinstance(manifest.get(mkey), str) or not manifest[mkey]:
            errors.append(f"Manifest '{mkey}' must be a non-empty string")
    if not isinstance(manifest.get("content_fingerprint"), str) or not _SHA256_64_RE.fullmatch(
        manifest["content_fingerprint"]
    ):
        errors.append("Manifest 'content_fingerprint' must be a 64-character SHA-256 hex digest")
    if not isinstance(raw_docs, list):
        errors.append("Manifest 'documents' must be a list")
        return OKFValidationReport(False, tuple(errors), 0, 0)
    if not isinstance(raw_registry, dict):
        errors.append("Manifest 'entity_registry' must be a mapping")
        return OKFValidationReport(False, tuple(errors), 0, 0)

    expected_doc_paths: Set[str] = set()
    doc_records_by_path: Dict[str, Mapping[str, Any]] = {}
    for idx, rec in enumerate(raw_docs):
        if not isinstance(rec, dict):
            errors.append(f"Manifest documents[{idx}] must be an object")
            continue
        missing_rec = sorted(_REQUIRED_DOC_RECORD_KEYS - set(rec.keys()))
        if missing_rec:
            errors.append(f"Manifest documents[{idx}] missing keys: {missing_rec}")
            continue
        if rec.get("doc_type") not in _VALID_DOC_TYPES:
            errors.append(f"Manifest documents[{idx}] invalid doc_type: {rec.get('doc_type')!r}")
        for hkey in ("primary_entity_content_hash", "aggregate_content_hash", "document_sha256"):
            hval = rec.get(hkey)
            if not isinstance(hval, str) or not _SHA256_64_RE.fullmatch(hval):
                errors.append(f"Manifest documents[{idx}] invalid '{hkey}': {hval!r}")
        rec_eids = rec.get("entity_ids")
        if not isinstance(rec_eids, list) or not rec_eids or not all(
            isinstance(eid, str) and eid for eid in rec_eids
        ):
            errors.append(f"Manifest documents[{idx}] 'entity_ids' must be a non-empty list of strings")
        doc_path = rec["doc_path"]
        try:
            _validate_relative_doc_path(doc_path)
        except OKFSerializationError as exc:
            errors.append(f"Manifest documents[{idx}] invalid doc_path: {exc}")
            continue
        if doc_path in expected_doc_paths:
            errors.append(f"Duplicate doc_path '{doc_path}' in manifest")
            continue
        expected_doc_paths.add(doc_path)
        doc_records_by_path[doc_path] = rec

    actual_md_paths = set(file_bytes_by_path.keys())
    missing_files = sorted(expected_doc_paths - actual_md_paths)
    extra_files = sorted(actual_md_paths - expected_doc_paths)
    if missing_files:
        errors.append(f"Missing expected OKF Markdown documents: {missing_files}")
    if extra_files:
        errors.append(f"Unexpected unmanifested Markdown files in output directory: {extra_files}")

    # Validate entity_registry targets & document existence
    registry_doc_paths: Dict[str, str] = {}
    for eid, loc in raw_registry.items():
        if (
            not isinstance(loc, dict)
            or "doc_path" not in loc
            or "anchor" not in loc
            or not isinstance(loc["doc_path"], str)
            or (loc["anchor"] is not None and not isinstance(loc["anchor"], str))
        ):
            errors.append(
                f"Invalid entity_registry entry for '{eid}': must contain 'doc_path' (str) and 'anchor' (str|null)"
            )
            continue
        dp = loc["doc_path"]
        try:
            _validate_relative_doc_path(dp)
        except OKFSerializationError as exc:
            errors.append(f"Invalid entity_registry doc_path for '{eid}': {exc}")
            continue
        if dp not in expected_doc_paths:
            errors.append(
                f"Entity registry '{eid}' points to non-manifested doc_path '{dp}'"
            )
        registry_doc_paths[eid] = dp

    # Parse every rendered Markdown file and extract frontmatter + declared HTML anchors
    parsed_frontmatter: Dict[str, Dict[str, Any]] = {}
    parsed_bodies: Dict[str, str] = {}
    valid_anchors_by_doc: Dict[str, Set[str]] = {}

    for doc_path in sorted(expected_doc_paths & actual_md_paths):
        raw_bytes = file_bytes_by_path[doc_path]
        actual_sha = _sha256_bytes(raw_bytes)
        rec = doc_records_by_path[doc_path]
        if actual_sha != rec["document_sha256"]:
            errors.append(
                f"Document SHA-256 mismatch for '{doc_path}': actual {actual_sha} != manifest {rec['document_sha256']}"
            )
        if b"\r" in raw_bytes:
            errors.append(f"Document '{doc_path}' contains non-LF CR line endings")
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            errors.append(f"Document '{doc_path}' is not valid UTF-8: {exc}")
            continue

        try:
            yaml_text, body_text = _split_frontmatter_and_body(text)
            fm = yaml.safe_load(yaml_text)
        except Exception as exc:
            errors.append(f"Invalid YAML frontmatter in '{doc_path}': {exc}")
            continue

        if not isinstance(fm, dict):
            errors.append(f"Frontmatter in '{doc_path}' must decode to a mapping")
            continue

        for key in _REQUIRED_FRONTMATTER_KEYS:
            if key not in fm:
                errors.append(f"Frontmatter in '{doc_path}' missing '{key}'")

        if "okf_version" in fm and fm.get("okf_version") != manifest.get("okf_version"):
            errors.append(
                f"Frontmatter okf_version mismatch in '{doc_path}': {fm.get('okf_version')!r} != {manifest.get('okf_version')!r}"
            )
        if "doc_id" in fm and fm.get("doc_id") != rec["doc_id"]:
            errors.append(
                f"Frontmatter doc_id mismatch in '{doc_path}': {fm.get('doc_id')!r} != {rec['doc_id']!r}"
            )
        if "doc_type" in fm and fm.get("doc_type") != rec["doc_type"]:
            errors.append(
                f"Frontmatter doc_type mismatch in '{doc_path}': {fm.get('doc_type')!r} != {rec['doc_type']!r}"
            )
        for manifest_key in (
            "snapshot_id",
            "repo_id",
            "commit_sha",
            "content_fingerprint",
            "schema_version",
            "scanner_version",
        ):
            if manifest_key in fm and fm.get(manifest_key) != manifest.get(manifest_key):
                errors.append(f"Frontmatter {manifest_key} mismatch in '{doc_path}'")

        agg_hash = fm.get("aggregate_content_hash")
        if "aggregate_content_hash" in fm:
            if not isinstance(agg_hash, str) or not _SHA256_64_RE.fullmatch(agg_hash):
                errors.append(f"Invalid frontmatter aggregate_content_hash format in '{doc_path}'")
            elif agg_hash != rec["aggregate_content_hash"]:
                errors.append(f"Frontmatter aggregate_content_hash mismatch in '{doc_path}'")

        fm_entity_ids = fm.get("entity_ids")
        if "entity_ids" in fm:
            if not isinstance(fm_entity_ids, list) or not all(
                isinstance(eid, str) and eid for eid in fm_entity_ids
            ):
                errors.append(f"Frontmatter entity_ids in '{doc_path}' must be a list of non-empty strings")
            elif isinstance(rec.get("entity_ids"), list) and tuple(fm_entity_ids) != tuple(rec["entity_ids"]):
                errors.append(f"Frontmatter entity_ids mismatch manifest in '{doc_path}'")

        primary_fm = fm.get("primary_entity")
        primary_id: Optional[str] = None
        if "primary_entity" in fm:
            if not isinstance(primary_fm, dict):
                errors.append(f"Frontmatter primary_entity in '{doc_path}' must be a mapping")
            else:
                for pkey in _REQUIRED_PRIMARY_ENTITY_KEYS:
                    if pkey not in primary_fm:
                        errors.append(f"Frontmatter primary_entity in '{doc_path}' missing '{pkey}'")
                pid = primary_fm.get("id")
                if "id" in primary_fm:
                    if not isinstance(pid, str) or not pid:
                        errors.append(f"Frontmatter primary_entity.id in '{doc_path}' must be a non-empty string")
                    else:
                        primary_id = pid
                        if "entity_id" in fm and fm.get("entity_id") != primary_id:
                            errors.append(f"Frontmatter entity_id does not match primary_entity.id in '{doc_path}'")
                        if isinstance(rec.get("entity_ids"), list) and rec["entity_ids"] and rec["entity_ids"][0] != primary_id:
                            errors.append(f"Frontmatter primary_entity.id is not the primary entity in '{doc_path}'")
                if "entity_type" in primary_fm and (
                    not isinstance(primary_fm.get("entity_type"), str) or not primary_fm["entity_type"]
                ):
                    errors.append(f"Frontmatter primary_entity.entity_type in '{doc_path}' must be a non-empty string")
                if "provenance" in primary_fm:
                    pprov = primary_fm.get("provenance")
                    if not isinstance(pprov, dict) or not isinstance(pprov.get("category"), str) or not pprov["category"]:
                        errors.append(
                            f"Frontmatter primary_entity.provenance in '{doc_path}' must be a mapping with 'category'"
                        )
                if "content_hash" in primary_fm:
                    phash = primary_fm.get("content_hash")
                    if not isinstance(phash, str) or not _SHA256_64_RE.fullmatch(phash):
                        errors.append(f"Invalid frontmatter primary_entity.content_hash format in '{doc_path}'")
                    elif phash != rec["primary_entity_content_hash"]:
                        errors.append(f"Frontmatter primary_entity.content_hash mismatch in '{doc_path}'")

        for eid in rec["entity_ids"]:
            if eid not in registry_doc_paths:
                errors.append(f"Entity '{eid}' in '{doc_path}' missing from entity_registry")
            elif registry_doc_paths[eid] != doc_path:
                errors.append(
                    f"Entity '{eid}' listed in '{doc_path}' maps to '{registry_doc_paths[eid]}' in entity_registry"
                )

        res_ids_in_doc: Set[str] = set()
        if "import_resolutions" in fm:
            raw_res_list = fm.get("import_resolutions")
            if not isinstance(raw_res_list, list):
                errors.append(f"Frontmatter import_resolutions in '{doc_path}' must be a list")
            else:
                for idx, item in enumerate(raw_res_list):
                    if not isinstance(item, dict) or not isinstance(item.get("resolution_id"), str) or not item["resolution_id"]:
                        errors.append(
                            f"Frontmatter import_resolutions[{idx}] in '{doc_path}' missing valid 'resolution_id'"
                        )
                    else:
                        res_ids_in_doc.add(item["resolution_id"])

        entity_hashes_fm = fm.get("entity_content_hashes")
        if "entity_content_hashes" in fm:
            if not isinstance(entity_hashes_fm, dict):
                errors.append(f"Frontmatter entity_content_hashes in '{doc_path}' must be a mapping")
            else:
                for eid, chash in entity_hashes_fm.items():
                    if not isinstance(chash, str) or not _SHA256_64_RE.fullmatch(chash):
                        errors.append(f"Invalid entity_content_hash for '{eid}' in '{doc_path}'")
                    if eid not in registry_doc_paths:
                        errors.append(
                            f"Entity '{eid}' in frontmatter entity_content_hashes of '{doc_path}' missing from entity_registry"
                        )
                    elif registry_doc_paths[eid] != doc_path:
                        errors.append(
                            f"Entity '{eid}' in frontmatter entity_content_hashes of '{doc_path}' maps to '{registry_doc_paths[eid]}'"
                        )
                declared_eids = set(rec["entity_ids"]) if isinstance(rec.get("entity_ids"), list) else set()
                expected_hash_eids = declared_eids - res_ids_in_doc
                missing_hash_eids = sorted(expected_hash_eids - set(entity_hashes_fm.keys()))
                extra_hash_eids = sorted(set(entity_hashes_fm.keys()) - expected_hash_eids)
                if missing_hash_eids:
                    errors.append(
                        f"Frontmatter entity_content_hashes in '{doc_path}' missing entity IDs: {missing_hash_eids}"
                    )
                if extra_hash_eids:
                    errors.append(
                        f"Frontmatter entity_content_hashes in '{doc_path}' contains undeclared entity IDs: {extra_hash_eids}"
                    )
                if (
                    primary_id is not None
                    and isinstance(primary_fm, dict)
                    and primary_id in entity_hashes_fm
                    and entity_hashes_fm[primary_id] != primary_fm.get("content_hash")
                ):
                    errors.append(
                        f"Frontmatter entity_content_hashes['{primary_id}'] mismatches primary_entity.content_hash in '{doc_path}'"
                    )

        # Check frontmatter entity provenance structure without requiring single composite provenance
        if "provenance" in fm and isinstance(fm.get("embedded_entities"), list) and fm["embedded_entities"]:
            errors.append(
                f"Composite document '{doc_path}' must not define top-level 'provenance'"
            )

        parsed_frontmatter[doc_path] = fm
        parsed_bodies[doc_path] = body_text
        anchors = {f"#{m.group(1)}" for m in _ANCHOR_TAG_RE.finditer(body_text)}
        valid_anchors_by_doc[doc_path] = anchors

    # Validate entity_registry anchors and all Markdown/frontmatter links once all anchors are known
    for eid, loc in raw_registry.items():
        if not isinstance(loc, dict):
            continue
        dp = loc.get("doc_path")
        anchor = loc.get("anchor")
        if anchor is not None and dp in valid_anchors_by_doc:
            if anchor not in valid_anchors_by_doc[dp]:
                errors.append(
                    f"Entity registry target '{eid}' references missing anchor '{anchor}' in '{dp}'"
                )

    for doc_path, body_text in sorted(parsed_bodies.items()):
        cleaned = _strip_code_spans_and_fences(body_text)
        for match in _MD_LINK_RE.finditer(cleaned):
            checked_links += 1
            _validate_manifest_link(
                errors,
                source_doc_path=doc_path,
                raw_link=match.group(1),
                valid_anchors_by_doc=valid_anchors_by_doc,
                context="Markdown body link",
            )

        # Validate relative links recorded in frontmatter relationships
        fm = parsed_frontmatter[doc_path]
        rels = fm.get("relationships", {})
        if isinstance(rels, dict):
            for rel_key, rel_val in rels.items():
                items = rel_val if isinstance(rel_val, list) else ([rel_val] if isinstance(rel_val, dict) else [])
                for item in items:
                    if isinstance(item, dict) and isinstance(item.get("link"), str):
                        checked_links += 1
                        _validate_manifest_link(
                            errors,
                            source_doc_path=doc_path,
                            raw_link=item["link"],
                            valid_anchors_by_doc=valid_anchors_by_doc,
                            context=f"Frontmatter relationship '{rel_key}'",
                        )

    if snapshot is not None:
        expected_reg = _build_registry(snapshot)
        expected_registry = expected_reg.entity_registry

        missing_registry_ids = sorted(set(expected_registry) - set(raw_registry))
        unexpected_registry_ids = sorted(set(raw_registry) - set(expected_registry))
        if missing_registry_ids:
            errors.append(
                f"Snapshot entities absent from OKF entity_registry: {missing_registry_ids[:10]}"
            )
        if unexpected_registry_ids:
            errors.append(
                f"Unexpected entities in OKF entity_registry: {unexpected_registry_ids[:10]}"
            )

        expected_entities_by_doc: Dict[str, Set[str]] = defaultdict(set)
        for eid, exp_target in expected_registry.items():
            expected_entities_by_doc[exp_target.doc_path].add(eid)
            raw_loc = raw_registry.get(eid)
            if not isinstance(raw_loc, dict):
                continue
            if (
                "doc_path" not in raw_loc
                or "anchor" not in raw_loc
                or raw_loc["doc_path"] != exp_target.doc_path
                or raw_loc["anchor"] != exp_target.anchor
            ):
                errors.append(
                    f"Entity registry mismatch for '{eid}': "
                    f"actual=({raw_loc.get('doc_path')!r}, {raw_loc.get('anchor', '<MISSING>')!r}) != "
                    f"expected=({exp_target.doc_path!r}, {exp_target.anchor!r})"
                )

        if expected_doc_paths != set(expected_entities_by_doc):
            missing_docs = sorted(set(expected_entities_by_doc) - expected_doc_paths)
            extra_docs = sorted(expected_doc_paths - set(expected_entities_by_doc))
            if missing_docs:
                errors.append(f"Snapshot documents missing from manifest: {missing_docs[:10]}")
            if extra_docs:
                errors.append(f"Unexpected snapshot documents in manifest: {extra_docs[:10]}")

        for doc_path, exp_eids in sorted(expected_entities_by_doc.items()):
            rec = doc_records_by_path.get(doc_path)
            if rec is None:
                continue
            rec_eids = rec.get("entity_ids")
            if isinstance(rec_eids, list):
                if len(rec_eids) != len(set(rec_eids)):
                    errors.append(f"Duplicate entity_ids listed for '{doc_path}' in manifest")
                if set(rec_eids) != exp_eids:
                    missing_cov = sorted(exp_eids - set(rec_eids))
                    extra_cov = sorted(set(rec_eids) - exp_eids)
                    errors.append(
                        f"Manifest document entity coverage mismatch in '{doc_path}': "
                        f"missing={missing_cov[:5]}, unexpected={extra_cov[:5]}"
                    )

        expected_edges_by_id: Dict[str, KnowledgeEdge] = {e.id: e for e in snapshot.edges}
        outgoing_key_to_rel = {
            "contains": "CONTAINS",
            "uses_framework": "USES_FRAMEWORK",
            "declares": "DECLARES",
            "defines": "DEFINES",
            "imports": "IMPORTS",
            "tests": "TESTS",
        }
        incoming_key_to_rel = {
            "contained_by": "CONTAINS",
            "declared_by": "DECLARES",
            "imported_by": "IMPORTS",
            "tested_by": "TESTS",
        }
        seen_outgoing_edges: Set[str] = set()
        seen_incoming_edges: Set[str] = set()

        for doc_path, fm in sorted(parsed_frontmatter.items()):
            rels = fm.get("relationships")
            if not isinstance(rels, dict):
                errors.append(f"Frontmatter relationships in '{doc_path}' must be a mapping")
                continue

            for rel_key, rel_val in sorted(rels.items()):
                if rel_key in outgoing_key_to_rel:
                    direction = "outgoing"
                    expected_rel_type = outgoing_key_to_rel[rel_key]
                elif rel_key in incoming_key_to_rel:
                    direction = "incoming"
                    expected_rel_type = incoming_key_to_rel[rel_key]
                else:
                    errors.append(f"Unknown relationship bucket '{rel_key}' in '{doc_path}'")
                    continue

                if isinstance(rel_val, list):
                    items = rel_val
                elif isinstance(rel_val, dict):
                    items = [rel_val]
                else:
                    errors.append(
                        f"Frontmatter relationships['{rel_key}'] in '{doc_path}' must be a list or mapping"
                    )
                    continue

                seen_in_bucket: Set[str] = set()
                for idx, item in enumerate(items):
                    if not isinstance(item, dict):
                        errors.append(
                            f"Relationship entry {rel_key}[{idx}] in '{doc_path}' must be a mapping"
                        )
                        continue
                    eid = item.get("edge_id")
                    if not isinstance(eid, str) or not eid:
                        errors.append(
                            f"Relationship entry {rel_key}[{idx}] in '{doc_path}' missing 'edge_id'"
                        )
                        continue
                    if eid in seen_in_bucket:
                        errors.append(
                            f"Duplicate edge_id '{eid}' in '{doc_path}' relationships['{rel_key}']"
                        )
                        continue
                    seen_in_bucket.add(eid)

                    edge = expected_edges_by_id.get(eid)
                    if edge is None:
                        errors.append(
                            f"Unexpected edge_id '{eid}' in '{doc_path}' relationships['{rel_key}']"
                        )
                        continue

                    if direction == "outgoing":
                        if eid in seen_outgoing_edges:
                            errors.append(f"Duplicate outgoing edge_id '{eid}' across OKF documents")
                        seen_outgoing_edges.add(eid)
                        owner_target = expected_registry.get(edge.source_id)
                        counterpart_id = edge.target_id
                    else:
                        if eid in seen_incoming_edges:
                            errors.append(f"Duplicate incoming edge_id '{eid}' across OKF documents")
                        seen_incoming_edges.add(eid)
                        owner_target = expected_registry.get(edge.target_id)
                        counterpart_id = edge.source_id

                    if owner_target is None:
                        errors.append(
                            f"Snapshot edge '{eid}' references missing owner entity in expected registry"
                        )
                        continue
                    if owner_target.doc_path != doc_path:
                        errors.append(
                            f"Relationship '{eid}' ({direction}) placed in '{doc_path}' instead of '{owner_target.doc_path}'"
                        )
                    if item.get("relation_type") != edge.relation_type or edge.relation_type != expected_rel_type:
                        errors.append(
                            f"Relationship '{eid}' relation_type mismatch in '{doc_path}': "
                            f"actual={item.get('relation_type')!r}, bucket={expected_rel_type!r}, expected={edge.relation_type!r}"
                        )
                    if item.get("source_id") != edge.source_id:
                        errors.append(
                            f"Relationship '{eid}' source_id mismatch in '{doc_path}': "
                            f"{item.get('source_id')!r} != {edge.source_id!r}"
                        )
                    if item.get("target_id") != edge.target_id:
                        errors.append(
                            f"Relationship '{eid}' target_id mismatch in '{doc_path}': "
                            f"{item.get('target_id')!r} != {edge.target_id!r}"
                        )
                    expected_prov = _provenance_dict(edge.provenance)
                    if item.get("provenance") != expected_prov:
                        errors.append(
                            f"Relationship '{eid}' provenance mismatch in '{doc_path}'"
                        )
                    if item.get("metadata") != _json_safe(edge.metadata):
                        errors.append(
                            f"Relationship '{eid}' metadata mismatch in '{doc_path}'"
                        )

                    exp_target = expected_registry.get(counterpart_id)
                    if exp_target is None:
                        errors.append(
                            f"Snapshot edge '{eid}' counterpart '{counterpart_id}' missing from expected registry"
                        )
                        continue
                    try:
                        expected_entry = _edge_entry(
                            edge,
                            source_doc_path=doc_path,
                            registry=expected_registry,
                            direction=direction,
                        )
                    except OKFSerializationError as exc:
                        errors.append(f"Snapshot edge '{eid}' resolution error: {exc}")
                        continue

                    if item.get("link") != expected_entry["link"]:
                        errors.append(
                            f"Relationship '{eid}' link mismatch in '{doc_path}': "
                            f"{item.get('link')!r} != {expected_entry['link']!r}"
                        )
                    if "evidence_links" in expected_entry and item.get("evidence_links") != expected_entry["evidence_links"]:
                        errors.append(
                            f"Relationship '{eid}' evidence_links mismatch in '{doc_path}'"
                        )
                    if "supporting_facts" in expected_entry and item.get("supporting_facts") != expected_entry["supporting_facts"]:
                        errors.append(
                            f"Relationship '{eid}' supporting_facts mismatch in '{doc_path}'"
                        )

        missing_outgoing = sorted(set(expected_edges_by_id) - seen_outgoing_edges)
        if missing_outgoing:
            errors.append(f"Snapshot edges absent from OKF documents: {missing_outgoing[:10]}")

        expected_incoming_ids = {
            eid
            for eid, edge in expected_edges_by_id.items()
            if (
                edge.relation_type in ("DECLARES", "IMPORTS", "TESTS")
                or (
                    edge.relation_type == "CONTAINS"
                    and expected_registry[edge.target_id].doc_path != "repository.md"
                )
            )
        }
        missing_incoming = sorted(expected_incoming_ids - seen_incoming_edges)
        if missing_incoming:
            errors.append(
                f"Snapshot incoming backlinks absent from OKF documents: {missing_incoming[:10]}"
            )

    return OKFValidationReport(
        is_valid=(len(errors) == 0),
        errors=tuple(errors),
        checked_documents=len(parsed_frontmatter),
        checked_links=checked_links,
    )


def validate_okf_directory(
    output_dir: Union[str, Path],
    *,
    snapshot: Optional[RepositorySnapshot] = None,
    raise_on_error: bool = True,
) -> OKFValidationReport:
    """Validate an exported OKF directory on disk (manifest, SHA-256 hashes, frontmatter, links)."""
    root = Path(output_dir)
    manifest_path = root / "okf_manifest.json"
    if not root.is_dir():
        report = OKFValidationReport(False, (f"OKF output directory does not exist: '{root}'",), 0, 0)
        if raise_on_error:
            raise OKFValidationError(report.errors)
        return report
    if not manifest_path.is_file():
        report = OKFValidationReport(False, (f"Missing OKF manifest file: '{manifest_path}'",), 0, 0)
        if raise_on_error:
            raise OKFValidationError(report.errors)
        return report

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        report = OKFValidationReport(False, (f"Failed reading '{manifest_path}': {exc}",), 0, 0)
        if raise_on_error:
            raise OKFValidationError(report.errors)
        return report

    if not isinstance(manifest, dict):
        report = OKFValidationReport(False, ("Manifest root must be a JSON object",), 0, 0)
        if raise_on_error:
            raise OKFValidationError(report.errors)
        return report

    file_bytes_by_path: Dict[str, bytes] = {}
    for file_path in sorted(root.rglob("*.md")):
        if file_path.is_file():
            rel = file_path.relative_to(root).as_posix()
            file_bytes_by_path[rel] = file_path.read_bytes()

    report = _validate_rendered_bundle(
        manifest=manifest,
        file_bytes_by_path=file_bytes_by_path,
        snapshot=snapshot,
    )
    if raise_on_error and not report.is_valid:
        raise OKFValidationError(report.errors)
    return report


class OKFSerializer:
    """Deterministic serializer transforming a validated RepositorySnapshot into OKF Markdown."""

    def render(
        self,
        snapshot: RepositorySnapshot,
        *,
        validate: bool = True,
    ) -> OKFExportResult:
        """Render and validate all OKF documents and okf_manifest.json in memory."""
        if validate:
            validate_repository_snapshot(snapshot, raise_on_error=True)

        reg = _build_registry(snapshot)
        entity_hashes = _compute_entity_hashes(snapshot)

        # Verify every KnowledgeEdge endpoint and supporting fact resolves in registry upfront
        edges_by_source: Dict[str, List[KnowledgeEdge]] = defaultdict(list)
        edges_by_target: Dict[str, List[KnowledgeEdge]] = defaultdict(list)
        for edge in sorted(snapshot.edges, key=lambda item: item.id):
            _resolve_target(reg.entity_registry, edge.source_id, context=f"edge '{edge.id}' source")
            _resolve_target(reg.entity_registry, edge.target_id, context=f"edge '{edge.id}' target")
            if isinstance(edge.provenance, InferenceProvenance):
                for fid in edge.provenance.supporting_fact_ids:
                    _resolve_target(
                        reg.entity_registry,
                        fid,
                        context=f"edge '{edge.id}' supporting_fact_id",
                    )
            edges_by_source[edge.source_id].append(edge)
            edges_by_target[edge.target_id].append(edge)

        syms_by_mod: Dict[str, List[SymbolEntity]] = defaultdict(list)
        for sym in snapshot.symbols:
            syms_by_mod[sym.module_id].append(sym)

        resolutions_by_mod: Dict[str, List[ImportResolution]] = defaultdict(list)
        for res in sorted(
            snapshot.import_resolutions,
            key=lambda item: (item.observation_id, item.binding_ordinal),
        ):
            mod_id = reg.obs_owner_mod_id[res.observation_id]
            resolutions_by_mod[mod_id].append(res)
            if res.target_id is not None:
                _resolve_target(
                    reg.entity_registry,
                    res.target_id,
                    context=f"ImportResolution '{res.resolution_id}' target_id",
                )
            if res.resolved_symbol_id is not None:
                _resolve_target(
                    reg.entity_registry,
                    res.resolved_symbol_id,
                    context=f"ImportResolution '{res.resolution_id}' resolved_symbol_id",
                )
            for cand_id in res.candidate_target_ids:
                _resolve_target(
                    reg.entity_registry,
                    cand_id,
                    context=f"ImportResolution '{res.resolution_id}' candidate_target_id",
                )

        rendered_docs: List[Tuple[KnowledgeDocumentRecord, bytes]] = []

        # 1. repository.md
        rendered_docs.append(
            self._render_repository_doc(
                snapshot,
                reg=reg,
                entity_hashes=entity_hashes,
                edges_by_source=edges_by_source,
            )
        )

        # 2. configurations/*.md
        for cfg in sorted(snapshot.configurations, key=lambda item: item.file_path):
            rendered_docs.append(
                self._render_configuration_doc(
                    snapshot,
                    cfg,
                    reg=reg,
                    entity_hashes=entity_hashes,
                    edges_by_source=edges_by_source,
                    edges_by_target=edges_by_target,
                )
            )

        # 3. dependencies/*.md
        for dep in sorted(snapshot.dependencies, key=lambda item: item.id):
            rendered_docs.append(
                self._render_dependency_doc(
                    snapshot,
                    dep,
                    reg=reg,
                    entity_hashes=entity_hashes,
                    edges_by_target=edges_by_target,
                )
            )

        # 4. modules/*.md & tests/*.md
        for mod in sorted(snapshot.modules, key=lambda item: item.file_path):
            rendered_docs.append(
                self._render_module_doc(
                    snapshot,
                    mod,
                    symbols=syms_by_mod.get(mod.id, ()),
                    resolutions=resolutions_by_mod.get(mod.id, ()),
                    reg=reg,
                    entity_hashes=entity_hashes,
                    edges_by_source=edges_by_source,
                    edges_by_target=edges_by_target,
                )
            )

        rendered_docs.sort(key=lambda pair: pair[0].doc_path)
        doc_records = tuple(rec for rec, _ in rendered_docs)
        rendered_files: Dict[str, bytes] = {rec.doc_path: payload for rec, payload in rendered_docs}

        manifest: Dict[str, Any] = {
            "okf_version": OKF_VERSION,
            "snapshot_id": snapshot.id,
            "repo_id": snapshot.repository.id,
            "commit_sha": snapshot.commit_sha,
            "content_fingerprint": snapshot.content_fingerprint,
            "schema_version": snapshot.schema_version,
            "scanner_version": snapshot.scanner_version,
            "entity_registry": {
                eid: {
                    "doc_path": reg.entity_registry[eid].doc_path,
                    "anchor": reg.entity_registry[eid].anchor,
                }
                for eid in sorted(reg.entity_registry.keys())
            },
            "documents": [
                {
                    "doc_id": rec.doc_id,
                    "doc_path": rec.doc_path,
                    "doc_type": rec.doc_type,
                    "entity_ids": list(rec.entity_ids),
                    "primary_entity_content_hash": rec.primary_entity_content_hash,
                    "aggregate_content_hash": rec.aggregate_content_hash,
                    "document_sha256": rec.document_sha256,
                }
                for rec in doc_records
            ],
        }
        manifest_bytes = (
            json.dumps(manifest, indent=2, sort_keys=False, ensure_ascii=False) + "\n"
        ).encode("utf-8")

        all_files: Dict[str, bytes] = {**rendered_files, "okf_manifest.json": manifest_bytes}

        report = _validate_rendered_bundle(
            manifest=manifest,
            file_bytes_by_path=rendered_files,
            snapshot=snapshot if validate else None,
        )
        if not report.is_valid:
            raise OKFValidationError(report.errors)

        return OKFExportResult(
            snapshot_id=snapshot.id,
            output_dir=None,
            manifest_path=None,
            documents=doc_records,
            entity_registry=dict(reg.entity_registry),
            rendered_files=all_files,
            manifest=manifest,
            validation=report,
        )

    def serialize(
        self,
        snapshot: RepositorySnapshot,
        output_dir: Union[str, Path],
        *,
        validate: bool = True,
        lock_timeout_seconds: float = 5.0,
    ) -> OKFExportResult:
        """Render, validate, and export OKF Markdown documents + okf_manifest.json to output_dir.

        Ownership, synchronization, and replacement semantics (M2D.3):
        - ``output_dir`` is exclusively owned by the OKF exporter. The full-directory backup-swap
          replaces the entire previous contents of ``output_dir`` (including non-Markdown files),
          while strictly preserving all unrelated sibling files and directories in ``output_dir.parent``.
        - ``output_dir`` is validated (rejecting symlinks including broken symlinks, regular files,
          and filesystem roots) and canonically resolved before lock acquisition or crash recovery.
        - All documents are rendered and validated in memory via ``render()`` and staged/validated in
          a target-scoped staging directory prior to promotion.
        - Promotion uses a two-rename backup-swap (``output_dir -> backup_dir``, then
          ``staging_dir -> output_dir``, then ``rmtree(backup_dir)``) under a single-writer lock.
          This provides rollback and crash-recovery safety, but does not guarantee uninterrupted
          directory visibility to concurrent readers that do not acquire the export lock.
        """
        timeout_seconds = _validate_lock_timeout(lock_timeout_seconds)
        result = self.render(snapshot, validate=validate)
        canonical_target = _validate_and_resolve_output_dir(output_dir)
        artifact_prefix = _artifact_prefix_for_target(canonical_target)

        warnings: List[str] = []
        report: Optional[OKFValidationReport] = None

        with _acquire_export_lock(
            canonical_target,
            artifact_prefix,
            lock_timeout_seconds=timeout_seconds,
            warnings=warnings,
        ):
            _recover_and_prepare_output_dir(canonical_target, artifact_prefix)

            staging_dir = (
                canonical_target.parent
                / f"{artifact_prefix}.staging.{os.getpid()}.{uuid4().hex[:8]}"
            )
            try:
                staging_dir.mkdir(parents=True, exist_ok=False)
            except OSError as exc:
                raise OKFSerializationError(
                    f"Failed creating OKF staging directory '{staging_dir}': {exc}"
                ) from exc

            try:
                for rel_path in sorted(result.rendered_files):
                    if rel_path == "okf_manifest.json":
                        continue
                    dest = staging_dir / rel_path
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(result.rendered_files[rel_path])

                (staging_dir / "okf_manifest.json").write_bytes(
                    result.rendered_files["okf_manifest.json"]
                )

                report = validate_okf_directory(
                    staging_dir,
                    snapshot=snapshot if validate else None,
                    raise_on_error=True,
                )

                if not _target_exists_as_dir(canonical_target):
                    try:
                        os.replace(staging_dir, canonical_target)
                    except OSError as exc:
                        raise OKFSerializationError(
                            f"Failed promoting staged OKF directory '{staging_dir}' to '{canonical_target}': {exc}"
                        ) from exc
                else:
                    backup_dir = (
                        canonical_target.parent
                        / f"{artifact_prefix}.backup.{os.getpid()}.{uuid4().hex[:8]}"
                    )
                    try:
                        os.replace(canonical_target, backup_dir)
                    except OSError as exc:
                        raise OKFSerializationError(
                            f"Failed moving existing OKF output_dir '{canonical_target}' to backup '{backup_dir}': {exc}"
                        ) from exc

                    try:
                        os.replace(staging_dir, canonical_target)
                    except OSError as step_b_exc:
                        try:
                            os.replace(backup_dir, canonical_target)
                        except OSError as rollback_exc:
                            raise OKFSerializationError(
                                f"Failed promoting staged OKF directory '{staging_dir}' to '{canonical_target}' "
                                f"and failed rolling back backup '{backup_dir}': "
                                f"promote={step_b_exc}; rollback={rollback_exc}"
                            ) from step_b_exc
                        raise OKFSerializationError(
                            f"Failed promoting staged OKF directory '{staging_dir}' to '{canonical_target}'; "
                            f"restored prior export from '{backup_dir}': {step_b_exc}"
                        ) from step_b_exc

                    try:
                        shutil.rmtree(backup_dir)
                    except OSError as cleanup_exc:
                        warnings.append(
                            f"OKF post-swap backup cleanup warning for '{backup_dir}': {cleanup_exc}"
                        )
            finally:
                if staging_dir.exists():
                    shutil.rmtree(staging_dir, ignore_errors=True)

        assert report is not None
        manifest_file = canonical_target / "okf_manifest.json"
        return OKFExportResult(
            snapshot_id=result.snapshot_id,
            output_dir=canonical_target,
            manifest_path=manifest_file,
            documents=result.documents,
            entity_registry=result.entity_registry,
            rendered_files=result.rendered_files,
            manifest=result.manifest,
            validation=report,
            warnings=tuple(warnings),
        )

    def _base_envelope(
        self,
        snapshot: RepositorySnapshot,
        *,
        doc_path: str,
        doc_type: DocumentType,
        primary_id: str,
        entity_ids: Sequence[str],
        doc_entity_hashes: Mapping[str, str],
        aggregate_hash: str,
    ) -> Dict[str, Any]:
        return {
            "okf_version": OKF_VERSION,
            "doc_id": f"doc:{snapshot.repository.id}:{doc_path}",
            "doc_type": doc_type,
            "snapshot_id": snapshot.id,
            "repo_id": snapshot.repository.id,
            "commit_sha": snapshot.commit_sha,
            "content_fingerprint": snapshot.content_fingerprint,
            "schema_version": snapshot.schema_version,
            "scanner_version": snapshot.scanner_version,
            "entity_id": primary_id,
            "entity_ids": list(entity_ids),
            "entity_content_hashes": {
                eid: doc_entity_hashes[eid] for eid in sorted(doc_entity_hashes)
            },
            "aggregate_content_hash": aggregate_hash,
        }

    def _render_repository_doc(
        self,
        snapshot: RepositorySnapshot,
        *,
        reg: _RegistryState,
        entity_hashes: Mapping[str, str],
        edges_by_source: Mapping[str, Sequence[KnowledgeEdge]],
    ) -> Tuple[KnowledgeDocumentRecord, bytes]:
        repo = snapshot.repository
        doc_path = reg.entity_registry[repo.id].doc_path
        sorted_dirs = sorted(snapshot.directories, key=lambda item: item.path)
        sorted_fws = sorted(snapshot.frameworks, key=lambda item: item.id)

        entity_ids: List[str] = [
            repo.id,
            *(d.id for d in sorted_dirs),
            *(fw.id for fw in sorted_fws),
        ]
        doc_entity_hashes = {eid: entity_hashes[eid] for eid in entity_ids}

        contains_edges: List[KnowledgeEdge] = [
            *(e for e in edges_by_source.get(repo.id, ()) if e.relation_type == "CONTAINS"),
            *(
                e
                for d in sorted_dirs
                for e in edges_by_source.get(d.id, ())
                if e.relation_type == "CONTAINS"
            ),
        ]
        uses_fw_edges: List[KnowledgeEdge] = [
            e for e in edges_by_source.get(repo.id, ()) if e.relation_type == "USES_FRAMEWORK"
        ]
        doc_edges = sorted([*contains_edges, *uses_fw_edges], key=lambda item: item.id)

        fp_by_path = {fp.file_path: fp for fp in snapshot.file_fingerprints}
        inventory_rows = [
            [
                df.path,
                df.size_bytes,
                df.extension,
                df.language,
                df.is_binary,
                df.is_test_file,
                df.skipped_reason,
                fp_by_path[df.path].content_status,
                fp_by_path[df.path].file_sha256,
            ]
            for df in sorted(snapshot.file_inventory, key=lambda item: item.path)
        ]

        aggregate_hash = _canonical_sha256(
            {
                "doc_type": "repository",
                "primary_entity_id": repo.id,
                "entity_hashes": [[eid, doc_entity_hashes[eid]] for eid in sorted(doc_entity_hashes)],
                "import_resolutions": [],
                "relationships": [_edge_projection(e) for e in doc_edges],
                "file_inventory": inventory_rows,
            }
        )

        embedded_entities: List[Dict[str, Any]] = []
        for d in sorted_dirs:
            embedded_entities.append(
                {
                    "id": d.id,
                    "entity_type": "Directory",
                    "path": d.path,
                    "content_hash": doc_entity_hashes[d.id],
                    "anchor": reg.entity_registry[d.id].anchor,
                    "provenance": _provenance_dict(d.provenance),
                }
            )
        for fw in sorted_fws:
            embedded_entities.append(
                {
                    "id": fw.id,
                    "entity_type": "Framework",
                    "name": fw.name,
                    "category": fw.category,
                    "content_hash": doc_entity_hashes[fw.id],
                    "anchor": reg.entity_registry[fw.id].anchor,
                    "provenance": _provenance_dict(fw.provenance),
                }
            )

        frontmatter: Dict[str, Any] = {
            **self._base_envelope(
                snapshot,
                doc_path=doc_path,
                doc_type="repository",
                primary_id=repo.id,
                entity_ids=entity_ids,
                doc_entity_hashes=doc_entity_hashes,
                aggregate_hash=aggregate_hash,
            ),
            "name": repo.name,
            "root_path": repo.root_path,
            "remote_url": repo.remote_url,
            "default_branch": repo.default_branch,
            "language_stats": [s.model_dump(mode="json") for s in repo.language_stats],
            "primary_entity": {
                "id": repo.id,
                "entity_type": "Repository",
                "content_hash": doc_entity_hashes[repo.id],
                "provenance": _provenance_dict(repo.provenance),
            },
            "embedded_entities": embedded_entities,
            "relationships": {
                "contains": [
                    _edge_entry(
                        e,
                        source_doc_path=doc_path,
                        registry=reg.entity_registry,
                        direction="outgoing",
                    )
                    for e in sorted(contains_edges, key=lambda item: item.id)
                ],
                "uses_framework": [
                    _edge_entry(
                        e,
                        source_doc_path=doc_path,
                        registry=reg.entity_registry,
                        direction="outgoing",
                    )
                    for e in sorted(uses_fw_edges, key=lambda item: item.id)
                ],
            },
        }

        lines: List[str] = [
            f"# Repository: `{repo.name}`",
            "",
            f"- **ID**: `{repo.id}`",
            f"- **Snapshot ID**: `{snapshot.id}`",
            f"- **Commit SHA**: `{snapshot.commit_sha or 'none'}`",
            f"- **Remote URL**: `{repo.remote_url or 'none'}`",
            f"- **Default Branch**: `{repo.default_branch or 'none'}`",
            f"- **Primary Provenance**: `{repo.provenance.category}` via `{repo.provenance.extraction_method}`",
            "",
            "## Language Statistics",
            "",
        ]
        if repo.language_stats:
            lines.extend(["| Language | Files | Bytes |", "|---|---:|---:|"])
            for stat in repo.language_stats:
                lines.append(f"| `{stat.language}` | {stat.file_count} | {stat.total_bytes} |")
        else:
            lines.append("_No language statistics recorded._")

        lines.extend(["", "## Directories & Contained Items (`CONTAINS`)", ""])
        if sorted_dirs:
            for d in sorted_dirs:
                anchor_id = (reg.entity_registry[d.id].anchor or "").lstrip("#")
                lines.append(f'<a id="{anchor_id}"></a>')
                lines.append(f"### Directory `{d.path}/`")
                lines.append("")
                lines.append(
                    f"- **ID**: `{d.id}` (`{d.provenance.category}`, `{d.provenance.extraction_method}`)"
                )
                lines.append("")
        else:
            lines.append("_No non-root subdirectories discovered._")
            lines.append("")

        lines.extend(["| Container | Relation | Target | Edge ID | Provenance |", "|---|---|---|---|---|"])
        if contains_edges:
            for e in sorted(contains_edges, key=lambda item: item.id):
                src_link = _resolve_link(
                    reg.entity_registry, doc_path, e.source_id, context=f"CONTAINS '{e.id}' source"
                )
                tgt_link = _resolve_link(
                    reg.entity_registry, doc_path, e.target_id, context=f"CONTAINS '{e.id}' target"
                )
                lines.append(
                    f"| [`{_md_escape_label(e.source_id)}`]({src_link}) | `CONTAINS` | "
                    f"[`{_md_escape_label(e.target_id)}`]({tgt_link}) | `{e.id}` | `{e.provenance.category}` |"
                )
        else:
            lines.append("| — | `CONTAINS` | — | _None_ | — |")

        lines.extend(["", "## Detected Frameworks (`USES_FRAMEWORK`)", ""])
        if sorted_fws:
            for fw in sorted_fws:
                fw_anchor_id = (reg.entity_registry[fw.id].anchor or "").lstrip("#")
                lines.append(f'<a id="{fw_anchor_id}"></a>')
                lines.append(f"### Framework: `{fw.name}` (`{fw.category}`)")
                lines.append("")
                lines.append(
                    f"- **ID**: `{fw.id}` | **Provenance**: `{fw.provenance.category}` "
                    f"(confidence=`{fw.provenance.confidence}`, rule=`{fw.provenance.rule}`)"
                )
                fact_links = ", ".join(
                    f"[`{_md_escape_label(fid)}`]({_resolve_link(reg.entity_registry, doc_path, fid, context=f'Framework {fw.id}')})"
                    for fid in fw.provenance.supporting_fact_ids
                )
                lines.append(f"- **Supporting Facts**: {fact_links}")
                lines.append("")
        else:
            lines.append("_No frameworks detected._")

        lines.extend(["", '<a id="file-inventory"></a>', "## File Inventory & Fingerprints", ""])
        if snapshot.file_inventory:
            lines.extend(
                [
                    "| Path | Size | Extension | Language | Status | Skipped Reason | SHA-256 |",
                    "|---|---:|---|---|---|---|---|",
                ]
            )
            for df in sorted(snapshot.file_inventory, key=lambda item: item.path):
                fp = fp_by_path[df.path]
                row_anchor_id = reg.file_inventory_anchors[df.path].lstrip("#")
                lines.append(
                    f'| <a id="{row_anchor_id}"></a>`{df.path}` | {df.size_bytes} | '
                    f"`{df.extension or '-'}` | `{df.language or '-'}` | `{fp.content_status}` | "
                    f"`{df.skipped_reason or '-'}` | `{fp.file_sha256 or '-'}` |"
                )
        else:
            lines.append("_Repository contains no discovered files._")

        payload = _render_yaml_document(frontmatter, lines)
        record = KnowledgeDocumentRecord(
            doc_id=frontmatter["doc_id"],
            doc_path=doc_path,
            doc_type="repository",
            entity_ids=tuple(entity_ids),
            primary_entity_content_hash=doc_entity_hashes[repo.id],
            aggregate_content_hash=aggregate_hash,
            document_sha256=_sha256_bytes(payload),
        )
        return record, payload

    def _render_configuration_doc(
        self,
        snapshot: RepositorySnapshot,
        cfg: ConfigurationEntity,
        *,
        reg: _RegistryState,
        entity_hashes: Mapping[str, str],
        edges_by_source: Mapping[str, Sequence[KnowledgeEdge]],
        edges_by_target: Mapping[str, Sequence[KnowledgeEdge]],
    ) -> Tuple[KnowledgeDocumentRecord, bytes]:
        doc_path = reg.cfg_doc_by_id[cfg.id]
        doc_entity_hashes = {cfg.id: entity_hashes[cfg.id]}

        contained_by = [
            e for e in edges_by_target.get(cfg.id, ()) if e.relation_type == "CONTAINS"
        ]
        declares_edges = sorted(
            (e for e in edges_by_source.get(cfg.id, ()) if e.relation_type == "DECLARES"),
            key=lambda item: item.id,
        )
        doc_edges = sorted([*contained_by, *declares_edges], key=lambda item: item.id)

        aggregate_hash = _canonical_sha256(
            {
                "doc_type": "configuration",
                "primary_entity_id": cfg.id,
                "entity_hashes": [[cfg.id, doc_entity_hashes[cfg.id]]],
                "import_resolutions": [],
                "relationships": [_edge_projection(e) for e in doc_edges],
                "file_inventory": [],
            }
        )

        rels: Dict[str, Any] = {
            "declares": [
                _edge_entry(
                    e,
                    source_doc_path=doc_path,
                    registry=reg.entity_registry,
                    direction="outgoing",
                )
                for e in declares_edges
            ]
        }
        if contained_by:
            rels["contained_by"] = _edge_entry(
                contained_by[0],
                source_doc_path=doc_path,
                registry=reg.entity_registry,
                direction="incoming",
            )

        frontmatter: Dict[str, Any] = {
            **self._base_envelope(
                snapshot,
                doc_path=doc_path,
                doc_type="configuration",
                primary_id=cfg.id,
                entity_ids=[cfg.id],
                doc_entity_hashes=doc_entity_hashes,
                aggregate_hash=aggregate_hash,
            ),
            "file_path": cfg.file_path,
            "file_type": cfg.file_type,
            "project_name": cfg.project_name,
            "project_version": cfg.project_version,
            "requires_python": cfg.requires_python,
            "metadata": _json_safe(cfg.metadata),
            "primary_entity": {
                "id": cfg.id,
                "entity_type": "Configuration",
                "content_hash": doc_entity_hashes[cfg.id],
                "provenance": _provenance_dict(cfg.provenance),
            },
            "relationships": rels,
        }

        lines: List[str] = [
            f"# Configuration: `{cfg.file_path}`",
            "",
            f"- **ID**: `{cfg.id}`",
            f"- **File Type**: `{cfg.file_type}`",
            f"- **Project Name**: `{cfg.project_name or '-'}`",
            f"- **Project Version**: `{cfg.project_version or '-'}`",
            f"- **Requires Python**: `{cfg.requires_python or '-'}`",
            f"- **Provenance**: `{cfg.provenance.category}` via `{cfg.provenance.extraction_method}`",
        ]
        if contained_by:
            cb_edge = contained_by[0]
            cb_link = _resolve_link(
                reg.entity_registry,
                doc_path,
                cb_edge.source_id,
                context=f"CONTAINS '{cb_edge.id}' source",
            )
            lines.append(
                f"- **Contained By**: [`{_md_escape_label(cb_edge.source_id)}`]({cb_link}) (`{cb_edge.id}`)"
            )

        lines.extend(["", "## Declared Dependencies (`DECLARES`)", ""])
        if declares_edges:
            for e in declares_edges:
                dep_link = _resolve_link(
                    reg.entity_registry, doc_path, e.target_id, context=f"DECLARES '{e.id}' target"
                )
                decls = ", ".join(
                    f"`{d['group']}:{d['specifier'] or '*'}`"
                    for d in e.metadata.get("declarations", [])
                )
                lines.append(
                    f"- [`{_md_escape_label(e.target_id)}`]({dep_link}) (`{e.id}`, `{e.provenance.category}`): {decls}"
                )
        else:
            lines.append("_No dependencies declared by this manifest._")

        payload = _render_yaml_document(frontmatter, lines)
        record = KnowledgeDocumentRecord(
            doc_id=frontmatter["doc_id"],
            doc_path=doc_path,
            doc_type="configuration",
            entity_ids=(cfg.id,),
            primary_entity_content_hash=doc_entity_hashes[cfg.id],
            aggregate_content_hash=aggregate_hash,
            document_sha256=_sha256_bytes(payload),
        )
        return record, payload

    def _render_dependency_doc(
        self,
        snapshot: RepositorySnapshot,
        dep: DependencyEntity,
        *,
        reg: _RegistryState,
        entity_hashes: Mapping[str, str],
        edges_by_target: Mapping[str, Sequence[KnowledgeEdge]],
    ) -> Tuple[KnowledgeDocumentRecord, bytes]:
        doc_path = reg.dep_doc_by_id[dep.id]
        doc_entity_hashes = {dep.id: entity_hashes[dep.id]}

        declared_by = sorted(
            (e for e in edges_by_target.get(dep.id, ()) if e.relation_type == "DECLARES"),
            key=lambda item: item.id,
        )
        imported_by = sorted(
            (e for e in edges_by_target.get(dep.id, ()) if e.relation_type == "IMPORTS"),
            key=lambda item: item.id,
        )
        doc_edges = sorted([*declared_by, *imported_by], key=lambda item: item.id)

        aggregate_hash = _canonical_sha256(
            {
                "doc_type": "dependency",
                "primary_entity_id": dep.id,
                "entity_hashes": [[dep.id, doc_entity_hashes[dep.id]]],
                "import_resolutions": [],
                "relationships": [_edge_projection(e) for e in doc_edges],
                "file_inventory": [],
            }
        )

        frontmatter: Dict[str, Any] = {
            **self._base_envelope(
                snapshot,
                doc_path=doc_path,
                doc_type="dependency",
                primary_id=dep.id,
                entity_ids=[dep.id],
                doc_entity_hashes=doc_entity_hashes,
                aggregate_hash=aggregate_hash,
            ),
            "normalized_name": dep.normalized_name,
            "ecosystem": dep.ecosystem,
            "known_import_roots": list(dep.known_import_roots),
            "specifiers": [s.model_dump(mode="json") for s in dep.specifiers],
            "primary_entity": {
                "id": dep.id,
                "entity_type": "Dependency",
                "content_hash": doc_entity_hashes[dep.id],
                "provenance": _provenance_dict(dep.provenance),
            },
            "relationships": {
                "declared_by": [
                    _edge_entry(
                        e,
                        source_doc_path=doc_path,
                        registry=reg.entity_registry,
                        direction="incoming",
                    )
                    for e in declared_by
                ],
                "imported_by": [
                    _edge_entry(
                        e,
                        source_doc_path=doc_path,
                        registry=reg.entity_registry,
                        direction="incoming",
                    )
                    for e in imported_by
                ],
            },
        }

        lines: List[str] = [
            f"# Dependency: `{dep.normalized_name}` (`{dep.ecosystem}`)",
            "",
            f"- **ID**: `{dep.id}`",
            f"- **Known Import Roots**: `{', '.join(dep.known_import_roots) or '-'}`",
            f"- **Provenance**: `{dep.provenance.category}` via `{dep.provenance.extraction_method}`",
            "",
            "## Declared By (`DECLARES`)",
            "",
        ]
        if declared_by:
            for e in declared_by:
                cfg_link = _resolve_link(
                    reg.entity_registry, doc_path, e.source_id, context=f"DECLARES '{e.id}' source"
                )
                decls = ", ".join(
                    f"`{d['group']}:{d['specifier'] or '*'}`"
                    for d in e.metadata.get("declarations", [])
                )
                lines.append(
                    f"- [`{_md_escape_label(e.source_id)}`]({cfg_link}) (`{e.id}`, `{e.provenance.category}`): {decls}"
                )
        else:
            lines.append("_No manifest declaration edges._")

        lines.extend(["", "## Imported By (`IMPORTS`)", ""])
        if imported_by:
            for e in imported_by:
                mod_link = _resolve_link(
                    reg.entity_registry, doc_path, e.source_id, context=f"IMPORTS '{e.id}' source"
                )
                obs_id = e.metadata.get("observation_id", "")
                obs_link = _resolve_link(
                    reg.entity_registry,
                    doc_path,
                    str(obs_id),
                    context=f"IMPORTS '{e.id}' observation",
                )
                lines.append(
                    f"- [`{_md_escape_label(e.source_id)}`]({mod_link}) at [`L{e.metadata.get('line_number')}`]({obs_link}) "
                    f"(`{e.id}`, `{e.provenance.category}`, `{e.provenance.confidence}`)"
                )
        else:
            lines.append("_Not directly imported by any resolved module observation._")

        payload = _render_yaml_document(frontmatter, lines)
        record = KnowledgeDocumentRecord(
            doc_id=frontmatter["doc_id"],
            doc_path=doc_path,
            doc_type="dependency",
            entity_ids=(dep.id,),
            primary_entity_content_hash=doc_entity_hashes[dep.id],
            aggregate_content_hash=aggregate_hash,
            document_sha256=_sha256_bytes(payload),
        )
        return record, payload

    def _render_module_doc(
        self,
        snapshot: RepositorySnapshot,
        mod: ModuleEntity,
        *,
        symbols: Sequence[SymbolEntity],
        resolutions: Sequence[ImportResolution],
        reg: _RegistryState,
        entity_hashes: Mapping[str, str],
        edges_by_source: Mapping[str, Sequence[KnowledgeEdge]],
        edges_by_target: Mapping[str, Sequence[KnowledgeEdge]],
    ) -> Tuple[KnowledgeDocumentRecord, bytes]:
        doc_path = reg.mod_doc_by_id[mod.id]
        doc_type: DocumentType = "test_module" if mod.is_test_file else "module"

        entity_ids: List[str] = [
            mod.id,
            *(sym.id for sym in symbols),
            *(obs.id for obs in mod.import_observations),
            *(res.resolution_id for res in resolutions),
        ]
        # Entities covered by hashing.py (ModuleEntity, SymbolEntity, ImportObservation)
        doc_entity_hashes: Dict[str, str] = {
            eid: entity_hashes[eid]
            for eid in (mod.id, *(s.id for s in symbols), *(o.id for o in mod.import_observations))
        }

        contained_by = [
            e for e in edges_by_target.get(mod.id, ()) if e.relation_type == "CONTAINS"
        ]
        defines_edges = sorted(
            (e for e in edges_by_source.get(mod.id, ()) if e.relation_type == "DEFINES"),
            key=lambda item: item.id,
        )
        imports_edges = sorted(
            (e for e in edges_by_source.get(mod.id, ()) if e.relation_type == "IMPORTS"),
            key=lambda item: item.id,
        )
        imported_by_edges = sorted(
            (e for e in edges_by_target.get(mod.id, ()) if e.relation_type == "IMPORTS"),
            key=lambda item: item.id,
        )
        tests_outgoing: List[KnowledgeEdge] = sorted(
            (
                e
                for sym in symbols
                for e in edges_by_source.get(sym.id, ())
                if e.relation_type == "TESTS"
            ),
            key=lambda item: item.id,
        )
        tests_incoming: List[KnowledgeEdge] = sorted(
            {
                e.id: e
                for target_id in (mod.id, *(s.id for s in symbols))
                for e in edges_by_target.get(target_id, ())
                if e.relation_type == "TESTS"
            }.values(),
            key=lambda item: item.id,
        )

        doc_edges = sorted(
            {
                e.id: e
                for e in (
                    *contained_by,
                    *defines_edges,
                    *imports_edges,
                    *imported_by_edges,
                    *tests_outgoing,
                    *tests_incoming,
                )
            }.values(),
            key=lambda item: item.id,
        )

        aggregate_hash = _canonical_sha256(
            {
                "doc_type": doc_type,
                "primary_entity_id": mod.id,
                "entity_hashes": [[eid, doc_entity_hashes[eid]] for eid in sorted(doc_entity_hashes)],
                "import_resolutions": [_resolution_projection(res) for res in resolutions],
                "relationships": [_edge_projection(e) for e in doc_edges],
                "file_inventory": [],
            }
        )

        embedded_entities: List[Dict[str, Any]] = []
        for sym in symbols:
            embedded_entities.append(
                {
                    "id": sym.id,
                    "entity_type": "Symbol",
                    "kind": sym.kind,
                    "qualified_name": sym.qualified_name,
                    "content_hash": doc_entity_hashes[sym.id],
                    "anchor": reg.entity_registry[sym.id].anchor,
                    "provenance": _provenance_dict(sym.provenance),
                }
            )
        for obs in mod.import_observations:
            embedded_entities.append(
                {
                    "id": obs.id,
                    "entity_type": "ImportObservation",
                    "line_number": obs.line_number,
                    "content_hash": doc_entity_hashes[obs.id],
                    "anchor": reg.entity_registry[obs.id].anchor,
                    "provenance": _provenance_dict(obs.provenance),
                }
            )

        rels: Dict[str, Any] = {
            "defines": [
                _edge_entry(
                    e,
                    source_doc_path=doc_path,
                    registry=reg.entity_registry,
                    direction="outgoing",
                )
                for e in defines_edges
            ],
            "imports": [
                _edge_entry(
                    e,
                    source_doc_path=doc_path,
                    registry=reg.entity_registry,
                    direction="outgoing",
                )
                for e in imports_edges
            ],
            "imported_by": [
                _edge_entry(
                    e,
                    source_doc_path=doc_path,
                    registry=reg.entity_registry,
                    direction="incoming",
                )
                for e in imported_by_edges
            ],
            "tests": [
                _edge_entry(
                    e,
                    source_doc_path=doc_path,
                    registry=reg.entity_registry,
                    direction="outgoing",
                )
                for e in tests_outgoing
            ],
            "tested_by": [
                _edge_entry(
                    e,
                    source_doc_path=doc_path,
                    registry=reg.entity_registry,
                    direction="incoming",
                )
                for e in tests_incoming
            ],
        }
        if contained_by:
            rels["contained_by"] = _edge_entry(
                contained_by[0],
                source_doc_path=doc_path,
                registry=reg.entity_registry,
                direction="incoming",
            )

        frontmatter: Dict[str, Any] = {
            **self._base_envelope(
                snapshot,
                doc_path=doc_path,
                doc_type=doc_type,
                primary_id=mod.id,
                entity_ids=entity_ids,
                doc_entity_hashes=doc_entity_hashes,
                aggregate_hash=aggregate_hash,
            ),
            "file_path": mod.file_path,
            "module_name": mod.module_name,
            "language": mod.language,
            "size_bytes": mod.size_bytes,
            "line_count": mod.line_count,
            "is_test_file": mod.is_test_file,
            "test_framework": mod.test_framework,
            "parse_error": mod.parse_error,
            "directory_id": mod.directory_id,
            "primary_entity": {
                "id": mod.id,
                "entity_type": "Module",
                "content_hash": doc_entity_hashes[mod.id],
                "provenance": _provenance_dict(mod.provenance),
            },
            "embedded_entities": embedded_entities,
            "import_resolutions": [res.model_dump(mode="json") for res in resolutions],
            "relationships": rels,
        }

        lines: List[str] = [
            f"# {'Test ' if mod.is_test_file else ''}Module: `{mod.file_path}`",
            "",
            f"- **ID**: `{mod.id}`",
            f"- **Module Name**: `{mod.module_name}`",
            f"- **Test Module**: `{mod.is_test_file}` (`{mod.test_framework or '-'}`)",
            f"- **Provenance**: `{mod.provenance.category}` via `{mod.provenance.extraction_method}`",
        ]
        if contained_by:
            cb_edge = contained_by[0]
            cb_link = _resolve_link(
                reg.entity_registry,
                doc_path,
                cb_edge.source_id,
                context=f"CONTAINS '{cb_edge.id}' source",
            )
            lines.append(
                f"- **Contained By**: [`{_md_escape_label(cb_edge.source_id)}`]({cb_link}) (`{cb_edge.id}`)"
            )
        if mod.parse_error:
            lines.extend(["", "**Parse Error**:", "", *_fenced_block(mod.parse_error)])
        if mod.docstring:
            lines.extend(["", "**Module Docstring**:", "", *_fenced_block(mod.docstring)])

        defines_by_target = {e.target_id: e for e in defines_edges}

        lines.extend(["", "## Defined Symbols (`DEFINES`)", ""])
        if symbols:
            for sym in symbols:
                sym_anchor_id = (reg.entity_registry[sym.id].anchor or "").lstrip("#")
                def_edge = defines_by_target.get(sym.id)
                lines.append(f'<a id="{sym_anchor_id}"></a>')
                lines.append(f"### `{sym.kind}` `{sym.qualified_name}`")
                lines.append("")
                lines.append(f"- **ID**: `{sym.id}`")
                if def_edge is not None:
                    lines.append(
                        f"- **DEFINES Edge**: `{def_edge.id}` (`{def_edge.provenance.category}`, "
                        f"lines `{sym.start_line}`–`{sym.end_line or sym.start_line}`)"
                    )
                lines.append(
                    f"- **Provenance**: `{sym.provenance.category}` via `{sym.provenance.extraction_method}`"
                )
                if sym.parent_symbol_id is not None:
                    parent_link = _resolve_link(
                        reg.entity_registry,
                        doc_path,
                        sym.parent_symbol_id,
                        context=f"Symbol '{sym.id}' parent_symbol_id",
                    )
                    lines.append(
                        f"- **Parent Symbol**: [`{_md_escape_label(sym.parent_symbol_id)}`]({parent_link})"
                    )
                if sym.signature:
                    lines.append(f"- **Signature**: `{sym.signature}`")
                if sym.roles:
                    lines.append(f"- **Roles**: `{', '.join(sym.roles)}`")
                if sym.docstring:
                    lines.extend(["", *_fenced_block(sym.docstring)])
                lines.append("")
        else:
            lines.append("_No symbols defined._")

        res_by_obs: Dict[str, List[ImportResolution]] = defaultdict(list)
        for res in resolutions:
            res_by_obs[res.observation_id].append(res)

        lines.extend(["", "## Import Observations & Resolutions (`IMPORTS`)", ""])
        if mod.import_observations:
            for obs in mod.import_observations:
                obs_anchor_id = (reg.entity_registry[obs.id].anchor or "").lstrip("#")
                lines.append(f'<a id="{obs_anchor_id}"></a>')
                lines.append(
                    f"- **Line {obs.line_number}** (`{obs.id}`, `{obs.provenance.category}`): "
                    f"`module={obs.module or '.'}`, `level={obs.level}`, `from={obs.is_from_import}`"
                )
                for res in res_by_obs.get(obs.id, ()):
                    res_anchor_id = (reg.entity_registry[res.resolution_id].anchor or "").lstrip("#")
                    if res.target_id is not None:
                        tgt_id = res.resolved_symbol_id or res.target_id
                        tgt_link = _resolve_link(
                            reg.entity_registry,
                            doc_path,
                            tgt_id,
                            context=f"ImportResolution '{res.resolution_id}'",
                        )
                        target_desc = f"[`{_md_escape_label(tgt_id)}`]({tgt_link})"
                    elif res.target_kind == "ambiguous":
                        cand_links = ", ".join(
                            f"[`{_md_escape_label(cid)}`]({_resolve_link(reg.entity_registry, doc_path, cid, context=f'ImportResolution {res.resolution_id} candidate')})"
                            for cid in res.candidate_target_ids
                        )
                        target_desc = f"ambiguous candidates: {cand_links}"
                    else:
                        target_desc = f"`{res.resolved_module_name or res.unresolved_reason or res.target_kind}`"

                    lines.append(
                        f'  - <a id="{res_anchor_id}"></a>`{res.imported_name}` (`{res.target_kind}` -> {target_desc}, '
                        f"`{res.provenance.category}`, `{res.provenance.confidence}`, `{res.provenance.rule}`)"
                    )
        else:
            lines.append("_No imports observed._")

        if imports_edges:
            lines.extend(["", "### Outgoing `IMPORTS` Edges", ""])
            for e in imports_edges:
                tgt_link = _resolve_link(
                    reg.entity_registry, doc_path, e.target_id, context=f"IMPORTS '{e.id}' target"
                )
                lines.append(
                    f"- [`{_md_escape_label(e.target_id)}`]({tgt_link}) (`{e.id}`, `{e.provenance.category}`, `{e.provenance.confidence}`)"
                )

        if imported_by_edges:
            lines.extend(["", "### Imported By (`IMPORTS`)", ""])
            for e in imported_by_edges:
                src_link = _resolve_link(
                    reg.entity_registry, doc_path, e.source_id, context=f"IMPORTS '{e.id}' source"
                )
                lines.append(
                    f"- [`{_md_escape_label(e.source_id)}`]({src_link}) (`{e.id}`, `{e.provenance.category}`)"
                )

        if tests_outgoing:
            lines.extend(["", "## Tested Targets (`TESTS`)", ""])
            for e in tests_outgoing:
                src_link = _resolve_link(
                    reg.entity_registry, doc_path, e.source_id, context=f"TESTS '{e.id}' source"
                )
                tgt_link = _resolve_link(
                    reg.entity_registry, doc_path, e.target_id, context=f"TESTS '{e.id}' target"
                )
                lines.append(
                    f"- [`{_md_escape_label(e.source_id)}`]({src_link}) → [`{_md_escape_label(e.target_id)}`]({tgt_link}) "
                    f"(`{e.id}`, `{e.provenance.category}`, `{e.provenance.confidence}`, `{e.provenance.rule}`)"
                )

        if tests_incoming:
            lines.extend(["", "## Covered By Tests (`TESTS`)", ""])
            for e in tests_incoming:
                src_link = _resolve_link(
                    reg.entity_registry, doc_path, e.source_id, context=f"TESTS '{e.id}' source"
                )
                tgt_link = _resolve_link(
                    reg.entity_registry, doc_path, e.target_id, context=f"TESTS '{e.id}' target"
                )
                lines.append(
                    f"- [`{_md_escape_label(e.source_id)}`]({src_link}) → [`{_md_escape_label(e.target_id)}`]({tgt_link}) "
                    f"(`{e.id}`, `{e.provenance.category}`, `{e.provenance.confidence}`)"
                )

        payload = _render_yaml_document(frontmatter, lines)
        record = KnowledgeDocumentRecord(
            doc_id=frontmatter["doc_id"],
            doc_path=doc_path,
            doc_type=doc_type,
            entity_ids=tuple(entity_ids),
            primary_entity_content_hash=doc_entity_hashes[mod.id],
            aggregate_content_hash=aggregate_hash,
            document_sha256=_sha256_bytes(payload),
        )
        return record, payload


__all__ = [
    "DocumentType",
    "EntityTarget",
    "KnowledgeDocumentRecord",
    "OKFExportResult",
    "OKFSerializationError",
    "OKFSerializer",
    "OKFValidationError",
    "OKFValidationReport",
    "OKF_VERSION",
    "compute_relative_link",
    "validate_okf_directory",
]
