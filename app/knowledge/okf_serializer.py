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
    Callable,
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

_ALLOWED_OKF_DOC_DIRS = frozenset(
    {"configurations", "dependencies", "modules", "tests"}
)

_DOC_TYPE_DIR_MAP: Mapping[str, str] = {
    "configuration": "configurations",
    "dependency": "dependencies",
    "module": "modules",
    "test_module": "tests",
}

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
    render_input_hash: Optional[str] = None


@dataclass(frozen=True)
class OKFValidationReport:
    """Structured result from validating an OKF export directory or in-memory bundle.

    Callers must inspect ``status`` before interpreting ``is_valid=False``:
    ``status="skipped"`` means validation was not executed (neither pass nor failure),
    whereas ``status="validated"`` with ``is_valid=False`` means validation executed
    and failed.
    """

    is_valid: bool
    errors: Tuple[str, ...]
    checked_documents: int
    checked_links: int
    status: Literal["validated", "skipped"] = "validated"


@dataclass(frozen=True)
class OKFIncrementalReport:
    """Structured summary of incremental export mode, fallback reason, and doc outcomes."""

    mode_requested: Literal["full", "incremental"]
    mode_executed: Literal["full", "incremental", "no_op"]
    fallback_reason: Optional[str]
    added_doc_paths: Tuple[str, ...]
    updated_doc_paths: Tuple[str, ...]
    reused_doc_paths: Tuple[str, ...]
    deleted_doc_paths: Tuple[str, ...]
    previous_snapshot_id: Optional[str]
    target_snapshot_id: str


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
    incremental_report: Optional[OKFIncrementalReport] = None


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


def _validate_previous_manifest_doc_path(doc_path: Any) -> PurePosixPath:
    """Strictly validate a prior manifest doc_path before any filesystem access."""
    if (
        not isinstance(doc_path, str)
        or not doc_path
        or "\\" in doc_path
        or "\x00" in doc_path
        or doc_path.startswith("/")
        or doc_path.endswith("/")
    ):
        raise OKFSerializationError(f"Invalid previous manifest doc_path: {doc_path!r}")
    if any(part in ("", ".", "..") for part in doc_path.split("/")):
        raise OKFSerializationError(
            f"Unnormalized or traversing previous manifest doc_path: {doc_path!r}"
        )
    posix = PurePosixPath(doc_path)
    if posix.as_posix() != doc_path:
        raise OKFSerializationError(
            f"Unnormalized previous manifest doc_path: {doc_path!r}"
        )
    parts = posix.parts
    if parts == ("repository.md",):
        return posix
    if (
        len(parts) == 2
        and parts[0] in _ALLOWED_OKF_DOC_DIRS
        and parts[1].endswith(".md")
        and len(parts[1]) > 3
        and not parts[1].startswith(".")
    ):
        return posix
    raise OKFSerializationError(
        f"Previous manifest doc_path outside allowed OKF locations: {doc_path!r}"
    )


def _verify_safe_existing_path(
    canonical_target: Path,
    rel_doc_path: Union[str, PurePosixPath],
) -> Path:
    """Validate rel_doc_path and inspect every existing path component via os.lstat."""
    doc_posix = _validate_previous_manifest_doc_path(str(rel_doc_path))
    try:
        target_stat = os.lstat(canonical_target)
    except OSError as exc:
        raise OKFSerializationError(
            f"Failed inspecting OKF directory '{canonical_target}': {exc}"
        ) from exc
    if stat.S_ISLNK(target_stat.st_mode) or not stat.S_ISDIR(target_stat.st_mode):
        raise OKFSerializationError(
            f"OKF target '{canonical_target}' is not a real directory"
        )

    cur = canonical_target
    parts = doc_posix.parts
    for dir_part in parts[:-1]:
        cur = cur / dir_part
        try:
            dir_stat = os.lstat(cur)
        except OSError as exc:
            raise OKFSerializationError(
                f"Failed inspecting OKF parent directory '{cur}': {exc}"
            ) from exc
        if stat.S_ISLNK(dir_stat.st_mode) or not stat.S_ISDIR(dir_stat.st_mode):
            raise OKFSerializationError(
                f"Unsafe OKF parent directory (symlink or non-directory): '{cur}'"
            )

    leaf = cur / parts[-1]
    try:
        leaf_stat = os.lstat(leaf)
    except OSError as exc:
        raise OKFSerializationError(
            f"Failed inspecting OKF document '{leaf}': {exc}"
        ) from exc
    if stat.S_ISLNK(leaf_stat.st_mode) or not stat.S_ISREG(leaf_stat.st_mode):
        raise OKFSerializationError(
            f"Unsafe OKF document (symlink or non-regular file): '{leaf}'"
        )
    return leaf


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


def _target_ref_proj(
    reg: _RegistryState,
    entity_id: str,
    *,
    context: str,
) -> List[Optional[str]]:
    target = _resolve_target(reg.entity_registry, entity_id, context=context)
    return [entity_id, target.doc_path, target.anchor]


def _link_from_target_ref(source_doc_path: str, target_ref: Sequence[Optional[str]]) -> str:
    target_doc_path = target_ref[1]
    assert isinstance(target_doc_path, str)
    return compute_relative_link(source_doc_path, target_doc_path, target_ref[2])


def _edge_render_proj(
    edge: KnowledgeEdge,
    *,
    reg: _RegistryState,
    direction: Literal["outgoing", "incoming"],
) -> Dict[str, Any]:
    counterpart_id = edge.target_id if direction == "outgoing" else edge.source_id
    counterpart_ref = _target_ref_proj(
        reg,
        counterpart_id,
        context=f"{edge.relation_type} edge '{edge.id}'",
    )
    proj: Dict[str, Any] = {
        "edge_id": edge.id,
        "relation_type": edge.relation_type,
        "source_id": edge.source_id,
        "target_id": edge.target_id,
        "counterpart_ref": counterpart_ref,
        "metadata": _json_safe(edge.metadata),
        "provenance": _provenance_dict(edge.provenance),
    }
    if edge.relation_type == "TESTS":
        raw_records = edge.metadata.get("evidence_records", ())
        evidence_proj: List[Dict[str, Any]] = []
        for raw_rec in raw_records:
            rec = (
                raw_rec
                if isinstance(raw_rec, TestEvidenceRecord)
                else TestEvidenceRecord.model_validate(raw_rec)
            )
            obs_ref = _target_ref_proj(
                reg,
                rec.import_observation_id,
                context=f"TESTS edge '{edge.id}' evidence observation",
            )
            fact_refs = [
                _target_ref_proj(
                    reg,
                    fid,
                    context=f"TESTS edge '{edge.id}' supporting_fact_id",
                )
                for fid in rec.supporting_fact_ids
            ]
            evidence_proj.append(
                {
                    "evidence_type": rec.evidence_type,
                    "import_observation_id": rec.import_observation_id,
                    "observation_ref": obs_ref,
                    "rule": rec.rule,
                    "confidence": rec.confidence,
                    "supporting_fact_refs": fact_refs,
                }
            )
        proj["evidence_links"] = evidence_proj
    elif isinstance(edge.provenance, InferenceProvenance):
        proj["supporting_fact_refs"] = [
            _target_ref_proj(
                reg,
                fid,
                context=f"{edge.relation_type} edge '{edge.id}' supporting_fact_id",
            )
            for fid in edge.provenance.supporting_fact_ids
        ]

    if edge.relation_type == "IMPORTS" and direction == "incoming":
        obs_id = str(edge.metadata.get("observation_id", ""))
        proj["observation_ref"] = _target_ref_proj(
            reg,
            obs_id,
            context=f"IMPORTS '{edge.id}' observation",
        )
    return proj


def _edge_entry_from_proj(
    edge_proj: Mapping[str, Any],
    *,
    source_doc_path: str,
) -> Dict[str, Any]:
    entry: Dict[str, Any] = {
        "edge_id": edge_proj["edge_id"],
        "relation_type": edge_proj["relation_type"],
        "source_id": edge_proj["source_id"],
        "target_id": edge_proj["target_id"],
        "link": _link_from_target_ref(source_doc_path, edge_proj["counterpart_ref"]),
        "metadata": edge_proj["metadata"],
        "provenance": dict(edge_proj["provenance"]),
    }
    if edge_proj["relation_type"] == "TESTS":
        entry["evidence_links"] = [
            {
                "evidence_type": rec["evidence_type"],
                "import_observation_id": rec["import_observation_id"],
                "observation_link": _link_from_target_ref(
                    source_doc_path, rec["observation_ref"]
                ),
                "rule": rec["rule"],
                "confidence": rec["confidence"],
                "supporting_facts": [
                    {
                        "fact_id": ref[0],
                        "link": _link_from_target_ref(source_doc_path, ref),
                    }
                    for ref in rec["supporting_fact_refs"]
                ],
            }
            for rec in edge_proj["evidence_links"]
        ]
    elif "supporting_fact_refs" in edge_proj:
        entry["supporting_facts"] = [
            {
                "fact_id": ref[0],
                "link": _link_from_target_ref(source_doc_path, ref),
            }
            for ref in edge_proj["supporting_fact_refs"]
        ]
    return entry


@dataclass(frozen=True)
class _BaseRenderInputs:
    doc_id: str
    doc_path: str
    doc_type: DocumentType
    entity_id: str
    entity_ids: Tuple[str, ...]
    entity_content_hashes: Tuple[Tuple[str, str], ...]
    aggregate_content_hash: str
    canonical_payload: Mapping[str, Any]
    render_input_hash: str

    @property
    def primary_entity_content_hash(self) -> str:
        """Return the content hash of this document's primary entity."""
        return dict(self.entity_content_hashes)[self.entity_id]


@dataclass(frozen=True)
class _DocPlanEntry:
    """Manifest-comparable identity and hash projection for one OKF document."""

    doc_id: str
    doc_path: str
    doc_type: DocumentType
    entity_ids: Tuple[str, ...]
    primary_entity_content_hash: str
    aggregate_content_hash: str
    render_input_hash: str


@dataclass(frozen=True)
class _ExistingExportVerification:
    """Result of verifying an existing on-disk OKF export before incremental planning."""

    trusted: bool
    compatible: bool
    is_noop: bool
    fallback_reason: Optional[str]
    previous_snapshot_id: Optional[str]
    prev_manifest: Optional[Mapping[str, Any]]
    verified_bytes_by_path: Mapping[str, bytes]
    verified_manifest_bytes: Optional[bytes]
    validation_report: Optional[OKFValidationReport] = None


@dataclass(frozen=True)
class _RepositoryRenderInputs(_BaseRenderInputs):
    """Canonical single-source-of-truth render descriptor for repository.md."""


@dataclass(frozen=True)
class _ConfigurationRenderInputs(_BaseRenderInputs):
    """Canonical single-source-of-truth render descriptor for configurations/*.md."""


@dataclass(frozen=True)
class _DependencyRenderInputs(_BaseRenderInputs):
    """Canonical single-source-of-truth render descriptor for dependencies/*.md."""


@dataclass(frozen=True)
class _SymbolRenderInputs:
    """Canonical render projection for one SymbolEntity embedded in a module doc."""

    id: str
    module_id: str
    kind: str
    name: str
    qualified_name: str
    start_line: int
    end_line: Optional[int]
    parent_symbol_id: Optional[str]
    parent_symbol_ref: Optional[Tuple[Optional[str], ...]]
    signature: Optional[str]
    parameters: Tuple[str, ...]
    return_annotation: Optional[str]
    is_async: Optional[bool]
    bases: Tuple[str, ...]
    decorators: Tuple[str, ...]
    roles: Tuple[str, ...]
    docstring: Optional[str]
    content_hash: str
    anchor: Optional[str]
    provenance: Mapping[str, Any]


@dataclass(frozen=True)
class _ModuleRenderInputs(_BaseRenderInputs):
    """Canonical single-source-of-truth render descriptor for modules/*.md and tests/*.md."""


def _base_envelope_from_payload(
    payload: Mapping[str, Any],
    *,
    snapshot_id: str,
    content_fingerprint: str,
) -> Dict[str, Any]:
    return {
        "okf_version": payload["okf_version"],
        "doc_id": payload["doc_id"],
        "doc_type": payload["doc_type"],
        "snapshot_id": snapshot_id,
        "repo_id": payload["repo_id"],
        "commit_sha": payload["commit_sha"],
        "content_fingerprint": content_fingerprint,
        "schema_version": payload["schema_version"],
        "scanner_version": payload["scanner_version"],
        "entity_id": payload["entity_id"],
        "entity_ids": list(payload["entity_ids"]),
        "entity_content_hashes": {
            eid: chash for eid, chash in payload["entity_content_hashes"]
        },
        "aggregate_content_hash": payload["aggregate_content_hash"],
    }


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


class _UniqueKeySafeLoader(yaml.SafeLoader):
    """PyYAML SafeLoader that rejects duplicate or unhashable keys in any YAML mapping."""


def _construct_mapping_unique(
    loader: yaml.SafeLoader,
    node: yaml.MappingNode,
    deep: bool = False,
) -> Dict[Any, Any]:
    mapping: Dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key_val = loader.construct_object(key_node, deep=deep)
        try:
            seen = key_val in mapping
        except TypeError as exc:
            raise OKFSerializationError(
                f"Unhashable YAML mapping key detected: {key_val!r}"
            ) from exc
        if seen:
            raise OKFSerializationError(
                f"Duplicate YAML mapping key detected: {key_val!r}"
            )
        mapping[key_val] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeySafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_mapping_unique,
)


def _format_single_line_yaml_scalar(key: str, value: str) -> str:
    """Format one top-level YAML scalar pair with _render_yaml_document's exact safe_dump settings."""
    if not isinstance(value, str) or not value or "\r" in value or "\n" in value:
        raise OKFSerializationError(
            f"Envelope scalar '{key}' must be a single-line non-empty string"
        )
    rendered = yaml.safe_dump(
        {key: value},
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
        width=1000,
    ).rstrip("\n")
    if "\n" in rendered or "\r" in rendered:
        raise OKFSerializationError(
            f"Envelope scalar '{key}' did not serialize to a single YAML line"
        )
    return rendered


def _refresh_reused_document_envelope(
    raw_bytes: bytes,
    *,
    snapshot_id: str,
    content_fingerprint: str,
) -> bytes:
    """Safely update only top-level snapshot_id and content_fingerprint YAML scalars in raw_bytes."""
    if not _SHA256_64_RE.fullmatch(content_fingerprint):
        raise OKFSerializationError(
            f"Invalid content_fingerprint for envelope refresh: {content_fingerprint!r}"
        )
    if b"\r" in raw_bytes:
        raise OKFSerializationError("Reused document contains CR line endings")
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise OKFSerializationError(f"Reused document is not valid UTF-8: {exc}") from exc

    if not text.startswith("---\n"):
        raise OKFSerializationError(
            "Reused document must begin with YAML frontmatter delimiter '---\\n'"
        )
    end_idx = text.find("\n---\n", 4)
    if end_idx < 4:
        raise OKFSerializationError(
            "Reused document has missing or empty YAML frontmatter block"
        )

    yaml_text = text[4:end_idx]
    body_tail = text[end_idx:]

    try:
        orig_parsed = yaml.load(yaml_text, Loader=_UniqueKeySafeLoader)
        root_node = yaml.compose(yaml_text, Loader=yaml.SafeLoader)
    except OKFSerializationError:
        raise
    except yaml.YAMLError as exc:
        raise OKFSerializationError(
            f"Malformed YAML frontmatter in reused document: {exc}"
        ) from exc

    if not isinstance(orig_parsed, dict) or not isinstance(root_node, yaml.MappingNode):
        raise OKFSerializationError(
            "Reused document YAML frontmatter must decode to a mapping"
        )

    targets = {"snapshot_id": snapshot_id, "content_fingerprint": content_fingerprint}
    replacements: List[Tuple[int, int, str]] = []
    seen_targets: Set[str] = set()

    for key_node, value_node in root_node.value:
        if not isinstance(key_node, yaml.ScalarNode):
            continue
        key_name = key_node.value
        if key_name not in targets:
            continue
        if key_name in seen_targets:
            raise OKFSerializationError(
                f"Duplicate top-level envelope key '{key_name}' in frontmatter"
            )
        seen_targets.add(key_name)

        if key_node.start_mark.column != 0 or key_node.style is not None:
            raise OKFSerializationError(
                f"Unsafe frontmatter key formatting for '{key_name}'"
            )
        if not isinstance(value_node, yaml.ScalarNode):
            raise OKFSerializationError(
                f"Frontmatter '{key_name}' must be an unaliased YAML scalar"
            )
        if value_node.tag != "tag:yaml.org,2002:str":
            raise OKFSerializationError(
                f"Frontmatter '{key_name}' must be a plain/quoted string scalar"
            )
        if value_node.style in ("|", ">"):
            raise OKFSerializationError(
                f"Frontmatter '{key_name}' cannot use a YAML block scalar"
            )

        start_i = key_node.start_mark.index
        end_i = value_node.end_mark.index
        key_span = yaml_text[start_i : key_node.end_mark.index]
        val_span = yaml_text[value_node.start_mark.index : end_i]
        if key_span != key_name or (
            value_node.style is None and val_span != value_node.value
        ) or (
            value_node.style in ("'", '"')
            and not (val_span.startswith(value_node.style) and val_span.endswith(value_node.style))
        ):
            raise OKFSerializationError(
                f"Frontmatter '{key_name}' contains unsafe YAML anchor, tag, or quoting"
            )
        raw_span = yaml_text[start_i:end_i]
        if "\n" in raw_span or "\r" in raw_span:
            raise OKFSerializationError(
                f"Frontmatter '{key_name}' spans multiple lines"
            )
        trailing = yaml_text[end_i:]
        if trailing and not trailing.startswith("\n"):
            raise OKFSerializationError(
                f"Frontmatter '{key_name}' has unexpected trailing text on envelope line"
            )

        formatted = _format_single_line_yaml_scalar(key_name, targets[key_name])
        replacements.append((start_i, end_i, formatted))

    if seen_targets != set(targets.keys()):
        missing = sorted(set(targets.keys()) - seen_targets)
        raise OKFSerializationError(
            f"Reused document frontmatter missing required top-level envelope keys: {missing}"
        )

    new_yaml_text = yaml_text
    for start_i, end_i, formatted in sorted(replacements, key=lambda item: item[0], reverse=True):
        new_yaml_text = f"{new_yaml_text[:start_i]}{formatted}{new_yaml_text[end_i:]}"

    try:
        rewritten_parsed = yaml.load(new_yaml_text, Loader=_UniqueKeySafeLoader)
    except OKFSerializationError:
        raise
    except yaml.YAMLError as exc:
        raise OKFSerializationError(
            f"Rewritten YAML frontmatter failed verification parse: {exc}"
        ) from exc

    if not isinstance(rewritten_parsed, dict):
        raise OKFSerializationError("Rewritten YAML frontmatter is not a mapping")
    if (
        rewritten_parsed.get("snapshot_id") != snapshot_id
        or rewritten_parsed.get("content_fingerprint") != content_fingerprint
    ):
        raise OKFSerializationError(
            "Rewritten YAML frontmatter failed envelope value verification"
        )
    orig_rest = {k: v for k, v in orig_parsed.items() if k not in targets}
    new_rest = {k: v for k, v in rewritten_parsed.items() if k not in targets}
    if new_rest != orig_rest:
        raise OKFSerializationError(
            "Rewritten YAML frontmatter unexpectedly altered non-envelope fields"
        )

    refreshed_bytes = f"---\n{new_yaml_text}{body_tail}".encode("utf-8")
    if b"\r" in refreshed_bytes:
        raise OKFSerializationError("Rewritten document contains CR bytes")
    return refreshed_bytes


def _plan_document_updates(
    new_plan_by_path: Mapping[str, Union[_DocPlanEntry, _BaseRenderInputs]],
    prev_manifest: Mapping[str, Any],
    *,
    new_snapshot_id: str,
) -> Tuple[List[str], List[str], List[str], List[str]]:
    """Classify added, updated, reused, and deleted doc_paths in deterministic sorted order."""
    prev_docs = {rec["doc_path"]: rec for rec in prev_manifest["documents"]}
    snapshot_id_changed = prev_manifest.get("snapshot_id") != new_snapshot_id

    added_paths: List[str] = []
    updated_paths: List[str] = []
    reused_paths: List[str] = []
    deleted_paths: List[str] = sorted(set(prev_docs) - set(new_plan_by_path))

    for doc_path in sorted(new_plan_by_path):
        new_entry = new_plan_by_path[doc_path]
        prev_rec = prev_docs.get(doc_path)
        if prev_rec is None:
            added_paths.append(doc_path)
            continue

        is_identical_doc = (
            prev_rec.get("doc_id") == new_entry.doc_id
            and prev_rec.get("doc_type") == new_entry.doc_type
            and tuple(prev_rec.get("entity_ids", ())) == tuple(new_entry.entity_ids)
            and prev_rec.get("primary_entity_content_hash")
            == new_entry.primary_entity_content_hash
            and prev_rec.get("aggregate_content_hash") == new_entry.aggregate_content_hash
            and prev_rec.get("render_input_hash") == new_entry.render_input_hash
        )
        # repository.md renders snapshot_id inside its Markdown body, so snapshot_id
        # transitions cannot be satisfied by YAML-only envelope refresh.
        requires_repo_body_rerender = (
            new_entry.doc_type == "repository" and snapshot_id_changed
        )
        if is_identical_doc and not requires_repo_body_rerender:
            reused_paths.append(doc_path)
        else:
            updated_paths.append(doc_path)

    return added_paths, updated_paths, reused_paths, deleted_paths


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
    expected_okf_version: str = OKF_VERSION,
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
    if manifest.get("okf_version") != expected_okf_version:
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
        if "render_input_hash" in rec and rec["render_input_hash"] is not None:
            rhval = rec["render_input_hash"]
            if not isinstance(rhval, str) or not _SHA256_64_RE.fullmatch(rhval):
                errors.append(
                    f"Manifest documents[{idx}] invalid 'render_input_hash': {rhval!r}"
                )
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


def _untrusted_export(fallback_reason: str) -> _ExistingExportVerification:
    """Construct an untrusted verification result with previous_snapshot_id strictly None."""
    return _ExistingExportVerification(
        trusted=False,
        compatible=False,
        is_noop=False,
        fallback_reason=fallback_reason,
        previous_snapshot_id=None,
        prev_manifest=None,
        verified_bytes_by_path={},
        verified_manifest_bytes=None,
    )


def _json_object_no_duplicates(pairs: Sequence[Tuple[str, Any]]) -> Dict[str, Any]:
    """Decode a JSON object while rejecting duplicate keys at every nesting level."""
    obj: Dict[str, Any] = {}
    for key, val in pairs:
        if key in obj:
            raise OKFSerializationError(f"Duplicate JSON object key detected: {key!r}")
        obj[key] = val
    return obj


def _validate_manifest_schema_for_incremental(
    manifest: Mapping[str, Any],
) -> Tuple[Optional[str], Set[str], Dict[str, Mapping[str, Any]]]:
    """Validate prior manifest schema and all doc_paths before touching document files."""
    if not _REQUIRED_MANIFEST_KEYS.issubset(manifest.keys()):
        return "corrupt_manifest", set(), {}
    for mkey in ("okf_version", "snapshot_id", "repo_id", "schema_version", "scanner_version"):
        if not isinstance(manifest.get(mkey), str) or not manifest[mkey]:
            return "corrupt_manifest", set(), {}
    commit_sha = manifest.get("commit_sha")
    if commit_sha is not None and not isinstance(commit_sha, str):
        return "corrupt_manifest", set(), {}
    content_fp = manifest.get("content_fingerprint")
    if not isinstance(content_fp, str) or not _SHA256_64_RE.fullmatch(content_fp):
        return "corrupt_manifest", set(), {}

    raw_docs = manifest.get("documents")
    raw_registry = manifest.get("entity_registry")
    if not isinstance(raw_docs, list) or not isinstance(raw_registry, dict):
        return "corrupt_manifest", set(), {}

    expected_doc_paths: Set[str] = set()
    seen_doc_ids: Set[str] = set()
    doc_records_by_path: Dict[str, Mapping[str, Any]] = {}
    repo_doc_count = 0

    for rec in raw_docs:
        if not isinstance(rec, dict) or not _REQUIRED_DOC_RECORD_KEYS.issubset(rec.keys()):
            return "corrupt_manifest", set(), {}
        doc_id = rec.get("doc_id")
        if not isinstance(doc_id, str) or not doc_id or doc_id in seen_doc_ids:
            return "corrupt_manifest", set(), {}
        doc_type = rec.get("doc_type")
        if not isinstance(doc_type, str) or doc_type not in _VALID_DOC_TYPES:
            return "corrupt_manifest", set(), {}
        for hkey in ("primary_entity_content_hash", "aggregate_content_hash", "document_sha256"):
            hval = rec.get(hkey)
            if not isinstance(hval, str) or not _SHA256_64_RE.fullmatch(hval):
                return "corrupt_manifest", set(), {}
        if "render_input_hash" in rec and rec["render_input_hash"] is not None:
            rhval = rec["render_input_hash"]
            if not isinstance(rhval, str) or not _SHA256_64_RE.fullmatch(rhval):
                return "corrupt_manifest", set(), {}
        rec_eids = rec.get("entity_ids")
        if not isinstance(rec_eids, list) or not rec_eids or not all(
            isinstance(eid, str) and eid for eid in rec_eids
        ):
            return "corrupt_manifest", set(), {}

        doc_path = rec.get("doc_path")
        try:
            doc_posix = _validate_previous_manifest_doc_path(doc_path)
        except OKFSerializationError:
            return "unsafe_or_corrupt_existing_tree", set(), {}
        if doc_path in expected_doc_paths:
            return "corrupt_manifest", set(), {}

        parts = doc_posix.parts
        if doc_type == "repository":
            if doc_path != "repository.md":
                return "corrupt_manifest", set(), {}
            repo_doc_count += 1
            if repo_doc_count > 1:
                return "corrupt_manifest", set(), {}
        else:
            expected_dir = _DOC_TYPE_DIR_MAP[doc_type]
            if len(parts) != 2 or parts[0] != expected_dir:
                return "corrupt_manifest", set(), {}

        seen_doc_ids.add(doc_id)
        expected_doc_paths.add(doc_path)
        doc_records_by_path[doc_path] = rec

    if repo_doc_count != 1:
        return "corrupt_manifest", set(), {}

    for eid, loc in raw_registry.items():
        if (
            not isinstance(eid, str)
            or not eid
            or not isinstance(loc, dict)
            or "doc_path" not in loc
            or "anchor" not in loc
            or not isinstance(loc["doc_path"], str)
            or (loc["anchor"] is not None and not isinstance(loc["anchor"], str))
        ):
            return "corrupt_manifest", set(), {}
        try:
            _validate_previous_manifest_doc_path(loc["doc_path"])
        except OKFSerializationError:
            return "unsafe_or_corrupt_existing_tree", set(), {}
        if loc["doc_path"] not in expected_doc_paths:
            return "corrupt_manifest", set(), {}

    return None, expected_doc_paths, doc_records_by_path


def _walk_and_verify_safe_tree(
    canonical_target: Path,
    expected_doc_paths: Set[str],
) -> Optional[str]:
    """Walk canonical_target via lstat without following symlinks and verify file layout."""
    walk_errors: List[OSError] = []
    disk_md_paths: Set[str] = set()

    for dirpath_str, dirnames, filenames in os.walk(
        canonical_target,
        topdown=True,
        followlinks=False,
        onerror=walk_errors.append,
    ):
        if walk_errors:
            return "unsafe_or_corrupt_existing_tree"
        dirpath = Path(dirpath_str)
        is_root = dirpath == canonical_target

        for dname in dirnames:
            if not is_root or dname not in _ALLOWED_OKF_DOC_DIRS:
                return "unsafe_or_corrupt_existing_tree"
            dpath = dirpath / dname
            try:
                dst = os.lstat(dpath)
            except OSError:
                return "unsafe_or_corrupt_existing_tree"
            if stat.S_ISLNK(dst.st_mode) or not stat.S_ISDIR(dst.st_mode):
                return "unsafe_or_corrupt_existing_tree"

        for fname in filenames:
            fpath = dirpath / fname
            try:
                fst = os.lstat(fpath)
            except OSError:
                return "unsafe_or_corrupt_existing_tree"
            if stat.S_ISLNK(fst.st_mode) or not stat.S_ISREG(fst.st_mode):
                return "unsafe_or_corrupt_existing_tree"
            rel_path = fpath.relative_to(canonical_target).as_posix()
            if rel_path == "okf_manifest.json":
                continue
            if fname.endswith(".md"):
                if rel_path not in expected_doc_paths:
                    return "corrupt_existing_export"
                disk_md_paths.add(rel_path)

    if walk_errors:
        return "unsafe_or_corrupt_existing_tree"

    for doc_path in sorted(expected_doc_paths):
        try:
            _verify_safe_existing_path(canonical_target, doc_path)
        except OKFSerializationError:
            leaf = canonical_target / doc_path
            try:
                os.lstat(leaf)
            except FileNotFoundError:
                return "corrupt_existing_export"
            except OSError:
                return "unsafe_or_corrupt_existing_tree"
            return "unsafe_or_corrupt_existing_tree"

    if disk_md_paths != expected_doc_paths:
        return "corrupt_existing_export"
    return None


def _verify_existing_export_for_incremental(
    canonical_target: Path,
    snapshot: RepositorySnapshot,
    *,
    validate: bool = True,
) -> _ExistingExportVerification:
    """Verify prior on-disk OKF export security, integrity, and compatibility before reuse."""
    try:
        root_stat = os.lstat(canonical_target)
    except FileNotFoundError:
        return _untrusted_export("missing_existing_export")
    except OSError:
        return _untrusted_export("unsafe_or_corrupt_existing_tree")
    if stat.S_ISLNK(root_stat.st_mode) or not stat.S_ISDIR(root_stat.st_mode):
        return _untrusted_export("unsafe_or_corrupt_existing_tree")

    manifest_path = canonical_target / "okf_manifest.json"
    try:
        manifest_stat = os.lstat(manifest_path)
    except FileNotFoundError:
        return _untrusted_export("missing_manifest")
    except OSError:
        return _untrusted_export("unsafe_or_corrupt_existing_tree")
    if stat.S_ISLNK(manifest_stat.st_mode) or not stat.S_ISREG(manifest_stat.st_mode):
        return _untrusted_export("unsafe_or_corrupt_existing_tree")

    try:
        manifest_bytes = manifest_path.read_bytes()
        prev_manifest = json.loads(
            manifest_bytes.decode("utf-8"),
            object_pairs_hook=_json_object_no_duplicates,
        )
    except (
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        OKFSerializationError,
        RecursionError,
    ):
        return _untrusted_export("corrupt_manifest")
    if not isinstance(prev_manifest, dict):
        return _untrusted_export("corrupt_manifest")

    schema_err, expected_doc_paths, doc_records_by_path = (
        _validate_manifest_schema_for_incremental(prev_manifest)
    )
    if schema_err is not None:
        return _untrusted_export(schema_err)

    tree_err = _walk_and_verify_safe_tree(canonical_target, expected_doc_paths)
    if tree_err is not None:
        return _untrusted_export(tree_err)

    verified_bytes_by_path: Dict[str, bytes] = {}
    for doc_path in sorted(expected_doc_paths):
        doc_file = canonical_target / doc_path
        try:
            raw_bytes = doc_file.read_bytes()
        except OSError:
            return _untrusted_export("corrupt_existing_export")
        if b"\r" in raw_bytes:
            return _untrusted_export("corrupt_existing_export")
        if _sha256_bytes(raw_bytes) != doc_records_by_path[doc_path]["document_sha256"]:
            return _untrusted_export("corrupt_existing_export")
        verified_bytes_by_path[doc_path] = raw_bytes

    if validate:
        bundle_report = _validate_rendered_bundle(
            manifest=prev_manifest,
            file_bytes_by_path=verified_bytes_by_path,
            snapshot=None,
            expected_okf_version=prev_manifest["okf_version"],
        )
        if not bundle_report.is_valid:
            return _untrusted_export("corrupt_existing_export")

    prev_snap_id = prev_manifest["snapshot_id"]
    envelope_compatible = (
        prev_manifest["okf_version"] == OKF_VERSION
        and prev_manifest["repo_id"] == snapshot.repository.id
        and prev_manifest["schema_version"] == snapshot.schema_version
        and prev_manifest["scanner_version"] == snapshot.scanner_version
        and prev_manifest["commit_sha"] == snapshot.commit_sha
    )
    if not envelope_compatible:
        return _ExistingExportVerification(
            trusted=True,
            compatible=False,
            is_noop=False,
            fallback_reason="snapshot_envelope_incompatible",
            previous_snapshot_id=prev_snap_id,
            prev_manifest=prev_manifest,
            verified_bytes_by_path=verified_bytes_by_path,
            verified_manifest_bytes=manifest_bytes,
        )

    if any(rec.get("render_input_hash") is None for rec in doc_records_by_path.values()):
        return _ExistingExportVerification(
            trusted=True,
            compatible=False,
            is_noop=False,
            fallback_reason="missing_render_input_hash",
            previous_snapshot_id=prev_snap_id,
            prev_manifest=prev_manifest,
            verified_bytes_by_path=verified_bytes_by_path,
            verified_manifest_bytes=manifest_bytes,
        )

    is_noop_candidate = (
        prev_snap_id == snapshot.id
        and prev_manifest["content_fingerprint"] == snapshot.content_fingerprint
    )
    noop_validation: Optional[OKFValidationReport] = None
    if is_noop_candidate and validate:
        noop_report = _validate_rendered_bundle(
            manifest=prev_manifest,
            file_bytes_by_path=verified_bytes_by_path,
            snapshot=snapshot,
            expected_okf_version=OKF_VERSION,
        )
        if not noop_report.is_valid:
            return _untrusted_export("corrupt_existing_export")
        noop_validation = noop_report

    return _ExistingExportVerification(
        trusted=True,
        compatible=True,
        is_noop=is_noop_candidate,
        fallback_reason=None,
        previous_snapshot_id=prev_snap_id,
        prev_manifest=prev_manifest,
        verified_bytes_by_path=verified_bytes_by_path,
        verified_manifest_bytes=manifest_bytes,
        validation_report=noop_validation,
    )


def _assemble_manifest_and_bundle(
    snapshot: RepositorySnapshot,
    *,
    reg: _RegistryState,
    doc_records: Sequence[KnowledgeDocumentRecord],
    rendered_files: Mapping[str, bytes],
) -> Tuple[Dict[str, Any], Dict[str, bytes]]:
    """Build deterministic okf_manifest.json and combined file bundle from rendered docs."""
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
                "render_input_hash": rec.render_input_hash,
                "document_sha256": rec.document_sha256,
            }
            for rec in doc_records
        ],
    }
    manifest_bytes = (
        json.dumps(manifest, indent=2, sort_keys=False, ensure_ascii=False) + "\n"
    ).encode("utf-8")
    all_files: Dict[str, bytes] = {**rendered_files, "okf_manifest.json": manifest_bytes}
    return manifest, all_files


def _stage_validate_and_promote_bundle(
    canonical_target: Path,
    artifact_prefix: str,
    *,
    snapshot: RepositorySnapshot,
    all_files: Mapping[str, bytes],
    validate: bool,
) -> Tuple[OKFValidationReport, Tuple[str, ...]]:
    """Stage bundle files, run full M2D.3 validation, and promote via atomic backup-swap."""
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

    staging_warnings: List[str] = []
    report: Optional[OKFValidationReport] = None
    try:
        for rel_path in sorted(all_files):
            if rel_path == "okf_manifest.json":
                continue
            dest = staging_dir / rel_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(all_files[rel_path])

        (staging_dir / "okf_manifest.json").write_bytes(all_files["okf_manifest.json"])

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
                staging_warnings.append(
                    f"OKF post-swap backup cleanup warning for '{backup_dir}': {cleanup_exc}"
                )
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)

    assert report is not None
    return report, tuple(staging_warnings)


class OKFSerializer:
    """Deterministic serializer transforming a validated RepositorySnapshot into OKF Markdown."""

    def _prepare_render_state(
        self,
        snapshot: RepositorySnapshot,
    ) -> Tuple[
        _RegistryState,
        Dict[str, str],
        Dict[str, List[KnowledgeEdge]],
        Dict[str, List[KnowledgeEdge]],
        Dict[str, List[SymbolEntity]],
        Dict[str, List[ImportResolution]],
    ]:
        """Build entity registry, content hashes, and indexed edges/symbols/resolutions."""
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

        return reg, entity_hashes, edges_by_source, edges_by_target, syms_by_mod, resolutions_by_mod

    def _build_all_render_inputs(
        self,
        snapshot: RepositorySnapshot,
        *,
        reg: _RegistryState,
        entity_hashes: Mapping[str, str],
        edges_by_source: Mapping[str, Sequence[KnowledgeEdge]],
        edges_by_target: Mapping[str, Sequence[KnowledgeEdge]],
        syms_by_mod: Mapping[str, Sequence[SymbolEntity]],
        resolutions_by_mod: Mapping[str, Sequence[ImportResolution]],
    ) -> Dict[str, _BaseRenderInputs]:
        """Build complete render-input descriptors for every document in sorted doc_path order."""
        all_inputs: List[_BaseRenderInputs] = [
            self._build_repository_render_inputs(
                snapshot,
                reg=reg,
                entity_hashes=entity_hashes,
                edges_by_source=edges_by_source,
            )
        ]
        for cfg in sorted(snapshot.configurations, key=lambda item: item.file_path):
            all_inputs.append(
                self._build_configuration_render_inputs(
                    snapshot,
                    cfg,
                    reg=reg,
                    entity_hashes=entity_hashes,
                    edges_by_source=edges_by_source,
                    edges_by_target=edges_by_target,
                )
            )
        for dep in sorted(snapshot.dependencies, key=lambda item: item.id):
            all_inputs.append(
                self._build_dependency_render_inputs(
                    snapshot,
                    dep,
                    reg=reg,
                    entity_hashes=entity_hashes,
                    edges_by_target=edges_by_target,
                )
            )
        for mod in sorted(snapshot.modules, key=lambda item: item.file_path):
            all_inputs.append(
                self._build_module_render_inputs(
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
        all_inputs.sort(key=lambda item: item.doc_path)
        return {item.doc_path: item for item in all_inputs}

    def _render_doc_from_inputs(
        self,
        inputs: _BaseRenderInputs,
        *,
        snapshot_id: str,
        content_fingerprint: str,
    ) -> Tuple[KnowledgeDocumentRecord, bytes]:
        """Render a single OKF document exclusively from its canonical render-input descriptor."""
        if isinstance(inputs, _RepositoryRenderInputs):
            return self._render_repository_doc_from_inputs(
                inputs,
                snapshot_id=snapshot_id,
                content_fingerprint=content_fingerprint,
            )
        if isinstance(inputs, _ConfigurationRenderInputs):
            return self._render_configuration_doc_from_inputs(
                inputs,
                snapshot_id=snapshot_id,
                content_fingerprint=content_fingerprint,
            )
        if isinstance(inputs, _DependencyRenderInputs):
            return self._render_dependency_doc_from_inputs(
                inputs,
                snapshot_id=snapshot_id,
                content_fingerprint=content_fingerprint,
            )
        if isinstance(inputs, _ModuleRenderInputs):
            return self._render_module_doc_from_inputs(
                inputs,
                snapshot_id=snapshot_id,
                content_fingerprint=content_fingerprint,
            )
        raise OKFSerializationError(f"Unsupported render-input descriptor: {type(inputs).__name__}")

    def _refresh_reused_document_or_fallback(
        self,
        inputs: _BaseRenderInputs,
        *,
        existing_bytes: bytes,
        snapshot_id: str,
        content_fingerprint: str,
        allow_fallback: bool = False,
    ) -> Tuple[KnowledgeDocumentRecord, bytes, bool]:
        """Refresh a reused document's YAML envelope or fall back to rendering it individually."""
        try:
            refreshed_bytes = _refresh_reused_document_envelope(
                existing_bytes,
                snapshot_id=snapshot_id,
                content_fingerprint=content_fingerprint,
            )
        except OKFSerializationError:
            # Per-document fallback is always permitted even when allow_fallback=False,
            # which governs full-export fallback only.
            _ = allow_fallback
            rec, rendered_bytes = self._render_doc_from_inputs(
                inputs,
                snapshot_id=snapshot_id,
                content_fingerprint=content_fingerprint,
            )
            return rec, rendered_bytes, True

        record = KnowledgeDocumentRecord(
            doc_id=inputs.doc_id,
            doc_path=inputs.doc_path,
            doc_type=inputs.doc_type,
            entity_ids=inputs.entity_ids,
            primary_entity_content_hash=inputs.primary_entity_content_hash,
            aggregate_content_hash=inputs.aggregate_content_hash,
            document_sha256=_sha256_bytes(refreshed_bytes),
            render_input_hash=inputs.render_input_hash,
        )
        return record, refreshed_bytes, False

    def render(
        self,
        snapshot: RepositorySnapshot,
        *,
        validate: bool = True,
    ) -> OKFExportResult:
        """Render and validate all OKF documents and okf_manifest.json in memory."""
        if validate:
            validate_repository_snapshot(snapshot, raise_on_error=True)

        reg, entity_hashes, edges_by_source, edges_by_target, syms_by_mod, resolutions_by_mod = (
            self._prepare_render_state(snapshot)
        )
        inputs_by_path = self._build_all_render_inputs(
            snapshot,
            reg=reg,
            entity_hashes=entity_hashes,
            edges_by_source=edges_by_source,
            edges_by_target=edges_by_target,
            syms_by_mod=syms_by_mod,
            resolutions_by_mod=resolutions_by_mod,
        )
        rendered_docs = [
            self._render_doc_from_inputs(
                doc_inputs,
                snapshot_id=snapshot.id,
                content_fingerprint=snapshot.content_fingerprint,
            )
            for doc_inputs in inputs_by_path.values()
        ]
        doc_records = tuple(rec for rec, _ in rendered_docs)
        rendered_files: Dict[str, bytes] = {rec.doc_path: payload for rec, payload in rendered_docs}

        manifest, all_files = _assemble_manifest_and_bundle(
            snapshot,
            reg=reg,
            doc_records=doc_records,
            rendered_files=rendered_files,
        )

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

    def _serialize_incremental_under_lock(
        self,
        snapshot: RepositorySnapshot,
        canonical_target: Path,
        artifact_prefix: str,
        *,
        validate: bool,
        allow_fallback: bool,
        warnings: List[str],
    ) -> Tuple[
        Tuple[KnowledgeDocumentRecord, ...],
        Dict[str, EntityTarget],
        Dict[str, bytes],
        Dict[str, Any],
        OKFValidationReport,
        OKFIncrementalReport,
    ]:
        """Execute incremental verification, planning, rendering/refresh, and M2D.3 promotion."""
        _recover_and_prepare_output_dir(canonical_target, artifact_prefix)
        ver = _verify_existing_export_for_incremental(
            canonical_target, snapshot, validate=validate
        )

        # Branch A: untrusted prior export or incompatible snapshot envelope
        if not ver.trusted or not ver.compatible:
            if not allow_fallback:
                raise OKFSerializationError(
                    f"Incremental OKF export aborted with allow_fallback=False: {ver.fallback_reason}"
                )

            full_result = self.render(snapshot, validate=False)
            new_paths = {rec.doc_path for rec in full_result.documents}
            if not ver.trusted or ver.prev_manifest is None:
                added_paths = tuple(sorted(new_paths))
                updated_paths: Tuple[str, ...] = ()
                deleted_paths: Tuple[str, ...] = ()
                prev_snap_id: Optional[str] = None
            else:
                prev_paths = {rec["doc_path"] for rec in ver.prev_manifest["documents"]}
                added_paths = tuple(sorted(new_paths - prev_paths))
                updated_paths = tuple(sorted(new_paths & prev_paths))
                deleted_paths = tuple(sorted(prev_paths - new_paths))
                prev_snap_id = ver.previous_snapshot_id

            doc_records = full_result.documents
            entity_registry = dict(full_result.entity_registry)
            all_files = dict(full_result.rendered_files)
            manifest = dict(full_result.manifest)
            validation_report, staging_warnings = _stage_validate_and_promote_bundle(
                canonical_target,
                artifact_prefix,
                snapshot=snapshot,
                all_files=all_files,
                validate=validate,
            )
            warnings.extend(staging_warnings)
            inc_report = OKFIncrementalReport(
                mode_requested="incremental",
                mode_executed="full",
                fallback_reason=ver.fallback_reason,
                added_doc_paths=added_paths,
                updated_doc_paths=updated_paths,
                reused_doc_paths=(),
                deleted_doc_paths=deleted_paths,
                previous_snapshot_id=prev_snap_id,
                target_snapshot_id=snapshot.id,
            )
            return doc_records, entity_registry, all_files, manifest, validation_report, inc_report

        assert ver.prev_manifest is not None

        # Branch B: verified no-op (zero staging writes or directory swaps)
        if ver.is_noop:
            assert ver.verified_manifest_bytes is not None
            doc_records = tuple(
                KnowledgeDocumentRecord(
                    doc_id=rec["doc_id"],
                    doc_path=rec["doc_path"],
                    doc_type=rec["doc_type"],
                    entity_ids=tuple(rec["entity_ids"]),
                    primary_entity_content_hash=rec["primary_entity_content_hash"],
                    aggregate_content_hash=rec["aggregate_content_hash"],
                    document_sha256=rec["document_sha256"],
                    render_input_hash=rec.get("render_input_hash"),
                )
                for rec in sorted(
                    ver.prev_manifest["documents"], key=lambda item: item["doc_path"]
                )
            )
            entity_registry = {
                eid: EntityTarget(doc_path=loc["doc_path"], anchor=loc["anchor"])
                for eid, loc in sorted(ver.prev_manifest["entity_registry"].items())
            }
            all_files = {
                **ver.verified_bytes_by_path,
                "okf_manifest.json": ver.verified_manifest_bytes,
            }
            manifest = dict(ver.prev_manifest)
            if validate:
                assert ver.validation_report is not None
                validation_report = ver.validation_report
            else:
                validation_report = OKFValidationReport(
                    is_valid=False,
                    errors=(),
                    checked_documents=0,
                    checked_links=0,
                    status="skipped",
                )
            inc_report = OKFIncrementalReport(
                mode_requested="incremental",
                mode_executed="no_op",
                fallback_reason=None,
                added_doc_paths=(),
                updated_doc_paths=(),
                reused_doc_paths=tuple(sorted(rec.doc_path for rec in doc_records)),
                deleted_doc_paths=(),
                previous_snapshot_id=ver.previous_snapshot_id,
                target_snapshot_id=snapshot.id,
            )
            return doc_records, entity_registry, all_files, manifest, validation_report, inc_report

        # Branch C: selective render + envelope refresh + M2D.3 atomic backup-swap
        reg, entity_hashes, edges_by_source, edges_by_target, syms_by_mod, resolutions_by_mod = (
            self._prepare_render_state(snapshot)
        )
        inputs_by_path = self._build_all_render_inputs(
            snapshot,
            reg=reg,
            entity_hashes=entity_hashes,
            edges_by_source=edges_by_source,
            edges_by_target=edges_by_target,
            syms_by_mod=syms_by_mod,
            resolutions_by_mod=resolutions_by_mod,
        )
        added_paths, updated_paths, reused_paths, deleted_paths = _plan_document_updates(
            inputs_by_path,
            ver.prev_manifest,
            new_snapshot_id=snapshot.id,
        )

        records_by_path: Dict[str, KnowledgeDocumentRecord] = {}
        rendered_files: Dict[str, bytes] = {}
        for doc_path in (*added_paths, *updated_paths):
            rec, payload = self._render_doc_from_inputs(
                inputs_by_path[doc_path],
                snapshot_id=snapshot.id,
                content_fingerprint=snapshot.content_fingerprint,
            )
            records_by_path[doc_path] = rec
            rendered_files[doc_path] = payload

        actual_updated = list(updated_paths)
        actual_reused: List[str] = []
        for doc_path in reused_paths:
            rec, payload, fell_back = self._refresh_reused_document_or_fallback(
                inputs_by_path[doc_path],
                existing_bytes=ver.verified_bytes_by_path[doc_path],
                snapshot_id=snapshot.id,
                content_fingerprint=snapshot.content_fingerprint,
                allow_fallback=allow_fallback,
            )
            records_by_path[doc_path] = rec
            rendered_files[doc_path] = payload
            if fell_back:
                actual_updated.append(doc_path)
            else:
                actual_reused.append(doc_path)

        actual_updated.sort()
        actual_reused.sort()
        doc_records = tuple(records_by_path[p] for p in sorted(inputs_by_path))
        entity_registry = dict(reg.entity_registry)
        manifest, all_files = _assemble_manifest_and_bundle(
            snapshot,
            reg=reg,
            doc_records=doc_records,
            rendered_files=rendered_files,
        )
        validation_report, staging_warnings = _stage_validate_and_promote_bundle(
            canonical_target,
            artifact_prefix,
            snapshot=snapshot,
            all_files=all_files,
            validate=validate,
        )
        warnings.extend(staging_warnings)
        inc_report = OKFIncrementalReport(
            mode_requested="incremental",
            mode_executed="incremental",
            fallback_reason=None,
            added_doc_paths=tuple(added_paths),
            updated_doc_paths=tuple(actual_updated),
            reused_doc_paths=tuple(actual_reused),
            deleted_doc_paths=tuple(deleted_paths),
            previous_snapshot_id=ver.previous_snapshot_id,
            target_snapshot_id=snapshot.id,
        )
        return doc_records, entity_registry, all_files, manifest, validation_report, inc_report

    def serialize(
        self,
        snapshot: RepositorySnapshot,
        output_dir: Union[str, Path],
        *,
        validate: bool = True,
        lock_timeout_seconds: float = 5.0,
        incremental: bool = False,
        allow_fallback: bool = True,
    ) -> OKFExportResult:
        """Render, validate, and export OKF Markdown documents + okf_manifest.json to output_dir.

        Ownership, synchronization, and replacement semantics (M2D.3 / M2E):
        - ``output_dir`` is exclusively owned by the OKF exporter. Any non-no-op export replaces
          the entire previous contents of ``output_dir`` (including non-Markdown files) via the
          two-rename backup-swap, while strictly preserving unrelated siblings in
          ``output_dir.parent``. A verified ``no_op`` incremental export leaves disk untouched.
        - ``output_dir`` is validated (rejecting symlinks including broken symlinks, regular files,
          and filesystem roots) and canonically resolved before lock acquisition or crash recovery.
        - Passing ``incremental=False`` with ``allow_fallback=False`` raises ``ValueError``.
        - Result construction is deferred until after the export lock context exits so both
          Step C backup-cleanup warnings and lock-cleanup warnings populate ``warnings``.
        """
        if not incremental and not allow_fallback:
            raise ValueError("allow_fallback=False is only valid when incremental=True")
        timeout_seconds = _validate_lock_timeout(lock_timeout_seconds)

        warnings: List[str] = []

        if not incremental:
            full_result = self.render(snapshot, validate=validate)
            canonical_target = _validate_and_resolve_output_dir(output_dir)
            artifact_prefix = _artifact_prefix_for_target(canonical_target)

            with _acquire_export_lock(
                canonical_target,
                artifact_prefix,
                lock_timeout_seconds=timeout_seconds,
                warnings=warnings,
            ):
                _recover_and_prepare_output_dir(canonical_target, artifact_prefix)
                validation_report, staging_warnings = _stage_validate_and_promote_bundle(
                    canonical_target,
                    artifact_prefix,
                    snapshot=snapshot,
                    all_files=full_result.rendered_files,
                    validate=validate,
                )
                warnings.extend(staging_warnings)

            return OKFExportResult(
                snapshot_id=full_result.snapshot_id,
                output_dir=canonical_target,
                manifest_path=canonical_target / "okf_manifest.json",
                documents=full_result.documents,
                entity_registry=full_result.entity_registry,
                rendered_files=full_result.rendered_files,
                manifest=full_result.manifest,
                validation=validation_report,
                warnings=tuple(warnings),
                incremental_report=None,
            )

        if validate:
            validate_repository_snapshot(snapshot, raise_on_error=True)

        canonical_target = _validate_and_resolve_output_dir(output_dir)
        artifact_prefix = _artifact_prefix_for_target(canonical_target)

        with _acquire_export_lock(
            canonical_target,
            artifact_prefix,
            lock_timeout_seconds=timeout_seconds,
            warnings=warnings,
        ):
            (
                doc_records,
                entity_registry,
                all_files,
                manifest,
                validation_report,
                inc_report,
            ) = self._serialize_incremental_under_lock(
                snapshot,
                canonical_target,
                artifact_prefix,
                validate=validate,
                allow_fallback=allow_fallback,
                warnings=warnings,
            )

        return OKFExportResult(
            snapshot_id=snapshot.id,
            output_dir=canonical_target,
            manifest_path=canonical_target / "okf_manifest.json",
            documents=doc_records,
            entity_registry=entity_registry,
            rendered_files=all_files,
            manifest=manifest,
            validation=validation_report,
            warnings=tuple(warnings),
            incremental_report=inc_report,
        )

    def serialize_incremental(
        self,
        snapshot: RepositorySnapshot,
        output_dir: Union[str, Path],
        *,
        validate: bool = True,
        lock_timeout_seconds: float = 5.0,
        allow_fallback: bool = True,
    ) -> OKFExportResult:
        """Convenience wrapper for incremental OKF export (``incremental=True``)."""
        return self.serialize(
            snapshot,
            output_dir,
            validate=validate,
            lock_timeout_seconds=lock_timeout_seconds,
            incremental=True,
            allow_fallback=allow_fallback,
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

    def _build_repository_render_inputs(
        self,
        snapshot: RepositorySnapshot,
        *,
        reg: _RegistryState,
        entity_hashes: Mapping[str, str],
        edges_by_source: Mapping[str, Sequence[KnowledgeEdge]],
    ) -> _RepositoryRenderInputs:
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
        sorted_entity_hashes = tuple(
            (eid, doc_entity_hashes[eid]) for eid in sorted(doc_entity_hashes)
        )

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
        sorted_contains = sorted(contains_edges, key=lambda item: item.id)
        sorted_uses_fw = sorted(uses_fw_edges, key=lambda item: item.id)
        doc_edges = sorted([*contains_edges, *uses_fw_edges], key=lambda item: item.id)

        fp_by_path = {fp.file_path: fp for fp in snapshot.file_fingerprints}
        sorted_files = sorted(snapshot.file_inventory, key=lambda item: item.path)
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
            for df in sorted_files
        ]

        aggregate_hash = _canonical_sha256(
            {
                "doc_type": "repository",
                "primary_entity_id": repo.id,
                "entity_hashes": [[eid, chash] for eid, chash in sorted_entity_hashes],
                "import_resolutions": [],
                "relationships": [_edge_projection(e) for e in doc_edges],
                "file_inventory": inventory_rows,
            }
        )

        doc_id = f"doc:{repo.id}:{doc_path}"
        canonical_payload: Dict[str, Any] = {
            "okf_version": OKF_VERSION,
            "doc_id": doc_id,
            "doc_path": doc_path,
            "doc_type": "repository",
            "repo_id": repo.id,
            "commit_sha": snapshot.commit_sha,
            "schema_version": snapshot.schema_version,
            "scanner_version": snapshot.scanner_version,
            "entity_id": repo.id,
            "entity_ids": list(entity_ids),
            "entity_content_hashes": [
                [eid, chash] for eid, chash in sorted_entity_hashes
            ],
            "aggregate_content_hash": aggregate_hash,
            "primary_entity": {
                "id": repo.id,
                "entity_type": "Repository",
                "name": repo.name,
                "root_path": repo.root_path,
                "remote_url": repo.remote_url,
                "default_branch": repo.default_branch,
                "language_stats": [
                    [s.language, s.file_count, s.total_bytes]
                    for s in repo.language_stats
                ],
                "content_hash": doc_entity_hashes[repo.id],
                "provenance": _provenance_dict(repo.provenance),
            },
            "directories": [
                {
                    "id": d.id,
                    "path": d.path,
                    "content_hash": doc_entity_hashes[d.id],
                    "anchor": reg.entity_registry[d.id].anchor,
                    "provenance": _provenance_dict(d.provenance),
                }
                for d in sorted_dirs
            ],
            "frameworks": [
                {
                    "id": fw.id,
                    "name": fw.name,
                    "category": fw.category,
                    "content_hash": doc_entity_hashes[fw.id],
                    "anchor": reg.entity_registry[fw.id].anchor,
                    "provenance": _provenance_dict(fw.provenance),
                    "supporting_fact_refs": [
                        _target_ref_proj(reg, fid, context=f"Framework {fw.id}")
                        for fid in fw.provenance.supporting_fact_ids
                    ],
                }
                for fw in sorted_fws
            ],
            "relationships": {
                "contains": [
                    {
                        "edge": _edge_render_proj(e, reg=reg, direction="outgoing"),
                        "source_ref": _target_ref_proj(
                            reg, e.source_id, context=f"CONTAINS '{e.id}' source"
                        ),
                        "target_ref": _target_ref_proj(
                            reg, e.target_id, context=f"CONTAINS '{e.id}' target"
                        ),
                    }
                    for e in sorted_contains
                ],
                "uses_framework": [
                    _edge_render_proj(e, reg=reg, direction="outgoing")
                    for e in sorted_uses_fw
                ],
            },
            "file_inventory": [
                [
                    df.path,
                    reg.file_inventory_anchors[df.path],
                    df.size_bytes,
                    df.extension,
                    df.language,
                    df.is_binary,
                    df.is_test_file,
                    df.skipped_reason,
                    fp_by_path[df.path].content_status,
                    fp_by_path[df.path].file_sha256,
                ]
                for df in sorted_files
            ],
        }
        return _RepositoryRenderInputs(
            doc_id=doc_id,
            doc_path=doc_path,
            doc_type="repository",
            entity_id=repo.id,
            entity_ids=tuple(entity_ids),
            entity_content_hashes=sorted_entity_hashes,
            aggregate_content_hash=aggregate_hash,
            canonical_payload=canonical_payload,
            render_input_hash=_canonical_sha256(canonical_payload),
        )

    def _render_repository_doc_from_inputs(
        self,
        inputs: _RepositoryRenderInputs,
        *,
        snapshot_id: str,
        content_fingerprint: str,
    ) -> Tuple[KnowledgeDocumentRecord, bytes]:
        p = inputs.canonical_payload
        doc_path = inputs.doc_path
        pe = p["primary_entity"]
        dirs_in = p["directories"]
        fws_in = p["frameworks"]
        rels_in = p["relationships"]
        contains_items = rels_in["contains"]
        uses_fw_items = rels_in["uses_framework"]
        inventory_items = p["file_inventory"]

        embedded_entities: List[Dict[str, Any]] = []
        for d in dirs_in:
            embedded_entities.append(
                {
                    "id": d["id"],
                    "entity_type": "Directory",
                    "path": d["path"],
                    "content_hash": d["content_hash"],
                    "anchor": d["anchor"],
                    "provenance": dict(d["provenance"]),
                }
            )
        for fw in fws_in:
            embedded_entities.append(
                {
                    "id": fw["id"],
                    "entity_type": "Framework",
                    "name": fw["name"],
                    "category": fw["category"],
                    "content_hash": fw["content_hash"],
                    "anchor": fw["anchor"],
                    "provenance": dict(fw["provenance"]),
                }
            )

        frontmatter: Dict[str, Any] = {
            **_base_envelope_from_payload(
                p,
                snapshot_id=snapshot_id,
                content_fingerprint=content_fingerprint,
            ),
            "name": pe["name"],
            "root_path": pe["root_path"],
            "remote_url": pe["remote_url"],
            "default_branch": pe["default_branch"],
            "language_stats": [
                {"language": ls[0], "file_count": ls[1], "total_bytes": ls[2]}
                for ls in pe["language_stats"]
            ],
            "primary_entity": {
                "id": pe["id"],
                "entity_type": "Repository",
                "content_hash": pe["content_hash"],
                "provenance": dict(pe["provenance"]),
            },
            "embedded_entities": embedded_entities,
            "relationships": {
                "contains": [
                    _edge_entry_from_proj(item["edge"], source_doc_path=doc_path)
                    for item in contains_items
                ],
                "uses_framework": [
                    _edge_entry_from_proj(item, source_doc_path=doc_path)
                    for item in uses_fw_items
                ],
            },
        }

        pe_prov = pe["provenance"]
        lines: List[str] = [
            f"# Repository: `{pe['name']}`",
            "",
            f"- **ID**: `{pe['id']}`",
            f"- **Snapshot ID**: `{snapshot_id}`",
            f"- **Commit SHA**: `{p['commit_sha'] or 'none'}`",
            f"- **Remote URL**: `{pe['remote_url'] or 'none'}`",
            f"- **Default Branch**: `{pe['default_branch'] or 'none'}`",
            f"- **Primary Provenance**: `{pe_prov['category']}` via `{pe_prov['extraction_method']}`",
            "",
            "## Language Statistics",
            "",
        ]
        if pe["language_stats"]:
            lines.extend(["| Language | Files | Bytes |", "|---|---:|---:|"])
            for lang, file_count, total_bytes in pe["language_stats"]:
                lines.append(f"| `{lang}` | {file_count} | {total_bytes} |")
        else:
            lines.append("_No language statistics recorded._")

        lines.extend(["", "## Directories & Contained Items (`CONTAINS`)", ""])
        if dirs_in:
            for d in dirs_in:
                anchor_id = (d["anchor"] or "").lstrip("#")
                d_prov = d["provenance"]
                lines.append(f'<a id="{anchor_id}"></a>')
                lines.append(f"### Directory `{d['path']}/`")
                lines.append("")
                lines.append(
                    f"- **ID**: `{d['id']}` (`{d_prov['category']}`, `{d_prov['extraction_method']}`)"
                )
                lines.append("")
        else:
            lines.append("_No non-root subdirectories discovered._")
            lines.append("")

        lines.extend(["| Container | Relation | Target | Edge ID | Provenance |", "|---|---|---|---|---|"])
        if contains_items:
            for item in contains_items:
                edge_p = item["edge"]
                src_link = _link_from_target_ref(doc_path, item["source_ref"])
                tgt_link = _link_from_target_ref(doc_path, item["target_ref"])
                lines.append(
                    f"| [`{_md_escape_label(edge_p['source_id'])}`]({src_link}) | `CONTAINS` | "
                    f"[`{_md_escape_label(edge_p['target_id'])}`]({tgt_link}) | `{edge_p['edge_id']}` | `{edge_p['provenance']['category']}` |"
                )
        else:
            lines.append("| — | `CONTAINS` | — | _None_ | — |")

        lines.extend(["", "## Detected Frameworks (`USES_FRAMEWORK`)", ""])
        if fws_in:
            for fw in fws_in:
                fw_anchor_id = (fw["anchor"] or "").lstrip("#")
                fw_prov = fw["provenance"]
                lines.append(f'<a id="{fw_anchor_id}"></a>')
                lines.append(f"### Framework: `{fw['name']}` (`{fw['category']}`)")
                lines.append("")
                lines.append(
                    f"- **ID**: `{fw['id']}` | **Provenance**: `{fw_prov['category']}` "
                    f"(confidence=`{fw_prov['confidence']}`, rule=`{fw_prov['rule']}`)"
                )
                fact_links = ", ".join(
                    f"[`{_md_escape_label(ref[0])}`]({_link_from_target_ref(doc_path, ref)})"
                    for ref in fw["supporting_fact_refs"]
                )
                lines.append(f"- **Supporting Facts**: {fact_links}")
                lines.append("")
        else:
            lines.append("_No frameworks detected._")

        lines.extend(["", '<a id="file-inventory"></a>', "## File Inventory & Fingerprints", ""])
        if inventory_items:
            lines.extend(
                [
                    "| Path | Size | Extension | Language | Status | Skipped Reason | SHA-256 |",
                    "|---|---:|---|---|---|---|---|",
                ]
            )
            for (
                path,
                row_anchor,
                size_bytes,
                extension,
                language,
                _is_binary,
                _is_test_file,
                skipped_reason,
                content_status,
                file_sha256,
            ) in inventory_items:
                row_anchor_id = row_anchor.lstrip("#")
                lines.append(
                    f'| <a id="{row_anchor_id}"></a>`{path}` | {size_bytes} | '
                    f"`{extension or '-'}` | `{language or '-'}` | `{content_status}` | "
                    f"`{skipped_reason or '-'}` | `{file_sha256 or '-'}` |"
                )
        else:
            lines.append("_Repository contains no discovered files._")

        payload = _render_yaml_document(frontmatter, lines)
        record = KnowledgeDocumentRecord(
            doc_id=inputs.doc_id,
            doc_path=doc_path,
            doc_type=inputs.doc_type,
            entity_ids=inputs.entity_ids,
            primary_entity_content_hash=pe["content_hash"],
            aggregate_content_hash=inputs.aggregate_content_hash,
            document_sha256=_sha256_bytes(payload),
            render_input_hash=inputs.render_input_hash,
        )
        return record, payload

    def _render_repository_doc(
        self,
        snapshot: RepositorySnapshot,
        *,
        reg: _RegistryState,
        entity_hashes: Mapping[str, str],
        edges_by_source: Mapping[str, Sequence[KnowledgeEdge]],
    ) -> Tuple[KnowledgeDocumentRecord, bytes]:
        inputs = self._build_repository_render_inputs(
            snapshot,
            reg=reg,
            entity_hashes=entity_hashes,
            edges_by_source=edges_by_source,
        )
        return self._render_repository_doc_from_inputs(
            inputs,
            snapshot_id=snapshot.id,
            content_fingerprint=snapshot.content_fingerprint,
        )

    def _build_configuration_render_inputs(
        self,
        snapshot: RepositorySnapshot,
        cfg: ConfigurationEntity,
        *,
        reg: _RegistryState,
        entity_hashes: Mapping[str, str],
        edges_by_source: Mapping[str, Sequence[KnowledgeEdge]],
        edges_by_target: Mapping[str, Sequence[KnowledgeEdge]],
    ) -> _ConfigurationRenderInputs:
        doc_path = reg.cfg_doc_by_id[cfg.id]
        doc_entity_hashes = {cfg.id: entity_hashes[cfg.id]}
        sorted_entity_hashes = ((cfg.id, doc_entity_hashes[cfg.id]),)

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

        doc_id = f"doc:{snapshot.repository.id}:{doc_path}"
        canonical_payload: Dict[str, Any] = {
            "okf_version": OKF_VERSION,
            "doc_id": doc_id,
            "doc_path": doc_path,
            "doc_type": "configuration",
            "repo_id": snapshot.repository.id,
            "commit_sha": snapshot.commit_sha,
            "schema_version": snapshot.schema_version,
            "scanner_version": snapshot.scanner_version,
            "entity_id": cfg.id,
            "entity_ids": [cfg.id],
            "entity_content_hashes": [[cfg.id, doc_entity_hashes[cfg.id]]],
            "aggregate_content_hash": aggregate_hash,
            "primary_entity": {
                "id": cfg.id,
                "entity_type": "Configuration",
                "file_path": cfg.file_path,
                "file_type": cfg.file_type,
                "project_name": cfg.project_name,
                "project_version": cfg.project_version,
                "requires_python": cfg.requires_python,
                "metadata": _json_safe(cfg.metadata),
                "content_hash": doc_entity_hashes[cfg.id],
                "provenance": _provenance_dict(cfg.provenance),
            },
            "relationships": {
                "contained_by": (
                    _edge_render_proj(contained_by[0], reg=reg, direction="incoming")
                    if contained_by
                    else None
                ),
                "declares": [
                    _edge_render_proj(e, reg=reg, direction="outgoing")
                    for e in declares_edges
                ],
            },
        }
        return _ConfigurationRenderInputs(
            doc_id=doc_id,
            doc_path=doc_path,
            doc_type="configuration",
            entity_id=cfg.id,
            entity_ids=(cfg.id,),
            entity_content_hashes=sorted_entity_hashes,
            aggregate_content_hash=aggregate_hash,
            canonical_payload=canonical_payload,
            render_input_hash=_canonical_sha256(canonical_payload),
        )

    def _render_configuration_doc_from_inputs(
        self,
        inputs: _ConfigurationRenderInputs,
        *,
        snapshot_id: str,
        content_fingerprint: str,
    ) -> Tuple[KnowledgeDocumentRecord, bytes]:
        p = inputs.canonical_payload
        doc_path = inputs.doc_path
        pe = p["primary_entity"]
        rels_in = p["relationships"]
        contained_by_item = rels_in["contained_by"]
        declares_items = rels_in["declares"]

        rels: Dict[str, Any] = {
            "declares": [
                _edge_entry_from_proj(item, source_doc_path=doc_path)
                for item in declares_items
            ]
        }
        if contained_by_item is not None:
            rels["contained_by"] = _edge_entry_from_proj(
                contained_by_item, source_doc_path=doc_path
            )

        frontmatter: Dict[str, Any] = {
            **_base_envelope_from_payload(
                p,
                snapshot_id=snapshot_id,
                content_fingerprint=content_fingerprint,
            ),
            "file_path": pe["file_path"],
            "file_type": pe["file_type"],
            "project_name": pe["project_name"],
            "project_version": pe["project_version"],
            "requires_python": pe["requires_python"],
            "metadata": pe["metadata"],
            "primary_entity": {
                "id": pe["id"],
                "entity_type": "Configuration",
                "content_hash": pe["content_hash"],
                "provenance": dict(pe["provenance"]),
            },
            "relationships": rels,
        }

        pe_prov = pe["provenance"]
        lines: List[str] = [
            f"# Configuration: `{pe['file_path']}`",
            "",
            f"- **ID**: `{pe['id']}`",
            f"- **File Type**: `{pe['file_type']}`",
            f"- **Project Name**: `{pe['project_name'] or '-'}`",
            f"- **Project Version**: `{pe['project_version'] or '-'}`",
            f"- **Requires Python**: `{pe['requires_python'] or '-'}`",
            f"- **Provenance**: `{pe_prov['category']}` via `{pe_prov['extraction_method']}`",
        ]
        if contained_by_item is not None:
            cb_link = _link_from_target_ref(doc_path, contained_by_item["counterpart_ref"])
            lines.append(
                f"- **Contained By**: [`{_md_escape_label(contained_by_item['source_id'])}`]({cb_link}) (`{contained_by_item['edge_id']}`)"
            )

        lines.extend(["", "## Declared Dependencies (`DECLARES`)", ""])
        if declares_items:
            for item in declares_items:
                dep_link = _link_from_target_ref(doc_path, item["counterpart_ref"])
                decls = ", ".join(
                    f"`{d['group']}:{d['specifier'] or '*'}`"
                    for d in item["metadata"].get("declarations", [])
                )
                lines.append(
                    f"- [`{_md_escape_label(item['target_id'])}`]({dep_link}) (`{item['edge_id']}`, `{item['provenance']['category']}`): {decls}"
                )
        else:
            lines.append("_No dependencies declared by this manifest._")

        payload = _render_yaml_document(frontmatter, lines)
        record = KnowledgeDocumentRecord(
            doc_id=inputs.doc_id,
            doc_path=doc_path,
            doc_type=inputs.doc_type,
            entity_ids=inputs.entity_ids,
            primary_entity_content_hash=pe["content_hash"],
            aggregate_content_hash=inputs.aggregate_content_hash,
            document_sha256=_sha256_bytes(payload),
            render_input_hash=inputs.render_input_hash,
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
        inputs = self._build_configuration_render_inputs(
            snapshot,
            cfg,
            reg=reg,
            entity_hashes=entity_hashes,
            edges_by_source=edges_by_source,
            edges_by_target=edges_by_target,
        )
        return self._render_configuration_doc_from_inputs(
            inputs,
            snapshot_id=snapshot.id,
            content_fingerprint=snapshot.content_fingerprint,
        )

    def _build_dependency_render_inputs(
        self,
        snapshot: RepositorySnapshot,
        dep: DependencyEntity,
        *,
        reg: _RegistryState,
        entity_hashes: Mapping[str, str],
        edges_by_target: Mapping[str, Sequence[KnowledgeEdge]],
    ) -> _DependencyRenderInputs:
        doc_path = reg.dep_doc_by_id[dep.id]
        doc_entity_hashes = {dep.id: entity_hashes[dep.id]}
        sorted_entity_hashes = ((dep.id, doc_entity_hashes[dep.id]),)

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

        doc_id = f"doc:{snapshot.repository.id}:{doc_path}"
        canonical_payload: Dict[str, Any] = {
            "okf_version": OKF_VERSION,
            "doc_id": doc_id,
            "doc_path": doc_path,
            "doc_type": "dependency",
            "repo_id": snapshot.repository.id,
            "commit_sha": snapshot.commit_sha,
            "schema_version": snapshot.schema_version,
            "scanner_version": snapshot.scanner_version,
            "entity_id": dep.id,
            "entity_ids": [dep.id],
            "entity_content_hashes": [[dep.id, doc_entity_hashes[dep.id]]],
            "aggregate_content_hash": aggregate_hash,
            "primary_entity": {
                "id": dep.id,
                "entity_type": "Dependency",
                "normalized_name": dep.normalized_name,
                "ecosystem": dep.ecosystem,
                "known_import_roots": list(dep.known_import_roots),
                "specifiers": [s.model_dump(mode="json") for s in dep.specifiers],
                "content_hash": doc_entity_hashes[dep.id],
                "provenance": _provenance_dict(dep.provenance),
            },
            "relationships": {
                "declared_by": [
                    _edge_render_proj(e, reg=reg, direction="incoming")
                    for e in declared_by
                ],
                "imported_by": [
                    _edge_render_proj(e, reg=reg, direction="incoming")
                    for e in imported_by
                ],
            },
        }
        return _DependencyRenderInputs(
            doc_id=doc_id,
            doc_path=doc_path,
            doc_type="dependency",
            entity_id=dep.id,
            entity_ids=(dep.id,),
            entity_content_hashes=sorted_entity_hashes,
            aggregate_content_hash=aggregate_hash,
            canonical_payload=canonical_payload,
            render_input_hash=_canonical_sha256(canonical_payload),
        )

    def _render_dependency_doc_from_inputs(
        self,
        inputs: _DependencyRenderInputs,
        *,
        snapshot_id: str,
        content_fingerprint: str,
    ) -> Tuple[KnowledgeDocumentRecord, bytes]:
        p = inputs.canonical_payload
        doc_path = inputs.doc_path
        pe = p["primary_entity"]
        rels_in = p["relationships"]
        declared_items = rels_in["declared_by"]
        imported_items = rels_in["imported_by"]

        frontmatter: Dict[str, Any] = {
            **_base_envelope_from_payload(
                p,
                snapshot_id=snapshot_id,
                content_fingerprint=content_fingerprint,
            ),
            "normalized_name": pe["normalized_name"],
            "ecosystem": pe["ecosystem"],
            "known_import_roots": list(pe["known_import_roots"]),
            "specifiers": [dict(s) for s in pe["specifiers"]],
            "primary_entity": {
                "id": pe["id"],
                "entity_type": "Dependency",
                "content_hash": pe["content_hash"],
                "provenance": dict(pe["provenance"]),
            },
            "relationships": {
                "declared_by": [
                    _edge_entry_from_proj(item, source_doc_path=doc_path)
                    for item in declared_items
                ],
                "imported_by": [
                    _edge_entry_from_proj(item, source_doc_path=doc_path)
                    for item in imported_items
                ],
            },
        }

        pe_prov = pe["provenance"]
        lines: List[str] = [
            f"# Dependency: `{pe['normalized_name']}` (`{pe['ecosystem']}`)",
            "",
            f"- **ID**: `{pe['id']}`",
            f"- **Known Import Roots**: `{', '.join(pe['known_import_roots']) or '-'}`",
            f"- **Provenance**: `{pe_prov['category']}` via `{pe_prov['extraction_method']}`",
            "",
            "## Declared By (`DECLARES`)",
            "",
        ]
        if declared_items:
            for item in declared_items:
                cfg_link = _link_from_target_ref(doc_path, item["counterpart_ref"])
                decls = ", ".join(
                    f"`{d['group']}:{d['specifier'] or '*'}`"
                    for d in item["metadata"].get("declarations", [])
                )
                lines.append(
                    f"- [`{_md_escape_label(item['source_id'])}`]({cfg_link}) (`{item['edge_id']}`, `{item['provenance']['category']}`): {decls}"
                )
        else:
            lines.append("_No manifest declaration edges._")

        lines.extend(["", "## Imported By (`IMPORTS`)", ""])
        if imported_items:
            for item in imported_items:
                mod_link = _link_from_target_ref(doc_path, item["counterpart_ref"])
                obs_link = _link_from_target_ref(doc_path, item["observation_ref"])
                lines.append(
                    f"- [`{_md_escape_label(item['source_id'])}`]({mod_link}) at [`L{item['metadata'].get('line_number')}`]({obs_link}) "
                    f"(`{item['edge_id']}`, `{item['provenance']['category']}`, `{item['provenance']['confidence']}`)"
                )
        else:
            lines.append("_Not directly imported by any resolved module observation._")

        payload = _render_yaml_document(frontmatter, lines)
        record = KnowledgeDocumentRecord(
            doc_id=inputs.doc_id,
            doc_path=doc_path,
            doc_type=inputs.doc_type,
            entity_ids=inputs.entity_ids,
            primary_entity_content_hash=pe["content_hash"],
            aggregate_content_hash=inputs.aggregate_content_hash,
            document_sha256=_sha256_bytes(payload),
            render_input_hash=inputs.render_input_hash,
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
        inputs = self._build_dependency_render_inputs(
            snapshot,
            dep,
            reg=reg,
            entity_hashes=entity_hashes,
            edges_by_target=edges_by_target,
        )
        return self._render_dependency_doc_from_inputs(
            inputs,
            snapshot_id=snapshot.id,
            content_fingerprint=snapshot.content_fingerprint,
        )

    def _build_module_render_inputs(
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
    ) -> _ModuleRenderInputs:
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
        sorted_entity_hashes = tuple(
            (eid, doc_entity_hashes[eid]) for eid in sorted(doc_entity_hashes)
        )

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
                "entity_hashes": [[eid, chash] for eid, chash in sorted_entity_hashes],
                "import_resolutions": [_resolution_projection(res) for res in resolutions],
                "relationships": [_edge_projection(e) for e in doc_edges],
                "file_inventory": [],
            }
        )

        symbol_payloads: List[Dict[str, Any]] = []
        for sym in symbols:
            parent_ref = (
                tuple(
                    _target_ref_proj(
                        reg,
                        sym.parent_symbol_id,
                        context=f"Symbol '{sym.id}' parent_symbol_id",
                    )
                )
                if sym.parent_symbol_id is not None
                else None
            )
            sym_input = _SymbolRenderInputs(
                id=sym.id,
                module_id=sym.module_id,
                kind=sym.kind,
                name=sym.name,
                qualified_name=sym.qualified_name,
                start_line=sym.start_line,
                end_line=sym.end_line,
                parent_symbol_id=sym.parent_symbol_id,
                parent_symbol_ref=parent_ref,
                signature=sym.signature,
                parameters=tuple(sym.parameters),
                return_annotation=sym.return_annotation,
                is_async=sym.is_async,
                bases=tuple(sym.bases),
                decorators=tuple(sym.decorators),
                roles=tuple(sym.roles),
                docstring=sym.docstring,
                content_hash=doc_entity_hashes[sym.id],
                anchor=reg.entity_registry[sym.id].anchor,
                provenance=_provenance_dict(sym.provenance),
            )
            symbol_payloads.append(
                {
                    "id": sym_input.id,
                    "module_id": sym_input.module_id,
                    "kind": sym_input.kind,
                    "name": sym_input.name,
                    "qualified_name": sym_input.qualified_name,
                    "start_line": sym_input.start_line,
                    "end_line": sym_input.end_line,
                    "parent_symbol_id": sym_input.parent_symbol_id,
                    "parent_symbol_ref": (
                        list(sym_input.parent_symbol_ref)
                        if sym_input.parent_symbol_ref is not None
                        else None
                    ),
                    "signature": sym_input.signature,
                    "parameters": list(sym_input.parameters),
                    "return_annotation": sym_input.return_annotation,
                    "is_async": sym_input.is_async,
                    "bases": list(sym_input.bases),
                    "decorators": list(sym_input.decorators),
                    "roles": list(sym_input.roles),
                    "docstring": sym_input.docstring,
                    "content_hash": sym_input.content_hash,
                    "anchor": sym_input.anchor,
                    "provenance": dict(sym_input.provenance),
                }
            )

        observation_payloads = [
            {
                "id": obs.id,
                "module": obs.module,
                "bindings": [
                    [b.binding_ordinal, b.imported_name, b.local_alias]
                    for b in obs.bindings
                ],
                "is_from_import": obs.is_from_import,
                "level": obs.level,
                "line_number": obs.line_number,
                "content_hash": doc_entity_hashes[obs.id],
                "anchor": reg.entity_registry[obs.id].anchor,
                "provenance": _provenance_dict(obs.provenance),
            }
            for obs in mod.import_observations
        ]

        resolution_payloads = [
            {
                "resolution": res.model_dump(mode="json"),
                "anchor": reg.entity_registry[res.resolution_id].anchor,
                "resolved_target_ref": (
                    _target_ref_proj(
                        reg,
                        res.resolved_symbol_id or res.target_id,
                        context=f"ImportResolution '{res.resolution_id}'",
                    )
                    if res.target_id is not None
                    else None
                ),
                "candidate_target_refs": [
                    _target_ref_proj(
                        reg,
                        cid,
                        context=f"ImportResolution {res.resolution_id} candidate",
                    )
                    for cid in res.candidate_target_ids
                ],
            }
            for res in resolutions
        ]

        doc_id = f"doc:{snapshot.repository.id}:{doc_path}"
        canonical_payload: Dict[str, Any] = {
            "okf_version": OKF_VERSION,
            "doc_id": doc_id,
            "doc_path": doc_path,
            "doc_type": doc_type,
            "repo_id": snapshot.repository.id,
            "commit_sha": snapshot.commit_sha,
            "schema_version": snapshot.schema_version,
            "scanner_version": snapshot.scanner_version,
            "entity_id": mod.id,
            "entity_ids": list(entity_ids),
            "entity_content_hashes": [
                [eid, chash] for eid, chash in sorted_entity_hashes
            ],
            "aggregate_content_hash": aggregate_hash,
            "primary_entity": {
                "id": mod.id,
                "entity_type": "Module",
                "file_path": mod.file_path,
                "module_name": mod.module_name,
                "language": mod.language,
                "size_bytes": mod.size_bytes,
                "line_count": mod.line_count,
                "is_test_file": mod.is_test_file,
                "test_framework": mod.test_framework,
                "parse_error": mod.parse_error,
                "directory_id": mod.directory_id,
                "docstring": mod.docstring,
                "content_hash": doc_entity_hashes[mod.id],
                "provenance": _provenance_dict(mod.provenance),
            },
            "symbols": symbol_payloads,
            "import_observations": observation_payloads,
            "import_resolutions": resolution_payloads,
            "relationships": {
                "contained_by": (
                    _edge_render_proj(contained_by[0], reg=reg, direction="incoming")
                    if contained_by
                    else None
                ),
                "defines": [
                    _edge_render_proj(e, reg=reg, direction="outgoing")
                    for e in defines_edges
                ],
                "imports": [
                    _edge_render_proj(e, reg=reg, direction="outgoing")
                    for e in imports_edges
                ],
                "imported_by": [
                    _edge_render_proj(e, reg=reg, direction="incoming")
                    for e in imported_by_edges
                ],
                "tests": [
                    {
                        "edge": _edge_render_proj(e, reg=reg, direction="outgoing"),
                        "source_ref": _target_ref_proj(
                            reg, e.source_id, context=f"TESTS '{e.id}' source"
                        ),
                        "target_ref": _target_ref_proj(
                            reg, e.target_id, context=f"TESTS '{e.id}' target"
                        ),
                    }
                    for e in tests_outgoing
                ],
                "tested_by": [
                    {
                        "edge": _edge_render_proj(e, reg=reg, direction="incoming"),
                        "source_ref": _target_ref_proj(
                            reg, e.source_id, context=f"TESTS '{e.id}' source"
                        ),
                        "target_ref": _target_ref_proj(
                            reg, e.target_id, context=f"TESTS '{e.id}' target"
                        ),
                    }
                    for e in tests_incoming
                ],
            },
        }
        return _ModuleRenderInputs(
            doc_id=doc_id,
            doc_path=doc_path,
            doc_type=doc_type,
            entity_id=mod.id,
            entity_ids=tuple(entity_ids),
            entity_content_hashes=sorted_entity_hashes,
            aggregate_content_hash=aggregate_hash,
            canonical_payload=canonical_payload,
            render_input_hash=_canonical_sha256(canonical_payload),
        )

    def _render_module_doc_from_inputs(
        self,
        inputs: _ModuleRenderInputs,
        *,
        snapshot_id: str,
        content_fingerprint: str,
    ) -> Tuple[KnowledgeDocumentRecord, bytes]:
        p = inputs.canonical_payload
        doc_path = inputs.doc_path
        pe = p["primary_entity"]
        symbols_in = p["symbols"]
        observations_in = p["import_observations"]
        resolutions_in = p["import_resolutions"]
        rels_in = p["relationships"]
        contained_by_item = rels_in["contained_by"]
        defines_items = rels_in["defines"]
        imports_items = rels_in["imports"]
        imported_by_items = rels_in["imported_by"]
        tests_out_items = rels_in["tests"]
        tests_in_items = rels_in["tested_by"]

        embedded_entities: List[Dict[str, Any]] = []
        for sym in symbols_in:
            embedded_entities.append(
                {
                    "id": sym["id"],
                    "entity_type": "Symbol",
                    "kind": sym["kind"],
                    "qualified_name": sym["qualified_name"],
                    "content_hash": sym["content_hash"],
                    "anchor": sym["anchor"],
                    "provenance": dict(sym["provenance"]),
                }
            )
        for obs in observations_in:
            embedded_entities.append(
                {
                    "id": obs["id"],
                    "entity_type": "ImportObservation",
                    "line_number": obs["line_number"],
                    "content_hash": obs["content_hash"],
                    "anchor": obs["anchor"],
                    "provenance": dict(obs["provenance"]),
                }
            )

        rels: Dict[str, Any] = {
            "defines": [
                _edge_entry_from_proj(item, source_doc_path=doc_path)
                for item in defines_items
            ],
            "imports": [
                _edge_entry_from_proj(item, source_doc_path=doc_path)
                for item in imports_items
            ],
            "imported_by": [
                _edge_entry_from_proj(item, source_doc_path=doc_path)
                for item in imported_by_items
            ],
            "tests": [
                _edge_entry_from_proj(item["edge"], source_doc_path=doc_path)
                for item in tests_out_items
            ],
            "tested_by": [
                _edge_entry_from_proj(item["edge"], source_doc_path=doc_path)
                for item in tests_in_items
            ],
        }
        if contained_by_item is not None:
            rels["contained_by"] = _edge_entry_from_proj(
                contained_by_item, source_doc_path=doc_path
            )

        frontmatter: Dict[str, Any] = {
            **_base_envelope_from_payload(
                p,
                snapshot_id=snapshot_id,
                content_fingerprint=content_fingerprint,
            ),
            "file_path": pe["file_path"],
            "module_name": pe["module_name"],
            "language": pe["language"],
            "size_bytes": pe["size_bytes"],
            "line_count": pe["line_count"],
            "is_test_file": pe["is_test_file"],
            "test_framework": pe["test_framework"],
            "parse_error": pe["parse_error"],
            "directory_id": pe["directory_id"],
            "primary_entity": {
                "id": pe["id"],
                "entity_type": "Module",
                "content_hash": pe["content_hash"],
                "provenance": dict(pe["provenance"]),
            },
            "embedded_entities": embedded_entities,
            "import_resolutions": [dict(item["resolution"]) for item in resolutions_in],
            "relationships": rels,
        }

        pe_prov = pe["provenance"]
        lines: List[str] = [
            f"# {'Test ' if pe['is_test_file'] else ''}Module: `{pe['file_path']}`",
            "",
            f"- **ID**: `{pe['id']}`",
            f"- **Module Name**: `{pe['module_name']}`",
            f"- **Test Module**: `{pe['is_test_file']}` (`{pe['test_framework'] or '-'}`)",
            f"- **Provenance**: `{pe_prov['category']}` via `{pe_prov['extraction_method']}`",
        ]
        if contained_by_item is not None:
            cb_link = _link_from_target_ref(doc_path, contained_by_item["counterpart_ref"])
            lines.append(
                f"- **Contained By**: [`{_md_escape_label(contained_by_item['source_id'])}`]({cb_link}) (`{contained_by_item['edge_id']}`)"
            )
        if pe["parse_error"]:
            lines.extend(["", "**Parse Error**:", "", *_fenced_block(pe["parse_error"])])
        if pe["docstring"]:
            lines.extend(["", "**Module Docstring**:", "", *_fenced_block(pe["docstring"])])

        defines_by_target = {item["target_id"]: item for item in defines_items}

        lines.extend(["", "## Defined Symbols (`DEFINES`)", ""])
        if symbols_in:
            for sym in symbols_in:
                sym_anchor_id = (sym["anchor"] or "").lstrip("#")
                def_edge = defines_by_target.get(sym["id"])
                sym_prov = sym["provenance"]
                lines.append(f'<a id="{sym_anchor_id}"></a>')
                lines.append(f"### `{sym['kind']}` `{sym['qualified_name']}`")
                lines.append("")
                lines.append(f"- **ID**: `{sym['id']}`")
                if def_edge is not None:
                    lines.append(
                        f"- **DEFINES Edge**: `{def_edge['edge_id']}` (`{def_edge['provenance']['category']}`, "
                        f"lines `{sym['start_line']}`–`{sym['end_line'] or sym['start_line']}`)"
                    )
                lines.append(
                    f"- **Provenance**: `{sym_prov['category']}` via `{sym_prov['extraction_method']}`"
                )
                if sym["parent_symbol_id"] is not None:
                    parent_link = _link_from_target_ref(doc_path, sym["parent_symbol_ref"])
                    lines.append(
                        f"- **Parent Symbol**: [`{_md_escape_label(sym['parent_symbol_id'])}`]({parent_link})"
                    )
                if sym["signature"]:
                    lines.append(f"- **Signature**: `{sym['signature']}`")
                if sym["roles"]:
                    lines.append(f"- **Roles**: `{', '.join(sym['roles'])}`")
                if sym["docstring"]:
                    lines.extend(["", *_fenced_block(sym["docstring"])])
                lines.append("")
        else:
            lines.append("_No symbols defined._")

        res_by_obs: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
        for item in resolutions_in:
            res_by_obs[item["resolution"]["observation_id"]].append(item)

        lines.extend(["", "## Import Observations & Resolutions (`IMPORTS`)", ""])
        if observations_in:
            for obs in observations_in:
                obs_anchor_id = (obs["anchor"] or "").lstrip("#")
                lines.append(f'<a id="{obs_anchor_id}"></a>')
                lines.append(
                    f"- **Line {obs['line_number']}** (`{obs['id']}`, `{obs['provenance']['category']}`): "
                    f"`module={obs['module'] or '.'}`, `level={obs['level']}`, `from={obs['is_from_import']}`"
                )
                for res_item in res_by_obs.get(obs["id"], ()):
                    res = res_item["resolution"]
                    res_prov = res["provenance"]
                    res_anchor_id = (res_item["anchor"] or "").lstrip("#")
                    if res["target_id"] is not None:
                        tgt_id = res["resolved_symbol_id"] or res["target_id"]
                        tgt_link = _link_from_target_ref(
                            doc_path, res_item["resolved_target_ref"]
                        )
                        target_desc = f"[`{_md_escape_label(tgt_id)}`]({tgt_link})"
                    elif res["target_kind"] == "ambiguous":
                        cand_links = ", ".join(
                            f"[`{_md_escape_label(ref[0])}`]({_link_from_target_ref(doc_path, ref)})"
                            for ref in res_item["candidate_target_refs"]
                        )
                        target_desc = f"ambiguous candidates: {cand_links}"
                    else:
                        target_desc = f"`{res['resolved_module_name'] or res['unresolved_reason'] or res['target_kind']}`"

                    lines.append(
                        f'  - <a id="{res_anchor_id}"></a>`{res["imported_name"]}` (`{res["target_kind"]}` -> {target_desc}, '
                        f"`{res_prov['category']}`, `{res_prov['confidence']}`, `{res_prov['rule']}`)"
                    )
        else:
            lines.append("_No imports observed._")

        if imports_items:
            lines.extend(["", "### Outgoing `IMPORTS` Edges", ""])
            for item in imports_items:
                tgt_link = _link_from_target_ref(doc_path, item["counterpart_ref"])
                lines.append(
                    f"- [`{_md_escape_label(item['target_id'])}`]({tgt_link}) (`{item['edge_id']}`, `{item['provenance']['category']}`, `{item['provenance']['confidence']}`)"
                )

        if imported_by_items:
            lines.extend(["", "### Imported By (`IMPORTS`)", ""])
            for item in imported_by_items:
                src_link = _link_from_target_ref(doc_path, item["counterpart_ref"])
                lines.append(
                    f"- [`{_md_escape_label(item['source_id'])}`]({src_link}) (`{item['edge_id']}`, `{item['provenance']['category']}`)"
                )

        if tests_out_items:
            lines.extend(["", "## Tested Targets (`TESTS`)", ""])
            for item in tests_out_items:
                edge_p = item["edge"]
                src_link = _link_from_target_ref(doc_path, item["source_ref"])
                tgt_link = _link_from_target_ref(doc_path, item["target_ref"])
                lines.append(
                    f"- [`{_md_escape_label(edge_p['source_id'])}`]({src_link}) → [`{_md_escape_label(edge_p['target_id'])}`]({tgt_link}) "
                    f"(`{edge_p['edge_id']}`, `{edge_p['provenance']['category']}`, `{edge_p['provenance']['confidence']}`, `{edge_p['provenance']['rule']}`)"
                )

        if tests_in_items:
            lines.extend(["", "## Covered By Tests (`TESTS`)", ""])
            for item in tests_in_items:
                edge_p = item["edge"]
                src_link = _link_from_target_ref(doc_path, item["source_ref"])
                tgt_link = _link_from_target_ref(doc_path, item["target_ref"])
                lines.append(
                    f"- [`{_md_escape_label(edge_p['source_id'])}`]({src_link}) → [`{_md_escape_label(edge_p['target_id'])}`]({tgt_link}) "
                    f"(`{edge_p['edge_id']}`, `{edge_p['provenance']['category']}`, `{edge_p['provenance']['confidence']}`)"
                )

        payload = _render_yaml_document(frontmatter, lines)
        record = KnowledgeDocumentRecord(
            doc_id=inputs.doc_id,
            doc_path=doc_path,
            doc_type=inputs.doc_type,
            entity_ids=inputs.entity_ids,
            primary_entity_content_hash=pe["content_hash"],
            aggregate_content_hash=inputs.aggregate_content_hash,
            document_sha256=_sha256_bytes(payload),
            render_input_hash=inputs.render_input_hash,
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
        inputs = self._build_module_render_inputs(
            snapshot,
            mod,
            symbols=symbols,
            resolutions=resolutions,
            reg=reg,
            entity_hashes=entity_hashes,
            edges_by_source=edges_by_source,
            edges_by_target=edges_by_target,
        )
        return self._render_module_doc_from_inputs(
            inputs,
            snapshot_id=snapshot.id,
            content_fingerprint=snapshot.content_fingerprint,
        )


__all__ = [
    "DocumentType",
    "EntityTarget",
    "KnowledgeDocumentRecord",
    "OKFExportResult",
    "OKFIncrementalReport",
    "OKFSerializationError",
    "OKFSerializer",
    "OKFValidationError",
    "OKFValidationReport",
    "OKF_VERSION",
    "compute_relative_link",
    "validate_okf_directory",
]
