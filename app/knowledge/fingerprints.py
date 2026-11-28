"""Read-only Git metadata, file fingerprints, RepositoryEntity, and DirectoryEntity builders (M2B.2a)."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

from app.knowledge.ids import (
    make_directory_id,
    make_edge_id,
    make_repository_id,
    sanitize_remote_url,
)
from app.knowledge.schema import (
    DirectoryEntity,
    FactProvenance,
    FileFingerprint,
    KnowledgeEdge,
    RepositoryEntity,
)
from app.repository_scanner.file_discovery import (
    FileSizeExceededError,
    UnsafePathError,
    safe_read_bytes_with_stat,
    safe_stat_file,
)
from app.repository_scanner.models import (
    DiscoveredFile,
    RepositoryScanResult,
    ScanConfig,
    ScanFileIdentity,
)

_SHA1_40_RE = re.compile(r"^[0-9a-f]{40}$")


class SnapshotConsistencyError(RuntimeError):
    """Raised when repository files change or violate safety checks between scan and hashing."""


@dataclass(frozen=True)
class GitMetadata:
    """Read-only Git repository metadata."""

    is_git_repo: bool
    remote_url: Optional[str]
    default_branch: Optional[str]
    commit_sha: Optional[str]
    commit_or_dirty: str
    is_dirty: Optional[bool]


def _run_git(repo_root: Path, args: List[str], timeout_seconds: float = 5.0) -> Optional[str]:
    """Run a local read-only git command without shell interpolation."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), *args],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


def extract_git_metadata(repo_root: Path, timeout_seconds: float = 5.0) -> GitMetadata:
    """Safely extract local Git metadata without network calls or branch guessing."""
    inside = _run_git(repo_root, ["rev-parse", "--is-inside-work-tree"], timeout_seconds)
    if inside != "true":
        return GitMetadata(
            is_git_repo=False,
            remote_url=None,
            default_branch=None,
            commit_sha=None,
            commit_or_dirty="nogit",
            is_dirty=None,
        )

    raw_head = _run_git(repo_root, ["rev-parse", "HEAD"], timeout_seconds)
    commit_sha = raw_head if (raw_head and _SHA1_40_RE.fullmatch(raw_head)) else None

    status_out = _run_git(repo_root, ["status", "--porcelain"], timeout_seconds)
    is_dirty = True if status_out is None else bool(status_out)
    commit_or_dirty = commit_sha if (not is_dirty and commit_sha is not None) else "dirty"

    raw_remote = _run_git(repo_root, ["remote", "get-url", "origin"], timeout_seconds)
    if not raw_remote:
        remotes_out = _run_git(repo_root, ["remote"], timeout_seconds)
        if remotes_out:
            first_remote = sorted(r.strip() for r in remotes_out.splitlines() if r.strip())[0]
            raw_remote = _run_git(repo_root, ["remote", "get-url", first_remote], timeout_seconds)
    remote_url = sanitize_remote_url(raw_remote)

    default_branch: Optional[str] = None
    origin_head = _run_git(
        repo_root,
        ["symbolic-ref", "--quiet", "--short", "refs/remotes/origin/HEAD"],
        timeout_seconds,
    )
    if origin_head:
        prefix = "origin/"
        default_branch = origin_head[len(prefix) :] if origin_head.startswith(prefix) else origin_head

    return GitMetadata(
        is_git_repo=True,
        remote_url=remote_url,
        default_branch=default_branch,
        commit_sha=commit_sha,
        commit_or_dirty=commit_or_dirty,
        is_dirty=is_dirty,
    )


_SKIPPED_STATUS_MAP = {
    "exceeds_max_size": "skipped_oversized",
    "binary": "skipped_binary",
    "unreadable": "unreadable",
}


def _stat_tuple(st: object) -> Tuple[int, int, int, int]:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)  # type: ignore[attr-defined]


def _validate_scanned_identity(
    file_path: str,
    actual_stat: object,
    expected: ScanFileIdentity,
) -> None:
    expected_tuple = (
        expected.st_dev,
        expected.st_ino,
        expected.size_bytes,
        expected.st_mtime_ns,
    )
    if _stat_tuple(actual_stat) != expected_tuple:
        raise SnapshotConsistencyError(
            f"File '{file_path}' changed filesystem metadata between scanning and hashing"
        )


def compute_file_fingerprints(
    repo_root: Path,
    discovered_files: Iterable[DiscoveredFile],
    scan_config: Optional[ScanConfig] = None,
    file_identities: Optional[Mapping[str, ScanFileIdentity]] = None,
) -> List[FileFingerprint]:
    """Compute one FileFingerprint per DiscoveredFile reusing scanner safety checks."""
    cfg = scan_config or ScanConfig()
    resolved_root = repo_root.resolve()
    fingerprints: List[FileFingerprint] = []

    for df in sorted(discovered_files, key=lambda item: item.path):
        if df.skipped_reason is not None:
            content_status = _SKIPPED_STATUS_MAP.get(df.skipped_reason, "unreadable")
            if file_identities is not None:
                expected = file_identities.get(df.path)
                if expected is None:
                    if df.skipped_reason != "unreadable":
                        raise SnapshotConsistencyError(
                            f"Missing scan identity for '{df.path}' in supplied file_identities"
                        )
                else:
                    try:
                        actual_stat = safe_stat_file(
                            repo_root=resolved_root,
                            rel_posix=df.path,
                            follow_symlinks=cfg.follow_symlinks,
                        )
                    except UnsafePathError as exc:
                        raise SnapshotConsistencyError(
                            f"Unsafe path encountered while validating '{df.path}': {exc}"
                        ) from exc
                    except OSError as exc:
                        raise SnapshotConsistencyError(
                            f"Skipped file '{df.path}' could not be validated consistently after scanning: {exc}"
                        ) from exc
                    _validate_scanned_identity(df.path, actual_stat, expected)
                    if actual_stat.st_size != df.size_bytes:
                        raise SnapshotConsistencyError(
                            f"File '{df.path}' changed size between scanning ({df.size_bytes} bytes) "
                            f"and fingerprinting ({actual_stat.st_size} bytes)"
                        )

            fingerprints.append(
                FileFingerprint(
                    file_path=df.path,
                    size_bytes=df.size_bytes,
                    content_status=content_status,  # type: ignore[arg-type]
                    file_sha256=None,
                )
            )
            continue

        if file_identities is not None and df.path not in file_identities:
            raise SnapshotConsistencyError(
                f"Missing scan identity for '{df.path}' in supplied file_identities"
            )

        try:
            data, st_before, st_after = safe_read_bytes_with_stat(
                repo_root=resolved_root,
                rel_posix=df.path,
                max_bytes=cfg.max_file_size_bytes,
                follow_symlinks=cfg.follow_symlinks,
            )
        except UnsafePathError as exc:
            raise SnapshotConsistencyError(
                f"Unsafe path encountered while fingerprinting '{df.path}': {exc}"
            ) from exc
        except FileSizeExceededError as exc:
            raise SnapshotConsistencyError(
                f"File '{df.path}' exceeded max_file_size_bytes after scanning: {exc}"
            ) from exc
        except OSError as exc:
            raise SnapshotConsistencyError(
                f"File '{df.path}' could not be read consistently after scanning: {exc}"
            ) from exc

        if _stat_tuple(st_before) != _stat_tuple(st_after) or len(data) != st_before.st_size:
            raise SnapshotConsistencyError(
                f"File '{df.path}' was modified during fingerprinting read"
            )

        if file_identities is not None:
            _validate_scanned_identity(df.path, st_before, file_identities[df.path])

        if len(data) != df.size_bytes:
            raise SnapshotConsistencyError(
                f"File '{df.path}' changed size between scanning ({df.size_bytes} bytes) "
                f"and hashing ({len(data)} bytes)"
            )

        digest = hashlib.sha256(data).hexdigest()
        fingerprints.append(
            FileFingerprint(
                file_path=df.path,
                size_bytes=len(data),
                content_status="hashed",
                file_sha256=digest,
            )
        )

    return fingerprints


def compute_content_fingerprint(fingerprints: Iterable[FileFingerprint]) -> str:
    """Compute canonical 64-char SHA-256 content_fingerprint over sorted fingerprint tuples."""
    canonical_rows = sorted(
        (
            fp.file_path,
            fp.size_bytes,
            fp.content_status,
            fp.file_sha256 if fp.content_status == "hashed" else "UNHASHED",
        )
        for fp in fingerprints
    )
    payload = json.dumps(
        canonical_rows,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_repository_entity(
    repo_root: Path,
    scan_result: RepositoryScanResult,
    git_meta: GitMetadata,
    scanner_version: str = "0.1.0",
) -> RepositoryEntity:
    """Construct the canonical RepositoryEntity from scan results and Git metadata."""
    resolved_root = repo_root.resolve()
    repo_id = make_repository_id(resolved_root, git_meta.remote_url)
    return RepositoryEntity(
        id=repo_id,
        name=scan_result.root.repo_name,
        root_path=scan_result.root.root_path,
        remote_url=git_meta.remote_url,
        default_branch=git_meta.default_branch,
        commit_sha=git_meta.commit_sha,
        language_stats=list(scan_result.language_stats),
        total_files=scan_result.root.total_files_discovered,
        total_bytes=scan_result.root.total_bytes,
        provenance=FactProvenance(
            source_file=".",
            extraction_method="file_discovery",
            commit_sha=git_meta.commit_sha,
            scanner_version=scanner_version,
        ),
    )


def build_directory_hierarchy(
    repository: RepositoryEntity,
    discovered_files: Iterable[DiscoveredFile],
    commit_sha: Optional[str] = None,
    scanner_version: str = "0.1.0",
) -> Tuple[List[DirectoryEntity], List[KnowledgeEdge]]:
    """Construct DirectoryEntity nodes and Repository/Directory CONTAINS edges."""
    dir_paths_set = set()
    for df in discovered_files:
        posix = PurePosixPath(df.path)
        for parent in posix.parents:
            rel = parent.as_posix()
            if rel and rel != ".":
                dir_paths_set.add(rel)

    sorted_paths = sorted(dir_paths_set)
    directories_by_path: Dict[str, DirectoryEntity] = {}
    edges_by_id: Dict[str, KnowledgeEdge] = {}

    for dir_path in sorted_paths:
        posix = PurePosixPath(dir_path)
        parent_rel = posix.parent.as_posix()
        parent_dir_id = (
            None
            if parent_rel in ("", ".")
            else make_directory_id(repository.id, parent_rel)
        )
        dir_id = make_directory_id(repository.id, dir_path)
        prov = FactProvenance(
            source_file=dir_path,
            extraction_method="file_discovery",
            commit_sha=commit_sha,
            scanner_version=scanner_version,
        )
        directories_by_path[dir_path] = DirectoryEntity(
            id=dir_id,
            repo_id=repository.id,
            path=dir_path,
            name=posix.name,
            parent_dir_id=parent_dir_id,
            provenance=prov,
        )

        source_id = parent_dir_id if parent_dir_id is not None else repository.id
        edge_id = make_edge_id("CONTAINS", source_id, dir_id)
        edges_by_id[edge_id] = KnowledgeEdge(
            id=edge_id,
            source_id=source_id,
            target_id=dir_id,
            relation_type="CONTAINS",
            metadata={"path": dir_path},
            provenance=prov,
        )

    directories = [directories_by_path[p] for p in sorted_paths]
    edges = [edges_by_id[eid] for eid in sorted(edges_by_id.keys())]
    return directories, edges
