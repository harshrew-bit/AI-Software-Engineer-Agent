"""End-to-end deterministic RepositorySnapshot assembly (M2B.2f)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Optional, Set, Tuple, Union

from app.knowledge.configs import build_configurations_and_dependencies
from app.knowledge.fingerprints import (
    GitMetadata,
    SnapshotConsistencyError,
    build_directory_hierarchy,
    build_repository_entity,
    compute_content_fingerprint,
    compute_file_fingerprints,
    extract_git_metadata,
)
from app.knowledge.frameworks import build_frameworks
from app.knowledge.ids import make_snapshot_id
from app.knowledge.imports import resolve_imports
from app.knowledge.modules import build_modules_and_symbols
from app.knowledge.schema import KnowledgeEdge, RepositorySnapshot
from app.knowledge.test_edges import build_tests_edges
from app.knowledge.validator import (
    SnapshotValidationReport,
    validate_repository_snapshot,
)
from app.repository_scanner.models import (
    RepositoryScanResult,
    ScanConfig,
    ScanWarning,
)
from app.repository_scanner.scanner import RepositoryScanner

# Canonical snapshot schema version defined in docs/design/repository-knowledge-schema.md.
SCHEMA_VERSION = "1.0.0"
# Canonical scanner/builder version aligned with pyproject.toml and M2B.2a-e builders.
DEFAULT_SCANNER_VERSION = "0.1.0"

_SHA1_40_RE = re.compile(r"^[0-9a-f]{40}$")


@dataclass(frozen=True)
class KnowledgeBuildResult:
    """Assembled RepositorySnapshot paired with validation report and scan diagnostics."""

    snapshot: RepositorySnapshot
    validation: SnapshotValidationReport
    scan_warnings: Tuple[ScanWarning, ...]


def _validate_injected_scan_result(
    resolved_root: Path,
    scan_result: RepositoryScanResult,
) -> None:
    """Verify caller-supplied RepositoryScanResult matches resolved_root and carries scan identities."""
    try:
        scan_root = Path(scan_result.root.root_path).resolve()
    except OSError as exc:
        raise SnapshotConsistencyError(
            f"Invalid root_path in supplied RepositoryScanResult: {exc}"
        ) from exc

    if scan_root != resolved_root:
        raise SnapshotConsistencyError(
            f"Supplied RepositoryScanResult root '{scan_root}' does not match "
            f"target repository '{resolved_root}'"
        )

    if not isinstance(scan_result.file_identities, Mapping):
        raise SnapshotConsistencyError(
            "Supplied RepositoryScanResult is missing a valid file_identities mapping"
        )

    seen_paths: Set[str] = set()
    for df in scan_result.files:
        if df.path in seen_paths:
            raise SnapshotConsistencyError(
                f"Duplicate DiscoveredFile path '{df.path}' in supplied RepositoryScanResult"
            )
        seen_paths.add(df.path)
        if df.skipped_reason != "unreadable" and df.path not in scan_result.file_identities:
            raise SnapshotConsistencyError(
                f"Missing scan identity for '{df.path}' in supplied RepositoryScanResult"
            )

    extra_identities = sorted(set(scan_result.file_identities.keys()) - seen_paths)
    if extra_identities:
        raise SnapshotConsistencyError(
            f"Supplied RepositoryScanResult contains unexpected file_identities: {extra_identities}"
        )


def _validate_injected_git_metadata(git_meta: GitMetadata) -> None:
    """Verify caller-supplied GitMetadata obeys internal Git/non-Git invariants."""
    if git_meta.commit_sha is not None and not _SHA1_40_RE.fullmatch(git_meta.commit_sha):
        raise SnapshotConsistencyError(
            f"Invalid commit_sha in supplied GitMetadata: {git_meta.commit_sha!r}"
        )
    if not git_meta.is_git_repo:
        if (
            git_meta.commit_sha is not None
            or git_meta.remote_url is not None
            or git_meta.default_branch is not None
            or git_meta.is_dirty is not None
            or git_meta.commit_or_dirty != "nogit"
        ):
            raise SnapshotConsistencyError(
                "Inconsistent non-git GitMetadata: expected commit_sha=None, remote_url=None, "
                "default_branch=None, is_dirty=None, and commit_or_dirty='nogit'"
            )
        return

    expected_token = (
        git_meta.commit_sha
        if (git_meta.is_dirty is False and git_meta.commit_sha is not None)
        else "dirty"
    )
    if git_meta.commit_or_dirty != expected_token:
        raise SnapshotConsistencyError(
            f"Inconsistent GitMetadata: commit_or_dirty={git_meta.commit_or_dirty!r}, "
            f"expected {expected_token!r}"
        )


class KnowledgeGraphBuilder:
    """Orchestrates M2B.2a-e builders into a validated deterministic RepositorySnapshot."""

    def __init__(
        self,
        scan_config: Optional[ScanConfig] = None,
        *,
        schema_version: str = SCHEMA_VERSION,
        scanner_version: str = DEFAULT_SCANNER_VERSION,
        git_timeout_seconds: float = 5.0,
    ) -> None:
        if not schema_version:
            raise ValueError("schema_version must be non-empty")
        if not scanner_version:
            raise ValueError("scanner_version must be non-empty")
        self.scan_config = scan_config or ScanConfig()
        self.schema_version = schema_version
        self.scanner_version = scanner_version
        self.git_timeout_seconds = git_timeout_seconds

    def build_with_report(
        self,
        repo_path: Union[str, Path],
        *,
        scan_result: Optional[RepositoryScanResult] = None,
        git_metadata: Optional[GitMetadata] = None,
        validate: bool = True,
    ) -> KnowledgeBuildResult:
        """Build, assemble, and validate a RepositorySnapshot plus validation report."""
        raw_root = Path(repo_path)
        if not raw_root.exists():
            raise FileNotFoundError(f"Repository path does not exist: {raw_root}")
        if not raw_root.is_dir():
            raise NotADirectoryError(f"Repository path is not a directory: {raw_root}")
        resolved_root = raw_root.resolve()

        if scan_result is None:
            active_scan = RepositoryScanner(self.scan_config).scan(resolved_root)
        else:
            _validate_injected_scan_result(resolved_root, scan_result)
            active_scan = scan_result

        if git_metadata is None:
            git_meta = extract_git_metadata(
                resolved_root,
                timeout_seconds=self.git_timeout_seconds,
            )
        else:
            _validate_injected_git_metadata(git_metadata)
            git_meta = git_metadata

        file_fingerprints = compute_file_fingerprints(
            resolved_root,
            active_scan.files,
            self.scan_config,
            file_identities=active_scan.file_identities,
        )
        content_fingerprint = compute_content_fingerprint(file_fingerprints)

        repository = build_repository_entity(
            resolved_root,
            active_scan,
            git_meta,
            scanner_version=self.scanner_version,
        )
        directories, dir_edges = build_directory_hierarchy(
            repository,
            active_scan.files,
            commit_sha=git_meta.commit_sha,
            scanner_version=self.scanner_version,
        )
        configurations, dependencies, cfg_dep_edges = build_configurations_and_dependencies(
            repository=repository,
            directories=directories,
            config_files=active_scan.config_files,
            commit_sha=git_meta.commit_sha,
            scanner_version=self.scanner_version,
        )
        modules, symbols, mod_sym_edges = build_modules_and_symbols(
            repository=repository,
            directories=directories,
            discovered_files=active_scan.files,
            python_modules=active_scan.python_modules,
            excluded_manifest_paths={cfg.file_path for cfg in configurations},
            commit_sha=git_meta.commit_sha,
            scanner_version=self.scanner_version,
        )
        import_resolutions, imports_edges = resolve_imports(
            modules=modules,
            symbols=symbols,
            dependencies=dependencies,
            commit_sha=git_meta.commit_sha,
            scanner_version=self.scanner_version,
        )
        import_observations = [obs for mod in modules for obs in mod.import_observations]
        frameworks, framework_edges = build_frameworks(
            repository=repository,
            dependencies=dependencies,
            import_observations=import_observations,
            commit_sha=git_meta.commit_sha,
            scanner_version=self.scanner_version,
        )
        tests_edges = build_tests_edges(
            repo_root=resolved_root,
            modules=modules,
            symbols=symbols,
            import_observations=import_observations,
            import_resolutions=import_resolutions,
            file_identities=active_scan.file_identities,
            scan_config=self.scan_config,
            commit_sha=git_meta.commit_sha,
            scanner_version=self.scanner_version,
        )

        edges_by_id: Dict[str, KnowledgeEdge] = {}
        for batch in (
            dir_edges,
            cfg_dep_edges,
            mod_sym_edges,
            imports_edges,
            framework_edges,
            tests_edges,
        ):
            for edge in batch:
                if edge.id in edges_by_id:
                    raise SnapshotConsistencyError(
                        f"Duplicate KnowledgeEdge ID '{edge.id}' produced across builders"
                    )
                edges_by_id[edge.id] = edge

        ordered_edges = [edges_by_id[eid] for eid in sorted(edges_by_id.keys())]
        ordered_inventory = sorted(active_scan.files, key=lambda df: df.path)
        ordered_fingerprints = sorted(file_fingerprints, key=lambda fp: fp.file_path)

        snapshot_id = make_snapshot_id(
            repository.id,
            git_meta.commit_or_dirty,
            content_fingerprint,
            self.schema_version,
            self.scanner_version,
        )
        snapshot = RepositorySnapshot(
            id=snapshot_id,
            schema_version=self.schema_version,
            scanner_version=self.scanner_version,
            commit_sha=git_meta.commit_sha,
            content_fingerprint=content_fingerprint,
            repository=repository,
            directories=directories,
            configurations=configurations,
            dependencies=dependencies,
            frameworks=frameworks,
            modules=modules,
            symbols=symbols,
            file_inventory=ordered_inventory,
            file_fingerprints=ordered_fingerprints,
            import_resolutions=import_resolutions,
            edges=ordered_edges,
        )

        report = validate_repository_snapshot(
            snapshot,
            expected_commit_or_dirty=git_meta.commit_or_dirty,
            raise_on_error=validate,
        )
        return KnowledgeBuildResult(
            snapshot=snapshot,
            validation=report,
            scan_warnings=tuple(active_scan.warnings),
        )

    def build(
        self,
        repo_path: Union[str, Path],
        *,
        scan_result: Optional[RepositoryScanResult] = None,
        git_metadata: Optional[GitMetadata] = None,
        validate: bool = True,
    ) -> RepositorySnapshot:
        """Build, assemble, and optionally validate a RepositorySnapshot."""
        return self.build_with_report(
            repo_path,
            scan_result=scan_result,
            git_metadata=git_metadata,
            validate=validate,
        ).snapshot


def build_repository_snapshot(
    repo_path: Union[str, Path],
    *,
    scan_config: Optional[ScanConfig] = None,
    scan_result: Optional[RepositoryScanResult] = None,
    git_metadata: Optional[GitMetadata] = None,
    schema_version: str = SCHEMA_VERSION,
    scanner_version: str = DEFAULT_SCANNER_VERSION,
    git_timeout_seconds: float = 5.0,
    validate: bool = True,
) -> RepositorySnapshot:
    """Convenience entrypoint building a validated RepositorySnapshot from repo_path."""
    return KnowledgeGraphBuilder(
        scan_config=scan_config,
        schema_version=schema_version,
        scanner_version=scanner_version,
        git_timeout_seconds=git_timeout_seconds,
    ).build(
        repo_path,
        scan_result=scan_result,
        git_metadata=git_metadata,
        validate=validate,
    )
