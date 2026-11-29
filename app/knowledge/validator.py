"""Graph-level validation for assembled RepositorySnapshot objects (M2B.2f)."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Set, Tuple

from app.knowledge.fingerprints import compute_content_fingerprint
from app.knowledge.ids import (
    make_edge_id,
    make_import_resolution_id,
    make_snapshot_id,
)
from app.knowledge.schema import (
    ConfigurationEntity,
    DependencyEntity,
    DirectoryEntity,
    FrameworkEntity,
    ImportBinding,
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
from app.repository_scanner.models import DiscoveredFile

_SHA1_40_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA256_64_RE = re.compile(r"^[0-9a-f]{64}$")

_CONFIDENCE_RANK: Dict[Literal["high", "medium", "low"], int] = {
    "high": 0,
    "medium": 1,
    "low": 2,
}
_RELATION_PROVENANCE_CATEGORY: Dict[str, Literal["FACT", "INFERENCE"]] = {
    "CONTAINS": "FACT",
    "DEFINES": "FACT",
    "DECLARES": "FACT",
    "IMPORTS": "INFERENCE",
    "USES_FRAMEWORK": "INFERENCE",
    "TESTS": "INFERENCE",
}
_SKIPPED_STATUS_MAP: Dict[str, str] = {
    "exceeds_max_size": "skipped_oversized",
    "binary": "skipped_binary",
    "unreadable": "unreadable",
}


@dataclass(frozen=True)
class ValidationIssue:
    """Single structural error or non-fatal warning discovered during snapshot validation."""

    code: str
    severity: Literal["error", "warning"]
    message: str
    entity_ids: Tuple[str, ...] = ()
    file_paths: Tuple[str, ...] = ()


class GraphValidationError(ValueError):
    """Raised when an assembled RepositorySnapshot violates hard graph invariants."""

    def __init__(self, errors: Sequence[ValidationIssue]) -> None:
        self.errors: Tuple[ValidationIssue, ...] = tuple(errors)
        preview = "; ".join(f"[{e.code}] {e.message}" for e in self.errors[:5])
        if len(self.errors) > 5:
            preview = f"{preview}; ... (+{len(self.errors) - 5} more)"
        super().__init__(
            f"RepositorySnapshot failed graph validation with {len(self.errors)} error(s): {preview}"
        )


@dataclass(frozen=True)
class SnapshotValidationReport:
    """Result of validating a RepositorySnapshot."""

    is_valid: bool
    errors: Tuple[ValidationIssue, ...]
    warnings: Tuple[ValidationIssue, ...]


def _expected_local_name(obs: ImportObservation, binding: ImportBinding) -> str:
    """Compute Python local-scope binding name for one ImportBinding."""
    if obs.is_from_import:
        return binding.local_alias or binding.imported_name
    return binding.local_alias or binding.imported_name.split(".", 1)[0]


def _parent_rel_posix(rel_path: str) -> Optional[str]:
    """Return non-root parent directory relative POSIX path, or None if at repository root."""
    parent = PurePosixPath(rel_path).parent.as_posix()
    return None if parent in ("", ".") else parent


@dataclass
class _SnapshotIndex:
    """Cross-collection index built during validation."""

    node_kinds: Dict[str, str]
    fact_ids: Set[str]
    dir_by_id: Dict[str, DirectoryEntity]
    dir_by_path: Dict[str, DirectoryEntity]
    cfg_by_id: Dict[str, ConfigurationEntity]
    cfg_by_path: Dict[str, ConfigurationEntity]
    dep_by_id: Dict[str, DependencyEntity]
    fw_by_id: Dict[str, FrameworkEntity]
    mod_by_id: Dict[str, ModuleEntity]
    mod_by_path: Dict[str, ModuleEntity]
    sym_by_id: Dict[str, SymbolEntity]
    obs_by_id: Dict[str, ImportObservation]
    obs_owner_mod_id: Dict[str, str]
    res_by_id: Dict[str, ImportResolution]


def _collect_error(
    errors: List[ValidationIssue],
    code: str,
    message: str,
    *,
    entity_ids: Sequence[str] = (),
    file_paths: Sequence[str] = (),
) -> None:
    errors.append(
        ValidationIssue(
            code=code,
            severity="error",
            message=message,
            entity_ids=tuple(entity_ids),
            file_paths=tuple(file_paths),
        )
    )


def _collect_warning(
    warnings: List[ValidationIssue],
    code: str,
    message: str,
    *,
    entity_ids: Sequence[str] = (),
    file_paths: Sequence[str] = (),
) -> None:
    warnings.append(
        ValidationIssue(
            code=code,
            severity="warning",
            message=message,
            entity_ids=tuple(entity_ids),
            file_paths=tuple(file_paths),
        )
    )


def _check_provenance_stamp(
    errors: List[ValidationIssue],
    provenance: Any,
    expected_commit_sha: Optional[str],
    expected_scanner_version: str,
    subject_id: str,
) -> None:
    if provenance.commit_sha != expected_commit_sha:
        _collect_error(
            errors,
            "provenance_commit_sha_mismatch",
            f"Provenance commit_sha {provenance.commit_sha!r} on '{subject_id}' does not match snapshot commit_sha {expected_commit_sha!r}",
            entity_ids=(subject_id,),
        )
    if provenance.scanner_version != expected_scanner_version:
        _collect_error(
            errors,
            "provenance_scanner_version_mismatch",
            f"Provenance scanner_version {provenance.scanner_version!r} on '{subject_id}' does not match snapshot scanner_version {expected_scanner_version!r}",
            entity_ids=(subject_id,),
        )


def _validate_envelope(
    snapshot: RepositorySnapshot,
    expected_commit_or_dirty: Optional[str],
    errors: List[ValidationIssue],
) -> Optional[str]:
    repo = snapshot.repository
    expected_fp = compute_content_fingerprint(snapshot.file_fingerprints)
    if snapshot.content_fingerprint != expected_fp:
        _collect_error(
            errors,
            "content_fingerprint_mismatch",
            f"Snapshot content_fingerprint {snapshot.content_fingerprint!r} does not match computed {expected_fp!r}",
            entity_ids=(snapshot.id,),
        )

    if snapshot.commit_sha != repo.commit_sha:
        _collect_error(
            errors,
            "snapshot_commit_sha_mismatch",
            f"Snapshot commit_sha {snapshot.commit_sha!r} does not match repository.commit_sha {repo.commit_sha!r}",
            entity_ids=(snapshot.id, repo.id),
        )

    _check_provenance_stamp(
        errors,
        repo.provenance,
        snapshot.commit_sha,
        snapshot.scanner_version,
        repo.id,
    )

    prefix = f"snap:{repo.id}:"
    suffix = f":{snapshot.content_fingerprint}:{snapshot.schema_version}:{snapshot.scanner_version}"
    parsed_token: Optional[str] = None

    if expected_commit_or_dirty is not None:
        expected_id = make_snapshot_id(
            repo.id,
            expected_commit_or_dirty,
            snapshot.content_fingerprint,
            snapshot.schema_version,
            snapshot.scanner_version,
        )
        if snapshot.id != expected_id:
            _collect_error(
                errors,
                "invalid_snapshot_id",
                f"Snapshot id {snapshot.id!r} does not match expected {expected_id!r}",
                entity_ids=(snapshot.id,),
            )
        if expected_commit_or_dirty == "nogit":
            if snapshot.commit_sha is not None:
                _collect_error(
                    errors,
                    "invalid_snapshot_id",
                    "commit_or_dirty='nogit' requires snapshot.commit_sha to be None",
                    entity_ids=(snapshot.id,),
                )
        elif expected_commit_or_dirty != "dirty" and expected_commit_or_dirty != snapshot.commit_sha:
            _collect_error(
                errors,
                "invalid_snapshot_id",
                f"commit_or_dirty {expected_commit_or_dirty!r} does not match snapshot.commit_sha {snapshot.commit_sha!r}",
                entity_ids=(snapshot.id,),
            )
        parsed_token = expected_commit_or_dirty
    else:
        if not (snapshot.id.startswith(prefix) and snapshot.id.endswith(suffix)) or len(snapshot.id) <= len(prefix) + len(suffix):
            _collect_error(
                errors,
                "invalid_snapshot_id",
                f"Snapshot id {snapshot.id!r} does not match canonical snap:<repo_id>:<commit_or_dirty>:<fingerprint>:<schema>:<scanner> format",
                entity_ids=(snapshot.id,),
            )
        else:
            parsed_token = snapshot.id[len(prefix) : len(snapshot.id) - len(suffix)]
            if parsed_token == "nogit":
                if snapshot.commit_sha is not None:
                    _collect_error(
                        errors,
                        "invalid_snapshot_id",
                        "Snapshot id with 'nogit' token cannot carry a non-None commit_sha",
                        entity_ids=(snapshot.id,),
                    )
            elif parsed_token != "dirty":
                if not _SHA1_40_RE.fullmatch(parsed_token) or parsed_token != snapshot.commit_sha:
                    _collect_error(
                        errors,
                        "invalid_snapshot_id",
                        f"Snapshot id token {parsed_token!r} must be 'nogit', 'dirty', or match commit_sha {snapshot.commit_sha!r}",
                        entity_ids=(snapshot.id,),
                    )

    return parsed_token


def _index_and_check_entities(
    snapshot: RepositorySnapshot,
    errors: List[ValidationIssue],
) -> _SnapshotIndex:
    repo = snapshot.repository
    node_kinds: Dict[str, str] = {repo.id: "Repository"}
    fact_ids: Set[str] = {repo.id}

    def register_node(entity_id: str, kind: str, repo_id: str, provenance: Any, *, is_fact: bool) -> None:
        if entity_id in node_kinds:
            _collect_error(
                errors,
                "duplicate_entity_id",
                f"Duplicate entity ID '{entity_id}' ({kind} collides with {node_kinds[entity_id]})",
                entity_ids=(entity_id,),
            )
        else:
            node_kinds[entity_id] = kind
        if is_fact:
            fact_ids.add(entity_id)
        if repo_id != repo.id:
            _collect_error(
                errors,
                "repo_ownership_mismatch",
                f"{kind} '{entity_id}' has repo_id={repo_id!r}, expected {repo.id!r}",
                entity_ids=(entity_id, repo.id),
            )
        _check_provenance_stamp(
            errors,
            provenance,
            snapshot.commit_sha,
            snapshot.scanner_version,
            entity_id,
        )

    dir_by_id: Dict[str, DirectoryEntity] = {}
    dir_by_path: Dict[str, DirectoryEntity] = {}
    for d in snapshot.directories:
        register_node(d.id, "Directory", d.repo_id, d.provenance, is_fact=True)
        dir_by_id[d.id] = d
        if d.path in dir_by_path:
            _collect_error(
                errors,
                "duplicate_directory_path",
                f"Duplicate DirectoryEntity path '{d.path}'",
                entity_ids=(d.id,),
                file_paths=(d.path,),
            )
        dir_by_path[d.path] = d

    cfg_by_id: Dict[str, ConfigurationEntity] = {}
    cfg_by_path: Dict[str, ConfigurationEntity] = {}
    for c in snapshot.configurations:
        register_node(c.id, "Configuration", c.repo_id, c.provenance, is_fact=True)
        cfg_by_id[c.id] = c
        if c.file_path in cfg_by_path:
            _collect_error(
                errors,
                "duplicate_configuration_path",
                f"Duplicate ConfigurationEntity file_path '{c.file_path}'",
                entity_ids=(c.id,),
                file_paths=(c.file_path,),
            )
        cfg_by_path[c.file_path] = c

    dep_by_id: Dict[str, DependencyEntity] = {}
    for dep in snapshot.dependencies:
        register_node(dep.id, "Dependency", dep.repo_id, dep.provenance, is_fact=True)
        dep_by_id[dep.id] = dep

    fw_by_id: Dict[str, FrameworkEntity] = {}
    for fw in snapshot.frameworks:
        register_node(fw.id, "Framework", fw.repo_id, fw.provenance, is_fact=False)
        fw_by_id[fw.id] = fw

    mod_by_id: Dict[str, ModuleEntity] = {}
    mod_by_path: Dict[str, ModuleEntity] = {}
    obs_by_id: Dict[str, ImportObservation] = {}
    obs_owner_mod_id: Dict[str, str] = {}
    for m in snapshot.modules:
        register_node(m.id, "Module", m.repo_id, m.provenance, is_fact=True)
        mod_by_id[m.id] = m
        if m.file_path in mod_by_path:
            _collect_error(
                errors,
                "duplicate_module_path",
                f"Duplicate ModuleEntity file_path '{m.file_path}'",
                entity_ids=(m.id,),
                file_paths=(m.file_path,),
            )
        mod_by_path[m.file_path] = m

        for obs in m.import_observations:
            if obs.id in obs_by_id:
                _collect_error(
                    errors,
                    "duplicate_import_observation_id",
                    f"Duplicate ImportObservation ID '{obs.id}'",
                    entity_ids=(obs.id, m.id),
                    file_paths=(m.file_path,),
                )
            else:
                obs_by_id[obs.id] = obs
                obs_owner_mod_id[obs.id] = m.id
                fact_ids.add(obs.id)
            _check_provenance_stamp(
                errors,
                obs.provenance,
                snapshot.commit_sha,
                snapshot.scanner_version,
                obs.id,
            )
            if obs.provenance.source_file != m.file_path:
                _collect_error(
                    errors,
                    "observation_source_file_mismatch",
                    f"ImportObservation '{obs.id}' provenance.source_file {obs.provenance.source_file!r} != module file_path {m.file_path!r}",
                    entity_ids=(obs.id, m.id),
                    file_paths=(m.file_path,),
                )

    sym_by_id: Dict[str, SymbolEntity] = {}
    for sym in snapshot.symbols:
        register_node(sym.id, "Symbol", sym.repo_id, sym.provenance, is_fact=True)
        sym_by_id[sym.id] = sym

    res_by_id: Dict[str, ImportResolution] = {}
    seen_res_keys: Set[Tuple[str, int]] = set()
    for res in snapshot.import_resolutions:
        if res.resolution_id in res_by_id:
            _collect_error(
                errors,
                "duplicate_import_resolution_id",
                f"Duplicate ImportResolution resolution_id '{res.resolution_id}'",
                entity_ids=(res.resolution_id,),
            )
        else:
            res_by_id[res.resolution_id] = res
        key = (res.observation_id, res.binding_ordinal)
        if key in seen_res_keys:
            _collect_error(
                errors,
                "duplicate_import_resolution_key",
                f"Duplicate ImportResolution for observation '{res.observation_id}' ordinal {res.binding_ordinal}",
                entity_ids=(res.resolution_id, res.observation_id),
            )
        seen_res_keys.add(key)

        expected_res_id = make_import_resolution_id(res.observation_id, res.binding_ordinal)
        if res.resolution_id != expected_res_id:
            _collect_error(
                errors,
                "non_canonical_resolution_id",
                f"ImportResolution '{res.resolution_id}' does not match canonical '{expected_res_id}'",
                entity_ids=(res.resolution_id,),
            )
        _check_provenance_stamp(
            errors,
            res.provenance,
            snapshot.commit_sha,
            snapshot.scanner_version,
            res.resolution_id,
        )

    return _SnapshotIndex(
        node_kinds=node_kinds,
        fact_ids=fact_ids,
        dir_by_id=dir_by_id,
        dir_by_path=dir_by_path,
        cfg_by_id=cfg_by_id,
        cfg_by_path=cfg_by_path,
        dep_by_id=dep_by_id,
        fw_by_id=fw_by_id,
        mod_by_id=mod_by_id,
        mod_by_path=mod_by_path,
        sym_by_id=sym_by_id,
        obs_by_id=obs_by_id,
        obs_owner_mod_id=obs_owner_mod_id,
        res_by_id=res_by_id,
    )


def _validate_inventory_and_fingerprints(
    snapshot: RepositorySnapshot,
    idx: _SnapshotIndex,
    errors: List[ValidationIssue],
) -> None:
    inv_by_path: Dict[str, DiscoveredFile] = {}
    for df in snapshot.file_inventory:
        if df.path in inv_by_path:
            _collect_error(
                errors,
                "duplicate_inventory_path",
                f"Duplicate file_inventory path '{df.path}'",
                file_paths=(df.path,),
            )
        inv_by_path[df.path] = df

    fp_by_path: Dict[str, Any] = {}
    for fp in snapshot.file_fingerprints:
        if fp.file_path in fp_by_path:
            _collect_error(
                errors,
                "duplicate_fingerprint_path",
                f"Duplicate file_fingerprints path '{fp.file_path}'",
                file_paths=(fp.file_path,),
            )
        fp_by_path[fp.file_path] = fp

    missing_fps = sorted(set(inv_by_path.keys()) - set(fp_by_path.keys()))
    extra_fps = sorted(set(fp_by_path.keys()) - set(inv_by_path.keys()))
    if missing_fps:
        _collect_error(
            errors,
            "missing_file_fingerprints",
            f"Discovered files missing FileFingerprint records: {missing_fps}",
            file_paths=missing_fps,
        )
    if extra_fps:
        _collect_error(
            errors,
            "orphan_file_fingerprints",
            f"FileFingerprint records not present in file_inventory: {extra_fps}",
            file_paths=extra_fps,
        )

    for path in sorted(set(inv_by_path.keys()) & set(fp_by_path.keys())):
        df = inv_by_path[path]
        fp = fp_by_path[path]
        if fp.size_bytes != df.size_bytes:
            _collect_error(
                errors,
                "fingerprint_size_mismatch",
                f"Fingerprint size ({fp.size_bytes}) != discovered size ({df.size_bytes}) for '{path}'",
                file_paths=(path,),
            )
        expected_status = (
            "hashed"
            if df.skipped_reason is None
            else _SKIPPED_STATUS_MAP.get(df.skipped_reason, "unreadable")
        )
        if fp.content_status != expected_status:
            _collect_error(
                errors,
                "fingerprint_status_mismatch",
                f"Fingerprint content_status {fp.content_status!r} != expected {expected_status!r} for '{path}'",
                file_paths=(path,),
            )

    overlap_paths = sorted(set(idx.cfg_by_path.keys()) & set(idx.mod_by_path.keys()))
    if overlap_paths:
        _collect_error(
            errors,
            "manifest_module_overlap",
            f"Files cannot appear as both ConfigurationEntity and ModuleEntity: {overlap_paths}",
            file_paths=overlap_paths,
        )

    for cfg in snapshot.configurations:
        if cfg.file_path not in inv_by_path:
            _collect_error(
                errors,
                "missing_configuration_inventory_entry",
                f"Configuration '{cfg.id}' file_path '{cfg.file_path}' is absent from file_inventory",
                entity_ids=(cfg.id,),
                file_paths=(cfg.file_path,),
            )

    for mod in snapshot.modules:
        df = inv_by_path.get(mod.file_path)
        if df is None:
            _collect_error(
                errors,
                "missing_module_inventory_entry",
                f"Module '{mod.id}' file_path '{mod.file_path}' is absent from file_inventory",
                entity_ids=(mod.id,),
                file_paths=(mod.file_path,),
            )
        elif df.skipped_reason is not None or df.extension != ".py":
            _collect_error(
                errors,
                "ineligible_module_file",
                f"Module '{mod.id}' corresponds to ineligible DiscoveredFile '{mod.file_path}' (extension={df.extension!r}, skipped_reason={df.skipped_reason!r})",
                entity_ids=(mod.id,),
                file_paths=(mod.file_path,),
            )


def _validate_referential_integrity(
    snapshot: RepositorySnapshot,
    idx: _SnapshotIndex,
    errors: List[ValidationIssue],
) -> None:
    # Directory hierarchy references and acyclicity
    for d in snapshot.directories:
        expected_parent_rel = _parent_rel_posix(d.path)
        if expected_parent_rel is None:
            if d.parent_dir_id is not None:
                _collect_error(
                    errors,
                    "invalid_directory_parent",
                    f"Top-level DirectoryEntity '{d.id}' must have parent_dir_id=None",
                    entity_ids=(d.id,),
                    file_paths=(d.path,),
                )
        else:
            parent = idx.dir_by_path.get(expected_parent_rel)
            if parent is None:
                _collect_error(
                    errors,
                    "missing_parent_directory",
                    f"DirectoryEntity '{d.id}' missing ancestor DirectoryEntity for '{expected_parent_rel}'",
                    entity_ids=(d.id,),
                    file_paths=(d.path,),
                )
            elif d.parent_dir_id != parent.id:
                _collect_error(
                    errors,
                    "invalid_directory_parent",
                    f"DirectoryEntity '{d.id}' has parent_dir_id={d.parent_dir_id!r}, expected {parent.id!r}",
                    entity_ids=(d.id, parent.id),
                    file_paths=(d.path,),
                )

    for d in snapshot.directories:
        seen_chain: Set[str] = set()
        cur: Optional[DirectoryEntity] = d
        while cur is not None:
            if cur.id in seen_chain:
                _collect_error(
                    errors,
                    "directory_parent_cycle",
                    f"Cycle detected in DirectoryEntity.parent_dir_id involving '{cur.id}'",
                    entity_ids=(cur.id,),
                )
                break
            seen_chain.add(cur.id)
            if cur.parent_dir_id is None:
                break
            cur = idx.dir_by_id.get(cur.parent_dir_id)

    # Module -> Directory references
    for mod in snapshot.modules:
        expected_parent_rel = _parent_rel_posix(mod.file_path)
        if expected_parent_rel is None:
            if mod.directory_id is not None:
                _collect_error(
                    errors,
                    "invalid_module_directory",
                    f"Root-level module '{mod.id}' must have directory_id=None",
                    entity_ids=(mod.id,),
                    file_paths=(mod.file_path,),
                )
        else:
            parent_dir = idx.dir_by_path.get(expected_parent_rel)
            if parent_dir is None or mod.directory_id != parent_dir.id:
                _collect_error(
                    errors,
                    "invalid_module_directory",
                    f"Module '{mod.id}' directory_id={mod.directory_id!r} does not match directory '{expected_parent_rel}'",
                    entity_ids=(mod.id,),
                    file_paths=(mod.file_path,),
                )

    # Symbol -> Module & Symbol -> Parent Symbol
    for sym in snapshot.symbols:
        owner_mod = idx.mod_by_id.get(sym.module_id)
        if owner_mod is None:
            _collect_error(
                errors,
                "dangling_symbol_module",
                f"Symbol '{sym.id}' references missing module_id '{sym.module_id}'",
                entity_ids=(sym.id, sym.module_id),
            )
        elif sym.roles and not owner_mod.is_test_file:
            _collect_error(
                errors,
                "non_test_module_symbol_roles",
                f"Symbol '{sym.id}' carries test roles {sym.roles} inside non-test module '{owner_mod.id}'",
                entity_ids=(sym.id, owner_mod.id),
            )

        if sym.parent_symbol_id is not None:
            parent_sym = idx.sym_by_id.get(sym.parent_symbol_id)
            if parent_sym is None:
                _collect_error(
                    errors,
                    "dangling_parent_symbol",
                    f"Symbol '{sym.id}' references missing parent_symbol_id '{sym.parent_symbol_id}'",
                    entity_ids=(sym.id, sym.parent_symbol_id),
                )
            elif parent_sym.module_id != sym.module_id:
                _collect_error(
                    errors,
                    "cross_module_parent_symbol",
                    f"Symbol '{sym.id}' parent_symbol_id '{parent_sym.id}' belongs to different module '{parent_sym.module_id}'",
                    entity_ids=(sym.id, parent_sym.id),
                )

    for sym in snapshot.symbols:
        seen_syms: Set[str] = set()
        cur_sym: Optional[SymbolEntity] = sym
        while cur_sym is not None:
            if cur_sym.id in seen_syms:
                _collect_error(
                    errors,
                    "symbol_parent_cycle",
                    f"Cycle detected in SymbolEntity.parent_symbol_id involving '{cur_sym.id}'",
                    entity_ids=(cur_sym.id,),
                )
                break
            seen_syms.add(cur_sym.id)
            if cur_sym.parent_symbol_id is None:
                break
            cur_sym = idx.sym_by_id.get(cur_sym.parent_symbol_id)

    # ImportResolution references
    for res in snapshot.import_resolutions:
        _check_supporting_facts(errors, res.provenance, idx.fact_ids, res.resolution_id)
        obs = idx.obs_by_id.get(res.observation_id)
        if obs is None:
            _collect_error(
                errors,
                "dangling_import_observation",
                f"ImportResolution '{res.resolution_id}' references missing observation '{res.observation_id}'",
                entity_ids=(res.resolution_id, res.observation_id),
            )
        else:
            if res.binding_ordinal >= len(obs.bindings):
                _collect_error(
                    errors,
                    "invalid_binding_ordinal",
                    f"ImportResolution '{res.resolution_id}' binding_ordinal {res.binding_ordinal} out of bounds for '{obs.id}'",
                    entity_ids=(res.resolution_id, obs.id),
                )
            else:
                binding = obs.bindings[res.binding_ordinal]
                if res.imported_name != binding.imported_name or res.local_alias != binding.local_alias:
                    _collect_error(
                        errors,
                        "resolution_binding_mismatch",
                        f"ImportResolution '{res.resolution_id}' binding fields do not match observation '{obs.id}'[{res.binding_ordinal}]",
                        entity_ids=(res.resolution_id, obs.id),
                    )
                expected_local = _expected_local_name(obs, binding)
                if res.local_name != expected_local:
                    _collect_error(
                        errors,
                        "resolution_local_name_mismatch",
                        f"ImportResolution '{res.resolution_id}' local_name={res.local_name!r}, expected {expected_local!r}",
                        entity_ids=(res.resolution_id, obs.id),
                    )

        if res.target_kind == "internal_module":
            if res.target_id not in idx.mod_by_id:
                _collect_error(
                    errors,
                    "dangling_resolution_target",
                    f"ImportResolution '{res.resolution_id}' target_id {res.target_id!r} not found in modules",
                    entity_ids=(res.resolution_id,),
                )
            elif res.resolved_symbol_id is not None:
                target_sym = idx.sym_by_id.get(res.resolved_symbol_id)
                if target_sym is None or target_sym.module_id != res.target_id:
                    _collect_error(
                        errors,
                        "dangling_resolved_symbol",
                        f"ImportResolution '{res.resolution_id}' resolved_symbol_id {res.resolved_symbol_id!r} invalid for module {res.target_id!r}",
                        entity_ids=(res.resolution_id,),
                    )
        elif res.target_kind == "external_dependency":
            dep = idx.dep_by_id.get(res.target_id or "")
            if dep is None or dep.ecosystem != "python":
                _collect_error(
                    errors,
                    "dangling_resolution_target",
                    f"ImportResolution '{res.resolution_id}' target_id {res.target_id!r} is not a Python DependencyEntity",
                    entity_ids=(res.resolution_id,),
                )
        elif res.target_kind == "ambiguous":
            for cand_id in res.candidate_target_ids:
                if cand_id not in idx.dep_by_id and cand_id not in idx.mod_by_id:
                    _collect_error(
                        errors,
                        "dangling_ambiguous_candidate",
                        f"ImportResolution '{res.resolution_id}' candidate_target_id '{cand_id}' not found in snapshot",
                        entity_ids=(res.resolution_id, cand_id),
                    )

    expected_res_keys: Set[Tuple[str, int]] = {
        (obs.id, binding.binding_ordinal)
        for obs in idx.obs_by_id.values()
        for binding in obs.bindings
    }
    actual_res_keys: Set[Tuple[str, int]] = {
        (res.observation_id, res.binding_ordinal)
        for res in snapshot.import_resolutions
    }
    for obs_id, ordinal in sorted(expected_res_keys - actual_res_keys):
        _collect_error(
            errors,
            "missing_import_resolution",
            f"Missing ImportResolution for observation '{obs_id}' binding_ordinal {ordinal}",
            entity_ids=(obs_id,),
        )
    for obs_id, ordinal in sorted(actual_res_keys - expected_res_keys):
        _collect_error(
            errors,
            "unexpected_import_resolution",
            f"Unexpected ImportResolution for observation '{obs_id}' binding_ordinal {ordinal}",
            entity_ids=(obs_id,),
        )

    for fw in snapshot.frameworks:
        _check_supporting_facts(errors, fw.provenance, idx.fact_ids, fw.id)

    for dep in snapshot.dependencies:
        for spec in dep.specifiers:
            if spec.source_file not in idx.cfg_by_path:
                _collect_error(
                    errors,
                    "dangling_dependency_specifier_manifest",
                    f"Dependency '{dep.id}' specifier source_file '{spec.source_file}' has no ConfigurationEntity",
                    entity_ids=(dep.id,),
                    file_paths=(spec.source_file,),
                )


def _check_supporting_facts(
    errors: List[ValidationIssue],
    provenance: InferenceProvenance,
    fact_ids: Set[str],
    owner_id: str,
) -> None:
    for fid in provenance.supporting_fact_ids:
        if fid not in fact_ids:
            _collect_error(
                errors,
                "invalid_supporting_fact_id",
                f"InferenceProvenance on '{owner_id}' references unknown or non-FACT ID '{fid}'",
                entity_ids=(owner_id, fid),
            )


def _validate_edges_and_parity(
    snapshot: RepositorySnapshot,
    idx: _SnapshotIndex,
    errors: List[ValidationIssue],
) -> None:
    seen_edge_ids: Set[str] = set()
    seen_logical_keys: Set[Tuple[str, ...]] = set()

    actual_contains: Dict[Tuple[str, str], KnowledgeEdge] = {}
    actual_defines: Dict[Tuple[str, str], KnowledgeEdge] = {}
    actual_declares: Dict[Tuple[str, str], KnowledgeEdge] = {}
    actual_imports: Dict[Tuple[str, str, str], KnowledgeEdge] = {}
    actual_uses_fw: Dict[Tuple[str, str], KnowledgeEdge] = {}

    for edge in snapshot.edges:
        if edge.id in seen_edge_ids:
            _collect_error(
                errors,
                "duplicate_edge_id",
                f"Duplicate KnowledgeEdge ID '{edge.id}'",
                entity_ids=(edge.id,),
            )
        seen_edge_ids.add(edge.id)

        expected_cat = _RELATION_PROVENANCE_CATEGORY.get(edge.relation_type)
        if expected_cat != edge.provenance.category:
            _collect_error(
                errors,
                "edge_provenance_category_mismatch",
                f"Edge '{edge.id}' ({edge.relation_type}) has provenance.category={edge.provenance.category!r}, expected {expected_cat!r}",
                entity_ids=(edge.id,),
            )
        _check_provenance_stamp(
            errors,
            edge.provenance,
            snapshot.commit_sha,
            snapshot.scanner_version,
            edge.id,
        )
        if isinstance(edge.provenance, InferenceProvenance):
            _check_supporting_facts(errors, edge.provenance, idx.fact_ids, edge.id)

        obs_arg = edge.metadata.get("observation_id") if edge.relation_type == "IMPORTS" else None
        try:
            canonical_id = make_edge_id(
                edge.relation_type,
                edge.source_id,
                edge.target_id,
                observation_id=obs_arg if isinstance(obs_arg, str) and obs_arg else None,
            )
        except ValueError:
            canonical_id = None

        if canonical_id is None or edge.id != canonical_id:
            _collect_error(
                errors,
                "non_canonical_edge_id",
                f"Edge '{edge.id}' does not match canonical edge ID {canonical_id!r}",
                entity_ids=(edge.id,),
            )

        logical_key: Tuple[str, ...]
        if edge.relation_type == "IMPORTS":
            logical_key = (edge.relation_type, edge.source_id, edge.target_id, str(obs_arg))
        else:
            logical_key = (edge.relation_type, edge.source_id, edge.target_id)
        if logical_key in seen_logical_keys:
            _collect_error(
                errors,
                "duplicate_edge",
                f"Duplicate logical relationship {logical_key}",
                entity_ids=(edge.id,),
            )
        seen_logical_keys.add(logical_key)

        src_kind = idx.node_kinds.get(edge.source_id)
        tgt_kind = idx.node_kinds.get(edge.target_id)
        if src_kind is None or tgt_kind is None:
            _collect_error(
                errors,
                "dangling_edge_endpoint",
                f"Edge '{edge.id}' has missing endpoint (source_exists={src_kind is not None}, target_exists={tgt_kind is not None})",
                entity_ids=(edge.id, edge.source_id, edge.target_id),
            )
            continue

        if edge.relation_type == "CONTAINS":
            _validate_contains_edge(edge, src_kind, tgt_kind, errors)
            actual_contains[(edge.source_id, edge.target_id)] = edge
        elif edge.relation_type == "DEFINES":
            _validate_defines_edge(edge, src_kind, tgt_kind, idx, errors)
            actual_defines[(edge.source_id, edge.target_id)] = edge
        elif edge.relation_type == "DECLARES":
            _validate_declares_edge(edge, src_kind, tgt_kind, idx, errors)
            actual_declares[(edge.source_id, edge.target_id)] = edge
        elif edge.relation_type == "IMPORTS":
            obs_id = edge.metadata.get("observation_id")
            if isinstance(obs_id, str):
                actual_imports[(edge.source_id, edge.target_id, obs_id)] = edge
        elif edge.relation_type == "USES_FRAMEWORK":
            _validate_uses_framework_edge(snapshot, edge, src_kind, tgt_kind, idx, errors)
            actual_uses_fw[(edge.source_id, edge.target_id)] = edge
        elif edge.relation_type == "TESTS":
            _validate_tests_edge(edge, src_kind, tgt_kind, idx, errors)

    _check_contains_parity(snapshot, idx, actual_contains, errors)
    _check_defines_parity(snapshot, actual_defines, errors)
    _check_declares_parity(snapshot, idx, actual_declares, errors)
    _check_imports_edges_and_parity(snapshot, idx, actual_imports, errors)
    _check_uses_framework_parity(snapshot, actual_uses_fw, errors)


def _validate_contains_edge(
    edge: KnowledgeEdge,
    src_kind: str,
    tgt_kind: str,
    errors: List[ValidationIssue],
) -> None:
    if src_kind not in ("Repository", "Directory") or tgt_kind not in ("Directory", "Module", "Configuration"):
        _collect_error(
            errors,
            "invalid_edge_endpoint_type",
            f"CONTAINS edge '{edge.id}' invalid endpoint types {src_kind} -> {tgt_kind}",
            entity_ids=(edge.id,),
        )
    path_val = edge.metadata.get("path")
    if not isinstance(path_val, str) or not path_val:
        _collect_error(
            errors,
            "invalid_contains_metadata",
            f"CONTAINS edge '{edge.id}' must include non-empty string metadata['path']",
            entity_ids=(edge.id,),
        )


def _validate_defines_edge(
    edge: KnowledgeEdge,
    src_kind: str,
    tgt_kind: str,
    idx: _SnapshotIndex,
    errors: List[ValidationIssue],
) -> None:
    if src_kind != "Module" or tgt_kind != "Symbol":
        _collect_error(
            errors,
            "invalid_edge_endpoint_type",
            f"DEFINES edge '{edge.id}' invalid endpoint types {src_kind} -> {tgt_kind}",
            entity_ids=(edge.id,),
        )
        return
    sym = idx.sym_by_id[edge.target_id]
    if sym.module_id != edge.source_id:
        _collect_error(
            errors,
            "defines_module_mismatch",
            f"DEFINES edge '{edge.id}' source '{edge.source_id}' != symbol.module_id '{sym.module_id}'",
            entity_ids=(edge.id, sym.id),
        )
    if (
        edge.metadata.get("kind") != sym.kind
        or edge.metadata.get("start_line") != sym.start_line
        or edge.metadata.get("end_line") != sym.end_line
    ):
        _collect_error(
            errors,
            "invalid_defines_metadata",
            f"DEFINES edge '{edge.id}' metadata does not match symbol '{sym.id}' kind/line span",
            entity_ids=(edge.id, sym.id),
        )


def _validate_declares_edge(
    edge: KnowledgeEdge,
    src_kind: str,
    tgt_kind: str,
    idx: _SnapshotIndex,
    errors: List[ValidationIssue],
) -> None:
    if src_kind != "Configuration" or tgt_kind != "Dependency":
        _collect_error(
            errors,
            "invalid_edge_endpoint_type",
            f"DECLARES edge '{edge.id}' invalid endpoint types {src_kind} -> {tgt_kind}",
            entity_ids=(edge.id,),
        )
        return
    raw_decls = edge.metadata.get("declarations")
    if not isinstance(raw_decls, list) or not raw_decls:
        _collect_error(
            errors,
            "invalid_declares_metadata",
            f"DECLARES edge '{edge.id}' must carry non-empty list metadata['declarations']",
            entity_ids=(edge.id,),
        )


def _validate_uses_framework_edge(
    snapshot: RepositorySnapshot,
    edge: KnowledgeEdge,
    src_kind: str,
    tgt_kind: str,
    idx: _SnapshotIndex,
    errors: List[ValidationIssue],
) -> None:
    if src_kind != "Repository" or tgt_kind != "Framework" or edge.source_id != snapshot.repository.id:
        _collect_error(
            errors,
            "invalid_edge_endpoint_type",
            f"USES_FRAMEWORK edge '{edge.id}' invalid endpoint types {src_kind} -> {tgt_kind}",
            entity_ids=(edge.id,),
        )
        return
    if edge.metadata != {}:
        _collect_error(
            errors,
            "invalid_uses_framework_metadata",
            f"USES_FRAMEWORK edge '{edge.id}' must have empty metadata={{}}, got {edge.metadata!r}",
            entity_ids=(edge.id,),
        )
    fw = idx.fw_by_id[edge.target_id]
    if edge.provenance != fw.provenance:
        _collect_error(
            errors,
            "uses_framework_provenance_mismatch",
            f"USES_FRAMEWORK edge '{edge.id}' provenance does not match target FrameworkEntity '{fw.id}'",
            entity_ids=(edge.id, fw.id),
        )


def _validate_tests_edge(
    edge: KnowledgeEdge,
    src_kind: str,
    tgt_kind: str,
    idx: _SnapshotIndex,
    errors: List[ValidationIssue],
) -> None:
    if src_kind != "Symbol" or tgt_kind not in ("Symbol", "Module"):
        _collect_error(
            errors,
            "invalid_edge_endpoint_type",
            f"TESTS edge '{edge.id}' invalid endpoint types {src_kind} -> {tgt_kind}",
            entity_ids=(edge.id,),
        )
        return

    src_sym = idx.sym_by_id[edge.source_id]
    if "test_case" not in src_sym.roles:
        _collect_error(
            errors,
            "tests_edge_source_not_test_case",
            f"TESTS edge '{edge.id}' source symbol '{src_sym.id}' does not have role 'test_case'",
            entity_ids=(edge.id, src_sym.id),
        )

    raw_records = edge.metadata.get("evidence_records")
    if not isinstance(raw_records, list) or not raw_records:
        _collect_error(
            errors,
            "missing_test_evidence_records",
            f"TESTS edge '{edge.id}' must contain non-empty metadata['evidence_records']",
            entity_ids=(edge.id,),
        )
        return

    records: List[TestEvidenceRecord] = []
    for raw_rec in raw_records:
        if isinstance(raw_rec, TestEvidenceRecord):
            records.append(raw_rec)
        else:
            try:
                records.append(TestEvidenceRecord.model_validate(raw_rec))
            except Exception as exc:
                _collect_error(
                    errors,
                    "invalid_test_evidence_record",
                    f"TESTS edge '{edge.id}' contains invalid TestEvidenceRecord: {exc}",
                    entity_ids=(edge.id,),
                )
    if not records:
        return
    seen_record_keys: Set[Tuple[str, str, str, Tuple[str, ...]]] = set()
    sort_keys: List[Tuple[int, str, str, Tuple[str, ...]]] = []

    for rec in records:
        rec_key = (
            rec.evidence_type,
            rec.import_observation_id,
            rec.rule,
            tuple(rec.supporting_fact_ids),
        )
        if rec_key in seen_record_keys:
            _collect_error(
                errors,
                "duplicate_test_evidence_record",
                f"TESTS edge '{edge.id}' contains duplicate TestEvidenceRecord {rec_key}",
                entity_ids=(edge.id,),
            )
        seen_record_keys.add(rec_key)
        sort_keys.append(
            (
                _CONFIDENCE_RANK[rec.confidence],
                rec.evidence_type,
                rec.import_observation_id,
                tuple(rec.supporting_fact_ids),
            )
        )

        obs_owner = idx.obs_owner_mod_id.get(rec.import_observation_id)
        if obs_owner is None or obs_owner != src_sym.module_id:
            _collect_error(
                errors,
                "invalid_test_evidence_observation",
                f"TESTS edge '{edge.id}' TestEvidenceRecord references observation '{rec.import_observation_id}' not owned by source module '{src_sym.module_id}'",
                entity_ids=(edge.id, rec.import_observation_id),
            )

        for fid in rec.supporting_fact_ids:
            if fid not in idx.fact_ids:
                _collect_error(
                    errors,
                    "invalid_supporting_fact_id",
                    f"TestEvidenceRecord on '{edge.id}' references unknown or non-FACT ID '{fid}'",
                    entity_ids=(edge.id, fid),
                )

        if tgt_kind == "Module":
            if rec.evidence_type != "import_only":
                _collect_error(
                    errors,
                    "invalid_test_evidence_target",
                    f"TESTS edge '{edge.id}' targeting ModuleEntity cannot carry evidence_type={rec.evidence_type!r}",
                    entity_ids=(edge.id, edge.target_id),
                )
            elif rec.supporting_fact_ids != [edge.source_id, rec.import_observation_id, edge.target_id]:
                _collect_error(
                    errors,
                    "invalid_test_evidence_facts",
                    f"TESTS edge '{edge.id}' import_only supporting_fact_ids {rec.supporting_fact_ids} must equal [test_symbol_id, import_observation_id, target_module_id]",
                    entity_ids=(edge.id,),
                )
        else:
            if rec.evidence_type == "call_and_import":
                if rec.supporting_fact_ids != [edge.source_id, rec.import_observation_id, edge.target_id]:
                    _collect_error(
                        errors,
                        "invalid_test_evidence_facts",
                        f"TESTS edge '{edge.id}' call_and_import supporting_fact_ids {rec.supporting_fact_ids} must equal [test_symbol_id, import_observation_id, target_symbol_id]",
                        entity_ids=(edge.id,),
                    )
            elif rec.evidence_type == "receiver_method_call":
                facts = rec.supporting_fact_ids
                valid_shape = (
                    len(facts) == 4
                    and facts[0] == edge.source_id
                    and facts[1] == rec.import_observation_id
                    and facts[3] == edge.target_id
                )
                class_sym = idx.sym_by_id.get(facts[2]) if len(facts) == 4 else None
                tgt_sym = idx.sym_by_id[edge.target_id]
                if (
                    not valid_shape
                    or class_sym is None
                    or class_sym.kind != "class"
                    or tgt_sym.parent_symbol_id != class_sym.id
                ):
                    _collect_error(
                        errors,
                        "invalid_test_evidence_facts",
                        f"TESTS edge '{edge.id}' receiver_method_call supporting_fact_ids {facts} invalid for target method '{edge.target_id}'",
                        entity_ids=(edge.id,),
                    )
            else:
                _collect_error(
                    errors,
                    "invalid_test_evidence_target",
                    f"TESTS edge '{edge.id}' targeting SymbolEntity cannot carry evidence_type={rec.evidence_type!r}",
                    entity_ids=(edge.id, edge.target_id),
                )

    if sort_keys != sorted(sort_keys):
        _collect_error(
            errors,
            "unsorted_test_evidence_records",
            f"TESTS edge '{edge.id}' metadata['evidence_records'] is not in canonical sorted order",
            entity_ids=(edge.id,),
        )

    if isinstance(edge.provenance, InferenceProvenance) and records:
        best_confidence = min((r.confidence for r in records), key=lambda c: _CONFIDENCE_RANK[c])
        expected_rule = "test_evidence_aggregation" if len(records) > 1 else records[0].rule
        other_facts = sorted(
            {
                fid
                for r in records
                for fid in r.supporting_fact_ids
                if fid != edge.source_id
            }
        )
        expected_facts = [edge.source_id, *other_facts]
        if (
            edge.provenance.confidence != best_confidence
            or edge.provenance.rule != expected_rule
            or edge.provenance.supporting_fact_ids != expected_facts
        ):
            _collect_error(
                errors,
                "invalid_test_edge_provenance",
                f"TESTS edge '{edge.id}' provenance does not match aggregated evidence_records",
                entity_ids=(edge.id,),
            )


def _check_contains_parity(
    snapshot: RepositorySnapshot,
    idx: _SnapshotIndex,
    actual_contains: Mapping[Tuple[str, str], KnowledgeEdge],
    errors: List[ValidationIssue],
) -> None:
    expected_paths: Dict[Tuple[str, str], str] = {}
    repo_id = snapshot.repository.id

    for d in snapshot.directories:
        expected_paths[(d.parent_dir_id or repo_id, d.id)] = d.path
    for m in snapshot.modules:
        expected_paths[(m.directory_id or repo_id, m.id)] = m.file_path
    for c in snapshot.configurations:
        parent_rel = _parent_rel_posix(c.file_path)
        if parent_rel is None:
            container_id = repo_id
        else:
            parent_dir = idx.dir_by_path.get(parent_rel)
            if parent_dir is None:
                _collect_error(
                    errors,
                    "missing_parent_directory",
                    f"Configuration '{c.id}' missing parent DirectoryEntity for '{parent_rel}'",
                    entity_ids=(c.id,),
                    file_paths=(c.file_path,),
                )
                continue
            container_id = parent_dir.id
        expected_paths[(container_id, c.id)] = c.file_path

    for pair, expected_path in sorted(expected_paths.items()):
        edge = actual_contains.get(pair)
        if edge is None:
            _collect_error(
                errors,
                "missing_contains_edge",
                f"Missing CONTAINS edge for {pair[0]} -> {pair[1]}",
                entity_ids=pair,
                file_paths=(expected_path,),
            )
        elif edge.metadata.get("path") != expected_path:
            _collect_error(
                errors,
                "invalid_contains_metadata",
                f"CONTAINS edge '{edge.id}' metadata['path']={edge.metadata.get('path')!r}, expected {expected_path!r}",
                entity_ids=(edge.id,),
                file_paths=(expected_path,),
            )

    for pair, edge in sorted(actual_contains.items()):
        if pair not in expected_paths:
            _collect_error(
                errors,
                "unexpected_contains_edge",
                f"CONTAINS edge '{edge.id}' ({pair[0]} -> {pair[1]}) does not match expected container hierarchy",
                entity_ids=(edge.id, pair[0], pair[1]),
            )


def _check_defines_parity(
    snapshot: RepositorySnapshot,
    actual_defines: Mapping[Tuple[str, str], KnowledgeEdge],
    errors: List[ValidationIssue],
) -> None:
    expected = {(s.module_id, s.id) for s in snapshot.symbols}
    for pair in sorted(expected - set(actual_defines.keys())):
        _collect_error(
            errors,
            "missing_defines_edge",
            f"Missing DEFINES edge for symbol '{pair[1]}' in module '{pair[0]}'",
            entity_ids=pair,
        )
    for pair in sorted(set(actual_defines.keys()) - expected):
        edge = actual_defines[pair]
        _collect_error(
            errors,
            "unexpected_defines_edge",
            f"Unexpected DEFINES edge '{edge.id}'",
            entity_ids=(edge.id, pair[0], pair[1]),
        )


def _check_declares_parity(
    snapshot: RepositorySnapshot,
    idx: _SnapshotIndex,
    actual_declares: Mapping[Tuple[str, str], KnowledgeEdge],
    errors: List[ValidationIssue],
) -> None:
    expected_decls: Dict[Tuple[str, str], List[Dict[str, str]]] = defaultdict(list)
    for dep in snapshot.dependencies:
        grouped: Dict[str, Set[Tuple[str, str]]] = defaultdict(set)
        for spec in dep.specifiers:
            cfg = idx.cfg_by_path.get(spec.source_file)
            if cfg is not None:
                grouped[cfg.id].add((spec.group, spec.specifier))
        for cfg_id, pairs in grouped.items():
            expected_decls[(cfg_id, dep.id)] = [
                {"group": grp, "specifier": spc} for grp, spc in sorted(pairs)
            ]

    for pair, expected_list in sorted(expected_decls.items()):
        edge = actual_declares.get(pair)
        if edge is None:
            _collect_error(
                errors,
                "missing_declares_edge",
                f"Missing DECLARES edge for {pair[0]} -> {pair[1]}",
                entity_ids=pair,
            )
        elif edge.metadata.get("declarations") != expected_list:
            _collect_error(
                errors,
                "invalid_declares_metadata",
                f"DECLARES edge '{edge.id}' declarations {edge.metadata.get('declarations')!r} != expected {expected_list!r}",
                entity_ids=(edge.id,),
            )

    for pair in sorted(set(actual_declares.keys()) - set(expected_decls.keys())):
        edge = actual_declares[pair]
        _collect_error(
            errors,
            "unexpected_declares_edge",
            f"Unexpected DECLARES edge '{edge.id}'",
            entity_ids=(edge.id, pair[0], pair[1]),
        )


def _check_imports_edges_and_parity(
    snapshot: RepositorySnapshot,
    idx: _SnapshotIndex,
    actual_imports: Mapping[Tuple[str, str, str], KnowledgeEdge],
    errors: List[ValidationIssue],
) -> None:
    expected_groups: Dict[Tuple[str, str, str], List[ImportResolution]] = defaultdict(list)
    for res in snapshot.import_resolutions:
        if res.target_kind in ("internal_module", "external_dependency") and res.target_id:
            mod_id = idx.obs_owner_mod_id.get(res.observation_id)
            if mod_id is not None:
                expected_groups[(mod_id, res.target_id, res.observation_id)].append(res)

    for key, group_res in sorted(expected_groups.items()):
        group_res.sort(key=lambda r: r.binding_ordinal)
        edge = actual_imports.get(key)
        if edge is None:
            _collect_error(
                errors,
                "missing_imports_edge",
                f"Missing IMPORTS edge for (module={key[0]}, target={key[1]}, observation={key[2]})",
                entity_ids=key,
            )
            continue

        obs = idx.obs_by_id.get(key[2])
        if obs is None:
            continue

        expected_bindings = [
            {
                "binding_ordinal": b.binding_ordinal,
                "imported_name": b.imported_name,
                "local_name": _expected_local_name(obs, b),
                "local_alias": b.local_alias,
            }
            for b in obs.bindings
        ]
        if (
            edge.metadata.get("line_number") != obs.line_number
            or edge.metadata.get("is_from_import") != obs.is_from_import
            or edge.metadata.get("level") != obs.level
            or edge.metadata.get("bindings") != expected_bindings
        ):
            _collect_error(
                errors,
                "invalid_imports_metadata",
                f"IMPORTS edge '{edge.id}' metadata does not match full ImportObservation '{obs.id}' contract",
                entity_ids=(edge.id, obs.id),
            )

        if isinstance(edge.provenance, InferenceProvenance):
            best_conf = min(
                (r.provenance.confidence for r in group_res),
                key=lambda c: _CONFIDENCE_RANK[c],
            )
            expected_rule = group_res[0].provenance.rule
            seen_facts = {key[2], key[1]}
            extra_facts = sorted(
                {
                    fid
                    for r in group_res
                    for fid in r.provenance.supporting_fact_ids
                    if fid not in seen_facts
                }
            )
            expected_facts = [key[2], key[1], *extra_facts]
            if (
                edge.provenance.confidence != best_conf
                or edge.provenance.rule != expected_rule
                or edge.provenance.supporting_fact_ids != expected_facts
            ):
                _collect_error(
                    errors,
                    "invalid_imports_provenance",
                    f"IMPORTS edge '{edge.id}' provenance does not match contributing ImportResolution records",
                    entity_ids=(edge.id, obs.id),
                )

    for key in sorted(set(actual_imports.keys()) - set(expected_groups.keys())):
        edge = actual_imports[key]
        _collect_error(
            errors,
            "unexpected_imports_edge",
            f"IMPORTS edge '{edge.id}' has no matching resolved internal/external ImportResolution for source module '{key[0]}'",
            entity_ids=(edge.id, key[0], key[1], key[2]),
        )


def _check_uses_framework_parity(
    snapshot: RepositorySnapshot,
    actual_uses_fw: Mapping[Tuple[str, str], KnowledgeEdge],
    errors: List[ValidationIssue],
) -> None:
    expected = {(snapshot.repository.id, fw.id) for fw in snapshot.frameworks}
    for pair in sorted(expected - set(actual_uses_fw.keys())):
        _collect_error(
            errors,
            "missing_uses_framework_edge",
            f"Missing USES_FRAMEWORK edge for framework '{pair[1]}'",
            entity_ids=pair,
        )
    for pair in sorted(set(actual_uses_fw.keys()) - expected):
        edge = actual_uses_fw[pair]
        _collect_error(
            errors,
            "unexpected_uses_framework_edge",
            f"Unexpected USES_FRAMEWORK edge '{edge.id}'",
            entity_ids=(edge.id, pair[0], pair[1]),
        )


def _symbol_sort_key(sym: SymbolEntity) -> Tuple[int, int, str, int]:
    """Validator-local sort key matching deterministic AST declaration order within a module scope."""
    kind_rank = 0 if sym.kind in ("class", "nested_class") else 1
    tail = sym.id.rsplit("#", 1)[-1]
    occ = 1
    if "@" in tail:
        _, occ_part = tail.rsplit("@", 1)
        if occ_part.isdigit():
            occ = int(occ_part)
    return (sym.start_line, kind_rank, sym.qualified_name, occ)


def _expected_module_symbol_preorder(mod_syms: Sequence[SymbolEntity]) -> Optional[List[str]]:
    """Reconstruct AST DFS preorder for one module's symbols, or None if tree has dangling/cyclic parents."""
    by_id = {sym.id: sym for sym in mod_syms}
    for sym in mod_syms:
        seen: Set[str] = set()
        cur: Optional[SymbolEntity] = sym
        while cur is not None:
            if cur.id in seen:
                return None
            seen.add(cur.id)
            if cur.parent_symbol_id is None:
                break
            cur = by_id.get(cur.parent_symbol_id)
            if cur is None:
                return None

    children_by_parent: Dict[Optional[str], List[SymbolEntity]] = defaultdict(list)
    for sym in mod_syms:
        children_by_parent[sym.parent_symbol_id].append(sym)
    for siblings in children_by_parent.values():
        siblings.sort(key=_symbol_sort_key)

    expected: List[str] = []

    def visit(node: SymbolEntity) -> None:
        expected.append(node.id)
        for child in children_by_parent.get(node.id, ()):
            visit(child)

    for root in children_by_parent.get(None, ()):
        visit(root)
    return expected


def _validate_ordering(
    snapshot: RepositorySnapshot,
    errors: List[ValidationIssue],
) -> None:
    checks = [
        ("directories", [d.path for d in snapshot.directories]),
        ("configurations", [c.file_path for c in snapshot.configurations]),
        ("dependencies", [d.id for d in snapshot.dependencies]),
        ("frameworks", [f.id for f in snapshot.frameworks]),
        ("modules", [m.file_path for m in snapshot.modules]),
        ("file_inventory", [df.path for df in snapshot.file_inventory]),
        ("file_fingerprints", [fp.file_path for fp in snapshot.file_fingerprints]),
        ("import_resolutions", [(r.observation_id, r.binding_ordinal) for r in snapshot.import_resolutions]),
        ("edges", [e.id for e in snapshot.edges]),
    ]
    for label, keys in checks:
        if keys != sorted(keys):
            _collect_error(
                errors,
                "non_deterministic_ordering",
                f"RepositorySnapshot.{label} is not in canonical deterministic order",
            )

    # Symbols must be grouped contiguously in module order and match AST DFS preorder within each module.
    module_rank = {m.id: i for i, m in enumerate(snapshot.modules)}
    max_rank = -1
    seen_mod_blocks: Set[str] = set()
    prev_mod_id: Optional[str] = None
    grouped_syms: Dict[str, List[SymbolEntity]] = defaultdict(list)
    grouping_valid = True

    for sym in snapshot.symbols:
        rank = module_rank.get(sym.module_id)
        if rank is None:
            continue
        grouped_syms[sym.module_id].append(sym)
        if sym.module_id != prev_mod_id:
            if sym.module_id in seen_mod_blocks or rank < max_rank:
                _collect_error(
                    errors,
                    "non_deterministic_ordering",
                    f"RepositorySnapshot.symbols ordering for module '{sym.module_id}' is not grouped in module order",
                    entity_ids=(sym.id, sym.module_id),
                )
                grouping_valid = False
                break
            seen_mod_blocks.add(sym.module_id)
            prev_mod_id = sym.module_id
            max_rank = rank

    if grouping_valid:
        for mod in snapshot.modules:
            mod_syms = grouped_syms.get(mod.id)
            if not mod_syms:
                continue
            expected_order = _expected_module_symbol_preorder(mod_syms)
            if expected_order is not None and [s.id for s in mod_syms] != expected_order:
                _collect_error(
                    errors,
                    "non_deterministic_ordering",
                    f"RepositorySnapshot.symbols ordering within module '{mod.file_path}' does not match deterministic AST preorder",
                    entity_ids=(mod.id,),
                    file_paths=(mod.file_path,),
                )


def _collect_warnings(
    snapshot: RepositorySnapshot,
    parsed_token: Optional[str],
    warnings: List[ValidationIssue],
) -> None:
    if not snapshot.modules:
        _collect_warning(
            warnings,
            "empty_python_graph",
            "Snapshot contains zero Python ModuleEntity records",
            entity_ids=(snapshot.repository.id,),
        )

    if snapshot.commit_sha is None or parsed_token in ("dirty", "nogit"):
        _collect_warning(
            warnings,
            "dirty_or_uncommitted_snapshot",
            "Snapshot represents an uncommitted, dirty, or non-git repository state",
            entity_ids=(snapshot.id,),
        )

    for fp in snapshot.file_fingerprints:
        if fp.content_status != "hashed":
            _collect_warning(
                warnings,
                "skipped_file_present",
                f"File '{fp.file_path}' has content_status={fp.content_status!r}",
                file_paths=(fp.file_path,),
            )

    test_case_counts: Dict[str, int] = defaultdict(int)
    for sym in snapshot.symbols:
        if "test_case" in sym.roles:
            test_case_counts[sym.module_id] += 1

    for mod in snapshot.modules:
        if mod.parse_error is not None:
            _collect_warning(
                warnings,
                "module_parse_error",
                f"Module '{mod.file_path}' failed AST parsing: {mod.parse_error}",
                entity_ids=(mod.id,),
                file_paths=(mod.file_path,),
            )
        elif mod.is_test_file and test_case_counts.get(mod.id, 0) == 0:
            _collect_warning(
                warnings,
                "test_file_without_test_cases",
                f"Test module '{mod.file_path}' contains zero symbols with role 'test_case'",
                entity_ids=(mod.id,),
                file_paths=(mod.file_path,),
            )

    for res in snapshot.import_resolutions:
        if res.target_kind in ("unresolved", "ambiguous"):
            _collect_warning(
                warnings,
                "unresolved_or_ambiguous_import",
                f"Import binding '{res.imported_name}' ({res.resolution_id}) resolved as {res.target_kind!r} ({res.unresolved_reason})",
                entity_ids=(res.resolution_id, res.observation_id),
            )


def validate_repository_snapshot(
    snapshot: RepositorySnapshot,
    *,
    expected_commit_or_dirty: Optional[str] = None,
    raise_on_error: bool = False,
) -> SnapshotValidationReport:
    """Validate structural, referential, provenance, ordering, and metadata invariants."""
    errors: List[ValidationIssue] = []
    warnings: List[ValidationIssue] = []

    parsed_token = _validate_envelope(snapshot, expected_commit_or_dirty, errors)
    idx = _index_and_check_entities(snapshot, errors)
    _validate_inventory_and_fingerprints(snapshot, idx, errors)
    _validate_referential_integrity(snapshot, idx, errors)
    _validate_edges_and_parity(snapshot, idx, errors)
    _validate_ordering(snapshot, errors)
    _collect_warnings(snapshot, parsed_token, warnings)

    if raise_on_error and errors:
        raise GraphValidationError(errors)

    return SnapshotValidationReport(
        is_valid=(len(errors) == 0),
        errors=tuple(errors),
        warnings=tuple(warnings),
    )
