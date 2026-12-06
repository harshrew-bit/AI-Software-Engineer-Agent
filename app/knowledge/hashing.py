"""Canonical content hashing for knowledge entities and observations (M2C.1)."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Callable, Dict, Mapping, Tuple, Union

from app.knowledge.schema import (
    ConfigurationEntity,
    DependencyEntity,
    DependencySpecifier,
    DirectoryEntity,
    FactProvenance,
    FileFingerprint,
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
from app.repository_scanner.models import DiscoveredFile, LanguageStat

SNAPSHOT_GRAPH_DIGEST_VERSION = "v1"

FactEntity = Union[
    RepositoryEntity,
    DirectoryEntity,
    ModuleEntity,
    SymbolEntity,
    ConfigurationEntity,
    DependencyEntity,
]

_SHA256_64_RE = re.compile(r"^[0-9a-f]{64}$")


def _canonical_sha256(projection: Any) -> str:
    """Serialize projection canonically and return its 64-character lowercase SHA-256 hex digest."""
    payload = json.dumps(
        projection,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def import_observation_hash(obs: ImportObservation) -> str:
    """Compute canonical SHA-256 hash of an ImportObservation excluding id and line_number."""
    projection = [
        obs.module,
        [[b.binding_ordinal, b.imported_name, b.local_alias] for b in obs.bindings],
        obs.is_from_import,
        obs.level,
    ]
    return _canonical_sha256(projection)


def fact_hash(entity: FactEntity) -> str:
    """Compute canonical SHA-256 content_hash for a FACT entity per Schema Section 6.1."""
    if isinstance(entity, RepositoryEntity):
        projection: Any = {
            "type": "Repository",
            "id": entity.id,
            "name": entity.name,
            "language_stats": sorted(
                [s.language, s.file_count, s.total_bytes]
                for s in entity.language_stats
            ),
        }
    elif isinstance(entity, DirectoryEntity):
        projection = {
            "type": "Directory",
            "id": entity.id,
            "path": entity.path,
            "name": entity.name,
            "parent_dir_id": entity.parent_dir_id,
        }
    elif isinstance(entity, ModuleEntity):
        projection = {
            "type": "Module",
            "id": entity.id,
            "file_path": entity.file_path,
            "module_name": entity.module_name,
            "language": entity.language,
            "is_test_file": entity.is_test_file,
            "docstring": entity.docstring,
            "parse_error": entity.parse_error,
            "import_hashes": sorted(
                import_observation_hash(obs) for obs in entity.import_observations
            ),
        }
    elif isinstance(entity, SymbolEntity):
        projection = {
            "type": "Symbol",
            "id": entity.id,
            "module_id": entity.module_id,
            "parent_symbol_id": entity.parent_symbol_id,
            "kind": entity.kind,
            "name": entity.name,
            "qualified_name": entity.qualified_name,
            "signature": entity.signature,
            "parameters": list(entity.parameters),
            "return_annotation": entity.return_annotation,
            "is_async": entity.is_async,
            "bases": list(entity.bases),
            "decorators": list(entity.decorators),
            "docstring": entity.docstring,
        }
    elif isinstance(entity, ConfigurationEntity):
        projection = {
            "type": "Configuration",
            "id": entity.id,
            "file_path": entity.file_path,
            "file_type": entity.file_type,
            "project_name": entity.project_name,
            "project_version": entity.project_version,
            "requires_python": entity.requires_python,
            "metadata": entity.metadata,
        }
    elif isinstance(entity, DependencyEntity):
        projection = {
            "type": "Dependency",
            "id": entity.id,
            "normalized_name": entity.normalized_name,
            "ecosystem": entity.ecosystem,
            "specifiers": sorted(
                [s.source_file, s.group, s.specifier] for s in entity.specifiers
            ),
        }
    else:
        raise TypeError(
            f"Unsupported entity type for fact_hash: {type(entity).__name__}"
        )

    return _canonical_sha256(projection)


def canonical_fact_hash(fact: Union[FactEntity, ImportObservation]) -> str:
    """Compute canonical content hash for either a FACT entity or an ImportObservation."""
    if isinstance(fact, ImportObservation):
        return import_observation_hash(fact)
    return fact_hash(fact)


def inference_hash(
    entity: FrameworkEntity,
    supporting_facts: Mapping[str, Union[str, FactEntity, ImportObservation]],
) -> str:
    """Compute canonical SHA-256 content_hash for an INFERENCE entity (FrameworkEntity)."""
    if not isinstance(entity, FrameworkEntity):
        raise TypeError(
            f"Unsupported entity type for inference_hash: {type(entity).__name__}"
        )

    supporting_hashes: list[str] = []
    for fact_id in entity.provenance.supporting_fact_ids:
        if fact_id not in supporting_facts:
            raise ValueError(
                f"Missing supporting fact '{fact_id}' required for inference_hash of '{entity.id}'"
            )
        entry = supporting_facts[fact_id]
        if isinstance(entry, str):
            if not _SHA256_64_RE.fullmatch(entry):
                raise ValueError(
                    f"Precomputed hash for supporting fact '{fact_id}' must be a 64-character lowercase hex SHA-256 digest"
                )
            supporting_hashes.append(entry)
        else:
            computed_hash = canonical_fact_hash(entry)
            if entry.id != fact_id:
                raise ValueError(
                    f"Supporting fact ID mismatch for '{entity.id}': mapping key '{fact_id}' does not match entity.id '{entry.id}'"
                )
            supporting_hashes.append(computed_hash)

    projection = {
        "type": "Framework",
        "id": entity.id,
        "name": entity.name,
        "category": entity.category,
        "rule": entity.provenance.rule,
        "confidence": entity.provenance.confidence,
        "supporting_fact_hashes": sorted(supporting_hashes),
    }
    return _canonical_sha256(projection)


def _canonicalize_json_value(value: Any) -> Any:
    """Recursively normalize free-form JSON metadata without relying on Pydantic model_dump."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_canonicalize_json_value(item) for item in value]
    if isinstance(value, dict):
        normalized: Dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(
                    f"JSON metadata dict keys must be str, got {type(key).__name__}"
                )
            normalized[key] = _canonicalize_json_value(item)
        return normalized
    raise TypeError(
        f"Unsupported value type in canonical v1 metadata projection: {type(value).__name__}"
    )


def _project_fact_provenance_v1(prov: FactProvenance) -> Dict[str, Any]:
    """Frozen v1 canonical projection for FactProvenance."""
    return {
        "category": prov.category,
        "source_file": prov.source_file,
        "start_line": prov.start_line,
        "end_line": prov.end_line,
        "extraction_method": prov.extraction_method,
        "commit_sha": prov.commit_sha,
        "scanner_version": prov.scanner_version,
    }


def _project_inference_provenance_v1(prov: InferenceProvenance) -> Dict[str, Any]:
    """Frozen v1 canonical projection for InferenceProvenance."""
    return {
        "category": prov.category,
        "rule": prov.rule,
        "supporting_fact_ids": list(prov.supporting_fact_ids),
        "confidence": prov.confidence,
        "commit_sha": prov.commit_sha,
        "scanner_version": prov.scanner_version,
    }


def _project_provenance_v1(
    prov: Union[FactProvenance, InferenceProvenance],
) -> Dict[str, Any]:
    """Frozen v1 canonical projection for edge provenance."""
    if isinstance(prov, FactProvenance):
        return _project_fact_provenance_v1(prov)
    if isinstance(prov, InferenceProvenance):
        return _project_inference_provenance_v1(prov)
    raise TypeError(f"Unsupported provenance type: {type(prov).__name__}")


def _project_language_stat_v1(stat: LanguageStat) -> Dict[str, Any]:
    """Frozen v1 canonical projection for LanguageStat."""
    return {
        "language": stat.language,
        "file_count": stat.file_count,
        "total_bytes": stat.total_bytes,
    }


def _project_repository_v1(repo: RepositoryEntity) -> Dict[str, Any]:
    """Frozen v1 canonical projection for RepositoryEntity."""
    return {
        "id": repo.id,
        "name": repo.name,
        "root_path": repo.root_path,
        "language_stats": [_project_language_stat_v1(stat) for stat in repo.language_stats],
        "remote_url": repo.remote_url,
        "default_branch": repo.default_branch,
        "commit_sha": repo.commit_sha,
        "provenance": _project_fact_provenance_v1(repo.provenance),
    }


def _project_directory_v1(directory: DirectoryEntity) -> Dict[str, Any]:
    """Frozen v1 canonical projection for DirectoryEntity."""
    return {
        "id": directory.id,
        "repo_id": directory.repo_id,
        "path": directory.path,
        "name": directory.name,
        "parent_dir_id": directory.parent_dir_id,
        "role_hint": (
            _project_inference_provenance_v1(directory.role_hint)
            if directory.role_hint is not None
            else None
        ),
        "provenance": _project_fact_provenance_v1(directory.provenance),
    }


def _project_configuration_v1(cfg: ConfigurationEntity) -> Dict[str, Any]:
    """Frozen v1 canonical projection for ConfigurationEntity."""
    return {
        "id": cfg.id,
        "repo_id": cfg.repo_id,
        "file_path": cfg.file_path,
        "file_type": cfg.file_type,
        "project_name": cfg.project_name,
        "project_version": cfg.project_version,
        "requires_python": cfg.requires_python,
        "metadata": _canonicalize_json_value(cfg.metadata),
        "provenance": _project_fact_provenance_v1(cfg.provenance),
    }


def _project_dependency_specifier_v1(spec: DependencySpecifier) -> Dict[str, Any]:
    """Frozen v1 canonical projection for DependencySpecifier."""
    return {
        "source_file": spec.source_file,
        "group": spec.group,
        "specifier": spec.specifier,
    }


def _project_dependency_v1(dep: DependencyEntity) -> Dict[str, Any]:
    """Frozen v1 canonical projection for DependencyEntity."""
    return {
        "id": dep.id,
        "repo_id": dep.repo_id,
        "normalized_name": dep.normalized_name,
        "ecosystem": dep.ecosystem,
        "specifiers": [_project_dependency_specifier_v1(spec) for spec in dep.specifiers],
        "known_import_roots": list(dep.known_import_roots),
        "provenance": _project_fact_provenance_v1(dep.provenance),
    }


def _project_framework_v1(fw: FrameworkEntity) -> Dict[str, Any]:
    """Frozen v1 canonical projection for FrameworkEntity."""
    return {
        "id": fw.id,
        "repo_id": fw.repo_id,
        "name": fw.name,
        "category": fw.category,
        "provenance": _project_inference_provenance_v1(fw.provenance),
    }


def _project_import_binding_v1(binding: ImportBinding) -> Dict[str, Any]:
    """Frozen v1 canonical projection for ImportBinding."""
    return {
        "binding_ordinal": binding.binding_ordinal,
        "imported_name": binding.imported_name,
        "local_alias": binding.local_alias,
    }


def _project_import_observation_v1(obs: ImportObservation) -> Dict[str, Any]:
    """Frozen v1 canonical projection for ImportObservation."""
    return {
        "id": obs.id,
        "module": obs.module,
        "bindings": [_project_import_binding_v1(binding) for binding in obs.bindings],
        "is_from_import": obs.is_from_import,
        "level": obs.level,
        "line_number": obs.line_number,
        "provenance": _project_fact_provenance_v1(obs.provenance),
    }


def _project_module_v1(mod: ModuleEntity) -> Dict[str, Any]:
    """Frozen v1 canonical projection for ModuleEntity (including embedded ImportObservations)."""
    return {
        "id": mod.id,
        "repo_id": mod.repo_id,
        "file_path": mod.file_path,
        "module_name": mod.module_name,
        "language": mod.language,
        "size_bytes": mod.size_bytes,
        "is_test_file": mod.is_test_file,
        "line_count": mod.line_count,
        "docstring": mod.docstring,
        "parse_error": mod.parse_error,
        "directory_id": mod.directory_id,
        "test_framework": mod.test_framework,
        "import_observations": [
            _project_import_observation_v1(obs) for obs in mod.import_observations
        ],
        "provenance": _project_fact_provenance_v1(mod.provenance),
    }


def _project_symbol_v1(sym: SymbolEntity) -> Dict[str, Any]:
    """Frozen v1 canonical projection for SymbolEntity."""
    return {
        "id": sym.id,
        "repo_id": sym.repo_id,
        "module_id": sym.module_id,
        "kind": sym.kind,
        "name": sym.name,
        "qualified_name": sym.qualified_name,
        "start_line": sym.start_line,
        "end_line": sym.end_line,
        "parent_symbol_id": sym.parent_symbol_id,
        "signature": sym.signature,
        "parameters": list(sym.parameters),
        "return_annotation": sym.return_annotation,
        "is_async": sym.is_async,
        "bases": list(sym.bases),
        "decorators": list(sym.decorators),
        "docstring": sym.docstring,
        "roles": list(sym.roles),
        "provenance": _project_fact_provenance_v1(sym.provenance),
    }


def _project_discovered_file_v1(df: DiscoveredFile) -> Dict[str, Any]:
    """Frozen v1 canonical projection for DiscoveredFile."""
    return {
        "path": df.path,
        "size_bytes": df.size_bytes,
        "extension": df.extension,
        "language": df.language,
        "is_binary": df.is_binary,
        "is_test_file": df.is_test_file,
        "skipped_reason": df.skipped_reason,
    }


def _project_file_fingerprint_v1(fp: FileFingerprint) -> Dict[str, Any]:
    """Frozen v1 canonical projection for FileFingerprint."""
    return {
        "file_path": fp.file_path,
        "size_bytes": fp.size_bytes,
        "content_status": fp.content_status,
        "file_sha256": fp.file_sha256,
    }


def _project_import_resolution_v1(res: ImportResolution) -> Dict[str, Any]:
    """Frozen v1 canonical projection for ImportResolution."""
    return {
        "resolution_id": res.resolution_id,
        "observation_id": res.observation_id,
        "binding_ordinal": res.binding_ordinal,
        "imported_name": res.imported_name,
        "local_name": res.local_name,
        "local_alias": res.local_alias,
        "target_kind": res.target_kind,
        "target_id": res.target_id,
        "resolved_symbol_id": res.resolved_symbol_id,
        "candidate_target_ids": list(res.candidate_target_ids),
        "resolved_module_name": res.resolved_module_name,
        "unresolved_reason": res.unresolved_reason,
        "provenance": _project_inference_provenance_v1(res.provenance),
    }


def _project_test_evidence_record_v1(rec: TestEvidenceRecord) -> Dict[str, Any]:
    """Frozen v1 canonical projection for TestEvidenceRecord."""
    return {
        "evidence_type": rec.evidence_type,
        "import_observation_id": rec.import_observation_id,
        "rule": rec.rule,
        "confidence": rec.confidence,
        "supporting_fact_ids": list(rec.supporting_fact_ids),
    }


def _project_edge_metadata_v1(edge: KnowledgeEdge) -> Dict[str, Any]:
    """Frozen v1 canonical projection for KnowledgeEdge.metadata."""
    projected: Dict[str, Any] = {}
    for key, val in edge.metadata.items():
        if key == "evidence_records" and edge.relation_type == "TESTS":
            if not isinstance(val, list):
                raise TypeError("TESTS edge metadata['evidence_records'] must be a list")
            projected[key] = [
                _project_test_evidence_record_v1(
                    item
                    if isinstance(item, TestEvidenceRecord)
                    else TestEvidenceRecord.model_validate(item)
                )
                for item in val
            ]
        else:
            projected[key] = _canonicalize_json_value(val)
    return projected


def _project_edge_v1(edge: KnowledgeEdge) -> Dict[str, Any]:
    """Frozen v1 canonical projection for KnowledgeEdge."""
    return {
        "id": edge.id,
        "source_id": edge.source_id,
        "target_id": edge.target_id,
        "relation_type": edge.relation_type,
        "metadata": _project_edge_metadata_v1(edge),
        "provenance": _project_provenance_v1(edge.provenance),
    }


def _snapshot_graph_projection_v1(snapshot: RepositorySnapshot) -> Dict[str, Any]:
    """Build the immutable frozen v1 canonical projection over persisted snapshot graph state."""
    return {
        "digest_version": "v1",
        "snapshot_id": snapshot.id,
        "schema_version": snapshot.schema_version,
        "scanner_version": snapshot.scanner_version,
        "commit_sha": snapshot.commit_sha,
        "content_fingerprint": snapshot.content_fingerprint,
        "repository": _project_repository_v1(snapshot.repository),
        "directories": [_project_directory_v1(item) for item in snapshot.directories],
        "configurations": [_project_configuration_v1(item) for item in snapshot.configurations],
        "dependencies": [_project_dependency_v1(item) for item in snapshot.dependencies],
        "frameworks": [_project_framework_v1(item) for item in snapshot.frameworks],
        "modules": [_project_module_v1(item) for item in snapshot.modules],
        "symbols": [_project_symbol_v1(item) for item in snapshot.symbols],
        "file_inventory": [
            _project_discovered_file_v1(item)
            for item in sorted(snapshot.file_inventory, key=lambda item: item.path)
        ],
        "file_fingerprints": [
            _project_file_fingerprint_v1(item)
            for item in sorted(snapshot.file_fingerprints, key=lambda item: item.file_path)
        ],
        "import_resolutions": [
            _project_import_resolution_v1(item)
            for item in sorted(
                snapshot.import_resolutions,
                key=lambda item: (item.observation_id, item.binding_ordinal),
            )
        ],
        "edges": [
            _project_edge_v1(item)
            for item in sorted(snapshot.edges, key=lambda item: item.id)
        ],
    }


_SNAPSHOT_GRAPH_DIGEST_BUILDERS: Mapping[
    str, Callable[[RepositorySnapshot], Dict[str, Any]]
] = {
    "v1": _snapshot_graph_projection_v1,
}
SUPPORTED_SNAPSHOT_GRAPH_DIGEST_VERSIONS: Tuple[str, ...] = tuple(
    _SNAPSHOT_GRAPH_DIGEST_BUILDERS.keys()
)
if SNAPSHOT_GRAPH_DIGEST_VERSION not in _SNAPSHOT_GRAPH_DIGEST_BUILDERS:
    raise RuntimeError(
        f"Current SNAPSHOT_GRAPH_DIGEST_VERSION {SNAPSHOT_GRAPH_DIGEST_VERSION!r} missing from digest registry"
    )


def compute_snapshot_graph_digest(
    snapshot: RepositorySnapshot,
    *,
    digest_version: str = SNAPSHOT_GRAPH_DIGEST_VERSION,
) -> Tuple[str, str]:
    """Compute versioned canonical SHA-256 digest over canonical persisted snapshot state."""
    builder = _SNAPSHOT_GRAPH_DIGEST_BUILDERS.get(digest_version)
    if builder is None:
        raise ValueError(f"Unsupported snapshot graph digest version: {digest_version!r}")
    return digest_version, _canonical_sha256(builder(snapshot))
