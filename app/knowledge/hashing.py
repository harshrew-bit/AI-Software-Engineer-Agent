"""Canonical content hashing for knowledge entities and observations (M2C.1)."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Mapping, Union

from app.knowledge.schema import (
    ConfigurationEntity,
    DependencyEntity,
    DirectoryEntity,
    FrameworkEntity,
    ImportObservation,
    ModuleEntity,
    RepositoryEntity,
    SymbolEntity,
)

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
