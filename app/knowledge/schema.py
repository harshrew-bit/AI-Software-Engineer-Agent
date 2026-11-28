"""Pydantic v2 Repository Knowledge Schema (Milestone 2A.11 / M2B.1)."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Literal, Optional, Union
from pydantic import BaseModel, Field, field_validator, model_validator

from app.repository_scanner.models import DiscoveredFile, LanguageStat

_SHA1_40_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA256_64_RE = re.compile(r"^[0-9a-f]{64}$")


def _validate_optional_commit_sha(value: Optional[str]) -> Optional[str]:
    """Validate optional 40-character lowercase hexadecimal Git commit SHA."""
    if value is not None and not _SHA1_40_RE.fullmatch(value):
        raise ValueError(
            f"commit_sha must be a 40-character lowercase hex SHA-1 digest, got {value!r}"
        )
    return value


class FactProvenance(BaseModel):
    """Provenance record for directly extracted FACT entities and observations."""

    category: Literal["FACT"] = "FACT"
    source_file: str = Field(min_length=1)
    start_line: Optional[int] = Field(default=None, ge=1)
    end_line: Optional[int] = Field(default=None, ge=1)
    extraction_method: str = Field(min_length=1)
    commit_sha: Optional[str] = None
    scanner_version: str = Field(min_length=1)

    @field_validator("commit_sha")
    @classmethod
    def _check_commit_sha(cls, v: Optional[str]) -> Optional[str]:
        return _validate_optional_commit_sha(v)


class InferenceProvenance(BaseModel):
    """Provenance record for deterministic INFERENCE entities and edges."""

    category: Literal["INFERENCE"] = "INFERENCE"
    rule: str = Field(min_length=1)
    supporting_fact_ids: List[str] = Field(min_length=1)
    confidence: Literal["high", "medium", "low"]
    commit_sha: Optional[str] = None
    scanner_version: str = Field(min_length=1)

    @field_validator("commit_sha")
    @classmethod
    def _check_commit_sha(cls, v: Optional[str]) -> Optional[str]:
        return _validate_optional_commit_sha(v)


class ImportBinding(BaseModel):
    """Single ordered binding inside an ImportObservation."""

    binding_ordinal: int = Field(ge=0)
    imported_name: str = Field(min_length=1)
    local_alias: Optional[str] = None


class ImportObservation(BaseModel):
    """Lossless raw Python import statement fact."""

    id: str = Field(min_length=1)
    module: str
    bindings: List[ImportBinding] = Field(min_length=1)
    is_from_import: bool
    level: int = Field(ge=0)
    line_number: int = Field(ge=1)
    provenance: FactProvenance

    @model_validator(mode="after")
    def _validate_contiguous_ordinals(self) -> ImportObservation:
        expected = list(range(len(self.bindings)))
        actual = [b.binding_ordinal for b in self.bindings]
        if actual != expected:
            raise ValueError(
                f"ImportObservation.bindings must have contiguous 0-based ordinals {expected}, got {actual}"
            )
        return self


class ImportResolution(BaseModel):
    """Deterministic per-binding resolution of an ImportObservation."""

    resolution_id: str = Field(min_length=1)
    observation_id: str = Field(min_length=1)
    binding_ordinal: int = Field(ge=0)
    imported_name: str = Field(min_length=1)
    local_name: str = Field(min_length=1)
    local_alias: Optional[str] = None
    target_kind: Literal[
        "internal_module",
        "stdlib",
        "external_dependency",
        "ambiguous",
        "unresolved",
    ]
    target_id: Optional[str] = None
    resolved_symbol_id: Optional[str] = None
    candidate_target_ids: List[str] = Field(default_factory=list)
    resolved_module_name: Optional[str] = None
    unresolved_reason: Optional[
        Literal[
            "not_in_repo_or_manifests",
            "imported_name_not_found",
            "ambiguous_distribution_match",
            "relative_out_of_bounds",
            "dynamic_or_empty",
        ]
    ] = None
    provenance: InferenceProvenance

    @model_validator(mode="after")
    def _validate_resolution_invariants(self) -> ImportResolution:
        if self.target_kind in ("internal_module", "external_dependency"):
            if not self.target_id:
                raise ValueError(f"target_id is required when target_kind={self.target_kind!r}")
        else:
            if self.target_id is not None:
                raise ValueError(f"target_id must be None when target_kind={self.target_kind!r}")

        if self.target_kind != "internal_module" and self.resolved_symbol_id is not None:
            raise ValueError(f"resolved_symbol_id must be None when target_kind={self.target_kind!r}")

        if self.target_kind == "ambiguous":
            if not self.candidate_target_ids:
                raise ValueError("candidate_target_ids must be non-empty when target_kind='ambiguous'")
            if self.unresolved_reason != "ambiguous_distribution_match":
                raise ValueError(
                    "unresolved_reason must be 'ambiguous_distribution_match' when target_kind='ambiguous'"
                )
        else:
            if self.candidate_target_ids:
                raise ValueError(
                    f"candidate_target_ids must be empty when target_kind={self.target_kind!r}"
                )

        if self.target_kind == "unresolved":
            if not self.unresolved_reason:
                raise ValueError("unresolved_reason is required when target_kind='unresolved'")
            if self.unresolved_reason == "ambiguous_distribution_match":
                raise ValueError(
                    "unresolved_reason cannot be 'ambiguous_distribution_match' when target_kind='unresolved'"
                )
        elif self.target_kind != "ambiguous" and self.unresolved_reason is not None:
            raise ValueError(f"unresolved_reason must be None when target_kind={self.target_kind!r}")
        return self


class FileFingerprint(BaseModel):
    """Minimal content-integrity record for snapshot hashing and incremental diffing."""

    file_path: str = Field(min_length=1)
    size_bytes: int = Field(ge=0)
    content_status: Literal["hashed", "skipped_oversized", "skipped_binary", "unreadable"]
    file_sha256: Optional[str] = None

    @model_validator(mode="after")
    def _validate_sha256_status(self) -> FileFingerprint:
        if self.content_status == "hashed":
            if not self.file_sha256 or not _SHA256_64_RE.fullmatch(self.file_sha256):
                raise ValueError(
                    "file_sha256 must be a 64-character lowercase hex digest when content_status='hashed'"
                )
        else:
            if self.file_sha256 is not None:
                raise ValueError(
                    f"file_sha256 must be None when content_status={self.content_status!r}"
                )
        return self


class TestEvidenceRecord(BaseModel):
    """Single deterministic evidence path supporting a TESTS edge."""

    __test__ = False

    evidence_type: Literal["call_and_import", "receiver_method_call", "import_only"]
    import_observation_id: str = Field(min_length=1)
    rule: str = Field(min_length=1)
    confidence: Literal["high", "medium", "low"]
    supporting_fact_ids: List[str] = Field(min_length=1)


_FACT_RELATIONS = frozenset({"CONTAINS", "DEFINES", "DECLARES"})
_INFERENCE_RELATIONS = frozenset({"IMPORTS", "USES_FRAMEWORK", "TESTS"})


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_imports_metadata(metadata: Dict[str, Any]) -> None:
    obs_id = metadata.get("observation_id")
    if not isinstance(obs_id, str) or not obs_id:
        raise ValueError("IMPORTS edge must include non-empty metadata['observation_id']")

    line_number = metadata.get("line_number")
    if not _is_strict_int(line_number) or line_number < 1:
        raise ValueError("IMPORTS edge must include positive integer metadata['line_number']")

    is_from_import = metadata.get("is_from_import")
    if not isinstance(is_from_import, bool):
        raise ValueError("IMPORTS edge must include boolean metadata['is_from_import']")

    level = metadata.get("level")
    if not _is_strict_int(level) or level < 0:
        raise ValueError("IMPORTS edge must include non-negative integer metadata['level']")

    bindings = metadata.get("bindings")
    if not isinstance(bindings, list) or not bindings:
        raise ValueError("IMPORTS edge must include non-empty list metadata['bindings']")

    for idx, binding in enumerate(bindings):
        if not isinstance(binding, dict):
            raise ValueError(f"IMPORTS metadata['bindings'][{idx}] must be a dict")
        ordinal = binding.get("binding_ordinal")
        if not _is_strict_int(ordinal) or ordinal != idx:
            raise ValueError(
                f"IMPORTS metadata['bindings'][{idx}] must have contiguous zero-based integer 'binding_ordinal' == {idx}"
            )
        imported_name = binding.get("imported_name")
        if not isinstance(imported_name, str) or not imported_name:
            raise ValueError(
                f"IMPORTS metadata['bindings'][{idx}] must include non-empty string 'imported_name'"
            )
        local_name = binding.get("local_name")
        if not isinstance(local_name, str) or not local_name:
            raise ValueError(
                f"IMPORTS metadata['bindings'][{idx}] must include non-empty string 'local_name'"
            )
        if "local_alias" not in binding:
            raise ValueError(
                f"IMPORTS metadata['bindings'][{idx}] must include 'local_alias'"
            )
        local_alias = binding["local_alias"]
        if local_alias is not None and (not isinstance(local_alias, str) or not local_alias):
            raise ValueError(
                f"IMPORTS metadata['bindings'][{idx}]['local_alias'] must be None or a non-empty string"
            )


class KnowledgeEdge(BaseModel):
    """Directed relationship between two entities in the same snapshot."""

    id: str = Field(min_length=1)
    source_id: str = Field(min_length=1)
    target_id: str = Field(min_length=1)
    relation_type: Literal[
        "CONTAINS",
        "DEFINES",
        "IMPORTS",
        "DECLARES",
        "USES_FRAMEWORK",
        "TESTS",
    ]
    metadata: Dict[str, Any] = Field(default_factory=dict)
    provenance: Union[FactProvenance, InferenceProvenance]

    @model_validator(mode="after")
    def _validate_edge_contract(self) -> KnowledgeEdge:
        if self.relation_type in _FACT_RELATIONS and self.provenance.category != "FACT":
            raise ValueError(f"{self.relation_type} edge must have FactProvenance")
        if self.relation_type in _INFERENCE_RELATIONS and self.provenance.category != "INFERENCE":
            raise ValueError(f"{self.relation_type} edge must have InferenceProvenance")

        if self.relation_type == "IMPORTS":
            _validate_imports_metadata(self.metadata)
        elif self.relation_type == "TESTS":
            raw_records = self.metadata.get("evidence_records")
            if not isinstance(raw_records, list) or not raw_records:
                raise ValueError("TESTS edge must include non-empty metadata['evidence_records']")
            validated_records = [
                rec if isinstance(rec, TestEvidenceRecord) else TestEvidenceRecord.model_validate(rec)
                for rec in raw_records
            ]
            self.metadata = {**self.metadata, "evidence_records": validated_records}
        return self


class RepositoryEntity(BaseModel):
    """Root anchor entity for a repository snapshot."""

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    root_path: str = Field(min_length=1)
    language_stats: List[LanguageStat] = Field(default_factory=list)
    remote_url: Optional[str] = None
    default_branch: Optional[str] = None
    commit_sha: Optional[str] = None
    provenance: FactProvenance

    @field_validator("commit_sha")
    @classmethod
    def _check_commit_sha(cls, v: Optional[str]) -> Optional[str]:
        return _validate_optional_commit_sha(v)


class DirectoryEntity(BaseModel):
    """Non-root, non-excluded subdirectory in the repository tree."""

    id: str = Field(min_length=1)
    repo_id: str = Field(min_length=1)
    path: str = Field(min_length=1)
    name: str = Field(min_length=1)
    parent_dir_id: Optional[str] = None
    role_hint: Optional[InferenceProvenance] = None
    provenance: FactProvenance


class ModuleEntity(BaseModel):
    """Non-skipped Python source or test module (excluding manifests)."""

    id: str = Field(min_length=1)
    repo_id: str = Field(min_length=1)
    file_path: str = Field(min_length=1)
    module_name: str = Field(min_length=1)
    language: str = Field(min_length=1)
    size_bytes: int = Field(ge=0)
    is_test_file: bool
    line_count: Optional[int] = Field(default=None, ge=0)
    docstring: Optional[str] = None
    parse_error: Optional[str] = None
    directory_id: Optional[str] = None
    test_framework: Optional[str] = None
    import_observations: List[ImportObservation] = Field(default_factory=list)
    provenance: FactProvenance


class SymbolEntity(BaseModel):
    """Unified Python symbol entity (class, function, method, nested definitions, test roles)."""

    id: str = Field(min_length=1)
    repo_id: str = Field(min_length=1)
    module_id: str = Field(min_length=1)
    kind: Literal["class", "function", "method", "nested_class", "nested_function"]
    name: str = Field(min_length=1)
    qualified_name: str = Field(min_length=1)
    start_line: int = Field(ge=1)
    end_line: Optional[int] = Field(default=None, ge=1)
    parent_symbol_id: Optional[str] = None
    signature: Optional[str] = None
    parameters: List[str] = Field(default_factory=list)
    return_annotation: Optional[str] = None
    is_async: Optional[bool] = None
    bases: List[str] = Field(default_factory=list)
    decorators: List[str] = Field(default_factory=list)
    docstring: Optional[str] = None
    roles: List[Literal["test_case", "test_fixture"]] = Field(default_factory=list)
    provenance: FactProvenance


class ConfigurationEntity(BaseModel):
    """Project manifest or dependency configuration file."""

    id: str = Field(min_length=1)
    repo_id: str = Field(min_length=1)
    file_path: str = Field(min_length=1)
    file_type: str = Field(min_length=1)
    project_name: Optional[str] = None
    project_version: Optional[str] = None
    requires_python: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    provenance: FactProvenance


class DependencySpecifier(BaseModel):
    """Single manifest declaration of a dependency."""

    source_file: str = Field(min_length=1)
    group: str = Field(min_length=1)
    specifier: str


class DependencyEntity(BaseModel):
    """External package declared in a supported manifest."""

    id: str = Field(min_length=1)
    repo_id: str = Field(min_length=1)
    normalized_name: str = Field(min_length=1)
    ecosystem: Literal["python", "npm", "cargo"]
    specifiers: List[DependencySpecifier] = Field(default_factory=list)
    known_import_roots: List[str] = Field(default_factory=list)
    provenance: FactProvenance


class FrameworkEntity(BaseModel):
    """Inferred technology or framework classification."""

    id: str = Field(min_length=1)
    repo_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    category: str = Field(min_length=1)
    provenance: InferenceProvenance


class RepositorySnapshot(BaseModel):
    """Canonical top-level knowledge graph container returned by M2B."""

    id: str = Field(min_length=1)
    schema_version: str = Field(min_length=1)
    scanner_version: str = Field(min_length=1)
    commit_sha: Optional[str] = None
    content_fingerprint: str
    repository: RepositoryEntity
    directories: List[DirectoryEntity] = Field(default_factory=list)
    configurations: List[ConfigurationEntity] = Field(default_factory=list)
    dependencies: List[DependencyEntity] = Field(default_factory=list)
    frameworks: List[FrameworkEntity] = Field(default_factory=list)
    modules: List[ModuleEntity] = Field(default_factory=list)
    symbols: List[SymbolEntity] = Field(default_factory=list)
    file_inventory: List[DiscoveredFile] = Field(default_factory=list)
    file_fingerprints: List[FileFingerprint] = Field(default_factory=list)
    import_resolutions: List[ImportResolution] = Field(default_factory=list)
    edges: List[KnowledgeEdge] = Field(default_factory=list)

    @field_validator("commit_sha")
    @classmethod
    def _check_commit_sha(cls, v: Optional[str]) -> Optional[str]:
        return _validate_optional_commit_sha(v)

    @field_validator("content_fingerprint")
    @classmethod
    def _check_content_fingerprint(cls, v: str) -> str:
        if not _SHA256_64_RE.fullmatch(v):
            raise ValueError("content_fingerprint must be a 64-character lowercase hex SHA-256 digest")
        return v
