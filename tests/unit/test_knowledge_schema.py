"""Unit tests for the Repository Knowledge Schema (Milestone 2B.1)."""

import json
import pytest
from pydantic import ValidationError

from app.knowledge import (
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


def _fact_prov(source_file: str = "app/calc.py") -> FactProvenance:
    return FactProvenance(
        source_file=source_file,
        extraction_method="ast_parser",
        commit_sha="a" * 40,
        scanner_version="0.1.0",
    )


def _inf_prov(rule: str = "test_rule") -> InferenceProvenance:
    return InferenceProvenance(
        rule=rule,
        supporting_fact_ids=["fact:1"],
        confidence="high",
        commit_sha="a" * 40,
        scanner_version="0.1.0",
    )


def test_all_knowledge_models_construct_and_serialize():
    """Verify valid construction and JSON serialization of every M2A.11 schema model."""
    fp = _fact_prov()
    ip = _inf_prov()

    obs = ImportObservation(
        id="imp:mod:1:L1:0",
        module="pkg",
        bindings=[
            ImportBinding(binding_ordinal=0, imported_name="a", local_alias=None),
            ImportBinding(binding_ordinal=1, imported_name="a", local_alias="b"),
        ],
        is_from_import=True,
        level=0,
        line_number=1,
        provenance=fp,
    )
    res = ImportResolution(
        resolution_id="res:imp:mod:1:L1:0:1",
        observation_id=obs.id,
        binding_ordinal=1,
        imported_name="a",
        local_name="b",
        local_alias="b",
        target_kind="internal_module",
        target_id="mod:repo:app/pkg.py",
        resolved_symbol_id="sym:repo:app/pkg.py#a",
        resolved_module_name="pkg",
        provenance=ip,
    )
    repo = RepositoryEntity(
        id="repo:git:github.com/example/demo",
        name="demo",
        root_path="/tmp/demo",
        language_stats=[LanguageStat(language="Python", file_count=1, total_bytes=42)],
        commit_sha="a" * 40,
        provenance=_fact_prov("."),
    )
    directory = DirectoryEntity(
        id="dir:repo:app",
        repo_id=repo.id,
        path="app",
        name="app",
        provenance=_fact_prov("app"),
    )
    mod = ModuleEntity(
        id="mod:repo:app/calc.py",
        repo_id=repo.id,
        file_path="app/calc.py",
        module_name="app.calc",
        language="Python",
        size_bytes=42,
        is_test_file=False,
        directory_id=directory.id,
        import_observations=[obs],
        provenance=fp,
    )
    sym = SymbolEntity(
        id="sym:repo:app/calc.py#add",
        repo_id=repo.id,
        module_id=mod.id,
        kind="function",
        name="add",
        qualified_name="add",
        start_line=1,
        end_line=2,
        signature="def add(a: int, b: int) -> int",
        parameters=["a: int", "b: int"],
        return_annotation="int",
        is_async=False,
        roles=[],
        provenance=fp,
    )
    cfg = ConfigurationEntity(
        id="cfg:repo:pyproject.toml",
        repo_id=repo.id,
        file_path="pyproject.toml",
        file_type="pyproject.toml",
        project_name="demo",
        provenance=_fact_prov("pyproject.toml"),
    )
    dep = DependencyEntity(
        id="dep:repo:python:pydantic",
        repo_id=repo.id,
        normalized_name="pydantic",
        ecosystem="python",
        specifiers=[
            DependencySpecifier(
                source_file="pyproject.toml",
                group="default",
                specifier="pydantic>=2.6.0",
            )
        ],
        provenance=_fact_prov("pyproject.toml"),
    )
    fw = FrameworkEntity(
        id="fw:repo:pydantic",
        repo_id=repo.id,
        name="Pydantic",
        category="validation",
        provenance=ip,
    )
    df = DiscoveredFile(
        path="app/calc.py",
        size_bytes=42,
        extension=".py",
        language="Python",
    )
    ffp = FileFingerprint(
        file_path="app/calc.py",
        size_bytes=42,
        content_status="hashed",
        file_sha256="b" * 64,
    )
    tests_edge = KnowledgeEdge(
        id="edge:TESTS:sym:test->sym:add",
        source_id="sym:test",
        target_id=sym.id,
        relation_type="TESTS",
        metadata={
            "evidence_records": [
                TestEvidenceRecord(
                    evidence_type="call_and_import",
                    import_observation_id=obs.id,
                    rule="test_ast_call_match",
                    confidence="high",
                    supporting_fact_ids=["sym:test", obs.id, sym.id],
                ).model_dump()
            ]
        },
        provenance=ip,
    )

    snap = RepositorySnapshot(
        id="snap:1",
        schema_version="1.0.0",
        scanner_version="0.1.0",
        commit_sha="a" * 40,
        content_fingerprint="c" * 64,
        repository=repo,
        directories=[directory],
        configurations=[cfg],
        dependencies=[dep],
        frameworks=[fw],
        modules=[mod],
        symbols=[sym],
        file_inventory=[df],
        file_fingerprints=[ffp],
        import_resolutions=[res],
        edges=[tests_edge],
    )

    raw = json.loads(snap.model_dump_json())
    assert raw["modules"][0]["import_observations"][0]["bindings"][1]["local_alias"] == "b"
    assert raw["file_inventory"][0]["path"] == "app/calc.py"


def test_provenance_validation_errors():
    """Verify invalid provenance categories and missing supporting facts are rejected."""
    with pytest.raises(ValidationError):
        FactProvenance(
            category="INFERENCE",  # type: ignore[arg-type]
            source_file="a.py",
            extraction_method="ast",
            scanner_version="0.1.0",
        )

    with pytest.raises(ValidationError):
        InferenceProvenance(
            rule="r",
            supporting_fact_ids=[],
            confidence="high",
            scanner_version="0.1.0",
        )


def test_import_binding_and_observation_validation():
    """Verify non-negative, non-empty, contiguous 0-based ordinals are enforced."""
    fp = _fact_prov()

    with pytest.raises(ValidationError):
        ImportBinding(binding_ordinal=-1, imported_name="x")

    with pytest.raises(ValidationError):
        ImportObservation(
            id="imp:1",
            module="pkg",
            bindings=[],
            is_from_import=True,
            level=0,
            line_number=1,
            provenance=fp,
        )

    # Duplicate or non-contiguous ordinals must fail
    with pytest.raises(ValidationError):
        ImportObservation(
            id="imp:2",
            module="pkg",
            bindings=[
                ImportBinding(binding_ordinal=0, imported_name="a"),
                ImportBinding(binding_ordinal=2, imported_name="b"),
            ],
            is_from_import=True,
            level=0,
            line_number=1,
            provenance=fp,
        )


def test_file_fingerprint_validation():
    """Verify SHA-256 presence/absence rules for FileFingerprint."""
    FileFingerprint(
        file_path="img.png",
        size_bytes=100,
        content_status="skipped_binary",
        file_sha256=None,
    )

    with pytest.raises(ValidationError):
        FileFingerprint(
            file_path="a.py",
            size_bytes=10,
            content_status="hashed",
            file_sha256=None,
        )

    with pytest.raises(ValidationError):
        FileFingerprint(
            file_path="a.py",
            size_bytes=10,
            content_status="hashed",
            file_sha256="short",
        )

    with pytest.raises(ValidationError):
        FileFingerprint(
            file_path="img.png",
            size_bytes=100,
            content_status="skipped_oversized",
            file_sha256="a" * 64,
        )


def test_knowledge_edge_validation():
    """Verify disallowed relation types and missing edge metadata/provenance fail."""
    fp = _fact_prov()
    ip = _inf_prov()

    # Deferred BELONGS_TO must not be accepted in M2B.1
    with pytest.raises(ValidationError):
        KnowledgeEdge(
            id="edge:1",
            source_id="mod:1",
            target_id="comp:1",
            relation_type="BELONGS_TO",  # type: ignore[arg-type]
            provenance=ip,
        )

    with pytest.raises(ValidationError):
        KnowledgeEdge(
            id="edge:imp",
            source_id="mod:1",
            target_id="mod:2",
            relation_type="IMPORTS",
            metadata={},
            provenance=ip,
        )

    with pytest.raises(ValidationError):
        KnowledgeEdge(
            id="edge:tests",
            source_id="sym:1",
            target_id="sym:2",
            relation_type="TESTS",
            metadata={},
            provenance=fp,
        )


def test_mutable_defaults_not_shared():
    """Verify default_factory prevents shared mutable state across instances."""
    fp = _fact_prov()
    s1 = SymbolEntity(
        id="sym:1",
        repo_id="repo:1",
        module_id="mod:1",
        kind="function",
        name="f1",
        qualified_name="f1",
        start_line=1,
        provenance=fp,
    )
    s2 = SymbolEntity(
        id="sym:2",
        repo_id="repo:1",
        module_id="mod:1",
        kind="function",
        name="f2",
        qualified_name="f2",
        start_line=3,
        provenance=fp,
    )
    s1.roles.append("test_case")
    assert s2.roles == []


def test_import_resolution_invariants_positive_and_negative():
    """Verify ImportResolution cross-field invariants for all five target_kind values."""
    ip = _inf_prov()

    # Positive: stdlib, ambiguous, unresolved
    stdlib_res = ImportResolution(
        resolution_id="res:1:0",
        observation_id="imp:1",
        binding_ordinal=0,
        imported_name="os",
        local_name="os",
        target_kind="stdlib",
        target_id=None,
        resolved_module_name="os",
        provenance=ip,
    )
    assert stdlib_res.target_id is None

    amb_res = ImportResolution(
        resolution_id="res:2:0",
        observation_id="imp:2",
        binding_ordinal=0,
        imported_name="google",
        local_name="google",
        target_kind="ambiguous",
        target_id=None,
        candidate_target_ids=["dep:google-genai", "dep:google-auth"],
        unresolved_reason="ambiguous_distribution_match",
        provenance=ip,
    )
    assert amb_res.unresolved_reason == "ambiguous_distribution_match"

    unres = ImportResolution(
        resolution_id="res:3:0",
        observation_id="imp:3",
        binding_ordinal=0,
        imported_name="missing",
        local_name="missing",
        target_kind="unresolved",
        target_id=None,
        unresolved_reason="not_in_repo_or_manifests",
        provenance=ip,
    )
    assert unres.unresolved_reason == "not_in_repo_or_manifests"

    # Negative: internal_module / external_dependency without target_id
    for kind in ("internal_module", "external_dependency"):
        with pytest.raises(ValidationError):
            ImportResolution(
                resolution_id="res:bad:0",
                observation_id="imp:bad",
                binding_ordinal=0,
                imported_name="x",
                local_name="x",
                target_kind=kind,  # type: ignore[arg-type]
                target_id=None,
                provenance=ip,
            )

    # Negative: stdlib/ambiguous/unresolved with non-None target_id
    for kind in ("stdlib", "ambiguous", "unresolved"):
        with pytest.raises(ValidationError):
            ImportResolution(
                resolution_id="res:bad2:0",
                observation_id="imp:bad2",
                binding_ordinal=0,
                imported_name="x",
                local_name="x",
                target_kind=kind,  # type: ignore[arg-type]
                target_id="mod:should_be_none",
                candidate_target_ids=["dep:a"] if kind == "ambiguous" else [],
                unresolved_reason="ambiguous_distribution_match" if kind == "ambiguous" else "not_in_repo_or_manifests",
                provenance=ip,
            )

    # Negative: ambiguous without candidate_target_ids or wrong unresolved_reason
    with pytest.raises(ValidationError):
        ImportResolution(
            resolution_id="res:amb1:0",
            observation_id="imp:amb1",
            binding_ordinal=0,
            imported_name="google",
            local_name="google",
            target_kind="ambiguous",
            candidate_target_ids=[],
            unresolved_reason="ambiguous_distribution_match",
            provenance=ip,
        )

    with pytest.raises(ValidationError):
        ImportResolution(
            resolution_id="res:amb2:0",
            observation_id="imp:amb2",
            binding_ordinal=0,
            imported_name="google",
            local_name="google",
            target_kind="ambiguous",
            candidate_target_ids=["dep:a", "dep:b"],
            unresolved_reason="not_in_repo_or_manifests",
            provenance=ip,
        )

    # Negative: unresolved without unresolved_reason
    with pytest.raises(ValidationError):
        ImportResolution(
            resolution_id="res:unres:0",
            observation_id="imp:unres",
            binding_ordinal=0,
            imported_name="x",
            local_name="x",
            target_kind="unresolved",
            unresolved_reason=None,
            provenance=ip,
        )


def test_tests_edge_retains_validated_models_and_rejects_malformed():
    """Verify KnowledgeEdge retains TestEvidenceRecord models and rejects invalid inputs."""
    ip = _inf_prov()
    fp = _fact_prov()

    # Valid dict evidence is coerced and retained as TestEvidenceRecord model
    edge = KnowledgeEdge(
        id="edge:TESTS:sym:t->sym:target",
        source_id="sym:t",
        target_id="sym:target",
        relation_type="TESTS",
        metadata={
            "evidence_records": [
                {
                    "evidence_type": "call_and_import",
                    "import_observation_id": "imp:1",
                    "rule": "test_ast_call_match",
                    "confidence": "high",
                    "supporting_fact_ids": ["sym:t", "imp:1", "sym:target"],
                }
            ]
        },
        provenance=ip,
    )
    assert isinstance(edge.metadata["evidence_records"][0], TestEvidenceRecord)
    serialized = json.loads(edge.model_dump_json())
    assert serialized["metadata"]["evidence_records"][0]["evidence_type"] == "call_and_import"

    # Empty evidence_records rejected
    with pytest.raises(ValidationError):
        KnowledgeEdge(
            id="edge:TESTS:1",
            source_id="sym:t",
            target_id="sym:target",
            relation_type="TESTS",
            metadata={"evidence_records": []},
            provenance=ip,
        )

    # Malformed evidence record rejected
    with pytest.raises(ValidationError):
        KnowledgeEdge(
            id="edge:TESTS:2",
            source_id="sym:t",
            target_id="sym:target",
            relation_type="TESTS",
            metadata={"evidence_records": [{"evidence_type": "invalid_type"}]},
            provenance=ip,
        )

    # FactProvenance on TESTS edge rejected
    with pytest.raises(ValidationError):
        KnowledgeEdge(
            id="edge:TESTS:3",
            source_id="sym:t",
            target_id="sym:target",
            relation_type="TESTS",
            metadata={"evidence_records": [edge.metadata["evidence_records"][0]]},
            provenance=fp,
        )


def test_knowledge_edge_relation_provenance_categories():
    """Verify all 6 relation types enforce their required provenance category."""
    fp = _fact_prov()
    ip = _inf_prov()

    valid_imports_meta = {
        "observation_id": "imp:mod:L1:0",
        "line_number": 1,
        "bindings": [
            {
                "binding_ordinal": 0,
                "imported_name": "calc",
                "local_name": "calc",
                "local_alias": None,
            }
        ],
        "is_from_import": True,
        "level": 1,
    }
    valid_tests_meta = {
        "evidence_records": [
            {
                "evidence_type": "call_and_import",
                "import_observation_id": "imp:1",
                "rule": "test_ast_call_match",
                "confidence": "high",
                "supporting_fact_ids": ["sym:t"],
            }
        ]
    }

    fact_relations = [
        ("CONTAINS", {"path": "app/calc.py"}),
        ("DEFINES", {}),
        ("DECLARES", {"specifier": ">=1.0"}),
    ]
    for rel, meta in fact_relations:
        edge = KnowledgeEdge(
            id=f"edge:{rel}:a->b",
            source_id="a",
            target_id="b",
            relation_type=rel,
            metadata=meta,
            provenance=fp,
        )
        assert edge.provenance.category == "FACT"
        with pytest.raises(ValidationError):
            KnowledgeEdge(
                id=f"edge:{rel}:bad",
                source_id="a",
                target_id="b",
                relation_type=rel,
                metadata=meta,
                provenance=ip,
            )

    inference_relations = [
        ("IMPORTS", valid_imports_meta),
        ("USES_FRAMEWORK", {"framework": "fastapi"}),
        ("TESTS", valid_tests_meta),
    ]
    for rel, meta in inference_relations:
        edge = KnowledgeEdge(
            id=f"edge:{rel}:a->b",
            source_id="a",
            target_id="b",
            relation_type=rel,
            metadata=meta,
            provenance=ip,
        )
        assert edge.provenance.category == "INFERENCE"
        with pytest.raises(ValidationError):
            KnowledgeEdge(
                id=f"edge:{rel}:bad",
                source_id="a",
                target_id="b",
                relation_type=rel,
                metadata=meta,
                provenance=fp,
            )


def test_imports_edge_metadata_validation_and_preservation():
    """Verify IMPORTS metadata validation enforces M2A.11 fields without dropping extras."""
    ip = _inf_prov()
    base_meta = {
        "observation_id": "imp:mod:L3:0",
        "line_number": 3,
        "bindings": [
            {
                "binding_ordinal": 0,
                "imported_name": "add",
                "local_name": "add_fn",
                "local_alias": "add_fn",
                "extra_binding_field": "kept",
            }
        ],
        "is_from_import": True,
        "level": 0,
        "extra_edge_field": "preserved",
    }

    edge = KnowledgeEdge(
        id="edge:IMPORTS:m1->m2#imp:mod:L3:0",
        source_id="m1",
        target_id="m2",
        relation_type="IMPORTS",
        metadata=base_meta,
        provenance=ip,
    )
    assert edge.metadata["extra_edge_field"] == "preserved"
    assert edge.metadata["bindings"][0]["extra_binding_field"] == "kept"

    # Valid multi-binding contiguous 0-based ordinals (0, 1) with extra fields preserved
    multi_edge = KnowledgeEdge(
        id="edge:IMPORTS:m1->m2#imp:mod:L4:0",
        source_id="m1",
        target_id="m2",
        relation_type="IMPORTS",
        metadata={
            **base_meta,
            "observation_id": "imp:mod:L4:0",
            "line_number": 4,
            "bindings": [
                {
                    "binding_ordinal": 0,
                    "imported_name": "add",
                    "local_name": "add",
                    "local_alias": None,
                    "custom": "b0",
                },
                {
                    "binding_ordinal": 1,
                    "imported_name": "add",
                    "local_name": "add_alias",
                    "local_alias": "add_alias",
                    "custom": "b1",
                },
            ],
        },
        provenance=ip,
    )
    assert [b["binding_ordinal"] for b in multi_edge.metadata["bindings"]] == [0, 1]
    assert multi_edge.metadata["bindings"][1]["custom"] == "b1"
    assert multi_edge.metadata["extra_edge_field"] == "preserved"

    invalid_metadata_cases = [
        {**base_meta, "observation_id": ""},
        {**base_meta, "line_number": 0},
        {**base_meta, "line_number": True},
        {**base_meta, "is_from_import": "true"},
        {**base_meta, "level": -1},
        {**base_meta, "level": False},
        {**base_meta, "bindings": []},
        {
            **base_meta,
            "bindings": [{"binding_ordinal": 0, "imported_name": "a", "local_name": "a"}],
        },
        {
            **base_meta,
            "bindings": [
                {
                    "binding_ordinal": True,
                    "imported_name": "a",
                    "local_name": "a",
                    "local_alias": None,
                }
            ],
        },
        {
            **base_meta,
            "bindings": [
                {
                    "binding_ordinal": False,
                    "imported_name": "a",
                    "local_name": "a",
                    "local_alias": None,
                }
            ],
        },
        {
            **base_meta,
            "bindings": [
                {
                    "imported_name": "a",
                    "local_name": "a",
                    "local_alias": None,
                }
            ],
        },
        {
            **base_meta,
            "bindings": [
                {
                    "binding_ordinal": -1,
                    "imported_name": "a",
                    "local_name": "a",
                    "local_alias": None,
                }
            ],
        },
        {
            **base_meta,
            "bindings": [
                {
                    "binding_ordinal": 1,
                    "imported_name": "a",
                    "local_name": "a",
                    "local_alias": None,
                }
            ],
        },
        {
            **base_meta,
            "bindings": [
                {
                    "binding_ordinal": 0,
                    "imported_name": "a",
                    "local_name": "a",
                    "local_alias": None,
                },
                {
                    "binding_ordinal": 0,
                    "imported_name": "b",
                    "local_name": "b",
                    "local_alias": None,
                },
            ],
        },
        {
            **base_meta,
            "bindings": [
                {
                    "binding_ordinal": 0,
                    "imported_name": "a",
                    "local_name": "a",
                    "local_alias": None,
                },
                {
                    "binding_ordinal": 2,
                    "imported_name": "b",
                    "local_name": "b",
                    "local_alias": None,
                },
            ],
        },
        {
            **base_meta,
            "bindings": [
                {
                    "binding_ordinal": 1,
                    "imported_name": "a",
                    "local_name": "a",
                    "local_alias": None,
                },
                {
                    "binding_ordinal": 0,
                    "imported_name": "b",
                    "local_name": "b",
                    "local_alias": None,
                },
            ],
        },
        {
            **base_meta,
            "bindings": [
                {
                    "binding_ordinal": 0,
                    "imported_name": "",
                    "local_name": "a",
                    "local_alias": None,
                }
            ],
        },
        {
            **base_meta,
            "bindings": [
                {
                    "binding_ordinal": 0,
                    "imported_name": "a",
                    "local_name": "",
                    "local_alias": None,
                }
            ],
        },
        {
            **base_meta,
            "bindings": [
                {
                    "binding_ordinal": 0,
                    "imported_name": "a",
                    "local_name": "a",
                    "local_alias": "",
                }
            ],
        },
    ]

    for bad_meta in invalid_metadata_cases:
        with pytest.raises(ValidationError):
            KnowledgeEdge(
                id="edge:IMPORTS:bad",
                source_id="m1",
                target_id="m2",
                relation_type="IMPORTS",
                metadata=bad_meta,
                provenance=ip,
            )


def test_import_resolution_tightened_invariants():
    """Verify tightened ImportResolution cross-field invariants."""
    ip = _inf_prov()

    # Valid internal_module with resolved_symbol_id
    res_ok = ImportResolution(
        resolution_id="res:ok:0",
        observation_id="imp:ok",
        binding_ordinal=0,
        imported_name="add",
        local_name="add",
        target_kind="internal_module",
        target_id="mod:app/calc.py",
        resolved_symbol_id="sym:app/calc.py#add",
        provenance=ip,
    )
    assert res_ok.resolved_symbol_id == "sym:app/calc.py#add"

    # Negative: candidate_target_ids non-empty for non-ambiguous
    with pytest.raises(ValidationError):
        ImportResolution(
            resolution_id="res:bad_cand:0",
            observation_id="imp:1",
            binding_ordinal=0,
            imported_name="os",
            local_name="os",
            target_kind="stdlib",
            resolved_module_name="os",
            candidate_target_ids=["dep:os"],
            provenance=ip,
        )

    # Negative: unresolved using ambiguous_distribution_match
    with pytest.raises(ValidationError):
        ImportResolution(
            resolution_id="res:bad_reason:0",
            observation_id="imp:2",
            binding_ordinal=0,
            imported_name="x",
            local_name="x",
            target_kind="unresolved",
            unresolved_reason="ambiguous_distribution_match",
            provenance=ip,
        )

    # Negative: resolved_symbol_id set on non-internal_module
    with pytest.raises(ValidationError):
        ImportResolution(
            resolution_id="res:bad_sym:0",
            observation_id="imp:3",
            binding_ordinal=0,
            imported_name="BaseModel",
            local_name="BaseModel",
            target_kind="external_dependency",
            target_id="dep:pydantic",
            resolved_symbol_id="sym:fake",
            provenance=ip,
        )

    # Negative: unresolved_reason set on resolved target_kind
    for kind, extra in [
        ("internal_module", {"target_id": "mod:a"}),
        ("stdlib", {"resolved_module_name": "os"}),
        ("external_dependency", {"target_id": "dep:pydantic"}),
    ]:
        with pytest.raises(ValidationError):
            ImportResolution(
                resolution_id=f"res:bad_unres_{kind}:0",
                observation_id="imp:4",
                binding_ordinal=0,
                imported_name="x",
                local_name="x",
                target_kind=kind,
                unresolved_reason="not_in_repo_or_manifests",
                provenance=ip,
                **extra,
            )


def test_directory_entity_role_hint_with_inference_provenance():
    """Verify DirectoryEntity.role_hint directly carries InferenceProvenance and serializes cleanly."""
    fp = _fact_prov("tests")
    ip = InferenceProvenance(
        rule="directory_role:tests",
        confidence="high",
        supporting_fact_ids=["dir:repo:tests"],
        scanner_version="0.1.0",
    )

    d = DirectoryEntity(
        id="dir:repo:tests",
        repo_id="repo:1",
        path="tests",
        name="tests",
        parent_dir_id=None,
        role_hint=ip,
        provenance=fp,
    )
    assert d.role_hint is not None
    assert d.role_hint.category == "INFERENCE"
    assert d.role_hint.rule == "directory_role:tests"

    payload = json.loads(d.model_dump_json())
    assert payload["role_hint"]["category"] == "INFERENCE"
    assert payload["role_hint"]["rule"] == "directory_role:tests"

    with pytest.raises(ValidationError):
        DirectoryEntity(
            id="dir:repo:tests",
            repo_id="repo:1",
            path="tests",
            name="tests",
            parent_dir_id=None,
            role_hint=fp,  # type: ignore[arg-type]
            provenance=fp,
        )
