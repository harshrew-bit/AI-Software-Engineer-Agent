"""Unit tests for M2C.1 canonical hashing and SQLite DDL schema."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from pathlib import Path

import pytest
from sqlalchemy import CheckConstraint, ForeignKeyConstraint, UniqueConstraint, create_engine, inspect, text
from sqlalchemy.exc import IntegrityError

from app.knowledge.db_schema import knowledge_metadata
from app.knowledge.hashing import (
    canonical_fact_hash,
    fact_hash,
    import_observation_hash,
    inference_hash,
)
from app.knowledge.schema import (
    ConfigurationEntity,
    DependencyEntity,
    DependencySpecifier,
    DirectoryEntity,
    FactProvenance,
    FrameworkEntity,
    ImportBinding,
    ImportObservation,
    InferenceProvenance,
    ModuleEntity,
    RepositoryEntity,
    SymbolEntity,
)
from app.models.db_models import Base as TaskBase
from app.repository_scanner.models import LanguageStat

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _sha256_expected(obj: object) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _fact_prov(
    source_file: str = "app/calc.py",
    *,
    start_line: int | None = None,
    end_line: int | None = None,
    commit_sha: str | None = "a" * 40,
    scanner_version: str = "0.1.0",
) -> FactProvenance:
    return FactProvenance(
        source_file=source_file,
        start_line=start_line,
        end_line=end_line,
        extraction_method="ast_parser",
        commit_sha=commit_sha,
        scanner_version=scanner_version,
    )


def test_import_observation_hash_projection_and_invariance():
    """ImportObservation hash matches Section 6.1 projection and ignores id/line_number/provenance."""
    obs1 = ImportObservation(
        id="imp:mod:repo:app/calc.py:L1:0",
        module="app.calc",
        bindings=[
            ImportBinding(binding_ordinal=0, imported_name="Calculator", local_alias="C"),
            ImportBinding(binding_ordinal=1, imported_name="helper", local_alias=None),
        ],
        is_from_import=True,
        level=0,
        line_number=1,
        provenance=_fact_prov("app/calc.py", start_line=1, end_line=1),
    )
    obs2 = obs1.model_copy(
        update={
            "id": "imp:mod:repo:app/calc.py:L99:2",
            "line_number": 99,
            "provenance": _fact_prov("app/calc.py", commit_sha="b" * 40, scanner_version="9.9.9"),
        }
    )

    h1 = import_observation_hash(obs1)
    assert _SHA256_RE.fullmatch(h1)
    assert h1 == _sha256_expected(
        ["app.calc", [[0, "Calculator", "C"], [1, "helper", None]], True, 0]
    )
    assert h1 == import_observation_hash(obs2)
    assert canonical_fact_hash(obs1) == h1

    # Semantic changes alter hash
    changed_level = obs1.model_copy(update={"level": 1})
    changed_alias = obs1.model_copy(
        update={
            "bindings": [
                ImportBinding(binding_ordinal=0, imported_name="Calculator", local_alias="Calc"),
                ImportBinding(binding_ordinal=1, imported_name="helper", local_alias=None),
            ]
        }
    )
    assert import_observation_hash(changed_level) != h1
    assert import_observation_hash(changed_alias) != h1


def test_fact_hash_for_all_six_entity_types_and_exclusions():
    """Verify exact Section 6.1 projections, exclusions, sorting, and ordered list sensitivity."""
    # 1. RepositoryEntity: sorted language_stats; excludes root_path, remote_url, default_branch, commit_sha, provenance
    repo1 = RepositoryEntity(
        id="repo:git:github.com/example/demo",
        name="demo",
        root_path="/tmp/a",
        language_stats=[
            LanguageStat(language="TOML", file_count=1, total_bytes=50),
            LanguageStat(language="Python", file_count=3, total_bytes=300),
        ],
        remote_url="https://github.com/example/demo.git",
        default_branch="main",
        commit_sha="a" * 40,
        provenance=_fact_prov("."),
    )
    repo2 = repo1.model_copy(
        update={
            "root_path": "/different/root",
            "remote_url": None,
            "default_branch": "develop",
            "commit_sha": "b" * 40,
            "language_stats": list(reversed(repo1.language_stats)),
            "provenance": _fact_prov(".", commit_sha="b" * 40, scanner_version="0.2.0"),
        }
    )
    assert fact_hash(repo1) == fact_hash(repo2)
    assert fact_hash(repo1) == _sha256_expected(
        {
            "type": "Repository",
            "id": repo1.id,
            "name": "demo",
            "language_stats": [["Python", 3, 300], ["TOML", 1, 50]],
        }
    )
    assert fact_hash(repo1.model_copy(update={"name": "renamed"})) != fact_hash(repo1)

    # 2. DirectoryEntity: excludes repo_id, role_hint, provenance
    d1 = DirectoryEntity(
        id="dir:repo:app/sub",
        repo_id=repo1.id,
        path="app/sub",
        name="sub",
        parent_dir_id="dir:repo:app",
        role_hint=None,
        provenance=_fact_prov("app/sub"),
    )
    d2 = d1.model_copy(
        update={
            "repo_id": "repo:other",
            "role_hint": InferenceProvenance(
                rule="dir_role",
                supporting_fact_ids=[d1.id],
                confidence="medium",
                scanner_version="0.1.0",
            ),
            "provenance": _fact_prov("app/sub", commit_sha="b" * 40),
        }
    )
    assert fact_hash(d1) == fact_hash(d2)
    assert fact_hash(d1.model_copy(update={"parent_dir_id": None})) != fact_hash(d1)

    # 3. ModuleEntity: sorted import_hashes; excludes size_bytes, line_count, test_framework, directory_id, repo_id, provenance
    obs_a = ImportObservation(
        id="imp:m:L1:0",
        module="os",
        bindings=[ImportBinding(binding_ordinal=0, imported_name="os")],
        is_from_import=False,
        level=0,
        line_number=1,
        provenance=_fact_prov("app/calc.py"),
    )
    obs_b = ImportObservation(
        id="imp:m:L2:0",
        module="sys",
        bindings=[ImportBinding(binding_ordinal=0, imported_name="sys")],
        is_from_import=False,
        level=0,
        line_number=2,
        provenance=_fact_prov("app/calc.py"),
    )
    m1 = ModuleEntity(
        id="mod:repo:app/calc.py",
        repo_id=repo1.id,
        file_path="app/calc.py",
        module_name="app.calc",
        language="Python",
        size_bytes=100,
        is_test_file=False,
        line_count=10,
        docstring="Calc module.",
        parse_error=None,
        directory_id="dir:repo:app",
        test_framework=None,
        import_observations=[obs_a, obs_b],
        provenance=_fact_prov("app/calc.py"),
    )
    m2 = m1.model_copy(
        update={
            "size_bytes": 999,
            "line_count": 200,
            "test_framework": "pytest",
            "directory_id": None,
            "import_observations": [obs_b.model_copy(update={"line_number": 90}), obs_a],
            "provenance": _fact_prov("app/calc.py", commit_sha="c" * 40),
        }
    )
    assert fact_hash(m1) == fact_hash(m2)
    assert fact_hash(m1.model_copy(update={"docstring": "Changed"})) != fact_hash(m1)

    # 4. SymbolEntity: preserves parameters/bases/decorators order; excludes start_line, end_line, roles, provenance
    s1 = SymbolEntity(
        id="sym:repo:app/calc.py#Calc.add",
        repo_id=repo1.id,
        module_id=m1.id,
        kind="method",
        name="add",
        qualified_name="Calc.add",
        start_line=10,
        end_line=15,
        parent_symbol_id="sym:repo:app/calc.py#Calc",
        signature="def add(self, a: int, b: int) -> int",
        parameters=["self", "a: int", "b: int"],
        return_annotation="int",
        is_async=False,
        bases=["BaseA", "BaseB"],
        decorators=["dec1", "dec2"],
        docstring="Add numbers.",
        roles=["test_case"],
        provenance=_fact_prov("app/calc.py", start_line=10, end_line=15),
    )
    s2 = s1.model_copy(
        update={
            "start_line": 42,
            "end_line": 50,
            "roles": [],
            "provenance": _fact_prov("app/calc.py", start_line=42, end_line=50, commit_sha="b" * 40),
        }
    )
    assert fact_hash(s1) == fact_hash(s2)
    # Ordered lists must be order-sensitive
    assert fact_hash(s1.model_copy(update={"parameters": ["self", "b: int", "a: int"]})) != fact_hash(s1)
    assert fact_hash(s1.model_copy(update={"bases": ["BaseB", "BaseA"]})) != fact_hash(s1)
    assert fact_hash(s1.model_copy(update={"decorators": ["dec2", "dec1"]})) != fact_hash(s1)

    # 5. ConfigurationEntity: includes metadata, project fields; excludes repo_id, provenance
    c1 = ConfigurationEntity(
        id="cfg:repo:pyproject.toml",
        repo_id=repo1.id,
        file_path="pyproject.toml",
        file_type="pyproject.toml",
        project_name="demo",
        project_version="0.1.0",
        requires_python=">=3.11",
        metadata={"b": 2, "a": 1},
        provenance=_fact_prov("pyproject.toml"),
    )
    c2 = c1.model_copy(
        update={
            "repo_id": "repo:other",
            "metadata": {"a": 1, "b": 2},  # canonical sort_keys=True JSON produces identical hash
            "provenance": _fact_prov("pyproject.toml", scanner_version="0.9.0"),
        }
    )
    assert fact_hash(c1) == fact_hash(c2)
    assert fact_hash(c1.model_copy(update={"project_version": "0.2.0"})) != fact_hash(c1)

    # 6. DependencyEntity: sorted specifiers; excludes repo_id, known_import_roots, provenance
    dep1 = DependencyEntity(
        id="dep:repo:python:pydantic",
        repo_id=repo1.id,
        normalized_name="pydantic",
        ecosystem="python",
        specifiers=[
            DependencySpecifier(source_file="requirements.txt", group="default", specifier="pydantic>=2.0"),
            DependencySpecifier(source_file="pyproject.toml", group="dev", specifier="pydantic>=2.6"),
        ],
        known_import_roots=["pydantic"],
        provenance=_fact_prov("pyproject.toml"),
    )
    dep2 = dep1.model_copy(
        update={
            "specifiers": list(reversed(dep1.specifiers)),
            "known_import_roots": ["pydantic", "extra"],
            "provenance": _fact_prov("requirements.txt", commit_sha=None),
        }
    )
    assert fact_hash(dep1) == fact_hash(dep2)
    assert fact_hash(dep1.model_copy(update={"normalized_name": "fastapi"})) != fact_hash(dep1)

    with pytest.raises(TypeError, match="Unsupported entity type"):
        fact_hash(obs_a)  # type: ignore[arg-type]


def test_inference_hash_with_dependency_and_import_observation_and_errors():
    """Verify inference_hash combines FACT entity hashes + ImportObservation hashes cleanly."""
    dep = DependencyEntity(
        id="dep:repo:python:fastapi",
        repo_id="repo:1",
        normalized_name="fastapi",
        ecosystem="python",
        specifiers=[DependencySpecifier(source_file="pyproject.toml", group="default", specifier="fastapi>=0.110")],
        known_import_roots=["fastapi"],
        provenance=_fact_prov("pyproject.toml"),
    )
    obs = ImportObservation(
        id="imp:mod:L1:0",
        module="fastapi",
        bindings=[ImportBinding(binding_ordinal=0, imported_name="FastAPI")],
        is_from_import=True,
        level=0,
        line_number=1,
        provenance=_fact_prov("app/main.py"),
    )
    fw = FrameworkEntity(
        id="fw:repo:fastapi",
        repo_id="repo:1",
        name="FastAPI",
        category="web_framework",
        provenance=InferenceProvenance(
            rule="framework_manifest_and_import_match",
            supporting_fact_ids=[dep.id, obs.id],
            confidence="high",
            commit_sha="a" * 40,
            scanner_version="0.1.0",
        ),
    )

    h_entities = inference_hash(fw, {dep.id: dep, obs.id: obs})
    h_precomputed = inference_hash(
        fw,
        {dep.id: fact_hash(dep), obs.id: import_observation_hash(obs)},
    )
    assert _SHA256_RE.fullmatch(h_entities)
    assert h_entities == h_precomputed

    # Blank-line shift / commit_sha / scanner_version change does not invalidate inference_hash
    obs_shifted = obs.model_copy(update={"line_number": 25})
    fw_other_commit = fw.model_copy(
        update={
            "provenance": fw.provenance.model_copy(
                update={"commit_sha": "b" * 40, "scanner_version": "0.9.0"}
            )
        }
    )
    assert inference_hash(fw_other_commit, {dep.id: dep, obs.id: obs_shifted}) == h_entities

    # Mutating confidence, rule, supporting fact semantic content, or missing ID changes / raises
    fw_med = fw.model_copy(update={"provenance": fw.provenance.model_copy(update={"confidence": "medium"})})
    assert inference_hash(fw_med, {dep.id: dep, obs.id: obs}) != h_entities

    dep_changed = dep.model_copy(
        update={
            "specifiers": [
                DependencySpecifier(source_file="pyproject.toml", group="default", specifier="fastapi>=0.115")
            ]
        }
    )
    assert inference_hash(fw, {dep.id: dep_changed, obs.id: obs}) != h_entities

    with pytest.raises(ValueError, match="Missing supporting fact"):
        inference_hash(fw, {dep.id: dep})

    with pytest.raises(ValueError, match="64-character lowercase hex SHA-256"):
        inference_hash(fw, {dep.id: "not-a-sha256", obs.id: obs})

    with pytest.raises(ValueError, match="64-character lowercase hex SHA-256"):
        inference_hash(fw, {dep.id: fact_hash(dep).upper(), obs.id: obs})

    # Mismatched mapping key vs DependencyEntity.id raises ValueError identifying both IDs
    wrong_dep = dep.model_copy(update={"id": "dep:repo:python:wrong"})
    with pytest.raises(ValueError, match=r"dep:repo:python:fastapi.*dep:repo:python:wrong"):
        inference_hash(fw, {dep.id: wrong_dep, obs.id: obs})

    # Mismatched mapping key vs ImportObservation.id raises ValueError identifying both IDs
    wrong_obs = obs.model_copy(update={"id": "imp:mod:L99:0"})
    with pytest.raises(ValueError, match=r"imp:mod:L1:0.*imp:mod:L99:0"):
        inference_hash(fw, {dep.id: dep, obs.id: wrong_obs})


def test_knowledge_ddl_metadata_constraints_fks_and_sqlite_enforcement(tmp_path: Path):
    """Inspect SQLAlchemy Core metadata and verify actual SQLite PK/FK/RESTRICT/CHECK behavior."""
    expected_tables = {
        "repository_snapshots",
        "discovered_files",
        "file_fingerprints",
        "knowledge_nodes",
        "knowledge_edges",
        "import_resolutions",
        "generated_annotations",
    }
    assert set(knowledge_metadata.tables.keys()) == expected_tables
    # Completely independent of TaskBase metadata
    assert set(knowledge_metadata.tables.keys()).isdisjoint(set(TaskBase.metadata.tables.keys()))

    # Verify knowledge_nodes columns & constraints programmatically
    nodes_tbl = knowledge_metadata.tables["knowledge_nodes"]
    assert [c.name for c in nodes_tbl.primary_key.columns] == ["snapshot_id", "entity_id"]
    assert "ordinal" in nodes_tbl.c
    assert any(
        isinstance(c, UniqueConstraint) and [col.name for col in c.columns] == ["snapshot_id", "entity_type", "ordinal"]
        for c in nodes_tbl.constraints
    )
    assert {"ix_nodes_type_path", "ix_nodes_type_qname"} <= {idx.name for idx in nodes_tbl.indexes}

    # Verify ON DELETE RESTRICT on graph/file composite FKs vs CASCADE on snapshot_id
    def fk_by_name(table_name: str) -> dict[str, ForeignKeyConstraint]:
        tbl = knowledge_metadata.tables[table_name]
        return {
            c.name: c
            for c in tbl.constraints
            if isinstance(c, ForeignKeyConstraint) and c.name
        }

    edge_fks = fk_by_name("knowledge_edges")
    assert edge_fks["fk_knowledge_edges_source_node"].ondelete == "RESTRICT"
    assert edge_fks["fk_knowledge_edges_target_node"].ondelete == "RESTRICT"
    res_fks = fk_by_name("import_resolutions")
    assert res_fks["fk_import_resolutions_source_module"].ondelete == "RESTRICT"
    assert res_fks["fk_import_resolutions_target_node"].ondelete == "RESTRICT"
    assert res_fks["fk_import_resolutions_resolved_symbol"].ondelete == "RESTRICT"
    fp_fks = fk_by_name("file_fingerprints")
    assert fp_fks["fk_file_fingerprints_discovered_file"].ondelete == "RESTRICT"

    # Real SQLite DDL creation and pragma inspection
    db_path = tmp_path / "ddl_test.db"
    engine = create_engine(f"sqlite:///{db_path}")
    knowledge_metadata.create_all(engine)

    insp = inspect(engine)
    assert set(insp.get_table_names()) == expected_tables
    assert any(
        idx["name"] == "ix_edges_source" and idx["column_names"] == ["snapshot_id", "source_id", "relation_type"]
        for idx in insp.get_indexes("knowledge_edges")
    )
    assert any(
        idx["name"] == "ix_import_resolutions_kind" and idx["column_names"] == ["snapshot_id", "target_kind"]
        for idx in insp.get_indexes("import_resolutions")
    )

    # Verify SQLite runtime CHECK & ON DELETE RESTRICT enforcement with PRAGMA foreign_keys = ON
    with engine.connect() as conn:
        conn.execute(text("PRAGMA foreign_keys = ON"))
        conn.execute(
            text(
                "INSERT INTO repository_snapshots (id, repo_id, commit_sha, content_fingerprint, schema_version, scanner_version, created_at) "
                "VALUES ('s1', 'r1', NULL, :fp, '1.0.0', '0.1.0', '2026-11-29T00:00:00')"
            ),
            {"fp": "0" * 64},
        )
        conn.execute(
            text(
                "INSERT INTO knowledge_nodes (snapshot_id, entity_id, entity_type, ordinal, file_path, qualified_name, content_hash, payload_json) "
                "VALUES ('s1', 'n1', 'Repository', 0, '.', 'demo', :ch, '{}'), "
                "('s1', 'n2', 'Directory', 0, 'app', NULL, :ch, '{}')"
            ),
            {"ch": "1" * 64},
        )
        conn.execute(
            text(
                "INSERT INTO knowledge_edges (snapshot_id, edge_id, relation_type, source_id, target_id, origin, payload_json) "
                "VALUES ('s1', 'e1', 'CONTAINS', 'n1', 'n2', 'FACT', '{}')"
            )
        )
        conn.commit()

        # Deleting a referenced node fails due to ON DELETE RESTRICT
        with pytest.raises(IntegrityError):
            conn.execute(
                text("DELETE FROM knowledge_nodes WHERE snapshot_id = 's1' AND entity_id = 'n2'")
            )
        conn.rollback()
        conn.execute(text("PRAGMA foreign_keys = ON"))

        # Dangling edge target fails FK check
        with pytest.raises(IntegrityError):
            conn.execute(
                text(
                    "INSERT INTO knowledge_edges (snapshot_id, edge_id, relation_type, source_id, target_id, origin, payload_json) "
                    "VALUES ('s1', 'e2', 'CONTAINS', 'n1', 'missing', 'FACT', '{}')"
                )
            )
        conn.rollback()

        # CHECK constraint rejects invalid file_fingerprints status/sha256 invariant
        conn.execute(
            text(
                "INSERT INTO discovered_files (snapshot_id, file_path, size_bytes, extension, language, is_binary, is_test_file, skipped_reason) "
                "VALUES ('s1', 'a.py', 10, '.py', 'Python', 0, 0, NULL)"
            )
        )
        with pytest.raises(IntegrityError):
            conn.execute(
                text(
                    "INSERT INTO file_fingerprints (snapshot_id, file_path, size_bytes, content_status, file_sha256) "
                    "VALUES ('s1', 'a.py', 10, 'hashed', NULL)"
                )
            )
        conn.rollback()

    engine.dispose()
    assert len(knowledge_metadata.tables) == 7
    assert any(
        isinstance(c, CheckConstraint)
        for c in knowledge_metadata.tables["import_resolutions"].constraints
    )
