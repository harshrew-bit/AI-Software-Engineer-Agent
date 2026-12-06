"""Unit and filesystem integration tests for M2D.2 / M2D.3 OKF serializer and validator."""

from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import json
import os
import shutil
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest
import yaml
from pydantic import ValidationError

import app.knowledge.okf_serializer as okf_mod
from app.knowledge.builder import KnowledgeGraphBuilder
from app.knowledge.hashing import fact_hash, import_observation_hash, inference_hash
from app.knowledge.ids import make_edge_id
from app.knowledge.okf_serializer import (
    OKF_VERSION,
    OKFExportResult,
    OKFIncrementalReport,
    OKFSerializationError,
    OKFSerializer,
    OKFValidationError,
    OKFValidationReport,
    _allocate_anchor,
    _allocate_doc_path,
    _artifact_prefix_for_target,
    _edge_projection,
    _get_in_process_export_lock,
    _sanitize_slug,
    _validate_and_resolve_output_dir,
    compute_relative_link,
    validate_okf_directory,
)
from app.knowledge.schema import (
    FactProvenance,
    ImportBinding,
    ImportResolution,
    InferenceProvenance,
    KnowledgeEdge,
    TestEvidenceRecord,
)
from app.repository_scanner.models import LanguageStat
from app.knowledge.validator import GraphValidationError


def _parse_frontmatter(md_text: str) -> Tuple[Dict[str, Any], str]:
    assert md_text.startswith("---\n")
    end_idx = md_text.find("\n---\n", 4)
    assert end_idx != -1
    fm = yaml.safe_load(md_text[4:end_idx])
    assert isinstance(fm, dict)
    return fm, md_text[end_idx + 5 :]


def _create_full_okf_demo_repo(repo: Path) -> None:
    (repo / "app").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "README.md").write_text("# Demo\n", encoding="utf-8")
    (repo / "logo.bin").write_bytes(b"\x00\x01\x02\x03PNG")
    (repo / "setup.py").write_text(
        "from setuptools import setup\nsetup(name='demo', install_requires=['uvicorn>=0.29'])\n",
        encoding="utf-8",
    )
    (repo / "pyproject.toml").write_text(
        '[project]\nname = "demo"\nversion = "0.2.0"\n'
        'dependencies = ["fastapi>=0.110", "scikit-learn>=1.4", "pillow>=10.0", "google-genai>=1.0", "google-auth>=2.0", "missing-dep>=0.1"]\n',
        encoding="utf-8",
    )
    (repo / "app" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "app" / "calc.py").write_text(
        "import os\n"
        "from fastapi import FastAPI\n"
        "import sklearn, PIL\n"
        "import google\n"
        "import missing_lib\n"
        "\n"
        "class Calculator:\n"
        "    def add(self, a: int, b: int) -> int:\n"
        "        return a + b\n",
        encoding="utf-8",
    )
    (repo / "app" / "other.py").write_text("VALUE = 1\n", encoding="utf-8")
    (repo / "app_other.py").write_text("VALUE = 2\n", encoding="utf-8")
    (repo / "app" / "broken.py").write_text("def broken(:\n    pass\n", encoding="utf-8")
    (repo / "tests" / "test_calc.py").write_text(
        "import pytest\n"
        "from app.calc import Calculator, Calculator as CalcAlias, missing_sym\n"
        "import app.other\n"
        "\n"
        "@pytest.fixture\n"
        "def sample_value():\n"
        "    return 1\n"
        "\n"
        "def test_calculator_paths(sample_value):\n"
        "    c = Calculator()\n"
        "    CalcAlias()\n"
        "    c.add(sample_value, 2)\n"
        "    _ = app.other\n",
        encoding="utf-8",
    )


def test_full_snapshot_serialization_documents_frontmatter_relationships_and_validation(
    tmp_path: Path,
):
    repo = tmp_path / "demo_repo"
    _create_full_okf_demo_repo(repo)
    snapshot = KnowledgeGraphBuilder().build(repo)
    out_dir = tmp_path / "okf_out"

    result = OKFSerializer().serialize(snapshot, out_dir)
    assert result.validation.is_valid is True
    assert result.validation.errors == ()
    assert result.manifest_path == out_dir / "okf_manifest.json"
    assert result.manifest_path.is_file()

    # Check all 5 document types are rendered
    doc_types = {doc.doc_type for doc in result.documents}
    assert doc_types == {
        "repository",
        "configuration",
        "dependency",
        "module",
        "test_module",
    }

    # Verify manifest structure and entity registry completeness
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["okf_version"] == OKF_VERSION
    assert manifest["snapshot_id"] == snapshot.id
    assert manifest["repo_id"] == snapshot.repository.id
    assert manifest["content_fingerprint"] == snapshot.content_fingerprint

    expected_registry_ids = (
        {snapshot.repository.id}
        | {d.id for d in snapshot.directories}
        | {fw.id for fw in snapshot.frameworks}
        | {c.id for c in snapshot.configurations}
        | {dep.id for dep in snapshot.dependencies}
        | {m.id for m in snapshot.modules}
        | {obs.id for m in snapshot.modules for obs in m.import_observations}
        | {s.id for s in snapshot.symbols}
        | {r.resolution_id for r in snapshot.import_resolutions}
    )
    assert set(manifest["entity_registry"].keys()) == expected_registry_ids

    # Check repository.md composite provenance, Directory/Framework anchors, and file-inventory anchors
    repo_raw = (out_dir / "repository.md").read_bytes()
    assert b"\r\n" not in repo_raw
    repo_fm, repo_body = _parse_frontmatter(repo_raw.decode("utf-8"))
    assert repo_fm["doc_type"] == "repository"
    assert "provenance" not in repo_fm  # composite document must not hoist top-level provenance
    assert repo_fm["primary_entity"]["id"] == snapshot.repository.id
    assert repo_fm["primary_entity"]["provenance"]["category"] == "FACT"
    embedded_ids = {item["id"] for item in repo_fm["embedded_entities"]}
    assert {d.id for d in snapshot.directories}.issubset(embedded_ids)
    assert {fw.id for fw in snapshot.frameworks}.issubset(embedded_ids)
    assert '<a id="file-inventory"></a>' in repo_body
    for df in snapshot.file_inventory:
        expected_file_anchor = (
            f"file-{_sanitize_slug(df.path, max_len=40)}--"
            f"{hashlib.sha256(df.path.encode('utf-8')).hexdigest()[:12]}"
        )
        assert f'<a id="{expected_file_anchor}"></a>`{df.path}`' in repo_body

    # Verify all five ImportResolution target_kinds appear across the snapshot & rendered OKF
    resolution_kinds = {res.target_kind for res in snapshot.import_resolutions}
    assert resolution_kinds == {
        "internal_module",
        "external_dependency",
        "stdlib",
        "ambiguous",
        "unresolved",
    }

    # Verify all 6 relation types appear with exact edge_id, direction, targets, and provenance
    frontmatters_by_path: Dict[str, Dict[str, Any]] = {}
    for doc in result.documents:
        fm, _ = _parse_frontmatter((out_dir / doc.doc_path).read_text(encoding="utf-8"))
        frontmatters_by_path[doc.doc_path] = fm

    def _collect_rel_entries(
        rel_type: str, key: str
    ) -> Dict[str, Tuple[str, Dict[str, Any]]]:
        collected: Dict[str, Tuple[str, Dict[str, Any]]] = {}
        for doc_path, fm in frontmatters_by_path.items():
            rels = fm.get("relationships", {})
            val = rels.get(key)
            items = val if isinstance(val, list) else ([val] if isinstance(val, dict) else [])
            for item in items:
                if item.get("relation_type") == rel_type:
                    collected[item["edge_id"]] = (doc_path, item)
        return collected

    expected_by_type = {
        rel_type: {e.id: e for e in snapshot.edges if e.relation_type == rel_type}
        for rel_type in ("CONTAINS", "DEFINES", "IMPORTS", "DECLARES", "USES_FRAMEWORK", "TESTS")
    }

    # CONTAINS (outgoing on repository.md + incoming contained_by on child docs)
    contains_out = _collect_rel_entries("CONTAINS", "contains")
    contains_in = _collect_rel_entries("CONTAINS", "contained_by")
    assert set(contains_out) == set(expected_by_type["CONTAINS"])
    assert set(contains_in) == {
        e.id
        for e in expected_by_type["CONTAINS"].values()
        if result.entity_registry[e.target_id].doc_path != "repository.md"
    }
    for eid, e in expected_by_type["CONTAINS"].items():
        doc_p, entry = contains_out[eid]
        assert entry["target_id"] == e.target_id
        tgt = result.entity_registry[e.target_id]
        assert entry["link"] == compute_relative_link(doc_p, tgt.doc_path, tgt.anchor)
        assert entry["provenance"]["category"] == "FACT"

    # DEFINES (outgoing on module/test_module docs)
    defines_out = _collect_rel_entries("DEFINES", "defines")
    assert set(defines_out) == set(expected_by_type["DEFINES"])
    for eid, e in expected_by_type["DEFINES"].items():
        doc_p, entry = defines_out[eid]
        assert entry["target_id"] == e.target_id
        tgt = result.entity_registry[e.target_id]
        assert entry["link"] == compute_relative_link(doc_p, tgt.doc_path, tgt.anchor)
        assert entry["provenance"]["category"] == "FACT"

    # IMPORTS (outgoing on importing module + incoming imported_by on target module/dep)
    imports_out = _collect_rel_entries("IMPORTS", "imports")
    imports_in = _collect_rel_entries("IMPORTS", "imported_by")
    assert set(imports_out) == set(expected_by_type["IMPORTS"])
    assert set(imports_in) == set(expected_by_type["IMPORTS"])
    for eid, e in expected_by_type["IMPORTS"].items():
        out_doc, out_entry = imports_out[eid]
        in_doc, in_entry = imports_in[eid]
        assert out_entry["target_id"] == e.target_id
        assert in_entry["source_id"] == e.source_id
        assert out_entry["link"] == compute_relative_link(
            out_doc,
            result.entity_registry[e.target_id].doc_path,
            result.entity_registry[e.target_id].anchor,
        )
        assert in_entry["link"] == compute_relative_link(
            in_doc,
            result.entity_registry[e.source_id].doc_path,
            result.entity_registry[e.source_id].anchor,
        )
        assert out_entry["provenance"]["category"] == "INFERENCE"
        assert out_entry["provenance"]["rule"] == e.provenance.rule

    # DECLARES (outgoing on configuration + incoming declared_by on dependency)
    declares_out = _collect_rel_entries("DECLARES", "declares")
    declares_in = _collect_rel_entries("DECLARES", "declared_by")
    assert set(declares_out) == set(expected_by_type["DECLARES"])
    assert set(declares_in) == set(expected_by_type["DECLARES"])
    for eid, e in expected_by_type["DECLARES"].items():
        _, out_entry = declares_out[eid]
        _, in_entry = declares_in[eid]
        assert out_entry["target_id"] == e.target_id
        assert in_entry["source_id"] == e.source_id
        assert out_entry["provenance"]["category"] == "FACT"

    # USES_FRAMEWORK (outgoing on repository.md)
    fw_out = _collect_rel_entries("USES_FRAMEWORK", "uses_framework")
    assert set(fw_out) == set(expected_by_type["USES_FRAMEWORK"])
    for eid, e in expected_by_type["USES_FRAMEWORK"].items():
        _, out_entry = fw_out[eid]
        assert out_entry["target_id"] == e.target_id
        assert out_entry["provenance"]["category"] == "INFERENCE"

    # TESTS (outgoing on test_module + incoming tested_by on target module)
    tests_out = _collect_rel_entries("TESTS", "tests")
    tests_in = _collect_rel_entries("TESTS", "tested_by")
    assert set(tests_out) == set(expected_by_type["TESTS"])
    assert set(tests_in) == set(expected_by_type["TESTS"])
    for eid, e in expected_by_type["TESTS"].items():
        _, out_entry = tests_out[eid]
        _, in_entry = tests_in[eid]
        assert out_entry["target_id"] == e.target_id
        assert in_entry["source_id"] == e.source_id
        assert out_entry["provenance"]["category"] == "INFERENCE"
        assert out_entry["provenance"]["confidence"] == e.provenance.confidence

    all_body_text = "\n".join(
        (out_dir / doc.doc_path).read_text(encoding="utf-8") for doc in result.documents
    )
    for rel_type in (
        "CONTAINS",
        "DEFINES",
        "IMPORTS",
        "DECLARES",
        "USES_FRAMEWORK",
        "TESTS",
    ):
        assert f"`{rel_type}`" in all_body_text

    # Check module & test_module documents
    calc_mod = next(m for m in snapshot.modules if m.file_path == "app/calc.py")
    calc_doc_path = result.entity_registry[calc_mod.id].doc_path
    assert calc_doc_path.startswith("modules/")
    calc_fm, calc_body = _parse_frontmatter((out_dir / calc_doc_path).read_text(encoding="utf-8"))
    assert calc_fm["doc_type"] == "module"
    assert "provenance" not in calc_fm
    assert calc_fm["primary_entity"]["id"] == calc_mod.id
    assert {r["target_kind"] for r in calc_fm["import_resolutions"]} == {
        "stdlib",
        "external_dependency",
        "ambiguous",
        "unresolved",
    }
    assert "stdlib" in calc_body
    assert "ambiguous candidates:" in calc_body
    assert "unresolved" in calc_body
    assert "Covered By Tests (`TESTS`)" in calc_body

    test_mod = next(m for m in snapshot.modules if m.file_path == "tests/test_calc.py")
    test_doc_path = result.entity_registry[test_mod.id].doc_path
    assert test_doc_path.startswith("tests/")
    test_fm, test_body = _parse_frontmatter((out_dir / test_doc_path).read_text(encoding="utf-8"))
    assert test_fm["doc_type"] == "test_module"
    assert "internal_module" in {r["target_kind"] for r in test_fm["import_resolutions"]}
    assert "## Tested Targets (`TESTS`)" in test_body
    # Check relative link from tests/*.md -> modules/*.md uses ../modules/
    calc_rel_link = compute_relative_link(test_doc_path, calc_doc_path)
    assert calc_rel_link.startswith("../modules/")
    assert calc_rel_link in test_body

    # Standalone configuration & dependency docs
    cfg_doc = next(d for d in result.documents if d.doc_type == "configuration")
    cfg_fm, cfg_body = _parse_frontmatter((out_dir / cfg_doc.doc_path).read_text(encoding="utf-8"))
    assert cfg_fm["doc_type"] == "configuration"
    assert "provenance" not in cfg_fm
    assert cfg_fm["primary_entity"]["provenance"]["category"] == "FACT"
    assert "Declared Dependencies (`DECLARES`)" in cfg_body

    dep_doc = next(d for d in result.documents if d.doc_type == "dependency")
    dep_fm, dep_body = _parse_frontmatter((out_dir / dep_doc.doc_path).read_text(encoding="utf-8"))
    assert dep_fm["doc_type"] == "dependency"
    assert "## Declared By (`DECLARES`)" in dep_body

    # External validation of output directory passes both with and without snapshot
    assert validate_okf_directory(out_dir).is_valid is True
    assert validate_okf_directory(out_dir, snapshot=snapshot).is_valid is True


def test_deterministic_repeated_serialization_is_byte_identical(tmp_path: Path):
    repo = tmp_path / "repo"
    _create_full_okf_demo_repo(repo)
    snapshot = KnowledgeGraphBuilder().build(repo)

    out1 = tmp_path / "okf_1"
    out2 = tmp_path / "okf_2"
    r1 = OKFSerializer().serialize(snapshot, out1)
    r2 = OKFSerializer().serialize(snapshot, out2)

    assert sorted(r1.rendered_files.keys()) == sorted(r2.rendered_files.keys())
    for rel_path in r1.rendered_files:
        assert r1.rendered_files[rel_path] == r2.rendered_files[rel_path]
        assert (out1 / rel_path).read_bytes() == (out2 / rel_path).read_bytes()


def test_collision_safe_filenames_and_anchor_allocation(tmp_path: Path):
    repo = tmp_path / "collision_repo"
    (repo / "app").mkdir(parents=True)
    (repo / "app" / "utils.py").write_text(
        "def foo(x: int) -> int:\n    return x\n",
        encoding="utf-8",
    )
    (repo / "app_utils.py").write_text("X = 1\n", encoding="utf-8")
    (repo / "file [weird] name.txt").write_text("hello\n", encoding="utf-8")
    # Duplicate function name / overload pattern in same module
    (repo / "app" / "overloads.py").write_text(
        "from typing import overload\n"
        "\n"
        "@overload\n"
        "def parse(val: int) -> int: ...\n"
        "@overload\n"
        "def parse(val: str) -> str: ...\n"
        "def parse(val):\n"
        "    return val\n",
        encoding="utf-8",
    )
    (repo / "pyproject.toml").write_text('[project]\nname = "col"\n', encoding="utf-8")

    snapshot = KnowledgeGraphBuilder().build(repo)
    result = OKFSerializer().render(snapshot)

    app_utils_id = next(m.id for m in snapshot.modules if m.file_path == "app/utils.py")
    root_utils_id = next(m.id for m in snapshot.modules if m.file_path == "app_utils.py")
    doc_a = result.entity_registry[app_utils_id].doc_path
    doc_b = result.entity_registry[root_utils_id].doc_path
    assert doc_a != doc_b
    assert result.entity_registry[app_utils_id] != result.entity_registry[root_utils_id]

    parse_syms = [s for s in snapshot.symbols if s.name == "parse"]
    assert len(parse_syms) >= 2
    parse_anchors = [result.entity_registry[s.id].anchor for s in parse_syms]
    assert len(set(parse_anchors)) == len(parse_syms)

    # Directly verify full-digest + -dupN fallback when two canonical IDs share a 12-char digest prefix
    seen_docs: set[str] = set()
    first = _allocate_doc_path("modules", "app/utils.py", "id-one", seen_docs)
    digest_one = hashlib.sha256(b"id-one").hexdigest()
    # Pre-seed the 12-char and 64-char candidates for "id-two" to force -dup2 fallback
    digest_two = hashlib.sha256(b"id-two").hexdigest()
    seen_docs.add(f"modules/app_utils_py__{digest_two[:12]}.md")
    seen_docs.add(f"modules/app_utils_py__{digest_two}.md")
    dup_doc = _allocate_doc_path("modules", "app/utils.py", "id-two", seen_docs)
    assert dup_doc == f"modules/app_utils_py__{digest_two}-dup2.md"
    assert first != dup_doc

    anchors: dict[str, set[str]] = {}
    used = anchors.setdefault("modules/doc.md", set())
    used.add(f"#sym-parse--{digest_two[:12]}")
    used.add(f"#sym-parse--{digest_two}")
    dup_anchor = _allocate_anchor("sym", "parse", "id-two", "modules/doc.md", anchors)
    assert dup_anchor == f"#sym-parse--{digest_two}-dup2"


def test_compute_relative_link_and_validation_edge_cases():
    assert compute_relative_link(
        "modules/a__111.md", "modules/b__222.md", "#sym-foo--abc"
    ) == "b__222.md#sym-foo--abc"
    assert compute_relative_link(
        "tests/t__111.md", "modules/a__111.md"
    ) == "../modules/a__111.md"
    assert compute_relative_link(
        "modules/a__111.md", "dependencies/pypi__fastapi__111.md"
    ) == "../dependencies/pypi__fastapi__111.md"
    assert compute_relative_link(
        "configurations/pyproject__111.md", "dependencies/pypi__fastapi__111.md"
    ) == "../dependencies/pypi__fastapi__111.md"
    assert compute_relative_link("repository.md", "modules/a__111.md") == "modules/a__111.md"
    assert compute_relative_link("repository.md", "repository.md", "#file-inventory") == "#file-inventory"
    assert compute_relative_link("repository.md", "repository.md", "fw-pytest--123") == "#fw-pytest--123"
    assert compute_relative_link("repository.md", "repository.md") == "repository.md"
    assert compute_relative_link("modules/a__111.md", "modules/a__111.md") == "a__111.md"

    for bad_path in ("", "/abs/doc.md", "a\\b.md", "../escape.md", "modules/../a.md", "modules//a.md"):
        with pytest.raises(OKFSerializationError):
            compute_relative_link(bad_path, "repository.md")
        with pytest.raises(OKFSerializationError):
            compute_relative_link("repository.md", bad_path)

    with pytest.raises(OKFSerializationError):
        compute_relative_link("repository.md", "repository.md", "#")


def test_hash_semantics_matching_hashing_py_and_blank_line_invariance(tmp_path: Path):
    repo = tmp_path / "hash_repo"
    (repo / "app").mkdir(parents=True)
    mod_file = repo / "app" / "sample.py"
    mod_file.write_text(
        "import os\n\n\ndef compute(x: int) -> int:\n    return x + 1\n",
        encoding="utf-8",
    )
    snap1 = KnowledgeGraphBuilder().build(repo)
    res1 = OKFSerializer().render(snap1)

    mod1 = next(m for m in snap1.modules if m.file_path == "app/sample.py")
    sym1 = next(s for s in snap1.symbols if s.name == "compute")
    obs1 = mod1.import_observations[0]
    mod1_doc = res1.entity_registry[mod1.id].doc_path
    fm1, _ = _parse_frontmatter(res1.rendered_files[mod1_doc].decode("utf-8"))

    # Individual entity hashes match hashing.py verbatim
    assert fm1["entity_content_hashes"][mod1.id] == fact_hash(mod1)
    assert fm1["entity_content_hashes"][sym1.id] == fact_hash(sym1)
    assert fm1["entity_content_hashes"][obs1.id] == import_observation_hash(obs1)
    assert fm1["primary_entity"]["content_hash"] == fact_hash(mod1)
    repo_fm1, _ = _parse_frontmatter(res1.rendered_files["repository.md"].decode("utf-8"))
    for fw in snap1.frameworks:
        assert repo_fm1["entity_content_hashes"][fw.id] == inference_hash(fw)

    # Document SHA-256 matches exact serialized bytes
    manifest_rec1 = next(d for d in res1.manifest["documents"] if d["doc_path"] == mod1_doc)
    assert manifest_rec1["document_sha256"] == hashlib.sha256(res1.rendered_files[mod1_doc]).hexdigest()

    # Insert leading blank lines into app/sample.py -> shifts line numbers without changing AST logic
    mod_file.write_text(
        "\n\n\nimport os\n\n\ndef compute(x: int) -> int:\n    return x + 1\n",
        encoding="utf-8",
    )
    snap2 = KnowledgeGraphBuilder().build(repo)
    res2 = OKFSerializer().render(snap2)
    mod2 = next(m for m in snap2.modules if m.file_path == "app/sample.py")
    sym2 = next(s for s in snap2.symbols if s.name == "compute")
    mod2_doc = res2.entity_registry[mod2.id].doc_path
    fm2, _ = _parse_frontmatter(res2.rendered_files[mod2_doc].decode("utf-8"))

    assert mod1.line_count != mod2.line_count
    assert sym1.start_line != sym2.start_line
    # Individual entity hashes for ModuleEntity & SymbolEntity remain blank-line invariant
    assert fm2["entity_content_hashes"][mod2.id] == fm1["entity_content_hashes"][mod1.id]
    assert fm2["entity_content_hashes"][sym2.id] == fm1["entity_content_hashes"][sym1.id]
    # Aggregate content hash includes shifted embedded start_line/line_count and changes
    assert fm2["aggregate_content_hash"] != fm1["aggregate_content_hash"]


def test_missing_relationship_target_fails_loudly(tmp_path: Path):
    repo = tmp_path / "broken_rel_repo"
    (repo / "app").mkdir(parents=True)
    (repo / "app" / "mod.py").write_text("def run():\n    return 1\n", encoding="utf-8")
    snapshot = KnowledgeGraphBuilder().build(repo)

    dangling_edge = KnowledgeEdge(
        id=make_edge_id("CONTAINS", snapshot.repository.id, "mod_nonexistent", "dir_child"),
        source_id=snapshot.repository.id,
        target_id="mod_nonexistent",
        relation_type="CONTAINS",
        provenance=FactProvenance(
            extraction_method="synthetic",
            source_file="synthetic.py",
            scanner_version="0.1.0",
        ),
        metadata={},
    )
    broken_snapshot = snapshot.model_copy(update={"edges": [*snapshot.edges, dangling_edge]})

    with pytest.raises(GraphValidationError):
        OKFSerializer().render(broken_snapshot, validate=True)

    with pytest.raises(
        OKFSerializationError, match="Missing OKF entity registry target 'mod_nonexistent'"
    ):
        OKFSerializer().render(broken_snapshot, validate=False)


def test_validate_okf_directory_rejects_corruption(tmp_path: Path):
    repo = tmp_path / "val_repo"
    _create_full_okf_demo_repo(repo)
    snapshot = KnowledgeGraphBuilder().build(repo)

    def _fresh_export(name: str) -> Path:
        dest = tmp_path / name
        OKFSerializer().serialize(snapshot, dest)
        return dest

    # 1. Missing manifest
    d1 = _fresh_export("case_missing_manifest")
    (d1 / "okf_manifest.json").unlink()
    rep1 = validate_okf_directory(d1, raise_on_error=False)
    assert not rep1.is_valid
    assert any("okf_manifest.json" in err for err in rep1.errors)
    with pytest.raises(OKFValidationError):
        validate_okf_directory(d1)

    # 2. Missing Markdown document referenced by manifest
    d2 = _fresh_export("case_missing_doc")
    (d2 / "repository.md").unlink()
    rep2 = validate_okf_directory(d2, raise_on_error=False)
    assert not rep2.is_valid
    assert any("Missing expected OKF Markdown documents" in err for err in rep2.errors)

    # 3. Extra unmanifested Markdown file on disk
    d3 = _fresh_export("case_extra_doc")
    (d3 / "modules" / "stray.md").write_text("# Stray\n", encoding="utf-8")
    rep3 = validate_okf_directory(d3, raise_on_error=False)
    assert not rep3.is_valid
    assert any("Unexpected unmanifested Markdown files" in err for err in rep3.errors)

    # 4. Document SHA-256 mismatch (edited file without updating manifest)
    d4 = _fresh_export("case_sha_mismatch")
    repo_md = d4 / "repository.md"
    repo_md.write_text(repo_md.read_text(encoding="utf-8") + "\n<!-- tampered -->\n", encoding="utf-8")
    rep4 = validate_okf_directory(d4, raise_on_error=False)
    assert not rep4.is_valid
    assert any("Document SHA-256 mismatch" in err for err in rep4.errors)

    # 5. CRLF line endings
    d5 = _fresh_export("case_crlf")
    lf_bytes = (d5 / "repository.md").read_bytes()
    (d5 / "repository.md").write_bytes(lf_bytes.replace(b"\n", b"\r\n"))
    rep5 = validate_okf_directory(d5, raise_on_error=False)
    assert not rep5.is_valid
    assert any("non-LF CR line endings" in err for err in rep5.errors)

    # 6. Malformed YAML frontmatter
    d6 = _fresh_export("case_bad_yaml")
    (d6 / "repository.md").write_text("---\n: : [unclosed\n---\n# broken\n", encoding="utf-8")
    rep6 = validate_okf_directory(d6, raise_on_error=False)
    assert not rep6.is_valid
    assert any("Invalid YAML frontmatter" in err for err in rep6.errors)

    # 7. Broken Markdown relative link & broken #anchor (even if document_sha256 in manifest is updated)
    d7 = _fresh_export("case_broken_link")
    target_doc = next(d for d in OKFSerializer().render(snapshot).documents if d.doc_type == "module")
    doc_file = d7 / target_doc.doc_path
    corrupted = doc_file.read_text(encoding="utf-8") + "\nSee [broken](nonexistent.md) and [bad](#missing-anchor).\n"
    new_bytes = corrupted.encode("utf-8")
    doc_file.write_bytes(new_bytes)
    manifest7 = json.loads((d7 / "okf_manifest.json").read_text(encoding="utf-8"))
    for entry in manifest7["documents"]:
        if entry["doc_path"] == target_doc.doc_path:
            entry["document_sha256"] = hashlib.sha256(new_bytes).hexdigest()
    (d7 / "okf_manifest.json").write_text(json.dumps(manifest7, indent=2) + "\n", encoding="utf-8")
    rep7 = validate_okf_directory(d7, raise_on_error=False)
    assert not rep7.is_valid
    assert any("missing target" in err for err in rep7.errors)
    assert any("missing anchor" in err for err in rep7.errors)

    # 8. Tampered primary_entity.content_hash in frontmatter
    d8 = _fresh_export("case_tampered_primary_hash")
    repo_text = (d8 / "repository.md").read_text(encoding="utf-8")
    tampered_text = repo_text.replace(
        f"content_hash: {fact_hash(snapshot.repository)}",
        "content_hash: " + "a" * 64,
        1,
    )
    tampered_bytes = tampered_text.encode("utf-8")
    (d8 / "repository.md").write_bytes(tampered_bytes)
    manifest8 = json.loads((d8 / "okf_manifest.json").read_text(encoding="utf-8"))
    for entry in manifest8["documents"]:
        if entry["doc_path"] == "repository.md":
            entry["document_sha256"] = hashlib.sha256(tampered_bytes).hexdigest()
    (d8 / "okf_manifest.json").write_text(json.dumps(manifest8, indent=2) + "\n", encoding="utf-8")
    rep8 = validate_okf_directory(d8, raise_on_error=False)
    assert not rep8.is_valid
    assert any("primary_entity.content_hash mismatch" in err for err in rep8.errors)


def test_edge_projection_matches_canonical_spec_for_fact_and_inference_edges():
    fact_edge = KnowledgeEdge(
        id="edge:DEFINES:mod:a->sym:b",
        source_id="mod:a",
        target_id="sym:b",
        relation_type="DEFINES",
        metadata={"kind": "function"},
        provenance=FactProvenance(
            source_file="app/a.py",
            start_line=10,
            end_line=12,
            extraction_method="ast_parser",
            scanner_version="0.1.0",
        ),
    )
    assert _edge_projection(fact_edge) == [
        "edge:DEFINES:mod:a->sym:b",
        "DEFINES",
        "mod:a",
        "sym:b",
        {"kind": "function"},
        "FACT",
        "ast_parser",
        None,
        [],
    ]

    # Source/line provenance changes on FactProvenance must not alter the canonical edge projection
    shifted_fact_edge = fact_edge.model_copy(
        update={
            "provenance": FactProvenance(
                source_file="app/moved.py",
                start_line=20,
                end_line=22,
                extraction_method="ast_parser",
                scanner_version="0.1.0",
            )
        }
    )
    assert _edge_projection(shifted_fact_edge) == _edge_projection(fact_edge)

    inf_edge = KnowledgeEdge(
        id="edge:USES_FRAMEWORK:repo:1->fw:pytest",
        source_id="repo:1",
        target_id="fw:pytest",
        relation_type="USES_FRAMEWORK",
        metadata={"category": "testing"},
        provenance=InferenceProvenance(
            rule="framework_import_signal",
            confidence="high",
            supporting_fact_ids=["imp:1", "dep:1"],
            scanner_version="0.1.0",
        ),
    )
    assert _edge_projection(inf_edge) == [
        "edge:USES_FRAMEWORK:repo:1->fw:pytest",
        "USES_FRAMEWORK",
        "repo:1",
        "fw:pytest",
        {"category": "testing"},
        "INFERENCE",
        "framework_import_signal",
        "high",
        ["imp:1", "dep:1"],
    ]


def test_validate_okf_directory_rejects_missing_and_mismatched_frontmatter_metadata(
    tmp_path: Path,
):
    repo = tmp_path / "strict_fm_repo"
    (repo / "app").mkdir(parents=True)
    (repo / "app" / "mod.py").write_text("def fn():\n    return 1\n", encoding="utf-8")
    snapshot = KnowledgeGraphBuilder().build(repo)
    base_dir = tmp_path / "base_okf"
    base_res = OKFSerializer().serialize(snapshot, base_dir)
    mod_doc_path = next(d.doc_path for d in base_res.documents if d.doc_type == "module")

    def _rewrite_frontmatter_and_update_manifest(
        case_name: str,
        mutator: Any,
        target_rel: str = mod_doc_path,
    ) -> Path:
        case_dir = tmp_path / case_name
        OKFSerializer().serialize(snapshot, case_dir)
        doc_file = case_dir / target_rel
        fm, body = _parse_frontmatter(doc_file.read_text(encoding="utf-8"))
        mutator(fm)
        dumped_fm = yaml.safe_dump(fm, sort_keys=False, allow_unicode=True).rstrip("\n")
        new_bytes = f"---\n{dumped_fm}\n---\n{body}".encode("utf-8")
        doc_file.write_bytes(new_bytes)
        manifest = json.loads((case_dir / "okf_manifest.json").read_text(encoding="utf-8"))
        for rec in manifest["documents"]:
            if rec["doc_path"] == target_rel:
                rec["document_sha256"] = hashlib.sha256(new_bytes).hexdigest()
        (case_dir / "okf_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        return case_dir

    # Missing required top-level and primary_entity fields must fail even when manifest SHA matches
    missing_cases = [
        ("miss_okf_version", lambda fm: fm.pop("okf_version"), "missing 'okf_version'"),
        ("miss_doc_type", lambda fm: fm.pop("doc_type"), "missing 'doc_type'"),
        ("miss_repo_id", lambda fm: fm.pop("repo_id"), "missing 'repo_id'"),
        ("miss_commit_sha", lambda fm: fm.pop("commit_sha"), "missing 'commit_sha'"),
        ("miss_fingerprint", lambda fm: fm.pop("content_fingerprint"), "missing 'content_fingerprint'"),
        ("miss_schema_ver", lambda fm: fm.pop("schema_version"), "missing 'schema_version'"),
        ("miss_scanner_ver", lambda fm: fm.pop("scanner_version"), "missing 'scanner_version'"),
        ("miss_entity_ids", lambda fm: fm.pop("entity_ids"), "missing 'entity_ids'"),
        ("miss_entity_hashes", lambda fm: fm.pop("entity_content_hashes"), "missing 'entity_content_hashes'"),
        ("miss_primary", lambda fm: fm.pop("primary_entity"), "missing 'primary_entity'"),
        (
            "miss_primary_hash",
            lambda fm: fm["primary_entity"].pop("content_hash"),
            "primary_entity in",
        ),
        (
            "miss_primary_prov",
            lambda fm: fm["primary_entity"].pop("provenance"),
            "primary_entity in",
        ),
    ]
    for name, fn, expected_substr in missing_cases:
        d = _rewrite_frontmatter_and_update_manifest(name, fn)
        rep = validate_okf_directory(d, raise_on_error=False)
        assert not rep.is_valid, name
        assert any(expected_substr in err for err in rep.errors), (name, rep.errors)

    # Metadata & mapping semantic mismatches must fail even when document_sha256 matches
    mismatch_cases = [
        ("bad_doc_type", lambda fm: fm.__setitem__("doc_type", "repository"), "doc_type mismatch"),
        ("bad_repo_id", lambda fm: fm.__setitem__("repo_id", "repo:wrong"), "repo_id mismatch"),
        ("bad_snapshot_id", lambda fm: fm.__setitem__("snapshot_id", "snap:wrong"), "snapshot_id mismatch"),
        ("bad_commit_sha", lambda fm: fm.__setitem__("commit_sha", "0" * 40), "commit_sha mismatch"),
        ("bad_fingerprint", lambda fm: fm.__setitem__("content_fingerprint", "f" * 64), "content_fingerprint mismatch"),
        ("bad_schema_ver", lambda fm: fm.__setitem__("schema_version", "9.9.9"), "schema_version mismatch"),
        ("bad_scanner_ver", lambda fm: fm.__setitem__("scanner_version", "9.9.9"), "scanner_version mismatch"),
        ("bad_okf_ver", lambda fm: fm.__setitem__("okf_version", "9.9.9"), "okf_version mismatch"),
        (
            "bad_primary_not_dict",
            lambda fm: fm.__setitem__("primary_entity", "not-a-dict"),
            "primary_entity in",
        ),
        (
            "bad_hashes_not_dict",
            lambda fm: fm.__setitem__("entity_content_hashes", ["bad"]),
            "entity_content_hashes in",
        ),
        (
            "bad_hashes_extra_id",
            lambda fm: fm["entity_content_hashes"].__setitem__("sym:stray", "a" * 64),
            "undeclared entity IDs",
        ),
        (
            "bad_hashes_missing_id",
            lambda fm: fm["entity_content_hashes"].pop(fm["entity_ids"][0]),
            "missing entity IDs",
        ),
        (
            "bad_hashes_primary_mismatch",
            lambda fm: fm["entity_content_hashes"].__setitem__(fm["entity_ids"][0], "1" * 64),
            "mismatches primary_entity.content_hash",
        ),
    ]
    for name, fn, expected_substr in mismatch_cases:
        d = _rewrite_frontmatter_and_update_manifest(name, fn)
        rep = validate_okf_directory(d, raise_on_error=False)
        assert not rep.is_valid, name
        assert any(expected_substr in err for err in rep.errors), (name, rep.errors)


def test_reexport_to_existing_directory_prunes_stale_documents_and_preserves_valid_export_on_failure(
    tmp_path: Path,
):
    repo = tmp_path / "reexport_repo"
    (repo / "app").mkdir(parents=True)
    (repo / "app" / "alpha.py").write_text("def alpha():\n    return 1\n", encoding="utf-8")
    beta_file = repo / "app" / "beta.py"
    beta_file.write_text("def beta():\n    return 2\n", encoding="utf-8")

    snap_two_mods = KnowledgeGraphBuilder().build(repo)
    out_dir = tmp_path / "okf_existing"
    res1 = OKFSerializer().serialize(snap_two_mods, out_dir)
    beta_mod = next(m for m in snap_two_mods.modules if m.file_path == "app/beta.py")
    beta_doc_path = res1.entity_registry[beta_mod.id].doc_path
    assert (out_dir / beta_doc_path).is_file()
    assert validate_okf_directory(out_dir, snapshot=snap_two_mods).is_valid

    # Removing beta.py and re-exporting to the same output_dir must remove stale beta doc
    beta_file.unlink()
    snap_one_mod = KnowledgeGraphBuilder().build(repo)
    res2 = OKFSerializer().serialize(snap_one_mod, out_dir)

    assert not (out_dir / beta_doc_path).exists()
    assert {p.relative_to(out_dir).as_posix() for p in out_dir.rglob("*.md")} == {
        doc.doc_path for doc in res2.documents
    }
    assert validate_okf_directory(out_dir, snapshot=snap_one_mod).is_valid

    # Failed validation during re-export must leave the existing valid export untouched
    before_bytes = {
        p.relative_to(out_dir).as_posix(): p.read_bytes()
        for p in sorted(out_dir.rglob("*"))
        if p.is_file()
    }
    dangling_edge = KnowledgeEdge(
        id=make_edge_id("CONTAINS", snap_one_mod.repository.id, "mod_dangling", "app/x.py"),
        source_id=snap_one_mod.repository.id,
        target_id="mod_dangling",
        relation_type="CONTAINS",
        provenance=FactProvenance(
            extraction_method="synthetic",
            source_file="synthetic.py",
            scanner_version="0.1.0",
        ),
        metadata={},
    )
    broken_snap = snap_one_mod.model_copy(
        update={"edges": [*snap_one_mod.edges, dangling_edge]}
    )
    with pytest.raises(GraphValidationError):
        OKFSerializer().serialize(broken_snap, out_dir, validate=True)

    after_bytes = {
        p.relative_to(out_dir).as_posix(): p.read_bytes()
        for p in sorted(out_dir.rglob("*"))
        if p.is_file()
    }
    assert after_bytes == before_bytes
    assert validate_okf_directory(out_dir, snapshot=snap_one_mod).is_valid


def test_validate_okf_directory_against_snapshot_rejects_registry_and_relationship_tampering(
    tmp_path: Path,
):
    repo = tmp_path / "hardening_repo"
    _create_full_okf_demo_repo(repo)
    snapshot = KnowledgeGraphBuilder().build(repo)
    calc_mod = next(m for m in snapshot.modules if m.file_path == "app/calc.py")
    other_mod = next(m for m in snapshot.modules if m.file_path == "app/other.py")
    test_mod = next(m for m in snapshot.modules if m.file_path == "tests/test_calc.py")
    alt_mod = next(m for m in snapshot.modules if m.file_path == "app_other.py")
    dep_items = sorted(snapshot.dependencies, key=lambda item: item.id)
    assert len(dep_items) >= 2

    def _fresh_dir(name: str) -> Path:
        dest = tmp_path / name
        OKFSerializer().serialize(snapshot, dest)
        return dest

    def _update_doc_and_manifest(
        out_dir: Path,
        doc_path: str,
        fm: Dict[str, Any],
        body: str,
        *,
        manifest: Dict[str, Any] | None = None,
    ) -> None:
        dumped_fm = yaml.safe_dump(fm, sort_keys=False, allow_unicode=True).rstrip("\n")
        new_bytes = f"---\n{dumped_fm}\n---\n{body}".encode("utf-8")
        (out_dir / doc_path).write_bytes(new_bytes)
        mf = (
            manifest
            if manifest is not None
            else json.loads((out_dir / "okf_manifest.json").read_text(encoding="utf-8"))
        )
        for rec in mf["documents"]:
            if rec["doc_path"] == doc_path:
                rec["document_sha256"] = hashlib.sha256(new_bytes).hexdigest()
        (out_dir / "okf_manifest.json").write_text(
            json.dumps(mf, indent=2) + "\n", encoding="utf-8"
        )

    # 1. Change an entity registry entry to another valid document and update manifest accordingly
    d1 = _fresh_dir("case_registry_wrong_doc")
    res1 = OKFSerializer().render(snapshot)
    dep_a, dep_b = dep_items[0], dep_items[1]
    dep_a_doc = res1.entity_registry[dep_a.id].doc_path
    dep_b_doc = res1.entity_registry[dep_b.id].doc_path
    mf1 = json.loads((d1 / "okf_manifest.json").read_text(encoding="utf-8"))
    mf1["entity_registry"][dep_a.id] = {"doc_path": dep_b_doc, "anchor": None}
    for rec in mf1["documents"]:
        if rec["doc_path"] == dep_b_doc:
            rec["entity_ids"] = [*rec["entity_ids"], dep_a.id]
    fm_b, body_b = _parse_frontmatter((d1 / dep_b_doc).read_text(encoding="utf-8"))
    fm_b["entity_ids"] = [*fm_b["entity_ids"], dep_a.id]
    fm_b["entity_content_hashes"][dep_a.id] = fact_hash(dep_a)
    _update_doc_and_manifest(d1, dep_b_doc, fm_b, body_b, manifest=mf1)
    rep1 = validate_okf_directory(d1, snapshot=snapshot, raise_on_error=False)
    assert not rep1.is_valid
    assert any(f"Entity registry mismatch for '{dep_a.id}'" in err for err in rep1.errors)
    assert any("document entity coverage mismatch" in err.lower() for err in rep1.errors)

    # 2. Change a relationship target to another valid entity while keeping the original edge ID
    d2 = _fresh_dir("case_rel_wrong_target")
    test_doc = res1.entity_registry[test_mod.id].doc_path
    other_doc = res1.entity_registry[other_mod.id].doc_path
    alt_doc = res1.entity_registry[alt_mod.id].doc_path
    fm2, body2 = _parse_frontmatter((d2 / test_doc).read_text(encoding="utf-8"))
    import_other_entry = next(
        item
        for item in fm2["relationships"]["imports"]
        if item["target_id"] == other_mod.id
    )
    import_other_entry["target_id"] = alt_mod.id
    import_other_entry["link"] = compute_relative_link(test_doc, alt_doc)
    assert import_other_entry["link"] != compute_relative_link(test_doc, other_doc)
    _update_doc_and_manifest(d2, test_doc, fm2, body2)
    # Without snapshot, link still points to a valid doc; WITH snapshot, it must fail loudly
    assert validate_okf_directory(d2, snapshot=None, raise_on_error=False).is_valid
    rep2 = validate_okf_directory(d2, snapshot=snapshot, raise_on_error=False)
    assert not rep2.is_valid
    assert any("target_id mismatch" in err for err in rep2.errors)
    assert any("link mismatch" in err for err in rep2.errors)

    # 3. Change a relationship type while keeping the original edge ID
    d3 = _fresh_dir("case_rel_wrong_type")
    calc_doc = res1.entity_registry[calc_mod.id].doc_path
    fm3, body3 = _parse_frontmatter((d3 / calc_doc).read_text(encoding="utf-8"))
    fm3["relationships"]["defines"][0]["relation_type"] = "IMPORTS"
    _update_doc_and_manifest(d3, calc_doc, fm3, body3)
    rep3 = validate_okf_directory(d3, snapshot=snapshot, raise_on_error=False)
    assert not rep3.is_valid
    assert any("relation_type mismatch" in err for err in rep3.errors)

    # 4. Insert an unexpected edge ID (with valid link & updated SHA-256)
    d4 = _fresh_dir("case_unexpected_edge")
    fm4, body4 = _parse_frontmatter((d4 / calc_doc).read_text(encoding="utf-8"))
    unexpected_entry = dict(fm4["relationships"]["defines"][0])
    unexpected_entry["edge_id"] = "edge:DEFINES:unexpected:999"
    fm4["relationships"]["defines"].append(unexpected_entry)
    _update_doc_and_manifest(d4, calc_doc, fm4, body4)
    rep4 = validate_okf_directory(d4, snapshot=snapshot, raise_on_error=False)
    assert not rep4.is_valid
    assert any("Unexpected edge_id 'edge:DEFINES:unexpected:999'" in err for err in rep4.errors)

    # 5. Duplicate an edge ID (with updated SHA-256)
    d5 = _fresh_dir("case_duplicate_edge")
    fm5, body5 = _parse_frontmatter((d5 / calc_doc).read_text(encoding="utf-8"))
    dup_entry = dict(fm5["relationships"]["defines"][0])
    fm5["relationships"]["defines"].append(dup_entry)
    _update_doc_and_manifest(d5, calc_doc, fm5, body5)
    rep5 = validate_okf_directory(d5, snapshot=snapshot, raise_on_error=False)
    assert not rep5.is_valid
    assert any(
        f"Duplicate edge_id '{dup_entry['edge_id']}'" in err for err in rep5.errors
    )


def test_validate_okf_directory_rejects_missing_anchor_key_in_entity_registry(
    tmp_path: Path,
):
    repo = tmp_path / "missing_anchor_key_repo"
    _create_full_okf_demo_repo(repo)
    snapshot = KnowledgeGraphBuilder().build(repo)
    calc_mod = next(m for m in snapshot.modules if m.file_path == "app/calc.py")
    dep_first = sorted(snapshot.dependencies, key=lambda item: item.id)[0]

    for case_name, target_eid in (
        ("missing_anchor_repo", snapshot.repository.id),
        ("missing_anchor_module", calc_mod.id),
        ("missing_anchor_dependency", dep_first.id),
    ):
        case_dir = tmp_path / case_name
        OKFSerializer().serialize(snapshot, case_dir)
        manifest_file = case_dir / "okf_manifest.json"
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        assert "anchor" in manifest["entity_registry"][target_eid]
        assert manifest["entity_registry"][target_eid]["anchor"] is None
        del manifest["entity_registry"][target_eid]["anchor"]
        manifest_file.write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )

        rep_no_snap = validate_okf_directory(case_dir, snapshot=None, raise_on_error=False)
        assert not rep_no_snap.is_valid
        assert any(
            f"Invalid entity_registry entry for '{target_eid}'" in err
            for err in rep_no_snap.errors
        )

        rep_with_snap = validate_okf_directory(case_dir, snapshot=snapshot, raise_on_error=False)
        assert not rep_with_snap.is_valid
        assert any(
            f"Entity registry mismatch for '{target_eid}'" in err
            or f"Invalid entity_registry entry for '{target_eid}'" in err
            for err in rep_with_snap.errors
        )
        assert any(
            f"Entity registry mismatch for '{target_eid}'" in err
            for err in rep_with_snap.errors
        )


def _build_minimal_snapshot(tmp_path: Path, name: str = "m2d3_repo") -> Tuple[Path, Any]:
    repo = tmp_path / name
    (repo / "app").mkdir(parents=True, exist_ok=True)
    (repo / "app" / "mod.py").write_text("def hello() -> int:\n    return 42\n", encoding="utf-8")
    return repo, KnowledgeGraphBuilder().build(repo)


def _snapshot_tree_bytes(root: Path) -> Dict[str, bytes]:
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file() and not p.is_symlink()
    }


def test_lock_timeout_validation_rejects_invalid_and_overflowing_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _, snapshot = _build_minimal_snapshot(tmp_path)
    out_dir = tmp_path / "out_dir"

    recovery_called = False

    def _forbid_recovery(*_args: Any, **_kwargs: Any) -> None:
        nonlocal recovery_called
        recovery_called = True
        raise AssertionError("Recovery must not run when timeout validation fails")

    monkeypatch.setattr(okf_mod, "_recover_and_prepare_output_dir", _forbid_recovery)

    invalid_timeouts: List[Any] = [
        10**400,
        -10**400,
        float("nan"),
        float("inf"),
        float("-inf"),
        -0.001,
        -1,
        True,
        False,
        "5.0",
        None,
    ]
    for bad_timeout in invalid_timeouts:
        with pytest.raises(ValueError):
            OKFSerializer().serialize(snapshot, out_dir, lock_timeout_seconds=bad_timeout)

    assert not recovery_called
    assert not out_dir.exists()
    assert list(tmp_path.glob(".okf_*")) == []

    monkeypatch.undo()
    # Valid finite non-negative int and float timeouts (including 0 fail-fast) work
    res_zero = OKFSerializer().serialize(snapshot, out_dir, lock_timeout_seconds=0)
    assert res_zero.validation.is_valid
    res_float = OKFSerializer().serialize(snapshot, out_dir, lock_timeout_seconds=0.5)
    assert res_float.validation.is_valid


def test_lock_timeout_accepts_large_finite_and_bounded_slice_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _, snapshot = _build_minimal_snapshot(tmp_path)
    out_dir = tmp_path / "large_timeout_out"

    # Very large finite timeout exceeding threading.TIMEOUT_MAX succeeds on uncontended lock
    res = OKFSerializer().serialize(
        snapshot, out_dir, lock_timeout_seconds=threading.TIMEOUT_MAX + 1000.0
    )
    assert res.validation.is_valid

    # Mock a small threading.TIMEOUT_MAX (< 1.0) and verify bounded-slice retry semantics
    canonical = _validate_and_resolve_output_dir(out_dir)
    real_lock = _get_in_process_export_lock(canonical)
    recorded_slices: List[float] = []
    first_slice_finished = threading.Event()

    class _SliceSpyLock:
        def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
            if blocking and timeout >= 0:
                recorded_slices.append(timeout)
                assert 0.0 < timeout <= 0.05
            if timeout < 0:
                return real_lock.acquire(blocking=blocking)
            acquired = real_lock.acquire(blocking=blocking, timeout=timeout)
            if not acquired:
                first_slice_finished.set()
            return acquired

        def release(self) -> None:
            real_lock.release()

    monkeypatch.setattr(threading, "TIMEOUT_MAX", 0.05)
    monkeypatch.setattr(okf_mod, "_get_in_process_export_lock", lambda _p: _SliceSpyLock())

    assert real_lock.acquire(blocking=False)

    def _release_after_first_slice() -> None:
        if first_slice_finished.wait(timeout=2.0):
            time.sleep(0.01)
        real_lock.release()

    releaser = threading.Thread(target=_release_after_first_slice)
    releaser.start()
    try:
        res2 = OKFSerializer().serialize(snapshot, out_dir, lock_timeout_seconds=0.5)
        assert res2.validation.is_valid
    finally:
        releaser.join(timeout=2.0)

    assert len(recorded_slices) >= 2
    assert all(0.0 < s <= 0.05 for s in recorded_slices)

    # Contended lock exceeding deadline raises OKFSerializationError without OverflowError
    recorded_slices.clear()
    assert real_lock.acquire(blocking=False)
    try:
        with pytest.raises(OKFSerializationError, match="Timed out acquiring in-process OKF export lock"):
            OKFSerializer().serialize(snapshot, out_dir, lock_timeout_seconds=0.07)
    finally:
        real_lock.release()

    assert len(recorded_slices) >= 1
    assert all(0.0 < s <= 0.05 for s in recorded_slices)


def test_target_validation_rejects_symlinks_regular_files_and_root_before_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _, snapshot = _build_minimal_snapshot(tmp_path)

    recovery_called = False

    def _spy_recovery(*_args: Any, **_kwargs: Any) -> None:
        nonlocal recovery_called
        recovery_called = True

    monkeypatch.setattr(okf_mod, "_recover_and_prepare_output_dir", _spy_recovery)

    # 1. Valid symlink to directory
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    (real_dir / "keep.txt").write_text("keep", encoding="utf-8")
    sym_dir = tmp_path / "sym_to_dir"
    sym_dir.symlink_to(real_dir)
    with pytest.raises(OKFSerializationError, match="cannot be a symlink"):
        OKFSerializer().serialize(snapshot, sym_dir)
    assert sym_dir.is_symlink()
    assert (real_dir / "keep.txt").read_text(encoding="utf-8") == "keep"

    # 2. Valid symlink to regular file
    real_file = tmp_path / "real_file.txt"
    real_file.write_text("unchanged", encoding="utf-8")
    sym_file = tmp_path / "sym_to_file"
    sym_file.symlink_to(real_file)
    with pytest.raises(OKFSerializationError, match="cannot be a symlink"):
        OKFSerializer().serialize(snapshot, sym_file)
    assert sym_file.is_symlink()
    assert real_file.read_text(encoding="utf-8") == "unchanged"

    # 3. Broken (dangling) symlink
    broken_sym = tmp_path / "broken_symlink"
    broken_sym.symlink_to(tmp_path / "does_not_exist_target")
    with pytest.raises(OKFSerializationError, match="cannot be a symlink"):
        OKFSerializer().serialize(snapshot, broken_sym)
    assert broken_sym.is_symlink()

    # 4. Regular file target (even with stale recovery artifacts in parent)
    reg_target = tmp_path / "regular_target"
    reg_target.write_bytes(b"original-bytes")
    fake_prefix = _artifact_prefix_for_target(reg_target.resolve())
    stale_backup = tmp_path / f"{fake_prefix}.backup.1.abcd"
    stale_backup.mkdir()
    with pytest.raises(OKFSerializationError, match="is not a directory"):
        OKFSerializer().serialize(snapshot, reg_target)
    assert reg_target.read_bytes() == b"original-bytes"
    assert stale_backup.is_dir()

    # 5. Filesystem root target
    for root_target in ("/", Path("/")):
        with pytest.raises(OKFSerializationError, match="filesystem root"):
            OKFSerializer().serialize(snapshot, root_target)

    # Recovery must never have been entered for any invalid target above
    assert not recovery_called
    assert list(tmp_path.glob("*.lock")) == []


def test_canonical_target_consistency_across_symlinked_parent_paths(tmp_path: Path):
    _, snapshot = _build_minimal_snapshot(tmp_path)
    real_parent = tmp_path / "real_parent"
    real_parent.mkdir()
    link_parent = tmp_path / "link_parent"
    link_parent.symlink_to(real_parent)

    real_target = real_parent / "okf_out"
    via_link_target = link_parent / "okf_out"

    canon_real = _validate_and_resolve_output_dir(real_target)
    canon_link = _validate_and_resolve_output_dir(via_link_target)
    assert canon_real == canon_link
    assert _artifact_prefix_for_target(canon_real) == _artifact_prefix_for_target(canon_link)

    # Holding the lock via real_target blocks an export targeting via_link_target (same lock identity)
    in_proc_lock = _get_in_process_export_lock(canon_real)
    assert in_proc_lock.acquire(blocking=False)
    try:
        with pytest.raises(OKFSerializationError, match="Timed out acquiring in-process OKF export lock"):
            OKFSerializer().serialize(snapshot, via_link_target, lock_timeout_seconds=0.0)
    finally:
        in_proc_lock.release()

    res = OKFSerializer().serialize(snapshot, via_link_target)
    assert res.output_dir == canon_real
    assert res.manifest_path == canon_real / "okf_manifest.json"
    assert validate_okf_directory(real_target, snapshot=snapshot).is_valid


def test_export_replaces_entire_output_dir_including_non_markdown_while_preserving_siblings(
    tmp_path: Path,
):
    repo, snap1 = _build_minimal_snapshot(tmp_path)
    out_dir = tmp_path / "owned_out"
    OKFSerializer().serialize(snap1, out_dir)

    # Place non-Markdown files, hidden files, and custom subdirectories inside out_dir
    (out_dir / "notes.txt").write_text("old notes", encoding="utf-8")
    (out_dir / ".custom_hidden").write_text("hidden", encoding="utf-8")
    (out_dir / "assets").mkdir()
    (out_dir / "assets" / "logo.bin").write_bytes(b"\x01\x02\x03")

    # Place unrelated sibling files, sibling directories, and another OKF export in parent
    sibling_file = tmp_path / "unrelated_sibling.txt"
    sibling_file.write_text("must stay", encoding="utf-8")
    sibling_dir = tmp_path / "unrelated_dir"
    sibling_dir.mkdir()
    (sibling_dir / "keep.md").write_text("# Sibling\n", encoding="utf-8")
    sibling_okf = tmp_path / "sibling_okf_out"
    OKFSerializer().serialize(snap1, sibling_okf)
    sibling_okf_before = _snapshot_tree_bytes(sibling_okf)

    # Update repo and re-export to out_dir
    (repo / "app" / "extra.py").write_text("X = 1\n", encoding="utf-8")
    snap2 = KnowledgeGraphBuilder().build(repo)
    res2 = OKFSerializer().serialize(snap2, out_dir)

    assert res2.validation.is_valid
    assert not (out_dir / "notes.txt").exists()
    assert not (out_dir / ".custom_hidden").exists()
    assert not (out_dir / "assets").exists()
    assert validate_okf_directory(out_dir, snapshot=snap2).is_valid

    # All siblings remain untouched
    assert sibling_file.read_text(encoding="utf-8") == "must stay"
    assert (sibling_dir / "keep.md").read_text(encoding="utf-8") == "# Sibling\n"
    assert _snapshot_tree_bytes(sibling_okf) == sibling_okf_before


def test_backup_swap_step_b_rollback_and_step_c_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    repo, snap1 = _build_minimal_snapshot(tmp_path)
    out_dir = tmp_path / "swap_out"
    OKFSerializer().serialize(snap1, out_dir)
    before_tree = _snapshot_tree_bytes(out_dir)

    (repo / "app" / "second.py").write_text("Y = 2\n", encoding="utf-8")
    snap2 = KnowledgeGraphBuilder().build(repo)
    canonical = _validate_and_resolve_output_dir(out_dir)
    prefix = _artifact_prefix_for_target(canonical)

    # 1. Staging validation failure leaves prior export intact and cleans staging
    real_validate = okf_mod.validate_okf_directory

    def _fail_staging_validate(path: Any, **kwargs: Any) -> Any:
        if ".staging." in str(path):
            raise OKFValidationError(["injected staging failure"])
        return real_validate(path, **kwargs)

    monkeypatch.setattr(okf_mod, "validate_okf_directory", _fail_staging_validate)
    with pytest.raises(OKFValidationError, match="injected staging failure"):
        OKFSerializer().serialize(snap2, out_dir)
    monkeypatch.undo()
    assert _snapshot_tree_bytes(out_dir) == before_tree
    assert list(tmp_path.glob(f"{prefix}.staging.*")) == []

    # 2. Step B os.replace(staging -> target) OSError triggers rollback of backup -> target
    real_replace = os.replace

    def _fail_step_b(src: Any, dst: Any) -> None:
        if ".staging." in str(src) and Path(dst) == canonical:
            raise OSError("injected step B failure")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _fail_step_b)
    with pytest.raises(OKFSerializationError, match="restored prior export"):
        OKFSerializer().serialize(snap2, out_dir)
    monkeypatch.undo()
    assert _snapshot_tree_bytes(out_dir) == before_tree
    assert list(tmp_path.glob(f"{prefix}.backup.*")) == []
    assert list(tmp_path.glob(f"{prefix}.staging.*")) == []

    # 3. Step B rollback failure preserves backup_dir intact
    def _fail_step_b_and_rollback(src: Any, dst: Any) -> None:
        if ".staging." in str(src) and Path(dst) == canonical:
            raise OSError("injected step B failure")
        if ".backup." in str(src) and Path(dst) == canonical:
            raise OSError("injected rollback failure")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _fail_step_b_and_rollback)
    with pytest.raises(OKFSerializationError, match="failed rolling back backup"):
        OKFSerializer().serialize(snap2, out_dir)
    monkeypatch.undo()
    preserved_backups = list(tmp_path.glob(f"{prefix}.backup.*"))
    assert len(preserved_backups) == 1
    assert _snapshot_tree_bytes(preserved_backups[0]) == before_tree

    # Restore cleanly via Case A recovery on next export, while injecting Step C rmtree failure
    real_rmtree = shutil.rmtree

    def _fail_step_c_rmtree(path: Any, *args: Any, **kwargs: Any) -> None:
        if ".backup." in str(path) and kwargs.get("ignore_errors") is not True:
            # Allow recovery to remove invalid backups, fail only on new backup cleanup
            if Path(path) != preserved_backups[0]:
                raise OSError("injected step C rmtree failure")
        real_rmtree(path, *args, **kwargs)

    # First run recovers Case A and succeeds, then second run triggers Step C warning on existing dir
    OKFSerializer().serialize(snap2, out_dir)
    monkeypatch.setattr(shutil, "rmtree", _fail_step_c_rmtree)
    res_warn = OKFSerializer().serialize(snap2, out_dir)
    monkeypatch.undo()
    assert res_warn.validation.is_valid
    assert validate_okf_directory(out_dir, snapshot=snap2).is_valid
    assert any("post-swap backup cleanup warning" in w for w in res_warn.warnings)
    for b in list(tmp_path.glob(f"{prefix}.backup.*")):
        real_rmtree(b)


def test_recovery_happy_paths_and_sibling_isolation(tmp_path: Path):
    repo, snap1 = _build_minimal_snapshot(tmp_path)
    out_dir = tmp_path / "rec_out"
    canonical = _validate_and_resolve_output_dir(out_dir)
    prefix = _artifact_prefix_for_target(canonical)

    # Seed an unrelated sibling target and its active staging/backup artifacts
    sibling_dir = tmp_path / "sibling_out"
    sibling_prefix = _artifact_prefix_for_target(_validate_and_resolve_output_dir(sibling_dir))
    sibling_staging = tmp_path / f"{sibling_prefix}.staging.999.aaaa"
    sibling_backup = tmp_path / f"{sibling_prefix}.backup.999.bbbb"
    sibling_staging.mkdir()
    (sibling_staging / "keep.txt").write_text("sibling-staging", encoding="utf-8")
    sibling_backup.mkdir()
    (sibling_backup / "keep.txt").write_text("sibling-backup", encoding="utf-8")

    # Case A: missing out_dir, 1 valid backup + 1 invalid backup + stale staging + stale corrupt
    valid_backup = tmp_path / f"{prefix}.backup.10.1111"
    OKFSerializer().serialize(snap1, valid_backup)
    invalid_backup = tmp_path / f"{prefix}.backup.11.2222"
    invalid_backup.mkdir()
    (invalid_backup / "junk.txt").write_text("bad", encoding="utf-8")
    stale_staging = tmp_path / f"{prefix}.staging.12.3333"
    stale_staging.mkdir()
    stale_corrupt = tmp_path / f"{prefix}.corrupt.13.4444"
    stale_corrupt.mkdir()

    res_a = OKFSerializer().serialize(snap1, out_dir)
    assert res_a.validation.is_valid
    assert list(tmp_path.glob(f"{prefix}.staging.*")) == []
    assert list(tmp_path.glob(f"{prefix}.backup.*")) == []
    assert list(tmp_path.glob(f"{prefix}.corrupt.*")) == []

    # Case B-valid: valid out_dir + obsolete backup + stale staging
    obsolete_backup = tmp_path / f"{prefix}.backup.20.aaaa"
    OKFSerializer().serialize(snap1, obsolete_backup)
    (tmp_path / f"{prefix}.staging.21.bbbb").mkdir()
    res_b_valid = OKFSerializer().serialize(snap1, out_dir)
    assert res_b_valid.validation.is_valid
    assert not obsolete_backup.exists()
    assert list(tmp_path.glob(f"{prefix}.backup.*")) == []

    # Case B-corrupt: corrupt out_dir + 1 valid backup + 1 invalid backup
    (out_dir / "okf_manifest.json").unlink()
    valid_backup_b = tmp_path / f"{prefix}.backup.30.cccc"
    OKFSerializer().serialize(snap1, valid_backup_b)
    invalid_backup_b = tmp_path / f"{prefix}.backup.31.dddd"
    invalid_backup_b.mkdir()
    res_b_corrupt = OKFSerializer().serialize(snap1, out_dir)
    assert res_b_corrupt.validation.is_valid
    assert list(tmp_path.glob(f"{prefix}.corrupt.*")) == []
    assert list(tmp_path.glob(f"{prefix}.backup.*")) == []

    # Case C & Case D: stale staging/corrupt dirs cleaned, sibling artifacts completely untouched
    (tmp_path / f"{prefix}.staging.40.eeee").mkdir()
    (tmp_path / f"{prefix}.corrupt.41.ffff").mkdir()
    OKFSerializer().serialize(snap1, out_dir)
    assert list(tmp_path.glob(f"{prefix}.staging.*")) == []
    assert list(tmp_path.glob(f"{prefix}.corrupt.*")) == []

    shutil.rmtree(out_dir)
    (tmp_path / f"{prefix}.staging.50.1111").mkdir()
    (tmp_path / f"{prefix}.corrupt.51.2222").mkdir()
    OKFSerializer().serialize(snap1, out_dir)
    assert list(tmp_path.glob(f"{prefix}.staging.*")) == []
    assert list(tmp_path.glob(f"{prefix}.corrupt.*")) == []

    # Ambiguous backups (>1 valid or 0 valid) must fail without deleting any backup
    b1 = tmp_path / f"{prefix}.backup.60.1111"
    b2 = tmp_path / f"{prefix}.backup.61.2222"
    OKFSerializer().serialize(snap1, b1)
    OKFSerializer().serialize(snap1, b2)
    (out_dir / "okf_manifest.json").unlink()
    with pytest.raises(OKFSerializationError, match="expected 1 valid backup, found 2"):
        OKFSerializer().serialize(snap1, out_dir)
    assert b1.is_dir() and b2.is_dir() and out_dir.is_dir()

    shutil.rmtree(b1)
    shutil.rmtree(b2)
    bad_b = tmp_path / f"{prefix}.backup.62.3333"
    bad_b.mkdir()
    with pytest.raises(OKFSerializationError, match="expected 1 valid backup, found 0"):
        OKFSerializer().serialize(snap1, out_dir)
    assert bad_b.is_dir() and out_dir.is_dir()

    assert (sibling_staging / "keep.txt").read_text(encoding="utf-8") == "sibling-staging"
    assert (sibling_backup / "keep.txt").read_text(encoding="utf-8") == "sibling-backup"


def test_recovery_rejects_non_directory_artifacts(tmp_path: Path):
    _, snapshot = _build_minimal_snapshot(tmp_path)
    out_dir = tmp_path / "artifact_type_out"
    OKFSerializer().serialize(snapshot, out_dir)
    before_tree = _snapshot_tree_bytes(out_dir)
    canonical = _validate_and_resolve_output_dir(out_dir)
    prefix = _artifact_prefix_for_target(canonical)

    # 1. Regular-file artifacts (.staging.*, .backup.*, .corrupt.*)
    for suffix in ("staging.1.aaaa", "backup.2.bbbb", "corrupt.3.cccc"):
        art = tmp_path / f"{prefix}.{suffix}"
        art.write_text("not-a-dir", encoding="utf-8")
        with pytest.raises(OKFSerializationError, match="non-directory OKF recovery artifact"):
            OKFSerializer().serialize(snapshot, out_dir)
        assert art.is_file()
        assert art.read_text(encoding="utf-8") == "not-a-dir"
        assert _snapshot_tree_bytes(out_dir) == before_tree
        art.unlink()

    # 2. FIFO (named pipe) artifact
    fifo_art = tmp_path / f"{prefix}.staging.4.dddd"
    os.mkfifo(fifo_art)
    with pytest.raises(OKFSerializationError, match="non-directory OKF recovery artifact"):
        OKFSerializer().serialize(snapshot, out_dir)
    assert stat.S_ISFIFO(os.lstat(fifo_art).st_mode)
    assert _snapshot_tree_bytes(out_dir) == before_tree
    fifo_art.unlink()

    # 3. Symlinked staging, backup, and corrupt artifacts (valid and broken)
    target_keep = tmp_path / "symlink_target_keep"
    target_keep.mkdir()
    (target_keep / "important.txt").write_text("safe", encoding="utf-8")

    for suffix, target in (
        ("staging.5.eeee", target_keep),
        ("backup.6.ffff", target_keep),
        ("corrupt.7.0000", tmp_path / "missing_sym_target"),
    ):
        sym_art = tmp_path / f"{prefix}.{suffix}"
        sym_art.symlink_to(target)
        with pytest.raises(OKFSerializationError, match="non-directory OKF recovery artifact"):
            OKFSerializer().serialize(snapshot, out_dir)
        assert sym_art.is_symlink()
        assert (target_keep / "important.txt").read_text(encoding="utf-8") == "safe"
        assert _snapshot_tree_bytes(out_dir) == before_tree
        sym_art.unlink()


def test_recovery_failure_preservation_and_case_b_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _, snapshot = _build_minimal_snapshot(tmp_path)
    out_dir = tmp_path / "rec_fail_out"
    canonical = _validate_and_resolve_output_dir(out_dir)
    prefix = _artifact_prefix_for_target(canonical)

    # 1. Case A backup restoration failure preserves valid_backup
    backup_a = tmp_path / f"{prefix}.backup.1.aaaa"
    OKFSerializer().serialize(snapshot, backup_a)
    backup_a_bytes = _snapshot_tree_bytes(backup_a)

    real_replace = os.replace

    def _fail_restore(src: Any, dst: Any) -> None:
        if Path(src) == backup_a and Path(dst) == canonical:
            raise OSError("injected Case A restore failure")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _fail_restore)
    with pytest.raises(OKFSerializationError, match="Failed restoring OKF backup"):
        OKFSerializer().serialize(snapshot, out_dir)
    monkeypatch.undo()
    assert backup_a.is_dir()
    assert _snapshot_tree_bytes(backup_a) == backup_a_bytes
    assert not out_dir.exists()
    shutil.rmtree(backup_a)

    # 2. Case B restoration failure after corrupt quarantine preserves BOTH backup and quarantine
    OKFSerializer().serialize(snapshot, out_dir)
    (out_dir / "okf_manifest.json").unlink()
    (out_dir / "corrupt_marker.txt").write_text("corrupt-data", encoding="utf-8")
    backup_b = tmp_path / f"{prefix}.backup.2.bbbb"
    OKFSerializer().serialize(snapshot, backup_b)
    backup_b_bytes = _snapshot_tree_bytes(backup_b)

    def _fail_case_b_restore(src: Any, dst: Any) -> None:
        if Path(src) == backup_b and Path(dst) == canonical:
            raise OSError("injected Case B restore failure")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _fail_case_b_restore)
    with pytest.raises(OKFSerializationError, match="corrupt target preserved"):
        OKFSerializer().serialize(snapshot, out_dir)
    monkeypatch.undo()

    assert backup_b.is_dir() and _snapshot_tree_bytes(backup_b) == backup_b_bytes
    quarantines = list(tmp_path.glob(f"{prefix}.corrupt.*"))
    assert len(quarantines) == 1
    assert (quarantines[0] / "corrupt_marker.txt").read_text(encoding="utf-8") == "corrupt-data"
    assert not out_dir.exists()

    # 3. Case B post-restoration validation failure with SUCCESSFUL rollback
    #    Re-create corrupt out_dir (reuse backup_b) and clean prior quarantine first
    shutil.rmtree(quarantines[0])
    out_dir.mkdir()
    (out_dir / "corrupt_marker2.txt").write_text("corrupt-2", encoding="utf-8")

    real_validate = okf_mod.validate_okf_directory

    def _fail_post_restore_validate(path: Any, **kwargs: Any) -> Any:
        # Fail only when verifying canonical_target during restore (not backup classification)
        if Path(path) == canonical and kwargs.get("raise_on_error") is True:
            raise OKFValidationError(["injected post-restore validation failure"])
        return real_validate(path, **kwargs)

    monkeypatch.setattr(okf_mod, "validate_okf_directory", _fail_post_restore_validate)
    with pytest.raises(OKFSerializationError, match="rolled back backup"):
        OKFSerializer().serialize(snapshot, out_dir)
    monkeypatch.undo()

    # Valid backup is restored to its original recovery path; quarantine is preserved; out_dir is absent
    assert backup_b.is_dir() and _snapshot_tree_bytes(backup_b) == backup_b_bytes
    quarantines_rb = list(tmp_path.glob(f"{prefix}.corrupt.*"))
    assert len(quarantines_rb) == 1
    assert (quarantines_rb[0] / "corrupt_marker2.txt").read_text(encoding="utf-8") == "corrupt-2"
    assert not out_dir.exists()

    # 4. Case B post-restoration validation failure when rollback ALSO fails
    shutil.rmtree(quarantines_rb[0])
    out_dir.mkdir()
    (out_dir / "corrupt_marker3.txt").write_text("corrupt-3", encoding="utf-8")

    def _fail_rollback_replace(src: Any, dst: Any) -> None:
        if Path(src) == canonical and Path(dst) == backup_b:
            raise OSError("injected rollback failure")
        real_replace(src, dst)

    monkeypatch.setattr(okf_mod, "validate_okf_directory", _fail_post_restore_validate)
    monkeypatch.setattr(os, "replace", _fail_rollback_replace)
    with pytest.raises(OKFSerializationError) as exc_info:
        OKFSerializer().serialize(snapshot, out_dir)
    monkeypatch.undo()

    msg = str(exc_info.value)
    assert str(canonical) in msg and str(backup_b) in msg
    quarantines_rb_fail = list(tmp_path.glob(f"{prefix}.corrupt.*"))
    assert len(quarantines_rb_fail) == 1
    assert (quarantines_rb_fail[0] / "corrupt_marker3.txt").read_text(encoding="utf-8") == "corrupt-3"
    assert out_dir.is_dir() and _snapshot_tree_bytes(out_dir) == backup_b_bytes


def test_recovery_cleanup_failure_ordering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _, snapshot = _build_minimal_snapshot(tmp_path)
    out_dir = tmp_path / "rec_cleanup_out"
    canonical = _validate_and_resolve_output_dir(out_dir)
    prefix = _artifact_prefix_for_target(canonical)

    real_rmtree = shutil.rmtree

    # 1. Case B-valid cleanup failure before mutation preserves valid out_dir & obsolete backup
    OKFSerializer().serialize(snapshot, out_dir)
    valid_bytes = _snapshot_tree_bytes(out_dir)
    obs_backup = tmp_path / f"{prefix}.backup.1.aaaa"
    OKFSerializer().serialize(snapshot, obs_backup)

    def _fail_backup_rm(path: Any, *args: Any, **kwargs: Any) -> None:
        if Path(path) == obs_backup:
            raise OSError("injected obsolete backup cleanup failure")
        real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", _fail_backup_rm)
    with pytest.raises(OKFSerializationError, match="Failed cleaning OKF recovery obsolete backup"):
        OKFSerializer().serialize(snapshot, out_dir)
    monkeypatch.undo()
    assert _snapshot_tree_bytes(out_dir) == valid_bytes
    assert obs_backup.is_dir()
    real_rmtree(obs_backup)

    # 2. Case B-corrupt stale staging cleanup failure before mutation preserves BOTH valid_backup and out_dir
    (out_dir / "okf_manifest.json").unlink()
    valid_b = tmp_path / f"{prefix}.backup.2.bbbb"
    OKFSerializer().serialize(snapshot, valid_b)
    valid_b_bytes = _snapshot_tree_bytes(valid_b)
    stale_s = tmp_path / f"{prefix}.staging.2.cccc"
    stale_s.mkdir()

    def _fail_staging_rm(path: Any, *args: Any, **kwargs: Any) -> None:
        if Path(path) == stale_s:
            raise OSError("injected stale staging cleanup failure")
        real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", _fail_staging_rm)
    with pytest.raises(OKFSerializationError, match="Failed cleaning OKF recovery staging"):
        OKFSerializer().serialize(snapshot, out_dir)
    monkeypatch.undo()
    assert valid_b.is_dir() and _snapshot_tree_bytes(valid_b) == valid_b_bytes
    assert out_dir.is_dir()

    # 3. Case A post-restore invalid_backup cleanup failure leaves restored out_dir valid
    real_rmtree(stale_s)
    real_rmtree(out_dir)
    inv_b = tmp_path / f"{prefix}.backup.3.dddd"
    inv_b.mkdir()

    def _fail_invalid_backup_rm(path: Any, *args: Any, **kwargs: Any) -> None:
        if Path(path) == inv_b:
            raise OSError("injected invalid backup cleanup failure")
        real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", _fail_invalid_backup_rm)
    with pytest.raises(OKFSerializationError, match="Failed cleaning OKF recovery invalid backup"):
        OKFSerializer().serialize(snapshot, out_dir)
    monkeypatch.undo()
    assert validate_okf_directory(out_dir, snapshot=snapshot).is_valid
    assert _snapshot_tree_bytes(out_dir) == valid_b_bytes
    real_rmtree(inv_b)


def test_export_lock_contention_and_lockfile_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _, snapshot = _build_minimal_snapshot(tmp_path)
    out_dir = tmp_path / "lock_safety_out"
    canonical = _validate_and_resolve_output_dir(out_dir)
    prefix = _artifact_prefix_for_target(canonical)
    lock_path = canonical.parent / f"{prefix}.lock"

    # 1. Cross-process lock contention (flock held by another open fd)
    lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        with pytest.raises(OKFSerializationError, match="Timed out acquiring cross-process OKF lock"):
            OKFSerializer().serialize(snapshot, out_dir, lock_timeout_seconds=0.05)
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)
    lock_path.unlink()

    # In-process lock must be released after cross-process timeout
    assert OKFSerializer().serialize(snapshot, out_dir, lock_timeout_seconds=0.0).validation.is_valid
    lock_path.unlink()

    # 2. Lockfile as valid symlink and broken symlink must fail closed without following
    sym_target = tmp_path / "lock_target.txt"
    sym_target.write_text("untouched", encoding="utf-8")
    lock_path.symlink_to(sym_target)
    with pytest.raises(OKFSerializationError, match="cannot be a symlink"):
        OKFSerializer().serialize(snapshot, out_dir, lock_timeout_seconds=0.0)
    assert lock_path.is_symlink()
    assert sym_target.read_text(encoding="utf-8") == "untouched"
    lock_path.unlink()

    lock_path.symlink_to(tmp_path / "missing_lock_target")
    with pytest.raises(OKFSerializationError, match="cannot be a symlink"):
        OKFSerializer().serialize(snapshot, out_dir, lock_timeout_seconds=0.0)
    assert lock_path.is_symlink()
    lock_path.unlink()

    # Verify in-process lock was released after symlink rejection
    assert OKFSerializer().serialize(snapshot, out_dir, lock_timeout_seconds=0.0).validation.is_valid
    lock_path.unlink()

    # 3. Missing O_NOFOLLOW fails closed instead of silently disabling symlink protection
    monkeypatch.delattr(os, "O_NOFOLLOW", raising=False)
    with pytest.raises(OKFSerializationError, match="O_NOFOLLOW"):
        OKFSerializer().serialize(snapshot, out_dir, lock_timeout_seconds=0.0)
    monkeypatch.undo()

    # 4. Pre-existing FIFO at lockfile path & TOCTOU FIFO/non-regular fstat check using O_NONBLOCK
    os.mkfifo(lock_path)
    with pytest.raises(OKFSerializationError, match="not a regular file"):
        OKFSerializer().serialize(snapshot, out_dir, lock_timeout_seconds=0.0)
    lock_path.unlink()

    # Simulate TOCTOU: os.open receives O_NONBLOCK and opens a FIFO created right before os.open
    real_open = os.open
    opened_flags: List[int] = []

    def _toctou_fifo_open(path: Any, flags: int, mode: int = 0o777, **kwargs: Any) -> int:
        if not kwargs and Path(path) == lock_path:
            opened_flags.append(flags)
            assert (flags & os.O_NONBLOCK) != 0
            assert (flags & os.O_NOFOLLOW) != 0
            if not Path(path).exists():
                os.mkfifo(path)
            # Open read-write non-blocking on FIFO so open does not block even with no reader
            return real_open(path, os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, mode)
        return real_open(path, flags, mode, **kwargs)

    monkeypatch.setattr(os, "open", _toctou_fifo_open)
    with pytest.raises(OKFSerializationError, match="not a regular file"):
        OKFSerializer().serialize(snapshot, out_dir, lock_timeout_seconds=0.0)
    monkeypatch.undo()
    assert len(opened_flags) == 1
    lock_path.unlink()
    # Subsequent export proves in-process lock was released
    assert OKFSerializer().serialize(snapshot, out_dir, lock_timeout_seconds=0.0).validation.is_valid


def test_lock_cleanup_semantics_and_exception_preservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _, snapshot = _build_minimal_snapshot(tmp_path)
    out_dir = tmp_path / "lock_cleanup_out"
    canonical = _validate_and_resolve_output_dir(out_dir)
    prefix = _artifact_prefix_for_target(canonical)
    lock_path = canonical.parent / f"{prefix}.lock"

    real_flock = fcntl.flock
    real_close = os.close
    real_open = os.open

    def _track_lock_fd_open(path: Any, flags: int, mode: int = 0o777, **kwargs: Any) -> int:
        fd = real_open(path, flags, mode, **kwargs)
        if not kwargs and Path(path) == lock_path:
            tracked_fds.append(fd)
        return fd

    # 1. flock(LOCK_UN) fails after successful export -> os.close & in_proc_lock.release run; warning returned
    tracked_fds: List[int] = []
    closed_fds: List[int] = []

    def _fail_unlock(fd: int, op: int) -> None:
        if fd in tracked_fds and op == fcntl.LOCK_UN:
            raise OSError("injected flock unlock error")
        real_flock(fd, op)

    def _spy_close(fd: int) -> None:
        if fd in tracked_fds:
            closed_fds.append(fd)
        real_close(fd)

    monkeypatch.setattr(os, "open", _track_lock_fd_open)
    monkeypatch.setattr(fcntl, "flock", _fail_unlock)
    monkeypatch.setattr(os, "close", _spy_close)
    res_unlock_fail = OKFSerializer().serialize(snapshot, out_dir, lock_timeout_seconds=0.0)
    monkeypatch.undo()
    assert res_unlock_fail.validation.is_valid
    assert validate_okf_directory(out_dir, snapshot=snapshot).is_valid
    assert tracked_fds == closed_fds
    assert any("flock(LOCK_UN)" in w for w in res_unlock_fail.warnings)

    # 2. os.close fails after successful export -> warning returned, in_proc_lock released
    tracked_fds.clear()

    def _fail_close(fd: int) -> None:
        if fd in tracked_fds:
            raise OSError("injected os.close error")
        real_close(fd)

    monkeypatch.setattr(os, "open", _track_lock_fd_open)
    monkeypatch.setattr(os, "close", _fail_close)
    try:
        res_close_fail = OKFSerializer().serialize(snapshot, out_dir, lock_timeout_seconds=0.0)
    finally:
        monkeypatch.undo()
        for fd in tracked_fds:
            try:
                real_close(fd)
            except OSError:
                pass
    assert res_close_fail.validation.is_valid
    assert any("os.close" in w for w in res_close_fail.warnings)

    # 3. Both flock(LOCK_UN) and os.close fail -> both warnings collected, export still succeeds
    tracked_fds.clear()
    monkeypatch.setattr(os, "open", _track_lock_fd_open)
    monkeypatch.setattr(fcntl, "flock", _fail_unlock)
    monkeypatch.setattr(os, "close", _fail_close)
    try:
        res_both_fail = OKFSerializer().serialize(snapshot, out_dir, lock_timeout_seconds=0.0)
    finally:
        monkeypatch.undo()
        for fd in tracked_fds:
            try:
                real_close(fd)
            except OSError:
                pass
    assert res_both_fail.validation.is_valid
    assert any("flock(LOCK_UN)" in w for w in res_both_fail.warnings)
    assert any("os.close" in w for w in res_both_fail.warnings)

    # 4. Export exception already propagating while unlock AND close fail -> primary exception preserved
    tracked_fds.clear()

    def _raise_primary(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("primary export failure")

    monkeypatch.setattr(os, "open", _track_lock_fd_open)
    monkeypatch.setattr(okf_mod, "_recover_and_prepare_output_dir", _raise_primary)
    monkeypatch.setattr(fcntl, "flock", _fail_unlock)
    monkeypatch.setattr(os, "close", _fail_close)
    try:
        with pytest.raises(RuntimeError, match="primary export failure"):
            OKFSerializer().serialize(snapshot, out_dir, lock_timeout_seconds=0.0)
    finally:
        monkeypatch.undo()
        for fd in tracked_fds:
            try:
                real_close(fd)
            except OSError:
                pass

    # 5. Cross-process flock fails after in_proc_lock & os.open succeed -> fd closed, in_proc_lock released
    tracked_fds.clear()
    closed_fds.clear()

    def _fail_lock_ex(fd: int, op: int) -> None:
        if fd in tracked_fds and (op & fcntl.LOCK_EX):
            raise OSError("injected flock LOCK_EX error")
        real_flock(fd, op)

    monkeypatch.setattr(os, "open", _track_lock_fd_open)
    monkeypatch.setattr(fcntl, "flock", _fail_lock_ex)
    monkeypatch.setattr(os, "close", _spy_close)
    with pytest.raises(OKFSerializationError, match="Failed acquiring cross-process OKF lock"):
        OKFSerializer().serialize(snapshot, out_dir, lock_timeout_seconds=0.0)
    monkeypatch.undo()
    assert tracked_fds == closed_fds

    # Immediate follow-up export proves in_proc_lock was released
    assert OKFSerializer().serialize(snapshot, out_dir, lock_timeout_seconds=0.0).validation.is_valid


def test_restore_and_verify_backup_rolls_back_on_arbitrary_exception_and_propagates_base_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _, snapshot = _build_minimal_snapshot(tmp_path)
    out_dir = tmp_path / "rec_runtime_err_out"
    canonical = _validate_and_resolve_output_dir(out_dir)
    prefix = _artifact_prefix_for_target(canonical)

    # Prepare Case B: corrupt out_dir + 1 valid backup
    out_dir.mkdir()
    (out_dir / "corrupt_marker.txt").write_text("corrupt-runtime-case", encoding="utf-8")
    valid_backup = tmp_path / f"{prefix}.backup.1.abcd"
    OKFSerializer().serialize(snapshot, valid_backup)
    backup_bytes = _snapshot_tree_bytes(valid_backup)

    real_validate = okf_mod.validate_okf_directory

    def _raise_runtime_on_post_restore(path: Any, **kwargs: Any) -> Any:
        if Path(path) == canonical and kwargs.get("raise_on_error") is True:
            raise RuntimeError("injected unexpected post-restore error")
        return real_validate(path, **kwargs)

    monkeypatch.setattr(okf_mod, "validate_okf_directory", _raise_runtime_on_post_restore)
    with pytest.raises(OKFSerializationError) as exc_info:
        OKFSerializer().serialize(snapshot, out_dir, lock_timeout_seconds=0.0)
    monkeypatch.undo()

    # Valid backup is restored to its original path, quarantine is preserved, canonical_target is absent
    assert valid_backup.is_dir()
    assert _snapshot_tree_bytes(valid_backup) == backup_bytes
    quarantines = list(tmp_path.glob(f"{prefix}.corrupt.*"))
    assert len(quarantines) == 1
    assert (quarantines[0] / "corrupt_marker.txt").read_text(encoding="utf-8") == "corrupt-runtime-case"
    assert not out_dir.exists()

    # OKFSerializationError preserves original RuntimeError in __cause__ and message
    assert isinstance(exc_info.value.__cause__, RuntimeError)
    assert "injected unexpected post-restore error" in str(exc_info.value.__cause__)
    assert "injected unexpected post-restore error" in str(exc_info.value)

    # BaseException (KeyboardInterrupt) must not be caught or wrapped
    shutil.rmtree(quarantines[0])
    out_dir.mkdir()
    (out_dir / "corrupt_marker_kb.txt").write_text("corrupt-kb", encoding="utf-8")

    def _raise_keyboard_interrupt_on_post_restore(path: Any, **kwargs: Any) -> Any:
        if Path(path) == canonical and kwargs.get("raise_on_error") is True:
            raise KeyboardInterrupt("injected keyboard interrupt")
        return real_validate(path, **kwargs)

    monkeypatch.setattr(okf_mod, "validate_okf_directory", _raise_keyboard_interrupt_on_post_restore)
    with pytest.raises(KeyboardInterrupt, match="injected keyboard interrupt"):
        OKFSerializer().serialize(snapshot, out_dir, lock_timeout_seconds=0.0)
    monkeypatch.undo()
    assert out_dir.is_dir() and _snapshot_tree_bytes(out_dir) == backup_bytes
    assert not valid_backup.exists()


def _prepare_render_context(
    snapshot: Any,
) -> Tuple[Any, Dict[str, str], Dict[str, List[Any]], Dict[str, List[Any]], Dict[str, List[Any]], Dict[str, List[Any]]]:
    from collections import defaultdict

    reg = okf_mod._build_registry(snapshot)
    entity_hashes = okf_mod._compute_entity_hashes(snapshot)
    edges_by_source: Dict[str, List[Any]] = defaultdict(list)
    edges_by_target: Dict[str, List[Any]] = defaultdict(list)
    for edge in sorted(snapshot.edges, key=lambda item: item.id):
        edges_by_source[edge.source_id].append(edge)
        edges_by_target[edge.target_id].append(edge)
    syms_by_mod: Dict[str, List[Any]] = defaultdict(list)
    for sym in snapshot.symbols:
        syms_by_mod[sym.module_id].append(sym)
    resolutions_by_mod: Dict[str, List[Any]] = defaultdict(list)
    for res in sorted(
        snapshot.import_resolutions,
        key=lambda item: (item.observation_id, item.binding_ordinal),
    ):
        mod_id = reg.obs_owner_mod_id[res.observation_id]
        resolutions_by_mod[mod_id].append(res)
    return reg, entity_hashes, edges_by_source, edges_by_target, syms_by_mod, resolutions_by_mod


def test_render_input_descriptors_determinism_canonical_projections_and_manifest_hashes(
    tmp_path: Path,
):
    repo = tmp_path / "phase1_repo"
    _create_full_okf_demo_repo(repo)
    snapshot = KnowledgeGraphBuilder().build(repo)
    serializer = OKFSerializer()

    # Identical snapshots produce identical render-input hashes and manifest records
    res1 = serializer.render(snapshot)
    res2 = serializer.render(snapshot.model_copy(deep=True))
    assert len(res1.documents) >= 5
    for r1, r2 in zip(res1.documents, res2.documents):
        assert r1.render_input_hash is not None
        assert len(r1.render_input_hash) == 64
        assert r1.render_input_hash == r2.render_input_hash

    manifest_docs = {rec["doc_path"]: rec for rec in res1.manifest["documents"]}
    for rec in res1.documents:
        assert manifest_docs[rec.doc_path]["render_input_hash"] == rec.render_input_hash

    reg, entity_hashes, edges_by_source, edges_by_target, syms_by_mod, res_by_mod = (
        _prepare_render_context(snapshot)
    )

    # Verify canonical projection shapes for all 5 document types (snapshot_id /
    # content_fingerprint excluded uniformly as refreshable envelope metadata)
    repo_inputs = serializer._build_repository_render_inputs(
        snapshot, reg=reg, entity_hashes=entity_hashes, edges_by_source=edges_by_source
    )
    assert repo_inputs.doc_type == "repository"
    assert "snapshot_id" not in repo_inputs.canonical_payload
    assert "content_fingerprint" not in repo_inputs.canonical_payload
    assert repo_inputs.canonical_payload["entity_id"] == snapshot.repository.id
    assert [eid for eid, _ in repo_inputs.canonical_payload["entity_content_hashes"]] == sorted(
        eid for eid, _ in repo_inputs.entity_content_hashes
    )
    assert repo_inputs.render_input_hash == okf_mod._canonical_sha256(repo_inputs.canonical_payload)
    assert repo_inputs.render_input_hash == manifest_docs["repository.md"]["render_input_hash"]

    cfg = snapshot.configurations[0]
    cfg_inputs = serializer._build_configuration_render_inputs(
        snapshot,
        cfg,
        reg=reg,
        entity_hashes=entity_hashes,
        edges_by_source=edges_by_source,
        edges_by_target=edges_by_target,
    )
    assert cfg_inputs.doc_type == "configuration"
    assert "snapshot_id" not in cfg_inputs.canonical_payload
    assert "content_fingerprint" not in cfg_inputs.canonical_payload
    assert cfg_inputs.canonical_payload["entity_content_hashes"] == [[cfg.id, entity_hashes[cfg.id]]]
    assert cfg_inputs.render_input_hash == manifest_docs[cfg_inputs.doc_path]["render_input_hash"]

    dep = snapshot.dependencies[0]
    dep_inputs = serializer._build_dependency_render_inputs(
        snapshot, dep, reg=reg, entity_hashes=entity_hashes, edges_by_target=edges_by_target
    )
    assert dep_inputs.doc_type == "dependency"
    assert "snapshot_id" not in dep_inputs.canonical_payload
    assert "content_fingerprint" not in dep_inputs.canonical_payload
    assert dep_inputs.canonical_payload["entity_content_hashes"] == [[dep.id, entity_hashes[dep.id]]]
    assert dep_inputs.render_input_hash == manifest_docs[dep_inputs.doc_path]["render_input_hash"]

    calc_mod = next(m for m in snapshot.modules if m.file_path == "app/calc.py")
    mod_inputs = serializer._build_module_render_inputs(
        snapshot,
        calc_mod,
        symbols=syms_by_mod[calc_mod.id],
        resolutions=res_by_mod[calc_mod.id],
        reg=reg,
        entity_hashes=entity_hashes,
        edges_by_source=edges_by_source,
        edges_by_target=edges_by_target,
    )
    assert mod_inputs.doc_type == "module"
    assert "snapshot_id" not in mod_inputs.canonical_payload
    assert "content_fingerprint" not in mod_inputs.canonical_payload
    assert mod_inputs.render_input_hash == manifest_docs[mod_inputs.doc_path]["render_input_hash"]

    test_mod = next(m for m in snapshot.modules if m.file_path == "tests/test_calc.py")
    test_inputs = serializer._build_module_render_inputs(
        snapshot,
        test_mod,
        symbols=syms_by_mod[test_mod.id],
        resolutions=res_by_mod[test_mod.id],
        reg=reg,
        entity_hashes=entity_hashes,
        edges_by_source=edges_by_source,
        edges_by_target=edges_by_target,
    )
    assert test_inputs.doc_type == "test_module"
    assert "snapshot_id" not in test_inputs.canonical_payload
    assert test_inputs.render_input_hash == manifest_docs[test_inputs.doc_path]["render_input_hash"]

    # All 5 document types treat snapshot_id and content_fingerprint consistently as
    # refreshable envelope metadata: excluded from render_input_hash while rendered
    # accurately in YAML frontmatter (and repository.md summary body).
    dirty_token = "dirty"
    valid_dirty_snap_id = (
        f"snap:{snapshot.repository.id}:{dirty_token}:{snapshot.content_fingerprint}:"
        f"{snapshot.schema_version}:{snapshot.scanner_version}"
    )
    shifted_cases = (
        (valid_dirty_snap_id, snapshot.content_fingerprint, True),
        ("snap:changed-only-id", snapshot.content_fingerprint, False),
        (snapshot.id, "e" * 64, False),
        ("snap:changed", "f" * 64, False),
    )
    for new_snap_id, new_fp, run_snap_validate in shifted_cases:
        shifted_snap = snapshot.model_copy(
            update={"id": new_snap_id, "content_fingerprint": new_fp}
        )
        assert (
            serializer._build_repository_render_inputs(
                shifted_snap, reg=reg, entity_hashes=entity_hashes, edges_by_source=edges_by_source
            ).render_input_hash
            == repo_inputs.render_input_hash
        )
        assert (
            serializer._build_configuration_render_inputs(
                shifted_snap,
                cfg,
                reg=reg,
                entity_hashes=entity_hashes,
                edges_by_source=edges_by_source,
                edges_by_target=edges_by_target,
            ).render_input_hash
            == cfg_inputs.render_input_hash
        )
        assert (
            serializer._build_dependency_render_inputs(
                shifted_snap, dep, reg=reg, entity_hashes=entity_hashes, edges_by_target=edges_by_target
            ).render_input_hash
            == dep_inputs.render_input_hash
        )
        assert (
            serializer._build_module_render_inputs(
                shifted_snap,
                calc_mod,
                symbols=syms_by_mod[calc_mod.id],
                resolutions=res_by_mod[calc_mod.id],
                reg=reg,
                entity_hashes=entity_hashes,
                edges_by_source=edges_by_source,
                edges_by_target=edges_by_target,
            ).render_input_hash
            == mod_inputs.render_input_hash
        )
        assert (
            serializer._build_module_render_inputs(
                shifted_snap,
                test_mod,
                symbols=syms_by_mod[test_mod.id],
                resolutions=res_by_mod[test_mod.id],
                reg=reg,
                entity_hashes=entity_hashes,
                edges_by_source=edges_by_source,
                edges_by_target=edges_by_target,
            ).render_input_hash
            == test_inputs.render_input_hash
        )

        # Full render still emits updated snapshot_id & content_fingerprint in YAML frontmatter
        shifted_rendered = serializer.render(shifted_snap, validate=run_snap_validate)
        assert shifted_rendered.validation.is_valid
        shifted_manifest_docs = {
            entry["doc_path"]: entry for entry in shifted_rendered.manifest["documents"]
        }
        assert set(shifted_manifest_docs.keys()) == set(manifest_docs.keys())
        for doc_path, orig_entry in manifest_docs.items():
            assert shifted_manifest_docs[doc_path]["render_input_hash"] == orig_entry["render_input_hash"]
            fm, body = _parse_frontmatter(
                shifted_rendered.rendered_files[doc_path].decode("utf-8")
            )
            assert fm["snapshot_id"] == new_snap_id
            assert fm["content_fingerprint"] == new_fp
            if fm["doc_type"] == "repository":
                assert f"- **Snapshot ID**: `{new_snap_id}`" in body

    # Direct descriptor-based renderer also emits requested snapshot_id / content_fingerprint
    repo_rec_custom, repo_bytes_custom = serializer._render_repository_doc_from_inputs(
        repo_inputs, snapshot_id="snap:direct", content_fingerprint="d" * 64
    )
    assert repo_rec_custom.render_input_hash == repo_inputs.render_input_hash
    repo_fm_custom, repo_body_custom = _parse_frontmatter(repo_bytes_custom.decode("utf-8"))
    assert repo_fm_custom["snapshot_id"] == "snap:direct"
    assert repo_fm_custom["content_fingerprint"] == "d" * 64
    assert "- **Snapshot ID**: `snap:direct`" in repo_body_custom

    # Descriptor-based rendering preserves byte-for-byte output and passes validate_okf_directory
    out_dir = tmp_path / "phase1_out"
    exported = serializer.serialize(snapshot, out_dir)
    assert exported.validation.is_valid
    assert validate_okf_directory(out_dir, snapshot=snapshot).is_valid
    for rec in exported.documents:
        assert exported.rendered_files[rec.doc_path] == res1.rendered_files[rec.doc_path]

    # Manifest validation catches invalid render_input_hash but accepts legacy manifests without it
    bad_manifest = json.loads((out_dir / "okf_manifest.json").read_text(encoding="utf-8"))
    bad_manifest["documents"][0]["render_input_hash"] = "not-a-sha256"
    (out_dir / "okf_manifest.json").write_text(
        json.dumps(bad_manifest, indent=2) + "\n", encoding="utf-8"
    )
    bad_rep = validate_okf_directory(out_dir, raise_on_error=False)
    assert not bad_rep.is_valid
    assert any("render_input_hash" in err for err in bad_rep.errors)

    legacy_manifest = json.loads((out_dir / "okf_manifest.json").read_text(encoding="utf-8"))
    for doc_entry in legacy_manifest["documents"]:
        doc_entry.pop("render_input_hash", None)
    (out_dir / "okf_manifest.json").write_text(
        json.dumps(legacy_manifest, indent=2) + "\n", encoding="utf-8"
    )
    assert validate_okf_directory(out_dir, snapshot=snapshot, raise_on_error=False).is_valid


def test_render_input_hash_detects_all_rendered_fields_entity_hashes_and_links(
    tmp_path: Path,
):
    repo = tmp_path / "sensitivity_repo"
    _create_full_okf_demo_repo(repo)
    snapshot = KnowledgeGraphBuilder().build(repo)
    serializer = OKFSerializer()

    reg, entity_hashes, edges_by_source, edges_by_target, syms_by_mod, res_by_mod = (
        _prepare_render_context(snapshot)
    )

    # --- 1. Repository field & entity_content_hashes mutations ---
    base_repo_in = serializer._build_repository_render_inputs(
        snapshot, reg=reg, entity_hashes=entity_hashes, edges_by_source=edges_by_source
    )
    repo_mutations = [
        snapshot.model_copy(
            update={"repository": snapshot.repository.model_copy(update={"name": "renamed-repo"})}
        ),
        snapshot.model_copy(
            update={"repository": snapshot.repository.model_copy(update={"root_path": "/other/root"})}
        ),
        snapshot.model_copy(
            update={"repository": snapshot.repository.model_copy(update={"remote_url": "https://example.com/x.git"})}
        ),
        snapshot.model_copy(
            update={"repository": snapshot.repository.model_copy(update={"default_branch": "develop"})}
        ),
        snapshot.model_copy(
            update={
                "repository": snapshot.repository.model_copy(
                    update={
                        "language_stats": [
                            LanguageStat(language="Python", file_count=99, total_bytes=12345),
                            *snapshot.repository.language_stats[1:],
                        ]
                    }
                )
            }
        ),
        snapshot.model_copy(
            update={
                "repository": snapshot.repository.model_copy(
                    update={
                        "provenance": snapshot.repository.provenance.model_copy(
                            update={"extraction_method": "manual_scan"}
                        )
                    }
                )
            }
        ),
        snapshot.model_copy(
            update={
                "directories": [
                    snapshot.directories[0].model_copy(update={"path": "renamed_dir"}),
                    *snapshot.directories[1:],
                ]
            }
        ),
        snapshot.model_copy(
            update={
                "directories": [
                    snapshot.directories[0].model_copy(
                        update={
                            "provenance": snapshot.directories[0].provenance.model_copy(
                                update={"source_file": "alt_dir"}
                            )
                        }
                    ),
                    *snapshot.directories[1:],
                ]
            }
        ),
        snapshot.model_copy(
            update={
                "frameworks": [
                    snapshot.frameworks[0].model_copy(update={"name": "litestar"}),
                    *snapshot.frameworks[1:],
                ]
            }
        ),
        snapshot.model_copy(
            update={
                "frameworks": [
                    snapshot.frameworks[0].model_copy(update={"category": "cli_framework"}),
                    *snapshot.frameworks[1:],
                ]
            }
        ),
        snapshot.model_copy(
            update={
                "frameworks": [
                    snapshot.frameworks[0].model_copy(
                        update={
                            "provenance": snapshot.frameworks[0].provenance.model_copy(
                                update={"confidence": "low"}
                            )
                        }
                    ),
                    *snapshot.frameworks[1:],
                ]
            }
        ),
        snapshot.model_copy(
            update={
                "file_inventory": [
                    snapshot.file_inventory[0].model_copy(
                        update={"size_bytes": snapshot.file_inventory[0].size_bytes + 10}
                    ),
                    *snapshot.file_inventory[1:],
                ]
            }
        ),
        snapshot.model_copy(
            update={
                "file_fingerprints": [
                    snapshot.file_fingerprints[0].model_copy(
                        update={"content_status": "skipped_oversized", "file_sha256": None}
                    ),
                    *snapshot.file_fingerprints[1:],
                ]
            }
        ),
    ]
    for mutated_snap in repo_mutations:
        mut_in = serializer._build_repository_render_inputs(
            mutated_snap, reg=reg, entity_hashes=entity_hashes, edges_by_source=edges_by_source
        )
        assert mut_in.render_input_hash != base_repo_in.render_input_hash

    for eid in (snapshot.repository.id, snapshot.directories[0].id, snapshot.frameworks[0].id):
        alt_hashes = {**entity_hashes, eid: "0" * 64}
        mut_in = serializer._build_repository_render_inputs(
            snapshot, reg=reg, entity_hashes=alt_hashes, edges_by_source=edges_by_source
        )
        assert mut_in.render_input_hash != base_repo_in.render_input_hash

    # --- 2. Configuration field & entity_content_hashes mutations ---
    cfg = snapshot.configurations[0]
    base_cfg_in = serializer._build_configuration_render_inputs(
        snapshot,
        cfg,
        reg=reg,
        entity_hashes=entity_hashes,
        edges_by_source=edges_by_source,
        edges_by_target=edges_by_target,
    )
    for cfg_update in (
        {"file_path": "alt_pyproject.toml"},
        {"file_type": "setup_cfg"},
        {"project_name": "other-name"},
        {"project_version": "9.9.9"},
        {"requires_python": ">=3.13"},
        {"metadata": {**cfg.metadata, "extra": True}},
        {"provenance": cfg.provenance.model_copy(update={"extraction_method": "custom_toml"})},
    ):
        mut_cfg = cfg.model_copy(update=cfg_update)
        assert (
            serializer._build_configuration_render_inputs(
                snapshot,
                mut_cfg,
                reg=reg,
                entity_hashes=entity_hashes,
                edges_by_source=edges_by_source,
                edges_by_target=edges_by_target,
            ).render_input_hash
            != base_cfg_in.render_input_hash
        )
    assert (
        serializer._build_configuration_render_inputs(
            snapshot,
            cfg,
            reg=reg,
            entity_hashes={**entity_hashes, cfg.id: "1" * 64},
            edges_by_source=edges_by_source,
            edges_by_target=edges_by_target,
        ).render_input_hash
        != base_cfg_in.render_input_hash
    )

    # --- 3. Dependency field & entity_content_hashes mutations ---
    dep = next(
        d
        for d in snapshot.dependencies
        if any(e.relation_type == "IMPORTS" for e in edges_by_target.get(d.id, ()))
    )
    base_dep_in = serializer._build_dependency_render_inputs(
        snapshot, dep, reg=reg, entity_hashes=entity_hashes, edges_by_target=edges_by_target
    )
    for dep_update in (
        {"normalized_name": "other-pkg"},
        {"ecosystem": "npm"},
        {"known_import_roots": [*dep.known_import_roots, "extra_root"]},
        {"specifiers": [*dep.specifiers, dep.specifiers[0].model_copy(update={"specifier": ">=9.0"})]},
        {"provenance": dep.provenance.model_copy(update={"source_file": "alt.toml"})},
    ):
        mut_dep = dep.model_copy(update=dep_update)
        assert (
            serializer._build_dependency_render_inputs(
                snapshot,
                mut_dep,
                reg=reg,
                entity_hashes=entity_hashes,
                edges_by_target=edges_by_target,
            ).render_input_hash
            != base_dep_in.render_input_hash
        )
    assert (
        serializer._build_dependency_render_inputs(
            snapshot,
            dep,
            reg=reg,
            entity_hashes={**entity_hashes, dep.id: "2" * 64},
            edges_by_target=edges_by_target,
        ).render_input_hash
        != base_dep_in.render_input_hash
    )

    # --- 4. Module, SymbolEntity (all newly accounted fields), ImportObservation, ImportResolution ---
    test_mod = next(m for m in snapshot.modules if m.file_path == "tests/test_calc.py")
    test_syms = list(syms_by_mod[test_mod.id])
    test_res = list(res_by_mod[test_mod.id])
    base_mod_in = serializer._build_module_render_inputs(
        snapshot,
        test_mod,
        symbols=test_syms,
        resolutions=test_res,
        reg=reg,
        entity_hashes=entity_hashes,
        edges_by_source=edges_by_source,
        edges_by_target=edges_by_target,
    )

    for mod_update in (
        {"file_path": "tests/other_test.py"},
        {"module_name": "tests.other_test"},
        {"language": "Python3"},
        {"is_test_file": False},
        {"size_bytes": test_mod.size_bytes + 1},
        {"line_count": (test_mod.line_count or 0) + 1},
        {"test_framework": "unittest"},
        {"docstring": "Added module docstring"},
        {"parse_error": "SyntaxError"},
        {"directory_id": "dir:other"},
        {"provenance": test_mod.provenance.model_copy(update={"extraction_method": "alt_ast"})},
    ):
        mut_mod = test_mod.model_copy(update=mod_update)
        assert (
            serializer._build_module_render_inputs(
                snapshot,
                mut_mod,
                symbols=test_syms,
                resolutions=test_res,
                reg=reg,
                entity_hashes=entity_hashes,
                edges_by_source=edges_by_source,
                edges_by_target=edges_by_target,
            ).render_input_hash
            != base_mod_in.render_input_hash
        )

    # Mutate every SymbolEntity field (including name, parameters, return_annotation, is_async, bases, decorators)
    target_sym = test_syms[0]
    sym_mutations = [
        {"kind": "method"},
        {"name": "renamed_sym"},
        {"qualified_name": "Renamed.sym"},
        {"start_line": target_sym.start_line + 1},
        {"end_line": (target_sym.end_line or target_sym.start_line) + 5},
        {"parent_symbol_id": test_syms[1].id},
        {"signature": "def changed() -> None"},
        {"parameters": [*target_sym.parameters, "extra_param"]},
        {"return_annotation": "str"},
        {"is_async": not bool(target_sym.is_async)},
        {"bases": [*target_sym.bases, "BaseCls"]},
        {"decorators": [*target_sym.decorators, "@custom_dec"]},
        {"roles": ["test_case"]},
        {"docstring": "Changed symbol docstring"},
        {"provenance": target_sym.provenance.model_copy(update={"start_line": 999})},
    ]
    for sym_update in sym_mutations:
        mut_sym = target_sym.model_copy(update=sym_update)
        mut_syms = [mut_sym, *test_syms[1:]]
        assert (
            serializer._build_module_render_inputs(
                snapshot,
                test_mod,
                symbols=mut_syms,
                resolutions=test_res,
                reg=reg,
                entity_hashes=entity_hashes,
                edges_by_source=edges_by_source,
                edges_by_target=edges_by_target,
            ).render_input_hash
            != base_mod_in.render_input_hash
        ), sym_update

    # Mutate entity_content_hashes for module, symbol, and import observation
    for eid in (test_mod.id, target_sym.id, test_mod.import_observations[0].id):
        assert (
            serializer._build_module_render_inputs(
                snapshot,
                test_mod,
                symbols=test_syms,
                resolutions=test_res,
                reg=reg,
                entity_hashes={**entity_hashes, eid: "3" * 64},
                edges_by_source=edges_by_source,
                edges_by_target=edges_by_target,
            ).render_input_hash
            != base_mod_in.render_input_hash
        )

    # Mutate ImportObservation (module, bindings, is_from_import, level, line_number, provenance) and ImportResolution
    base_obs = test_mod.import_observations[0]
    for obs_update in (
        {"module": "other_pkg"},
        {
            "bindings": [
                ImportBinding(binding_ordinal=0, imported_name="other_name", local_alias="alias_x")
            ]
        },
        {"is_from_import": not base_obs.is_from_import},
        {"level": base_obs.level + 1},
        {"line_number": base_obs.line_number + 3},
        {"provenance": base_obs.provenance.model_copy(update={"start_line": 777})},
    ):
        mut_obs = base_obs.model_copy(update=obs_update)
        mut_mod_obs = test_mod.model_copy(
            update={"import_observations": [mut_obs, *test_mod.import_observations[1:]]}
        )
        assert (
            serializer._build_module_render_inputs(
                snapshot,
                mut_mod_obs,
                symbols=test_syms,
                resolutions=test_res,
                reg=reg,
                entity_hashes=entity_hashes,
                edges_by_source=edges_by_source,
                edges_by_target=edges_by_target,
            ).render_input_hash
            != base_mod_in.render_input_hash
        ), obs_update

    # --- Complete ImportResolution sensitivity (_resolution_projection, schema invariants, & target refs) ---
    calc_mod = next(m for m in snapshot.modules if m.file_path == "app/calc.py")
    calc_syms = list(syms_by_mod[calc_mod.id])
    calc_res = list(res_by_mod[calc_mod.id])
    base_calc_in = serializer._build_module_render_inputs(
        snapshot,
        calc_mod,
        symbols=calc_syms,
        resolutions=calc_res,
        reg=reg,
        entity_hashes=entity_hashes,
        edges_by_source=edges_by_source,
        edges_by_target=edges_by_target,
    )

    res_sym = next(r for r in test_res if r.resolved_symbol_id is not None)
    res_mod_imp = next(
        r for r in test_res if r.target_kind == "internal_module" and r.resolved_symbol_id is None
    )
    res_unres = next(r for r in test_res if r.target_kind == "unresolved")
    res_stdlib = next(r for r in calc_res if r.target_kind == "stdlib")
    res_ext = next(r for r in calc_res if r.target_kind == "external_dependency")
    res_ambig = next(r for r in calc_res if r.target_kind == "ambiguous")

    # Helper to replace one ImportResolution inside test_res or calc_res while keeping module consistent
    def _replace_res(
        res_list: List[ImportResolution], orig_res: ImportResolution, new_res: ImportResolution
    ) -> List[ImportResolution]:
        out = list(res_list)
        out[out.index(orig_res)] = new_res
        return out

    # 1) resolution_id (must also exist in reg.entity_registry for anchor lookup)
    custom_res_id = f"{res_sym.resolution_id}:alt"
    res_id_mut = res_sym.model_copy(update={"resolution_id": custom_res_id})
    reg_with_alt_res_id = okf_mod._RegistryState(
        entity_registry={
            **reg.entity_registry,
            custom_res_id: reg.entity_registry[res_sym.resolution_id],
        },
        file_inventory_anchors=reg.file_inventory_anchors,
        anchors_by_doc=reg.anchors_by_doc,
        mod_doc_by_id=reg.mod_doc_by_id,
        cfg_doc_by_id=reg.cfg_doc_by_id,
        dep_doc_by_id=reg.dep_doc_by_id,
        obs_owner_mod_id=reg.obs_owner_mod_id,
        obs_by_id=reg.obs_by_id,
    )
    assert (
        serializer._build_module_render_inputs(
            snapshot,
            test_mod,
            symbols=test_syms,
            resolutions=_replace_res(test_res, res_sym, res_id_mut),
            reg=reg_with_alt_res_id,
            entity_hashes=entity_hashes,
            edges_by_source=edges_by_source,
            edges_by_target=edges_by_target,
        ).render_input_hash
        != base_mod_in.render_input_hash
    )

    # 2) observation_id, binding_ordinal, imported_name, local_name, local_alias,
    #    resolved_module_name, resolved_symbol_id, target_id, & provenance fields on test_mod
    alt_sym_in_calc = next(s for s in calc_syms if s.id != res_sym.resolved_symbol_id)
    alt_sym_conf = "low" if res_sym.provenance.confidence != "low" else "medium"
    test_res_scalar_mutations: List[Tuple[ImportResolution, Dict[str, Any]]] = [
        (res_sym, {"observation_id": test_mod.import_observations[-1].id}),
        (res_sym, {"binding_ordinal": res_sym.binding_ordinal + 1}),
        (res_sym, {"imported_name": "CalculatorAlt"}),
        (res_sym, {"local_name": "local_calc_alt"}),
        (res_sym, {"local_alias": "CalcAliasAlt"}),
        (res_sym, {"resolved_symbol_id": alt_sym_in_calc.id}),
        (res_sym, {"resolved_symbol_id": None}),
        (res_sym, {"resolved_module_name": "app.other"}),
        (res_mod_imp, {"target_id": calc_mod.id}),
        (
            res_unres,
            {
                "unresolved_reason": (
                    "relative_out_of_bounds"
                    if res_unres.unresolved_reason != "relative_out_of_bounds"
                    else "dynamic_or_empty"
                )
            },
        ),
        (res_sym, {"provenance": res_sym.provenance.model_copy(update={"rule": "alt_res_rule"})}),
        (res_sym, {"provenance": res_sym.provenance.model_copy(update={"confidence": alt_sym_conf})}),
        (
            res_sym,
            {
                "provenance": res_sym.provenance.model_copy(
                    update={
                        "supporting_fact_ids": [
                            *res_sym.provenance.supporting_fact_ids,
                            test_mod.id,
                        ]
                    }
                )
            },
        ),
    ]
    for target_res, upd in test_res_scalar_mutations:
        mutated = ImportResolution.model_validate({**target_res.model_dump(), **upd})
        assert (
            serializer._build_module_render_inputs(
                snapshot,
                test_mod,
                symbols=test_syms,
                resolutions=_replace_res(test_res, target_res, mutated),
                reg=reg,
                entity_hashes=entity_hashes,
                edges_by_source=edges_by_source,
                edges_by_target=edges_by_target,
            ).render_input_hash
            != base_mod_in.render_input_hash
        ), (target_res.resolution_id, upd)

    # 3) Coupled target_kind transitions + candidate_target_ids + external target_id on calc_mod
    alt_dep = next(d for d in snapshot.dependencies if d.id != res_ext.target_id)
    assert len(res_ambig.candidate_target_ids) >= 2
    calc_res_mutations: List[Tuple[ImportResolution, Dict[str, Any]]] = [
        # target_kind: stdlib -> unresolved (requires unresolved_reason)
        (
            res_stdlib,
            {
                "target_kind": "unresolved",
                "unresolved_reason": "not_in_repo_or_manifests",
            },
        ),
        # target_kind: external_dependency -> ambiguous (requires clearing target_id & setting candidates+reason)
        (
            res_ext,
            {
                "target_kind": "ambiguous",
                "target_id": None,
                "candidate_target_ids": [res_ext.target_id, alt_dep.id],
                "unresolved_reason": "ambiguous_distribution_match",
            },
        ),
        # target_id on external_dependency
        (res_ext, {"target_id": alt_dep.id}),
        # candidate_target_ids reorder and subset on ambiguous resolution
        (res_ambig, {"candidate_target_ids": list(reversed(res_ambig.candidate_target_ids))}),
        (res_ambig, {"candidate_target_ids": [res_ambig.candidate_target_ids[0]]}),
        # resolved_module_name on stdlib resolution
        (res_stdlib, {"resolved_module_name": "sys"}),
    ]
    for target_res, upd in calc_res_mutations:
        mutated = ImportResolution.model_validate({**target_res.model_dump(), **upd})
        assert (
            serializer._build_module_render_inputs(
                snapshot,
                calc_mod,
                symbols=calc_syms,
                resolutions=_replace_res(calc_res, target_res, mutated),
                reg=reg,
                entity_hashes=entity_hashes,
                edges_by_source=edges_by_source,
                edges_by_target=edges_by_target,
            ).render_input_hash
            != base_calc_in.render_input_hash
        ), (target_res.resolution_id, upd)

    # Coupled test_mod target_kind transition: internal_module -> stdlib
    res_sym_to_stdlib = ImportResolution.model_validate(
        {
            **res_sym.model_dump(),
            "target_kind": "stdlib",
            "target_id": None,
            "resolved_symbol_id": None,
        }
    )
    assert (
        serializer._build_module_render_inputs(
            snapshot,
            test_mod,
            symbols=test_syms,
            resolutions=_replace_res(test_res, res_sym, res_sym_to_stdlib),
            reg=reg,
            entity_hashes=entity_hashes,
            edges_by_source=edges_by_source,
            edges_by_target=edges_by_target,
        ).render_input_hash
        != base_mod_in.render_input_hash
    )

    # 4) Document and verify ImportResolution schema invariants preventing independent field changes
    invalid_resolution_cases = [
        # target_kind='stdlib' cannot keep non-None target_id / resolved_symbol_id
        {**res_sym.model_dump(), "target_kind": "stdlib"},
        # target_kind='internal_module' cannot have target_id=None
        {**res_sym.model_dump(), "target_id": None, "resolved_symbol_id": None},
        # target_kind='external_dependency' cannot set resolved_symbol_id
        {**res_ext.model_dump(), "resolved_symbol_id": res_sym.resolved_symbol_id},
        # non-'ambiguous' cannot have candidate_target_ids
        {**res_sym.model_dump(), "candidate_target_ids": [calc_mod.id]},
        # 'ambiguous' cannot drop candidate_target_ids or change unresolved_reason
        {**res_ambig.model_dump(), "candidate_target_ids": []},
        {**res_ambig.model_dump(), "unresolved_reason": "not_in_repo_or_manifests"},
        # 'unresolved' requires unresolved_reason != 'ambiguous_distribution_match'
        {**res_unres.model_dump(), "unresolved_reason": None},
        {**res_unres.model_dump(), "unresolved_reason": "ambiguous_distribution_match"},
    ]
    for bad_payload in invalid_resolution_cases:
        with pytest.raises(ValidationError):
            ImportResolution.model_validate(bad_payload)

    # 5) Shifting ImportResolution own anchor, resolved target doc_path/anchor, or candidate refs
    for shift_entity_id, new_target in (
        (
            res_sym.resolution_id,
            okf_mod.EntityTarget(doc_path=reg.mod_doc_by_id[test_mod.id], anchor="#res-shifted"),
        ),
        (
            res_sym.resolved_symbol_id,
            okf_mod.EntityTarget(
                doc_path="modules/app_calc_py__shifted-sym.md",
                anchor=reg.entity_registry[res_sym.resolved_symbol_id].anchor,
            ),
        ),
        (
            res_sym.resolved_symbol_id,
            okf_mod.EntityTarget(
                doc_path=reg.entity_registry[res_sym.resolved_symbol_id].doc_path,
                anchor="#sym-shifted-anchor",
            ),
        ),
        (
            res_mod_imp.target_id,
            okf_mod.EntityTarget(doc_path="modules/app_other_py__shifted.md", anchor=None),
        ),
        (
            res_mod_imp.target_id,
            okf_mod.EntityTarget(
                doc_path=reg.entity_registry[res_mod_imp.target_id].doc_path,
                anchor="#mod-shifted-anchor",
            ),
        ),
    ):
        assert shift_entity_id is not None
        shifted_res_reg = okf_mod._RegistryState(
            entity_registry={**reg.entity_registry, shift_entity_id: new_target},
            file_inventory_anchors=reg.file_inventory_anchors,
            anchors_by_doc=reg.anchors_by_doc,
            mod_doc_by_id=reg.mod_doc_by_id,
            cfg_doc_by_id=reg.cfg_doc_by_id,
            dep_doc_by_id=reg.dep_doc_by_id,
            obs_owner_mod_id=reg.obs_owner_mod_id,
            obs_by_id=reg.obs_by_id,
        )
        assert (
            serializer._build_module_render_inputs(
                snapshot,
                test_mod,
                symbols=test_syms,
                resolutions=test_res,
                reg=shifted_res_reg,
                entity_hashes=entity_hashes,
                edges_by_source=edges_by_source,
                edges_by_target=edges_by_target,
            ).render_input_hash
            != base_mod_in.render_input_hash
        )

    cand_id = res_ambig.candidate_target_ids[0]
    for cand_target in (
        okf_mod.EntityTarget(doc_path="dependencies/shifted_cand.md", anchor=None),
        okf_mod.EntityTarget(
            doc_path=reg.entity_registry[cand_id].doc_path, anchor="#cand-shifted"
        ),
    ):
        shifted_cand_reg = okf_mod._RegistryState(
            entity_registry={**reg.entity_registry, cand_id: cand_target},
            file_inventory_anchors=reg.file_inventory_anchors,
            anchors_by_doc=reg.anchors_by_doc,
            mod_doc_by_id=reg.mod_doc_by_id,
            cfg_doc_by_id=reg.cfg_doc_by_id,
            dep_doc_by_id=reg.dep_doc_by_id,
            obs_owner_mod_id=reg.obs_owner_mod_id,
            obs_by_id=reg.obs_by_id,
        )
        assert (
            serializer._build_module_render_inputs(
                snapshot,
                calc_mod,
                symbols=calc_syms,
                resolutions=calc_res,
                reg=shifted_cand_reg,
                entity_hashes=entity_hashes,
                edges_by_source=edges_by_source,
                edges_by_target=edges_by_target,
            ).render_input_hash
            != base_calc_in.render_input_hash
        )

    # --- 5. Relationship metadata, TESTS evidence records, supporting_fact_ids, provenance, & target-ref shifts ---
    mut_edges_by_source = {k: list(v) for k, v in edges_by_source.items()}
    first_imp_edge = next(
        e for e in mut_edges_by_source[test_mod.id] if e.relation_type == "IMPORTS"
    )
    idx = mut_edges_by_source[test_mod.id].index(first_imp_edge)
    for imp_edge_update in (
        {"metadata": {**first_imp_edge.metadata, "line_number": first_imp_edge.metadata["line_number"] + 1}},
        {
            "provenance": first_imp_edge.provenance.model_copy(
                update={
                    "confidence": "medium",
                }
            )
        },
        {
            "provenance": first_imp_edge.provenance.model_copy(
                update={
                    "supporting_fact_ids": [
                        *first_imp_edge.provenance.supporting_fact_ids,
                        test_mod.import_observations[0].id,
                    ]
                }
            )
        },
    ):
        edge_copy = first_imp_edge.model_copy(update=imp_edge_update)
        mut_edges_by_source[test_mod.id][idx] = edge_copy
        assert (
            serializer._build_module_render_inputs(
                snapshot,
                test_mod,
                symbols=test_syms,
                resolutions=test_res,
                reg=reg,
                entity_hashes=entity_hashes,
                edges_by_source=mut_edges_by_source,
                edges_by_target=edges_by_target,
            ).render_input_hash
            != base_mod_in.render_input_hash
        ), imp_edge_update
    mut_edges_by_source[test_mod.id][idx] = first_imp_edge

    # TESTS edge metadata (TestEvidenceRecord fields) & supporting_fact_ids
    test_case_sym = next(s for s in test_syms if "test_case" in s.roles)
    first_tests_edge = next(
        e for e in mut_edges_by_source[test_case_sym.id] if e.relation_type == "TESTS"
    )
    t_idx = mut_edges_by_source[test_case_sym.id].index(first_tests_edge)
    orig_ev = first_tests_edge.metadata["evidence_records"][0]
    alt_obs_id = test_mod.import_observations[0].id
    for ev_update in (
        {"evidence_type": "call_and_import"},
        {"import_observation_id": alt_obs_id},
        {"rule": "custom_test_rule"},
        {"confidence": "medium"},
        {"supporting_fact_ids": [orig_ev.supporting_fact_ids[0]]},
    ):
        mut_ev = orig_ev.model_copy(update=ev_update)
        mut_tests_edge = first_tests_edge.model_copy(
            update={"metadata": {**first_tests_edge.metadata, "evidence_records": [mut_ev]}}
        )
        mut_edges_by_source[test_case_sym.id][t_idx] = mut_tests_edge
        assert (
            serializer._build_module_render_inputs(
                snapshot,
                test_mod,
                symbols=test_syms,
                resolutions=test_res,
                reg=reg,
                entity_hashes=entity_hashes,
                edges_by_source=mut_edges_by_source,
                edges_by_target=edges_by_target,
            ).render_input_hash
            != base_mod_in.render_input_hash
        ), ev_update
    mut_edges_by_source[test_case_sym.id][t_idx] = first_tests_edge

    # CONTAINS & DECLARES edge metadata on repository and configuration docs
    repo_contains_edge = next(
        e for e in mut_edges_by_source[snapshot.repository.id] if e.relation_type == "CONTAINS"
    )
    rc_idx = mut_edges_by_source[snapshot.repository.id].index(repo_contains_edge)
    mut_edges_by_source[snapshot.repository.id][rc_idx] = repo_contains_edge.model_copy(
        update={"metadata": {"path": "alt/path"}}
    )
    assert (
        serializer._build_repository_render_inputs(
            snapshot,
            reg=reg,
            entity_hashes=entity_hashes,
            edges_by_source=mut_edges_by_source,
        ).render_input_hash
        != base_repo_in.render_input_hash
    )
    mut_edges_by_source[snapshot.repository.id][rc_idx] = repo_contains_edge

    cfg_decl_edge = next(
        e for e in mut_edges_by_source[cfg.id] if e.relation_type == "DECLARES"
    )
    cd_idx = mut_edges_by_source[cfg.id].index(cfg_decl_edge)
    mut_edges_by_source[cfg.id][cd_idx] = cfg_decl_edge.model_copy(
        update={"metadata": {"declarations": [{"group": "dev", "specifier": ">=2.0"}]}}
    )
    assert (
        serializer._build_configuration_render_inputs(
            snapshot,
            cfg,
            reg=reg,
            entity_hashes=entity_hashes,
            edges_by_source=mut_edges_by_source,
            edges_by_target=edges_by_target,
        ).render_input_hash
        != base_cfg_in.render_input_hash
    )
    mut_edges_by_source[cfg.id][cd_idx] = cfg_decl_edge

    # USES_FRAMEWORK supporting_fact_ids on repository.md
    fw_edge = next(
        e for e in mut_edges_by_source[snapshot.repository.id] if e.relation_type == "USES_FRAMEWORK"
    )
    fw_idx = mut_edges_by_source[snapshot.repository.id].index(fw_edge)
    mut_edges_by_source[snapshot.repository.id][fw_idx] = fw_edge.model_copy(
        update={
            "provenance": fw_edge.provenance.model_copy(
                update={
                    "supporting_fact_ids": [
                        *fw_edge.provenance.supporting_fact_ids,
                        snapshot.dependencies[0].id,
                    ]
                }
            )
        }
    )
    assert (
        serializer._build_repository_render_inputs(
            snapshot,
            reg=reg,
            entity_hashes=entity_hashes,
            edges_by_source=mut_edges_by_source,
        ).render_input_hash
        != base_repo_in.render_input_hash
    )
    mut_edges_by_source[snapshot.repository.id][fw_idx] = fw_edge

    # Shifting target doc_path in entity_registry (without changing edge IDs or entity fields) changes hash
    shifted_reg = okf_mod._RegistryState(
        entity_registry={
            **reg.entity_registry,
            calc_mod.id: okf_mod.EntityTarget(
                doc_path="modules/app_calc_py__shifted-dup2.md", anchor=None
            ),
        },
        file_inventory_anchors=reg.file_inventory_anchors,
        anchors_by_doc=reg.anchors_by_doc,
        mod_doc_by_id=reg.mod_doc_by_id,
        cfg_doc_by_id=reg.cfg_doc_by_id,
        dep_doc_by_id=reg.dep_doc_by_id,
        obs_owner_mod_id=reg.obs_owner_mod_id,
        obs_by_id=reg.obs_by_id,
    )
    assert (
        serializer._build_module_render_inputs(
            snapshot,
            test_mod,
            symbols=test_syms,
            resolutions=test_res,
            reg=shifted_reg,
            entity_hashes=entity_hashes,
            edges_by_source=edges_by_source,
            edges_by_target=edges_by_target,
        ).render_input_hash
        != base_mod_in.render_input_hash
    )


def test_render_input_ordering_and_determinism(tmp_path: Path):
    repo = tmp_path / "order_repo"
    _create_full_okf_demo_repo(repo)
    snapshot = KnowledgeGraphBuilder().build(repo)
    serializer = OKFSerializer()

    baseline = serializer.render(snapshot, validate=True)
    baseline_hashes = {rec.doc_path: rec.render_input_hash for rec in baseline.documents}

    # 1. Reordering semantically unordered snapshot collections must not alter hashes or rendered bytes
    reordered_snap = snapshot.model_copy(
        update={
            "directories": list(reversed(snapshot.directories)),
            "configurations": list(reversed(snapshot.configurations)),
            "dependencies": list(reversed(snapshot.dependencies)),
            "frameworks": list(reversed(snapshot.frameworks)),
            "modules": list(reversed(snapshot.modules)),
            "file_inventory": list(reversed(snapshot.file_inventory)),
            "file_fingerprints": list(reversed(snapshot.file_fingerprints)),
            "import_resolutions": list(reversed(snapshot.import_resolutions)),
            "edges": list(reversed(snapshot.edges)),
        }
    )
    # render(validate=False) because validate_repository_snapshot enforces canonical list ordering
    reordered_res = serializer.render(reordered_snap, validate=False)
    reordered_hashes = {rec.doc_path: rec.render_input_hash for rec in reordered_res.documents}
    assert reordered_hashes == baseline_hashes
    assert reordered_res.rendered_files == baseline.rendered_files

    # 2. Semantically significant ordering MUST be preserved and alter render_input_hash
    reg, entity_hashes, edges_by_source, edges_by_target, syms_by_mod, res_by_mod = (
        _prepare_render_context(snapshot)
    )
    test_mod = next(m for m in snapshot.modules if m.file_path == "tests/test_calc.py")
    test_syms = list(syms_by_mod[test_mod.id])
    test_res = list(res_by_mod[test_mod.id])
    base_mod_in = serializer._build_module_render_inputs(
        snapshot,
        test_mod,
        symbols=test_syms,
        resolutions=test_res,
        reg=reg,
        entity_hashes=entity_hashes,
        edges_by_source=edges_by_source,
        edges_by_target=edges_by_target,
    )

    # Swapping symbol order (AST DFS order) changes render_input_hash
    swapped_syms = list(reversed(test_syms))
    assert (
        serializer._build_module_render_inputs(
            snapshot,
            test_mod,
            symbols=swapped_syms,
            resolutions=test_res,
            reg=reg,
            entity_hashes=entity_hashes,
            edges_by_source=edges_by_source,
            edges_by_target=edges_by_target,
        ).render_input_hash
        != base_mod_in.render_input_hash
    )

    # Swapping import observation statement order changes render_input_hash
    swapped_obs_mod = test_mod.model_copy(
        update={"import_observations": list(reversed(test_mod.import_observations))}
    )
    assert (
        serializer._build_module_render_inputs(
            snapshot,
            swapped_obs_mod,
            symbols=test_syms,
            resolutions=test_res,
            reg=reg,
            entity_hashes=entity_hashes,
            edges_by_source=edges_by_source,
            edges_by_target=edges_by_target,
        ).render_input_hash
        != base_mod_in.render_input_hash
    )

    # Reordering multi-binding ImportObservation bindings changes render_input_hash
    multi_obs_idx = next(
        i for i, obs in enumerate(test_mod.import_observations) if len(obs.bindings) >= 2
    )
    multi_obs = test_mod.import_observations[multi_obs_idx]
    swapped_bindings = [
        multi_obs.bindings[1].model_copy(update={"binding_ordinal": 0}),
        multi_obs.bindings[0].model_copy(update={"binding_ordinal": 1}),
        *multi_obs.bindings[2:],
    ]
    reordered_obs = multi_obs.model_copy(update={"bindings": swapped_bindings})
    new_obs_list = list(test_mod.import_observations)
    new_obs_list[multi_obs_idx] = reordered_obs
    reordered_bindings_mod = test_mod.model_copy(update={"import_observations": new_obs_list})
    assert (
        serializer._build_module_render_inputs(
            snapshot,
            reordered_bindings_mod,
            symbols=test_syms,
            resolutions=test_res,
            reg=reg,
            entity_hashes=entity_hashes,
            edges_by_source=edges_by_source,
            edges_by_target=edges_by_target,
        ).render_input_hash
        != base_mod_in.render_input_hash
    )

    # Reordering SymbolEntity.parameters / decorators / bases / roles changes render_input_hash
    sample_sym = test_syms[0]
    sym_ordered_base = sample_sym.model_copy(
        update={
            "parameters": ["a", "b"],
            "bases": ["B1", "B2"],
            "decorators": ["d1", "d2"],
        }
    )
    in_ordered_base = serializer._build_module_render_inputs(
        snapshot,
        test_mod,
        symbols=[sym_ordered_base, *test_syms[1:]],
        resolutions=test_res,
        reg=reg,
        entity_hashes=entity_hashes,
        edges_by_source=edges_by_source,
        edges_by_target=edges_by_target,
    )
    for ordered_field in (
        {"parameters": ["b", "a"]},
        {"bases": ["B2", "B1"]},
        {"decorators": ["d2", "d1"]},
    ):
        mut_ordered_sym = sym_ordered_base.model_copy(update=ordered_field)
        assert (
            serializer._build_module_render_inputs(
                snapshot,
                test_mod,
                symbols=[mut_ordered_sym, *test_syms[1:]],
                resolutions=test_res,
                reg=reg,
                entity_hashes=entity_hashes,
                edges_by_source=edges_by_source,
                edges_by_target=edges_by_target,
            ).render_input_hash
            != in_ordered_base.render_input_hash
        )


def test_m2d2_git_baseline_exact_output_parity(tmp_path: Path):
    """Verify byte-for-byte parity with the M2D.2 serializer commit.

    Portability note:
    - Requires the M2D.2 baseline commit object (``b68eaab9e97e1a74c9664e645ce86c61bacda632``)
      to be present in the local Git object database for ``git show``.
    - Shallow CI checkouts (e.g., ``actions/checkout`` default ``fetch-depth: 1``) do not
      include historical commits; configure CI with ``fetch-depth: 0`` (or explicitly run
      ``git fetch --unshallow`` / ``git fetch origin b68eaab9e97e1a74c9664e645ce86c61bacda632``)
      so this parity assertion remains active rather than skipped.
    """
    baseline_commit = "b68eaab9e97e1a74c9664e645ce86c61bacda632"
    repo_root = Path(__file__).resolve().parents[2]
    try:
        m2d2_source = subprocess.check_output(
            ["git", "show", f"{baseline_commit}:app/knowledge/okf_serializer.py"],
            cwd=repo_root,
            text=True,
            stderr=subprocess.PIPE,
        )
    except subprocess.CalledProcessError as exc:
        pytest.fail(
            f"Unable to read M2D.2 baseline commit {baseline_commit} via 'git show' "
            f"(exit code {exc.returncode}: {exc.stderr.strip()}). "
            "This parity test requires commit b68eaab9e97e1a74c9664e645ce86c61bacda632 in the "
            "local Git object database; configure shallow CI checkouts with fetch-depth: 0 "
            "or run 'git fetch origin b68eaab9e97e1a74c9664e645ce86c61bacda632'."
        )
    baseline_module_path = tmp_path / "m2d2_baseline_okf_serializer.py"
    baseline_module_path.write_text(m2d2_source, encoding="utf-8")

    spec = importlib.util.spec_from_file_location(
        "m2d2_baseline_okf_serializer", baseline_module_path
    )
    assert spec is not None and spec.loader is not None
    baseline_mod = importlib.util.module_from_spec(spec)
    sys.modules["m2d2_baseline_okf_serializer"] = baseline_mod
    try:
        spec.loader.exec_module(baseline_mod)

        repo = tmp_path / "parity_repo"
        _create_full_okf_demo_repo(repo)
        snapshot = KnowledgeGraphBuilder().build(repo)

        baseline_res = baseline_mod.OKFSerializer().render(snapshot)
        current_res = OKFSerializer().render(snapshot)

        baseline_md_paths = {
            p for p in baseline_res.rendered_files if p != "okf_manifest.json"
        }
        current_md_paths = {
            p for p in current_res.rendered_files if p != "okf_manifest.json"
        }
        assert current_md_paths == baseline_md_paths
        assert len(current_md_paths) >= 10

        # Every Markdown document (frontmatter + body) must be byte-for-byte identical
        for doc_path in sorted(current_md_paths):
            assert current_res.rendered_files[doc_path] == baseline_res.rendered_files[doc_path], (
                f"Byte mismatch vs M2D.2 baseline for '{doc_path}'"
            )

        # Entity registry must match identically
        baseline_manifest = json.loads(baseline_res.rendered_files["okf_manifest.json"])
        current_manifest = json.loads(current_res.rendered_files["okf_manifest.json"])
        assert current_manifest["entity_registry"] == baseline_manifest["entity_registry"]

        # Manifest documents must match identically once additive render_input_hash is excluded
        assert len(current_manifest["documents"]) == len(baseline_manifest["documents"])
        for doc_entry in current_manifest["documents"]:
            assert isinstance(doc_entry.get("render_input_hash"), str)
            assert len(doc_entry["render_input_hash"]) == 64
            doc_entry.pop("render_input_hash")
        assert current_manifest == baseline_manifest

        # Full disk export via serialize() also matches M2D.2 baseline byte-for-byte on all Markdown files
        old_out = tmp_path / "m2d2_out"
        new_out = tmp_path / "m2e_phase1_out"
        baseline_mod.OKFSerializer().serialize(snapshot, old_out)
        OKFSerializer().serialize(snapshot, new_out)
        for doc_path in sorted(current_md_paths):
            assert (new_out / doc_path).read_bytes() == (old_out / doc_path).read_bytes()
    finally:
        sys.modules.pop("m2d2_baseline_okf_serializer", None)


def test_phase2_manifest_path_security_rejects_malformed_and_never_touches_disk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    repo = tmp_path / "sec_repo"
    _create_full_okf_demo_repo(repo)
    snapshot = KnowledgeGraphBuilder().build(repo)

    for valid_path in (
        "repository.md",
        "configurations/pyproject_toml__1234.md",
        "dependencies/python_fastapi__1234.md",
        "modules/app_calc_py__1234.md",
        "tests/tests_test_calc_py__1234.md",
    ):
        assert okf_mod._validate_previous_manifest_doc_path(valid_path).as_posix() == valid_path

    invalid_paths: Tuple[Any, ...] = (
        "",
        None,
        123,
        "../outside.md",
        "modules/../secret.md",
        "/etc/passwd",
        "/repository.md",
        "modules/a.md/",
        "modules\\a.md",
        "modules//a.md",
        "modules/./a.md",
        "modules\x00/a.md",
        "extra/doc.md",
        "modules/sub/nested.md",
        "okf_manifest.json",
        "modules/.hidden.md",
        "modules/.md",
        "configurations/file.txt",
        "modules",
    )
    for bad_path in invalid_paths:
        with pytest.raises(OKFSerializationError):
            okf_mod._validate_previous_manifest_doc_path(bad_path)

    # Create a valid export on disk, then plant an unvalidated malicious path in manifest
    # (first in documents[], then in entity_registry) and spy on filesystem reads/opens/lstats.
    outside_secret = tmp_path / "secret.md"
    outside_secret.write_text("TOP SECRET\n", encoding="utf-8")

    out_dir = tmp_path / "okf_sec"
    OKFSerializer().serialize(snapshot, out_dir)
    manifest_file = out_dir / "okf_manifest.json"
    orig_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))

    for malicious_target in ("../secret.md", "/etc/passwd", "modules/sub/nested.md", "modules\\x.md"):
        for corrupt_kind in ("documents", "entity_registry"):
            m_copy = json.loads(json.dumps(orig_manifest))
            if corrupt_kind == "documents":
                m_copy["documents"][0]["doc_path"] = malicious_target
            else:
                first_eid = next(iter(m_copy["entity_registry"]))
                m_copy["entity_registry"][first_eid]["doc_path"] = malicious_target
            manifest_file.write_text(json.dumps(m_copy, indent=2) + "\n", encoding="utf-8")

            touched_paths: List[str] = []
            orig_read_bytes = Path.read_bytes
            orig_lstat = os.lstat

            def spy_read_bytes(self: Path) -> bytes:
                touched_paths.append(f"read_bytes:{self}")
                return orig_read_bytes(self)

            def spy_lstat(path_arg: Any, *args: Any, **kwargs: Any) -> os.stat_result:
                touched_paths.append(f"lstat:{path_arg}")
                return orig_lstat(path_arg, *args, **kwargs)

            monkeypatch.setattr(Path, "read_bytes", spy_read_bytes)
            monkeypatch.setattr(os, "lstat", spy_lstat)

            ver = okf_mod._verify_existing_export_for_incremental(out_dir, snapshot, validate=True)

            monkeypatch.undo()

            assert ver.trusted is False
            assert ver.compatible is False
            assert ver.is_noop is False
            assert ver.previous_snapshot_id is None
            assert ver.fallback_reason == "unsafe_or_corrupt_existing_tree"
            # Only okf_manifest.json was ever read; no document path was read or lstat-probed
            assert touched_paths == [
                f"lstat:{out_dir}",
                f"lstat:{manifest_file}",
                f"read_bytes:{manifest_file}",
            ]


def test_phase2_verify_safe_existing_path_and_tree_reject_symlinks_and_non_regular(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    repo = tmp_path / "symlink_repo"
    _create_full_okf_demo_repo(repo)
    snapshot = KnowledgeGraphBuilder().build(repo)
    out_dir = tmp_path / "okf_sym"
    OKFSerializer().serialize(snapshot, out_dir)

    external_dir = tmp_path / "external_dir"
    external_dir.mkdir()
    external_secret = external_dir / "external.md"
    external_secret.write_text("# External\n", encoding="utf-8")

    # 1. Symlinked Markdown file inside modules/
    mod_files = sorted((out_dir / "modules").glob("*.md"))
    assert mod_files
    victim_md = mod_files[0]
    victim_rel = victim_md.relative_to(out_dir).as_posix()
    saved_md_bytes = victim_md.read_bytes()
    victim_md.unlink()
    victim_md.symlink_to(external_secret)

    with pytest.raises(OKFSerializationError, match="symlink"):
        okf_mod._verify_safe_existing_path(out_dir, victim_rel)

    read_targets: List[Path] = []
    orig_read_bytes = Path.read_bytes

    def spy_read(self: Path) -> bytes:
        read_targets.append(self)
        return orig_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", spy_read)
    ver_sym_file = okf_mod._verify_existing_export_for_incremental(out_dir, snapshot)
    monkeypatch.undo()
    assert ver_sym_file.trusted is False
    assert ver_sym_file.previous_snapshot_id is None
    assert ver_sym_file.fallback_reason == "unsafe_or_corrupt_existing_tree"
    assert read_targets == [out_dir / "okf_manifest.json"]

    # Restore file and test symlinked parent directory (modules -> external_dir)
    victim_md.unlink()
    victim_md.write_bytes(saved_md_bytes)
    shutil.copytree(out_dir / "modules", external_dir / "modules_copy")
    shutil.rmtree(out_dir / "modules")
    (out_dir / "modules").symlink_to(external_dir / "modules_copy", target_is_directory=True)

    with pytest.raises(OKFSerializationError, match="symlink"):
        okf_mod._verify_safe_existing_path(out_dir, victim_rel)

    ver_sym_dir = okf_mod._verify_existing_export_for_incremental(out_dir, snapshot)
    assert ver_sym_dir.trusted is False
    assert ver_sym_dir.previous_snapshot_id is None
    assert ver_sym_dir.fallback_reason == "unsafe_or_corrupt_existing_tree"

    # Restore directory and test unexpected subdirectory + non-regular leaf + symlinked manifest
    (out_dir / "modules").unlink()
    shutil.copytree(external_dir / "modules_copy", out_dir / "modules")
    (out_dir / "modules" / "nested_sub").mkdir()
    ver_nested = okf_mod._verify_existing_export_for_incremental(out_dir, snapshot)
    assert ver_nested.trusted is False
    assert ver_nested.previous_snapshot_id is None
    assert ver_nested.fallback_reason == "unsafe_or_corrupt_existing_tree"
    (out_dir / "modules" / "nested_sub").rmdir()

    # Replace leaf .md with a directory (non-regular leaf)
    victim_md.unlink()
    victim_md.mkdir()
    with pytest.raises(OKFSerializationError, match="non-regular"):
        okf_mod._verify_safe_existing_path(out_dir, victim_rel)
    victim_md.rmdir()
    victim_md.write_bytes(saved_md_bytes)

    # Symlinked okf_manifest.json
    manifest_copy = external_dir / "okf_manifest.json"
    manifest_copy.write_bytes((out_dir / "okf_manifest.json").read_bytes())
    (out_dir / "okf_manifest.json").unlink()
    (out_dir / "okf_manifest.json").symlink_to(manifest_copy)
    monkeypatch.setattr(Path, "read_bytes", spy_read)
    read_targets.clear()
    ver_sym_manifest = okf_mod._verify_existing_export_for_incremental(out_dir, snapshot)
    monkeypatch.undo()
    assert ver_sym_manifest.trusted is False
    assert ver_sym_manifest.previous_snapshot_id is None
    assert ver_sym_manifest.fallback_reason == "unsafe_or_corrupt_existing_tree"
    assert read_targets == []


def test_phase2_verify_existing_export_manifest_integrity_fallback_and_noop(tmp_path: Path):
    repo = tmp_path / "verify_repo"
    _create_full_okf_demo_repo(repo)
    snapshot = KnowledgeGraphBuilder().build(repo)
    serializer = OKFSerializer()

    # 1. Missing output directory
    missing_dir = tmp_path / "does_not_exist"
    ver = okf_mod._verify_existing_export_for_incremental(missing_dir, snapshot)
    assert ver.trusted is False and ver.previous_snapshot_id is None
    assert ver.fallback_reason == "missing_existing_export"

    # 2. Valid matching export -> trusted, compatible, no-op
    out_dir = tmp_path / "okf_valid"
    serializer.serialize(snapshot, out_dir)
    manifest_path = out_dir / "okf_manifest.json"
    orig_manifest_text = manifest_path.read_text(encoding="utf-8")
    orig_manifest = json.loads(orig_manifest_text)

    ver_ok = okf_mod._verify_existing_export_for_incremental(out_dir, snapshot, validate=True)
    assert ver_ok.trusted is True
    assert ver_ok.compatible is True
    assert ver_ok.is_noop is True
    assert ver_ok.fallback_reason is None
    assert ver_ok.previous_snapshot_id == snapshot.id
    assert len(ver_ok.verified_bytes_by_path) == len(orig_manifest["documents"])

    # 3. Missing manifest file
    manifest_path.unlink()
    ver_no_manifest = okf_mod._verify_existing_export_for_incremental(out_dir, snapshot)
    assert ver_no_manifest.trusted is False and ver_no_manifest.previous_snapshot_id is None
    assert ver_no_manifest.fallback_reason == "missing_manifest"

    # 4. Malformed JSON & non-object JSON
    manifest_path.write_text("{not-json", encoding="utf-8")
    assert okf_mod._verify_existing_export_for_incremental(out_dir, snapshot).previous_snapshot_id is None
    manifest_path.write_text("[]", encoding="utf-8")
    assert okf_mod._verify_existing_export_for_incremental(out_dir, snapshot).previous_snapshot_id is None

    # 5. Schema corruptions (missing keys, bad hashes, duplicate doc_path, bad entity_registry)
    corrupt_mutations = [
        lambda m: m.pop("documents"),
        lambda m: m.__setitem__("content_fingerprint", "bad"),
        lambda m: m["documents"][0].pop("doc_id"),
        lambda m: m["documents"][0].__setitem__("doc_type", "unknown"),
        lambda m: m["documents"][0].__setitem__("document_sha256", "xyz"),
        lambda m: m["documents"][0].__setitem__("render_input_hash", "bad-hash"),
        lambda m: m["documents"][0].__setitem__("entity_ids", []),
        lambda m: m["documents"][1].__setitem__("doc_path", m["documents"][0]["doc_path"]),
        lambda m: m["entity_registry"].__setitem__(
            next(iter(m["entity_registry"])), {"doc_path": "modules/nonexistent__000000000000.md", "anchor": None}
        ),
        lambda m: m["entity_registry"].__setitem__(
            next(iter(m["entity_registry"])), {"doc_path": "repository.md"}
        ),
    ]
    for mutate_fn in corrupt_mutations:
        m = json.loads(orig_manifest_text)
        mutate_fn(m)
        manifest_path.write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
        res = okf_mod._verify_existing_export_for_incremental(out_dir, snapshot)
        assert res.trusted is False
        assert res.previous_snapshot_id is None
        assert res.fallback_reason == "corrupt_manifest"

    manifest_path.write_text(orig_manifest_text, encoding="utf-8")

    # 6. Extra unmanifested Markdown file
    extra_md = out_dir / "modules" / "stray_extra.md"
    extra_md.write_text("# Stray\n", encoding="utf-8")
    ver_extra = okf_mod._verify_existing_export_for_incremental(out_dir, snapshot)
    assert ver_extra.trusted is False and ver_extra.previous_snapshot_id is None
    assert ver_extra.fallback_reason == "corrupt_existing_export"
    extra_md.unlink()

    # 7. Missing manifested Markdown file
    repo_md = out_dir / "repository.md"
    repo_md_bytes = repo_md.read_bytes()
    repo_md.unlink()
    ver_missing_doc = okf_mod._verify_existing_export_for_incremental(out_dir, snapshot)
    assert ver_missing_doc.trusted is False and ver_missing_doc.previous_snapshot_id is None
    assert ver_missing_doc.fallback_reason == "corrupt_existing_export"
    repo_md.write_bytes(repo_md_bytes)

    # 8. SHA-256 mismatch & CR bytes on disk (even if commit_sha also changed, untrusted => previous_snapshot_id=None)
    repo_md.write_bytes(repo_md_bytes + b"\n# tampered\n")
    diff_commit_snap = snapshot.model_copy(update={"commit_sha": "a" * 40})
    ver_tampered = okf_mod._verify_existing_export_for_incremental(out_dir, diff_commit_snap)
    assert ver_tampered.trusted is False
    assert ver_tampered.previous_snapshot_id is None
    assert ver_tampered.fallback_reason == "corrupt_existing_export"
    repo_md.write_bytes(repo_md_bytes)

    # 9. Valid legacy M2D.2/M2D.3 manifest missing render_input_hash -> trusted=True, compatible=False
    legacy_m = json.loads(orig_manifest_text)
    for rec in legacy_m["documents"]:
        rec.pop("render_input_hash", None)
    manifest_path.write_text(json.dumps(legacy_m, indent=2) + "\n", encoding="utf-8")
    ver_legacy = okf_mod._verify_existing_export_for_incremental(out_dir, snapshot)
    assert ver_legacy.trusted is True
    assert ver_legacy.compatible is False
    assert ver_legacy.is_noop is False
    assert ver_legacy.fallback_reason == "missing_render_input_hash"
    assert ver_legacy.previous_snapshot_id == snapshot.id

    manifest_path.write_text(orig_manifest_text, encoding="utf-8")

    # 10. Structural envelope incompatibilities on verified disk export -> trusted=True, previous_snapshot_id preserved
    for field_upd in (
        {"repository": snapshot.repository.model_copy(update={"id": "repo:different"})},
        {"schema_version": "2.0.0"},
        {"scanner_version": "9.9.9"},
        {"commit_sha": "b" * 40},
    ):
        incompat_snap = snapshot.model_copy(update=field_upd)
        ver_incompat = okf_mod._verify_existing_export_for_incremental(out_dir, incompat_snap)
        assert ver_incompat.trusted is True
        assert ver_incompat.compatible is False
        assert ver_incompat.is_noop is False
        assert ver_incompat.fallback_reason == "snapshot_envelope_incompatible"
        assert ver_incompat.previous_snapshot_id == snapshot.id

    # okf_version mismatch in verified on-disk manifest -> snapshot_envelope_incompatible
    old_ver_m = json.loads(orig_manifest_text)
    old_ver_m["okf_version"] = "0.9.0"
    manifest_path.write_text(json.dumps(old_ver_m, indent=2) + "\n", encoding="utf-8")
    fm_old_bytes = repo_md_bytes.replace(b'okf_version: 1.0.0', b'okf_version: 0.9.0', 1)
    # Build matching okf_version frontmatter on all docs for valid 0.9.0 tree
    saved_all: Dict[Path, bytes] = {}
    for rec in old_ver_m["documents"]:
        p = out_dir / rec["doc_path"]
        orig_b = p.read_bytes()
        saved_all[p] = orig_b
        new_b = orig_b.replace(b"okf_version: 1.0.0", b"okf_version: 0.9.0", 1)
        p.write_bytes(new_b)
        rec["document_sha256"] = hashlib.sha256(new_b).hexdigest()
    manifest_path.write_text(json.dumps(old_ver_m, indent=2) + "\n", encoding="utf-8")
    ver_old_ver = okf_mod._verify_existing_export_for_incremental(out_dir, snapshot, validate=True)
    assert ver_old_ver.trusted is True
    assert ver_old_ver.compatible is False
    assert ver_old_ver.fallback_reason == "snapshot_envelope_incompatible"
    assert ver_old_ver.previous_snapshot_id == snapshot.id
    for p, b in saved_all.items():
        p.write_bytes(b)
    manifest_path.write_text(orig_manifest_text, encoding="utf-8")


def test_phase2_plan_document_updates_classifications_ordering_and_repo_rule(tmp_path: Path):
    repo = tmp_path / "plan_repo"
    _create_full_okf_demo_repo(repo)
    snap_a = KnowledgeGraphBuilder().build(repo)
    serializer = OKFSerializer()
    res_a = serializer.render(snap_a)
    prev_manifest = dict(res_a.manifest)

    # Evolve repo: add app/new_mod.py, delete app/other.py, modify app/calc.py;
    # keep setup.py, dependencies, app/__init__.py, app/broken.py, app_other.py semantically unchanged
    (repo / "app" / "other.py").unlink()
    (repo / "app" / "new_mod.py").write_text("NEW_CONST = 42\n", encoding="utf-8")
    (repo / "app" / "calc.py").write_text(
        "import os\n"
        "from fastapi import FastAPI\n"
        "import sklearn, PIL\n"
        "import google\n"
        "import missing_lib\n"
        "\n"
        "class Calculator:\n"
        "    def add(self, a: int, b: int) -> int:\n"
        "        return a + b + 0\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_calc.py").write_text(
        "import pytest\n"
        "from app.calc import Calculator, Calculator as CalcAlias, missing_sym\n"
        "\n"
        "@pytest.fixture\n"
        "def sample_value():\n"
        "    return 1\n"
        "\n"
        "def test_calculator_paths(sample_value):\n"
        "    c = Calculator()\n"
        "    CalcAlias()\n"
        "    c.add(sample_value, 2)\n",
        encoding="utf-8",
    )
    snap_b = KnowledgeGraphBuilder().build(repo)

    state_b = serializer._prepare_render_state(snap_b)
    inputs_b = serializer._build_all_render_inputs(
        snap_b,
        reg=state_b[0],
        entity_hashes=state_b[1],
        edges_by_source=state_b[2],
        edges_by_target=state_b[3],
        syms_by_mod=state_b[4],
        resolutions_by_mod=state_b[5],
    )

    added, updated, reused, deleted = okf_mod._plan_document_updates(
        inputs_b,
        prev_manifest,
        new_snapshot_id=snap_b.id,
    )

    # Shuffling prev_manifest["documents"] and new_plan_by_path order yields identical sorted output
    shuffled_manifest = {**prev_manifest, "documents": list(reversed(prev_manifest["documents"]))}
    shuffled_inputs = {k: inputs_b[k] for k in reversed(list(inputs_b.keys()))}
    added_2, updated_2, reused_2, deleted_2 = okf_mod._plan_document_updates(
        shuffled_inputs,
        shuffled_manifest,
        new_snapshot_id=snap_b.id,
    )
    assert (added_2, updated_2, reused_2, deleted_2) == (added, updated, reused, deleted)
    assert added == sorted(added) and len(added) == 1 and added[0].startswith("modules/app_new_mod_py__")
    assert deleted == sorted(deleted) and len(deleted) == 1 and deleted[0].startswith("modules/app_other_py__")
    assert updated == sorted(updated) and "repository.md" in updated
    assert any(p.startswith("modules/app_calc_py__") for p in updated)
    assert any(p.startswith("tests/tests_test_calc_py__") for p in updated)
    assert reused == sorted(reused) and len(reused) >= 4
    assert any(p.startswith("configurations/") for p in reused)
    assert any(p.startswith("dependencies/") for p in reused)

    # Explicit repository.md snapshot_id exception:
    # Identical semantic inputs / render_input_hash across ALL docs, ONLY snapshot_id changes ->
    # repository.md MUST be in updated (never reused), while all other docs stay in reused.
    state_a = serializer._prepare_render_state(snap_a)
    inputs_a = serializer._build_all_render_inputs(
        snap_a,
        reg=state_a[0],
        entity_hashes=state_a[1],
        edges_by_source=state_a[2],
        edges_by_target=state_a[3],
        syms_by_mod=state_a[4],
        resolutions_by_mod=state_a[5],
    )
    a_other_docs, u_other_docs, r_other_docs, d_other_docs = okf_mod._plan_document_updates(
        inputs_a,
        prev_manifest,
        new_snapshot_id="snap:new-snapshot-id-only",
    )
    assert a_other_docs == []
    assert d_other_docs == []
    assert u_other_docs == ["repository.md"]
    assert r_other_docs == sorted(p for p in inputs_a if p != "repository.md")

    # Same snapshot_id (e.g., content_fingerprint-only shift): all docs including repository.md can be reused
    a_same, u_same, r_same, d_same = okf_mod._plan_document_updates(
        inputs_a,
        prev_manifest,
        new_snapshot_id=snap_a.id,
    )
    assert (a_same, u_same, d_same) == ([], [], [])
    assert r_same == sorted(inputs_a.keys())


def test_phase2_envelope_refresh_security_edge_cases_fallback_and_byte_parity(tmp_path: Path):
    repo = tmp_path / "refresh_repo"
    _create_full_okf_demo_repo(repo)
    snap_a = KnowledgeGraphBuilder().build(repo)
    serializer = OKFSerializer()
    res_a = serializer.render(snap_a)

    # 1. Craft tricky valid document containing Unicode, quoted scalars, comments on non-envelope line,
    #    nested snapshot_id inside metadata, '---' horizontal rule in body, fenced '---', and trailing blank lines.
    old_sid = "snap:old:value"
    old_fp = "a" * 64
    new_sid = "snap:über-🚀:quoted # colon"
    new_fp = "b" * 64
    tricky_doc = (
        "---\n"
        "okf_version: 1.0.0\n"
        'doc_id: "doc:repo:modules/x.md"\n'
        "doc_type: module\n"
        f"snapshot_id: {old_sid}\n"
        "# preserved YAML comment\n"
        "repo_id: repo:local:1\n"
        f"content_fingerprint: '{old_fp}'\n"
        "metadata:\n"
        "  snapshot_id: nested-must-stay-untouched\n"
        '  note: "café: #ok"\n'
        "---\n"
        "\n"
        "# Heading über\n"
        "\n"
        "---\n"
        "\n"
        "```markdown\n"
        "---\n"
        "```\n"
        "\n\n"
    ).encode("utf-8")

    refreshed_tricky = okf_mod._refresh_reused_document_envelope(
        tricky_doc,
        snapshot_id=new_sid,
        content_fingerprint=new_fp,
    )
    refreshed_text = refreshed_tricky.decode("utf-8")
    fm_tricky, body_tricky = _parse_frontmatter(refreshed_text)
    assert fm_tricky["snapshot_id"] == new_sid
    assert fm_tricky["content_fingerprint"] == new_fp
    assert fm_tricky["metadata"]["snapshot_id"] == "nested-must-stay-untouched"
    assert fm_tricky["metadata"]["note"] == "café: #ok"
    assert "# preserved YAML comment\n" in refreshed_text
    assert body_tricky == (
        "\n# Heading über\n\n---\n\n```markdown\n---\n```\n\n\n"
    )

    # 2. Unsafe / malformed / duplicate YAML cases must raise OKFSerializationError
    base_sample_path = next(p for p in res_a.rendered_files if p.startswith("modules/"))
    base_bytes = res_a.rendered_files[base_sample_path]
    base_text = base_bytes.decode("utf-8")

    unsafe_variants = [
        # Duplicate top-level key
        base_text.replace("doc_type: module\n", "doc_type: module\ndoc_type: module\n", 1),
        # Duplicate nested key
        base_text.replace("  category: FACT\n", "  category: FACT\n  category: FACT\n", 1),
        # Malformed YAML
        base_text.replace("doc_type: module\n", "doc_type: [unclosed\n", 1),
        # CRLF bytes
        base_text.replace("\n", "\r\n"),
        # Missing closing frontmatter delimiter
        "---\nsnapshot_id: a\ncontent_fingerprint: " + ("c" * 64) + "\n# body\n",
        # Block scalar snapshot_id
        base_text.replace(f"snapshot_id: {snap_a.id}\n", "snapshot_id: |\n  snap1\n", 1),
        # Trailing inline comment on snapshot_id line
        base_text.replace(f"snapshot_id: {snap_a.id}\n", f"snapshot_id: {snap_a.id}  # comment\n", 1),
        # Non-string YAML tag (null)
        base_text.replace(f"snapshot_id: {snap_a.id}\n", "snapshot_id: null\n", 1),
        # YAML anchor on envelope value
        base_text.replace(f"snapshot_id: {snap_a.id}\n", f"snapshot_id: &env {snap_a.id}\n", 1),
        # Multi-line quoted value
        base_text.replace(f'snapshot_id: {snap_a.id}\n', 'snapshot_id: "part1\n  part2"\n', 1),
        # Missing snapshot_id at depth 0 (only nested)
        base_text.replace(f"snapshot_id: {snap_a.id}\n", "", 1),
    ]
    for bad_variant in unsafe_variants:
        with pytest.raises(OKFSerializationError):
            okf_mod._refresh_reused_document_envelope(
                bad_variant.encode("utf-8"),
                snapshot_id="snap:target",
                content_fingerprint="d" * 64,
            )

    # 3. Single-document fallback when parity cannot be guaranteed, even with allow_fallback=False
    state_a = serializer._prepare_render_state(snap_a)
    inputs_a = serializer._build_all_render_inputs(
        snap_a,
        reg=state_a[0],
        entity_hashes=state_a[1],
        edges_by_source=state_a[2],
        edges_by_target=state_a[3],
        syms_by_mod=state_a[4],
        resolutions_by_mod=state_a[5],
    )
    sample_inputs = inputs_a[base_sample_path]
    expected_rec, expected_bytes = serializer._render_doc_from_inputs(
        sample_inputs,
        snapshot_id="snap:dirty-fallback",
        content_fingerprint="e" * 64,
    )
    corrupt_reused_bytes = base_text.replace(
        f"snapshot_id: {snap_a.id}\n",
        f"snapshot_id: {snap_a.id}  # inline comment blocks safe splice\n",
        1,
    ).encode("utf-8")
    fb_rec, fb_bytes, used_fallback = serializer._refresh_reused_document_or_fallback(
        sample_inputs,
        existing_bytes=corrupt_reused_bytes,
        snapshot_id="snap:dirty-fallback",
        content_fingerprint="e" * 64,
        allow_fallback=False,
    )
    assert used_fallback is True
    assert fb_bytes == expected_bytes
    assert fb_rec == expected_rec

    # 4. End-to-end Phase 2 byte-for-byte parity across a real partial snapshot update (snap_a -> snap_b),
    #    including forced re-render of repository.md when snapshot_id changes + envelope refresh of reused docs.
    (repo / "app" / "calc.py").write_text(
        (repo / "app" / "calc.py").read_text(encoding="utf-8") + "\nEXTRA = 1\n",
        encoding="utf-8",
    )
    snap_b = KnowledgeGraphBuilder().build(repo)
    assert snap_b.id != snap_a.id
    full_res_b = serializer.render(snap_b)

    out_a = tmp_path / "phase2_out_a"
    serializer.serialize(snap_a, out_a)
    ver_a = okf_mod._verify_existing_export_for_incremental(out_a, snap_b, validate=True)
    assert ver_a.trusted is True and ver_a.compatible is True and ver_a.is_noop is False

    state_b = serializer._prepare_render_state(snap_b)
    inputs_b = serializer._build_all_render_inputs(
        snap_b,
        reg=state_b[0],
        entity_hashes=state_b[1],
        edges_by_source=state_b[2],
        edges_by_target=state_b[3],
        syms_by_mod=state_b[4],
        resolutions_by_mod=state_b[5],
    )
    added, updated, reused, deleted = okf_mod._plan_document_updates(
        inputs_b,
        ver_a.prev_manifest,
        new_snapshot_id=snap_b.id,
    )
    assert "repository.md" in updated
    assert reused

    assembled_bytes: Dict[str, bytes] = {}
    for p in [*added, *updated]:
        _, doc_bytes = serializer._render_doc_from_inputs(
            inputs_b[p],
            snapshot_id=snap_b.id,
            content_fingerprint=snap_b.content_fingerprint,
        )
        assembled_bytes[p] = doc_bytes
    for p in reused:
        _, doc_bytes, fell_back = serializer._refresh_reused_document_or_fallback(
            inputs_b[p],
            existing_bytes=ver_a.verified_bytes_by_path[p],
            snapshot_id=snap_b.id,
            content_fingerprint=snap_b.content_fingerprint,
            allow_fallback=False,
        )
        assert fell_back is False
        assembled_bytes[p] = doc_bytes

    expected_md_paths_b = {p for p in full_res_b.rendered_files if p != "okf_manifest.json"}
    assert set(assembled_bytes.keys()) == expected_md_paths_b
    for doc_path in sorted(expected_md_paths_b):
        assert assembled_bytes[doc_path] == full_res_b.rendered_files[doc_path], (
            f"Phase 2 incremental/refresh parity mismatch for '{doc_path}'"
        )

    # Confirm default OKFSerializer.serialize() remains unchanged full-export M2D.3 behavior
    out_full_b = tmp_path / "phase2_out_full_b"
    full_disk_res = serializer.serialize(snap_b, out_full_b)
    assert full_disk_res.incremental_report is None
    assert hasattr(serializer, "serialize_incremental")
    for doc_path in sorted(expected_md_paths_b):
        assert (out_full_b / doc_path).read_bytes() == full_res_b.rendered_files[doc_path]


@pytest.mark.parametrize("validate_flag", [True, False])
def test_phase2_manifest_duplicate_json_keys_and_structural_invariants(
    tmp_path: Path,
    validate_flag: bool,
):
    repo = tmp_path / "strict_manifest_repo"
    _create_full_okf_demo_repo(repo)
    snapshot = KnowledgeGraphBuilder().build(repo)
    out_dir = tmp_path / "okf_strict"
    OKFSerializer().serialize(snapshot, out_dir)

    manifest_path = out_dir / "okf_manifest.json"
    orig_text = manifest_path.read_text(encoding="utf-8")
    orig_manifest = json.loads(orig_text)

    def _assert_rejected_untrusted(raw_json_text: str) -> None:
        manifest_path.write_text(raw_json_text, encoding="utf-8")
        ver = okf_mod._verify_existing_export_for_incremental(
            out_dir, snapshot, validate=validate_flag
        )
        assert ver.trusted is False
        assert ver.compatible is False
        assert ver.is_noop is False
        assert ver.previous_snapshot_id is None
        assert ver.fallback_reason == "corrupt_manifest"

    # 1. Duplicate top-level JSON keys (both identical and differing values)
    dup_top_text = orig_text.replace(
        f'  "snapshot_id": "{snapshot.id}",',
        f'  "snapshot_id": "{snapshot.id}",\n  "snapshot_id": "snap:duplicate",',
        1,
    )
    assert dup_top_text != orig_text
    _assert_rejected_untrusted(dup_top_text)

    # 2. Duplicate nested keys inside documents[]
    first_doc_id = orig_manifest["documents"][0]["doc_id"]
    dup_doc_text = orig_text.replace(
        f'      "doc_id": "{first_doc_id}",',
        f'      "doc_id": "{first_doc_id}",\n      "doc_id": "doc:override",',
        1,
    )
    assert dup_doc_text != orig_text
    _assert_rejected_untrusted(dup_doc_text)

    # 3. Duplicate keys in entity_registry (both at entity_registry level and inside an entry object)
    first_eid = next(iter(orig_manifest["entity_registry"]))
    first_loc = orig_manifest["entity_registry"][first_eid]
    dup_reg_key_text = orig_text.replace(
        f'    "{first_eid}": {{',
        f'    "{first_eid}": {{"doc_path": "repository.md", "anchor": null}},\n    "{first_eid}": {{',
        1,
    )
    assert dup_reg_key_text != orig_text
    _assert_rejected_untrusted(dup_reg_key_text)

    dup_reg_inner_text = orig_text.replace(
        f'      "doc_path": "{first_loc["doc_path"]}",',
        f'      "doc_path": "{first_loc["doc_path"]}",\n      "doc_path": "repository.md",',
        1,
    )
    assert dup_reg_inner_text != orig_text
    _assert_rejected_untrusted(dup_reg_inner_text)

    # 4. Duplicate doc_id across distinct document records
    dup_doc_id_m = json.loads(orig_text)
    dup_doc_id_m["documents"][1]["doc_id"] = dup_doc_id_m["documents"][0]["doc_id"]
    _assert_rejected_untrusted(json.dumps(dup_doc_id_m, indent=2) + "\n")

    # 5. Missing repository document
    no_repo_m = json.loads(orig_text)
    no_repo_m["documents"] = [
        rec for rec in no_repo_m["documents"] if rec["doc_type"] != "repository"
    ]
    no_repo_m["entity_registry"] = {
        eid: loc
        for eid, loc in no_repo_m["entity_registry"].items()
        if loc["doc_path"] != "repository.md"
    }
    _assert_rejected_untrusted(json.dumps(no_repo_m, indent=2) + "\n")

    # 6. Multiple repository documents (even with unique doc_ids and repository.md vs modules/ copy)
    multi_repo_m = json.loads(orig_text)
    second_repo_idx = next(
        i for i, rec in enumerate(multi_repo_m["documents"]) if rec["doc_path"].startswith("modules/")
    )
    multi_repo_m["documents"][second_repo_idx]["doc_type"] = "repository"
    _assert_rejected_untrusted(json.dumps(multi_repo_m, indent=2) + "\n")

    # Even if two entries claim doc_type='repository' and doc_path='repository.md'
    two_repo_same_path_m = json.loads(orig_text)
    repo_rec = next(rec for rec in two_repo_same_path_m["documents"] if rec["doc_type"] == "repository")
    repo_copy = {**repo_rec, "doc_id": f"{repo_rec['doc_id']}:second"}
    two_repo_same_path_m["documents"].append(repo_copy)
    _assert_rejected_untrusted(json.dumps(two_repo_same_path_m, indent=2) + "\n")

    # 7. Mismatched doc_type <-> doc_path combinations (preserving repository uniqueness when needed)
    def _idx_by_type(docs: List[Dict[str, Any]], dtype: str) -> int:
        return next(i for i, r in enumerate(docs) if r["doc_type"] == dtype)

    repo_idx = _idx_by_type(orig_manifest["documents"], "repository")
    cfg_idx = _idx_by_type(orig_manifest["documents"], "configuration")
    dep_idx = _idx_by_type(orig_manifest["documents"], "dependency")
    mod_idx = _idx_by_type(orig_manifest["documents"], "module")
    test_idx = _idx_by_type(orig_manifest["documents"], "test_module")

    # Swap repo to module path (keeping single repository doc -> fails repository.md requirement)
    swap_repo_mod = json.loads(orig_text)
    swap_repo_mod["documents"][repo_idx]["doc_type"] = "module"
    swap_repo_mod["documents"][mod_idx]["doc_type"] = "repository"
    _assert_rejected_untrusted(json.dumps(swap_repo_mod, indent=2) + "\n")

    for target_idx, wrong_type in (
        (cfg_idx, "dependency"),
        (cfg_idx, "module"),
        (dep_idx, "configuration"),
        (dep_idx, "test_module"),
        (mod_idx, "test_module"),
        (mod_idx, "configuration"),
        (test_idx, "module"),
        (test_idx, "dependency"),
    ):
        mismatch_m = json.loads(orig_text)
        mismatch_m["documents"][target_idx]["doc_type"] = wrong_type
        _assert_rejected_untrusted(json.dumps(mismatch_m, indent=2) + "\n")


@pytest.mark.parametrize("validate_flag", [True, False])
@pytest.mark.parametrize(
    "malformed_doc_type",
    [
        [],
        {},
        {"type": "module"},
        123,
        None,
    ],
)
def test_phase2_manifest_malformed_non_string_doc_type_rejected(
    tmp_path: Path,
    validate_flag: bool,
    malformed_doc_type: Any,
):
    repo = tmp_path / "bad_doctype_repo"
    _create_full_okf_demo_repo(repo)
    snapshot = KnowledgeGraphBuilder().build(repo)
    out_dir = tmp_path / "okf_bad_doctype"
    OKFSerializer().serialize(snapshot, out_dir)

    manifest_path = out_dir / "okf_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["documents"][0]["doc_type"] = malformed_doc_type
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    ver = okf_mod._verify_existing_export_for_incremental(
        out_dir, snapshot, validate=validate_flag
    )
    assert ver.trusted is False
    assert ver.compatible is False
    assert ver.is_noop is False
    assert ver.previous_snapshot_id is None
    assert ver.fallback_reason == "corrupt_manifest"


@pytest.mark.parametrize("validate_flag", [True, False])
def test_phase2_manifest_excessively_nested_json_recursion_error_rejected(
    tmp_path: Path,
    validate_flag: bool,
):
    repo = tmp_path / "deep_json_repo"
    _create_full_okf_demo_repo(repo)
    snapshot = KnowledgeGraphBuilder().build(repo)
    out_dir = tmp_path / "okf_deep_json"
    OKFSerializer().serialize(snapshot, out_dir)

    # Construct a deeply nested JSON object exceeding CPython's JSON decoder recursion limit
    depth = max(10000, sys.getrecursionlimit() * 10)
    deep_payload = ('{"a":' * depth) + "1" + ("}" * depth)
    (out_dir / "okf_manifest.json").write_text(deep_payload, encoding="utf-8")

    ver = okf_mod._verify_existing_export_for_incremental(
        out_dir, snapshot, validate=validate_flag
    )
    assert ver.trusted is False
    assert ver.compatible is False
    assert ver.is_noop is False
    assert ver.previous_snapshot_id is None
    assert ver.fallback_reason == "corrupt_manifest"


def test_phase3_default_serialize_compat_and_allow_fallback_flag_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    assert "OKFIncrementalReport" in okf_mod.__all__

    repo = tmp_path / "p3_compat_repo"
    _create_full_okf_demo_repo(repo)
    snapshot = KnowledgeGraphBuilder().build(repo)
    serializer = OKFSerializer()

    out_dir = tmp_path / "okf_compat"
    res = serializer.serialize(snapshot, out_dir)
    assert res.incremental_report is None
    assert res.validation.status == "validated"
    assert res.validation.is_valid is True
    assert res.validation.checked_documents == len(res.documents)

    # incremental=False with allow_fallback=False must raise ValueError before rendering, locking, or disk I/O
    target_err_dir = tmp_path / "okf_never_touched"
    render_called = False

    def spy_render(*args: Any, **kwargs: Any) -> Any:
        nonlocal render_called
        render_called = True
        raise AssertionError("render() must not be called when flag combination is invalid")

    monkeypatch.setattr(serializer, "render", spy_render)
    with pytest.raises(ValueError, match="allow_fallback=False is only valid when incremental=True"):
        serializer.serialize(snapshot, target_err_dir, incremental=False, allow_fallback=False)
    monkeypatch.undo()
    assert render_called is False
    assert not target_err_dir.exists()


def test_phase3_incremental_fallbacks_untrusted_and_incompatible_envelopes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    repo = tmp_path / "p3_fallback_repo"
    _create_full_okf_demo_repo(repo)
    snap_a = KnowledgeGraphBuilder().build(repo)
    serializer = OKFSerializer()

    # 1. Missing output_dir: allow_fallback=False raises without creating target; allow_fallback=True runs full fallback
    fresh_dir = tmp_path / "fresh_inc"
    with pytest.raises(OKFSerializationError, match="missing_existing_export"):
        serializer.serialize_incremental(snap_a, fresh_dir, allow_fallback=False)
    assert not fresh_dir.exists()

    init_res = serializer.serialize_incremental(snap_a, fresh_dir, allow_fallback=True)
    assert init_res.validation.status == "validated" and init_res.validation.is_valid is True
    assert init_res.incremental_report == OKFIncrementalReport(
        mode_requested="incremental",
        mode_executed="full",
        fallback_reason="missing_existing_export",
        added_doc_paths=tuple(sorted(rec.doc_path for rec in init_res.documents)),
        updated_doc_paths=(),
        reused_doc_paths=(),
        deleted_doc_paths=(),
        previous_snapshot_id=None,
        target_snapshot_id=snap_a.id,
    )

    manifest_path = fresh_dir / "okf_manifest.json"
    orig_manifest_bytes = manifest_path.read_bytes()
    orig_manifest_text = orig_manifest_bytes.decode("utf-8")

    # 2. Untrusted manifest (traversal doc_path): malicious path never read, previous_snapshot_id=None
    malicious_path = "../outside_p3.md"
    outside_p3 = tmp_path / "outside_p3.md"
    outside_p3.write_text("DO NOT OPEN\n", encoding="utf-8")
    bad_manifest = json.loads(orig_manifest_text)
    bad_manifest["documents"][0]["doc_path"] = malicious_path
    manifest_path.write_text(json.dumps(bad_manifest, indent=2) + "\n", encoding="utf-8")

    opened_outside = False
    orig_read_bytes = Path.read_bytes

    def spy_read(self: Path) -> bytes:
        nonlocal opened_outside
        if self.name == "outside_p3.md":
            opened_outside = True
        return orig_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", spy_read)
    with pytest.raises(OKFSerializationError, match="unsafe_or_corrupt_existing_tree"):
        serializer.serialize_incremental(snap_a, fresh_dir, allow_fallback=False)
    res_untrusted = serializer.serialize_incremental(snap_a, fresh_dir, allow_fallback=True)
    monkeypatch.undo()
    assert opened_outside is False
    assert outside_p3.read_text(encoding="utf-8") == "DO NOT OPEN\n"
    assert res_untrusted.incremental_report is not None
    assert res_untrusted.incremental_report.mode_executed == "full"
    assert res_untrusted.incremental_report.fallback_reason == "unsafe_or_corrupt_existing_tree"
    assert res_untrusted.incremental_report.previous_snapshot_id is None

    # 3. Duplicate JSON keys in manifest -> corrupt_manifest fallback with previous_snapshot_id=None
    cur_text = manifest_path.read_text(encoding="utf-8")
    dup_text = cur_text.replace(
        f'  "snapshot_id": "{snap_a.id}",',
        f'  "snapshot_id": "{snap_a.id}",\n  "snapshot_id": "snap:dup",',
        1,
    )
    manifest_path.write_text(dup_text, encoding="utf-8")
    res_dup = serializer.serialize_incremental(snap_a, fresh_dir, allow_fallback=True)
    assert res_dup.incremental_report is not None
    assert res_dup.incremental_report.mode_executed == "full"
    assert res_dup.incremental_report.fallback_reason == "corrupt_manifest"
    assert res_dup.incremental_report.previous_snapshot_id is None

    # 4. Verified symlinked .md -> unsafe_or_corrupt_existing_tree, previous_snapshot_id=None, target untouched
    ext_secret = tmp_path / "ext_target.md"
    ext_secret.write_text("EXTERNAL SYMLINK TARGET\n", encoding="utf-8")
    mod_file = sorted((fresh_dir / "modules").glob("*.md"))[0]
    mod_file.unlink()
    mod_file.symlink_to(ext_secret)
    with pytest.raises(OKFSerializationError, match="unsafe_or_corrupt_existing_tree"):
        serializer.serialize_incremental(snap_a, fresh_dir, allow_fallback=False)
    res_sym = serializer.serialize_incremental(snap_a, fresh_dir, allow_fallback=True)
    assert ext_secret.read_text(encoding="utf-8") == "EXTERNAL SYMLINK TARGET\n"
    assert res_sym.incremental_report is not None
    assert res_sym.incremental_report.previous_snapshot_id is None
    assert res_sym.incremental_report.fallback_reason == "unsafe_or_corrupt_existing_tree"

    # 5. Verified legacy M2D.2/M2D.3 manifest missing render_input_hash -> previous_snapshot_id preserved
    legacy_m = json.loads(manifest_path.read_text(encoding="utf-8"))
    for rec in legacy_m["documents"]:
        rec.pop("render_input_hash", None)
    manifest_path.write_text(json.dumps(legacy_m, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(OKFSerializationError, match="missing_render_input_hash"):
        serializer.serialize_incremental(snap_a, fresh_dir, allow_fallback=False)
    res_legacy = serializer.serialize_incremental(snap_a, fresh_dir, allow_fallback=True)
    assert res_legacy.incremental_report is not None
    assert res_legacy.incremental_report.mode_executed == "full"
    assert res_legacy.incremental_report.fallback_reason == "missing_render_input_hash"
    assert res_legacy.incremental_report.previous_snapshot_id == snap_a.id
    assert res_legacy.incremental_report.updated_doc_paths == tuple(
        sorted(rec.doc_path for rec in res_legacy.documents)
    )
    assert res_legacy.incremental_report.added_doc_paths == ()
    assert res_legacy.incremental_report.reused_doc_paths == ()
    assert res_legacy.incremental_report.deleted_doc_paths == ()

    # 6. Verified incompatible envelope (e.g. scanner_version change + added/deleted docs)
    incompat_snap = snap_a.model_copy(
        update={
            "scanner_version": "0.2.0",
            "id": snap_a.id.replace(":0.1.0", ":0.2.0"),
        }
    )
    # Remove one module in incompat_snap so deleted/updated sets differ too
    with pytest.raises(OKFSerializationError, match="snapshot_envelope_incompatible"):
        serializer.serialize_incremental(incompat_snap, fresh_dir, validate=False, allow_fallback=False)
    res_incompat = serializer.serialize_incremental(
        incompat_snap, fresh_dir, validate=False, allow_fallback=True
    )
    assert res_incompat.validation.status == "validated" and res_incompat.validation.is_valid is True
    assert res_incompat.incremental_report is not None
    assert res_incompat.incremental_report.mode_executed == "full"
    assert res_incompat.incremental_report.fallback_reason == "snapshot_envelope_incompatible"
    assert res_incompat.incremental_report.previous_snapshot_id == snap_a.id


def test_phase3_incremental_noop_validation_status_and_exclusive_ownership(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    repo = tmp_path / "p3_noop_repo"
    _create_full_okf_demo_repo(repo)
    snap_a = KnowledgeGraphBuilder().build(repo)
    serializer = OKFSerializer()

    out_dir = tmp_path / "okf_noop"
    sibling_file = tmp_path / "unrelated_sibling.txt"
    sibling_file.write_text("keep me\n", encoding="utf-8")

    initial = serializer.serialize(snap_a, out_dir)
    assert initial.incremental_report is None

    # Plant an unrelated non-Markdown file inside exclusive OKF output_dir
    stray_non_md = out_dir / "notes.txt"
    stray_non_md.write_text("stray non-md\n", encoding="utf-8")

    repo_md = out_dir / "repository.md"
    manifest_file = out_dir / "okf_manifest.json"
    orig_repo_stat = repo_md.stat()
    orig_man_stat = manifest_file.stat()

    replace_calls: List[Tuple[Path, Path]] = []
    orig_replace = okf_mod.os.replace

    def spy_replace(src: Any, dst: Any) -> None:
        replace_calls.append((Path(src), Path(dst)))
        orig_replace(src, dst)

    monkeypatch.setattr(okf_mod.os, "replace", spy_replace)

    # 1. no_op with validate=True
    noop_val = serializer.serialize_incremental(snap_a, out_dir, validate=True)
    assert replace_calls == []
    assert repo_md.stat().st_ino == orig_repo_stat.st_ino
    assert repo_md.stat().st_mtime_ns == orig_repo_stat.st_mtime_ns
    assert manifest_file.stat().st_ino == orig_man_stat.st_ino
    assert stray_non_md.exists()
    assert noop_val.validation.status == "validated"
    assert noop_val.validation.is_valid is True
    assert noop_val.validation.checked_documents == len(initial.documents)
    assert noop_val.rendered_files == initial.rendered_files
    assert noop_val.incremental_report == OKFIncrementalReport(
        mode_requested="incremental",
        mode_executed="no_op",
        fallback_reason=None,
        added_doc_paths=(),
        updated_doc_paths=(),
        reused_doc_paths=tuple(sorted(rec.doc_path for rec in initial.documents)),
        deleted_doc_paths=(),
        previous_snapshot_id=snap_a.id,
        target_snapshot_id=snap_a.id,
    )

    # 2. no_op with validate=False must NOT call _validate_rendered_bundle or yaml.safe_load,
    #    must stay no_op, and must honestly report validation status="skipped" with is_valid=False
    bundle_val_calls = 0
    yaml_load_calls = 0
    orig_validate_bundle = okf_mod._validate_rendered_bundle
    orig_safe_load = yaml.safe_load

    def spy_bundle(*args: Any, **kwargs: Any) -> OKFValidationReport:
        nonlocal bundle_val_calls
        bundle_val_calls += 1
        return orig_validate_bundle(*args, **kwargs)

    def spy_yaml_load(*args: Any, **kwargs: Any) -> Any:
        nonlocal yaml_load_calls
        yaml_load_calls += 1
        return orig_safe_load(*args, **kwargs)

    monkeypatch.setattr(okf_mod, "_validate_rendered_bundle", spy_bundle)
    monkeypatch.setattr(okf_mod.yaml, "safe_load", spy_yaml_load)

    noop_skip = serializer.serialize_incremental(snap_a, out_dir, validate=False)
    monkeypatch.undo()

    assert bundle_val_calls == 0
    assert yaml_load_calls == 0
    assert replace_calls == []
    assert repo_md.stat().st_ino == orig_repo_stat.st_ino
    assert stray_non_md.exists()
    assert noop_skip.validation == OKFValidationReport(
        is_valid=False,
        errors=(),
        checked_documents=0,
        checked_links=0,
        status="skipped",
    )
    # Distinct from an executed failure: status="validated", is_valid=False, non-empty errors
    failed_rep = OKFValidationReport(False, ("sample error",), 1, 0)
    assert failed_rep.status == "validated" and failed_rep.is_valid is False
    assert noop_skip.incremental_report == noop_val.incremental_report
    assert noop_skip.rendered_files == initial.rendered_files

    # 3. Subsequent non-no_op incremental swap removes unrelated non-Markdown stray files
    #    while preserving sibling files in output_dir.parent
    (repo / "app" / "calc.py").write_text(
        (repo / "app" / "calc.py").read_text(encoding="utf-8") + "\nNEW_FLAG = True\n",
        encoding="utf-8",
    )
    snap_b = KnowledgeGraphBuilder().build(repo)
    inc_b = serializer.serialize_incremental(snap_b, out_dir)
    assert inc_b.incremental_report is not None
    assert inc_b.incremental_report.mode_executed == "incremental"
    assert not stray_non_md.exists()
    assert sibling_file.read_text(encoding="utf-8") == "keep me\n"


def test_phase3_incremental_partial_updates_repo_rule_per_doc_fallback_and_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    repo = tmp_path / "p3_inc_repo"
    _create_full_okf_demo_repo(repo)
    snap_a = KnowledgeGraphBuilder().build(repo)
    serializer = OKFSerializer()

    out_dir = tmp_path / "okf_inc"
    serializer.serialize(snap_a, out_dir)

    # 1. Evolve repo: add app/added_mod.py, remove app/other.py, modify app/calc.py & tests/test_calc.py
    (repo / "app" / "other.py").unlink()
    (repo / "app" / "added_mod.py").write_text("ADDED_VAL = 99\n", encoding="utf-8")
    (repo / "app" / "calc.py").write_text(
        "import os\n"
        "from fastapi import FastAPI\n"
        "import sklearn, PIL\n"
        "import google\n"
        "import missing_lib\n"
        "\n"
        "class Calculator:\n"
        "    def add(self, a: int, b: int) -> int:\n"
        "        return a + b + 0\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_calc.py").write_text(
        "import pytest\n"
        "from app.calc import Calculator, Calculator as CalcAlias, missing_sym\n"
        "\n"
        "@pytest.fixture\n"
        "def sample_value():\n"
        "    return 1\n"
        "\n"
        "def test_calculator_paths(sample_value):\n"
        "    c = Calculator()\n"
        "    CalcAlias()\n"
        "    c.add(sample_value, 2)\n",
        encoding="utf-8",
    )
    snap_b = KnowledgeGraphBuilder().build(repo)

    rendered_paths_spy: List[str] = []
    orig_render_from_inputs = serializer._render_doc_from_inputs

    def spy_render_from_inputs(
        inputs: Any, *, snapshot_id: str, content_fingerprint: str
    ) -> Any:
        rendered_paths_spy.append(inputs.doc_path)
        return orig_render_from_inputs(
            inputs, snapshot_id=snapshot_id, content_fingerprint=content_fingerprint
        )

    monkeypatch.setattr(serializer, "_render_doc_from_inputs", spy_render_from_inputs)
    inc_res_b = serializer.serialize_incremental(snap_b, out_dir, allow_fallback=False)
    monkeypatch.undo()

    rep_b = inc_res_b.incremental_report
    assert rep_b is not None
    assert rep_b.mode_requested == "incremental"
    assert rep_b.mode_executed == "incremental"
    assert rep_b.fallback_reason is None
    assert rep_b.previous_snapshot_id == snap_a.id
    assert rep_b.target_snapshot_id == snap_b.id
    assert len(rep_b.added_doc_paths) == 1 and rep_b.added_doc_paths[0].startswith("modules/app_added_mod_py__")
    assert len(rep_b.deleted_doc_paths) == 1 and rep_b.deleted_doc_paths[0].startswith("modules/app_other_py__")
    assert "repository.md" in rep_b.updated_doc_paths
    assert len(rep_b.reused_doc_paths) >= 4
    # Reused docs were NOT rendered through _render_doc_from_inputs
    assert set(rendered_paths_spy) == {*rep_b.added_doc_paths, *rep_b.updated_doc_paths}
    assert set(rendered_paths_spy).isdisjoint(rep_b.reused_doc_paths)
    # Deleted document removed on disk
    assert not (out_dir / rep_b.deleted_doc_paths[0]).exists()

    # Exact byte-for-byte parity vs fresh full export
    full_ref_b = tmp_path / "okf_full_ref_b"
    full_res_b = serializer.serialize(snap_b, full_ref_b)
    assert set(inc_res_b.rendered_files.keys()) == set(full_res_b.rendered_files.keys())
    for rel_path, expected_bytes in full_res_b.rendered_files.items():
        assert inc_res_b.rendered_files[rel_path] == expected_bytes, rel_path
        assert (out_dir / rel_path).read_bytes() == expected_bytes, rel_path

    # 2. repository.md forced re-render when ONLY snapshot_id changes (same render_input_hash)
    shifted_snap_id = snap_b.id.replace(":nogit:", ":dirty:", 1)
    assert shifted_snap_id != snap_b.id
    snap_sid_only = snap_b.model_copy(update={"id": shifted_snap_id})
    sid_res = serializer.serialize_incremental(snap_sid_only, out_dir, validate=True)
    assert sid_res.incremental_report is not None
    assert sid_res.incremental_report.mode_executed == "incremental"
    assert sid_res.incremental_report.updated_doc_paths == ("repository.md",)
    assert sid_res.incremental_report.reused_doc_paths == tuple(
        sorted(rec.doc_path for rec in sid_res.documents if rec.doc_path != "repository.md")
    )
    assert f"- **Snapshot ID**: `{shifted_snap_id}`" in (
        out_dir / "repository.md"
    ).read_text(encoding="utf-8")
    full_sid_ref = tmp_path / "okf_full_sid_ref"
    full_sid_res = serializer.serialize(snap_sid_only, full_sid_ref, validate=True)
    for rel_path, expected_bytes in full_sid_res.rendered_files.items():
        assert (out_dir / rel_path).read_bytes() == expected_bytes, rel_path

    # 3. Same snapshot_id with ONLY content_fingerprint change -> ALL docs (including repository.md) reuse,
    #    mandatory structural post-staging validation runs even with validate=False
    snap_fp_only = snap_sid_only.model_copy(update={"content_fingerprint": "f" * 64})
    fp_res = serializer.serialize_incremental(
        snap_fp_only, out_dir, validate=False, allow_fallback=False
    )
    assert fp_res.validation.status == "validated" and fp_res.validation.is_valid is True
    assert fp_res.incremental_report is not None
    assert fp_res.incremental_report.mode_executed == "incremental"
    assert fp_res.incremental_report.updated_doc_paths == ()
    assert fp_res.incremental_report.reused_doc_paths == tuple(
        sorted(rec.doc_path for rec in fp_res.documents)
    )
    assert fp_res.rendered_files == serializer.render(snap_fp_only, validate=False).rendered_files

    # 4. Unsafe reused-document frontmatter triggers single-doc fallback even with allow_fallback=False
    unsafe_doc_path = next(p for p in fp_res.incremental_report.reused_doc_paths if p.startswith("dependencies/"))
    orig_dep_text = (out_dir / unsafe_doc_path).read_text(encoding="utf-8")
    # Inject duplicate key cleanly parsing via safe_load during verify (with validate=True or validate=False)
    unsafe_dep_bytes = orig_dep_text.replace(
        f"snapshot_id: {shifted_snap_id}\n",
        f"snapshot_id: {shifted_snap_id}  # trailing comment triggers single-doc fallback\n",
        1,
    ).encode("utf-8")
    (out_dir / unsafe_doc_path).write_bytes(unsafe_dep_bytes)
    cur_manifest = json.loads((out_dir / "okf_manifest.json").read_text(encoding="utf-8"))
    for entry in cur_manifest["documents"]:
        if entry["doc_path"] == unsafe_doc_path:
            entry["document_sha256"] = hashlib.sha256(unsafe_dep_bytes).hexdigest()
    (out_dir / "okf_manifest.json").write_text(
        json.dumps(cur_manifest, indent=2, sort_keys=False, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    snap_next = snap_fp_only.model_copy(
        update={
            "id": snap_b.id,
            "content_fingerprint": snap_b.content_fingerprint,
        }
    )
    res_single_fb = serializer.serialize_incremental(
        snap_next, out_dir, validate=True, allow_fallback=False
    )
    assert res_single_fb.incremental_report is not None
    assert res_single_fb.incremental_report.mode_executed == "incremental"
    assert res_single_fb.incremental_report.fallback_reason is None
    assert "repository.md" in res_single_fb.incremental_report.updated_doc_paths
    assert unsafe_doc_path in res_single_fb.incremental_report.updated_doc_paths
    assert unsafe_doc_path not in res_single_fb.incremental_report.reused_doc_paths
    assert len(res_single_fb.incremental_report.reused_doc_paths) >= 4
    for rel_path, expected_bytes in full_res_b.rendered_files.items():
        assert (out_dir / rel_path).read_bytes() == expected_bytes


def test_phase3_staging_failures_rollback_warnings_recovery_and_concurrency(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    repo = tmp_path / "p3_ops_repo"
    _create_full_okf_demo_repo(repo)
    snap_a = KnowledgeGraphBuilder().build(repo)
    (repo / "app" / "calc.py").write_text(
        (repo / "app" / "calc.py").read_text(encoding="utf-8") + "\nOPS_V = 2\n",
        encoding="utf-8",
    )
    snap_b = KnowledgeGraphBuilder().build(repo)
    serializer = OKFSerializer()

    out_dir = tmp_path / "okf_ops"
    res_a = serializer.serialize(snap_a, out_dir)
    prefix = _artifact_prefix_for_target(_validate_and_resolve_output_dir(out_dir))

    # 1. Failure during staging write & post-staging validation leaves prior export untouched & cleans staging
    orig_write_bytes = Path.write_bytes

    def fail_staging_write(self: Path, data: bytes) -> int:
        if ".staging." in str(self) and self.name.endswith(".md"):
            raise OSError("simulated staging disk full")
        return orig_write_bytes(self, data)

    monkeypatch.setattr(Path, "write_bytes", fail_staging_write)
    with pytest.raises(OSError, match="simulated staging disk full"):
        serializer.serialize_incremental(snap_b, out_dir)
    monkeypatch.undo()
    assert list(out_dir.parent.glob(f"{prefix}.staging.*")) == []
    assert (out_dir / "repository.md").read_bytes() == res_a.rendered_files["repository.md"]

    def fail_post_staging_validate(*args: Any, **kwargs: Any) -> OKFValidationReport:
        raise OKFValidationError(["simulated post-staging failure"])

    monkeypatch.setattr(okf_mod, "validate_okf_directory", fail_post_staging_validate)
    with pytest.raises(OKFValidationError, match="simulated post-staging failure"):
        serializer.serialize_incremental(snap_b, out_dir)
    monkeypatch.undo()
    assert list(out_dir.parent.glob(f"{prefix}.staging.*")) == []
    assert (out_dir / "repository.md").read_bytes() == res_a.rendered_files["repository.md"]

    # 2. Step B os.replace failure triggers M2D.3 rollback preserving snap_a export on disk
    orig_replace = okf_mod.os.replace

    def fail_step_b(src: Any, dst: Any) -> None:
        if ".staging." in str(src) and Path(dst) == out_dir.resolve():
            raise OSError("simulated Step B failure")
        orig_replace(src, dst)

    monkeypatch.setattr(okf_mod.os, "replace", fail_step_b)
    with pytest.raises(OKFSerializationError, match="restored prior export"):
        serializer.serialize_incremental(snap_b, out_dir)
    monkeypatch.undo()
    assert validate_okf_directory(out_dir, snapshot=snap_a).is_valid
    assert list(out_dir.parent.glob(f"{prefix}.backup.*")) == []
    assert list(out_dir.parent.glob(f"{prefix}.staging.*")) == []

    # 3. Step C rmtree(backup_dir) cleanup warning propagated across incremental=False, Branch A, and Branch C
    orig_rmtree = okf_mod.shutil.rmtree

    def fail_backup_rmtree(path_arg: Any, *args: Any, **kwargs: Any) -> Any:
        if ".backup." in str(path_arg):
            raise OSError("simulated Step C busy backup")
        return orig_rmtree(path_arg, *args, **kwargs)

    # Branch C (incremental)
    monkeypatch.setattr(okf_mod.shutil, "rmtree", fail_backup_rmtree)
    res_step_c_inc = serializer.serialize_incremental(snap_b, out_dir)
    monkeypatch.undo()
    assert any("simulated Step C busy backup" in w for w in res_step_c_inc.warnings)
    for bdir in out_dir.parent.glob(f"{prefix}.backup.*"):
        orig_rmtree(bdir)

    # Branch A (full fallback via incompatible scanner_version)
    snap_incompat = snap_a.model_copy(
        update={
            "scanner_version": "0.9.9",
            "id": snap_a.id.replace(":0.1.0", ":0.9.9"),
        }
    )
    monkeypatch.setattr(okf_mod.shutil, "rmtree", fail_backup_rmtree)
    res_step_c_fb = serializer.serialize_incremental(snap_incompat, out_dir, validate=False)
    monkeypatch.undo()
    assert res_step_c_fb.incremental_report is not None
    assert res_step_c_fb.incremental_report.mode_executed == "full"
    assert any("simulated Step C busy backup" in w for w in res_step_c_fb.warnings)
    for bdir in out_dir.parent.glob(f"{prefix}.backup.*"):
        orig_rmtree(bdir)

    # Standard full (incremental=False)
    monkeypatch.setattr(okf_mod.shutil, "rmtree", fail_backup_rmtree)
    res_step_c_full = serializer.serialize(snap_b, out_dir, incremental=False)
    monkeypatch.undo()
    assert res_step_c_full.incremental_report is None
    assert any("simulated Step C busy backup" in w for w in res_step_c_full.warnings)
    for bdir in out_dir.parent.glob(f"{prefix}.backup.*"):
        orig_rmtree(bdir)

    # 4. Branch A lock-cleanup warning during _acquire_export_lock.__exit__ MUST appear in OKFExportResult.warnings
    (out_dir / "okf_manifest.json").write_text("{corrupt", encoding="utf-8")
    orig_os_close = okf_mod.os.close

    def fail_lock_close(fd: int) -> None:
        orig_os_close(fd)
        raise OSError("simulated lock close failure")

    monkeypatch.setattr(okf_mod.os, "close", fail_lock_close)
    res_branch_a_lock_warn = serializer.serialize_incremental(snap_b, out_dir)
    monkeypatch.undo()
    assert res_branch_a_lock_warn.incremental_report is not None
    assert res_branch_a_lock_warn.incremental_report.mode_executed == "full"
    assert res_branch_a_lock_warn.incremental_report.fallback_reason == "corrupt_manifest"
    assert res_branch_a_lock_warn.validation.is_valid is True
    assert len(res_branch_a_lock_warn.documents) >= 10
    assert res_branch_a_lock_warn.entity_registry
    assert res_branch_a_lock_warn.manifest["snapshot_id"] == snap_b.id
    assert "okf_manifest.json" in res_branch_a_lock_warn.rendered_files
    assert any("simulated lock close failure" in w for w in res_branch_a_lock_warn.warnings)

    # 5. Pre-export crash recovery (Case A: missing target restored from valid backup) before incremental check
    # Reset cleanly to snap_a, move out_dir to .backup.*, then run serialize_incremental(snap_a) -> heals & no-ops!
    serializer.serialize(snap_a, out_dir)
    crashed_backup = out_dir.parent / f"{prefix}.backup.99999.deadbeef"
    orig_replace(out_dir, crashed_backup)
    assert not out_dir.exists()
    res_recovered = serializer.serialize_incremental(snap_a, out_dir)
    assert res_recovered.incremental_report is not None
    assert res_recovered.incremental_report.mode_executed == "no_op"
    assert validate_okf_directory(out_dir, snapshot=snap_a).is_valid

    # 6. Concurrent exports & zero-timeout contention
    lock_held = threading.Event()
    release_lock = threading.Event()
    worker_errors: List[BaseException] = []

    def hold_inproc_lock() -> None:
        try:
            in_lock = _get_in_process_export_lock(_validate_and_resolve_output_dir(out_dir))
            assert in_lock.acquire(timeout=2.0)
            try:
                lock_held.set()
                assert release_lock.wait(timeout=5.0)
            finally:
                in_lock.release()
        except BaseException as exc:  # pragma: no cover
            worker_errors.append(exc)

    holder = threading.Thread(target=hold_inproc_lock)
    holder.start()
    try:
        assert lock_held.wait(timeout=2.0)
        with pytest.raises(OKFSerializationError, match="Timed out acquiring in-process OKF export lock"):
            serializer.serialize_incremental(snap_b, out_dir, lock_timeout_seconds=0.0)
    finally:
        release_lock.set()
        holder.join(timeout=5.0)
    assert worker_errors == []

    # Concurrent incremental exports serialize safely under lock
    thread_results: List[OKFExportResult] = []
    thread_lock = threading.Lock()

    def run_export(target_snap: Any) -> None:
        try:
            r = serializer.serialize_incremental(target_snap, out_dir, lock_timeout_seconds=10.0)
            with thread_lock:
                thread_results.append(r)
        except BaseException as exc:  # pragma: no cover
            worker_errors.append(exc)

    t1 = threading.Thread(target=run_export, args=(snap_b,))
    t2 = threading.Thread(target=run_export, args=(snap_b,))
    t1.start()
    t2.start()
    t1.join(timeout=20.0)
    t2.join(timeout=20.0)
    assert worker_errors == []
    assert len(thread_results) == 2
    assert validate_okf_directory(out_dir, snapshot=snap_b).is_valid
    assert {r.incremental_report.mode_executed for r in thread_results if r.incremental_report} == {
        "incremental",
        "no_op",
    }
