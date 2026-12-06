"""Unit and filesystem integration tests for M2D.2 / M2D.3 OKF serializer and validator."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import stat
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest
import yaml

import app.knowledge.okf_serializer as okf_mod
from app.knowledge.builder import KnowledgeGraphBuilder
from app.knowledge.hashing import fact_hash, import_observation_hash, inference_hash
from app.knowledge.ids import make_edge_id
from app.knowledge.okf_serializer import (
    OKF_VERSION,
    OKFSerializationError,
    OKFSerializer,
    OKFValidationError,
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
from app.knowledge.schema import FactProvenance, InferenceProvenance, KnowledgeEdge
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
