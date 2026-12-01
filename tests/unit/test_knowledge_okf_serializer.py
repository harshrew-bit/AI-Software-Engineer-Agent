"""Unit tests for M2D.2 OKF serializer and validator."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Tuple

import pytest
import yaml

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
    _edge_projection,
    _sanitize_slug,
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
