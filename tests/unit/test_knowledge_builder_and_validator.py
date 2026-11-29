"""Unit and integration tests for M2B.2f RepositorySnapshot assembly and graph validation."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from app.knowledge.builder import (
    DEFAULT_SCANNER_VERSION,
    SCHEMA_VERSION,
    KnowledgeGraphBuilder,
    build_repository_snapshot,
)
from app.knowledge.fingerprints import (
    GitMetadata,
    SnapshotConsistencyError,
    compute_content_fingerprint,
)
from app.knowledge.ids import make_edge_id, make_snapshot_id
from app.knowledge.schema import (
    FileFingerprint,
    KnowledgeEdge,
    ModuleEntity,
    RepositorySnapshot,
    TestEvidenceRecord,
)
from app.knowledge.validator import (
    GraphValidationError,
    validate_repository_snapshot,
)
from app.repository_scanner.models import DiscoveredFile, ScanConfig
from app.repository_scanner.scanner import RepositoryScanner


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_committed_repo(repo: Path) -> str:
    _git(repo, "init")
    _git(repo, "config", "user.email", "ci@example.com")
    _git(repo, "config", "user.name", "CI Runner")
    _git(repo, "remote", "add", "origin", "https://github.com/example/knowledge-demo.git")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial commit")
    return _git(repo, "rev-parse", "HEAD")


def _create_full_demo_repo(repo: Path) -> None:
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
        'dependencies = ["fastapi>=0.110", "scikit-learn>=1.4", "pillow>=10.0", "google-genai>=1.0", "google-auth>=2.0"]\n',
        encoding="utf-8",
    )
    (repo / "entry.py").write_text("import os\n", encoding="utf-8")
    (repo / "app" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "app" / "calc.py").write_text(
        "from fastapi import FastAPI\n"
        "import sklearn, PIL\n"
        "import google\n"
        "import missing_lib\n"
        "\n"
        "class Calculator:\n"
        "    def add(self, a: int, b: int) -> int:\n"
        "        def inner():\n"
        "            return a + b\n"
        "        return inner()\n",
        encoding="utf-8",
    )
    (repo / "app" / "other.py").write_text("VALUE = 1\n", encoding="utf-8")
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


def test_end_to_end_snapshot_assembly_validation_and_json_roundtrip(tmp_path: Path):
    """Assemble full repo snapshot and verify entities, IMPORTS/TESTS rules, warnings, and JSON round-trip."""
    repo = tmp_path / "demo"
    _create_full_demo_repo(repo)
    commit_sha = _init_committed_repo(repo)

    result = KnowledgeGraphBuilder().build_with_report(repo)
    snap = result.snapshot
    assert result.validation.is_valid is True
    assert result.validation.errors == ()
    assert snap.schema_version == SCHEMA_VERSION
    assert snap.scanner_version == DEFAULT_SCANNER_VERSION
    assert snap.commit_sha == commit_sha
    assert snap.id == make_snapshot_id(
        snap.repository.id,
        commit_sha,
        snap.content_fingerprint,
        SCHEMA_VERSION,
        DEFAULT_SCANNER_VERSION,
    )

    # Manifests excluded from ModuleEntity (setup.py only in configurations)
    cfg_paths = {c.file_path for c in snap.configurations}
    mod_paths = {m.file_path for m in snap.modules}
    inv_paths = {df.path for df in snap.file_inventory}
    assert "setup.py" in cfg_paths
    assert "setup.py" not in mod_paths
    assert {"README.md", "logo.bin", "setup.py", "entry.py", "app/broken.py"}.issubset(inv_paths)

    # Multi-target `import sklearn, PIL` emits 2 IMPORTS edges each carrying ALL 2 bindings
    calc_mod = next(m for m in snap.modules if m.file_path == "app/calc.py")
    multi_target_obs = next(o for o in calc_mod.import_observations if o.line_number == 2)
    multi_target_edges = [
        e
        for e in snap.edges
        if e.relation_type == "IMPORTS" and e.metadata["observation_id"] == multi_target_obs.id
    ]
    assert len(multi_target_edges) == 2
    for edge in multi_target_edges:
        assert [b["imported_name"] for b in edge.metadata["bindings"]] == ["sklearn", "PIL"]

    # Multi-binding `from app.calc import Calculator, Calculator as CalcAlias, missing_sym`
    # deduplicates into 1 IMPORTS edge carrying all 3 bindings
    test_mod = next(m for m in snap.modules if m.file_path == "tests/test_calc.py")
    from_obs = next(o for o in test_mod.import_observations if o.line_number == 2)
    from_edges = [
        e
        for e in snap.edges
        if e.relation_type == "IMPORTS" and e.metadata["observation_id"] == from_obs.id
    ]
    assert len(from_edges) == 1
    assert [b["local_name"] for b in from_edges[0].metadata["bindings"]] == [
        "Calculator",
        "CalcAlias",
        "missing_sym",
    ]

    # Non-fatal warnings surfaced cleanly
    warning_codes = {w.code for w in result.validation.warnings}
    assert {
        "module_parse_error",
        "skipped_file_present",
        "unresolved_or_ambiguous_import",
    }.issubset(warning_codes)

    # Standalone JSON round-trip & re-validation pass
    payload = snap.model_dump_json()
    json.loads(payload)
    rehydrated = RepositorySnapshot.model_validate_json(payload)
    standalone_report = validate_repository_snapshot(rehydrated, raise_on_error=True)
    assert standalone_report.is_valid is True


def test_determinism_and_order_independence(tmp_path: Path):
    """Repeated builds and permuted injected scan inputs yield byte-for-byte identical JSON."""
    repo = tmp_path / "demo"
    _create_full_demo_repo(repo)
    _init_committed_repo(repo)

    snap1 = build_repository_snapshot(repo)
    snap2 = build_repository_snapshot(repo)
    assert snap1.model_dump_json() == snap2.model_dump_json()

    scan = RepositoryScanner().scan(repo)
    permuted_scan = scan.model_copy(
        update={
            "files": list(reversed(scan.files)),
            "python_modules": list(reversed(scan.python_modules)),
            "config_files": list(reversed(scan.config_files)),
        }
    )
    # Restore file_identities excluded during model_copy? No: model_copy preserves attributes, copy explicitly:
    permuted_scan.file_identities = dict(scan.file_identities)
    snap3 = build_repository_snapshot(repo, scan_result=permuted_scan)
    assert snap3.model_dump_json() == snap1.model_dump_json()


def test_injected_scan_result_and_git_metadata_validation(tmp_path: Path):
    """Verify cross-repo scan rejection, missing/extra identities, unreadable files, and GitMetadata checks."""
    repo_a = tmp_path / "repo_a"
    repo_b = tmp_path / "repo_b"
    repo_a.mkdir()
    repo_b.mkdir()
    (repo_a / "a.py").write_text("x = 1\n", encoding="utf-8")
    (repo_b / "b.py").write_text("y = 2\n", encoding="utf-8")

    scan_a = RepositoryScanner().scan(repo_a)
    scan_b = RepositoryScanner().scan(repo_b)

    # Cross-repo scan rejected
    with pytest.raises(SnapshotConsistencyError, match="does not match target repository"):
        build_repository_snapshot(repo_a, scan_result=scan_b)

    # Deserialized RepositoryScanResult (file_identities stripped via exclude=True) rejected
    deserialized_a = scan_a.model_validate_json(scan_a.model_dump_json())
    with pytest.raises(SnapshotConsistencyError, match="Missing scan identity"):
        build_repository_snapshot(repo_a, scan_result=deserialized_a)

    # Extra stray file_identity key rejected
    stray_scan = scan_a.model_copy(deep=True)
    stray_scan.file_identities = {
        **scan_a.file_identities,
        "other.py": next(iter(scan_a.file_identities.values())),
    }
    with pytest.raises(SnapshotConsistencyError, match="unexpected file_identities"):
        build_repository_snapshot(repo_a, scan_result=stray_scan)

    # Unreadable file omitted from file_identities succeeds with unreadable status + warning
    unreadable_scan = scan_a.model_copy(deep=True)
    unreadable_scan.files = [
        *scan_a.files,
        DiscoveredFile(
            path="locked.py",
            size_bytes=0,
            extension=".py",
            language="Python",
            is_binary=False,
            is_test_file=False,
            skipped_reason="unreadable",
        ),
    ]
    unreadable_scan.file_identities = dict(scan_a.file_identities)
    res_unreadable = KnowledgeGraphBuilder().build_with_report(repo_a, scan_result=unreadable_scan)
    fp_locked = next(fp for fp in res_unreadable.snapshot.file_fingerprints if fp.file_path == "locked.py")
    assert fp_locked.content_status == "unreadable"
    assert "skipped_file_present" in {w.code for w in res_unreadable.validation.warnings}

    # Invalid injected GitMetadata rejected
    bad_nogit = GitMetadata(
        is_git_repo=False,
        remote_url=None,
        default_branch=None,
        commit_sha="a" * 40,
        commit_or_dirty="nogit",
        is_dirty=None,
    )
    with pytest.raises(SnapshotConsistencyError, match="Inconsistent non-git GitMetadata"):
        build_repository_snapshot(repo_a, git_metadata=bad_nogit)

    bad_dirty = GitMetadata(
        is_git_repo=True,
        remote_url=None,
        default_branch=None,
        commit_sha="a" * 40,
        commit_or_dirty="a" * 40,
        is_dirty=True,
    )
    with pytest.raises(SnapshotConsistencyError, match="Inconsistent GitMetadata"):
        build_repository_snapshot(repo_a, git_metadata=bad_dirty)


def test_empty_non_python_dirty_and_nogit_repositories(tmp_path: Path):
    """Verify valid snapshot construction across empty, docs-only, dirty-git, and non-git repos."""
    # Empty directory (non-git)
    empty_repo = tmp_path / "empty"
    empty_repo.mkdir()
    empty_res = KnowledgeGraphBuilder().build_with_report(empty_repo)
    assert empty_res.validation.is_valid is True
    assert empty_res.snapshot.content_fingerprint == compute_content_fingerprint([])
    assert ":nogit:" in empty_res.snapshot.id
    assert {"empty_python_graph", "dirty_or_uncommitted_snapshot"} <= {
        w.code for w in empty_res.validation.warnings
    }

    # Docs-only repo
    docs_repo = tmp_path / "docs_only"
    (docs_repo / "docs").mkdir(parents=True)
    (docs_repo / "docs" / "guide.md").write_text("# Guide\n", encoding="utf-8")
    docs_snap = build_repository_snapshot(docs_repo)
    assert docs_snap.modules == []
    assert len(docs_snap.directories) == 1
    assert len(docs_snap.file_fingerprints) == 1

    # Dirty git repo
    git_repo = tmp_path / "dirty_git"
    git_repo.mkdir()
    (git_repo / "mod.py").write_text("x = 1\n", encoding="utf-8")
    commit_sha = _init_committed_repo(git_repo)
    (git_repo / "mod.py").write_text("x = 2\n", encoding="utf-8")
    dirty_res = KnowledgeGraphBuilder().build_with_report(git_repo)
    assert dirty_res.validation.is_valid is True
    assert dirty_res.snapshot.commit_sha == commit_sha
    assert ":dirty:" in dirty_res.snapshot.id
    assert "dirty_or_uncommitted_snapshot" in {w.code for w in dirty_res.validation.warnings}


def test_test_file_without_test_cases_warning_only(tmp_path: Path):
    """A test-named module containing zero test_case symbols emits warning but stays valid."""
    repo = tmp_path / "no_cases"
    (repo / "tests").mkdir(parents=True)
    (repo / "tests" / "test_helpers.py").write_text("def make_fixture_data():\n    return {}\n", encoding="utf-8")

    res = KnowledgeGraphBuilder().build_with_report(repo)
    assert res.validation.is_valid is True
    assert res.validation.errors == ()
    assert "test_file_without_test_cases" in {w.code for w in res.validation.warnings}


def test_validator_catches_all_hard_graph_invariant_violations(tmp_path: Path):
    """Corrupting any structural, provenance, ID, metadata, or parity invariant fails validation."""
    repo = tmp_path / "valid_base"
    _create_full_demo_repo(repo)
    _init_committed_repo(repo)
    base = build_repository_snapshot(repo)

    def assert_fails(corrupted: RepositorySnapshot, expected_code: str) -> None:
        report = validate_repository_snapshot(corrupted, raise_on_error=False)
        assert report.is_valid is False, f"Expected error {expected_code}, got valid snapshot"
        assert expected_code in {e.code for e in report.errors}, (
            f"Expected code {expected_code!r} in {[e.code for e in report.errors]}"
        )
        with pytest.raises(GraphValidationError):
            validate_repository_snapshot(corrupted, raise_on_error=True)

    # 1. content_fingerprint mismatch & invalid_snapshot_id
    assert_fails(
        base.model_copy(update={"content_fingerprint": "0" * 64}),
        "content_fingerprint_mismatch",
    )
    assert_fails(base.model_copy(update={"id": "snap:bad"}), "invalid_snapshot_id")

    # 2. Duplicate entity ID & repo ownership mismatch
    bad_dir = base.directories[0].model_copy(update={"id": base.modules[0].id})
    assert_fails(base.model_copy(update={"directories": [bad_dir, *base.directories[1:]]}), "duplicate_entity_id")

    wrong_repo_mod = base.modules[0].model_copy(update={"repo_id": "repo:local:other"})
    assert_fails(base.model_copy(update={"modules": [wrong_repo_mod, *base.modules[1:]]}), "repo_ownership_mismatch")

    # 3. Missing fingerprint & status mismatch & manifest/module overlap
    assert_fails(base.model_copy(update={"file_fingerprints": base.file_fingerprints[:-1]}), "missing_file_fingerprints")
    bad_fp = base.file_fingerprints[0].model_copy(update={"content_status": "unreadable", "file_sha256": None})
    assert_fails(base.model_copy(update={"file_fingerprints": [bad_fp, *base.file_fingerprints[1:]]}), "fingerprint_status_mismatch")

    setup_cfg = next(c for c in base.configurations if c.file_path == "setup.py")
    overlap_mod = ModuleEntity(
        id="mod:overlap:setup.py",
        repo_id=base.repository.id,
        file_path="setup.py",
        module_name="setup",
        language="Python",
        size_bytes=10,
        is_test_file=False,
        provenance=base.modules[0].provenance.model_copy(update={"source_file": "setup.py"}),
    )
    assert_fails(base.model_copy(update={"modules": sorted([*base.modules, overlap_mod], key=lambda m: m.file_path)}), "manifest_module_overlap")

    # 4. Directory cycle & Symbol cross-module/cycle
    cyc_dir = base.directories[0].model_copy(update={"parent_dir_id": base.directories[0].id})
    assert_fails(base.model_copy(update={"directories": [cyc_dir, *base.directories[1:]]}), "directory_parent_cycle")

    other_mod = next(m for m in base.modules if m.file_path == "app/other.py")
    bad_sym = base.symbols[0].model_copy(update={"parent_symbol_id": base.symbols[0].id})
    assert_fails(base.model_copy(update={"symbols": [bad_sym, *base.symbols[1:]]}), "symbol_parent_cycle")
    bad_sym_mod = base.symbols[0].model_copy(update={"module_id": other_mod.id})
    assert_fails(base.model_copy(update={"symbols": [bad_sym_mod, *base.symbols[1:]]}), "defines_module_mismatch")

    # 5. Dangling supporting_fact_id & INFERENCE ID inside supporting_fact_ids
    fw = base.frameworks[0]
    bad_fw = fw.model_copy(
        update={"provenance": fw.provenance.model_copy(update={"supporting_fact_ids": ["fact:missing"]})}
    )
    assert_fails(base.model_copy(update={"frameworks": [bad_fw, *base.frameworks[1:]]}), "invalid_supporting_fact_id")
    inf_fw = fw.model_copy(
        update={"provenance": fw.provenance.model_copy(update={"supporting_fact_ids": [fw.id]})}
    )
    assert_fails(base.model_copy(update={"frameworks": [inf_fw, *base.frameworks[1:]]}), "invalid_supporting_fact_id")

    # 6. Dangling edge endpoint, duplicate edge, & missing parity edges
    dangling_edge = KnowledgeEdge(
        id=make_edge_id("USES_FRAMEWORK", base.repository.id, "fw:missing"),
        source_id=base.repository.id,
        target_id="fw:missing",
        relation_type="USES_FRAMEWORK",
        metadata={},
        provenance=fw.provenance,
    )
    assert_fails(base.model_copy(update={"edges": sorted([*base.edges, dangling_edge], key=lambda e: e.id)}), "dangling_edge_endpoint")
    assert_fails(base.model_copy(update={"edges": sorted([*base.edges, base.edges[0]], key=lambda e: e.id)}), "duplicate_edge_id")
    without_defines = [e for e in base.edges if e.relation_type != "DEFINES"]
    assert_fails(base.model_copy(update={"edges": without_defines}), "missing_defines_edge")

    # 7. IMPORTS filtered bindings corruption
    imp_edge_idx = next(i for i, e in enumerate(base.edges) if e.relation_type == "IMPORTS" and len(e.metadata["bindings"]) > 1)
    imp_edge = base.edges[imp_edge_idx]
    filtered_meta = {**imp_edge.metadata, "bindings": [imp_edge.metadata["bindings"][0]]}
    bad_imp_edge = imp_edge.model_copy(update={"metadata": filtered_meta})
    corrupt_edges = list(base.edges)
    corrupt_edges[imp_edge_idx] = bad_imp_edge
    assert_fails(base.model_copy(update={"edges": corrupt_edges}), "invalid_imports_metadata")

    # 8. TESTS edge invalid evidence_type vs target (import_only -> Symbol) & unsorted evidence
    tests_sym_idx = next(
        i for i, e in enumerate(base.edges) if e.relation_type == "TESTS" and e.target_id.startswith("sym:")
    )
    tests_sym_edge = base.edges[tests_sym_idx]
    orig_rec = tests_sym_edge.metadata["evidence_records"][0]
    bad_rec = TestEvidenceRecord(
        evidence_type="import_only",
        import_observation_id=orig_rec.import_observation_id,
        rule="test_import_only_match",
        confidence="low",
        supporting_fact_ids=[tests_sym_edge.source_id, orig_rec.import_observation_id, tests_sym_edge.target_id],
    )
    bad_tests_edge = tests_sym_edge.model_copy(update={"metadata": {"evidence_records": [bad_rec]}})
    corrupt_tests_edges = list(base.edges)
    corrupt_tests_edges[tests_sym_idx] = bad_tests_edge
    assert_fails(base.model_copy(update={"edges": corrupt_tests_edges}), "invalid_test_evidence_target")

    # 9. Non-deterministic ordering (reversed directories, and interleaved symbols across modules)
    assert_fails(base.model_copy(update={"directories": list(reversed(base.directories))}), "non_deterministic_ordering")

    calc_syms = [s for s in base.symbols if s.module_id == next(m for m in base.modules if m.file_path == "app/calc.py").id]
    test_syms = [s for s in base.symbols if s.module_id == next(m for m in base.modules if m.file_path == "tests/test_calc.py").id]
    if calc_syms and test_syms:
        interleaved = [calc_syms[0], test_syms[0], *calc_syms[1:], *test_syms[1:]]
        assert_fails(base.model_copy(update={"symbols": interleaved}), "non_deterministic_ordering")

    # 10. Verify unknown non-None skipped_reason maps deterministically to "unreadable" without false mismatch error
    alt_inv = [
        df.model_copy(update={"skipped_reason": "custom_skip"}) if df.path == "logo.bin" else df
        for df in base.file_inventory
    ]
    alt_fps = [
        fp.model_copy(update={"content_status": "unreadable"}) if fp.file_path == "logo.bin" else fp
        for fp in base.file_fingerprints
    ]
    alt_fp_hash = compute_content_fingerprint(alt_fps)
    alt_snap_id = make_snapshot_id(
        base.repository.id,
        base.commit_sha or "nogit",
        alt_fp_hash,
        base.schema_version,
        base.scanner_version,
    )
    alt_snap = base.model_copy(
        update={
            "id": alt_snap_id,
            "content_fingerprint": alt_fp_hash,
            "file_inventory": alt_inv,
            "file_fingerprints": alt_fps,
        }
    )
    alt_report = validate_repository_snapshot(alt_snap, raise_on_error=True)
    assert alt_report.is_valid is True
    assert setup_cfg.file_path == "setup.py"


def test_validator_catches_edge_parity_provenance_and_resolution_errors(tmp_path: Path):
    """Cover remaining parity, edge metadata/provenance, TESTS evidence, and ImportResolution errors."""
    repo = tmp_path / "parity_repo"
    _create_full_demo_repo(repo)
    _init_committed_repo(repo)
    base = build_repository_snapshot(repo)

    def assert_fails(corrupted: RepositorySnapshot, expected_code: str) -> None:
        report = validate_repository_snapshot(corrupted, raise_on_error=False)
        assert report.is_valid is False
        assert expected_code in {e.code for e in report.errors}, (
            f"Expected {expected_code!r} in {[e.code for e in report.errors]}"
        )

    # Provenance commit_sha / scanner_version mismatch
    bad_prov_mod = base.modules[0].model_copy(
        update={"provenance": base.modules[0].provenance.model_copy(update={"scanner_version": "9.9.9"})}
    )
    assert_fails(
        base.model_copy(update={"modules": [bad_prov_mod, *base.modules[1:]]}),
        "provenance_scanner_version_mismatch",
    )

    # CONTAINS & DECLARES & USES_FRAMEWORK & IMPORTS parity missing edge checks
    assert_fails(
        base.model_copy(update={"edges": [e for e in base.edges if e.relation_type != "CONTAINS"]}),
        "missing_contains_edge",
    )
    assert_fails(
        base.model_copy(update={"edges": [e for e in base.edges if e.relation_type != "DECLARES"]}),
        "missing_declares_edge",
    )
    assert_fails(
        base.model_copy(update={"edges": [e for e in base.edges if e.relation_type != "USES_FRAMEWORK"]}),
        "missing_uses_framework_edge",
    )
    assert_fails(
        base.model_copy(update={"edges": [e for e in base.edges if e.relation_type != "IMPORTS"]}),
        "missing_imports_edge",
    )

    # USES_FRAMEWORK non-empty metadata & IMPORTS provenance rule mismatch
    fw_idx = next(i for i, e in enumerate(base.edges) if e.relation_type == "USES_FRAMEWORK")
    bad_fw_edge = base.edges[fw_idx].model_copy(update={"metadata": {"extra": 1}})
    edges_copy = list(base.edges)
    edges_copy[fw_idx] = bad_fw_edge
    assert_fails(base.model_copy(update={"edges": edges_copy}), "invalid_uses_framework_metadata")

    imp_idx = next(i for i, e in enumerate(base.edges) if e.relation_type == "IMPORTS")
    bad_imp_prov = base.edges[imp_idx].model_copy(
        update={"provenance": base.edges[imp_idx].provenance.model_copy(update={"rule": "wrong_rule"})}
    )
    edges_copy = list(base.edges)
    edges_copy[imp_idx] = bad_imp_prov
    assert_fails(base.model_copy(update={"edges": edges_copy}), "invalid_imports_provenance")

    # TESTS call_and_import targeting a ModuleEntity & mismatched provenance confidence
    tests_mod_idx = next(
        i for i, e in enumerate(base.edges) if e.relation_type == "TESTS" and e.target_id.startswith("mod:")
    )
    t_mod_edge = base.edges[tests_mod_idx]
    t_rec = t_mod_edge.metadata["evidence_records"][0]
    bad_call_rec = TestEvidenceRecord(
        evidence_type="call_and_import",
        import_observation_id=t_rec.import_observation_id,
        rule="test_ast_call_match",
        confidence="high",
        supporting_fact_ids=[t_mod_edge.source_id, t_rec.import_observation_id, t_mod_edge.target_id],
    )
    edges_copy = list(base.edges)
    edges_copy[tests_mod_idx] = t_mod_edge.model_copy(update={"metadata": {"evidence_records": [bad_call_rec]}})
    assert_fails(base.model_copy(update={"edges": edges_copy}), "invalid_test_evidence_target")

    # TESTS source symbol lacking 'test_case' role
    non_test_sym = next(s for s in base.symbols if "test_case" not in s.roles)
    non_test_edge = KnowledgeEdge(
        id=make_edge_id("TESTS", non_test_sym.id, base.modules[0].id),
        source_id=non_test_sym.id,
        target_id=base.modules[0].id,
        relation_type="TESTS",
        metadata={"evidence_records": [bad_call_rec.model_copy(update={"evidence_type": "import_only", "confidence": "low", "rule": "test_import_only_match", "supporting_fact_ids": [non_test_sym.id, t_rec.import_observation_id, base.modules[0].id]})]},
        provenance=t_mod_edge.provenance,
    )
    assert_fails(
        base.model_copy(update={"edges": sorted([*base.edges, non_test_edge], key=lambda e: e.id)}),
        "tests_edge_source_not_test_case",
    )

    # ImportResolution bad local_name & dangling observation_id
    bad_res_local = base.import_resolutions[0].model_copy(update={"local_name": "__wrong__"})
    assert_fails(
        base.model_copy(update={"import_resolutions": [bad_res_local, *base.import_resolutions[1:]]}),
        "resolution_local_name_mismatch",
    )
    bad_res_obs = base.import_resolutions[0].model_copy(update={"observation_id": "imp:missing:L1:0"})
    assert_fails(
        base.model_copy(update={"import_resolutions": [bad_res_obs, *base.import_resolutions[1:]]}),
        "dangling_import_observation",
    )


def test_import_resolution_coverage_non_empty_tests_evidence_and_intra_module_symbol_order(
    tmp_path: Path,
):
    """Verify exact ImportResolution coverage, non-empty TESTS evidence, and intra-module AST symbol preorder."""
    repo = tmp_path / "strict_checks"
    (repo / "app").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "pyproject.toml").write_text(
        '[project]\nname = "strict"\ndependencies = ["scikit-learn>=1.4", "pillow>=10.0"]\n',
        encoding="utf-8",
    )
    (repo / "app" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "app" / "core.py").write_text(
        "import os\n"
        "import sklearn, PIL\n"
        "import undeclared_mod\n"
        "\n"
        "class Widget:\n"
        "    def run(self):\n"
        "        def nested_helper():\n"
        "            return 1\n"
        "        return nested_helper()\n"
        "\n"
        "    class InnerMeta:\n"
        "        pass\n"
        "\n"
        "def top_fn():\n"
        "    return 2\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_core.py").write_text(
        "from app.core import Widget\n"
        "\n"
        "def test_widget():\n"
        "    Widget()\n",
        encoding="utf-8",
    )

    # Valid snapshot containing stdlib (os) and unresolved (undeclared_mod) resolutions passes cleanly
    base = build_repository_snapshot(repo)
    assert any(r.target_kind == "stdlib" for r in base.import_resolutions)
    assert any(r.target_kind == "unresolved" for r in base.import_resolutions)
    assert validate_repository_snapshot(base, raise_on_error=True).is_valid is True

    def assert_fails(corrupted: RepositorySnapshot, expected_code: str) -> None:
        report = validate_repository_snapshot(corrupted, raise_on_error=False)
        assert report.is_valid is False
        assert expected_code in {e.code for e in report.errors}, (
            f"Expected {expected_code!r} in {[e.code for e in report.errors]}"
        )

    # 1a. Remove one resolution from multi-binding `import sklearn, PIL` -> fails missing_import_resolution
    core_mod = next(m for m in base.modules if m.file_path == "app/core.py")
    multi_obs = next(o for o in core_mod.import_observations if o.line_number == 2)
    pil_res = next(
        r
        for r in base.import_resolutions
        if r.observation_id == multi_obs.id and r.binding_ordinal == 1
    )
    without_pil_res = [r for r in base.import_resolutions if r.resolution_id != pil_res.resolution_id]
    assert_fails(
        base.model_copy(update={"import_resolutions": without_pil_res}),
        "missing_import_resolution",
    )

    # 1b. Remove BOTH PIL's resolution AND its associated IMPORTS edge -> still fails missing_import_resolution
    pil_edge_id = make_edge_id("IMPORTS", core_mod.id, pil_res.target_id, observation_id=multi_obs.id)
    without_pil_res_and_edge = [e for e in base.edges if e.id != pil_edge_id]
    assert_fails(
        base.model_copy(
            update={
                "import_resolutions": without_pil_res,
                "edges": without_pil_res_and_edge,
            }
        ),
        "missing_import_resolution",
    )

    # 2. TESTS edge with empty or missing evidence_records fails validation
    tests_idx = next(i for i, e in enumerate(base.edges) if e.relation_type == "TESTS")
    tests_edge = base.edges[tests_idx]

    empty_ev_edges = list(base.edges)
    empty_ev_edges[tests_idx] = tests_edge.model_copy(update={"metadata": {"evidence_records": []}})
    assert_fails(base.model_copy(update={"edges": empty_ev_edges}), "missing_test_evidence_records")

    missing_ev_edges = list(base.edges)
    missing_ev_edges[tests_idx] = tests_edge.model_copy(update={"metadata": {}})
    assert_fails(base.model_copy(update={"edges": missing_ev_edges}), "missing_test_evidence_records")

    # 3. Intra-module AST symbol preorder check catches swapped nested/sibling symbols in same module
    core_indices = [i for i, s in enumerate(base.symbols) if s.module_id == core_mod.id]
    assert len(core_indices) >= 4
    reordered_syms = list(base.symbols)
    first_i, last_i = core_indices[0], core_indices[-1]
    reordered_syms[first_i], reordered_syms[last_i] = reordered_syms[last_i], reordered_syms[first_i]
    assert_fails(
        base.model_copy(update={"symbols": reordered_syms}),
        "non_deterministic_ordering",
    )

    # Swapping nested child (`nested_helper`) before parent method (`run`) within the same module fails too
    core_syms = [base.symbols[i] for i in core_indices]
    run_pos = next(i for i in core_indices if base.symbols[i].name == "run")
    nested_pos = next(i for i in core_indices if base.symbols[i].name == "nested_helper")
    assert run_pos < nested_pos and len(core_syms) == 5
    swapped_nested = list(base.symbols)
    swapped_nested[run_pos], swapped_nested[nested_pos] = swapped_nested[nested_pos], swapped_nested[run_pos]
    assert_fails(
        base.model_copy(update={"symbols": swapped_nested}),
        "non_deterministic_ordering",
    )
