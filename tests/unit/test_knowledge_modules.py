"""Unit tests for M2B.2c ModuleEntity, SymbolEntity, ImportObservation, and CONTAINS/DEFINES."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from app.knowledge.configs import build_configurations_and_dependencies
from app.knowledge.fingerprints import (
    SnapshotConsistencyError,
    build_directory_hierarchy,
    build_repository_entity,
    extract_git_metadata,
)
from app.knowledge.modules import build_modules_and_symbols
from app.repository_scanner.models import DiscoveredFile, PythonModuleInfo, ScanConfig
from app.repository_scanner.scanner import RepositoryScanner


def _run_m2b2a_to_c(repo: Path, scan_config: ScanConfig | None = None):
    scan = RepositoryScanner(scan_config).scan(repo)
    git_meta = extract_git_metadata(repo)
    repo_entity = build_repository_entity(repo, scan, git_meta)
    dirs, _ = build_directory_hierarchy(repo_entity, scan.files, commit_sha=git_meta.commit_sha)
    configs, _, _ = build_configurations_and_dependencies(
        repository=repo_entity,
        directories=dirs,
        config_files=scan.config_files,
        commit_sha=git_meta.commit_sha,
    )
    excluded_manifests = {c.file_path for c in configs}
    modules, symbols, mod_edges = build_modules_and_symbols(
        repository=repo_entity,
        directories=dirs,
        discovered_files=scan.files,
        python_modules=scan.python_modules,
        excluded_manifest_paths=excluded_manifests,
        commit_sha=git_meta.commit_sha,
    )
    return scan, repo_entity, dirs, configs, modules, symbols, mod_edges


def test_modules_nested_init_namespace_and_setup_py_excluded(tmp_path: Path):
    """Verify module_name, __init__.py, namespace packages, setup.py exclusion, and CONTAINS."""
    (tmp_path / "setup.py").write_text(
        "from setuptools import setup\nsetup(name='pkg', install_requires=[])\n",
        encoding="utf-8",
    )
    (tmp_path / "root_mod.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "__init__.py").write_text('"""pkg init."""\n', encoding="utf-8")
    (tmp_path / "ns" / "sub").mkdir(parents=True)
    (tmp_path / "ns" / "sub" / "worker.py").write_text("def run(): pass\n", encoding="utf-8")

    _, repo_entity, dirs, configs, modules, _, edges = _run_m2b2a_to_c(tmp_path)
    assert [c.file_path for c in configs] == ["setup.py"]

    mod_by_path = {m.file_path: m for m in modules}
    assert sorted(mod_by_path.keys()) == [
        "ns/sub/worker.py",
        "pkg/__init__.py",
        "root_mod.py",
    ]
    assert "setup.py" not in mod_by_path

    assert mod_by_path["root_mod.py"].module_name == "root_mod"
    assert mod_by_path["root_mod.py"].directory_id is None
    assert mod_by_path["pkg/__init__.py"].module_name == "pkg"
    assert mod_by_path["ns/sub/worker.py"].module_name == "ns.sub.worker"

    dir_by_path = {d.path: d for d in dirs}
    assert mod_by_path["pkg/__init__.py"].directory_id == dir_by_path["pkg"].id
    assert mod_by_path["ns/sub/worker.py"].directory_id == dir_by_path["ns/sub"].id

    contains_edges = {e.target_id: e for e in edges if e.relation_type == "CONTAINS"}
    assert contains_edges[mod_by_path["root_mod.py"].id].source_id == repo_entity.id
    assert contains_edges[mod_by_path["ns/sub/worker.py"].id].source_id == dir_by_path["ns/sub"].id
    assert contains_edges[mod_by_path["root_mod.py"].id].provenance.extraction_method == "file_discovery"

    # Only CONTAINS and DEFINES edges may be emitted in M2B.2c
    assert {e.relation_type for e in edges} <= {"CONTAINS", "DEFINES"}


def test_parse_errors_skipped_files_and_provenance_methods(tmp_path: Path):
    """Verify SyntaxError vs OSError provenance methods and skipped file exclusion."""
    (tmp_path / "valid.py").write_text("def ok():\n    return 1\n", encoding="utf-8")
    (tmp_path / "broken.py").write_text("def broken(:\n", encoding="utf-8")
    (tmp_path / "big.py").write_text("x = 1\n" * 50, encoding="utf-8")
    (tmp_path / "bin_mod.py").write_bytes(b"\x00\x01\x02")
    locked = tmp_path / "locked.py"
    locked.write_text("x = 1\n", encoding="utf-8")
    os.chmod(locked, 0o000)

    try:
        cfg = ScanConfig(max_file_size_bytes=80)
        scan = RepositoryScanner(cfg).scan(tmp_path)
        git_meta = extract_git_metadata(tmp_path)
        repo_entity = build_repository_entity(tmp_path, scan, git_meta)
        dirs, _ = build_directory_hierarchy(repo_entity, scan.files)

        # Simulate a post-discovery OSError/PermissionError parser result while remaining non-skipped
        injected_files = [
            *scan.files,
            DiscoveredFile(
                path="post_err.py",
                size_bytes=10,
                extension=".py",
                language="Python",
                skipped_reason=None,
            ),
        ]
        injected_mods = [
            *scan.python_modules,
            PythonModuleInfo(
                file_path="post_err.py",
                module_name="post_err",
                parse_error="PermissionError: [Errno 13] Permission denied",
                line_count=0,
            ),
        ]

        modules, symbols, edges = build_modules_and_symbols(
            repository=repo_entity,
            directories=dirs,
            discovered_files=injected_files,
            python_modules=injected_mods,
            commit_sha=git_meta.commit_sha,
        )

        mod_by_path = {m.file_path: m for m in modules}
        assert sorted(mod_by_path.keys()) == ["broken.py", "post_err.py", "valid.py"]

        assert mod_by_path["valid.py"].provenance.extraction_method == "ast_parser"
        assert mod_by_path["broken.py"].parse_error is not None
        assert mod_by_path["broken.py"].parse_error.startswith("SyntaxError:")
        assert mod_by_path["broken.py"].provenance.extraction_method == "ast_parser"
        assert mod_by_path["broken.py"].import_observations == []

        assert mod_by_path["post_err.py"].parse_error == "PermissionError: [Errno 13] Permission denied"
        assert mod_by_path["post_err.py"].provenance.extraction_method == "file_discovery"

        # Skipped files are omitted
        assert "big.py" not in mod_by_path
        assert "bin_mod.py" not in mod_by_path
        if os.geteuid() != 0:
            assert "locked.py" not in mod_by_path

        # Only valid.py emits symbols / DEFINES edges
        assert [s.qualified_name for s in symbols] == ["ok"]
        assert {e.relation_type for e in edges} == {"CONTAINS", "DEFINES"}
    finally:
        os.chmod(locked, 0o644)


def test_consistency_checks_missing_and_duplicate_inputs(tmp_path: Path):
    """Verify SnapshotConsistencyError on duplicate/missing inputs and extra parser results ignored."""
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "setup.py").write_text("from setuptools import setup\nsetup(name='a')\n", encoding="utf-8")

    scan = RepositoryScanner().scan(tmp_path)
    repo_entity = build_repository_entity(tmp_path, scan, extract_git_metadata(tmp_path))
    dirs, _ = build_directory_hierarchy(repo_entity, scan.files)

    # Extra parser result not in discovered_files is ignored safely
    extra_mods = [
        *scan.python_modules,
        PythonModuleInfo(file_path="ghost.py", module_name="ghost", line_count=1),
    ]
    modules, _, _ = build_modules_and_symbols(
        repository=repo_entity,
        directories=dirs,
        discovered_files=scan.files,
        python_modules=extra_mods,
        excluded_manifest_paths={"setup.py"},
    )
    assert [m.file_path for m in modules] == ["a.py"]

    # Missing parser result for eligible discovered file
    with pytest.raises(SnapshotConsistencyError, match="no matching PythonModuleInfo"):
        build_modules_and_symbols(
            repository=repo_entity,
            directories=dirs,
            discovered_files=scan.files,
            python_modules=[],
            excluded_manifest_paths={"setup.py"},
        )

    # Duplicate parser PythonModuleInfo path
    with pytest.raises(SnapshotConsistencyError, match="Duplicate parser"):
        build_modules_and_symbols(
            repository=repo_entity,
            directories=dirs,
            discovered_files=scan.files,
            python_modules=[scan.python_modules[0], scan.python_modules[0]],
            excluded_manifest_paths={"setup.py"},
        )

    # Duplicate eligible discovered file path
    eligible_df = [df for df in scan.files if df.path == "a.py"][0]
    with pytest.raises(SnapshotConsistencyError, match="Duplicate eligible"):
        build_modules_and_symbols(
            repository=repo_entity,
            directories=dirs,
            discovered_files=[eligible_df, eligible_df],
            python_modules=scan.python_modules,
            excluded_manifest_paths={"setup.py"},
        )

    # Missing parent DirectoryEntity for nested module
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "sub.py").write_text("y = 2\n", encoding="utf-8")
    scan_nested = RepositoryScanner().scan(tmp_path)
    with pytest.raises(ValueError, match="Missing parent DirectoryEntity"):
        build_modules_and_symbols(
            repository=repo_entity,
            directories=[],
            discovered_files=scan_nested.files,
            python_modules=scan_nested.python_modules,
            excluded_manifest_paths={"setup.py"},
        )


def test_symbol_source_ordering_nesting_duplicates_and_defines(tmp_path: Path):
    """Verify source declaration ordering, nested symbols, duplicate IDs, and DEFINES edges."""
    (tmp_path / "syms.py").write_text(
        "def first_fn():\n"
        "    def inner_fn():\n"
        "        return 1\n"
        "    return inner_fn\n"
        "\n"
        "class Outer:\n"
        "    def m_first(self):\n"
        "        def nested_in_method():\n"
        "            pass\n"
        "    class Inner:\n"
        "        def inner_m(self):\n"
        "            pass\n"
        "    def m_second(self):\n"
        "        pass\n"
        "\n"
        "if True:\n"
        "    pass\n"
        "\n"
        "def dup_fn():\n"
        "    return 'a'\n"
        "\n"
        "def dup_fn():\n"
        "    return 'b'\n",
        encoding="utf-8",
    )

    _, _, _, _, modules, symbols, edges = _run_m2b2a_to_c(tmp_path)
    assert len(modules) == 1

    # Reconstructed declaration order interleaves top-level functions and classes by start_line
    assert [(s.qualified_name, s.kind) for s in symbols] == [
        ("first_fn", "function"),
        ("first_fn.inner_fn", "nested_function"),
        ("Outer", "class"),
        ("Outer.m_first", "method"),
        ("Outer.m_first.nested_in_method", "nested_function"),
        ("Outer.Inner", "nested_class"),
        ("Outer.Inner.inner_m", "method"),
        ("Outer.m_second", "method"),
        ("dup_fn", "function"),
        ("dup_fn", "function"),
    ]

    dup_syms = [s for s in symbols if s.qualified_name == "dup_fn"]
    assert len(dup_syms) == 2
    assert dup_syms[0].id.endswith("#dup_fn")
    assert dup_syms[1].id.endswith("#dup_fn@2")

    sym_by_id = {s.id: s for s in symbols}
    outer_sym = [s for s in symbols if s.qualified_name == "Outer"][0]
    inner_sym = [s for s in symbols if s.qualified_name == "Outer.Inner"][0]
    assert inner_sym.parent_symbol_id == outer_sym.id
    assert [s for s in symbols if s.qualified_name == "Outer.Inner.inner_m"][0].parent_symbol_id == inner_sym.id

    defines_edges = [e for e in edges if e.relation_type == "DEFINES"]
    assert len(defines_edges) == len(symbols)
    assert {e.target_id for e in defines_edges} == set(sym_by_id.keys())
    for edge in defines_edges:
        assert edge.source_id == modules[0].id
        assert edge.provenance.extraction_method == "ast_parser"
        assert edge.provenance.start_line == sym_by_id[edge.target_id].start_line


def test_import_observations_lossless_bindings_and_same_line_ordinals(tmp_path: Path):
    """Verify 1-based line numbers, 0-based same-line ordinals, relative and wildcard imports."""
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "mod.py").write_text(
        "import os.path\n"
        "from pkg import a, a as b\n"
        "from . import helper\n"
        "import z; import a\n"
        "from ..top import *\n",
        encoding="utf-8",
    )

    _, _, _, _, modules, _, _ = _run_m2b2a_to_c(tmp_path)
    obs = modules[0].import_observations
    assert [(o.line_number, o.id.split(":")[-2:], o.is_from_import, o.level) for o in obs] == [
        (1, ["L1", "0"], False, 0),
        (2, ["L2", "0"], True, 0),
        (3, ["L3", "0"], True, 1),
        (4, ["L4", "0"], False, 0),
        (4, ["L4", "1"], False, 0),
        (5, ["L5", "0"], True, 2),
    ]
    assert [(b.binding_ordinal, b.imported_name, b.local_alias) for b in obs[1].bindings] == [
        (0, "a", None),
        (1, "a", "b"),
    ]
    assert obs[3].bindings[0].imported_name == "z"
    assert obs[4].bindings[0].imported_name == "a"
    assert obs[5].bindings[0].imported_name == "*"


def test_role_classification_and_test_framework_rules(tmp_path: Path):
    """Verify pytest, unittest, mock exclusion, fixtures, helpers, and production symbols."""
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "testing_helpers.py").write_text(
        "def test_connection():\n    return True\n"
        "class TestRunner:\n"
        "    def test_step(self):\n        pass\n",
        encoding="utf-8",
    )

    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_pytest_cases.py").write_text(
        "import pytest as p\n"
        "from pytest import fixture as f\n"
        "from unittest.mock import MagicMock\n"
        "\n"
        "@f()\n"
        "def my_fix():\n    return MagicMock()\n"
        "\n"
        "@p.fixture(scope='module')\n"
        "def test_dual_role():\n    return 1\n"
        "\n"
        "def make_user():\n    return {}\n"
        "\n"
        "def test_top():\n"
        "    def test_nested_ignored():\n        pass\n"
        "    pass\n"
        "\n"
        "class TestSuite:\n"
        "    def test_method(self):\n        pass\n"
        "    class TestNested:\n"
        "        def test_inside_nested(self):\n            pass\n"
        "\n"
        "class TestWithInit:\n"
        "    def __init__(self):\n        pass\n"
        "    def test_skipped(self):\n        pass\n"
        "\n"
        "class TestWithNew:\n"
        "    def __new__(cls):\n        return super().__new__(cls)\n"
        "    def test_skipped_new(self):\n        pass\n",
        encoding="utf-8",
    )

    (tmp_path / "tests" / "test_unittest_cases.py").write_text(
        "import unittest as u\n"
        "from unittest import IsolatedAsyncioTestCase as IAC\n"
        "\n"
        "class MySuite(u.TestCase):\n"
        "    def test_sync(self):\n        pass\n"
        "    class NestedUT(u.TestCase):\n"
        "        def test_nested_ut(self):\n            pass\n"
        "\n"
        "class AsyncSuite(IAC):\n"
        "    async def test_async(self):\n        pass\n",
        encoding="utf-8",
    )

    (tmp_path / "tests" / "test_fake_and_unimported.py").write_text(
        "from unittest import mock\n"
        "\n"
        "def fixture(fn):\n    return fn\n"
        "\n"
        "@fixture\n"
        "def plain_decorated():\n    return 1\n"
        "\n"
        "class FakeTestCase:\n"
        "    def test_unverified(self):\n        pass\n"
        "\n"
        "def helper_only():\n    pass\n",
        encoding="utf-8",
    )

    (tmp_path / "tests" / "test_fixtures_only.py").write_text(
        "import pytest\n"
        "@pytest.fixture\n"
        "def client():\n    return object()\n",
        encoding="utf-8",
    )

    (tmp_path / "tests" / "test_mixed.py").write_text(
        "import pytest\n"
        "from unittest import TestCase as TC\n"
        "class UT(TC):\n"
        "    def test_ut(self):\n        pass\n"
        "def test_pt():\n    pass\n",
        encoding="utf-8",
    )

    _, _, _, _, modules, symbols, _ = _run_m2b2a_to_c(tmp_path)
    mod_by_path = {m.file_path: m for m in modules}
    sym_roles = {(m_id, s.qualified_name): s.roles for s in symbols for m_id in [s.module_id]}

    # 1. Production file: zero roles regardless of names
    prod_id = mod_by_path["app/testing_helpers.py"].id
    assert mod_by_path["app/testing_helpers.py"].test_framework is None
    assert sym_roles[(prod_id, "test_connection")] == []
    assert sym_roles[(prod_id, "TestRunner.test_step")] == []

    # 2. Pytest file with unittest.mock import -> test_framework == "pytest"
    pt_id = mod_by_path["tests/test_pytest_cases.py"].id
    assert mod_by_path["tests/test_pytest_cases.py"].test_framework == "pytest"
    assert sym_roles[(pt_id, "my_fix")] == ["test_fixture"]
    assert sym_roles[(pt_id, "test_dual_role")] == ["test_case", "test_fixture"]
    assert sym_roles[(pt_id, "make_user")] == []
    assert sym_roles[(pt_id, "test_top")] == ["test_case"]
    assert sym_roles[(pt_id, "test_top.test_nested_ignored")] == []
    assert sym_roles[(pt_id, "TestSuite")] == []
    assert sym_roles[(pt_id, "TestSuite.test_method")] == ["test_case"]
    assert sym_roles[(pt_id, "TestSuite.TestNested.test_inside_nested")] == []
    assert sym_roles[(pt_id, "TestWithInit.test_skipped")] == []
    assert sym_roles[(pt_id, "TestWithNew.test_skipped_new")] == []

    # 3. Unittest file -> test_framework == "unittest"
    ut_id = mod_by_path["tests/test_unittest_cases.py"].id
    assert mod_by_path["tests/test_unittest_cases.py"].test_framework == "unittest"
    assert sym_roles[(ut_id, "MySuite")] == []
    assert sym_roles[(ut_id, "MySuite.test_sync")] == ["test_case"]
    assert sym_roles[(ut_id, "MySuite.NestedUT.test_nested_ut")] == []
    assert sym_roles[(ut_id, "AsyncSuite.test_async")] == ["test_case"]

    # 4. Unimported @fixture, FakeTestCase, unittest.mock without test_case -> None & []
    fake_id = mod_by_path["tests/test_fake_and_unimported.py"].id
    assert mod_by_path["tests/test_fake_and_unimported.py"].test_framework is None
    assert sym_roles[(fake_id, "plain_decorated")] == []
    assert sym_roles[(fake_id, "FakeTestCase.test_unverified")] == []
    assert sym_roles[(fake_id, "helper_only")] == []

    # 5. Fixtures without test functions -> "pytest"
    assert mod_by_path["tests/test_fixtures_only.py"].test_framework == "pytest"

    # 6. Mixed pytest + unittest -> deterministic "pytest"
    assert mod_by_path["tests/test_mixed.py"].test_framework == "pytest"


def test_modules_and_symbols_deterministic_across_repeated_runs(tmp_path: Path):
    """Verify repeated runs produce byte-identical JSON serialization."""
    (tmp_path / "mod.py").write_text("import os\ndef f(x: int) -> int:\n    return x\n", encoding="utf-8")

    _, _, _, _, m1, s1, e1 = _run_m2b2a_to_c(tmp_path)
    _, _, _, _, m2, s2, e2 = _run_m2b2a_to_c(tmp_path)

    assert [m.model_dump_json() for m in m1] == [m.model_dump_json() for m in m2]
    assert [s.model_dump_json() for s in s1] == [s.model_dump_json() for s in s2]
    assert [e.model_dump_json() for e in e1] == [e.model_dump_json() for e in e2]
    json.dumps([s.model_dump(mode="json") for s in s1])
