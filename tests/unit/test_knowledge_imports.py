"""Unit tests for M2B.2d deterministic import resolution and IMPORTS edges."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.knowledge.configs import build_configurations_and_dependencies
from app.knowledge.fingerprints import (
    SnapshotConsistencyError,
    build_directory_hierarchy,
    build_repository_entity,
    extract_git_metadata,
)
from app.knowledge.imports import IMPORT_ROOT_TO_PACKAGE, resolve_imports
from app.knowledge.modules import build_modules_and_symbols
from app.knowledge.schema import FactProvenance, ModuleEntity
from app.repository_scanner.models import ScanConfig
from app.repository_scanner.scanner import RepositoryScanner


def _run_m2b2a_to_d(repo: Path, scan_config: ScanConfig | None = None):
    scan = RepositoryScanner(scan_config).scan(repo)
    git_meta = extract_git_metadata(repo)
    repo_entity = build_repository_entity(repo, scan, git_meta)
    dirs, _ = build_directory_hierarchy(repo_entity, scan.files, commit_sha=git_meta.commit_sha)
    configs, deps, _ = build_configurations_and_dependencies(
        repository=repo_entity,
        directories=dirs,
        config_files=scan.config_files,
        commit_sha=git_meta.commit_sha,
    )
    excluded_manifests = {c.file_path for c in configs}
    modules, symbols, _ = build_modules_and_symbols(
        repository=repo_entity,
        directories=dirs,
        discovered_files=scan.files,
        python_modules=scan.python_modules,
        excluded_manifest_paths=excluded_manifests,
        commit_sha=git_meta.commit_sha,
    )
    resolutions, import_edges = resolve_imports(
        modules=modules,
        symbols=symbols,
        dependencies=deps,
        commit_sha=git_meta.commit_sha,
    )
    return repo_entity, modules, symbols, deps, resolutions, import_edges


def test_internal_absolute_submodule_symbol_and_precedence(tmp_path: Path):
    """Verify internal precedence over external deps, submodule vs symbol, dotted & aliased imports."""
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "demo"\n'
        'dependencies = ["app>=1.0"]\n',  # Even if an external dep has same root, internal wins
        encoding="utf-8",
    )
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "__init__.py").write_text("def top_fn():\n    return 42\n", encoding="utf-8")
    (tmp_path / "app" / "calc.py").write_text(
        "class Calculator:\n    pass\n"
        "def helper():\n    pass\n",
        encoding="utf-8",
    )
    (tmp_path / "consumer.py").write_text(
        "import app.calc\n"
        "import app.calc as c_mod\n"
        "from app import calc\n"
        "from app import calc as c_sub\n"
        "from app import top_fn\n"
        "from app.calc import Calculator, Calculator as C, missing_sym\n",
        encoding="utf-8",
    )

    _, modules, symbols, _, resolutions, edges = _run_m2b2a_to_d(tmp_path)
    mod_by_path = {m.file_path: m for m in modules}
    sym_by_qname = {(s.module_id, s.qualified_name): s for s in symbols}

    consumer_mod = mod_by_path["consumer.py"]
    calc_mod = mod_by_path["app/calc.py"]
    init_mod = mod_by_path["app/__init__.py"]
    calc_sym = sym_by_qname[(calc_mod.id, "Calculator")]
    top_sym = sym_by_qname[(init_mod.id, "top_fn")]

    obs_by_line = {obs.line_number: obs for obs in consumer_mod.import_observations}
    res_by_key = {(r.observation_id, r.binding_ordinal): r for r in resolutions}

    # Line 1: import app.calc -> local_name="app", internal_module app/calc.py
    r1 = res_by_key[(obs_by_line[1].id, 0)]
    assert r1.target_kind == "internal_module"
    assert r1.target_id == calc_mod.id
    assert r1.local_name == "app"
    assert r1.local_alias is None
    assert r1.resolved_module_name == "app.calc"
    assert r1.resolved_symbol_id is None

    # Line 2: import app.calc as c_mod -> local_name="c_mod", local_alias="c_mod"
    r2 = res_by_key[(obs_by_line[2].id, 0)]
    assert r2.target_kind == "internal_module"
    assert r2.target_id == calc_mod.id
    assert r2.local_name == "c_mod"
    assert r2.local_alias == "c_mod"

    # Line 3 & 4: from app import calc [as c_sub] -> submodule precedence over TOP_CONST/__init__
    r3 = res_by_key[(obs_by_line[3].id, 0)]
    assert r3.target_id == calc_mod.id
    assert r3.resolved_symbol_id is None
    assert r3.provenance.rule == "submodule_lookup"

    r4 = res_by_key[(obs_by_line[4].id, 0)]
    assert r4.target_id == calc_mod.id
    assert r4.local_name == "c_sub"
    assert r4.resolved_symbol_id is None

    # Line 5: from app import TOP_CONST -> top-level symbol in app/__init__.py
    r5 = res_by_key[(obs_by_line[5].id, 0)]
    assert r5.target_id == init_mod.id
    assert r5.resolved_symbol_id == top_sym.id

    # Line 6: repeated names with different aliases + missing symbol -> imported_name_not_found
    r6_0 = res_by_key[(obs_by_line[6].id, 0)]
    r6_1 = res_by_key[(obs_by_line[6].id, 1)]
    r6_2 = res_by_key[(obs_by_line[6].id, 2)]
    assert r6_0.local_name == "Calculator" and r6_0.local_alias is None
    assert r6_0.resolved_symbol_id == calc_sym.id
    assert r6_1.local_name == "C" and r6_1.local_alias == "C"
    assert r6_1.resolved_symbol_id == calc_sym.id
    assert r6_2.target_kind == "unresolved"
    assert r6_2.unresolved_reason == "imported_name_not_found"
    assert r6_2.resolved_module_name == "app.calc"

    # Line 6 has two bindings resolving to calc_mod -> strictly ONE deduplicated IMPORTS edge!
    l6_edges = [e for e in edges if e.metadata["observation_id"] == obs_by_line[6].id]
    assert len(l6_edges) == 1
    assert l6_edges[0].id == f"edge:IMPORTS:{consumer_mod.id}->{calc_mod.id}#{obs_by_line[6].id}"
    assert [b["local_name"] for b in l6_edges[0].metadata["bindings"]] == [
        "Calculator",
        "C",
        "missing_sym",
    ]


def test_relative_imports_init_depths_namespace_and_out_of_bounds(tmp_path: Path):
    """Verify relative imports across depths, __init__.py, namespace packages, and bounds errors."""
    (tmp_path / "pkg" / "sub").mkdir(parents=True)
    (tmp_path / "pkg" / "__init__.py").write_text(
        "def pkg_flag():\n    return True\n"
        "from . import helper\n"
        "from .. import escape_init\n",
        encoding="utf-8",
    )
    (tmp_path / "pkg" / "helper.py").write_text("def aid(): pass\n", encoding="utf-8")
    (tmp_path / "pkg" / "sub" / "worker.py").write_text(
        "from . import sibling\n"
        "from ..helper import aid\n"
        "from .. import pkg_flag\n"
        "from ... import out_of_repo\n",
        encoding="utf-8",
    )
    (tmp_path / "pkg" / "sub" / "sibling.py").write_text("SIB = 1\n", encoding="utf-8")

    # PEP 420 namespace package without __init__.py
    (tmp_path / "ns" / "inner").mkdir(parents=True)
    (tmp_path / "ns" / "inner" / "a.py").write_text("def a_fn(): pass\n", encoding="utf-8")
    (tmp_path / "ns" / "inner" / "b.py").write_text(
        "from . import a\n"
        "from ns.inner.a import a_fn\n",
        encoding="utf-8",
    )

    _, modules, symbols, _, resolutions, edges = _run_m2b2a_to_d(tmp_path)
    mod_by_path = {m.file_path: m for m in modules}
    sym_by_qname = {(s.module_id, s.qualified_name): s for s in symbols}
    res_by_key = {(r.observation_id, r.binding_ordinal): r for r in resolutions}

    # pkg/__init__.py
    init_obs = {o.line_number: o for o in mod_by_path["pkg/__init__.py"].import_observations}
    assert res_by_key[(init_obs[3].id, 0)].target_id == mod_by_path["pkg/helper.py"].id
    assert res_by_key[(init_obs[4].id, 0)].target_kind == "unresolved"
    assert res_by_key[(init_obs[4].id, 0)].unresolved_reason == "relative_out_of_bounds"

    # pkg/sub/worker.py
    worker_obs = {o.line_number: o for o in mod_by_path["pkg/sub/worker.py"].import_observations}
    assert res_by_key[(worker_obs[1].id, 0)].target_id == mod_by_path["pkg/sub/sibling.py"].id
    r_aid = res_by_key[(worker_obs[2].id, 0)]
    assert r_aid.target_id == mod_by_path["pkg/helper.py"].id
    assert r_aid.resolved_symbol_id == sym_by_qname[(mod_by_path["pkg/helper.py"].id, "aid")].id
    r_flag = res_by_key[(worker_obs[3].id, 0)]
    assert r_flag.target_id == mod_by_path["pkg/__init__.py"].id
    assert r_flag.resolved_symbol_id == sym_by_qname[(mod_by_path["pkg/__init__.py"].id, "pkg_flag")].id
    assert res_by_key[(worker_obs[4].id, 0)].unresolved_reason == "relative_out_of_bounds"

    # Namespace package without __init__.py
    ns_obs = {o.line_number: o for o in mod_by_path["ns/inner/b.py"].import_observations}
    assert res_by_key[(ns_obs[1].id, 0)].target_id == mod_by_path["ns/inner/a.py"].id
    assert (
        res_by_key[(ns_obs[2].id, 0)].resolved_symbol_id
        == sym_by_qname[(mod_by_path["ns/inner/a.py"].id, "a_fn")].id
    )

    # Out-of-bounds must NOT emit an edge
    assert all(e.metadata["observation_id"] != init_obs[4].id for e in edges)
    assert all(e.metadata["observation_id"] != worker_obs[4].id for e in edges)


def test_stdlib_external_aliases_namespace_ambiguous_and_unresolved(tmp_path: Path):
    """Verify stdlib, exact deps, all aliases, google.genai namespace, ambiguous, and unresolved."""
    alias_pkgs = sorted(IMPORT_ROOT_TO_PACKAGE.values())
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "deps-demo"\n'
        "dependencies = [\n"
        '  "pydantic>=2.0",\n'
        '  "google-genai>=1.0",\n'
        '  "google-auth>=2.0",\n'
        '  "pydantic-settings>=2.0",\n'
        + "".join(f'  "{pkg}",\n' for pkg in alias_pkgs)
        + "]\n",
        encoding="utf-8",
    )
    (tmp_path / "main.py").write_text(
        "import os\n"
        "from typing import Optional\n"
        "from pydantic import BaseModel\n"
        "from pydantic_settings import BaseSettings\n"
        "from google.genai import types\n"
        "import google\n"
        "import undeclared_pkg\n"
        "import sklearn, PIL, yaml, bs4, dotenv, github\n",
        encoding="utf-8",
    )

    _, modules, _, deps, resolutions, edges = _run_m2b2a_to_d(tmp_path)
    dep_by_name = {d.normalized_name: d for d in deps}
    obs_by_line = {o.line_number: o for o in modules[0].import_observations}
    res_by_key = {(r.observation_id, r.binding_ordinal): r for r in resolutions}

    # Stdlib (no IMPORTS edge)
    assert res_by_key[(obs_by_line[1].id, 0)].target_kind == "stdlib"
    assert res_by_key[(obs_by_line[1].id, 0)].resolved_module_name == "os"
    assert res_by_key[(obs_by_line[2].id, 0)].target_kind == "stdlib"
    assert res_by_key[(obs_by_line[2].id, 0)].resolved_module_name == "typing"

    # Exact & PEP 503 normalized dependencies
    assert res_by_key[(obs_by_line[3].id, 0)].target_id == dep_by_name["pydantic"].id
    assert res_by_key[(obs_by_line[4].id, 0)].target_id == dep_by_name["pydantic-settings"].id

    # Namespace longest-prefix match: google.genai -> google-genai
    r_genai = res_by_key[(obs_by_line[5].id, 0)]
    assert r_genai.target_kind == "external_dependency"
    assert r_genai.target_id == dep_by_name["google-genai"].id
    assert r_genai.provenance.rule == "namespace_prefix_match"

    # Shared namespace ambiguity: import google with google-auth + google-genai -> ambiguous
    r_google = res_by_key[(obs_by_line[6].id, 0)]
    assert r_google.target_kind == "ambiguous"
    assert r_google.target_id is None
    assert r_google.unresolved_reason == "ambiguous_distribution_match"
    assert r_google.candidate_target_ids == sorted(
        [dep_by_name["google-auth"].id, dep_by_name["google-genai"].id]
    )

    # Missing dependency -> unresolved
    r_missing = res_by_key[(obs_by_line[7].id, 0)]
    assert r_missing.target_kind == "unresolved"
    assert r_missing.unresolved_reason == "not_in_repo_or_manifests"

    # All approved aliases on line 8
    for ordinal, root in enumerate(["sklearn", "PIL", "yaml", "bs4", "dotenv", "github"]):
        r_alias = res_by_key[(obs_by_line[8].id, ordinal)]
        assert r_alias.target_kind == "external_dependency"
        assert r_alias.target_id == dep_by_name[IMPORT_ROOT_TO_PACKAGE[root]].id

    # No edges for stdlib, ambiguous, or unresolved
    edge_obs_ids = {e.metadata["observation_id"] for e in edges}
    assert obs_by_line[1].id not in edge_obs_ids
    assert obs_by_line[2].id not in edge_obs_ids
    assert obs_by_line[6].id not in edge_obs_ids
    assert obs_by_line[7].id not in edge_obs_ids
    assert obs_by_line[3].id in edge_obs_ids
    assert obs_by_line[5].id in edge_obs_ids
    # Line 8 had 6 distinct dependency targets -> 6 distinct IMPORTS edges
    assert len([e for e in edges if e.metadata["observation_id"] == obs_by_line[8].id]) == 6


def test_star_imports_parse_errors_and_determinism(tmp_path: Path):
    """Verify wildcard imports, syntax-error target/source modules, and deterministic output."""
    (tmp_path / "broken.py").write_text("def bad(:\n", encoding="utf-8")
    (tmp_path / "good.py").write_text(
        "from math import *\n"
        "from broken import helper\n",
        encoding="utf-8",
    )

    _, m1, _, _, r1, e1 = _run_m2b2a_to_d(tmp_path)
    _, _, _, _, r2, e2 = _run_m2b2a_to_d(tmp_path)

    assert [r.model_dump_json() for r in r1] == [r.model_dump_json() for r in r2]
    assert [e.model_dump_json() for e in e1] == [e.model_dump_json() for e in e2]

    good_mod = [m for m in m1 if m.file_path == "good.py"][0]
    obs_by_line = {o.line_number: o for o in good_mod.import_observations}
    res_by_key = {(r.observation_id, r.binding_ordinal): r for r in r1}

    # Wildcard import -> dynamic_or_empty
    r_star = res_by_key[(obs_by_line[1].id, 0)]
    assert r_star.target_kind == "unresolved"
    assert r_star.unresolved_reason == "dynamic_or_empty"
    assert r_star.local_name == "*"

    # Target module has parse_error -> not imported_name_not_found, uses not_in_repo_or_manifests
    r_broken_target = res_by_key[(obs_by_line[2].id, 0)]
    assert r_broken_target.target_kind == "unresolved"
    assert r_broken_target.unresolved_reason == "not_in_repo_or_manifests"
    assert e1 == []
    json.dumps([r.model_dump(mode="json") for r in r1])


def test_package_init_shadows_standalone_module_and_ambiguous_collision(tmp_path: Path):
    """Verify app/__init__.py beats app.py regardless of order, and unresolvable collisions fail."""
    (tmp_path / "app.py").write_text("def standalone_only():\n    return 1\n", encoding="utf-8")
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "__init__.py").write_text(
        "def package_symbol():\n    return 2\n",
        encoding="utf-8",
    )
    (tmp_path / "caller.py").write_text(
        "import app\n"
        "from app import package_symbol\n",
        encoding="utf-8",
    )

    _, modules, symbols, deps, res_forward, edges_forward = _run_m2b2a_to_d(tmp_path)
    mod_by_path = {m.file_path: m for m in modules}
    sym_by_qname = {(s.module_id, s.qualified_name): s for s in symbols}

    init_mod = mod_by_path["app/__init__.py"]
    caller_mod = mod_by_path["caller.py"]
    pkg_sym = sym_by_qname[(init_mod.id, "package_symbol")]

    obs_by_line = {o.line_number: o for o in caller_mod.import_observations}
    res_by_key = {(r.observation_id, r.binding_ordinal): r for r in res_forward}

    r_import = res_by_key[(obs_by_line[1].id, 0)]
    assert r_import.target_kind == "internal_module"
    assert r_import.target_id == init_mod.id
    assert r_import.resolved_symbol_id is None

    r_from = res_by_key[(obs_by_line[2].id, 0)]
    assert r_from.target_kind == "internal_module"
    assert r_from.target_id == init_mod.id
    assert r_from.resolved_symbol_id == pkg_sym.id

    # Reversing input module order must yield identical ImportResolutions and IMPORTS edges
    res_reversed, edges_reversed = resolve_imports(
        modules=list(reversed(modules)),
        symbols=list(reversed(symbols)),
        dependencies=deps,
    )
    assert [r.model_dump_json() for r in res_reversed] == [
        r.model_dump_json() for r in res_forward
    ]
    assert [e.model_dump_json() for e in edges_reversed] == [
        e.model_dump_json() for e in edges_forward
    ]

    # Unresolvable collision (two non-__init__ modules with identical module_name) fails explicitly
    prov = FactProvenance(
        source_file="dup.py",
        extraction_method="ast_parser",
        scanner_version="0.1.0",
    )
    dup_a = ModuleEntity(
        id="mod:repo:a/dup.py",
        repo_id="repo:1",
        file_path="a/dup.py",
        module_name="dup",
        language="Python",
        size_bytes=10,
        is_test_file=False,
        provenance=prov,
    )
    dup_b = ModuleEntity(
        id="mod:repo:b/dup.py",
        repo_id="repo:1",
        file_path="b/dup.py",
        module_name="dup",
        language="Python",
        size_bytes=10,
        is_test_file=False,
        provenance=prov,
    )
    with pytest.raises(SnapshotConsistencyError, match="Ambiguous duplicate module_name 'dup'"):
        resolve_imports(modules=[dup_a, dup_b], symbols=[], dependencies=[])
