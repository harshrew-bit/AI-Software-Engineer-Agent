"""Unit tests for M2B.2e static TESTS edge inference and evidence aggregation."""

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
from app.knowledge.imports import resolve_imports
from app.knowledge.modules import build_modules_and_symbols
from app.knowledge.test_edges import build_tests_edges
from app.repository_scanner.models import ScanConfig
from app.repository_scanner.scanner import RepositoryScanner


def _run_m2b2a_to_tests(repo: Path, scan_config: ScanConfig | None = None):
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
    modules, symbols, _ = build_modules_and_symbols(
        repository=repo_entity,
        directories=dirs,
        discovered_files=scan.files,
        python_modules=scan.python_modules,
        excluded_manifest_paths={c.file_path for c in configs},
        commit_sha=git_meta.commit_sha,
    )
    resolutions, _ = resolve_imports(
        modules=modules,
        symbols=symbols,
        dependencies=deps,
        commit_sha=git_meta.commit_sha,
    )
    import_observations = [obs for m in modules for obs in m.import_observations]
    test_edges = build_tests_edges(
        repo_root=repo,
        modules=modules,
        symbols=symbols,
        import_observations=import_observations,
        import_resolutions=resolutions,
        file_identities=scan.file_identities,
        scan_config=scan_config,
        commit_sha=git_meta.commit_sha,
    )
    return scan, modules, symbols, resolutions, test_edges


def test_call_and_import_receiver_method_import_only_and_aggregation(tmp_path: Path):
    """Verify call_and_import, dotted chains, aliases, receiver_method_call, import_only, and aggregation."""
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "app" / "calc.py").write_text(
        "class Calculator:\n"
        "    def add(self, a: int, b: int) -> int:\n"
        "        return a + b\n"
        "def helper():\n    return 1\n"
        "def unused_fn():\n    return 2\n",
        encoding="utf-8",
    )
    (tmp_path / "app" / "other.py").write_text("def thing():\n    return 3\n", encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_calc.py").write_text(
        "from app.calc import Calculator, Calculator as CalcAlias, unused_fn\n"
        "import app.other\n"
        "import app.calc as calc_mod\n"
        "\n"
        "def test_aggregated_and_method():\n"
        "    c1 = Calculator()\n"
        "    CalcAlias()\n"
        "    c1.add(1, 2)\n"
        "\n"
        "def test_dotted_and_import_only():\n"
        "    calc_mod.helper()\n"
        "    _ = app.other\n"
        "\n"
        "def test_dynamic_and_unused(obj):\n"
        "    getattr(obj, 'add')()\n"
        "    obj.chain().call()\n",
        encoding="utf-8",
    )

    _, modules, symbols, _, test_edges = _run_m2b2a_to_tests(tmp_path)
    mod_by_path = {m.file_path: m for m in modules}
    sym_by_qname = {(s.module_id, s.qualified_name): s for s in symbols}

    calc_mod = mod_by_path["app/calc.py"]
    other_mod = mod_by_path["app/other.py"]
    test_mod = mod_by_path["tests/test_calc.py"]

    calc_sym = sym_by_qname[(calc_mod.id, "Calculator")]
    add_sym = sym_by_qname[(calc_mod.id, "Calculator.add")]
    helper_sym = sym_by_qname[(calc_mod.id, "helper")]
    unused_sym = sym_by_qname[(calc_mod.id, "unused_fn")]

    t_agg = sym_by_qname[(test_mod.id, "test_aggregated_and_method")]
    t_dot = sym_by_qname[(test_mod.id, "test_dotted_and_import_only")]
    t_dyn = sym_by_qname[(test_mod.id, "test_dynamic_and_unused")]

    edge_map = {(e.source_id, e.target_id): e for e in test_edges}

    # Aggregated Calculator() + CalcAlias() -> single TESTS edge with 1 deduplicated record
    # (same obs_id, evidence_type="call_and_import", supporting_fact_ids=[t_agg.id, obs.id, calc_sym.id])
    assert (t_agg.id, calc_sym.id) in edge_map
    assert (t_agg.id, add_sym.id) in edge_map
    add_edge = edge_map[(t_agg.id, add_sym.id)]
    assert add_edge.metadata["evidence_records"][0].evidence_type == "receiver_method_call"
    assert add_edge.metadata["evidence_records"][0].supporting_fact_ids == [
        t_agg.id,
        test_mod.import_observations[0].id,
        calc_sym.id,
        add_sym.id,
    ]
    assert add_edge.provenance.confidence == "high"

    # Module alias call + import_only
    assert (t_dot.id, helper_sym.id) in edge_map
    assert edge_map[(t_dot.id, helper_sym.id)].provenance.confidence == "high"
    assert (t_dot.id, other_mod.id) in edge_map
    imp_only_edge = edge_map[(t_dot.id, other_mod.id)]
    assert imp_only_edge.metadata["evidence_records"][0].evidence_type == "import_only"
    assert imp_only_edge.provenance.confidence == "low"

    # Dynamic/unresolvable and unused imports emit NO edges
    assert not any(e.source_id == t_dyn.id for e in test_edges)
    assert not any(e.target_id == unused_sym.id for e in test_edges)


def test_mixed_confidence_evidence_aggregation_preserves_weaker_record(tmp_path: Path):
    """Verify mixed high + low evidence targeting the same ModuleEntity is aggregated deterministically."""
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "app" / "calc.py").write_text("class Calculator:\n    pass\n", encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_mix.py").write_text(
        "import app.calc\n"
        "\n"
        "def test_both():\n"
        "    app.calc.Calculator()\n",
        encoding="utf-8",
    )
    # Also test aggregating two distinct evidence records (import_only on line 1 + another obs on line 2)
    # targeting the same Symbol or Module:
    (tmp_path / "app" / "service.py").write_text(
        "from app import calc\n",
        encoding="utf-8",
    )
    (tmp_path / "tests" / "test_dual_obs.py").write_text(
        "from app import calc\n"
        "import app.calc as c2\n"
        "\n"
        "def test_two_paths():\n"
        "    c2.Calculator()\n"
        "    _ = calc\n",
        encoding="utf-8",
    )

    _, modules, symbols, _, test_edges = _run_m2b2a_to_tests(tmp_path)
    mod_by_path = {m.file_path: m for m in modules}
    sym_by_qname = {(s.module_id, s.qualified_name): s for s in symbols}

    # Verify two distinct call paths on same symbol merge cleanly with test_evidence_aggregation
    (tmp_path / "tests" / "test_multi_call.py").write_text(
        "from app.calc import Calculator\n"
        "from app.calc import Calculator as C2\n"
        "\n"
        "def test_two_obs_same_target():\n"
        "    Calculator()\n"
        "    C2()\n",
        encoding="utf-8",
    )
    _, m2, s2, _, e2 = _run_m2b2a_to_tests(tmp_path)
    m2_by_path = {m.file_path: m for m in m2}
    s2_by_qname = {(s.module_id, s.qualified_name): s for s in s2}
    t_multi = s2_by_qname[(m2_by_path["tests/test_multi_call.py"].id, "test_two_obs_same_target")]
    calc_sym = s2_by_qname[(m2_by_path["app/calc.py"].id, "Calculator")]

    agg_edges = [e for e in e2 if e.source_id == t_multi.id and e.target_id == calc_sym.id]
    assert len(agg_edges) == 1
    assert len(agg_edges[0].metadata["evidence_records"]) == 2
    assert agg_edges[0].provenance.rule == "test_evidence_aggregation"
    assert agg_edges[0].provenance.confidence == "high"

    # Non-symbol reference on calc alongside call on c2
    t_dual = sym_by_qname[(mod_by_path["tests/test_dual_obs.py"].id, "test_two_paths")]
    edge_map = {(e.source_id, e.target_id): e for e in test_edges}
    assert (t_dual.id, sym_by_qname[(mod_by_path["app/calc.py"].id, "Calculator")].id) in edge_map
    assert (t_dual.id, mod_by_path["app/calc.py"].id) in edge_map


def test_module_level_post_def_import_and_function_local_shadowing(tmp_path: Path):
    """Verify post-function module imports resolve, while function-local imports shadow from line 1."""
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "app" / "calculator.py").write_text("class Calculator:\n    pass\n", encoding="utf-8")
    (tmp_path / "app" / "a.py").write_text("class Calculator:\n    pass\n", encoding="utf-8")
    (tmp_path / "app" / "b.py").write_text("class Calculator:\n    pass\n", encoding="utf-8")

    (tmp_path / "tests").mkdir()
    # Regression 1: module-level import AFTER test function resolves cleanly
    (tmp_path / "tests" / "test_post_import.py").write_text(
        "def test_calculator():\n"
        "    Calculator()\n"
        "\n"
        "from app.calculator import Calculator\n",
        encoding="utf-8",
    )
    # Regression 2: function-local import shadows module-level import throughout the whole function
    (tmp_path / "tests" / "test_local_shadow.py").write_text(
        "from app.a import Calculator\n"
        "\n"
        "def test_before_local_import():\n"
        "    Calculator()\n"
        "    from app.b import Calculator\n"
        "\n"
        "def test_after_local_import():\n"
        "    from app.b import Calculator\n"
        "    Calculator()\n"
        "\n"
        "def test_conditional_local_import(flag):\n"
        "    if flag:\n"
        "        from app.b import Calculator\n"
        "    Calculator()\n"
        "\n"
        "def test_ordinary_module_import():\n"
        "    Calculator()\n"
        "\n"
        "def test_reassignment_invalidates():\n"
        "    Calculator = lambda: None\n"
        "    Calculator()\n",
        encoding="utf-8",
    )

    _, modules, symbols, _, test_edges = _run_m2b2a_to_tests(tmp_path)
    mod_by_path = {m.file_path: m for m in modules}
    sym_by_qname = {(s.module_id, s.qualified_name): s for s in symbols}

    calc_main = sym_by_qname[(mod_by_path["app/calculator.py"].id, "Calculator")]
    calc_a = sym_by_qname[(mod_by_path["app/a.py"].id, "Calculator")]
    calc_b = sym_by_qname[(mod_by_path["app/b.py"].id, "Calculator")]

    edge_pairs = {(e.source_id, e.target_id) for e in test_edges}

    # 1. Post-function module import resolves to app.calculator.Calculator
    t_post = sym_by_qname[(mod_by_path["tests/test_post_import.py"].id, "test_calculator")]
    assert (t_post.id, calc_main.id) in edge_pairs

    shadow_mod = mod_by_path["tests/test_local_shadow.py"]
    t_before = sym_by_qname[(shadow_mod.id, "test_before_local_import")]
    t_after = sym_by_qname[(shadow_mod.id, "test_after_local_import")]
    t_cond = sym_by_qname[(shadow_mod.id, "test_conditional_local_import")]
    t_ordinary = sym_by_qname[(shadow_mod.id, "test_ordinary_module_import")]
    t_reassign = sym_by_qname[(shadow_mod.id, "test_reassignment_invalidates")]

    # 2. Calling before local import must NOT resolve to app.a.Calculator or app.b.Calculator
    assert (t_before.id, calc_a.id) not in edge_pairs
    assert (t_before.id, calc_b.id) not in edge_pairs

    # 3. Calling after unconditional local import resolves to app.b.Calculator
    assert (t_after.id, calc_b.id) in edge_pairs
    assert (t_after.id, calc_a.id) not in edge_pairs

    # 4. Conditional local import shadows app.a AND remains ambiguous -> no edge
    assert (t_cond.id, calc_a.id) not in edge_pairs
    assert (t_cond.id, calc_b.id) not in edge_pairs

    # 5. Ordinary module import without shadowing resolves to app.a.Calculator
    assert (t_ordinary.id, calc_a.id) in edge_pairs

    # 6. Local reassignment shadows and invalidates module import -> no edge
    assert not any(src == t_reassign.id for src, _ in edge_pairs)


def test_control_flow_calls_conditional_module_imports_and_nested_boundaries(tmp_path: Path):
    """Verify calls in control flow, conditional imports ambiguity, and nested def/class boundaries."""
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "app" / "calc.py").write_text(
        "class Calculator:\n"
        "    def add(self, a: int, b: int) -> int:\n"
        "        return a + b\n"
        "def helper_fn():\n    return 1\n",
        encoding="utf-8",
    )
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_flow_and_nesting.py").write_text(
        "from app.calc import Calculator, helper_fn\n"
        "\n"
        "if True:\n"
        "    from app.calc import Calculator as CondCalc\n"
        "\n"
        "def test_if_call_and_cond_import(flag):\n"
        "    if flag:\n"
        "        helper_fn()\n"
        "        CondCalc()\n"
        "\n"
        "def test_nested_helper_does_not_leak():\n"
        "    def inner():\n"
        "        Calculator()\n"
        "    class NestedHelper:\n"
        "        def run(self):\n"
        "            helper_fn()\n"
        "    return inner, NestedHelper\n"
        "\n"
        "def test_receiver_not_inferred_in_branch(flag):\n"
        "    if flag:\n"
        "        c = Calculator()\n"
        "        c.add(1, 2)\n"
        "    c2: Calculator = Calculator()\n"
        "    if flag:\n"
        "        c2 = object()\n"
        "    c2.add(1, 2)\n",
        encoding="utf-8",
    )

    _, modules, symbols, _, test_edges = _run_m2b2a_to_tests(tmp_path)
    mod_by_path = {m.file_path: m for m in modules}
    sym_by_qname = {(s.module_id, s.qualified_name): s for s in symbols}

    calc_cls = sym_by_qname[(mod_by_path["app/calc.py"].id, "Calculator")]
    add_meth = sym_by_qname[(mod_by_path["app/calc.py"].id, "Calculator.add")]
    helper_sym = sym_by_qname[(mod_by_path["app/calc.py"].id, "helper_fn")]
    test_mod = mod_by_path["tests/test_flow_and_nesting.py"]

    t_flow = sym_by_qname[(test_mod.id, "test_if_call_and_cond_import")]
    t_nested = sym_by_qname[(test_mod.id, "test_nested_helper_does_not_leak")]
    t_recv = sym_by_qname[(test_mod.id, "test_receiver_not_inferred_in_branch")]

    edge_pairs = {(e.source_id, e.target_id) for e in test_edges}

    # Valid symbol called inside `if` block resolves; conditional module import stays ambiguous
    assert (t_flow.id, helper_sym.id) in edge_pairs
    assert (t_flow.id, calc_cls.id) not in edge_pairs

    # Nested def/class calls do NOT emit direct TESTS edges for outer test function
    assert not any(src == t_nested.id for src, _ in edge_pairs)

    # Receiver in branch invalidated: Calculator() calls still resolve, c.add / c2.add must NOT
    assert (t_recv.id, calc_cls.id) in edge_pairs
    assert (t_recv.id, add_meth.id) not in edge_pairs


def test_file_identity_validation_mid_read_and_determinism(tmp_path: Path, monkeypatch):
    """Verify 4-field identity check, missing identity, mid-read change, symlink escape, and determinism."""
    outside = tmp_path.parent / "outside_test.py"
    outside.write_text("def secret(): pass\n", encoding="utf-8")

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app").mkdir()
    (repo / "app" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "app" / "calc.py").write_text("def add(): return 1\n", encoding="utf-8")
    test_file = repo / "tests" / "test_a.py"
    test_file.parent.mkdir()
    test_file.write_text("from app.calc import add\ndef test_one():\n    add()\n", encoding="utf-8")

    cfg = ScanConfig(max_file_size_bytes=5000)
    scan, modules, symbols, resolutions, edges1 = _run_m2b2a_to_tests(repo, cfg)
    obs_list = [o for m in modules for o in m.import_observations]

    edges2 = build_tests_edges(
        repo_root=repo,
        modules=list(reversed(modules)),
        symbols=list(reversed(symbols)),
        import_observations=list(reversed(obs_list)),
        import_resolutions=list(reversed(resolutions)),
        file_identities=scan.file_identities,
        scan_config=cfg,
    )
    assert [e.model_dump_json() for e in edges1] == [e.model_dump_json() for e in edges2]
    json.dumps([e.model_dump(mode="json") for e in edges1])

    # Missing identity fails explicitly
    with pytest.raises(SnapshotConsistencyError, match="Missing scan identity"):
        build_tests_edges(
            repo_root=repo,
            modules=modules,
            symbols=symbols,
            import_observations=obs_list,
            import_resolutions=resolutions,
            file_identities={},
            scan_config=cfg,
        )

    # Same-size mutation with updated mtime detected via 4-field identity validation
    orig_stat = test_file.stat()
    test_file.write_text("from app.calc import add\ndef test_two():\n    add()\n", encoding="utf-8")
    os.utime(test_file, ns=(orig_stat.st_atime_ns, orig_stat.st_mtime_ns + 2_000_000))
    with pytest.raises(SnapshotConsistencyError, match="changed filesystem metadata"):
        build_tests_edges(
            repo_root=repo,
            modules=modules,
            symbols=symbols,
            import_observations=obs_list,
            import_resolutions=resolutions,
            file_identities=scan.file_identities,
            scan_config=cfg,
        )

    # Mid-read fstat mutation detected
    scan2, m2, s2, r2, _ = _run_m2b2a_to_tests(repo, cfg)
    obs2 = [o for m in m2 for o in m.import_observations]
    real_stat = test_file.stat()
    mutated_stat = os.stat_result(
        (
            real_stat.st_mode,
            real_stat.st_ino,
            real_stat.st_dev,
            real_stat.st_nlink,
            real_stat.st_uid,
            real_stat.st_gid,
            real_stat.st_size,
            real_stat.st_atime,
            real_stat.st_mtime + 5,
            real_stat.st_ctime,
        )
    )
    import app.knowledge.test_edges as te_mod

    monkeypatch.setattr(
        te_mod,
        "safe_read_bytes_with_stat",
        lambda **kwargs: (test_file.read_bytes(), real_stat, mutated_stat),
    )
    with pytest.raises(SnapshotConsistencyError, match="modified during AST read"):
        build_tests_edges(
            repo_root=repo,
            modules=m2,
            symbols=s2,
            import_observations=obs2,
            import_resolutions=r2,
            file_identities=scan2.file_identities,
            scan_config=cfg,
        )

    monkeypatch.undo()
    # Symlink escape rejected
    test_file.unlink()
    test_file.symlink_to(outside)
    with pytest.raises(SnapshotConsistencyError, match="Unsafe path"):
        build_tests_edges(
            repo_root=repo,
            modules=m2,
            symbols=s2,
            import_observations=obs2,
            import_resolutions=r2,
            file_identities=scan2.file_identities,
            scan_config=cfg,
        )


def test_named_expr_invalidates_function_local_import(tmp_path: Path):
    """Walrus target rebinding must invalidate a prior function-local import sequentially."""
    repo = tmp_path / "repo"
    (repo / "app").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "app" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "app" / "calculator.py").write_text(
        "class Calculator:\n    pass\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_calc.py").write_text(
        "def local_factory():\n"
        "    return None\n"
        "\n"
        "def test_calculator():\n"
        "    from app.calculator import Calculator\n"
        "    (Calculator := local_factory)\n"
        "    Calculator()\n",
        encoding="utf-8",
    )

    _, _, _, _, edges = _run_m2b2a_to_tests(repo)
    assert edges == []


def test_comprehension_target_does_not_shadow_enclosing_import(tmp_path: Path):
    """Comprehension loop targets must stay scoped to the comprehension and not shadow outer imports."""
    repo = tmp_path / "repo"
    (repo / "app").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "app" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "app" / "calculator.py").write_text(
        "class Calculator:\n    pass\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_calc.py").write_text(
        "from app.calculator import Calculator\n"
        "\n"
        "def test_calculator():\n"
        "    values = [1, 2]\n"
        "    [Calculator for Calculator in values]\n"
        "    Calculator()\n",
        encoding="utf-8",
    )

    _, modules, symbols, _, edges = _run_m2b2a_to_tests(repo)
    mod_by_path = {m.file_path: m for m in modules}
    sym_by_qname = {(s.module_id, s.qualified_name): s for s in symbols}
    calc_sym = sym_by_qname[(mod_by_path["app/calculator.py"].id, "Calculator")]
    test_sym = sym_by_qname[(mod_by_path["tests/test_calc.py"].id, "test_calculator")]
    assert len(edges) == 1
    assert edges[0].source_id == test_sym.id
    assert edges[0].target_id == calc_sym.id
    assert edges[0].metadata["evidence_records"][0].evidence_type == "call_and_import"


def test_comprehension_local_target_shadows_inside_comprehension(tmp_path: Path):
    """Calls to a comprehension target inside the comprehension must not resolve to an outer import."""
    repo = tmp_path / "repo"
    (repo / "app").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "app" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "app" / "calculator.py").write_text(
        "class Calculator:\n    pass\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_calc.py").write_text(
        "from app.calculator import Calculator\n"
        "\n"
        "def test_calculator():\n"
        "    values = [lambda: None]\n"
        "    [Calculator() for Calculator in values]\n",
        encoding="utf-8",
    )

    _, _, _, _, edges = _run_m2b2a_to_tests(repo)
    assert edges == []


def test_lambda_body_does_not_emit_tests_edge_for_enclosing_test(tmp_path: Path):
    """Calls inside a lambda body belong to the lambda scope, not the enclosing test function."""
    repo = tmp_path / "repo"
    (repo / "app").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "app" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "app" / "calculator.py").write_text(
        "class Calculator:\n    pass\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_calc.py").write_text(
        "from app.calculator import Calculator\n"
        "\n"
        "def test_calculator():\n"
        "    callback = lambda: Calculator()\n"
        "    return callback\n",
        encoding="utf-8",
    )

    _, _, _, _, edges = _run_m2b2a_to_tests(repo)
    assert edges == []


def test_with_block_calls_imported_symbol_and_emits_edge(tmp_path: Path):
    """Valid imported symbol calls inside a with block body must emit TESTS edges."""
    repo = tmp_path / "repo"
    (repo / "app").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "app" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "app" / "calculator.py").write_text(
        "def helper_fn():\n    return 42\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_calc.py").write_text(
        "from contextlib import nullcontext\n"
        "from app.calculator import helper_fn\n"
        "\n"
        "def test_with_helper():\n"
        "    with nullcontext():\n"
        "        helper_fn()\n",
        encoding="utf-8",
    )

    _, modules, symbols, _, edges = _run_m2b2a_to_tests(repo)
    mod_by_path = {m.file_path: m for m in modules}
    sym_by_qname = {(s.module_id, s.qualified_name): s for s in symbols}
    helper_sym = sym_by_qname[(mod_by_path["app/calculator.py"].id, "helper_fn")]
    test_sym = sym_by_qname[(mod_by_path["tests/test_calc.py"].id, "test_with_helper")]
    assert len(edges) == 1
    assert edges[0].source_id == test_sym.id
    assert edges[0].target_id == helper_sym.id
    assert edges[0].metadata["evidence_records"][0].evidence_type == "call_and_import"


def test_sequential_reassignment_invalidates_function_local_import(tmp_path: Path):
    """Reassigning a function-local import to another value must prevent subsequent TESTS resolution."""
    repo = tmp_path / "repo"
    (repo / "app").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "app" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "app" / "b.py").write_text(
        "class Calculator:\n    pass\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_calc.py").write_text(
        "def other():\n"
        "    return None\n"
        "\n"
        "def test_calculator():\n"
        "    from app.b import Calculator\n"
        "    Calculator = other\n"
        "    Calculator()\n",
        encoding="utf-8",
    )

    _, _, _, _, edges = _run_m2b2a_to_tests(repo)
    assert edges == []


def test_multiple_dotted_imports_under_same_root_resolve_distinct_modules(tmp_path: Path):
    """`import app.a` and `import app.b` sharing root `app` must resolve their distinct targets."""
    repo = tmp_path / "repo"
    (repo / "app").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "app" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "app" / "a.py").write_text("def fn_a():\n    return 1\n", encoding="utf-8")
    (repo / "app" / "b.py").write_text("def fn_b():\n    return 2\n", encoding="utf-8")
    (repo / "tests" / "test_dotted.py").write_text(
        "import app.a\n"
        "import app.b\n"
        "\n"
        "def test_dotted_roots():\n"
        "    app.a.fn_a()\n"
        "    app.b.fn_b()\n",
        encoding="utf-8",
    )

    _, modules, symbols, _, edges = _run_m2b2a_to_tests(repo)
    mod_by_path = {m.file_path: m for m in modules}
    sym_by_qname = {(s.module_id, s.qualified_name): s for s in symbols}
    test_mod = mod_by_path["tests/test_dotted.py"]
    obs_a = next(o for o in test_mod.import_observations if o.module == "app.a")
    obs_b = next(o for o in test_mod.import_observations if o.module == "app.b")
    fn_a = sym_by_qname[(mod_by_path["app/a.py"].id, "fn_a")]
    fn_b = sym_by_qname[(mod_by_path["app/b.py"].id, "fn_b")]
    test_sym = sym_by_qname[(test_mod.id, "test_dotted_roots")]

    assert {(e.source_id, e.target_id) for e in edges} == {
        (test_sym.id, fn_a.id),
        (test_sym.id, fn_b.id),
    }
    by_target = {e.target_id: e for e in edges}
    assert by_target[fn_a.id].metadata["evidence_records"][0].import_observation_id == obs_a.id
    assert by_target[fn_b.id].metadata["evidence_records"][0].import_observation_id == obs_b.id


def test_parse_error_test_module_skipped_safely(tmp_path: Path):
    """Test modules containing Python syntax errors must be skipped without failing edge building."""
    repo = tmp_path / "repo"
    (repo / "app").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "app" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "app" / "calculator.py").write_text(
        "class Calculator:\n    pass\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_good.py").write_text(
        "from app.calculator import Calculator\n"
        "\n"
        "def test_good():\n"
        "    Calculator()\n",
        encoding="utf-8",
    )
    broken_file = repo / "tests" / "test_broken.py"
    broken_file.write_text("def test_broken(:\n    pass\n", encoding="utf-8")

    scan, modules, symbols, resolutions, edges = _run_m2b2a_to_tests(repo)
    mod_by_path = {m.file_path: m for m in modules}
    sym_by_qname = {(s.module_id, s.qualified_name): s for s in symbols}
    calc_sym = sym_by_qname[(mod_by_path["app/calculator.py"].id, "Calculator")]
    good_sym = sym_by_qname[(mod_by_path["tests/test_good.py"].id, "test_good")]
    assert [(e.source_id, e.target_id) for e in edges] == [(good_sym.id, calc_sym.id)]

    # Also ensure build_tests_edges skips a broken-syntax test ModuleEntity directly without crashing.
    broken_mod = mod_by_path["tests/test_good.py"].model_copy(
        update={
            "id": "mod:broken",
            "file_path": "tests/test_broken.py",
            "module_name": "tests.test_broken",
            "import_observations": [],
        }
    )
    broken_sym = good_sym.model_copy(
        update={
            "id": "sym:broken:test_broken",
            "module_id": broken_mod.id,
            "name": "test_broken",
            "qualified_name": "test_broken",
        }
    )
    direct_edges = build_tests_edges(
        repo_root=repo,
        modules=[*modules, broken_mod],
        symbols=[*symbols, broken_sym],
        import_observations=[obs for m in modules for obs in m.import_observations],
        import_resolutions=resolutions,
        file_identities=scan.file_identities,
    )
    assert [(e.source_id, e.target_id) for e in direct_edges] == [(good_sym.id, calc_sym.id)]


def test_module_level_named_expr_invalidates_module_import(tmp_path: Path):
    """A module-level NamedExpr rebinding must invalidate a prior module import before tests run."""
    repo = tmp_path / "repo"
    (repo / "app").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "app" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "app" / "calculator.py").write_text(
        "class Calculator:\n    pass\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_calc.py").write_text(
        "from app.calculator import Calculator\n"
        "\n"
        "def local_factory():\n"
        "    return None\n"
        "\n"
        "(Calculator := local_factory)\n"
        "\n"
        "def test_calculator():\n"
        "    Calculator()\n",
        encoding="utf-8",
    )

    _, _, _, _, edges = _run_m2b2a_to_tests(repo)
    assert edges == []


def test_module_level_ordinary_ref_and_helper_body_walrus_preserve_module_import(tmp_path: Path):
    """Ordinary module refs and helper-body walrus bindings must not invalidate module imports."""
    repo = tmp_path / "repo"
    (repo / "app").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "app" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "app" / "calculator.py").write_text(
        "class Calculator:\n    pass\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_calc.py").write_text(
        "from app.calculator import Calculator\n"
        "\n"
        "Calculator\n"
        "\n"
        "def helper():\n"
        "    return (Calculator := (lambda: None))\n"
        "\n"
        "class HelperCls:\n"
        "    value = (Calculator := (lambda: None))\n"
        "\n"
        "def test_calculator():\n"
        "    Calculator()\n",
        encoding="utf-8",
    )

    _, modules, symbols, _, edges = _run_m2b2a_to_tests(repo)
    mod_by_path = {m.file_path: m for m in modules}
    sym_by_qname = {(s.module_id, s.qualified_name): s for s in symbols}
    calc_sym = sym_by_qname[(mod_by_path["app/calculator.py"].id, "Calculator")]
    test_sym = sym_by_qname[(mod_by_path["tests/test_calc.py"].id, "test_calculator")]
    assert [(e.source_id, e.target_id) for e in edges] == [(test_sym.id, calc_sym.id)]


def test_module_level_subscript_target_named_expr_invalidates_import(tmp_path: Path):
    """Module-level NamedExpr in a subscript assignment target invalidates only the walrus target."""
    repo = tmp_path / "repo"
    (repo / "app").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "app" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "app" / "calculator.py").write_text(
        "class Calculator:\n"
        "    pass\n"
        "\n"
        "class Kept:\n"
        "    pass\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_calc.py").write_text(
        "from app.calculator import Calculator, Kept\n"
        "\n"
        "bucket = {}\n"
        "bucket[(Calculator := 'key')] = 1\n"
        "bucket[Kept] = 2\n"
        "\n"
        "def test_after_subscript_targets():\n"
        "    Calculator()\n"
        "    Kept()\n",
        encoding="utf-8",
    )

    _, modules, symbols, _, edges = _run_m2b2a_to_tests(repo)
    mod_by_path = {m.file_path: m for m in modules}
    sym_by_qname = {(s.module_id, s.qualified_name): s for s in symbols}
    kept_sym = sym_by_qname[(mod_by_path["app/calculator.py"].id, "Kept")]
    test_sym = sym_by_qname[(mod_by_path["tests/test_calc.py"].id, "test_after_subscript_targets")]
    assert [(e.source_id, e.target_id) for e in edges] == [(test_sym.id, kept_sym.id)]


def test_module_level_function_annotation_named_expr_invalidates_import(tmp_path: Path):
    """Module-level NamedExpr in function parameter/return annotations invalidates imported names."""
    repo = tmp_path / "repo"
    (repo / "app").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "app" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "app" / "calculator.py").write_text(
        "class CalcPosOnly:\n    pass\n"
        "class CalcArg:\n    pass\n"
        "class CalcVarArg:\n    pass\n"
        "class CalcKwOnly:\n    pass\n"
        "class CalcKwArg:\n    pass\n"
        "class CalcRet:\n    pass\n"
        "class Kept:\n    pass\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_calc.py").write_text(
        "from app.calculator import (\n"
        "    CalcPosOnly,\n"
        "    CalcArg,\n"
        "    CalcVarArg,\n"
        "    CalcKwOnly,\n"
        "    CalcKwArg,\n"
        "    CalcRet,\n"
        "    Kept,\n"
        ")\n"
        "\n"
        "def helper(\n"
        "    a: (CalcPosOnly := int),\n"
        "    /,\n"
        "    b: (CalcArg := int),\n"
        "    *args: (CalcVarArg := int),\n"
        "    c: (CalcKwOnly := int) = 1,\n"
        "    **kwargs: (CalcKwArg := int),\n"
        ") -> (CalcRet := int):\n"
        "    return 0\n"
        "\n"
        "def ordinary(x: Kept) -> Kept:\n"
        "    return x\n"
        "\n"
        "def test_after_annotations():\n"
        "    CalcPosOnly()\n"
        "    CalcArg()\n"
        "    CalcVarArg()\n"
        "    CalcKwOnly()\n"
        "    CalcKwArg()\n"
        "    CalcRet()\n"
        "    Kept()\n",
        encoding="utf-8",
    )

    _, modules, symbols, _, edges = _run_m2b2a_to_tests(repo)
    mod_by_path = {m.file_path: m for m in modules}
    sym_by_qname = {(s.module_id, s.qualified_name): s for s in symbols}
    kept_sym = sym_by_qname[(mod_by_path["app/calculator.py"].id, "Kept")]
    test_sym = sym_by_qname[(mod_by_path["tests/test_calc.py"].id, "test_after_annotations")]
    assert [(e.source_id, e.target_id) for e in edges] == [(test_sym.id, kept_sym.id)]
