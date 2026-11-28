"""Unit tests for M2B.2b ConfigurationEntity, DependencyEntity, CONTAINS, and DECLARES."""

from __future__ import annotations

import json
import os
from pathlib import Path

from app.knowledge.configs import build_configurations_and_dependencies
from app.knowledge.fingerprints import (
    build_directory_hierarchy,
    build_repository_entity,
    extract_git_metadata,
)
from app.repository_scanner.models import ScanConfig
from app.repository_scanner.scanner import RepositoryScanner


def _run_m2b2a_and_b(repo: Path, scan_config: ScanConfig | None = None):
    scan = RepositoryScanner(scan_config).scan(repo)
    git_meta = extract_git_metadata(repo)
    repo_entity = build_repository_entity(repo, scan, git_meta)
    dirs, dir_edges = build_directory_hierarchy(
        repo_entity,
        scan.files,
        commit_sha=git_meta.commit_sha,
    )
    configs, deps, cfg_edges = build_configurations_and_dependencies(
        repository=repo_entity,
        directories=dirs,
        config_files=scan.config_files,
        commit_sha=git_meta.commit_sha,
    )
    return scan, repo_entity, dirs, dir_edges, configs, deps, cfg_edges


def test_all_seven_manifest_categories_and_metadata(tmp_path: Path):
    """Verify all 7 supported manifest categories produce ConfigurationEntity and DependencyEntity."""
    (tmp_path / "pyproject.toml").write_text(
        '[build-system]\nbuild-backend = "setuptools.build_meta"\n'
        '[project]\nname = "demo-app"\nversion = "1.2.3"\nrequires-python = ">=3.11"\n'
        'dependencies = ["FastAPI>=0.110"]\n'
        '[project.optional-dependencies]\ndev = ["pytest>=8.0"]\n'
        '[dependency-groups]\ntest = ["pytest>=8.2", "httpx>=0.27"]\n',
        encoding="utf-8",
    )
    (tmp_path / "requirements.txt").write_text("PyYAML>=6.0\n", encoding="utf-8")
    (tmp_path / "setup.cfg").write_text(
        "[metadata]\nname = demo-cfg\nversion = 0.1.0\n"
        "[options]\ninstall_requires =\n    pydantic>=2.0\n",
        encoding="utf-8",
    )
    (tmp_path / "setup.py").write_text(
        "from setuptools import setup\n"
        "setup(name='demo-setup', version='0.2.0', install_requires=['requests>=2.31'])\n",
        encoding="utf-8",
    )
    (tmp_path / "Pipfile").write_text(
        '[packages]\nscikit_learn = ">=1.4"\n'
        '[dev-packages]\npytest = "*"\n',
        encoding="utf-8",
    )
    (tmp_path / "package.json").write_text(
        '{"name": "web-ui", "version": "2.0.0", '
        '"dependencies": {"@Types/Node": "^20.0.0", "react": "^18.2.0"}, '
        '"devDependencies": {"vitest": "^1.0.0"}}',
        encoding="utf-8",
    )
    (tmp_path / "Cargo.toml").write_text(
        '[package]\nname = "rust-core"\nversion = "0.3.0"\n'
        '[dependencies]\nserde_json = "1.0"\n',
        encoding="utf-8",
    )

    _, repo_entity, _, _, configs, deps, cfg_edges = _run_m2b2a_and_b(tmp_path)

    file_types = {c.file_path: c.file_type for c in configs}
    assert file_types == {
        "Cargo.toml": "Cargo.toml",
        "Pipfile": "Pipfile",
        "package.json": "package.json",
        "pyproject.toml": "pyproject.toml",
        "requirements.txt": "requirements.txt",
        "setup.cfg": "setup.cfg",
        "setup.py": "setup.py",
    }

    by_cfg_path = {c.file_path: c for c in configs}
    assert by_cfg_path["pyproject.toml"].project_name == "demo-app"
    assert by_cfg_path["pyproject.toml"].project_version == "1.2.3"
    assert by_cfg_path["pyproject.toml"].requires_python == ">=3.11"
    assert by_cfg_path["pyproject.toml"].provenance.extraction_method == "tomllib"
    assert by_cfg_path["requirements.txt"].provenance.extraction_method == "requirements_parser"
    assert by_cfg_path["setup.py"].provenance.extraction_method == "ast_parser"
    assert by_cfg_path["setup.cfg"].provenance.extraction_method == "configparser"
    assert by_cfg_path["package.json"].provenance.extraction_method == "json_parser"

    dep_map = {(d.ecosystem, d.normalized_name): d for d in deps}
    assert ("python", "fastapi") in dep_map
    assert ("python", "pyyaml") in dep_map
    assert ("python", "pydantic") in dep_map
    assert ("python", "requests") in dep_map
    assert ("python", "scikit-learn") in dep_map
    # npm preserves scoped @types/node without URL encoding
    assert ("npm", "@types/node") in dep_map
    assert dep_map[("npm", "@types/node")].id == f"dep:{repo_entity.id}:npm:@types/node"
    assert dep_map[("npm", "@types/node")].known_import_roots == []
    # Cargo normalizes underscores to hyphens
    assert ("cargo", "serde-json") in dep_map
    assert dep_map[("cargo", "serde-json")].id == f"dep:{repo_entity.id}:cargo:serde-json"
    assert dep_map[("cargo", "serde-json")].known_import_roots == []

    # known_import_roots for Python aliases
    assert dep_map[("python", "pyyaml")].known_import_roots == ["yaml"]
    assert dep_map[("python", "scikit-learn")].known_import_roots == ["sklearn"]
    assert dep_map[("python", "fastapi")].known_import_roots == ["fastapi"]

    # Root manifests contained directly by RepositoryEntity
    contains_edges = [e for e in cfg_edges if e.relation_type == "CONTAINS"]
    assert len(contains_edges) == 7
    assert all(e.source_id == repo_entity.id for e in contains_edges)


def test_duplicate_declarations_and_same_manifest_declares_aggregation(tmp_path: Path):
    """Verify duplicate dependency deduplication, provenance tie-break, and DECLARES aggregation."""
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "demo"\n'
        'dependencies = ["Pydantic>=2.0"]\n'
        '[project.optional-dependencies]\ndev = ["pytest>=8.0", "pytest>=8.0"]\n'
        '[dependency-groups]\ntest = ["pytest>=8.2"]\n',
        encoding="utf-8",
    )
    (tmp_path / "requirements-dev.txt").write_text("pydantic==2.7.0\n", encoding="utf-8")

    _, _, _, _, configs, deps, cfg_edges = _run_m2b2a_and_b(tmp_path)
    cfg_by_path = {c.file_path: c for c in configs}
    dep_by_name = {d.normalized_name: d for d in deps}

    pydantic_dep = dep_by_name["pydantic"]
    assert [(s.source_file, s.group, s.specifier) for s in pydantic_dep.specifiers] == [
        ("pyproject.toml", "default", "Pydantic>=2.0"),
        ("requirements-dev.txt", "dev", "pydantic==2.7.0"),
    ]
    # Deterministic provenance from first sorted declaration (pyproject.toml)
    assert pydantic_dep.provenance.source_file == "pyproject.toml"
    assert pydantic_dep.provenance.extraction_method == "tomllib"

    # DECLARES edges: aggregated per (cfg_id, dep_id) so pytest in 2 groups produces 1 edge
    pytest_dep = dep_by_name["pytest"]
    declares_edges = [
        e
        for e in cfg_edges
        if e.relation_type == "DECLARES"
        and e.source_id == cfg_by_path["pyproject.toml"].id
        and e.target_id == pytest_dep.id
    ]
    assert len(declares_edges) == 1
    assert declares_edges[0].metadata["declarations"] == [
        {"group": "group:test", "specifier": "pytest>=8.2"},
        {"group": "optional:dev", "specifier": "pytest>=8.0"},
    ]


def test_cross_ecosystem_identity_nested_containment_and_determinism(tmp_path: Path):
    """Verify cross-ecosystem separation, nested manifest CONTAINS, and deterministic JSON."""
    (tmp_path / "services" / "api").mkdir(parents=True)
    (tmp_path / "services" / "api" / "requirements.txt").write_text("requests>=2.31\n", encoding="utf-8")
    (tmp_path / "services" / "web").mkdir(parents=True)
    (tmp_path / "services" / "web" / "package.json").write_text(
        '{"name": "web", "dependencies": {"requests": "^2.88.0"}}',
        encoding="utf-8",
    )

    _, _, dirs1, _, configs1, deps1, edges1 = _run_m2b2a_and_b(tmp_path)
    _, _, _, _, configs2, deps2, edges2 = _run_m2b2a_and_b(tmp_path)

    assert [c.model_dump_json() for c in configs1] == [c.model_dump_json() for c in configs2]
    assert [d.model_dump_json() for d in deps1] == [d.model_dump_json() for d in deps2]
    assert [e.model_dump_json() for e in edges1] == [e.model_dump_json() for e in edges2]

    # Same package name in Python and npm produces two distinct DependencyEntity records
    assert len(deps1) == 2
    assert {(d.ecosystem, d.normalized_name) for d in deps1} == {
        ("python", "requests"),
        ("npm", "requests"),
    }

    dirs_by_path = {d.path: d for d in dirs1}
    cfg_by_path = {c.file_path: c for c in configs1}
    contains_by_target = {e.target_id: e for e in edges1 if e.relation_type == "CONTAINS"}

    assert (
        contains_by_target[cfg_by_path["services/api/requirements.txt"].id].source_id
        == dirs_by_path["services/api"].id
    )
    assert (
        contains_by_target[cfg_by_path["services/web/package.json"].id].source_id
        == dirs_by_path["services/web"].id
    )


def test_malformed_and_skipped_manifests(tmp_path: Path):
    """Verify malformed manifests emit ConfigurationEntity + CONTAINS; skipped manifests emit none."""
    (tmp_path / "pyproject.toml").write_text("[broken toml", encoding="utf-8")
    (tmp_path / "package.json").write_text("{broken json", encoding="utf-8")
    (tmp_path / "requirements.txt").write_text("a" * 200, encoding="utf-8")  # oversized
    locked_req = tmp_path / "requirements-locked.txt"
    locked_req.write_text("flask>=3.0\n", encoding="utf-8")
    os.chmod(locked_req, 0o000)

    try:
        cfg = ScanConfig(max_file_size_bytes=50)
        _, _, _, _, configs, deps, edges = _run_m2b2a_and_b(tmp_path, cfg)

        cfg_paths = [c.file_path for c in configs]
        assert "pyproject.toml" in cfg_paths
        assert "package.json" in cfg_paths
        assert "requirements.txt" not in cfg_paths
        if os.geteuid() != 0:
            assert "requirements-locked.txt" not in cfg_paths

        assert deps == []
        assert all(e.relation_type == "CONTAINS" for e in edges)
        # Deterministic JSON serialization check
        json.dumps([c.model_dump(mode="json") for c in configs])
    finally:
        os.chmod(locked_req, 0o644)
