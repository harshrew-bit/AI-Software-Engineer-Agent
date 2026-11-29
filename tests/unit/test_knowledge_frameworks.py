"""Unit tests for M2B.2e FrameworkEntity and USES_FRAMEWORK edge builder."""

from __future__ import annotations

import json
from pathlib import Path

from app.knowledge.configs import build_configurations_and_dependencies
from app.knowledge.fingerprints import (
    build_directory_hierarchy,
    build_repository_entity,
    extract_git_metadata,
)
from app.knowledge.frameworks import build_frameworks
from app.knowledge.modules import build_modules_and_symbols
from app.repository_scanner.scanner import RepositoryScanner


def _run_m2b2_frameworks(repo: Path):
    scan = RepositoryScanner().scan(repo)
    git_meta = extract_git_metadata(repo)
    repo_entity = build_repository_entity(repo, scan, git_meta)
    dirs, _ = build_directory_hierarchy(repo_entity, scan.files, commit_sha=git_meta.commit_sha)
    configs, deps, _ = build_configurations_and_dependencies(
        repository=repo_entity,
        directories=dirs,
        config_files=scan.config_files,
        commit_sha=git_meta.commit_sha,
    )
    modules, _, _ = build_modules_and_symbols(
        repository=repo_entity,
        directories=dirs,
        discovered_files=scan.files,
        python_modules=scan.python_modules,
        excluded_manifest_paths={c.file_path for c in configs},
        commit_sha=git_meta.commit_sha,
    )
    import_observations = [obs for m in modules for obs in m.import_observations]
    frameworks, fw_edges = build_frameworks(
        repository=repo_entity,
        dependencies=deps,
        import_observations=import_observations,
        commit_sha=git_meta.commit_sha,
    )
    return repo_entity, deps, import_observations, frameworks, fw_edges


def test_framework_inference_confidence_rules_provenance_and_metadata(tmp_path: Path):
    """Verify high/medium confidence, fact IDs, USES_FRAMEWORK metadata={}, and relative exclusions."""
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "fw-demo"\n'
        'dependencies = ["fastapi>=0.110", "pydantic>=2.0", "pydantic-settings>=2.0", "uvicorn>=0.29"]\n',
        encoding="utf-8",
    )
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "__init__.py").write_text("", encoding="utf-8")
    # Relative `from .pydantic import x` must NOT count as Pydantic import evidence
    (tmp_path / "app" / "pydantic.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "app" / "main.py").write_text(
        "from fastapi import FastAPI\n"
        "from pydantic import BaseModel\n"
        "from pydantic_settings import BaseSettings\n"
        "import sqlalchemy\n",
        encoding="utf-8",
    )
    (tmp_path / "app" / "rel_user.py").write_text("from .pydantic import x\n", encoding="utf-8")

    repo_entity, deps, obs_list, frameworks, fw_edges = _run_m2b2_frameworks(tmp_path)
    dep_by_norm = {d.normalized_name: d for d in deps}
    fw_by_name = {f.name: f for f in frameworks}
    edge_by_target = {e.target_id: e for e in fw_edges}

    assert set(fw_by_name.keys()) == {"FastAPI", "Pydantic", "Uvicorn", "SQLAlchemy"}

    # FastAPI & Pydantic: both manifest + import -> high confidence
    fastapi_fw = fw_by_name["FastAPI"]
    assert fastapi_fw.category == "web_framework"
    assert fastapi_fw.provenance.confidence == "high"
    assert fastapi_fw.provenance.rule == "framework_manifest_and_import_match"
    assert dep_by_norm["fastapi"].id in fastapi_fw.provenance.supporting_fact_ids
    assert any(oid.startswith("imp:") for oid in fastapi_fw.provenance.supporting_fact_ids)

    # Multi-package Pydantic deduplicates into single FrameworkEntity combining pydantic + pydantic-settings
    pyd_fw = fw_by_name["Pydantic"]
    assert pyd_fw.provenance.confidence == "high"
    assert dep_by_norm["pydantic"].id in pyd_fw.provenance.supporting_fact_ids
    assert dep_by_norm["pydantic-settings"].id in pyd_fw.provenance.supporting_fact_ids
    rel_obs_ids = {o.id for o in obs_list if o.level > 0}
    assert rel_obs_ids.isdisjoint(pyd_fw.provenance.supporting_fact_ids)

    # Uvicorn: manifest only -> medium
    uvi_fw = fw_by_name["Uvicorn"]
    assert uvi_fw.provenance.confidence == "medium"
    assert uvi_fw.provenance.rule == "framework_manifest_only_match"
    assert uvi_fw.provenance.supporting_fact_ids == [dep_by_norm["uvicorn"].id]

    # SQLAlchemy: import only -> medium
    sa_fw = fw_by_name["SQLAlchemy"]
    assert sa_fw.provenance.confidence == "medium"
    assert sa_fw.provenance.rule == "framework_import_only_match"
    assert len(sa_fw.provenance.supporting_fact_ids) == 1

    # USES_FRAMEWORK edge: metadata must be {} and provenance carries confidence & supporting_fact_ids
    assert len(fw_edges) == len(frameworks)
    for fw in frameworks:
        edge = edge_by_target[fw.id]
        assert edge.source_id == repo_entity.id
        assert edge.id == f"edge:USES_FRAMEWORK:{repo_entity.id}->{fw.id}"
        assert edge.metadata == {}
        assert edge.provenance == fw.provenance


def test_framework_inference_deterministic_across_repeated_runs(tmp_path: Path):
    """Verify repeated runs and reversed input order produce identical JSON."""
    (tmp_path / "requirements.txt").write_text("httpx>=0.27\npytest>=8.0\n", encoding="utf-8")
    (tmp_path / "test_app.py").write_text("import httpx\nimport pytest\n", encoding="utf-8")

    repo_entity, deps, obs_list, f1, e1 = _run_m2b2_frameworks(tmp_path)
    f2, e2 = build_frameworks(
        repository=repo_entity,
        dependencies=list(reversed(deps)),
        import_observations=list(reversed(obs_list)),
        commit_sha=repo_entity.commit_sha,
    )

    assert [f.model_dump_json() for f in f1] == [f.model_dump_json() for f in f2]
    assert [e.model_dump_json() for e in e1] == [e.model_dump_json() for e in e2]
    json.dumps([f.model_dump(mode="json") for f in f1])
