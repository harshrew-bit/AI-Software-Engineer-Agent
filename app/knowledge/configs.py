"""ConfigurationEntity, DependencyEntity, and DECLARES/CONTAINS edge builders (M2B.2b)."""

from __future__ import annotations

from collections import defaultdict
from pathlib import PurePosixPath
from typing import Dict, Iterable, List, Literal, Optional, Set, Tuple

from app.knowledge.ids import (
    make_configuration_id,
    make_dependency_id,
    make_edge_id,
)
from app.knowledge.schema import (
    ConfigurationEntity,
    DependencyEntity,
    DependencySpecifier,
    DirectoryEntity,
    FactProvenance,
    KnowledgeEdge,
    RepositoryEntity,
)
from app.repository_scanner.config_analyzer import normalize_package_name
from app.repository_scanner.models import ConfigFileInfo

Ecosystem = Literal["python", "npm", "cargo"]

_FILE_TYPE_TO_ECOSYSTEM: Dict[str, Ecosystem] = {
    "pyproject.toml": "python",
    "requirements.txt": "python",
    "setup.cfg": "python",
    "setup.py": "python",
    "Pipfile": "python",
    "package.json": "npm",
    "Cargo.toml": "cargo",
}

_FILE_TYPE_TO_EXTRACTION_METHOD: Dict[str, str] = {
    "pyproject.toml": "tomllib",
    "Cargo.toml": "tomllib",
    "Pipfile": "tomllib",
    "requirements.txt": "requirements_parser",
    "setup.py": "ast_parser",
    "setup.cfg": "configparser",
    "package.json": "json_parser",
}

_PACKAGE_TO_IMPORT_ROOTS: Dict[str, Tuple[str, ...]] = {
    "beautifulsoup4": ("bs4",),
    "pillow": ("PIL",),
    "pygithub": ("github",),
    "python-dotenv": ("dotenv",),
    "pyyaml": ("yaml",),
    "scikit-learn": ("sklearn",),
}


def get_manifest_ecosystem(file_type: str) -> Ecosystem:
    """Map ConfigFileInfo.file_type to canonical DependencyEntity.ecosystem."""
    ecosystem = _FILE_TYPE_TO_ECOSYSTEM.get(file_type)
    if ecosystem is None:
        raise ValueError(f"Unsupported manifest file_type: {file_type!r}")
    return ecosystem


def get_manifest_extraction_method(file_type: str) -> str:
    """Map ConfigFileInfo.file_type to FactProvenance.extraction_method."""
    return _FILE_TYPE_TO_EXTRACTION_METHOD.get(file_type, "config_analyzer")


def normalize_dependency_name(name: str, ecosystem: Ecosystem) -> str:
    """Normalize a dependency name according to its ecosystem rules."""
    if ecosystem == "python":
        return normalize_package_name(name)
    if ecosystem == "npm":
        return name.strip().lower()
    if ecosystem == "cargo":
        return name.strip().lower().replace("_", "-")
    raise ValueError(f"Unsupported ecosystem: {ecosystem!r}")


def derive_known_import_roots(normalized_name: str, ecosystem: Ecosystem) -> List[str]:
    """Derive deterministic known Python import roots for a declared dependency."""
    if ecosystem != "python":
        return []
    mapped = _PACKAGE_TO_IMPORT_ROOTS.get(normalized_name)
    if mapped is not None:
        return sorted(set(mapped))
    return [normalized_name.replace("-", "_")]


def build_configurations_and_dependencies(
    repository: RepositoryEntity,
    directories: Iterable[DirectoryEntity],
    config_files: Iterable[ConfigFileInfo],
    commit_sha: Optional[str] = None,
    scanner_version: str = "0.1.0",
) -> Tuple[List[ConfigurationEntity], List[DependencyEntity], List[KnowledgeEdge]]:
    """Build ConfigurationEntity, DependencyEntity, CONTAINS, and DECLARES edges.

    Consumes existing ConfigFileInfo (and ConfigFileInfo.dependencies) without
    expanding scanner manifest parsing.
    """
    dirs_by_path: Dict[str, DirectoryEntity] = {d.path: d for d in directories}

    configs_by_id: Dict[str, ConfigurationEntity] = {}
    edges_by_id: Dict[str, KnowledgeEdge] = {}

    # Keyed by (ecosystem, normalized_name)
    dep_specifier_tuples: Dict[Tuple[Ecosystem, str], Set[Tuple[str, str, str]]] = defaultdict(set)
    # Keyed by (cfg_id, dep_id)
    declares_tuples: Dict[Tuple[str, str], Set[Tuple[str, str]]] = defaultdict(set)
    cfg_by_file_path: Dict[str, ConfigurationEntity] = {}

    for cfg_info in sorted(config_files, key=lambda c: c.file_path):
        ecosystem = get_manifest_ecosystem(cfg_info.file_type)
        extraction_method = get_manifest_extraction_method(cfg_info.file_type)
        cfg_id = make_configuration_id(repository.id, cfg_info.file_path)

        cfg_prov = FactProvenance(
            source_file=cfg_info.file_path,
            extraction_method=extraction_method,
            commit_sha=commit_sha,
            scanner_version=scanner_version,
        )
        cfg_entity = ConfigurationEntity(
            id=cfg_id,
            repo_id=repository.id,
            file_path=cfg_info.file_path,
            file_type=cfg_info.file_type,
            project_name=cfg_info.project_name,
            project_version=cfg_info.project_version,
            requires_python=cfg_info.requires_python,
            metadata=dict(cfg_info.metadata),
            provenance=cfg_prov,
        )
        configs_by_id[cfg_id] = cfg_entity
        cfg_by_file_path[cfg_info.file_path] = cfg_entity

        parent_rel = PurePosixPath(cfg_info.file_path).parent.as_posix()
        if parent_rel in ("", "."):
            container_id = repository.id
        else:
            parent_dir = dirs_by_path.get(parent_rel)
            if parent_dir is None:
                raise ValueError(
                    f"Missing parent DirectoryEntity for manifest '{cfg_info.file_path}' "
                    f"(expected directory '{parent_rel}')"
                )
            container_id = parent_dir.id

        contains_id = make_edge_id("CONTAINS", container_id, cfg_id)
        edges_by_id[contains_id] = KnowledgeEdge(
            id=contains_id,
            source_id=container_id,
            target_id=cfg_id,
            relation_type="CONTAINS",
            metadata={"path": cfg_info.file_path},
            provenance=FactProvenance(
                source_file=cfg_info.file_path,
                extraction_method="file_discovery",
                commit_sha=commit_sha,
                scanner_version=scanner_version,
            ),
        )

        for dep_info in cfg_info.dependencies:
            norm_name = normalize_dependency_name(dep_info.name, ecosystem)
            if not norm_name:
                continue
            dep_id = make_dependency_id(repository.id, ecosystem, norm_name)
            dep_specifier_tuples[(ecosystem, norm_name)].add(
                (cfg_info.file_path, dep_info.group, dep_info.specifier)
            )
            declares_tuples[(cfg_id, dep_id)].add((dep_info.group, dep_info.specifier))

    deps_by_id: Dict[str, DependencyEntity] = {}
    for (ecosystem, norm_name), raw_specs in sorted(dep_specifier_tuples.items()):
        sorted_specs = sorted(raw_specs)
        first_source_file, _, _ = sorted_specs[0]
        first_cfg = cfg_by_file_path[first_source_file]
        dep_id = make_dependency_id(repository.id, ecosystem, norm_name)

        deps_by_id[dep_id] = DependencyEntity(
            id=dep_id,
            repo_id=repository.id,
            normalized_name=norm_name,
            ecosystem=ecosystem,
            specifiers=[
                DependencySpecifier(
                    source_file=src,
                    group=grp,
                    specifier=spec,
                )
                for src, grp, spec in sorted_specs
            ],
            known_import_roots=derive_known_import_roots(norm_name, ecosystem),
            provenance=FactProvenance(
                source_file=first_cfg.file_path,
                extraction_method=first_cfg.provenance.extraction_method,
                commit_sha=commit_sha,
                scanner_version=scanner_version,
            ),
        )

    for (cfg_id, dep_id), raw_decls in sorted(declares_tuples.items()):
        cfg_entity = configs_by_id[cfg_id]
        edge_id = make_edge_id("DECLARES", cfg_id, dep_id)
        declarations = [
            {"group": grp, "specifier": spec}
            for grp, spec in sorted(raw_decls)
        ]
        edges_by_id[edge_id] = KnowledgeEdge(
            id=edge_id,
            source_id=cfg_id,
            target_id=dep_id,
            relation_type="DECLARES",
            metadata={"declarations": declarations},
            provenance=cfg_entity.provenance,
        )

    configurations = sorted(configs_by_id.values(), key=lambda c: c.file_path)
    dependencies = sorted(deps_by_id.values(), key=lambda d: d.id)
    edges = [edges_by_id[eid] for eid in sorted(edges_by_id.keys())]
    return configurations, dependencies, edges
