"""FrameworkEntity and USES_FRAMEWORK edge builder (M2B.2e)."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Literal, Optional, Set, Tuple

from app.knowledge.ids import make_edge_id, make_framework_id
from app.knowledge.schema import (
    DependencyEntity,
    FrameworkEntity,
    ImportObservation,
    InferenceProvenance,
    KnowledgeEdge,
    RepositoryEntity,
)
from app.repository_scanner.config_analyzer import _FRAMEWORK_RULES

Confidence = Literal["high", "medium", "low"]


def build_frameworks(
    repository: RepositoryEntity,
    dependencies: Iterable[DependencyEntity],
    import_observations: Iterable[ImportObservation],
    commit_sha: Optional[str] = None,
    scanner_version: str = "0.1.0",
) -> Tuple[List[FrameworkEntity], List[KnowledgeEdge]]:
    """Deterministically infer FrameworkEntity nodes and USES_FRAMEWORK edges."""
    deps_by_norm: Dict[str, List[DependencyEntity]] = defaultdict(list)
    for dep in dependencies:
        if dep.ecosystem == "python":
            deps_by_norm[dep.normalized_name].append(dep)

    obs_by_root: Dict[str, Set[str]] = defaultdict(set)
    for obs in import_observations:
        if obs.level > 0:
            continue
        if obs.is_from_import:
            if obs.module:
                root = obs.module.split(".", 1)[0]
                obs_by_root[root].add(obs.id)
        else:
            for binding in obs.bindings:
                root = binding.imported_name.split(".", 1)[0]
                if root:
                    obs_by_root[root].add(obs.id)

    frameworks_by_id: Dict[str, FrameworkEntity] = {}
    edges_by_id: Dict[str, KnowledgeEdge] = {}

    for fw_name, category, pkg_names, import_roots in _FRAMEWORK_RULES:
        matching_dep_ids = sorted(
            {dep.id for pkg in pkg_names for dep in deps_by_norm.get(pkg, ())}
        )
        matching_obs_ids = sorted(
            {obs_id for root in import_roots for obs_id in obs_by_root.get(root, ())}
        )

        if not matching_dep_ids and not matching_obs_ids:
            continue

        if matching_dep_ids and matching_obs_ids:
            confidence: Confidence = "high"
            rule = "framework_manifest_and_import_match"
        elif matching_dep_ids:
            confidence = "medium"
            rule = "framework_manifest_only_match"
        else:
            confidence = "medium"
            rule = "framework_import_only_match"

        supporting_fact_ids = matching_dep_ids + [
            oid for oid in matching_obs_ids if oid not in set(matching_dep_ids)
        ]

        fw_id = make_framework_id(repository.id, fw_name.lower())
        provenance = InferenceProvenance(
            rule=rule,
            supporting_fact_ids=supporting_fact_ids,
            confidence=confidence,
            commit_sha=commit_sha,
            scanner_version=scanner_version,
        )
        frameworks_by_id[fw_id] = FrameworkEntity(
            id=fw_id,
            repo_id=repository.id,
            name=fw_name,
            category=category,
            provenance=provenance,
        )

        edge_id = make_edge_id("USES_FRAMEWORK", repository.id, fw_id)
        edges_by_id[edge_id] = KnowledgeEdge(
            id=edge_id,
            source_id=repository.id,
            target_id=fw_id,
            relation_type="USES_FRAMEWORK",
            metadata={},
            provenance=provenance,
        )

    frameworks = [frameworks_by_id[fid] for fid in sorted(frameworks_by_id.keys())]
    edges = [edges_by_id[eid] for eid in sorted(edges_by_id.keys())]
    return frameworks, edges
