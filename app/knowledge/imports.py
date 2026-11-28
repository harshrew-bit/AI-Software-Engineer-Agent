"""Deterministic Python import resolution and IMPORTS edge builder (M2B.2d)."""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import PurePosixPath
from typing import Dict, Iterable, List, Literal, Optional, Sequence, Set, Tuple

from app.knowledge.fingerprints import SnapshotConsistencyError
from app.knowledge.ids import make_edge_id, make_import_resolution_id
from app.knowledge.schema import (
    DependencyEntity,
    ImportBinding,
    ImportObservation,
    ImportResolution,
    InferenceProvenance,
    KnowledgeEdge,
    ModuleEntity,
    SymbolEntity,
)
from app.repository_scanner.config_analyzer import normalize_package_name

Confidence = Literal["high", "medium", "low"]
TargetKind = Literal[
    "internal_module",
    "stdlib",
    "external_dependency",
    "ambiguous",
    "unresolved",
]
UnresolvedReason = Literal[
    "not_in_repo_or_manifests",
    "imported_name_not_found",
    "ambiguous_distribution_match",
    "relative_out_of_bounds",
    "dynamic_or_empty",
]

IMPORT_ROOT_TO_PACKAGE: Dict[str, str] = {
    "PIL": "pillow",
    "bs4": "beautifulsoup4",
    "dotenv": "python-dotenv",
    "github": "pygithub",
    "sklearn": "scikit-learn",
    "yaml": "pyyaml",
}

_CONFIDENCE_RANK: Dict[Confidence, int] = {
    "high": 0,
    "medium": 1,
    "low": 2,
}


def _compute_local_name(obs: ImportObservation, binding: ImportBinding) -> str:
    """Compute Python local-scope binding name for an ImportBinding."""
    if obs.is_from_import:
        return binding.local_alias or binding.imported_name
    return binding.local_alias or binding.imported_name.split(".", 1)[0]


def _resolve_relative_package(
    source_module: ModuleEntity,
    obs: ImportObservation,
) -> Optional[str]:
    """Resolve relative import level against source_module's package context.

    Returns the resolved dotted package prefix (which may be '' when impossible only
    for invalid root cases) or None if the relative level escapes the repository boundary.
    """
    parts = list(PurePosixPath(source_module.file_path).parts)
    pkg_parts = parts[:-1]  # Directory segments enclosing either __init__.py or a regular .py file
    if obs.level > len(pkg_parts):
        return None
    kept = len(pkg_parts) - (obs.level - 1)
    base_parts = pkg_parts[:kept]
    if obs.module:
        return ".".join([*base_parts, obs.module])
    return ".".join(base_parts)


def _find_dependency_matches(
    dotted_import_path: str,
    python_deps: Sequence[DependencyEntity],
) -> Tuple[Optional[DependencyEntity], List[DependencyEntity], str]:
    """Match a dotted import path against declared Python DependencyEntities.

    Returns (single_match, ambiguous_candidates, rule_name).
    """
    if not dotted_import_path:
        return None, [], "not_in_repo_or_manifests"

    deps_by_norm: Dict[str, DependencyEntity] = {}
    deps_by_root: Dict[str, List[DependencyEntity]] = defaultdict(list)
    for dep in python_deps:
        deps_by_norm[dep.normalized_name] = dep
        for root in dep.known_import_roots:
            deps_by_root[root].append(dep)

    segments = [seg for seg in dotted_import_path.split(".") if seg]
    if not segments:
        return None, [], "not_in_repo_or_manifests"

    # Step 3: Longest-prefix / two-segment namespace matching (e.g., google.genai -> google-genai)
    for prefix_len in range(len(segments), 1, -1):
        prefix_dotted = ".".join(segments[:prefix_len])
        prefix_norm = normalize_package_name("-".join(segments[:prefix_len]))
        candidates_by_id: Dict[str, DependencyEntity] = {}

        if prefix_norm in deps_by_norm:
            dep = deps_by_norm[prefix_norm]
            candidates_by_id[dep.id] = dep
        for dep in deps_by_root.get(prefix_dotted, ()):
            candidates_by_id[dep.id] = dep

        if len(candidates_by_id) == 1:
            dep = next(iter(candidates_by_id.values()))
            return dep, [], "namespace_prefix_match"
        if len(candidates_by_id) > 1:
            ordered = sorted(candidates_by_id.values(), key=lambda d: d.id)
            return None, ordered, "ambiguous_distribution_match"

    # Step 4: Known import-root alias and normalized distribution-name matching
    root_seg = segments[0]
    exact_by_id: Dict[str, DependencyEntity] = {}

    alias_pkg = IMPORT_ROOT_TO_PACKAGE.get(root_seg)
    if alias_pkg and alias_pkg in deps_by_norm:
        dep = deps_by_norm[alias_pkg]
        exact_by_id[dep.id] = dep

    norm_root = normalize_package_name(root_seg)
    if norm_root in deps_by_norm:
        dep = deps_by_norm[norm_root]
        exact_by_id[dep.id] = dep

    for dep in deps_by_root.get(root_seg, ()):
        exact_by_id[dep.id] = dep

    if len(exact_by_id) == 1:
        dep = next(iter(exact_by_id.values()))
        rule = "import_root_alias_match" if (alias_pkg and dep.normalized_name == alias_pkg) else "normalized_dep_match"
        return dep, [], rule
    if len(exact_by_id) > 1:
        ordered = sorted(exact_by_id.values(), key=lambda d: d.id)
        return None, ordered, "ambiguous_distribution_match"

    # Shared namespace root ambiguity check (e.g., `import google` with google-auth + google-genai)
    ns_prefix = f"{norm_root}-"
    ns_matches = sorted(
        (dep for norm, dep in deps_by_norm.items() if norm.startswith(ns_prefix)),
        key=lambda d: d.id,
    )
    if len(ns_matches) > 1:
        return None, ns_matches, "ambiguous_distribution_match"

    return None, [], "not_in_repo_or_manifests"


def _resolve_single_binding(
    source_module: ModuleEntity,
    obs: ImportObservation,
    binding: ImportBinding,
    modules_by_name: Dict[str, ModuleEntity],
    top_symbols_by_mod_and_name: Dict[Tuple[str, str], SymbolEntity],
    python_deps: Sequence[DependencyEntity],
    commit_sha: Optional[str],
    scanner_version: str,
) -> ImportResolution:
    """Resolve one ImportObservation binding deterministically."""
    local_name = _compute_local_name(obs, binding)
    res_id = make_import_resolution_id(obs.id, binding.binding_ordinal)

    def make_res(
        *,
        target_kind: TargetKind,
        rule: str,
        supporting_fact_ids: List[str],
        confidence: Confidence = "high",
        target_id: Optional[str] = None,
        resolved_symbol_id: Optional[str] = None,
        candidate_target_ids: Optional[List[str]] = None,
        resolved_module_name: Optional[str] = None,
        unresolved_reason: Optional[UnresolvedReason] = None,
    ) -> ImportResolution:
        return ImportResolution(
            resolution_id=res_id,
            observation_id=obs.id,
            binding_ordinal=binding.binding_ordinal,
            imported_name=binding.imported_name,
            local_name=local_name,
            local_alias=binding.local_alias,
            target_kind=target_kind,
            target_id=target_id,
            resolved_symbol_id=resolved_symbol_id,
            candidate_target_ids=candidate_target_ids or [],
            resolved_module_name=resolved_module_name,
            unresolved_reason=unresolved_reason,
            provenance=InferenceProvenance(
                rule=rule,
                supporting_fact_ids=supporting_fact_ids,
                confidence=confidence,
                commit_sha=commit_sha,
                scanner_version=scanner_version,
            ),
        )

    # Relative imports (`obs.level > 0`) are scoped strictly to internal modules.
    if obs.level > 0:
        resolved_pkg = _resolve_relative_package(source_module, obs)
        if resolved_pkg is None:
            return make_res(
                target_kind="unresolved",
                rule="relative_out_of_bounds",
                supporting_fact_ids=[obs.id],
                unresolved_reason="relative_out_of_bounds",
            )

        if binding.imported_name == "*":
            return make_res(
                target_kind="unresolved",
                rule="dynamic_or_empty",
                supporting_fact_ids=[obs.id],
                confidence="low",
                unresolved_reason="dynamic_or_empty",
            )

        candidate_submod = (
            f"{resolved_pkg}.{binding.imported_name}"
            if resolved_pkg
            else binding.imported_name
        )
        if candidate_submod in modules_by_name:
            target_mod = modules_by_name[candidate_submod]
            return make_res(
                target_kind="internal_module",
                target_id=target_mod.id,
                resolved_symbol_id=None,
                resolved_module_name=candidate_submod,
                rule="relative_module_lookup",
                supporting_fact_ids=[obs.id, target_mod.id],
            )

        if resolved_pkg in modules_by_name:
            containing_mod = modules_by_name[resolved_pkg]
            top_sym = top_symbols_by_mod_and_name.get((containing_mod.id, binding.imported_name))
            if top_sym is not None:
                return make_res(
                    target_kind="internal_module",
                    target_id=containing_mod.id,
                    resolved_symbol_id=top_sym.id,
                    resolved_module_name=resolved_pkg,
                    rule="relative_module_lookup",
                    supporting_fact_ids=[obs.id, containing_mod.id, top_sym.id],
                )
            if containing_mod.parse_error is None:
                return make_res(
                    target_kind="unresolved",
                    resolved_module_name=resolved_pkg,
                    unresolved_reason="imported_name_not_found",
                    rule="imported_name_not_found",
                    supporting_fact_ids=[obs.id, containing_mod.id],
                )

        return make_res(
            target_kind="unresolved",
            rule="not_in_repo_or_manifests",
            supporting_fact_ids=[obs.id],
            unresolved_reason="not_in_repo_or_manifests",
        )

    # Absolute star imports cannot be statically bound.
    if binding.imported_name == "*":
        return make_res(
            target_kind="unresolved",
            rule="dynamic_or_empty",
            supporting_fact_ids=[obs.id],
            confidence="low",
            unresolved_reason="dynamic_or_empty",
        )

    # 1. Internal module resolution (takes precedence over external dependencies and stdlib).
    if obs.is_from_import:
        resolved_pkg = obs.module
        candidate_submod = (
            f"{resolved_pkg}.{binding.imported_name}"
            if resolved_pkg
            else binding.imported_name
        )
        if candidate_submod in modules_by_name:
            target_mod = modules_by_name[candidate_submod]
            return make_res(
                target_kind="internal_module",
                target_id=target_mod.id,
                resolved_symbol_id=None,
                resolved_module_name=candidate_submod,
                rule="submodule_lookup",
                supporting_fact_ids=[obs.id, target_mod.id],
            )

        if resolved_pkg in modules_by_name:
            containing_mod = modules_by_name[resolved_pkg]
            top_sym = top_symbols_by_mod_and_name.get((containing_mod.id, binding.imported_name))
            if top_sym is not None:
                return make_res(
                    target_kind="internal_module",
                    target_id=containing_mod.id,
                    resolved_symbol_id=top_sym.id,
                    resolved_module_name=resolved_pkg,
                    rule="internal_module_lookup",
                    supporting_fact_ids=[obs.id, containing_mod.id, top_sym.id],
                )
            if containing_mod.parse_error is None:
                return make_res(
                    target_kind="unresolved",
                    resolved_module_name=resolved_pkg,
                    unresolved_reason="imported_name_not_found",
                    rule="imported_name_not_found",
                    supporting_fact_ids=[obs.id, containing_mod.id],
                )
            return make_res(
                target_kind="unresolved",
                resolved_module_name=resolved_pkg,
                unresolved_reason="not_in_repo_or_manifests",
                rule="not_in_repo_or_manifests",
                supporting_fact_ids=[obs.id],
            )
    else:
        full_mod = binding.imported_name
        if full_mod in modules_by_name:
            target_mod = modules_by_name[full_mod]
            return make_res(
                target_kind="internal_module",
                target_id=target_mod.id,
                resolved_symbol_id=None,
                resolved_module_name=full_mod,
                rule="internal_module_lookup",
                supporting_fact_ids=[obs.id, target_mod.id],
            )

    # 2. Standard library resolution using sys.stdlib_module_names
    dotted_target = obs.module if obs.is_from_import else binding.imported_name
    root_mod = dotted_target.split(".", 1)[0] if dotted_target else ""
    if root_mod and root_mod in sys.stdlib_module_names:
        return make_res(
            target_kind="stdlib",
            resolved_module_name=root_mod,
            rule="stdlib_lookup",
            supporting_fact_ids=[obs.id],
        )

    # 3 & 4. External dependency matching (longest-prefix/namespace, aliases, PEP 503 normalized)
    lookup_paths: List[str] = []
    if obs.is_from_import:
        if obs.module:
            lookup_paths.append(f"{obs.module}.{binding.imported_name}")
            lookup_paths.append(obs.module)
    else:
        lookup_paths.append(binding.imported_name)

    for path in lookup_paths:
        dep_match, ambiguous_candidates, rule_name = _find_dependency_matches(path, python_deps)
        if dep_match is not None:
            return make_res(
                target_kind="external_dependency",
                target_id=dep_match.id,
                resolved_module_name=dotted_target or None,
                rule=rule_name,
                supporting_fact_ids=[obs.id, dep_match.id],
            )
        if ambiguous_candidates:
            candidate_ids = [d.id for d in ambiguous_candidates]
            return make_res(
                target_kind="ambiguous",
                candidate_target_ids=candidate_ids,
                unresolved_reason="ambiguous_distribution_match",
                rule="ambiguous_distribution_match",
                supporting_fact_ids=[obs.id, *candidate_ids],
                confidence="low",
            )

    # 5. Unresolved fallback
    return make_res(
        target_kind="unresolved",
        rule="not_in_repo_or_manifests",
        supporting_fact_ids=[obs.id],
        unresolved_reason="not_in_repo_or_manifests",
    )


def _index_modules_by_name(modules: Sequence[ModuleEntity]) -> Dict[str, ModuleEntity]:
    """Index ModuleEntities by module_name with deterministic Python package precedence.

    When both a package ``__init__.py`` and a standalone ``.py`` file share the
    same ``module_name`` (e.g. ``app/__init__.py`` and ``app.py``), Python import
    resolution selects the package ``__init__.py`` regardless of input or
    lexical order. Any unresolvable collision fails explicitly.
    """
    grouped: Dict[str, List[ModuleEntity]] = defaultdict(list)
    for mod in modules:
        grouped[mod.module_name].append(mod)

    indexed: Dict[str, ModuleEntity] = {}
    for mod_name, group in sorted(grouped.items()):
        if len(group) == 1:
            indexed[mod_name] = group[0]
            continue

        pkg_inits = [m for m in group if PurePosixPath(m.file_path).name == "__init__.py"]
        non_inits = [m for m in group if PurePosixPath(m.file_path).name != "__init__.py"]
        if len(pkg_inits) == 1 and len(non_inits) == 1:
            indexed[mod_name] = pkg_inits[0]
            continue

        colliding_paths = sorted(m.file_path for m in group)
        raise SnapshotConsistencyError(
            f"Ambiguous duplicate module_name {mod_name!r} across {colliding_paths}"
        )

    return indexed


def resolve_imports(
    modules: Iterable[ModuleEntity],
    symbols: Iterable[SymbolEntity],
    dependencies: Iterable[DependencyEntity],
    commit_sha: Optional[str] = None,
    scanner_version: str = "0.1.0",
) -> Tuple[List[ImportResolution], List[KnowledgeEdge]]:
    """Deterministically resolve all ImportObservations and emit deduplicated IMPORTS edges."""
    sorted_modules = sorted(modules, key=lambda m: m.file_path)
    modules_by_name = _index_modules_by_name(sorted_modules)

    top_symbols_by_mod_and_name: Dict[Tuple[str, str], SymbolEntity] = {}
    for sym in sorted(symbols, key=lambda s: (s.module_id, s.start_line, s.id)):
        if sym.parent_symbol_id is None:
            top_symbols_by_mod_and_name.setdefault((sym.module_id, sym.name), sym)

    python_deps = sorted(
        (d for d in dependencies if d.ecosystem == "python"),
        key=lambda d: d.id,
    )

    resolutions: List[ImportResolution] = []
    # Keyed by (source_module_id, target_id, observation_id) -> list of contributing ImportResolutions
    edge_groups: Dict[Tuple[str, str, str], List[ImportResolution]] = defaultdict(list)
    obs_by_id: Dict[str, ImportObservation] = {}
    mod_by_obs_id: Dict[str, ModuleEntity] = {}

    for mod in sorted_modules:
        for obs in mod.import_observations:
            obs_by_id[obs.id] = obs
            mod_by_obs_id[obs.id] = mod
            for binding in obs.bindings:
                res = _resolve_single_binding(
                    source_module=mod,
                    obs=obs,
                    binding=binding,
                    modules_by_name=modules_by_name,
                    top_symbols_by_mod_and_name=top_symbols_by_mod_and_name,
                    python_deps=python_deps,
                    commit_sha=commit_sha,
                    scanner_version=scanner_version,
                )
                resolutions.append(res)
                if res.target_kind in ("internal_module", "external_dependency") and res.target_id:
                    edge_groups[(mod.id, res.target_id, obs.id)].append(res)

    edges_by_id: Dict[str, KnowledgeEdge] = {}
    for (source_mod_id, target_id, obs_id), group_resolutions in edge_groups.items():
        obs = obs_by_id[obs_id]
        edge_id = make_edge_id("IMPORTS", source_mod_id, target_id, observation_id=obs_id)

        bindings_meta = [
            {
                "binding_ordinal": b.binding_ordinal,
                "imported_name": b.imported_name,
                "local_name": _compute_local_name(obs, b),
                "local_alias": b.local_alias,
            }
            for b in obs.bindings
        ]

        ordered_facts: List[str] = [obs_id, target_id]
        seen_facts: Set[str] = {obs_id, target_id}
        extra_facts: Set[str] = set()
        for res in group_resolutions:
            for fid in res.provenance.supporting_fact_ids:
                if fid not in seen_facts:
                    extra_facts.add(fid)
        ordered_facts.extend(sorted(extra_facts))

        best_confidence = min(
            (res.provenance.confidence for res in group_resolutions),
            key=lambda c: _CONFIDENCE_RANK[c],
        )
        edge_rule = group_resolutions[0].provenance.rule

        edges_by_id[edge_id] = KnowledgeEdge(
            id=edge_id,
            source_id=source_mod_id,
            target_id=target_id,
            relation_type="IMPORTS",
            metadata={
                "observation_id": obs_id,
                "line_number": obs.line_number,
                "bindings": bindings_meta,
                "is_from_import": obs.is_from_import,
                "level": obs.level,
            },
            provenance=InferenceProvenance(
                rule=edge_rule,
                supporting_fact_ids=ordered_facts,
                confidence=best_confidence,
                commit_sha=commit_sha,
                scanner_version=scanner_version,
            ),
        )

    resolutions.sort(key=lambda r: (r.observation_id, r.binding_ordinal))
    edges = [edges_by_id[eid] for eid in sorted(edges_by_id.keys())]
    return resolutions, edges
