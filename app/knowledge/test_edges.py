"""Static AST-based TESTS edge inference and TestEvidenceRecord aggregation (M2B.2e)."""

from __future__ import annotations

import ast
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, FrozenSet, Iterable, List, Literal, Mapping, Optional, Set, Tuple, Union

from app.knowledge.fingerprints import SnapshotConsistencyError
from app.knowledge.ids import make_edge_id
from app.knowledge.schema import (
    ImportObservation,
    ImportResolution,
    InferenceProvenance,
    KnowledgeEdge,
    ModuleEntity,
    SymbolEntity,
    TestEvidenceRecord,
)
from app.repository_scanner.file_discovery import (
    FileSizeExceededError,
    UnsafePathError,
    safe_read_bytes_with_stat,
)
from app.repository_scanner.models import ScanConfig, ScanFileIdentity

Confidence = Literal["high", "medium", "low"]
_CONFIDENCE_RANK: Dict[Confidence, int] = {
    "high": 0,
    "medium": 1,
    "low": 2,
}

_CONTROL_FLOW_STMTS = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.With,
    ast.AsyncWith,
    ast.Try,
) + ((ast.TryStar,) if hasattr(ast, "TryStar") else ()) + ((ast.Match,) if hasattr(ast, "Match") else ())


@dataclass
class _NameBinding:
    """Active import binding state for one local name in lexical scope."""

    direct: Optional[Tuple[ImportObservation, ImportResolution]] = None
    dotted: Dict[str, List[Tuple[ImportObservation, ImportResolution]]] = field(default_factory=dict)
    is_ambiguous: bool = False

    def copy(self) -> _NameBinding:
        return _NameBinding(
            direct=self.direct,
            dotted={k: list(v) for k, v in self.dotted.items()},
            is_ambiguous=self.is_ambiguous,
        )


def _four_field_stat(st: object) -> Tuple[int, int, int, int]:
    """Return the four ScanFileIdentity comparison fields: (st_dev, st_ino, size, st_mtime_ns)."""
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)  # type: ignore[attr-defined]


def _read_verified_test_ast(
    repo_root: Path,
    file_path: str,
    file_identities: Mapping[str, ScanFileIdentity],
    scan_config: ScanConfig,
) -> Optional[ast.Module]:
    """Validate 4-field ScanFileIdentity and before/after fstat, then parse AST."""
    if file_path not in file_identities:
        raise SnapshotConsistencyError(
            f"Missing scan identity for test module '{file_path}' in supplied file_identities"
        )
    expected = file_identities[file_path]
    expected_tuple = (
        expected.st_dev,
        expected.st_ino,
        expected.size_bytes,
        expected.st_mtime_ns,
    )

    try:
        data, st_before, st_after = safe_read_bytes_with_stat(
            repo_root=repo_root,
            rel_posix=file_path,
            max_bytes=scan_config.max_file_size_bytes,
            follow_symlinks=scan_config.follow_symlinks,
        )
    except UnsafePathError as exc:
        raise SnapshotConsistencyError(
            f"Unsafe path encountered while analyzing test module '{file_path}': {exc}"
        ) from exc
    except FileSizeExceededError as exc:
        raise SnapshotConsistencyError(
            f"Test module '{file_path}' exceeded max_file_size_bytes after scanning: {exc}"
        ) from exc
    except OSError as exc:
        raise SnapshotConsistencyError(
            f"Test module '{file_path}' could not be read consistently after scanning: {exc}"
        ) from exc

    if _four_field_stat(st_before) != _four_field_stat(st_after) or len(data) != st_before.st_size:
        raise SnapshotConsistencyError(
            f"Test module '{file_path}' was modified during AST read"
        )

    if _four_field_stat(st_before) != expected_tuple:
        raise SnapshotConsistencyError(
            f"Test module '{file_path}' changed filesystem metadata between scanning and AST analysis"
        )

    source = data.decode("utf-8", errors="replace")
    try:
        return ast.parse(source, filename=file_path)
    except SyntaxError:
        return None


def _extract_attr_chain(node: ast.AST) -> Optional[List[str]]:
    """Extract ['a', 'b', 'c'] from Name or nested Attribute nodes; None otherwise."""
    parts: List[str] = []
    cur: ast.AST = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if not isinstance(cur, ast.Name):
        return None
    parts.append(cur.id)
    parts.reverse()
    return parts


def _collect_target_names(target: ast.AST, out: Set[str]) -> None:
    """Collect assigned ast.Name identifiers from any assignment target AST."""
    if isinstance(target, ast.Name):
        out.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List, ast.Starred)):
        for elt in ast.iter_child_nodes(target):
            _collect_target_names(elt, out)


def _collect_written_names_in_stmts(
    stmts: Iterable[ast.stmt],
    *,
    include_nested_scopes: bool = False,
) -> Tuple[Set[str], Set[str]]:
    """Collect (assigned_names, imported_local_names) across statements without descending into defs."""
    assigned: Set[str] = set()
    imported: Set[str] = set()

    def walk_target_exprs(target: ast.AST) -> None:
        if isinstance(target, ast.Attribute):
            walk_expr(target.value)
        elif isinstance(target, ast.Subscript):
            walk_expr(target.value)
            walk_expr(target.slice)
        elif isinstance(target, (ast.Tuple, ast.List, ast.Starred)):
            for child in ast.iter_child_nodes(target):
                walk_target_exprs(child)

    def walk_expr(node: ast.AST) -> None:
        if isinstance(node, ast.Lambda):
            for default in node.args.defaults:
                walk_expr(default)
            for kw_default in node.args.kw_defaults:
                if kw_default is not None:
                    walk_expr(kw_default)
            return
        if isinstance(node, ast.NamedExpr):
            _collect_target_names(node.target, assigned)
            walk_expr(node.value)
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            for gen in node.generators:
                walk_expr(gen.iter)
                walk_target_exprs(gen.target)
                for if_expr in gen.ifs:
                    walk_expr(if_expr)
            walk_expr(node.elt)
            return
        if isinstance(node, ast.DictComp):
            for gen in node.generators:
                walk_expr(gen.iter)
                walk_target_exprs(gen.target)
                for if_expr in gen.ifs:
                    walk_expr(if_expr)
            walk_expr(node.key)
            walk_expr(node.value)
            return
        for child in ast.iter_child_nodes(node):
            walk_expr(child)

    def walk_stmt(stmt: ast.stmt) -> None:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in stmt.decorator_list:
                walk_expr(dec)
            args_obj = stmt.args
            for arg in (
                list(args_obj.posonlyargs)
                + list(args_obj.args)
                + list(args_obj.kwonlyargs)
                + ([args_obj.vararg] if args_obj.vararg is not None else [])
                + ([args_obj.kwarg] if args_obj.kwarg is not None else [])
            ):
                if arg.annotation is not None:
                    walk_expr(arg.annotation)
            if stmt.returns is not None:
                walk_expr(stmt.returns)
            for default in args_obj.defaults:
                walk_expr(default)
            for kw_default in args_obj.kw_defaults:
                if kw_default is not None:
                    walk_expr(kw_default)
            assigned.add(stmt.name)
            return
        if isinstance(stmt, ast.ClassDef):
            for dec in stmt.decorator_list:
                walk_expr(dec)
            for base in stmt.bases:
                walk_expr(base)
            for kw in stmt.keywords:
                walk_expr(kw.value)
            assigned.add(stmt.name)
            return
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                local_name = alias.asname or alias.name.split(".", 1)[0]
                if local_name != "*":
                    imported.add(local_name)
            return
        if isinstance(stmt, ast.ImportFrom):
            for alias in stmt.names:
                if alias.name == "*":
                    continue
                local_name = alias.asname or alias.name
                imported.add(local_name)
            return
        if isinstance(stmt, ast.Assign):
            for t in stmt.targets:
                _collect_target_names(t, assigned)
                walk_target_exprs(t)
            walk_expr(stmt.value)
            return
        if isinstance(stmt, ast.AnnAssign):
            _collect_target_names(stmt.target, assigned)
            walk_target_exprs(stmt.target)
            walk_expr(stmt.annotation)
            if stmt.value is not None:
                walk_expr(stmt.value)
            return
        if isinstance(stmt, ast.AugAssign):
            _collect_target_names(stmt.target, assigned)
            walk_target_exprs(stmt.target)
            walk_expr(stmt.value)
            return
        if isinstance(stmt, ast.Delete):
            for t in stmt.targets:
                _collect_target_names(t, assigned)
                walk_target_exprs(t)
            return
        if isinstance(stmt, (ast.For, ast.AsyncFor)):
            _collect_target_names(stmt.target, assigned)
            walk_target_exprs(stmt.target)
            walk_expr(stmt.iter)
            for s in stmt.body + stmt.orelse:
                walk_stmt(s)
            return
        if isinstance(stmt, (ast.With, ast.AsyncWith)):
            for item in stmt.items:
                walk_expr(item.context_expr)
                if item.optional_vars is not None:
                    _collect_target_names(item.optional_vars, assigned)
                    walk_target_exprs(item.optional_vars)
            for s in stmt.body:
                walk_stmt(s)
            return
        if isinstance(stmt, ast.Try) or (hasattr(ast, "TryStar") and isinstance(stmt, ast.TryStar)):
            for s in stmt.body + stmt.orelse + stmt.finalbody:
                walk_stmt(s)
            for handler in stmt.handlers:  # type: ignore[attr-defined]
                if handler.name:
                    assigned.add(handler.name)
                for s in handler.body:
                    walk_stmt(s)
            return
        if hasattr(ast, "Match") and isinstance(stmt, ast.Match):
            walk_expr(stmt.subject)
            for case in stmt.cases:
                _collect_match_pattern_names(case.pattern, assigned)
                if case.guard is not None:
                    walk_expr(case.guard)
                for s in case.body:
                    walk_stmt(s)
            return
        if isinstance(stmt, ast.If):
            walk_expr(stmt.test)
            for s in stmt.body + stmt.orelse:
                walk_stmt(s)
            return
        if isinstance(stmt, ast.While):
            walk_expr(stmt.test)
            for s in stmt.body + stmt.orelse:
                walk_stmt(s)
            return
        for child in ast.iter_child_nodes(stmt):
            if isinstance(child, ast.expr):
                walk_expr(child)

    for s in stmts:
        walk_stmt(s)
    return assigned, imported


def _collect_match_pattern_names(pattern: ast.AST, out: Set[str]) -> None:
    """Collect bound variable names from structural pattern-matching AST nodes."""
    if hasattr(ast, "MatchAs") and isinstance(pattern, ast.MatchAs) and pattern.name:
        out.add(pattern.name)
    elif hasattr(ast, "MatchStar") and isinstance(pattern, ast.MatchStar) and pattern.name:
        out.add(pattern.name)
    elif hasattr(ast, "MatchMapping") and isinstance(pattern, ast.MatchMapping) and pattern.rest:
        out.add(pattern.rest)
    for child in ast.iter_child_nodes(pattern):
        _collect_match_pattern_names(child, out)


def _collect_function_local_names(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> Set[str]:
    """Collect all names bound anywhere in fn_node's own lexical scope (Phase 1)."""
    bound: Set[str] = set()
    args_obj = fn_node.args
    for arg in (
        list(args_obj.posonlyargs)
        + list(args_obj.args)
        + list(args_obj.kwonlyargs)
        + ([args_obj.vararg] if args_obj.vararg else [])
        + ([args_obj.kwarg] if args_obj.kwarg else [])
    ):
        bound.add(arg.arg)

    global_names: Set[str] = set()

    def scan_global(stmts: Iterable[ast.stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(stmt, ast.Global):
                global_names.update(stmt.names)
            else:
                for field_name in ("body", "orelse", "finalbody"):
                    sub = getattr(stmt, field_name, None)
                    if isinstance(sub, list):
                        scan_global(sub)
                handlers = getattr(stmt, "handlers", None)
                if isinstance(handlers, list):
                    for h in handlers:
                        scan_global(h.body)
                cases = getattr(stmt, "cases", None)
                if isinstance(cases, list):
                    for c in cases:
                        scan_global(c.body)

    scan_global(fn_node.body)
    assigned, imported = _collect_written_names_in_stmts(fn_node.body)
    bound.update(assigned)
    bound.update(imported)
    return bound - global_names


def _apply_import_to_env(
    env: Dict[str, _NameBinding],
    obs: ImportObservation,
    resolutions: List[ImportResolution],
    *,
    conditional: bool,
) -> None:
    """Update active import bindings for one ImportObservation statement."""
    if conditional:
        for res in resolutions:
            env[res.local_name] = _NameBinding(is_ambiguous=True)
        return

    grouped: Dict[str, List[ImportResolution]] = defaultdict(list)
    for res in resolutions:
        grouped[res.local_name].append(res)

    for local_name, res_list in grouped.items():
        all_dotted = all(
            (not obs.is_from_import and res.local_alias is None and "." in res.imported_name)
            for res in res_list
        )
        if all_dotted:
            existing = env.get(local_name)
            if existing is not None and existing.is_ambiguous:
                continue
            state = existing.copy() if (existing is not None and not existing.direct) else _NameBinding()
            for res in res_list:
                if res.target_kind == "ambiguous":
                    state = _NameBinding(is_ambiguous=True)
                    break
                mod_key = res.resolved_module_name or res.imported_name
                prior = state.dotted.get(mod_key, [])
                if any(p_res.target_id != res.target_id or p_res.target_kind != res.target_kind for _, p_res in prior):
                    state = _NameBinding(is_ambiguous=True)
                    break
                if not any(p_obs.id == obs.id and p_res.resolution_id == res.resolution_id for p_obs, p_res in prior):
                    prior.append((obs, res))
                state.dotted[mod_key] = prior
            env[local_name] = state
        else:
            last_res = res_list[-1]
            if last_res.target_kind == "ambiguous":
                env[local_name] = _NameBinding(is_ambiguous=True)
            else:
                env[local_name] = _NameBinding(direct=(obs, last_res))


def _match_ast_imports_to_observations(
    tree: ast.Module,
    mod: ModuleEntity,
    obs_by_id: Mapping[str, ImportObservation],
    res_by_obs_id: Mapping[str, List[ImportResolution]],
) -> Dict[Tuple[int, int], Tuple[ImportObservation, List[ImportResolution]]]:
    """Map (lineno, per_line_col_ordinal) of every AST import statement to (obs, resolutions)."""
    mod_prefix = f"imp:{mod.id}:"
    obs_by_line: Dict[int, List[Tuple[int, ImportObservation]]] = defaultdict(list)

    seen_obs_ids: Set[str] = set()
    for obs in mod.import_observations:
        seen_obs_ids.add(obs.id)
    for oid in obs_by_id:
        if oid.startswith(mod_prefix):
            seen_obs_ids.add(oid)

    for oid in sorted(seen_obs_ids):
        obs = obs_by_id.get(oid)
        if obs is None:
            continue
        ordinal_str = oid.rsplit(":", 1)[-1]
        try:
            per_line_ordinal = int(ordinal_str)
        except ValueError:
            per_line_ordinal = 0
        obs_by_line[obs.line_number].append((per_line_ordinal, obs))

    for lineno in obs_by_line:
        obs_by_line[lineno].sort(key=lambda pair: (pair[0], pair[1].id))

    # Walk AST import nodes matching scanner's (lineno, col_offset) ordering per line.
    ast_imports_by_line: Dict[int, List[ast.stmt]] = defaultdict(list)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            ast_imports_by_line[node.lineno].append(node)
    for lineno in ast_imports_by_line:
        ast_imports_by_line[lineno].sort(key=lambda n: getattr(n, "col_offset", 0))

    mapping: Dict[Tuple[int, int], Tuple[ImportObservation, List[ImportResolution]]] = {}
    for lineno, nodes in ast_imports_by_line.items():
        line_obs = obs_by_line.get(lineno, [])
        for idx, node in enumerate(nodes):
            if idx < len(line_obs):
                _, obs = line_obs[idx]
                mapping[(lineno, getattr(node, "col_offset", 0))] = (
                    obs,
                    sorted(res_by_obs_id.get(obs.id, ()), key=lambda r: r.binding_ordinal),
                )
    return mapping


def _build_module_level_env(
    tree: ast.Module,
    stmt_import_map: Mapping[Tuple[int, int], Tuple[ImportObservation, List[ImportResolution]]],
) -> Dict[str, _NameBinding]:
    """Evaluate all unconditional top-level module statements (before and after test functions)."""
    env: Dict[str, _NameBinding] = {}
    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            matched = stmt_import_map.get((stmt.lineno, getattr(stmt, "col_offset", 0)))
            if matched is not None:
                obs, res_list = matched
                _apply_import_to_env(env, obs, res_list, conditional=False)
        elif isinstance(stmt, _CONTROL_FLOW_STMTS):
            assigned, imported = _collect_written_names_in_stmts([stmt])
            for name in imported:
                env[name] = _NameBinding(is_ambiguous=True)
            for name in assigned:
                if name in env:
                    env[name] = _NameBinding(is_ambiguous=True)
        else:
            assigned, _ = _collect_written_names_in_stmts([stmt])
            for name in assigned:
                env.pop(name, None)
    return env


def _index_test_ast_nodes(
    tree: ast.Module,
) -> Dict[Tuple[str, int], ast.FunctionDef | ast.AsyncFunctionDef]:
    """Index module-level functions and module-level class methods by (qualified_name, start_line)."""
    nodes: Dict[Tuple[str, int], ast.FunctionDef | ast.AsyncFunctionDef] = {}
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            nodes[(stmt.name, stmt.lineno)] = stmt
        elif isinstance(stmt, ast.ClassDef):
            for member in stmt.body:
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    nodes[(f"{stmt.name}.{member.name}", member.lineno)] = member
    return nodes


def _analyze_test_function(
    test_sym: SymbolEntity,
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    module_env: Mapping[str, _NameBinding],
    stmt_import_map: Mapping[Tuple[int, int], Tuple[ImportObservation, List[ImportResolution]]],
    symbol_by_id: Mapping[str, SymbolEntity],
    top_symbols_by_mod_and_name: Mapping[Tuple[str, str], SymbolEntity],
    methods_by_class_and_name: Mapping[Tuple[str, str], SymbolEntity],
) -> Dict[Tuple[str, str], List[TestEvidenceRecord]]:
    """Analyze one test function AST deterministically using 2-phase lexical & sequential rules."""
    function_local_names = _collect_function_local_names(fn_node)

    active_imports: Dict[str, _NameBinding] = {
        name: state.copy()
        for name, state in module_env.items()
        if name not in function_local_names
    }
    active_receivers: Dict[str, Tuple[SymbolEntity, str]] = {}

    evidence_by_target: Dict[Tuple[str, str], List[TestEvidenceRecord]] = defaultdict(list)
    resolved_obs_targets: Set[Tuple[str, str]] = set()
    referenced_obs_targets: Set[Tuple[str, str]] = set()

    def resolve_class_call(
        call_expr: ast.AST,
        shadowed_names: FrozenSet[str] = frozenset(),
    ) -> Optional[Tuple[SymbolEntity, str, str]]:
        """Resolve an expression that resolves via Rules 1-2 to a SymbolEntity (plus obs_id, target_mod_id)."""
        if not isinstance(call_expr, ast.Call):
            return None
        chain = _extract_attr_chain(call_expr.func)
        if not chain:
            return None
        root = chain[0]
        if root in shadowed_names:
            return None
        state = active_imports.get(root)
        if state is None or state.is_ambiguous:
            return None

        if state.direct is not None:
            obs, res = state.direct
            if res.target_kind != "internal_module" or not res.target_id:
                return None
            if len(chain) == 1 and res.resolved_symbol_id:
                sym = symbol_by_id.get(res.resolved_symbol_id)
                if sym is not None:
                    return sym, obs.id, res.target_id
                return None
            if len(chain) == 2:
                if res.resolved_symbol_id is None:
                    sym = top_symbols_by_mod_and_name.get((res.target_id, chain[1]))
                    if sym is not None:
                        return sym, obs.id, res.target_id
                else:
                    cls_sym = symbol_by_id.get(res.resolved_symbol_id)
                    if cls_sym is not None and cls_sym.kind == "class":
                        meth = methods_by_class_and_name.get((cls_sym.id, chain[1]))
                        if meth is not None:
                            return meth, obs.id, res.target_id
            if len(chain) == 3 and res.resolved_symbol_id is None:
                cls_sym = top_symbols_by_mod_and_name.get((res.target_id, chain[1]))
                if cls_sym is not None and cls_sym.kind == "class":
                    meth = methods_by_class_and_name.get((cls_sym.id, chain[2]))
                    if meth is not None:
                        return meth, obs.id, res.target_id
            return None

        # Dotted package bindings (e.g. `import app.calc` -> `app.calc.Calculator()`)
        for prefix_len in range(len(chain), 1, -1):
            mod_name = ".".join(chain[:prefix_len])
            if mod_name not in state.dotted:
                continue
            entries = state.dotted[mod_name]
            if len(entries) != 1:
                return None
            obs, res = entries[0]
            if res.target_kind != "internal_module" or not res.target_id:
                return None
            trailing = chain[prefix_len:]
            if len(trailing) == 1:
                sym = top_symbols_by_mod_and_name.get((res.target_id, trailing[0]))
                if sym is not None:
                    return sym, obs.id, res.target_id
            elif len(trailing) == 2:
                cls_sym = top_symbols_by_mod_and_name.get((res.target_id, trailing[0]))
                if cls_sym is not None and cls_sym.kind == "class":
                    meth = methods_by_class_and_name.get((cls_sym.id, trailing[1]))
                    if meth is not None:
                        return meth, obs.id, res.target_id
            return None
        return None

    def record_reference_chain(
        chain: List[str],
        shadowed_names: FrozenSet[str] = frozenset(),
    ) -> None:
        root = chain[0]
        if root in shadowed_names or root in active_receivers:
            return
        state = active_imports.get(root)
        if state is None or state.is_ambiguous:
            return
        if state.direct is not None:
            obs, res = state.direct
            if res.target_kind == "internal_module" and res.target_id:
                referenced_obs_targets.add((obs.id, res.target_id))
            return
        if len(chain) >= 2:
            for prefix_len in range(len(chain), 1, -1):
                mod_name = ".".join(chain[:prefix_len])
                if mod_name in state.dotted:
                    entries = state.dotted[mod_name]
                    if len(entries) == 1:
                        obs, res = entries[0]
                        if res.target_kind == "internal_module" and res.target_id:
                            referenced_obs_targets.add((obs.id, res.target_id))
                    return
        elif len(state.dotted) == 1:
            only_entries = next(iter(state.dotted.values()))
            if len(only_entries) == 1:
                obs, res = only_entries[0]
                if res.target_kind == "internal_module" and res.target_id:
                    referenced_obs_targets.add((obs.id, res.target_id))

    def inspect_expr(
        node: ast.AST,
        shadowed_names: FrozenSet[str] = frozenset(),
    ) -> None:
        if isinstance(node, ast.Lambda):
            # Evaluate default argument expressions in enclosing scope; ignore lambda body scope.
            for default in node.args.defaults:
                inspect_expr(default, shadowed_names)
            for kw_default in node.args.kw_defaults:
                if kw_default is not None:
                    inspect_expr(kw_default, shadowed_names)
            return

        if isinstance(node, ast.NamedExpr):
            inspect_expr(node.value, shadowed_names)
            target_names: Set[str] = set()
            _collect_target_names(node.target, target_names)
            for target_name in target_names:
                active_receivers.pop(target_name, None)
                active_imports.pop(target_name, None)
            return

        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            comp_shadows: Set[str] = set(shadowed_names)
            for idx, gen in enumerate(node.generators):
                # First generator iterable runs in enclosing scope before iteration targets bind.
                iter_shadows = shadowed_names if idx == 0 else frozenset(comp_shadows)
                inspect_expr(gen.iter, iter_shadows)
                _collect_target_names(gen.target, comp_shadows)
                frozen_comp_shadows = frozenset(comp_shadows)
                inspect_target_exprs(gen.target, frozen_comp_shadows)
                for if_expr in gen.ifs:
                    inspect_expr(if_expr, frozen_comp_shadows)
            frozen_comp_shadows = frozenset(comp_shadows)
            if isinstance(node, ast.DictComp):
                inspect_expr(node.key, frozen_comp_shadows)
                inspect_expr(node.value, frozen_comp_shadows)
            else:
                inspect_expr(node.elt, frozen_comp_shadows)
            return

        if isinstance(node, ast.Call):
            matched_call = resolve_class_call(node, shadowed_names)
            if matched_call is not None:
                target_sym, obs_id, target_mod_id = matched_call
                evidence_by_target[(test_sym.id, target_sym.id)].append(
                    TestEvidenceRecord(
                        evidence_type="call_and_import",
                        import_observation_id=obs_id,
                        rule="test_ast_call_match",
                        confidence="high",
                        supporting_fact_ids=[test_sym.id, obs_id, target_sym.id],
                    )
                )
                resolved_obs_targets.add((obs_id, target_mod_id))
            else:
                chain = _extract_attr_chain(node.func)
                if (
                    chain
                    and len(chain) == 2
                    and chain[0] not in shadowed_names
                    and chain[0] in active_receivers
                ):
                    class_sym, obs_id = active_receivers[chain[0]]
                    meth = methods_by_class_and_name.get((class_sym.id, chain[1]))
                    if meth is not None:
                        evidence_by_target[(test_sym.id, meth.id)].append(
                            TestEvidenceRecord(
                                evidence_type="receiver_method_call",
                                import_observation_id=obs_id,
                                rule="test_ast_receiver_method_match",
                                confidence="high",
                                supporting_fact_ids=[test_sym.id, obs_id, class_sym.id, meth.id],
                            )
                        )
                        resolved_obs_targets.add((obs_id, class_sym.module_id))
                elif chain is not None:
                    record_reference_chain(chain, shadowed_names)
                else:
                    inspect_expr(node.func, shadowed_names)

            for arg in node.args:
                inspect_expr(arg, shadowed_names)
            for kw in node.keywords:
                inspect_expr(kw.value, shadowed_names)
            return

        if isinstance(node, (ast.Attribute, ast.Name)):
            chain = _extract_attr_chain(node)
            if chain is not None:
                record_reference_chain(chain, shadowed_names)
                return

        for child in ast.iter_child_nodes(node):
            inspect_expr(child, shadowed_names)

    def inspect_target_exprs(
        target: ast.AST,
        shadowed_names: FrozenSet[str] = frozenset(),
    ) -> None:
        if isinstance(target, ast.Attribute):
            inspect_expr(target.value, shadowed_names)
        elif isinstance(target, ast.Subscript):
            inspect_expr(target.value, shadowed_names)
            inspect_expr(target.slice, shadowed_names)
        elif isinstance(target, (ast.Tuple, ast.List, ast.Starred)):
            for child in ast.iter_child_nodes(target):
                inspect_target_exprs(child, shadowed_names)

    def walk_stmts(stmts: List[ast.stmt], *, in_control_flow: bool) -> None:
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                # Never inspect calls inside nested function/class bodies; invalidate bound names.
                written_names, _ = _collect_written_names_in_stmts([stmt])
                for name in written_names:
                    active_receivers.pop(name, None)
                    active_imports.pop(name, None)
                continue

            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                matched = stmt_import_map.get((stmt.lineno, getattr(stmt, "col_offset", 0)))
                if matched is not None:
                    obs, res_list = matched
                    _apply_import_to_env(active_imports, obs, res_list, conditional=in_control_flow)
                    for r in res_list:
                        active_receivers.pop(r.local_name, None)
                continue

            if isinstance(stmt, ast.Assign):
                inspect_expr(stmt.value)
                for t in stmt.targets:
                    inspect_target_exprs(t)

                assigned_names: Set[str] = set()
                for t in stmt.targets:
                    _collect_target_names(t, assigned_names)

                if not in_control_flow and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                    var_name = stmt.targets[0].id
                    resolved_inst = resolve_class_call(stmt.value)
                    if resolved_inst is not None and resolved_inst[0].kind == "class":
                        active_receivers[var_name] = (resolved_inst[0], resolved_inst[1])
                    else:
                        active_receivers.pop(var_name, None)
                    active_imports.pop(var_name, None)
                else:
                    for name in assigned_names:
                        active_receivers.pop(name, None)
                        active_imports.pop(name, None)
                continue

            if isinstance(stmt, ast.AnnAssign):
                if stmt.value is not None:
                    inspect_expr(stmt.value)
                inspect_target_exprs(stmt.target)

                assigned_names = set()
                _collect_target_names(stmt.target, assigned_names)
                if not in_control_flow and isinstance(stmt.target, ast.Name) and stmt.value is not None:
                    var_name = stmt.target.id
                    resolved_inst = resolve_class_call(stmt.value)
                    if resolved_inst is not None and resolved_inst[0].kind == "class":
                        active_receivers[var_name] = (resolved_inst[0], resolved_inst[1])
                    else:
                        active_receivers.pop(var_name, None)
                    active_imports.pop(var_name, None)
                else:
                    for name in assigned_names:
                        active_receivers.pop(name, None)
                        active_imports.pop(name, None)
                continue

            if isinstance(stmt, ast.AugAssign):
                inspect_expr(stmt.value)
                inspect_target_exprs(stmt.target)
                assigned_names = set()
                _collect_target_names(stmt.target, assigned_names)
                for name in assigned_names:
                    active_receivers.pop(name, None)
                    active_imports.pop(name, None)
                continue

            if isinstance(stmt, ast.Delete):
                for t in stmt.targets:
                    inspect_target_exprs(t)
                assigned_names = set()
                for t in stmt.targets:
                    _collect_target_names(t, assigned_names)
                for name in assigned_names:
                    active_receivers.pop(name, None)
                    active_imports.pop(name, None)
                continue

            if isinstance(stmt, _CONTROL_FLOW_STMTS):
                # Inspect header expressions before applying block mutations, then pre-invalidate mutated names.
                if isinstance(stmt, ast.If):
                    inspect_expr(stmt.test)
                elif isinstance(stmt, ast.While):
                    inspect_expr(stmt.test)
                elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                    inspect_expr(stmt.iter)
                    inspect_target_exprs(stmt.target)
                elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                    for item in stmt.items:
                        inspect_expr(item.context_expr)
                        if item.optional_vars is not None:
                            inspect_target_exprs(item.optional_vars)
                elif hasattr(ast, "Match") and isinstance(stmt, ast.Match):
                    inspect_expr(stmt.subject)

                written_in_block, imported_in_block = _collect_written_names_in_stmts([stmt])
                for name in written_in_block:
                    active_receivers.pop(name, None)
                    active_imports.pop(name, None)
                for name in imported_in_block:
                    active_receivers.pop(name, None)
                    active_imports[name] = _NameBinding(is_ambiguous=True)

                if isinstance(stmt, (ast.If, ast.While, ast.For, ast.AsyncFor)):
                    walk_stmts(stmt.body, in_control_flow=True)
                    walk_stmts(stmt.orelse, in_control_flow=True)
                elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                    walk_stmts(stmt.body, in_control_flow=True)
                elif isinstance(stmt, ast.Try) or (hasattr(ast, "TryStar") and isinstance(stmt, ast.TryStar)):
                    walk_stmts(stmt.body, in_control_flow=True)
                    for h in stmt.handlers:  # type: ignore[attr-defined]
                        walk_stmts(h.body, in_control_flow=True)
                    walk_stmts(stmt.orelse, in_control_flow=True)
                    walk_stmts(stmt.finalbody, in_control_flow=True)
                elif hasattr(ast, "Match") and isinstance(stmt, ast.Match):
                    for case in stmt.cases:
                        if case.guard is not None:
                            inspect_expr(case.guard)
                        walk_stmts(case.body, in_control_flow=True)

                for name in written_in_block:
                    active_receivers.pop(name, None)
                    active_imports.pop(name, None)
                for name in imported_in_block:
                    active_receivers.pop(name, None)
                    active_imports[name] = _NameBinding(is_ambiguous=True)
                continue

            for child in ast.iter_child_nodes(stmt):
                if isinstance(child, ast.expr):
                    inspect_expr(child)

    walk_stmts(fn_node.body, in_control_flow=False)

    for obs_id, target_mod_id in sorted(referenced_obs_targets - resolved_obs_targets):
        evidence_by_target[(test_sym.id, target_mod_id)].append(
            TestEvidenceRecord(
                evidence_type="import_only",
                import_observation_id=obs_id,
                rule="test_import_only_match",
                confidence="low",
                supporting_fact_ids=[test_sym.id, obs_id, target_mod_id],
            )
        )

    return evidence_by_target


def build_tests_edges(
    repo_root: Path,
    modules: Iterable[ModuleEntity],
    symbols: Iterable[SymbolEntity],
    import_observations: Iterable[ImportObservation],
    import_resolutions: Iterable[ImportResolution],
    file_identities: Mapping[str, ScanFileIdentity],
    scan_config: Optional[ScanConfig] = None,
    commit_sha: Optional[str] = None,
    scanner_version: str = "0.1.0",
) -> List[KnowledgeEdge]:
    """Infer deduplicated, evidence-aggregated TESTS edges from test AST bodies."""
    if file_identities is None:
        raise SnapshotConsistencyError("file_identities mapping is required for TESTS inference")

    cfg = scan_config or ScanConfig()
    resolved_root = Path(repo_root).resolve()

    obs_by_id: Dict[str, ImportObservation] = {obs.id: obs for obs in import_observations}
    res_by_obs_id: Dict[str, List[ImportResolution]] = defaultdict(list)
    for res in import_resolutions:
        if res.observation_id not in obs_by_id:
            raise SnapshotConsistencyError(
                f"ImportResolution '{res.resolution_id}' references unknown observation '{res.observation_id}'"
            )
        res_by_obs_id[res.observation_id].append(res)

    symbol_by_id: Dict[str, SymbolEntity] = {}
    top_symbols_by_mod_and_name: Dict[Tuple[str, str], SymbolEntity] = {}
    methods_by_class_and_name: Dict[Tuple[str, str], SymbolEntity] = {}
    test_cases_by_mod_id: Dict[str, List[SymbolEntity]] = defaultdict(list)

    for sym in sorted(symbols, key=lambda s: (s.module_id, s.start_line, s.id)):
        symbol_by_id[sym.id] = sym
        if sym.parent_symbol_id is None:
            top_symbols_by_mod_and_name.setdefault((sym.module_id, sym.name), sym)
        elif sym.kind == "method":
            methods_by_class_and_name.setdefault((sym.parent_symbol_id, sym.name), sym)
        if "test_case" in sym.roles:
            test_cases_by_mod_id[sym.module_id].append(sym)

    aggregated_records: Dict[Tuple[str, str], List[TestEvidenceRecord]] = defaultdict(list)

    for mod in sorted(modules, key=lambda m: m.file_path):
        if not mod.is_test_file or mod.parse_error is not None:
            continue
        test_syms = test_cases_by_mod_id.get(mod.id)
        if not test_syms:
            continue

        tree = _read_verified_test_ast(resolved_root, mod.file_path, file_identities, cfg)
        if tree is None:
            continue
        stmt_import_map = _match_ast_imports_to_observations(tree, mod, obs_by_id, res_by_obs_id)
        module_env = _build_module_level_env(tree, stmt_import_map)
        fn_nodes_by_key = _index_test_ast_nodes(tree)

        for test_sym in test_syms:
            fn_node = fn_nodes_by_key.get((test_sym.qualified_name, test_sym.start_line))
            if fn_node is None:
                continue
            fn_evidence = _analyze_test_function(
                test_sym=test_sym,
                fn_node=fn_node,
                module_env=module_env,
                stmt_import_map=stmt_import_map,
                symbol_by_id=symbol_by_id,
                top_symbols_by_mod_and_name=top_symbols_by_mod_and_name,
                methods_by_class_and_name=methods_by_class_and_name,
            )
            for pair, records in fn_evidence.items():
                aggregated_records[pair].extend(records)

    edges_by_id: Dict[str, KnowledgeEdge] = {}
    for (test_sym_id, target_id), raw_records in aggregated_records.items():
        deduped: Dict[Tuple[str, str, str, Tuple[str, ...]], TestEvidenceRecord] = {}
        for rec in raw_records:
            key = (
                rec.evidence_type,
                rec.import_observation_id,
                rec.rule,
                tuple(rec.supporting_fact_ids),
            )
            deduped[key] = rec

        sorted_records = sorted(
            deduped.values(),
            key=lambda r: (
                _CONFIDENCE_RANK[r.confidence],
                r.evidence_type,
                r.import_observation_id,
                tuple(r.supporting_fact_ids),
            ),
        )

        best_confidence = min(
            (r.confidence for r in sorted_records),
            key=lambda c: _CONFIDENCE_RANK[c],
        )
        edge_rule = (
            "test_evidence_aggregation"
            if len(sorted_records) > 1
            else sorted_records[0].rule
        )

        other_facts: Set[str] = set()
        for r in sorted_records:
            for fid in r.supporting_fact_ids:
                if fid != test_sym_id:
                    other_facts.add(fid)
        edge_facts = [test_sym_id, *sorted(other_facts)]

        edge_id = make_edge_id("TESTS", test_sym_id, target_id)
        edges_by_id[edge_id] = KnowledgeEdge(
            id=edge_id,
            source_id=test_sym_id,
            target_id=target_id,
            relation_type="TESTS",
            metadata={"evidence_records": sorted_records},
            provenance=InferenceProvenance(
                rule=edge_rule,
                supporting_fact_ids=edge_facts,
                confidence=best_confidence,
                commit_sha=commit_sha,
                scanner_version=scanner_version,
            ),
        )

    return [edges_by_id[eid] for eid in sorted(edges_by_id.keys())]
