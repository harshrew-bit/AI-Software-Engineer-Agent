"""Deterministic benchmark fixtures, independent AST ground truth, and pure retrieval metrics (M2F.4 Subtask 4A)."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import platform
import re
import resource
import sqlite3
import statistics
import time
import tomllib
import tracemalloc
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    AbstractSet,
    Any,
    Dict,
    Hashable,
    List,
    Literal,
    Optional,
    Sequence,
    Set,
    Tuple,
    TypeVar,
)
from unittest.mock import patch

import pytest
from sqlalchemy import event, func, select, update

from app.config.settings import Settings
from app.graph.nodes import WorkflowContext, coding_node
from app.knowledge.builder import KnowledgeGraphBuilder
from app.knowledge.db_schema import (
    discovered_files_table,
    file_fingerprints_table,
    import_resolutions_table,
    knowledge_edges_table,
    knowledge_nodes_table,
    repository_snapshots_table,
)
from app.knowledge.ids import (
    make_edge_id,
    make_module_id,
    make_repository_id,
    make_symbol_id,
)
from app.knowledge.schema import TestEvidenceRecord
from app.knowledge.service import KnowledgeService, _bound_context_text
from app.knowledge.sqlite_store import SQLiteKnowledgeStore, SnapshotPersistenceError
from app.knowledge.validator import GraphValidationError, ValidationIssue
from app.llm.base import LLMResponse, ToolCallRequest
from app.llm.mock import MockLLMClient
from app.repository.git_manager import GitWorkspaceManager
from app.sandbox.factory import get_sandbox
from app.tools.base import CodingKnowledgeState, ToolExecutionContext
from app.tools.knowledge_tools import (
    FindRelatedTestsTool,
    FindSymbolsTool,
    GetRepoArchitectureTool,
    InspectModuleKnowledgeTool,
)
from app.tools.registry import create_default_tool_registry

_T = TypeVar("_T", bound=Hashable)
_PEP503_RE = re.compile(r"[-_.]+")
_REQ_SPLIT_RE = re.compile(r"[<>=!~;\[\s]")


# ---------------------------------------------------------------------------
# Pure Retrieval Evaluation Metric Functions (Zero-Division Safe & Deterministic)
# ---------------------------------------------------------------------------


def precision_at_k(
    retrieved: Sequence[_T],
    relevant: AbstractSet[_T],
    k: int,
) -> float:
    """Compute standard Precision@K with fixed denominator `k` in [0.0, 1.0].

    Limitations:
    - Uses set intersection on `retrieved[:k]` so duplicate retrieved entries cannot push
      precision above 1.0 (duplicates are measured separately via `detect_page_duplicates`).
    - When `retrieved[:k]` is empty, returns `1.0` if `relevant` is also empty, else `0.0`.
    """
    if k <= 0:
        raise ValueError(f"k must be a positive integer, got {k}")
    top_k = list(retrieved)[:k]
    if not top_k:
        return 1.0 if not relevant else 0.0
    matched_unique = set(top_k) & relevant
    return len(matched_unique) / k


def recall_at_k(
    retrieved: Sequence[_T],
    relevant: AbstractSet[_T],
    k: int,
) -> float:
    """Compute Recall@K over the first K retrieved items in [0.0, 1.0].

    Limitations:
    - When `k < len(relevant)`, even a complete retriever scores at most `k / len(relevant)`.
    - When `relevant` is empty, returns `1.0` iff `retrieved[:k]` is empty, else `0.0`.
    """
    if k <= 0:
        raise ValueError(f"k must be a positive integer, got {k}")
    top_k = list(retrieved)[:k]
    if not relevant:
        return 1.0 if not top_k else 0.0
    matched_unique = set(top_k) & relevant
    return len(matched_unique) / len(relevant)


def mrr_at_k(
    queries: Sequence[Tuple[Sequence[_T], AbstractSet[_T]]],
    k: int,
) -> float:
    """Compute Mean Reciprocal Rank@K across `(retrieved, relevant)` pairs.

    Design Constraint & Limitation:
    - Intended ONLY for `find_related_tests` ordering/filtering diagnostics (comparing whether
      `min_confidence` filtering removes lower-confidence noise ahead of high-confidence tests).
    - Underlying SQLite order (`edge_id ASC`, `ordinal ASC`) is deterministic key order, NOT
      learned semantic relevance ranking; MRR@K must not be interpreted as semantic ranking quality.
    - Returns `0.0` when `queries` is empty.
    """
    if k <= 0:
        raise ValueError(f"k must be a positive integer, got {k}")
    if not queries:
        return 0.0
    total_rr = 0.0
    for retrieved, relevant in queries:
        for rank, item in enumerate(list(retrieved)[:k], start=1):
            if item in relevant:
                total_rr += 1.0 / rank
                break
    return total_rr / len(queries)


def exact_match_accuracy(cases: Sequence[Tuple[Any, Any]]) -> float:
    """Compute fraction of deterministic `(actual, expected)` lookup pairs matching verbatim.

    Returns `0.0` for an empty sequence.
    """
    if not cases:
        return 0.0
    matches = sum(1 for actual, expected in cases if actual == expected)
    return matches / len(cases)


def detect_page_duplicates(pages: Sequence[Sequence[_T]]) -> Tuple[_T, ...]:
    """Return an order-preserving tuple of items appearing more than once across paginated slices."""
    seen: Set[_T] = set()
    duplicates: List[_T] = []
    dup_seen: Set[_T] = set()
    for page in pages:
        for item in page:
            if item in seen:
                if item not in dup_seen:
                    dup_seen.add(item)
                    duplicates.append(item)
            else:
                seen.add(item)
    return tuple(duplicates)


@dataclass(frozen=True)
class PaginationReport:
    """Summary of multi-page retrieval completeness, uniqueness, and truncation accuracy."""

    completeness: float
    retrieved_unique_count: int
    expected_count: int
    extra_count: int
    duplicate_count: int
    duplicates: Tuple[Any, ...]
    is_complete_and_unique: bool


def evaluate_pagination_completeness(
    pages: Sequence[Sequence[_T]],
    expected_all: AbstractSet[_T],
) -> PaginationReport:
    """Measure union recall, unexpected extras, and cross-page duplicates across paginated calls."""
    duplicates = detect_page_duplicates(pages)
    union_set: Set[_T] = set()
    for page in pages:
        union_set.update(page)

    if not expected_all:
        completeness = 1.0 if not union_set else 0.0
    else:
        completeness = len(union_set & expected_all) / len(expected_all)

    extra_count = len(union_set - expected_all)
    is_ok = (
        union_set == expected_all
        and extra_count == 0
        and len(duplicates) == 0
    )
    return PaginationReport(
        completeness=completeness,
        retrieved_unique_count=len(union_set),
        expected_count=len(expected_all),
        extra_count=extra_count,
        duplicate_count=len(duplicates),
        duplicates=duplicates,
        is_complete_and_unique=is_ok,
    )


def output_bound_compliance(outputs: Sequence[Tuple[Optional[str], int]]) -> float:
    """Compute fraction of `(output_text, max_chars)` items respecting `len(output_text) <= max_chars`.

    `None` outputs are treated as compliant (`0` characters). Raises `ValueError` if `max_chars < 0`.
    Returns `0.0` when `outputs` is empty.
    """
    if not outputs:
        return 0.0
    compliant = 0
    for text, max_chars in outputs:
        if max_chars < 0:
            raise ValueError(f"max_chars must be non-negative, got {max_chars}")
        if text is None or len(text) <= max_chars:
            compliant += 1
    return compliant / len(outputs)


# ---------------------------------------------------------------------------
# Independent AST & Filesystem Ground-Truth Extractor (Zero App Imports)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UnresolvedImportExpectation:
    """Explicit fixture expectation for an intentionally unresolved or ambiguous import."""

    source_file: str
    imported_name: str
    target_kind: Literal["unresolved", "ambiguous"] = "unresolved"


@dataclass(frozen=True)
class RelatedTestExpectation:
    """Explicit fixture expectation for a test function targeting a module/symbol."""

    test_file: str
    test_name: str
    target_file: str
    confidence: Literal["high", "medium", "low"]


@dataclass(frozen=True)
class GroundTruthSymbol:
    """Independently AST-extracted Python symbol definition."""

    qualified_name: str
    kind: Literal["class", "function", "method"]
    file_path: str
    start_line: int


@dataclass
class FixtureGroundTruth:
    """Independent ground truth derived from filesystem, manifests, Python AST, and explicit specs."""

    scenario_id: str
    workspace_path: Path
    all_files: Tuple[str, ...]
    python_files: Tuple[str, ...]
    prod_modules: Tuple[str, ...]
    test_modules: Tuple[str, ...]
    declared_dependencies: Tuple[str, ...]
    expected_frameworks: Tuple[str, ...]
    symbols: Tuple[GroundTruthSymbol, ...]
    symbols_by_file: Dict[str, Tuple[GroundTruthSymbol, ...]]
    direct_internal_imports: Dict[str, Tuple[str, ...]]
    direct_external_imports: Dict[str, Tuple[str, ...]]
    reverse_importers: Dict[str, Tuple[str, ...]]
    unresolved_imports: Tuple[UnresolvedImportExpectation, ...] = ()
    related_tests: Tuple[RelatedTestExpectation, ...] = ()
    missing_module_queries: Tuple[str, ...] = ()
    missing_symbol_queries: Tuple[str, ...] = ()
    probe_pending_task_4b: Optional[str] = None


def _normalize_pep503(name: str) -> str:
    return _PEP503_RE.sub("-", name.strip()).lower()


def _parse_declared_dependencies(workspace: Path) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    deps: Set[str] = set()
    pyproject = workspace / "pyproject.toml"
    if pyproject.is_file():
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        project = data.get("project", {})
        for raw_dep in project.get("dependencies", []):
            pkg = _REQ_SPLIT_RE.split(raw_dep.strip(), maxsplit=1)[0]
            if pkg:
                deps.add(_normalize_pep503(pkg))
        opt = project.get("optional-dependencies", {})
        for group_deps in opt.values():
            for raw_dep in group_deps:
                pkg = _REQ_SPLIT_RE.split(raw_dep.strip(), maxsplit=1)[0]
                if pkg:
                    deps.add(_normalize_pep503(pkg))

    req_txt = workspace / "requirements.txt"
    if req_txt.is_file():
        for line in req_txt.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or stripped.startswith("-"):
                continue
            pkg = _REQ_SPLIT_RE.split(stripped, maxsplit=1)[0]
            if pkg:
                deps.add(_normalize_pep503(pkg))

    frameworks: List[str] = []
    if "fastapi" in deps:
        frameworks.append("FastAPI")
    if "pydantic" in deps:
        frameworks.append("Pydantic")
    if "pytest" in deps:
        frameworks.append("Pytest")
    return tuple(sorted(deps)), tuple(frameworks)


def _is_test_module_path(rel_posix: str) -> bool:
    p = Path(rel_posix)
    name = p.name
    return (
        "tests" in p.parts[:-1]
        or name.startswith("test_")
        or name.endswith("_test.py")
    )


def _extract_symbols_from_ast(
    tree: ast.AST,
    rel_posix: str,
) -> List[GroundTruthSymbol]:
    symbols: List[GroundTruthSymbol] = []

    def _walk(body: Sequence[ast.stmt], prefix: Tuple[str, ...], in_class: bool) -> None:
        for stmt in body:
            if isinstance(stmt, ast.ClassDef):
                qname = ".".join((*prefix, stmt.name))
                symbols.append(
                    GroundTruthSymbol(
                        qualified_name=qname,
                        kind="class",
                        file_path=rel_posix,
                        start_line=stmt.lineno,
                    )
                )
                _walk(stmt.body, (*prefix, stmt.name), in_class=True)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qname = ".".join((*prefix, stmt.name))
                kind: Literal["function", "method"] = "method" if in_class else "function"
                symbols.append(
                    GroundTruthSymbol(
                        qualified_name=qname,
                        kind=kind,
                        file_path=rel_posix,
                        start_line=stmt.lineno,
                    )
                )
                _walk(stmt.body, (*prefix, stmt.name), in_class=False)

    if isinstance(tree, ast.Module):
        _walk(tree.body, (), in_class=False)
    return symbols


def _extract_attr_chain_names(node: ast.AST) -> Optional[Tuple[str, ...]]:
    """Return dotted attribute chain e.g. ('a', 'b', 'c') for Name/Attribute, else None."""
    parts: List[str] = []
    cur: ast.AST = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return tuple(reversed(parts))
    return None


def _validate_related_test_expectation_ast(
    rel_test: RelatedTestExpectation,
    *,
    test_tree: ast.Module,
    target_mod: str,
    target_imported: bool,
    target_symbols: Tuple[GroundTruthSymbol, ...],
) -> None:
    """Validate RelatedTestExpectation confidence against independent AST import/call analysis.

    Documented fixture rules:
    - 'high': test file imports target and test body executes >= 1 qualifying direct/method call
      targeting a symbol defined in `rel_test.target_file`.
    - 'low': test file imports target and test body references the target module/symbol without
      any qualifying call to its symbols (import-only signal).
    - 'medium': test file imports target, references it, and either executes a qualifying call
      only inside a conditional/control-flow block or marks a documented fixture rule.
    """
    if rel_test.confidence not in ("high", "medium", "low"):
        raise AssertionError(
            f"Unsupported confidence classification {rel_test.confidence!r} for "
            f"{rel_test.test_file}::{rel_test.test_name}"
        )
    if not target_imported:
        raise AssertionError(
            f"Inconsistent RelatedTestExpectation for {rel_test.test_file}::{rel_test.test_name}: "
            f"test file does not import target {rel_test.target_file!r}"
        )

    fn_node: Optional[ast.FunctionDef | ast.AsyncFunctionDef] = None
    for stmt in test_tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == rel_test.test_name:
            fn_node = stmt
            break
        if isinstance(stmt, ast.ClassDef):
            for member in stmt.body:
                if (
                    isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and member.name == rel_test.test_name
                ):
                    fn_node = member
                    break
            if fn_node is not None:
                break
    assert fn_node is not None, (
        f"Test AST node {rel_test.test_name!r} not found in {rel_test.test_file}"
    )

    target_symbol_names = {s.qualified_name for s in target_symbols}
    target_top_names = {s.qualified_name.split(".", 1)[0] for s in target_symbols}
    target_classes = {s.qualified_name for s in target_symbols if s.kind == "class"}
    methods_by_class: Dict[str, Set[str]] = defaultdict(set)
    for s in target_symbols:
        if s.kind == "method" and "." in s.qualified_name:
            cls_name, meth_name = s.qualified_name.split(".", 1)
            methods_by_class[cls_name].add(meth_name)

    module_chain_aliases: Set[Tuple[str, ...]] = set()
    imported_symbol_aliases: Dict[str, str] = {}
    target_parts = tuple(target_mod.split(".")) if target_mod else ()

    def _collect_imports_outside_nested(stmts: Sequence[ast.stmt]) -> List[ast.stmt]:
        collected: List[ast.stmt] = []
        for s in stmts:
            if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(s, (ast.Import, ast.ImportFrom)):
                collected.append(s)
            for attr in ("body", "orelse", "finalbody"):
                sub = getattr(s, attr, None)
                if isinstance(sub, list):
                    collected.extend(_collect_imports_outside_nested(sub))
            if isinstance(s, ast.Try):
                for h in s.handlers:
                    collected.extend(_collect_imports_outside_nested(h.body))
        return collected

    import_stmts = [
        *[s for s in test_tree.body if isinstance(s, (ast.Import, ast.ImportFrom))],
        *_collect_imports_outside_nested(fn_node.body),
    ]
    for stmt in import_stmts:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                alias_parts = tuple(alias.name.split("."))
                if alias.name == target_mod or (
                    target_parts and len(alias_parts) > len(target_parts) and alias_parts[: len(target_parts)] == target_parts
                ):
                    if alias.asname:
                        module_chain_aliases.add((alias.asname,))
                    else:
                        module_chain_aliases.add(alias_parts)
                elif target_parts and len(target_parts) > len(alias_parts) and target_parts[: len(alias_parts)] == alias_parts:
                    if alias.asname:
                        module_chain_aliases.add((alias.asname, *target_parts[len(alias_parts) :]))
                    else:
                        module_chain_aliases.add(target_parts)
        elif isinstance(stmt, ast.ImportFrom) and stmt.module == target_mod:
            for alias in stmt.names:
                local_name = alias.asname or alias.name
                if alias.name in target_top_names:
                    imported_symbol_aliases[local_name] = alias.name
        elif isinstance(stmt, ast.ImportFrom) and stmt.module and target_mod:
            parent_mod = ".".join(target_parts[:-1]) if len(target_parts) > 1 else ""
            if stmt.module == parent_mod:
                for alias in stmt.names:
                    if alias.name == target_parts[-1]:
                        module_chain_aliases.add((alias.asname or alias.name,))

    references_target = False
    unconditional_calls: List[str] = []
    conditional_calls: List[str] = []
    assigned_class_vars: Dict[str, str] = {}

    def _inspect_calls(node: ast.AST, *, in_control_flow: bool) -> None:
        nonlocal references_target
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            # Do not count calls inside nested function/class/lambda definitions as executed by the test body.
            return

        if isinstance(node, (ast.If, ast.While, ast.For, ast.AsyncFor, ast.With, ast.AsyncWith, ast.Try)):
            for child in ast.iter_child_nodes(node):
                _inspect_calls(child, in_control_flow=True)
            return

        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if isinstance(node.value, ast.Call):
                call_chain = _extract_attr_chain_names(node.value.func)
                if call_chain and len(call_chain) == 1 and imported_symbol_aliases.get(call_chain[0]) in target_classes:
                    assigned_class_vars[node.targets[0].id] = imported_symbol_aliases[call_chain[0]]

        if isinstance(node, ast.Call):
            chain = _extract_attr_chain_names(node.func)
            matched: Optional[str] = None
            if chain and len(chain) == 1 and chain[0] in imported_symbol_aliases:
                matched = imported_symbol_aliases[chain[0]]
            elif chain and len(chain) >= 2:
                for mod_alias in module_chain_aliases:
                    if chain[: len(mod_alias)] == mod_alias:
                        trailing = ".".join(chain[len(mod_alias) :])
                        if trailing in target_symbol_names:
                            matched = trailing
                            break
                if matched is None and len(chain) == 2 and chain[0] in assigned_class_vars:
                    cls_name = assigned_class_vars[chain[0]]
                    if chain[1] in methods_by_class.get(cls_name, set()):
                        matched = f"{cls_name}.{chain[1]}"
            elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Call):
                ctor_chain = _extract_attr_chain_names(node.func.value.func)
                cls_name: Optional[str] = None
                if ctor_chain and len(ctor_chain) == 1:
                    cand = imported_symbol_aliases.get(ctor_chain[0])
                    if cand in target_classes:
                        cls_name = cand
                elif ctor_chain:
                    for mod_alias in module_chain_aliases:
                        if ctor_chain[: len(mod_alias)] == mod_alias:
                            trailing = ".".join(ctor_chain[len(mod_alias) :])
                            if trailing in target_classes:
                                cls_name = trailing
                                break
                if cls_name and node.func.attr in methods_by_class.get(cls_name, set()):
                    matched = f"{cls_name}.{node.func.attr}"

            if matched is not None:
                references_target = True
                if in_control_flow:
                    conditional_calls.append(matched)
                else:
                    unconditional_calls.append(matched)

        chain = _extract_attr_chain_names(node)
        if chain is not None:
            if chain[0] in imported_symbol_aliases or any(
                chain[: len(mod_alias)] == mod_alias or (len(chain) == 1 and mod_alias[0] == chain[0])
                for mod_alias in module_chain_aliases
            ):
                references_target = True

        for child in ast.iter_child_nodes(node):
            _inspect_calls(child, in_control_flow=in_control_flow)

    for stmt in fn_node.body:
        _inspect_calls(stmt, in_control_flow=False)

    all_calls = unconditional_calls + conditional_calls
    if rel_test.confidence == "high":
        if not references_target or not all_calls:
            raise AssertionError(
                f"Inconsistent RelatedTestExpectation for {rel_test.test_file}::{rel_test.test_name}: "
                f"marked confidence='high' against {rel_test.target_file!r}, but AST analysis found no qualifying call"
            )
    elif rel_test.confidence == "low":
        if not references_target:
            raise AssertionError(
                f"Inconsistent RelatedTestExpectation for {rel_test.test_file}::{rel_test.test_name}: "
                f"marked confidence='low' against {rel_test.target_file!r}, but test body does not reference target"
            )
        if all_calls:
            raise AssertionError(
                f"Inconsistent RelatedTestExpectation for {rel_test.test_file}::{rel_test.test_name}: "
                f"marked confidence='low' against {rel_test.target_file!r}, but AST analysis found "
                f"qualifying call(s) {sorted(set(all_calls))}"
            )
    else:  # "medium": documented fixture rule requires target import + conditional-only call occurrences
        if not references_target or not conditional_calls or unconditional_calls:
            raise AssertionError(
                f"Inconsistent RelatedTestExpectation for {rel_test.test_file}::{rel_test.test_name}: "
                f"marked confidence='medium' against {rel_test.target_file!r}, violating documented "
                "conditional-only call rule"
            )


def _extract_ground_truth_from_workspace(
    *,
    scenario_id: str,
    workspace: Path,
    unresolved_imports: Sequence[UnresolvedImportExpectation] = (),
    related_tests: Sequence[RelatedTestExpectation] = (),
    missing_module_queries: Sequence[str] = (),
    missing_symbol_queries: Sequence[str] = (),
    probe_pending_task_4b: Optional[str] = None,
) -> FixtureGroundTruth:
    """Build repository ground truth purely from disk files, AST parsing, and explicit fixture specs."""
    all_files: List[str] = []
    for path in sorted(workspace.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(workspace).as_posix()
        if rel == ".git" or rel.startswith(".git/"):
            continue
        all_files.append(rel)

    python_files = [f for f in all_files if f.endswith(".py")]
    test_modules = [f for f in python_files if _is_test_module_path(f)]
    prod_modules = [f for f in python_files if f not in set(test_modules)]

    # Build Python module name <-> relative POSIX path map
    mod_to_path: Dict[str, str] = {}
    path_to_mod: Dict[str, str] = {}
    for rel in python_files:
        parts = list(Path(rel).parts)
        if parts[-1] == "__init__.py":
            mod_name = ".".join(parts[:-1])
        else:
            mod_name = ".".join([*parts[:-1], Path(parts[-1]).stem])
        if mod_name:
            mod_to_path[mod_name] = rel
            path_to_mod[rel] = mod_name

    declared_deps, frameworks = _parse_declared_dependencies(workspace)
    declared_set = set(declared_deps)

    all_symbols: List[GroundTruthSymbol] = []
    symbols_by_file: Dict[str, Tuple[GroundTruthSymbol, ...]] = {}
    direct_internal: Dict[str, Set[str]] = defaultdict(set)
    direct_external: Dict[str, Set[str]] = defaultdict(set)
    reverse_importers: Dict[str, Set[str]] = defaultdict(set)

    for rel in python_files:
        tree = ast.parse((workspace / rel).read_text(encoding="utf-8"), filename=rel)
        mod_syms = _extract_symbols_from_ast(tree, rel)
        all_symbols.extend(mod_syms)
        symbols_by_file[rel] = tuple(mod_syms)

        cur_mod = path_to_mod.get(rel, "")
        cur_pkg_parts = cur_mod.split(".") if rel.endswith("/__init__.py") or rel == "__init__.py" else cur_mod.split(".")[:-1]

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    target_path = mod_to_path.get(alias.name)
                    top_pkg = _normalize_pep503(alias.name.split(".", 1)[0])
                    if target_path is not None:
                        direct_internal[rel].add(target_path)
                        reverse_importers[target_path].add(rel)
                    elif top_pkg in declared_set:
                        direct_external[rel].add(top_pkg)
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    up = node.level - 1
                    base_parts = cur_pkg_parts[:-up] if up > 0 else list(cur_pkg_parts)
                    if node.module:
                        cand_mod = ".".join([*base_parts, *node.module.split(".")])
                    else:
                        cand_mod = ".".join(base_parts)
                else:
                    cand_mod = node.module or ""

                target_path = mod_to_path.get(cand_mod)
                if target_path is None:
                    for alias in node.names:
                        sub_mod = f"{cand_mod}.{alias.name}" if cand_mod else alias.name
                        if sub_mod in mod_to_path:
                            sub_path = mod_to_path[sub_mod]
                            direct_internal[rel].add(sub_path)
                            reverse_importers[sub_path].add(rel)
                if target_path is not None:
                    direct_internal[rel].add(target_path)
                    reverse_importers[target_path].add(rel)
                elif cand_mod:
                    top_pkg = _normalize_pep503(cand_mod.split(".", 1)[0])
                    if top_pkg in declared_set:
                        direct_external[rel].add(top_pkg)

        # Ensure every python file appears as key cleanly
        direct_internal.setdefault(rel, set())
        direct_external.setdefault(rel, set())
        reverse_importers.setdefault(rel, set())

    # Cross-check explicit unresolved expectations exist in AST imports of source_file
    for spec in unresolved_imports:
        src_tree = ast.parse((workspace / spec.source_file).read_text(encoding="utf-8"))
        imported_tokens: Set[str] = set()
        for node in ast.walk(src_tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_tokens.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                mod_pfx = node.module or ""
                for alias in node.names:
                    imported_tokens.add(alias.name)
                    if mod_pfx:
                        imported_tokens.add(f"{mod_pfx}.{alias.name}")
                        imported_tokens.add(mod_pfx)
        assert spec.imported_name in imported_tokens, (
            f"Fixture mismatch: unresolved spec {spec} not present in {spec.source_file}"
        )

    # Cross-check explicit related-test expectations against AST imports and call behavior
    parsed_trees = {
        rel: ast.parse((workspace / rel).read_text(encoding="utf-8"), filename=rel)
        for rel in python_files
    }
    sym_names_by_file = {f: {s.qualified_name for s in syms} for f, syms in symbols_by_file.items()}
    for rel_test in related_tests:
        assert rel_test.test_name in sym_names_by_file.get(rel_test.test_file, set()), (
            f"Fixture mismatch: test function {rel_test.test_name!r} missing in {rel_test.test_file}"
        )
        assert rel_test.target_file in python_files, (
            f"Fixture mismatch: target_file {rel_test.target_file!r} missing"
        )
        _validate_related_test_expectation_ast(
            rel_test,
            test_tree=parsed_trees[rel_test.test_file],
            target_mod=path_to_mod.get(rel_test.target_file, ""),
            target_imported=rel_test.target_file in direct_internal.get(rel_test.test_file, set()),
            target_symbols=symbols_by_file.get(rel_test.target_file, ()),
        )

    return FixtureGroundTruth(
        scenario_id=scenario_id,
        workspace_path=workspace,
        all_files=tuple(all_files),
        python_files=tuple(python_files),
        prod_modules=tuple(prod_modules),
        test_modules=tuple(test_modules),
        declared_dependencies=declared_deps,
        expected_frameworks=frameworks,
        symbols=tuple(all_symbols),
        symbols_by_file=symbols_by_file,
        direct_internal_imports={k: tuple(sorted(v)) for k, v in direct_internal.items()},
        direct_external_imports={k: tuple(sorted(v)) for k, v in direct_external.items()},
        reverse_importers={k: tuple(sorted(v)) for k, v in reverse_importers.items()},
        unresolved_imports=tuple(unresolved_imports),
        related_tests=tuple(related_tests),
        missing_module_queries=tuple(missing_module_queries),
        missing_symbol_queries=tuple(missing_symbol_queries),
        probe_pending_task_4b=probe_pending_task_4b,
    )


def _write_files(root: Path, files: Dict[str, str]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for rel_posix, content in files.items():
        path = root / rel_posix
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return root


# ---------------------------------------------------------------------------
# 7 Deterministic Synthetic Benchmark Fixtures (+ >200-Row Probe)
# ---------------------------------------------------------------------------


def build_arch_and_dependencies_fixture(root: Path) -> FixtureGroundTruth:
    """Scenario 1: Architecture summary, prod/test split, frameworks, dependencies, unresolved import."""
    files = {
        "pyproject.toml": (
            '[project]\nname = "arch-bench"\nversion = "0.1.0"\n'
            'dependencies = ["fastapi>=0.110", "pydantic>=2.0", "pytest>=8.0"]\n'
        ),
        ".github/workflows/ci.yml": "name: CI\non: [push]\n",
        "pkg_a/__init__.py": "",
        "pkg_a/models.py": (
            "from pydantic import BaseModel\n\n"
            "class Item(BaseModel):\n"
            "    name: str\n"
        ),
        "pkg_a/service.py": (
            "from fastapi import FastAPI\n"
            "from pkg_a.models import Item\n"
            "from missing_external_pkg import phantom_api\n\n"
            "def create_app() -> FastAPI:\n"
            "    return FastAPI()\n\n"
            "def normalize_item(item: Item) -> str:\n"
            "    return item.name.strip()\n"
        ),
        "pkg_b/__init__.py": "",
        "pkg_b/client.py": (
            "from pkg_a.service import normalize_item\n"
            "from pkg_a.models import Item\n\n"
            "def submit_name(raw: str) -> str:\n"
            "    return normalize_item(Item(name=raw))\n"
        ),
        "tests/__init__.py": "",
        "tests/test_service.py": (
            "import pytest\n"
            "from pkg_a.models import Item\n"
            "from pkg_a.service import normalize_item\n\n"
            "def test_normalize_item():\n"
            "    assert normalize_item(Item(name='  ok ')) == 'ok'\n"
        ),
    }
    ws = _write_files(root, files)
    return _extract_ground_truth_from_workspace(
        scenario_id="arch_and_dependencies",
        workspace=ws,
        unresolved_imports=[
            UnresolvedImportExpectation(
                source_file="pkg_a/service.py",
                imported_name="phantom_api",
                target_kind="unresolved",
            )
        ],
        related_tests=[
            RelatedTestExpectation(
                test_file="tests/test_service.py",
                test_name="test_normalize_item",
                target_file="pkg_a/service.py",
                confidence="high",
            )
        ],
    )


def build_symbol_lookup_fixture(root: Path) -> FixtureGroundTruth:
    """Scenario 2: Exact qualified_name, prefix search, file_path filter, and multi-page symbol lookup."""
    engine_methods = "\n".join(
        f"    def step_{i:02d}(self, x: int) -> int:\n        return x + {i}\n"
        for i in range(12)
    )
    run_helpers = "\n".join(
        f"def run_task_{i:02d}(value: int) -> int:\n    return value * {i + 1}\n"
        for i in range(12)
    )
    files = {
        "sym_pkg/__init__.py": "",
        "sym_pkg/engine.py": (
            "class Service:\n"
            "    def run(self, v: int) -> int:\n"
            "        return v\n\n"
            "    def stop(self) -> None:\n"
            "        return None\n"
            f"{engine_methods}"
        ),
        "sym_pkg/worker.py": (
            "class Worker:\n"
            "    def run(self, v: int) -> int:\n"
            "        return v + 1\n\n"
            f"{run_helpers}"
        ),
        "sym_pkg/misc.py": (
            "def alpha_helper() -> str:\n    return 'a'\n\n"
            "def beta_helper() -> str:\n    return 'b'\n\n"
            "def run_pipeline() -> str:\n    return 'done'\n"
        ),
    }
    ws = _write_files(root, files)
    return _extract_ground_truth_from_workspace(
        scenario_id="symbol_lookup",
        workspace=ws,
        missing_symbol_queries=["NoSuchSymbol", "Service.missing_method"],
    )


def build_imports_and_reverse_importers_fixture(root: Path) -> FixtureGroundTruth:
    """Scenario 3: Multi-caller hub module with coalesced multi-binding imports & reverse importers."""
    files = {
        "pyproject.toml": '[project]\nname = "imp-bench"\nversion = "0.1.0"\ndependencies = ["pydantic>=2.0"]\n',
        "core/__init__.py": "",
        "core/tokens.py": "def sign(payload: str) -> str:\n    return f'sig:{payload}'\n",
        "core/auth.py": (
            "from pydantic import BaseModel\n"
            "from core.tokens import sign\n"
            "from core.missing_mod import ghost_helper\n\n"
            "class User(BaseModel):\n"
            "    username: str\n\n"
            "def authenticate(user: User) -> str:\n"
            "    return sign(user.username)\n"
        ),
        "api/__init__.py": "",
        "api/routes.py": (
            "from core.auth import User, authenticate\n\n"
            "def login(name: str) -> str:\n"
            "    return authenticate(User(username=name))\n"
        ),
        "api/deps.py": (
            "from core.auth import authenticate\n\n"
            "def dep_auth(user):\n"
            "    return authenticate(user)\n"
        ),
        "jobs/__init__.py": "",
        "jobs/sync.py": (
            "import core.auth\n\n"
            "def sync_user() -> str:\n"
            "    return core.auth.__name__\n"
        ),
        "jobs/cleanup.py": (
            "from core.auth import User\n\n"
            "def build_guest() -> User:\n"
            "    return User(username='guest')\n"
        ),
        "cli/__init__.py": "",
        "cli/main.py": (
            "from core.auth import authenticate, User\n\n"
            "def run_cli() -> str:\n"
            "    return authenticate(User(username='cli'))\n"
        ),
        "tests/__init__.py": "",
        "tests/test_auth.py": (
            "from core.auth import User, authenticate\n\n"
            "def test_authenticate():\n"
            "    assert authenticate(User(username='alice')) == 'sig:alice'\n"
        ),
    }
    ws = _write_files(root, files)
    return _extract_ground_truth_from_workspace(
        scenario_id="imports_and_reverse_importers",
        workspace=ws,
        unresolved_imports=[
            UnresolvedImportExpectation(
                source_file="core/auth.py",
                imported_name="ghost_helper",
                target_kind="unresolved",
            )
        ],
        related_tests=[
            RelatedTestExpectation(
                test_file="tests/test_auth.py",
                test_name="test_authenticate",
                target_file="core/auth.py",
                confidence="high",
            )
        ],
    )


def build_related_tests_and_probe_fixture(
    root: Path,
    *,
    low_noise_count: int = 205,
) -> FixtureGroundTruth:
    """Scenario 4 (+ Task 4B Probe): High-signal tests outnumbered by >200 earlier low-confidence edges.

    Naming `tests/test_a_noise_bulk.py::test_aaa_000..` ensures deterministic edge IDs sort strictly
    before `tests/test_z_real_signal.py::test_zzz_*` under `edge_id ASC` SQLite ordering, enabling
    Task 4B to probe whether `query_related_tests(..., min_confidence='high')` misses signal after row 200.
    """
    low_fns = "\n".join(
        f"def test_aaa_{i:03d}() -> None:\n    assert billing.calculator is not None\n"
        for i in range(low_noise_count)
    )
    files = {
        "billing/__init__.py": "",
        "billing/calculator.py": (
            "def compute(x: int) -> int:\n"
            "    return x * 2\n\n"
            "class Calculator:\n"
            "    def apply(self, x: int) -> int:\n"
            "        return compute(x)\n"
        ),
        "tests/__init__.py": "",
        "tests/test_a_noise_bulk.py": f"import billing.calculator\n\n{low_fns}",
        "tests/test_z_real_signal.py": (
            "from billing.calculator import Calculator, compute\n\n"
            "def test_zzz_compute_direct() -> None:\n"
            "    assert compute(4) == 8\n\n"
            "def test_zzz_calculator_apply() -> None:\n"
            "    assert Calculator().apply(5) == 10\n"
        ),
    }
    ws = _write_files(root, files)
    expectations = [
        RelatedTestExpectation(
            test_file="tests/test_a_noise_bulk.py",
            test_name=f"test_aaa_{i:03d}",
            target_file="billing/calculator.py",
            confidence="low",
        )
        for i in range(low_noise_count)
    ] + [
        RelatedTestExpectation(
            test_file="tests/test_z_real_signal.py",
            test_name="test_zzz_compute_direct",
            target_file="billing/calculator.py",
            confidence="high",
        ),
        RelatedTestExpectation(
            test_file="tests/test_z_real_signal.py",
            test_name="test_zzz_calculator_apply",
            target_file="billing/calculator.py",
            confidence="high",
        ),
    ]
    return _extract_ground_truth_from_workspace(
        scenario_id="related_tests_confidence_and_probe",
        workspace=ws,
        related_tests=expectations,
        probe_pending_task_4b=(
            f"{low_noise_count} low-confidence edges lex-ordered before 2 high-confidence edges; "
            "Task 4B will probe query_related_tests 200-row pre-filter cutoff."
        ),
    )


def build_missing_and_empty_fixture(root: Path) -> FixtureGroundTruth:
    """Scenario 5: Missing module/symbol lookups, non-Python config file, and zero-caller/zero-test module."""
    files = {
        ".github/workflows/ci.yml": "name: CI\n",
        "solo/__init__.py": "",
        "solo/isolated.py": (
            "def standalone(x: int) -> int:\n"
            "    return x + 10\n"
        ),
    }
    ws = _write_files(root, files)
    return _extract_ground_truth_from_workspace(
        scenario_id="missing_and_empty",
        workspace=ws,
        missing_module_queries=[
            "solo/does_not_exist.py",
            ".github/workflows/ci.yml",
        ],
        missing_symbol_queries=[
            "NonExistentClass",
            "solo.isolated.missing_fn",
        ],
    )


def build_pagination_and_truncation_fixture(root: Path) -> FixtureGroundTruth:
    """Scenario 6: Multi-page modules (>60), oversized hub module (40 documented fns + 15 callers)."""
    files: Dict[str, str] = {"mods/__init__.py": "", "large_mod/__init__.py": "", "callers/__init__.py": ""}

    # 62 standalone modules under mods/ (65+ modules total for pagination testing)
    for i in range(62):
        files[f"mods/m_{i:02d}.py"] = f"def mod_fn_{i:02d}() -> int:\n    return {i}\n"

    # Large module with 40 functions with long docstrings + 6 params to stress max_chars truncation
    doc_filler = "detailed behavioral specification " * 8
    mega_fns = "\n".join(
        f"def mega_fn_{i:02d}(a0: int, a1: int, a2: int, a3: int, a4: int, a5: int) -> int:\n"
        f'    """{doc_filler}#{i:02d}."""\n'
        f"    return a0 + a1 + a2 + a3 + a4 + a5 + {i}\n"
        for i in range(40)
    )
    files["large_mod/mega.py"] = mega_fns

    # 15 caller modules importing large_mod/mega.py
    for i in range(15):
        files[f"callers/c_{i:02d}.py"] = (
            f"from large_mod.mega import mega_fn_{i:02d}\n\n"
            f"def call_{i:02d}() -> int:\n"
            f"    return mega_fn_{i:02d}(1, 2, 3, 4, 5, 6)\n"
        )

    ws = _write_files(root, files)
    return _extract_ground_truth_from_workspace(
        scenario_id="pagination_and_truncation",
        workspace=ws,
    )


def build_scaled_repo_fixture(
    root: Path,
    *,
    num_packages: int = 15,
    prod_modules_per_package: int = 8,
    symbols_per_prod_module: int = 8,
    num_test_modules: int = 15,
) -> FixtureGroundTruth:
    """Scenario 7: Scaled deterministic repository (~150 Python modules, ~1,000 symbols).

    With defaults:
    - 15 `__init__.py` + (15 * 8 = 120) prod modules + 15 test modules = 150 Python modules
    - (120 * 8 = 960) prod symbols + (15 * 2 = 30) pkg helper symbols + (15 * 1 = 15) tests = 1,005 symbols
    """
    files: Dict[str, str] = {
        "pyproject.toml": (
            '[project]\nname = "scaled-bench"\nversion = "0.1.0"\n'
            'dependencies = ["pydantic>=2.0", "pytest>=8.0"]\n'
        ),
    }
    test_expectations: List[RelatedTestExpectation] = []

    for pkg_idx in range(num_packages):
        pkg = f"pkg_{pkg_idx:02d}"
        files[f"{pkg}/__init__.py"] = (
            f"def pkg_{pkg_idx:02d}_version() -> str:\n    return '1.0'\n"
            f"def pkg_{pkg_idx:02d}_label() -> str:\n    return '{pkg}'\n"
        )
        for mod_idx in range(prod_modules_per_package):
            lines: List[str] = []
            if mod_idx > 0:
                lines.append(f"from {pkg}.mod_00 import sym_00_00")
            elif pkg_idx > 0:
                prev_pkg = f"pkg_{pkg_idx - 1:02d}"
                lines.append(f"from {prev_pkg}.mod_00 import sym_00_00")
            lines.append("")
            for sym_idx in range(symbols_per_prod_module):
                lines.append(
                    f"def sym_{mod_idx:02d}_{sym_idx:02d}(v: int) -> int:\n"
                    f"    return v + {pkg_idx * 100 + mod_idx * 10 + sym_idx}\n"
                )
            files[f"{pkg}/mod_{mod_idx:02d}.py"] = "\n".join(lines) + "\n"

    for t_idx in range(num_test_modules):
        target_pkg = f"pkg_{t_idx % num_packages:02d}"
        target_file = f"{target_pkg}/mod_00.py"
        t_file = f"tests/test_pkg_{t_idx:02d}.py"
        t_name = f"test_scaled_{t_idx:02d}"
        files[t_file] = (
            f"from {target_pkg}.mod_00 import sym_00_00\n\n"
            f"def {t_name}() -> None:\n"
            f"    assert sym_00_00(1) >= 1\n"
        )
        test_expectations.append(
            RelatedTestExpectation(
                test_file=t_file,
                test_name=t_name,
                target_file=target_file,
                confidence="high",
            )
        )

    ws = _write_files(root, files)
    return _extract_ground_truth_from_workspace(
        scenario_id="scaled_repo",
        workspace=ws,
        related_tests=test_expectations,
    )


# ---------------------------------------------------------------------------
# Task 4A Unit Tests: Metric Engine & Independent Fixture Verification
# ---------------------------------------------------------------------------


def test_pure_metric_functions_and_edge_cases() -> None:
    """Verify metric calculations, empty-set guards, duplicate capping, and error bounds."""
    # 1. precision_at_k (fixed denominator k) & recall_at_k
    relevant = {"a", "b", "c"}
    assert precision_at_k(["a", "x", "b", "y"], relevant, k=2) == 0.5
    assert precision_at_k(["a", "x", "b", "y"], relevant, k=4) == 0.5
    assert precision_at_k(["a", "a", "b"], relevant, k=3) == pytest.approx(2 / 3)  # no >1.0 from dups
    assert precision_at_k(["a", "b"], relevant, k=25) == pytest.approx(0.08)
    five_relevant = {"a", "b", "c", "d", "e"}
    assert precision_at_k(["a", "b", "c", "d", "e"], five_relevant, k=5) == 1.0
    assert recall_at_k(["a", "x", "b", "y"], relevant, k=2) == pytest.approx(1 / 3)
    assert recall_at_k(["a", "x", "b", "c"], relevant, k=4) == 1.0

    # Empty retrieved and empty relevant cases avoid division by zero
    assert precision_at_k([], set(), k=5) == 1.0
    assert precision_at_k([], {"a"}, k=5) == 0.0
    assert precision_at_k(["extra"], set(), k=5) == 0.0
    assert recall_at_k([], set(), k=5) == 1.0
    assert recall_at_k(["extra"], set(), k=5) == 0.0

    with pytest.raises(ValueError, match="positive integer"):
        precision_at_k(["a"], {"a"}, k=0)
    with pytest.raises(ValueError, match="positive integer"):
        recall_at_k(["a"], {"a"}, k=-1)

    # 2. mrr_at_k (strictly scoped to related-test ordering/filtering checks)
    assert mrr_at_k([], k=5) == 0.0
    mrr = mrr_at_k(
        [
            (["low1", "low2", "high1"], {"high1"}),  # rank 3 -> 1/3
            (["high2", "low3"], {"high2"}),          # rank 1 -> 1.0
            (["low4", "low5"], {"high3"}),           # missing -> 0.0
        ],
        k=3,
    )
    assert mrr == pytest.approx((1 / 3 + 1.0 + 0.0) / 3)
    with pytest.raises(ValueError, match="positive integer"):
        mrr_at_k([(["a"], {"a"})], k=0)

    # 3. exact_match_accuracy
    assert exact_match_accuracy([]) == 0.0
    assert exact_match_accuracy([(1, 1), ("x", "y"), ("z", "z")]) == pytest.approx(2 / 3)

    # 4. pagination completeness & cross-page duplicate detection
    rep_ok = evaluate_pagination_completeness([["m1", "m2"], ["m3"]], {"m1", "m2", "m3"})
    assert rep_ok.completeness == 1.0
    assert rep_ok.duplicate_count == 0
    assert rep_ok.extra_count == 0
    assert rep_ok.is_complete_and_unique is True

    rep_dup = evaluate_pagination_completeness([["m1", "m2"], ["m2", "m_extra"]], {"m1", "m2", "m3"})
    assert rep_dup.completeness == pytest.approx(2 / 3)
    assert rep_dup.duplicates == ("m2",)
    assert rep_dup.duplicate_count == 1
    assert rep_dup.extra_count == 1
    assert rep_dup.is_complete_and_unique is False

    rep_empty = evaluate_pagination_completeness([[]], set())
    assert rep_empty.is_complete_and_unique is True

    # 5. output_bound_compliance
    assert output_bound_compliance([]) == 0.0
    assert output_bound_compliance([("abc", 5), ("x" * 10, 5), (None, 5)]) == pytest.approx(2 / 3)
    with pytest.raises(ValueError, match="non-negative"):
        output_bound_compliance([("abc", -1)])


def test_synthetic_fixtures_and_independent_ground_truth(tmp_path: Path) -> None:
    """Verify all 7 fixtures build deterministically and independent AST/FS ground truth matches."""
    # 1. Architecture & dependencies
    gt_arch = build_arch_and_dependencies_fixture(tmp_path / "arch")
    assert ".github/workflows/ci.yml" in gt_arch.all_files
    assert "pkg_a/service.py" in gt_arch.prod_modules
    assert "tests/test_service.py" in gt_arch.test_modules
    assert gt_arch.declared_dependencies == ("fastapi", "pydantic", "pytest")
    assert gt_arch.expected_frameworks == ("FastAPI", "Pydantic", "Pytest")
    assert "pkg_a/models.py" in gt_arch.direct_internal_imports["pkg_a/service.py"]
    assert set(gt_arch.reverse_importers["pkg_a/models.py"]) == {
        "pkg_a/service.py",
        "pkg_b/client.py",
        "tests/test_service.py",
    }

    # 2. Symbols exact & prefix
    gt_sym = build_symbol_lookup_fixture(tmp_path / "syms")
    sym_qnames = {s.qualified_name for s in gt_sym.symbols}
    assert "Service.run" in sym_qnames
    assert "Worker.run" in sym_qnames
    assert "run_pipeline" in sym_qnames
    assert len([q for q in sym_qnames if q.startswith("run_")]) == 13
    assert len(gt_sym.symbols) >= 30

    # 3. Direct imports & reverse importers
    gt_imp = build_imports_and_reverse_importers_fixture(tmp_path / "imp")
    assert set(gt_imp.reverse_importers["core/auth.py"]) == {
        "api/routes.py",
        "api/deps.py",
        "jobs/sync.py",
        "jobs/cleanup.py",
        "cli/main.py",
        "tests/test_auth.py",
    }
    assert gt_imp.direct_internal_imports["core/auth.py"] == ("core/tokens.py",)
    assert gt_imp.direct_external_imports["core/auth.py"] == ("pydantic",)

    # 4. Related tests + >200 low-confidence correctness probe (verify actual TESTS edge IDs)
    gt_probe = build_related_tests_and_probe_fixture(tmp_path / "probe", low_noise_count=205)
    low_edges = [t for t in gt_probe.related_tests if t.confidence == "low"]
    high_edges = [t for t in gt_probe.related_tests if t.confidence == "high"]
    assert len(low_edges) == 205
    assert len(high_edges) == 2
    assert gt_probe.probe_pending_task_4b is not None

    repo_id = make_repository_id(gt_probe.workspace_path)
    target_mod_id = make_module_id(repo_id, "billing/calculator.py")
    low_edge_ids = [
        make_edge_id(
            "TESTS",
            make_symbol_id(repo_id, t.test_file, t.test_name),
            target_mod_id,
        )
        for t in low_edges
    ]
    high_edge_ids = [
        make_edge_id(
            "TESTS",
            make_symbol_id(repo_id, "tests/test_z_real_signal.py", "test_zzz_compute_direct"),
            make_symbol_id(repo_id, "billing/calculator.py", "compute"),
        ),
        make_edge_id(
            "TESTS",
            make_symbol_id(repo_id, "tests/test_z_real_signal.py", "test_zzz_calculator_apply"),
            make_symbol_id(repo_id, "billing/calculator.py", "Calculator"),
        ),
        make_edge_id(
            "TESTS",
            make_symbol_id(repo_id, "tests/test_z_real_signal.py", "test_zzz_calculator_apply"),
            make_symbol_id(repo_id, "billing/calculator.py", "Calculator.apply"),
        ),
    ]
    assert len(set(low_edge_ids)) == 205
    assert max(low_edge_ids) < min(high_edge_ids)
    assert all(low_id < high_id for low_id in low_edge_ids for high_id in high_edge_ids)

    # Re-generating the probe fixture into the same root produces identical TESTS edge IDs
    gt_probe_repeat = build_related_tests_and_probe_fixture(tmp_path / "probe", low_noise_count=205)
    repo_id_repeat = make_repository_id(gt_probe_repeat.workspace_path)
    assert [
        make_edge_id(
            "TESTS",
            make_symbol_id(repo_id_repeat, t.test_file, t.test_name),
            make_module_id(repo_id_repeat, "billing/calculator.py"),
        )
        for t in gt_probe_repeat.related_tests
        if t.confidence == "low"
    ] == low_edge_ids

    # 5. Missing & empty
    gt_miss = build_missing_and_empty_fixture(tmp_path / "miss")
    assert gt_miss.reverse_importers["solo/isolated.py"] == ()
    assert gt_miss.related_tests == ()
    assert "solo/does_not_exist.py" in gt_miss.missing_module_queries

    # 6. Pagination & truncation
    gt_page = build_pagination_and_truncation_fixture(tmp_path / "page")
    assert len(gt_page.python_files) >= 75
    assert len(gt_page.symbols_by_file["large_mod/mega.py"]) == 40
    assert len(gt_page.reverse_importers["large_mod/mega.py"]) == 15

    # 7. Scaled repository (~150 modules, ~1,000 symbols)
    gt_scale = build_scaled_repo_fixture(tmp_path / "scale")
    assert len(gt_scale.python_files) == 150
    assert len(gt_scale.symbols) == 1005
    assert len(gt_scale.test_modules) == 15
    assert len(gt_scale.related_tests) == 15


def test_ground_truth_rejects_inconsistent_related_test_expectations(tmp_path: Path) -> None:
    """Verify AST validation rejects inconsistent low/high/medium/unimported test expectations."""
    ws = _write_files(
        tmp_path / "bad_gt",
        {
            "mod/__init__.py": "",
            "mod/ops.py": "def work(x: int) -> int:\n    return x + 1\n",
            "tests/__init__.py": "",
            "tests/test_calls.py": (
                "from mod.ops import work\n\n"
                "def test_direct_call() -> None:\n"
                "    assert work(1) == 2\n"
            ),
            "tests/test_import_only.py": (
                "import mod.ops\n\n"
                "def test_no_call() -> None:\n"
                "    assert mod.ops is not None\n"
            ),
            "tests/test_unrelated.py": (
                "def test_nothing() -> None:\n"
                "    assert True\n"
            ),
            "tests/test_mixed_and_nested.py": (
                "from mod.ops import work\n\n"
                "def test_mixed_calls() -> None:\n"
                "    flag = True\n"
                "    if flag:\n"
                "        assert work(1) == 2\n"
                "    assert work(2) == 3\n\n"
                "def test_conditional_only() -> None:\n"
                "    flag = True\n"
                "    if flag:\n"
                "        assert work(1) == 2\n\n"
                "def test_uninvoked_nested_helper() -> None:\n"
                "    assert work is not None\n"
                "    def _unused_helper() -> int:\n"
                "        return work(5)\n"
                "    class _UnusedHolder:\n"
                "        val = work(6)\n"
            ),
        },
    )

    with pytest.raises(AssertionError, match="qualifying call"):
        _extract_ground_truth_from_workspace(
            scenario_id="bad_low",
            workspace=ws,
            related_tests=[
                RelatedTestExpectation(
                    test_file="tests/test_calls.py",
                    test_name="test_direct_call",
                    target_file="mod/ops.py",
                    confidence="low",
                )
            ],
        )

    with pytest.raises(AssertionError, match="no qualifying call"):
        _extract_ground_truth_from_workspace(
            scenario_id="bad_high",
            workspace=ws,
            related_tests=[
                RelatedTestExpectation(
                    test_file="tests/test_import_only.py",
                    test_name="test_no_call",
                    target_file="mod/ops.py",
                    confidence="high",
                )
            ],
        )

    with pytest.raises(AssertionError, match="does not import target"):
        _extract_ground_truth_from_workspace(
            scenario_id="bad_unimported",
            workspace=ws,
            related_tests=[
                RelatedTestExpectation(
                    test_file="tests/test_unrelated.py",
                    test_name="test_nothing",
                    target_file="mod/ops.py",
                    confidence="low",
                )
            ],
        )

    with pytest.raises(AssertionError, match="conditional-only call rule"):
        _extract_ground_truth_from_workspace(
            scenario_id="bad_medium",
            workspace=ws,
            related_tests=[
                RelatedTestExpectation(
                    test_file="tests/test_calls.py",
                    test_name="test_direct_call",
                    target_file="mod/ops.py",
                    confidence="medium",
                )
            ],
        )

    with pytest.raises(AssertionError, match="Unsupported confidence classification"):
        _extract_ground_truth_from_workspace(
            scenario_id="bad_unknown",
            workspace=ws,
            related_tests=[
                RelatedTestExpectation(
                    test_file="tests/test_calls.py",
                    test_name="test_direct_call",
                    target_file="mod/ops.py",
                    confidence="invalid",  # type: ignore[arg-type]
                )
            ],
        )

    # Occurrence-aware: same target function called conditionally AND unconditionally -> reject medium
    with pytest.raises(AssertionError, match="conditional-only call rule"):
        _extract_ground_truth_from_workspace(
            scenario_id="bad_mixed_medium",
            workspace=ws,
            related_tests=[
                RelatedTestExpectation(
                    test_file="tests/test_mixed_and_nested.py",
                    test_name="test_mixed_calls",
                    target_file="mod/ops.py",
                    confidence="medium",
                )
            ],
        )

    # Nested uninvoked helper/class calls must NOT qualify the test as high
    with pytest.raises(AssertionError, match="no qualifying call"):
        _extract_ground_truth_from_workspace(
            scenario_id="bad_nested_high",
            workspace=ws,
            related_tests=[
                RelatedTestExpectation(
                    test_file="tests/test_mixed_and_nested.py",
                    test_name="test_uninvoked_nested_helper",
                    target_file="mod/ops.py",
                    confidence="high",
                )
            ],
        )

    # Uninvoked nested helper with target reference still validates cleanly as low
    gt_nested_low = _extract_ground_truth_from_workspace(
        scenario_id="ok_nested_low",
        workspace=ws,
        related_tests=[
            RelatedTestExpectation(
                test_file="tests/test_mixed_and_nested.py",
                test_name="test_uninvoked_nested_helper",
                target_file="mod/ops.py",
                confidence="low",
            )
        ],
    )
    assert gt_nested_low.related_tests[0].confidence == "low"

    # Genuinely conditional-only target call is accepted as medium
    gt_cond_med = _extract_ground_truth_from_workspace(
        scenario_id="ok_cond_medium",
        workspace=ws,
        related_tests=[
            RelatedTestExpectation(
                test_file="tests/test_mixed_and_nested.py",
                test_name="test_conditional_only",
                target_file="mod/ops.py",
                confidence="medium",
            )
        ],
    )
    assert gt_cond_med.related_tests[0].confidence == "medium"


@pytest.mark.asyncio
async def test_task4b1_related_tests_200_row_confidence_cutoff_probe(tmp_path: Path) -> None:
    """Task 4B.1 regression: SQL-side confidence filtering finds high/medium tests beyond >200 earlier low edges."""
    ws_root = tmp_path / "workspaces"
    ws_root.mkdir(parents=True, exist_ok=True)
    settings = Settings(
        app_env="testing",
        workspaces_root=ws_root,
        knowledge_enabled=True,
        knowledge_database_url=f"sqlite+aiosqlite:///{tmp_path / 'probe_kdb' / 'knowledge.db'}",
        knowledge_okf_root=tmp_path / "probe_okf",
        default_llm_provider="mock",
    )

    # 1. Baseline comparison (low_noise_count=5)
    ws_small = ws_root / "probe_small"
    gt_small = build_related_tests_and_probe_fixture(ws_small, low_noise_count=5)
    expected_high_small = {
        (t.test_file, t.test_name) for t in gt_small.related_tests if t.confidence == "high"
    }
    assert expected_high_small == {
        ("tests/test_z_real_signal.py", "test_zzz_compute_direct"),
        ("tests/test_z_real_signal.py", "test_zzz_calculator_apply"),
    }

    service = KnowledgeService(settings)
    try:
        small_analysis = await service.analyze_repository(ws_small, task_id="task-4b1-small")
        small_snap = small_analysis.metadata.snapshot_id
        assert small_snap is not None

        small_all = await service.query_related_tests(
            ws_small, small_snap, "billing/calculator.py", min_confidence="all", limit=25
        )
        small_high = await service.query_related_tests(
            ws_small, small_snap, "billing/calculator.py", min_confidence="high", limit=25
        )
        assert small_all.success is True and small_high.success is True

        small_all_ids = [(m.test_file_path, m.test_symbol.qualified_name) for m in small_all.matches]
        small_high_ids = [(m.test_file_path, m.test_symbol.qualified_name) for m in small_high.matches]

        # Standard fixed-denominator Precision@K: 2/2 at K=2 (1.0), 2/25 at K=25 (0.08)
        assert precision_at_k(small_high_ids, expected_high_small, k=2) == 1.0
        assert precision_at_k(small_high_ids, expected_high_small, k=25) == pytest.approx(0.08)
        assert recall_at_k(small_high_ids, expected_high_small, k=25) == 1.0
        assert mrr_at_k([(small_high_ids, expected_high_small)], k=25) == 1.0
        # Under min_confidence="all", the 5 earlier low-confidence noise edges push signal out of K=5
        assert precision_at_k(small_all_ids, expected_high_small, k=5) == 0.0
        assert recall_at_k(small_all_ids, expected_high_small, k=5) == 0.0
        assert precision_at_k(small_all_ids, expected_high_small, k=7) == pytest.approx(2 / 7)
        assert recall_at_k(small_all_ids, expected_high_small, k=25) == 1.0
        assert precision_at_k(small_all_ids, expected_high_small, k=25) == pytest.approx(0.08)
        assert mrr_at_k([(small_all_ids, expected_high_small)], k=25) == pytest.approx(1.0 / 6.0)

        # 2. >200-row probe (low_noise_count=205)
        ws_probe = ws_root / "probe_205"
        gt_probe = build_related_tests_and_probe_fixture(ws_probe, low_noise_count=205)
        expected_high_ids = {
            (t.test_file, t.test_name) for t in gt_probe.related_tests if t.confidence == "high"
        }
        expected_low_ids = {
            (t.test_file, t.test_name) for t in gt_probe.related_tests if t.confidence == "low"
        }
        assert len(expected_low_ids) == 205
        assert len(expected_high_ids) == 2

        probe_analysis = await service.analyze_repository(ws_probe, task_id="task-4b1-probe")
        probe_snap = probe_analysis.metadata.snapshot_id
        assert probe_snap is not None

        # Verify SQLite persisted ALL 205 low edges + high symbol edges in ascending edge_id order
        store = await service._ensure_store_initialized()
        assert store is not None
        raw_sqlite_250 = await store.get_related_tests_for_file(
            probe_snap, "billing/calculator.py", limit=250
        )
        raw_edge_ids = [m.edge.id for m in raw_sqlite_250]
        assert raw_edge_ids == sorted(raw_edge_ids)
        assert len(raw_sqlite_250) >= 207
        raw_high = [m for m in raw_sqlite_250 if m.confidence == "high"]
        raw_high_positions = [idx for idx, m in enumerate(raw_sqlite_250) if m.confidence == "high"]
        assert raw_high_positions and min(raw_high_positions) >= 205
        assert {(m.test_file_path, m.test_symbol.qualified_name) for m in raw_high} == expected_high_ids

        # Fixed KnowledgeService.query_related_tests() SQL-side confidence filtering:
        res_high = await service.query_related_tests(
            ws_probe, probe_snap, "billing/calculator.py", min_confidence="high", limit=50
        )
        res_medium = await service.query_related_tests(
            ws_probe, probe_snap, "billing/calculator.py", min_confidence="medium", limit=50
        )
        res_high_one = await service.query_related_tests(
            ws_probe, probe_snap, "billing/calculator.py", min_confidence="high", limit=1
        )
        res_all = await service.query_related_tests(
            ws_probe, probe_snap, "billing/calculator.py", min_confidence="all", limit=50
        )

        assert res_high.success is True
        assert res_medium.success is True
        assert res_high_one.success is True
        assert res_all.success is True

        high_ids = [(m.test_file_path, m.test_symbol.qualified_name) for m in res_high.matches]
        med_ids = [(m.test_file_path, m.test_symbol.qualified_name) for m in res_medium.matches]
        all_ids = [(m.test_file_path, m.test_symbol.qualified_name) for m in res_all.matches]

        # high (limit=50): finds both high-confidence tests past row 200, exact edge_id ASC order, truncated=False
        assert set(high_ids) == expected_high_ids
        assert all(m.confidence == "high" for m in res_high.matches)
        assert [m.edge.id for m in res_high.matches] == [m.edge.id for m in raw_high]
        assert res_high.truncated is False
        assert recall_at_k(high_ids, expected_high_ids, k=50) == 1.0
        assert precision_at_k(high_ids, expected_high_ids, k=2) == 1.0
        assert mrr_at_k([(high_ids, expected_high_ids)], k=50) == 1.0

        # medium (limit=50): finds both high-confidence tests, excludes all 205 low edges, truncated=False
        assert set(med_ids) == expected_high_ids
        assert all(m.confidence in ("high", "medium") for m in res_medium.matches)
        assert [m.edge.id for m in res_medium.matches] == [m.edge.id for m in raw_high]
        assert res_medium.truncated is False
        assert recall_at_k(med_ids, expected_high_ids, k=50) == 1.0
        assert mrr_at_k([(med_ids, expected_high_ids)], k=50) == 1.0

        # high (limit=1): returns exactly 1 high-confidence match in edge_id ASC order with truncated=True
        assert res_high_one.returned == 1
        assert len(res_high_one.matches) == 1
        assert res_high_one.matches[0].confidence == "high"
        assert res_high_one.matches[0].edge.id == raw_high[0].edge.id
        assert res_high_one.truncated is True

        # all (limit=50): preserves edge_id ASC ordering -> first 50 low-confidence edges with truncated=True
        assert len(all_ids) == 50
        assert res_all.truncated is True
        assert all(m.confidence == "low" for m in res_all.matches)
        assert [m.edge.id for m in res_all.matches] == raw_edge_ids[:50]
        assert set(all_ids).issubset(expected_low_ids)
        assert expected_high_ids.isdisjoint(set(all_ids))
        assert precision_at_k(all_ids, expected_high_ids, k=50) == 0.0
        assert recall_at_k(all_ids, expected_high_ids, k=50) == 0.0
        assert mrr_at_k([(all_ids, expected_high_ids)], k=50) == 0.0
    finally:
        await service.close()


# ---------------------------------------------------------------------------
# Task 4B.2a — Architecture, Dependency & Symbol Retrieval Evaluation
# ---------------------------------------------------------------------------


def _make_eval_settings(tmp_path: Path, ws_root: Path, db_name: str) -> Settings:
    """Create isolated testing Settings for retrieval evaluations."""
    return Settings(
        app_env="testing",
        workspaces_root=ws_root,
        knowledge_enabled=True,
        knowledge_database_url=f"sqlite+aiosqlite:///{tmp_path / db_name / 'knowledge.db'}",
        knowledge_okf_root=tmp_path / f"{db_name}_okf",
        default_llm_provider="mock",
    )


async def test_task4b2a_architecture_retrieval_evaluation(tmp_path: Path) -> None:
    """Task 4B.2a (Part A): Evaluate architecture summary, module classification, deps, unresolved imports, and empty/missing repos."""
    ws_root = tmp_path / "workspaces"
    ws_root.mkdir(parents=True, exist_ok=True)
    settings = _make_eval_settings(tmp_path, ws_root, "eval_arch")

    # 1. Architecture, prod/test split, frameworks, dependencies, unresolved imports
    ws_arch = ws_root / "arch_repo"
    gt_arch = build_arch_and_dependencies_fixture(ws_arch)

    # 2. Pagination & truncation fixture (81 Python modules)
    ws_pag = ws_root / "pag_repo"
    gt_pag = build_pagination_and_truncation_fixture(ws_pag)

    # 3. Minimal fixture (no dependencies/frameworks, non-Python file present)
    ws_min = ws_root / "min_repo"
    gt_min = build_missing_and_empty_fixture(ws_min)

    # 4. Non-code / completely empty workspace cases
    ws_docs_only = _write_files(
        ws_root / "docs_only_repo",
        {"README.md": "# Docs Only\n"},
    )
    gt_docs_only = _extract_ground_truth_from_workspace(
        scenario_id="docs_only_empty",
        workspace=ws_docs_only,
    )
    ws_zero = ws_root / "zero_files_repo"
    ws_zero.mkdir(parents=True, exist_ok=True)

    service = KnowledgeService(settings)
    try:
        # --- Scenario 1: arch_and_dependencies ---
        arch_analysis = await service.analyze_repository(ws_arch, task_id="eval-4b2a-arch")
        arch_snap = arch_analysis.metadata.snapshot_id
        assert arch_snap is not None

        summary = await service.query_repo_architecture(ws_arch, arch_snap, section="summary")
        assert summary.success is True
        assert summary.returned == 1
        assert summary.total_available == 1
        assert summary.truncated is False
        assert summary.total_files == len(gt_arch.all_files)
        assert summary.total_modules == len(gt_arch.python_files) == 7
        # file_discovery._is_test_file() intentionally excludes tests/__init__.py and conftest.py
        effective_test_mods = {
            p for p in gt_arch.test_modules if Path(p).name not in ("__init__.py", "conftest.py")
        }
        effective_prod_mods = set(gt_arch.python_files) - effective_test_mods
        assert summary.prod_module_count == len(effective_prod_mods) == 6
        assert summary.test_module_count == len(effective_test_mods) == 1
        assert summary.total_symbols == len(gt_arch.symbols)
        assert [c.file_path for c in summary.configurations] == ["pyproject.toml"]

        retrieved_deps = [d.normalized_name for d in summary.dependencies]
        expected_deps = set(gt_arch.declared_dependencies)
        assert len(retrieved_deps) == len(expected_deps) == 3
        assert precision_at_k(retrieved_deps, expected_deps, k=3) == 1.0
        assert recall_at_k(retrieved_deps, expected_deps, k=3) == 1.0
        assert retrieved_deps == sorted(retrieved_deps, key=str.lower)

        retrieved_fws = [f.name for f in summary.frameworks]
        expected_fws_lower = {f.lower() for f in gt_arch.expected_frameworks}
        # Note: config_analyzer emits lowercase 'pytest' while Task 4A GT emits 'Pytest'
        assert len(retrieved_fws) == len(expected_fws_lower) == 3
        assert precision_at_k([f.lower() for f in retrieved_fws], expected_fws_lower, k=3) == 1.0
        assert recall_at_k([f.lower() for f in retrieved_fws], expected_fws_lower, k=3) == 1.0
        assert retrieved_fws == ["FastAPI", "Pydantic", "pytest"]

        # Modules section + test_only filter classification
        mods_all = await service.query_repo_architecture(ws_arch, arch_snap, section="modules", limit=30)
        mods_prod = await service.query_repo_architecture(
            ws_arch, arch_snap, section="modules", test_only=False, limit=30
        )
        mods_test = await service.query_repo_architecture(
            ws_arch, arch_snap, section="modules", test_only=True, limit=30
        )
        assert mods_all.success and mods_prod.success and mods_test.success
        assert mods_all.truncated is False
        assert mods_all.total_available is None

        all_mod_paths = [m.file_path for m in mods_all.modules]
        prod_mod_paths = [m.file_path for m in mods_prod.modules]
        test_mod_paths = [m.file_path for m in mods_test.modules]
        assert len(all_mod_paths) == len(gt_arch.python_files) == 7
        assert len(prod_mod_paths) == 6
        assert len(test_mod_paths) == 1
        assert precision_at_k(all_mod_paths, set(gt_arch.python_files), k=7) == 1.0
        assert recall_at_k(all_mod_paths, set(gt_arch.python_files), k=7) == 1.0
        # Against scanner-consistent prod/test definition (excluding tests/__init__.py)
        assert precision_at_k(prod_mod_paths, effective_prod_mods, k=6) == 1.0
        assert recall_at_k(prod_mod_paths, effective_prod_mods, k=6) == 1.0
        assert precision_at_k(test_mod_paths, effective_test_mods, k=1) == 1.0
        assert recall_at_k(test_mod_paths, effective_test_mods, k=1) == 1.0
        assert exact_match_accuracy(
            [(m.is_test_file, m.file_path in effective_test_mods) for m in mods_all.modules]
        ) == 1.0
        # Against naive path-only Task 4A classification (tests/__init__.py treated as test)
        assert precision_at_k(prod_mod_paths, set(gt_arch.prod_modules), k=6) == pytest.approx(5 / 6)
        assert recall_at_k(prod_mod_paths, set(gt_arch.prod_modules), k=6) == 1.0
        assert precision_at_k(test_mod_paths, set(gt_arch.test_modules), k=1) == 1.0
        assert recall_at_k(test_mod_paths, set(gt_arch.test_modules), k=2) == 0.5
        assert exact_match_accuracy(
            [(m.is_test_file, m.file_path in set(gt_arch.test_modules)) for m in mods_all.modules]
        ) == pytest.approx(6 / 7)

        # Dependencies section pagination (limit=1 across 3 deps)
        dep_pages: List[List[str]] = []
        dep_truncs: List[bool] = []
        for offset in range(3):
            dep_page = await service.query_repo_architecture(
                ws_arch, arch_snap, section="dependencies", limit=1, offset=offset
            )
            assert dep_page.success is True
            assert dep_page.total_available == 3
            dep_pages.append([d.normalized_name for d in dep_page.dependencies])
            dep_truncs.append(dep_page.truncated)
        dep_report = evaluate_pagination_completeness(dep_pages, expected_deps)
        assert dep_report.is_complete_and_unique is True
        assert dep_report.completeness == 1.0
        assert dep_truncs == [True, True, False]

        # Unresolved imports section
        unres = await service.query_repo_architecture(
            ws_arch, arch_snap, section="unresolved_imports", limit=30
        )
        assert unres.success is True
        assert unres.truncated is False
        assert unres.total_available is None
        retrieved_unres = [
            (r.source_file_path, r.resolution.imported_name, r.resolution.target_kind)
            for r in unres.unresolved_imports
        ]
        expected_unres = {
            (u.source_file, u.imported_name, u.target_kind) for u in gt_arch.unresolved_imports
        }
        assert len(retrieved_unres) == len(expected_unres) == 1
        assert precision_at_k(retrieved_unres, expected_unres, k=1) == 1.0
        assert recall_at_k(retrieved_unres, expected_unres, k=1) == 1.0

        # --- Scenario 2: multi-page modules pagination & deterministic ordering ---
        pag_analysis = await service.analyze_repository(ws_pag, task_id="eval-4b2a-arch-pag")
        pag_snap = pag_analysis.metadata.snapshot_id
        assert pag_snap is not None

        mod_pages: List[List[str]] = []
        mod_truncs: List[bool] = []
        offset = 0
        while True:
            page = await service.query_repo_architecture(
                ws_pag, pag_snap, section="modules", limit=25, offset=offset
            )
            assert page.success is True
            assert page.total_available is None
            mod_pages.append([m.file_path for m in page.modules])
            mod_truncs.append(page.truncated)
            if not page.truncated:
                break
            offset += 25

        pag_report = evaluate_pagination_completeness(mod_pages, set(gt_pag.python_files))
        assert pag_report.is_complete_and_unique is True
        assert pag_report.completeness == 1.0
        assert pag_report.retrieved_unique_count == len(gt_pag.python_files) == 81
        assert pag_report.duplicate_count == 0
        assert mod_truncs == [True, True, True, False]
        assert [len(p) for p in mod_pages] == [25, 25, 25, 6]

        # Deterministic ordering replay check
        replay_page = await service.query_repo_architecture(
            ws_pag, pag_snap, section="modules", limit=25, offset=0
        )
        assert [m.file_path for m in replay_page.modules] == mod_pages[0]

        # --- Scenario 3: minimal & empty repository cases + missing snapshot ---
        min_analysis = await service.analyze_repository(ws_min, task_id="eval-4b2a-arch-min")
        min_snap = min_analysis.metadata.snapshot_id
        assert min_snap is not None
        min_summary = await service.query_repo_architecture(ws_min, min_snap, section="summary")
        assert min_summary.success is True
        assert min_summary.total_files == len(gt_min.all_files) == 3
        assert min_summary.total_modules == len(gt_min.python_files) == 2
        assert min_summary.dependencies == ()
        assert min_summary.frameworks == ()
        min_unres = await service.query_repo_architecture(ws_min, min_snap, section="unresolved_imports")
        assert min_unres.success is True
        assert min_unres.unresolved_imports == ()
        assert precision_at_k([], set(), k=30) == 1.0
        assert recall_at_k([], set(), k=30) == 1.0

        docs_analysis = await service.analyze_repository(ws_docs_only, task_id="eval-4b2a-arch-docs")
        docs_snap = docs_analysis.metadata.snapshot_id
        assert docs_snap is not None
        docs_summary = await service.query_repo_architecture(ws_docs_only, docs_snap, section="summary")
        assert docs_summary.success is True
        assert docs_summary.total_files == len(gt_docs_only.all_files) == 1
        assert docs_summary.total_modules == 0
        assert docs_summary.total_symbols == 0
        assert docs_summary.dependencies == ()
        docs_mods = await service.query_repo_architecture(ws_docs_only, docs_snap, section="modules")
        assert docs_mods.success is True
        assert docs_mods.modules == ()
        assert docs_mods.truncated is False

        zero_analysis = await service.analyze_repository(ws_zero, task_id="eval-4b2a-arch-zero")
        zero_snap = zero_analysis.metadata.snapshot_id
        assert zero_snap is not None
        zero_summary = await service.query_repo_architecture(ws_zero, zero_snap, section="summary")
        assert zero_summary.success is True
        assert zero_summary.total_files == 0
        assert zero_summary.total_modules == 0
        assert zero_summary.total_symbols == 0

        missing_snap = await service.query_repo_architecture(ws_arch, "nonexistent-snapshot-id", section="summary")
        assert missing_snap.success is False
        assert missing_snap.reason == "snapshot_missing"
    finally:
        await service.close()


async def test_task4b2a_dependency_and_import_retrieval_evaluation(tmp_path: Path) -> None:
    """Task 4B.2a (Part B): Evaluate direct imports, reverse importers, coalesced bindings, externals, unresolved, and truncation."""
    ws_root = tmp_path / "workspaces"
    ws_root.mkdir(parents=True, exist_ok=True)
    settings = _make_eval_settings(tmp_path, ws_root, "eval_deps")

    ws_imp = ws_root / "imp_repo"
    gt_imp = build_imports_and_reverse_importers_fixture(ws_imp)

    ws_pag = ws_root / "pag_repo"
    gt_pag = build_pagination_and_truncation_fixture(ws_pag)

    ws_min = ws_root / "min_repo"
    gt_min = build_missing_and_empty_fixture(ws_min)

    # Focused multi-target/multi-statement workspace to verify direct_imports_truncated & edge coalescing
    fanout_files: Dict[str, str] = {"fan_pkg/__init__.py": ""}
    for i in range(6):
        fanout_files[f"fan_pkg/t_{i}.py"] = (
            f"def fn_a_{i}() -> int:\n    return {i}\n"
            f"def fn_b_{i}() -> int:\n    return {i} + 1\n"
        )
    fanout_files["fan_pkg/consumer.py"] = (
        "from fan_pkg.t_0 import fn_a_0\n"
        "from fan_pkg.t_0 import fn_b_0\n"
        "from fan_pkg.t_1 import fn_a_1\n"
        "from fan_pkg.t_2 import fn_a_2\n"
        "from fan_pkg.t_3 import fn_a_3\n"
        "from fan_pkg.t_4 import fn_a_4\n"
        "from fan_pkg.t_5 import fn_a_5\n"
    )
    ws_fan = _write_files(ws_root / "fanout_repo", fanout_files)
    gt_fan = _extract_ground_truth_from_workspace(scenario_id="fanout_direct_imports", workspace=ws_fan)

    service = KnowledgeService(settings)
    try:
        # --- Scenario 1: hub module direct imports, external toggle, reverse importers, coalesced bindings ---
        imp_analysis = await service.analyze_repository(ws_imp, task_id="eval-4b2a-deps")
        imp_snap = imp_analysis.metadata.snapshot_id
        assert imp_snap is not None

        hub_all = await service.inspect_module_knowledge(
            ws_imp, imp_snap, "core/auth.py", include_external_imports=True, limit=25
        )
        assert hub_all.success is True
        assert hub_all.module is not None and hub_all.module.file_path == "core/auth.py"

        hub_internal = [
            g.target_module.file_path
            for g in hub_all.direct_imports
            if g.target_entity_type == "Module" and g.target_module is not None
        ]
        hub_external = [
            g.target_dependency.normalized_name
            for g in hub_all.direct_imports
            if g.target_entity_type == "Dependency" and g.target_dependency is not None
        ]
        expected_hub_internal = set(gt_imp.direct_internal_imports["core/auth.py"])
        expected_hub_external = set(gt_imp.direct_external_imports["core/auth.py"])
        assert set(hub_internal) == expected_hub_internal == {"core/tokens.py"}
        assert set(hub_external) == expected_hub_external == {"pydantic"}
        assert precision_at_k(hub_internal, expected_hub_internal, k=1) == 1.0
        assert recall_at_k(hub_internal, expected_hub_internal, k=25) == 1.0
        assert precision_at_k(hub_external, expected_hub_external, k=1) == 1.0
        assert recall_at_k(hub_external, expected_hub_external, k=25) == 1.0
        assert hub_all.direct_imports_truncated is False

        # External toggle off excludes external Dependency targets while preserving internal targets
        hub_no_ext = await service.inspect_module_knowledge(
            ws_imp, imp_snap, "core/auth.py", include_external_imports=False, limit=25
        )
        assert hub_no_ext.success is True
        assert all(g.target_entity_type == "Module" for g in hub_no_ext.direct_imports)
        hub_no_ext_internal = [
            g.target_module.file_path for g in hub_no_ext.direct_imports if g.target_module is not None
        ]
        assert set(hub_no_ext_internal) == expected_hub_internal
        assert precision_at_k(hub_no_ext_internal, expected_hub_internal, k=1) == 1.0
        assert recall_at_k(hub_no_ext_internal, expected_hub_internal, k=25) == 1.0

        # Unresolved imports on hub module
        hub_unres = [
            (r.source_file_path, r.resolution.imported_name, r.resolution.target_kind)
            for r in hub_all.unresolved_imports
        ]
        expected_hub_unres = {
            (u.source_file, u.imported_name, u.target_kind) for u in gt_imp.unresolved_imports
        }
        assert set(hub_unres) == expected_hub_unres == {("core/auth.py", "ghost_helper", "unresolved")}
        assert hub_all.unresolved_imports_truncated is False

        # Reverse importers on core/auth.py (6 callers)
        expected_rev = set(gt_imp.reverse_importers["core/auth.py"])
        assert len(expected_rev) == 6
        retrieved_rev = [m.file_path for m in hub_all.reverse_importers]
        assert len(retrieved_rev) == 6
        assert len(detect_page_duplicates([retrieved_rev])) == 0
        assert precision_at_k(retrieved_rev, expected_rev, k=6) == 1.0
        assert recall_at_k(retrieved_rev, expected_rev, k=25) == 1.0
        assert hub_all.reverse_importers_truncated is False

        # Multi-binding `from core.auth import User, authenticate` in api/routes.py
        routes_info = await service.inspect_module_knowledge(
            ws_imp, imp_snap, "api/routes.py", limit=25
        )
        assert routes_info.success is True
        assert len(routes_info.direct_imports) == 1
        grouped_auth = routes_info.direct_imports[0]
        assert grouped_auth.target_entity_type == "Module"
        assert grouped_auth.target_path_or_name == "core/auth.py"
        assert set(grouped_auth.imported_names) == {"User", "authenticate"}
        assert len(grouped_auth.edges) >= 1

        # Cross-check architecture unresolved_imports agrees with module unresolved_imports
        arch_unres = await service.query_repo_architecture(
            ws_imp, imp_snap, section="unresolved_imports", limit=30
        )
        assert [
            (r.source_file_path, r.resolution.imported_name, r.resolution.target_kind)
            for r in arch_unres.unresolved_imports
        ] == hub_unres

        # --- Scenario 2: Coalescing multiple import statements & direct_imports_truncated ---
        fan_analysis = await service.analyze_repository(ws_fan, task_id="eval-4b2a-deps-fan")
        fan_snap = fan_analysis.metadata.snapshot_id
        assert fan_snap is not None

        fan_lim3 = await service.inspect_module_knowledge(
            ws_fan, fan_snap, "fan_pkg/consumer.py", limit=3
        )
        fan_full = await service.inspect_module_knowledge(
            ws_fan, fan_snap, "fan_pkg/consumer.py", limit=25
        )
        assert fan_lim3.success is True and fan_full.success is True
        assert len(fan_lim3.direct_imports) == 3
        assert fan_lim3.direct_imports_truncated is True
        expected_fan_targets = set(gt_fan.direct_internal_imports["fan_pkg/consumer.py"])
        assert len(expected_fan_targets) == 6
        full_fan_targets = [
            g.target_module.file_path
            for g in fan_full.direct_imports
            if g.target_module is not None
        ]
        assert len(full_fan_targets) == 6
        assert fan_full.direct_imports_truncated is False
        assert precision_at_k(full_fan_targets, expected_fan_targets, k=6) == 1.0
        assert recall_at_k(full_fan_targets, expected_fan_targets, k=25) == 1.0
        # Verify t_0.py coalesced both separate `from fan_pkg.t_0 import ...` statements
        t0_group = next(g for g in fan_full.direct_imports if g.target_path_or_name == "fan_pkg/t_0.py")
        assert set(t0_group.imported_names) == {"fn_a_0", "fn_b_0"}
        assert len(t0_group.edges) == 2

        # --- Scenario 3: Reverse-importer truncation & single-call limit boundary (inspect has no offset) ---
        pag_analysis = await service.analyze_repository(ws_pag, task_id="eval-4b2a-deps-pag")
        pag_snap = pag_analysis.metadata.snapshot_id
        assert pag_snap is not None

        mega_10 = await service.inspect_module_knowledge(ws_pag, pag_snap, "large_mod/mega.py", limit=10)
        mega_50 = await service.inspect_module_knowledge(ws_pag, pag_snap, "large_mod/mega.py", limit=50)
        assert mega_10.success is True and mega_50.success is True
        assert len(mega_10.reverse_importers) == 10
        assert mega_10.reverse_importers_truncated is True
        assert len(mega_10.symbols) == 10
        assert mega_10.symbols_truncated is True

        expected_mega_revs = set(gt_pag.reverse_importers["large_mod/mega.py"])
        assert len(expected_mega_revs) == 15
        mega_revs_50 = [m.file_path for m in mega_50.reverse_importers]
        assert len(mega_revs_50) == 15
        assert mega_50.reverse_importers_truncated is False
        assert precision_at_k(mega_revs_50, expected_mega_revs, k=15) == 1.0
        assert recall_at_k(mega_revs_50, expected_mega_revs, k=50) == 1.0
        # Truncated prefix is deterministic prefix of full result
        assert [m.file_path for m in mega_10.reverse_importers] == mega_revs_50[:10]

        # --- Scenario 4: isolated module + missing / non-Python modules ---
        min_analysis = await service.analyze_repository(ws_min, task_id="eval-4b2a-deps-min")
        min_snap = min_analysis.metadata.snapshot_id
        assert min_snap is not None

        solo = await service.inspect_module_knowledge(ws_min, min_snap, "solo/isolated.py", limit=25)
        assert solo.success is True
        assert solo.direct_imports == ()
        assert solo.reverse_importers == ()
        assert solo.unresolved_imports == ()
        assert [s.qualified_name for s in solo.symbols] == [
            s.qualified_name for s in gt_min.symbols_by_file["solo/isolated.py"]
        ]

        missing_cases: List[Tuple[Optional[str], Optional[str]]] = []
        for missing_path in gt_min.missing_module_queries:
            res_missing = await service.inspect_module_knowledge(ws_min, min_snap, missing_path)
            assert res_missing.success is False
            missing_cases.append((res_missing.reason, "module_not_found"))
        assert exact_match_accuracy(missing_cases) == 1.0
    finally:
        await service.close()


async def test_task4b2a_symbol_lookup_evaluation(tmp_path: Path) -> None:
    """Task 4B.2a (Part C): Evaluate exact qualified_name, bare-name mismatch, prefix, file_path filter, duplicates, and pagination."""
    ws_root = tmp_path / "workspaces"
    ws_root.mkdir(parents=True, exist_ok=True)
    settings = _make_eval_settings(tmp_path, ws_root, "eval_symbols")

    ws_sym = ws_root / "sym_repo"
    gt_sym = build_symbol_lookup_fixture(ws_sym)

    # Dedicated duplicate-symbol-across-files workspace (without altering Task 4A fixtures)
    ws_dup = _write_files(
        ws_root / "dup_repo",
        {
            "dup_a/__init__.py": "",
            "dup_a/handlers.py": (
                "class Runner:\n"
                "    def run(self) -> str:\n"
                "        return 'a'\n\n"
                "def shared_helper() -> str:\n"
                "    return 'helper-a'\n"
            ),
            "dup_b/__init__.py": "",
            "dup_b/handlers.py": (
                "class Runner:\n"
                "    def run(self) -> str:\n"
                "        return 'b'\n\n"
                "def shared_helper() -> str:\n"
                "    return 'helper-b'\n"
            ),
        },
    )
    gt_dup = _extract_ground_truth_from_workspace(scenario_id="duplicate_symbols", workspace=ws_dup)

    service = KnowledgeService(settings)
    try:
        # --- Scenario 1: build_symbol_lookup_fixture ---
        sym_analysis = await service.analyze_repository(ws_sym, task_id="eval-4b2a-sym")
        sym_snap = sym_analysis.metadata.snapshot_id
        assert sym_snap is not None

        # 1a. Exact qualified_name lookups
        exact_qname_queries = [
            ("Service.run", {("sym_pkg/engine.py", "Service.run")}),
            ("Worker.run", {("sym_pkg/worker.py", "Worker.run")}),
            ("alpha_helper", {("sym_pkg/misc.py", "alpha_helper")}),
            ("run_pipeline", {("sym_pkg/misc.py", "run_pipeline")}),
        ]
        exact_cases: List[Tuple[Set[Tuple[str, str]], Set[Tuple[str, str]]]] = []
        for qname, expected in exact_qname_queries:
            res = await service.query_symbols(ws_sym, sym_snap, qualified_name=qname, limit=25)
            assert res.success is True
            assert res.truncated is False
            got = [(s.provenance.source_file, s.qualified_name) for s in res.symbols]
            assert precision_at_k(got, expected, k=1) == 1.0
            assert recall_at_k(got, expected, k=25) == 1.0
            exact_cases.append((set(got), expected))
        assert exact_match_accuracy(exact_cases) == 1.0

        # 1b. Bare symbol name ("run") & module-prefixed query ("sym_pkg.") do NOT match module-local qualified_name
        bare_run = await service.query_symbols(ws_sym, sym_snap, qualified_name="run", limit=25)
        assert bare_run.success is True
        assert bare_run.symbols == ()
        assert bare_run.returned == 0
        # Ground-truth AST shows 2 methods with bare name "run" (Service.run, Worker.run), 0 returned by exact qualified_name="run"
        bare_run_gt = {
            (s.file_path, s.qualified_name)
            for s in gt_sym.symbols
            if s.qualified_name.split(".")[-1] == "run"
        }
        assert len(bare_run_gt) == 2
        assert recall_at_k([], bare_run_gt, k=25) == 0.0

        mod_prefixed = await service.query_symbols(
            ws_sym, sym_snap, qualified_name_prefix="sym_pkg.", limit=25
        )
        assert mod_prefixed.success is True
        assert mod_prefixed.symbols == ()

        # 1c. Prefix lookups: "run_" (13 matches) and "Service." (14 matches)
        expected_run_prefix = {
            (s.file_path, s.qualified_name)
            for s in gt_sym.symbols
            if s.qualified_name.startswith("run_")
        }
        assert len(expected_run_prefix) == 13
        run_prefix_res = await service.query_symbols(
            ws_sym, sym_snap, qualified_name_prefix="run_", limit=25
        )
        assert run_prefix_res.success is True
        assert run_prefix_res.truncated is False
        run_prefix_got = [(s.provenance.source_file, s.qualified_name) for s in run_prefix_res.symbols]
        assert len(run_prefix_got) == 13
        assert precision_at_k(run_prefix_got, expected_run_prefix, k=13) == 1.0
        assert recall_at_k(run_prefix_got, expected_run_prefix, k=25) == 1.0
        # Prefix queries order deterministically by qualified_name ASC
        assert [s.qualified_name for s in run_prefix_res.symbols] == sorted(
            s.qualified_name for s in run_prefix_res.symbols
        )

        expected_service_prefix = {
            (s.file_path, s.qualified_name)
            for s in gt_sym.symbols
            if s.qualified_name.startswith("Service.")
        }
        assert len(expected_service_prefix) == 14
        svc_prefix_res = await service.query_symbols(
            ws_sym, sym_snap, qualified_name_prefix="Service.", limit=25
        )
        assert svc_prefix_res.success is True
        svc_prefix_got = [(s.provenance.source_file, s.qualified_name) for s in svc_prefix_res.symbols]
        assert precision_at_k(svc_prefix_got, expected_service_prefix, k=14) == 1.0
        assert recall_at_k(svc_prefix_got, expected_service_prefix, k=25) == 1.0

        # 1d. Prefix + file_path filter ("run_" in sym_pkg/worker.py -> excludes sym_pkg/misc.py::run_pipeline)
        expected_worker_run_prefix = {
            (s.file_path, s.qualified_name)
            for s in gt_sym.symbols_by_file["sym_pkg/worker.py"]
            if s.qualified_name.startswith("run_")
        }
        assert len(expected_worker_run_prefix) == 12
        worker_prefix_res = await service.query_symbols(
            ws_sym, sym_snap, file_path="sym_pkg/worker.py", qualified_name_prefix="run_", limit=25
        )
        assert worker_prefix_res.success is True
        worker_prefix_got = [
            (s.provenance.source_file, s.qualified_name) for s in worker_prefix_res.symbols
        ]
        assert precision_at_k(worker_prefix_got, expected_worker_run_prefix, k=12) == 1.0
        assert recall_at_k(worker_prefix_got, expected_worker_run_prefix, k=25) == 1.0

        # 1e. file_path-only lookup preserves file ordinal / declaration order
        expected_engine = [
            (s.file_path, s.qualified_name) for s in gt_sym.symbols_by_file["sym_pkg/engine.py"]
        ]
        engine_res = await service.query_symbols(
            ws_sym, sym_snap, file_path="sym_pkg/engine.py", limit=50
        )
        assert engine_res.success is True
        assert engine_res.truncated is False
        engine_got = [(s.provenance.source_file, s.qualified_name) for s in engine_res.symbols]
        assert engine_got == expected_engine

        # 1f. Multi-page pagination on prefix="run_" (13 symbols, limit=5) and all symbols (32 symbols, limit=7)
        prefix_pages: List[List[Tuple[str, str]]] = []
        prefix_truncs: List[bool] = []
        offset = 0
        while True:
            page = await service.query_symbols(
                ws_sym, sym_snap, qualified_name_prefix="run_", limit=5, offset=offset
            )
            assert page.success is True
            prefix_pages.append([(s.provenance.source_file, s.qualified_name) for s in page.symbols])
            prefix_truncs.append(page.truncated)
            if not page.truncated:
                break
            offset += 5
        prefix_report = evaluate_pagination_completeness(prefix_pages, expected_run_prefix)
        assert prefix_report.is_complete_and_unique is True
        assert prefix_report.completeness == 1.0
        assert prefix_truncs == [True, True, False]
        assert [len(p) for p in prefix_pages] == [5, 5, 3]

        # Unfiltered query_symbols() rejects calls without at least one filter
        with pytest.raises(ValueError, match="At least one filter"):
            await service.query_symbols(ws_sym, sym_snap, limit=7, offset=0)

        # Multi-page query_symbols() over file_path="sym_pkg/engine.py" (15 symbols, limit=6)
        engine_pages: List[List[Tuple[str, str]]] = []
        engine_truncs: List[bool] = []
        offset = 0
        while True:
            page = await service.query_symbols(
                ws_sym, sym_snap, file_path="sym_pkg/engine.py", limit=6, offset=offset
            )
            assert page.success is True
            engine_pages.append([(s.provenance.source_file, s.qualified_name) for s in page.symbols])
            engine_truncs.append(page.truncated)
            if not page.truncated:
                break
            offset += 6
        engine_report = evaluate_pagination_completeness(engine_pages, set(expected_engine))
        assert engine_report.is_complete_and_unique is True
        assert engine_report.completeness == 1.0
        assert engine_truncs == [True, True, False]
        assert [len(p) for p in engine_pages] == [6, 6, 3]

        # Full-snapshot unfiltered SQLite pagination over all 32 symbols
        store = await service._ensure_store_initialized()
        assert store is not None
        all_expected_syms = {(s.file_path, s.qualified_name) for s in gt_sym.symbols}
        all_sym_pages: List[List[Tuple[str, str]]] = []
        offset = 0
        while True:
            rows = await store.find_symbols(sym_snap, limit=7, offset=offset)
            if not rows:
                break
            all_sym_pages.append([(s.provenance.source_file, s.qualified_name) for s in rows])
            if len(rows) < 7:
                break
            offset += 7
        all_sym_report = evaluate_pagination_completeness(all_sym_pages, all_expected_syms)
        assert all_sym_report.is_complete_and_unique is True
        assert all_sym_report.completeness == 1.0
        assert all_sym_report.retrieved_unique_count == len(all_expected_syms) == 32

        # 1g. Missing symbol queries
        missing_sym_cases: List[Tuple[int, int]] = []
        for missing_q in gt_sym.missing_symbol_queries:
            res_missing = await service.query_symbols(ws_sym, sym_snap, qualified_name=missing_q, limit=25)
            assert res_missing.success is True
            assert res_missing.truncated is False
            missing_sym_cases.append((len(res_missing.symbols), 0))
            assert precision_at_k([], set(), k=25) == 1.0
            assert recall_at_k([], set(), k=25) == 1.0
        assert exact_match_accuracy(missing_sym_cases) == 1.0

        # --- Scenario 2: Duplicate symbol qualified_names across different files ---
        dup_analysis = await service.analyze_repository(ws_dup, task_id="eval-4b2a-sym-dup")
        dup_snap = dup_analysis.metadata.snapshot_id
        assert dup_snap is not None

        for dup_qname in ("shared_helper", "Runner.run"):
            expected_dups = {
                (s.file_path, s.qualified_name)
                for s in gt_dup.symbols
                if s.qualified_name == dup_qname
            }
            assert len(expected_dups) == 2
            res_dup = await service.query_symbols(ws_dup, dup_snap, qualified_name=dup_qname, limit=25)
            assert res_dup.success is True
            got_dups = [(s.provenance.source_file, s.qualified_name) for s in res_dup.symbols]
            assert len(got_dups) == 2
            assert precision_at_k(got_dups, expected_dups, k=2) == 1.0
            assert recall_at_k(got_dups, expected_dups, k=25) == 1.0
            assert got_dups == [
                ("dup_a/handlers.py", dup_qname),
                ("dup_b/handlers.py", dup_qname),
            ]

            # file_path filter disambiguates to single target file
            disamb = await service.query_symbols(
                ws_dup,
                dup_snap,
                qualified_name=dup_qname,
                file_path="dup_b/handlers.py",
                limit=25,
            )
            assert disamb.success is True
            assert [(s.provenance.source_file, s.qualified_name) for s in disamb.symbols] == [
                ("dup_b/handlers.py", dup_qname)
            ]
    finally:
        await service.close()


# ---------------------------------------------------------------------------
# Task 4B.2b — Related-Test Retrieval Quality Evaluation
# ---------------------------------------------------------------------------


async def test_task4b2b_related_tests_multi_function_ordering_and_empty_missing_eval(
    tmp_path: Path,
) -> None:
    """Task 4B.2b (Part A): Evaluate function-level identity, edge_id ordering, determinism, and empty/irrelevant/missing targets."""
    ws_root = tmp_path / "workspaces"
    ws_root.mkdir(parents=True, exist_ok=True)
    settings = _make_eval_settings(tmp_path, ws_root, "eval_4b2b_multi")

    ws_repo = _write_files(
        ws_root / "ledger_repo",
        {
            "docs/readme.md": "# Ledger Docs\n",
            "ledger/__init__.py": "",
            "ledger/engine.py": (
                "def post_entry(amount: int) -> int:\n"
                "    return amount + 1\n\n"
                "def audit_entry(amount: int) -> int:\n"
                "    return amount * 2\n"
            ),
            "ledger/low_only.py": (
                "def ping_low() -> str:\n"
                "    return 'pong'\n"
            ),
            "ledger/untested.py": (
                "def orphan_fn() -> int:\n"
                "    return 0\n"
            ),
            "ledger/other.py": (
                "def helper_other() -> int:\n"
                "    return 42\n"
            ),
            "tests/__init__.py": "",
            "tests/test_multi_ledger.py": (
                "import ledger.engine\n"
                "from ledger.other import helper_other\n\n"
                "def test_a_low_ref_one() -> None:\n"
                "    assert ledger.engine is not None\n\n"
                "def test_b_low_ref_two() -> None:\n"
                "    assert ledger.engine.__name__.endswith('engine')\n\n"
                "def test_unrelated_helper() -> None:\n"
                "    assert helper_other() == 42\n\n"
                "def test_y_high_post_entry() -> None:\n"
                "    assert ledger.engine.post_entry(10) == 11\n\n"
                "def test_z_high_audit_entry() -> None:\n"
                "    assert ledger.engine.audit_entry(20) == 40\n"
            ),
            "tests/test_only_low_dep.py": (
                "import ledger.low_only\n\n"
                "def test_low_ref_only() -> None:\n"
                "    assert ledger.low_only is not None\n"
            ),
        },
    )
    gt = _extract_ground_truth_from_workspace(
        scenario_id="related_tests_multi_function",
        workspace=ws_repo,
        related_tests=[
            RelatedTestExpectation(
                test_file="tests/test_multi_ledger.py",
                test_name="test_a_low_ref_one",
                target_file="ledger/engine.py",
                confidence="low",
            ),
            RelatedTestExpectation(
                test_file="tests/test_multi_ledger.py",
                test_name="test_b_low_ref_two",
                target_file="ledger/engine.py",
                confidence="low",
            ),
            RelatedTestExpectation(
                test_file="tests/test_multi_ledger.py",
                test_name="test_y_high_post_entry",
                target_file="ledger/engine.py",
                confidence="high",
            ),
            RelatedTestExpectation(
                test_file="tests/test_multi_ledger.py",
                test_name="test_z_high_audit_entry",
                target_file="ledger/engine.py",
                confidence="high",
            ),
            RelatedTestExpectation(
                test_file="tests/test_multi_ledger.py",
                test_name="test_unrelated_helper",
                target_file="ledger/other.py",
                confidence="high",
            ),
            RelatedTestExpectation(
                test_file="tests/test_only_low_dep.py",
                test_name="test_low_ref_only",
                target_file="ledger/low_only.py",
                confidence="low",
            ),
        ],
    )

    expected_engine_high = {
        (t.test_file, t.test_name)
        for t in gt.related_tests
        if t.target_file == "ledger/engine.py" and t.confidence == "high"
    }
    expected_engine_low = {
        (t.test_file, t.test_name)
        for t in gt.related_tests
        if t.target_file == "ledger/engine.py" and t.confidence == "low"
    }
    expected_engine_all = expected_engine_high | expected_engine_low
    assert len(expected_engine_high) == 2
    assert len(expected_engine_low) == 2

    # Independent edge_id construction verifies ascending deterministic order places low before high
    repo_id = make_repository_id(ws_repo)
    engine_mod_id = make_module_id(repo_id, "ledger/engine.py")
    expected_ordered_pairs_all = [
        pair
        for _, pair in sorted(
            [
                (
                    make_edge_id(
                        "TESTS",
                        make_symbol_id(repo_id, "tests/test_multi_ledger.py", "test_a_low_ref_one"),
                        engine_mod_id,
                    ),
                    ("tests/test_multi_ledger.py", "test_a_low_ref_one"),
                ),
                (
                    make_edge_id(
                        "TESTS",
                        make_symbol_id(repo_id, "tests/test_multi_ledger.py", "test_b_low_ref_two"),
                        engine_mod_id,
                    ),
                    ("tests/test_multi_ledger.py", "test_b_low_ref_two"),
                ),
                (
                    make_edge_id(
                        "TESTS",
                        make_symbol_id(repo_id, "tests/test_multi_ledger.py", "test_y_high_post_entry"),
                        make_symbol_id(repo_id, "ledger/engine.py", "post_entry"),
                    ),
                    ("tests/test_multi_ledger.py", "test_y_high_post_entry"),
                ),
                (
                    make_edge_id(
                        "TESTS",
                        make_symbol_id(repo_id, "tests/test_multi_ledger.py", "test_z_high_audit_entry"),
                        make_symbol_id(repo_id, "ledger/engine.py", "audit_entry"),
                    ),
                    ("tests/test_multi_ledger.py", "test_z_high_audit_entry"),
                ),
            ],
            key=lambda item: item[0],
        )
    ]
    assert expected_ordered_pairs_all == [
        ("tests/test_multi_ledger.py", "test_a_low_ref_one"),
        ("tests/test_multi_ledger.py", "test_b_low_ref_two"),
        ("tests/test_multi_ledger.py", "test_y_high_post_entry"),
        ("tests/test_multi_ledger.py", "test_z_high_audit_entry"),
    ]

    service = KnowledgeService(settings)
    try:
        analysis = await service.analyze_repository(ws_repo, task_id="eval-4b2b-multi")
        snap_id = analysis.metadata.snapshot_id
        assert snap_id is not None

        # 1. Multiple functions in same file: no file-level deduplication, no duplicate function results
        res_all_1 = await service.query_related_tests(
            ws_repo, snap_id, "ledger/engine.py", min_confidence="all", limit=10
        )
        res_all_2 = await service.query_related_tests(
            ws_repo, snap_id, "ledger/engine.py", min_confidence="all", limit=10
        )
        assert res_all_1.success is True and res_all_2.success is True
        assert res_all_1.truncated is False

        got_all = [(m.test_file_path, m.test_symbol.qualified_name) for m in res_all_1.matches]
        got_all_2 = [(m.test_file_path, m.test_symbol.qualified_name) for m in res_all_2.matches]
        assert got_all == got_all_2 == expected_ordered_pairs_all
        assert detect_page_duplicates([got_all]) == ()
        assert ("tests/test_multi_ledger.py", "test_unrelated_helper") not in got_all
        assert [m.edge.id for m in res_all_1.matches] == sorted(m.edge.id for m in res_all_1.matches)

        # Quality metrics for min_confidence='all': high recall once K>=4, diluted Precision@K and MRR@K
        assert precision_at_k(got_all, expected_engine_all, k=4) == 1.0
        assert recall_at_k(got_all, expected_engine_all, k=4) == 1.0
        assert precision_at_k(got_all, expected_engine_high, k=2) == 0.0
        assert recall_at_k(got_all, expected_engine_high, k=2) == 0.0
        assert precision_at_k(got_all, expected_engine_high, k=4) == pytest.approx(0.5)
        assert recall_at_k(got_all, expected_engine_high, k=4) == 1.0
        assert mrr_at_k([(got_all, expected_engine_high)], k=2) == 0.0
        assert mrr_at_k([(got_all, expected_engine_high)], k=4) == pytest.approx(1.0 / 3.0)

        # 2. High-confidence filtering preserves membership & relative order while raising Precision@2 and MRR@4 to 1.0
        res_high_1 = await service.query_related_tests(
            ws_repo, snap_id, "ledger/engine.py", min_confidence="high", limit=10
        )
        res_high_2 = await service.query_related_tests(
            ws_repo, snap_id, "ledger/engine.py", min_confidence="high", limit=10
        )
        assert res_high_1.success is True and res_high_2.success is True
        got_high = [(m.test_file_path, m.test_symbol.qualified_name) for m in res_high_1.matches]
        got_high_2 = [(m.test_file_path, m.test_symbol.qualified_name) for m in res_high_2.matches]
        assert got_high == got_high_2 == [
            ("tests/test_multi_ledger.py", "test_y_high_post_entry"),
            ("tests/test_multi_ledger.py", "test_z_high_audit_entry"),
        ]
        assert [m.edge.id for m in res_high_1.matches] == [
            m.edge.id for m in res_all_1.matches if m.confidence == "high"
        ]
        assert precision_at_k(got_high, expected_engine_high, k=2) == 1.0
        assert recall_at_k(got_high, expected_engine_high, k=10) == 1.0
        assert mrr_at_k([(got_high, expected_engine_high)], k=10) == 1.0

        # 3. Low-only target file: zero high/medium signal, no false positives from unrelated tests
        expected_low_only = {
            (t.test_file, t.test_name)
            for t in gt.related_tests
            if t.target_file == "ledger/low_only.py"
        }
        low_high = await service.query_related_tests(
            ws_repo, snap_id, "ledger/low_only.py", min_confidence="high", limit=10
        )
        low_med = await service.query_related_tests(
            ws_repo, snap_id, "ledger/low_only.py", min_confidence="medium", limit=10
        )
        low_all = await service.query_related_tests(
            ws_repo, snap_id, "ledger/low_only.py", min_confidence="all", limit=10
        )
        assert low_high.success and low_med.success and low_all.success
        assert low_high.matches == () and low_med.matches == ()
        got_low_only = [(m.test_file_path, m.test_symbol.qualified_name) for m in low_all.matches]
        assert got_low_only == [("tests/test_only_low_dep.py", "test_low_ref_only")]
        # Against high/medium relevant set (empty): filtered returns 1.0/1.0/0.0, unfiltered low-only noise returns 0.0
        assert precision_at_k([], set(), k=10) == 1.0
        assert recall_at_k([], set(), k=10) == 1.0
        assert mrr_at_k([([], set())], k=10) == 0.0
        assert precision_at_k(got_low_only, set(), k=1) == 0.0
        assert recall_at_k(got_low_only, set(), k=10) == 0.0
        # Against all-related set: unfiltered achieves 1.0 across metrics
        assert precision_at_k(got_low_only, expected_low_only, k=1) == 1.0
        assert recall_at_k(got_low_only, expected_low_only, k=10) == 1.0
        assert mrr_at_k([(got_low_only, expected_low_only)], k=10) == 1.0

        # 4. Zero-test source file, non-Python file, and missing source path: empty matches without false positives
        for empty_target in ("ledger/untested.py", "docs/readme.md", "ledger/does_not_exist.py"):
            empty_res = await service.query_related_tests(
                ws_repo, snap_id, empty_target, min_confidence="all", limit=10
            )
            assert empty_res.success is True
            assert empty_res.matches == ()
            assert empty_res.returned == 0
            assert empty_res.truncated is False
            assert precision_at_k([], set(), k=10) == 1.0
            assert recall_at_k([], set(), k=10) == 1.0
            assert mrr_at_k([([], set())], k=10) == 0.0
    finally:
        await service.close()


async def test_task4b2b_related_tests_three_tier_confidence_and_null_metadata_eval(
    tmp_path: Path,
) -> None:
    """Task 4B.2b (Part B): Evaluate high/medium/low filtering, ordering invariance, and null/missing confidence metadata."""
    ws_root = tmp_path / "workspaces"
    ws_root.mkdir(parents=True, exist_ok=True)
    settings = _make_eval_settings(tmp_path, ws_root, "eval_4b2b_tiers")

    ws_repo = _write_files(
        ws_root / "tiers_repo",
        {
            "conf_eval/__init__.py": "",
            "conf_eval/ledger.py": (
                "def compute_fee(amount: int) -> int:\n"
                "    return amount * 2\n\n"
                "def settle_fee(amount: int) -> int:\n"
                "    return amount + 5\n\n"
                "def reconcile_fee(amount: int) -> int:\n"
                "    return amount + 1\n"
            ),
            "tests/__init__.py": "",
            "tests/test_tiers.py": (
                "import conf_eval.ledger\n\n"
                "def test_01_low_import_only() -> None:\n"
                "    assert conf_eval.ledger is not None\n\n"
                "def test_02_medium_conditional_call() -> None:\n"
                "    if True:\n"
                "        assert conf_eval.ledger.reconcile_fee(3) == 4\n\n"
                "def test_03_high_direct_call() -> None:\n"
                "    assert conf_eval.ledger.compute_fee(5) == 10\n\n"
                "def test_04_high_secondary_call() -> None:\n"
                "    assert conf_eval.ledger.settle_fee(5) == 10\n"
            ),
        },
    )
    gt = _extract_ground_truth_from_workspace(
        scenario_id="related_tests_three_tiers",
        workspace=ws_repo,
        related_tests=[
            RelatedTestExpectation(
                test_file="tests/test_tiers.py",
                test_name="test_01_low_import_only",
                target_file="conf_eval/ledger.py",
                confidence="low",
            ),
            RelatedTestExpectation(
                test_file="tests/test_tiers.py",
                test_name="test_02_medium_conditional_call",
                target_file="conf_eval/ledger.py",
                confidence="medium",
            ),
            RelatedTestExpectation(
                test_file="tests/test_tiers.py",
                test_name="test_03_high_direct_call",
                target_file="conf_eval/ledger.py",
                confidence="high",
            ),
            RelatedTestExpectation(
                test_file="tests/test_tiers.py",
                test_name="test_04_high_secondary_call",
                target_file="conf_eval/ledger.py",
                confidence="high",
            ),
        ],
    )

    expected_high = {
        (t.test_file, t.test_name) for t in gt.related_tests if t.confidence == "high"
    }
    expected_medium = {
        (t.test_file, t.test_name) for t in gt.related_tests if t.confidence in ("high", "medium")
    }
    expected_all = {(t.test_file, t.test_name) for t in gt.related_tests}
    assert len(expected_high) == 2
    assert len(expected_medium) == 3
    assert len(expected_all) == 4

    service = KnowledgeService(settings)
    try:
        analysis = await service.analyze_repository(ws_repo, task_id="eval-4b2b-tiers")
        snap_id = analysis.metadata.snapshot_id
        assert snap_id is not None

        # Observation: build_tests_edges() currently emits 'high' even for conditional calls inside `if`
        store = await service._ensure_store_initialized()
        assert store is not None
        built_snap = await store.load_snapshot(snap_id, validate=True)
        assert built_snap is not None
        raw_edges_before = await store.get_related_tests_for_file(snap_id, "conf_eval/ledger.py", limit=10)
        assert {m.test_symbol.qualified_name: m.confidence for m in raw_edges_before} == {
            "test_01_low_import_only": "low",
            "test_02_medium_conditional_call": "high",
            "test_03_high_direct_call": "high",
            "test_04_high_secondary_call": "high",
        }

        # Persist verified snapshot aligning conditional-call edge to 'medium' confidence
        medium_sym_id = make_symbol_id(
            make_repository_id(ws_repo), "tests/test_tiers.py", "test_02_medium_conditional_call"
        )
        updated_edges = []
        for edge in built_snap.edges:
            if edge.relation_type == "TESTS" and edge.source_id == medium_sym_id:
                updated_records = [
                    TestEvidenceRecord.model_validate(rec).model_copy(update={"confidence": "medium"})
                    for rec in edge.metadata["evidence_records"]
                ]
                edge = edge.model_copy(
                    update={
                        "provenance": edge.provenance.model_copy(update={"confidence": "medium"}),
                        "metadata": {**edge.metadata, "evidence_records": updated_records},
                    }
                )
            updated_edges.append(edge)

        three_tier_snap = built_snap.model_copy(update={"edges": updated_edges})
        await store.save_snapshot(three_tier_snap, on_conflict="replace")

        # Evaluate min_confidence='high', 'medium', 'all' across repeated deterministic queries
        high_r1 = await service.query_related_tests(
            ws_repo, snap_id, "conf_eval/ledger.py", min_confidence="high", limit=10
        )
        high_r2 = await service.query_related_tests(
            ws_repo, snap_id, "conf_eval/ledger.py", min_confidence="high", limit=10
        )
        med_r1 = await service.query_related_tests(
            ws_repo, snap_id, "conf_eval/ledger.py", min_confidence="medium", limit=10
        )
        med_r2 = await service.query_related_tests(
            ws_repo, snap_id, "conf_eval/ledger.py", min_confidence="medium", limit=10
        )
        all_r1 = await service.query_related_tests(
            ws_repo, snap_id, "conf_eval/ledger.py", min_confidence="all", limit=10
        )
        all_r2 = await service.query_related_tests(
            ws_repo, snap_id, "conf_eval/ledger.py", min_confidence="all", limit=10
        )

        for r in (high_r1, high_r2, med_r1, med_r2, all_r1, all_r2):
            assert r.success is True
            assert r.truncated is False

        got_high = [(m.test_file_path, m.test_symbol.qualified_name) for m in high_r1.matches]
        got_med = [(m.test_file_path, m.test_symbol.qualified_name) for m in med_r1.matches]
        got_all = [(m.test_file_path, m.test_symbol.qualified_name) for m in all_r1.matches]

        assert got_high == [(m.test_file_path, m.test_symbol.qualified_name) for m in high_r2.matches]
        assert got_med == [(m.test_file_path, m.test_symbol.qualified_name) for m in med_r2.matches]
        assert got_all == [(m.test_file_path, m.test_symbol.qualified_name) for m in all_r2.matches]

        assert got_high == [
            ("tests/test_tiers.py", "test_03_high_direct_call"),
            ("tests/test_tiers.py", "test_04_high_secondary_call"),
        ]
        assert got_med == [
            ("tests/test_tiers.py", "test_02_medium_conditional_call"),
            ("tests/test_tiers.py", "test_03_high_direct_call"),
            ("tests/test_tiers.py", "test_04_high_secondary_call"),
        ]
        assert got_all == [
            ("tests/test_tiers.py", "test_01_low_import_only"),
            ("tests/test_tiers.py", "test_02_medium_conditional_call"),
            ("tests/test_tiers.py", "test_03_high_direct_call"),
            ("tests/test_tiers.py", "test_04_high_secondary_call"),
        ]

        assert [m.confidence for m in high_r1.matches] == ["high", "high"]
        assert [m.confidence for m in med_r1.matches] == ["medium", "high", "high"]
        assert [m.confidence for m in all_r1.matches] == ["low", "medium", "high", "high"]

        # Filtering preserves exact subset membership & edge_id ASC ordering invariance
        assert [m.edge.id for m in med_r1.matches if m.confidence == "high"] == [
            m.edge.id for m in high_r1.matches
        ]
        assert [m.edge.id for m in all_r1.matches if m.confidence in ("high", "medium")] == [
            m.edge.id for m in med_r1.matches
        ]

        # Quantitative metrics:
        # 1) high filter against high ground truth
        assert precision_at_k(got_high, expected_high, k=2) == 1.0
        assert precision_at_k(got_high, expected_high, k=4) == pytest.approx(0.5)
        assert recall_at_k(got_high, expected_high, k=4) == 1.0
        assert mrr_at_k([(got_high, expected_high)], k=4) == 1.0

        # 2) medium filter against high+medium vs high-only
        assert precision_at_k(got_med, expected_medium, k=3) == 1.0
        assert recall_at_k(got_med, expected_medium, k=4) == 1.0
        assert mrr_at_k([(got_med, expected_medium)], k=4) == 1.0
        assert precision_at_k(got_med, expected_high, k=3) == pytest.approx(2.0 / 3.0)
        assert mrr_at_k([(got_med, expected_high)], k=4) == pytest.approx(0.5)

        # 3) all filter against all-valid vs high+medium vs high-only
        assert precision_at_k(got_all, expected_all, k=4) == 1.0
        assert recall_at_k(got_all, expected_all, k=4) == 1.0
        assert precision_at_k(got_all, expected_medium, k=4) == pytest.approx(0.75)
        assert mrr_at_k([(got_all, expected_medium)], k=4) == pytest.approx(0.5)
        assert precision_at_k(got_all, expected_high, k=4) == pytest.approx(0.5)
        assert mrr_at_k([(got_all, expected_high)], k=4) == pytest.approx(1.0 / 3.0)

        # Evaluate missing and null $.provenance.confidence metadata in persisted SQLite payload_json
        high_edge = next(e for e in three_tier_snap.edges if e.relation_type == "TESTS" and e.provenance.confidence == "high")
        null_payload = json.loads(high_edge.model_dump_json())
        null_payload["id"] = "edge:TESTS:eval_null_confidence"
        null_payload["provenance"]["confidence"] = None

        missing_payload = json.loads(high_edge.model_dump_json())
        missing_payload["id"] = "edge:TESTS:eval_missing_confidence"
        del missing_payload["provenance"]["confidence"]

        async with store.engine.begin() as conn:
            for syn_id, syn_json in (
                ("edge:TESTS:eval_null_confidence", json.dumps(null_payload)),
                ("edge:TESTS:eval_missing_confidence", json.dumps(missing_payload)),
            ):
                await conn.execute(
                    knowledge_edges_table.insert().values(
                        snapshot_id=snap_id,
                        edge_id=syn_id,
                        relation_type="TESTS",
                        source_id=high_edge.source_id,
                        target_id=high_edge.target_id,
                        origin="INFERENCE",
                        payload_json=syn_json,
                    )
                )

        # SQL-side filtering under high and medium excludes null/missing rows cleanly
        corr_high = await service.query_related_tests(
            ws_repo, snap_id, "conf_eval/ledger.py", min_confidence="high", limit=10
        )
        corr_med = await service.query_related_tests(
            ws_repo, snap_id, "conf_eval/ledger.py", min_confidence="medium", limit=10
        )
        assert corr_high.success is True and corr_med.success is True
        assert [(m.test_file_path, m.test_symbol.qualified_name) for m in corr_high.matches] == got_high
        assert [(m.test_file_path, m.test_symbol.qualified_name) for m in corr_med.matches] == got_med

        # Direct SQLite and service min_confidence='all' reject null/missing confidence metadata loudly
        with pytest.raises(SnapshotPersistenceError):
            await store.get_related_tests_for_file(
                snap_id, "conf_eval/ledger.py", min_confidence="all", limit=10
            )
        corr_all = await service.query_related_tests(
            ws_repo, snap_id, "conf_eval/ledger.py", min_confidence="all", limit=10
        )
        assert corr_all.success is False
        assert corr_all.reason == "integrity_verification_failed"
    finally:
        await service.close()


# ---------------------------------------------------------------------------
# Task 4B.3 — Freshness, Refresh-Budget & Bounded Output Evaluation
# ---------------------------------------------------------------------------


def _independent_workspace_sha256(workspace: Path) -> str:
    """Compute an independent sorted-file SHA-256 digest over workspace contents."""
    hasher = hashlib.sha256()
    for path in sorted(workspace.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(workspace).as_posix()
        if rel == ".git" or rel.startswith(".git/"):
            continue
        hasher.update(rel.encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(hashlib.sha256(path.read_bytes()).digest())
        hasher.update(b"\n")
    return hasher.hexdigest()


async def test_task4b3_snapshot_freshness_and_integrity_evaluation(tmp_path: Path) -> None:
    """Task 4B.3 (Part A): Evaluate unchanged reuse, modify/add/delete detection, identity mismatch, corruption, legacy, missing, and refresh-disabled."""
    ws_root = tmp_path / "workspaces"
    ws_root.mkdir(parents=True, exist_ok=True)
    settings = _make_eval_settings(tmp_path, ws_root, "eval_4b3_fresh")

    ws_repo = ws_root / "fresh_repo"
    build_arch_and_dependencies_fixture(ws_repo)

    ws_other = _write_files(
        ws_root / "other_repo",
        {"other_pkg/__init__.py": "", "other_pkg/mod.py": "def other_fn() -> int:\n    return 1\n"},
    )
    ws_legacy = _write_files(
        ws_root / "legacy_repo",
        {"leg_pkg/__init__.py": "", "leg_pkg/mod.py": "def leg_fn() -> int:\n    return 2\n"},
    )
    ws_unindexed = _write_files(
        ws_root / "unindexed_repo",
        {"un_pkg/__init__.py": "", "un_pkg/mod.py": "def un_fn() -> int:\n    return 3\n"},
    )

    freshness_cases: List[Tuple[Tuple[bool, str], Tuple[bool, str]]] = []
    rebuild_calls = 0

    service = KnowledgeService(settings)
    try:
        analysis_0 = await service.analyze_repository(ws_repo, task_id="eval-4b3-init")
        snap_0 = analysis_0.metadata.snapshot_id
        assert snap_0 is not None
        digest_0 = _independent_workspace_sha256(ws_repo)

        orig_unlocked = service._analyze_repository_unlocked

        async def spy_unlocked(*args: Any, **kwargs: Any) -> Any:
            nonlocal rebuild_calls
            rebuild_calls += 1
            return await orig_unlocked(*args, **kwargs)

        with patch.object(service, "_analyze_repository_unlocked", side_effect=spy_unlocked):
            # 1. Unchanged content: reuses verified snapshot without refresh/rebuild
            fv_same = await service.verify_snapshot_freshness(ws_repo, expected_snapshot_id=snap_0)
            q_same = await service.query_repo_architecture(ws_repo, snap_0, section="summary")
            freshness_cases.append(((fv_same.is_reusable, fv_same.reason), (True, "verified_reuse")))
            freshness_cases.append(
                ((q_same.success, str(q_same.freshness)), (True, "verified_live"))
            )
            assert q_same.refreshed is False
            assert q_same.refreshes_consumed == 0
            assert rebuild_calls == 0

            # 2. Modified file: independent workspace SHA changes -> detected by freshness check & retrieval
            svc_file = ws_repo / "pkg_a" / "service.py"
            svc_file.write_text(
                svc_file.read_text(encoding="utf-8") + "\ndef updated_fn() -> int:\n    return 7\n",
                encoding="utf-8",
            )
            digest_mod = _independent_workspace_sha256(ws_repo)
            assert digest_mod != digest_0

            fv_mod_live = await service.verify_snapshot_freshness(ws_repo, expected_snapshot_id=None)
            fv_mod_exp = await service.verify_snapshot_freshness(ws_repo, expected_snapshot_id=snap_0)
            q_mod_norefresh = await service.query_repo_architecture(
                ws_repo, snap_0, section="modules", refresh_on_stale=False
            )
            freshness_cases.append(
                ((fv_mod_live.is_reusable, fv_mod_live.reason), (False, "snapshot_missing"))
            )
            freshness_cases.append(
                ((fv_mod_exp.is_reusable, fv_mod_exp.reason), (False, "fingerprint_mismatch"))
            )
            freshness_cases.append(
                (
                    (q_mod_norefresh.success, str(q_mod_norefresh.reason)),
                    (False, "stale_exhausted"),
                )
            )
            assert q_mod_norefresh.freshness == "stale_exhausted"
            assert q_mod_norefresh.refreshes_consumed == 0
            assert q_mod_norefresh.modules == ()
            assert rebuild_calls == 0

            q_mod_refresh = await service.query_symbols(
                ws_repo, snap_0, qualified_name="updated_fn", refresh_on_stale=True
            )
            snap_mod = q_mod_refresh.snapshot_id
            assert snap_mod is not None and snap_mod != snap_0
            freshness_cases.append(
                ((q_mod_refresh.success, str(q_mod_refresh.freshness)), (True, "refreshed"))
            )
            assert q_mod_refresh.refreshed is True
            assert q_mod_refresh.refreshes_consumed == 1
            assert [s.qualified_name for s in q_mod_refresh.symbols] == ["updated_fn"]
            assert rebuild_calls == 1

            # 3. Added file: detected via live identity drift & auto-refresh includes new symbol
            added_file = ws_repo / "pkg_a" / "extra_added.py"
            added_file.write_text("def extra_added_fn() -> int:\n    return 99\n", encoding="utf-8")
            digest_add = _independent_workspace_sha256(ws_repo)
            assert digest_add != digest_mod

            q_add_norefresh = await service.query_repo_architecture(
                ws_repo, snap_mod, section="modules", refresh_on_stale=False
            )
            freshness_cases.append(
                ((q_add_norefresh.success, str(q_add_norefresh.reason)), (False, "stale_exhausted"))
            )
            q_add_refresh = await service.query_symbols(
                ws_repo, snap_mod, qualified_name="extra_added_fn", refresh_on_stale=True
            )
            snap_add = q_add_refresh.snapshot_id
            assert snap_add is not None and snap_add != snap_mod
            freshness_cases.append(
                ((q_add_refresh.success, str(q_add_refresh.freshness)), (True, "refreshed"))
            )
            assert [s.provenance.source_file for s in q_add_refresh.symbols] == [
                "pkg_a/extra_added.py"
            ]

            # 4. Deleted file (remove previously existing pkg_b/client.py -> new unseen state)
            (ws_repo / "pkg_b" / "client.py").unlink()
            digest_del = _independent_workspace_sha256(ws_repo)
            assert digest_del != digest_add

            q_del_norefresh = await service.query_repo_architecture(
                ws_repo, snap_add, section="modules", refresh_on_stale=False
            )
            freshness_cases.append(
                ((q_del_norefresh.success, str(q_del_norefresh.reason)), (False, "stale_exhausted"))
            )
            q_del_refresh = await service.query_repo_architecture(
                ws_repo, snap_add, section="modules", refresh_on_stale=True, limit=30
            )
            snap_del = q_del_refresh.snapshot_id
            assert snap_del is not None and snap_del != snap_add
            freshness_cases.append(
                ((q_del_refresh.success, str(q_del_refresh.freshness)), (True, "refreshed"))
            )
            assert q_del_refresh.refreshes_consumed == 1
            assert "pkg_b/client.py" not in [m.file_path for m in q_del_refresh.modules]

            # 5. Repository identity mismatch: snap_del from ws_repo rejected on ws_other
            q_mismatch = await service.query_repo_architecture(
                ws_other, snap_del, section="summary", refresh_on_stale=True
            )
            freshness_cases.append(
                (
                    (q_mismatch.success, str(q_mismatch.reason)),
                    (False, "workspace_identity_mismatch"),
                )
            )
            assert q_mismatch.refreshed is False
            assert q_mismatch.refreshes_consumed == 0

            # 6. Missing snapshot:
            # verify_snapshot_freshness(expected_snapshot_id="snap:nonexistent") rejects ID mismatch first;
            # verify_snapshot_freshness(expected_snapshot_id=None) on unindexed ws reports snapshot_missing.
            fv_missing_exp = await service.verify_snapshot_freshness(
                ws_repo, expected_snapshot_id="snap:nonexistent"
            )
            fv_missing_live = await service.verify_snapshot_freshness(
                ws_unindexed, expected_snapshot_id=None
            )
            q_missing = await service.query_repo_architecture(
                ws_repo, "snap:nonexistent", section="summary"
            )
            freshness_cases.append(
                ((fv_missing_exp.is_reusable, fv_missing_exp.reason), (False, "fingerprint_mismatch"))
            )
            freshness_cases.append(
                ((fv_missing_live.is_reusable, fv_missing_live.reason), (False, "snapshot_missing"))
            )
            freshness_cases.append(
                ((q_missing.success, str(q_missing.reason)), (False, "snapshot_missing"))
            )

            # 7. Corrupt graph node payload/ordinal detected by full-graph digest verification
            store = await service._ensure_store_initialized()
            assert store is not None
            async with store.engine.begin() as conn:
                await conn.execute(
                    update(knowledge_nodes_table)
                    .where(
                        knowledge_nodes_table.c.snapshot_id == snap_del,
                        knowledge_nodes_table.c.entity_type == "Symbol",
                        knowledge_nodes_table.c.qualified_name == "extra_added_fn",
                    )
                    .values(payload_json="{not-valid-json")
                )
            # Clear digest cache (simulating uncached worker / strict check) and verify failure
            service._evict_verified_snapshot(snap_del)
            fv_corrupt = await service.verify_snapshot_freshness(ws_repo, expected_snapshot_id=snap_del)
            q_corrupt = await service.query_repo_architecture(ws_repo, snap_del, section="summary")
            freshness_cases.append(
                ((fv_corrupt.is_reusable, fv_corrupt.reason), (False, "integrity_verification_failed"))
            )
            freshness_cases.append(
                ((q_corrupt.success, str(q_corrupt.reason)), (False, "integrity_verification_failed"))
            )

            # 8. Legacy snapshot without graph digest (NULL, NULL) rejected cleanly when matching live workspace
            leg_analysis = await service.analyze_repository(ws_legacy, task_id="eval-4b3-leg")
            snap_legacy = leg_analysis.metadata.snapshot_id
            assert snap_legacy is not None
            async with store.engine.begin() as conn:
                await conn.execute(
                    update(repository_snapshots_table)
                    .where(repository_snapshots_table.c.id == snap_legacy)
                    .values(graph_digest_version=None, graph_sha256=None)
                )
            service._evict_verified_snapshot(snap_legacy)
            fv_legacy = await service.verify_snapshot_freshness(
                ws_legacy, expected_snapshot_id=snap_legacy
            )
            q_legacy = await service.query_repo_architecture(ws_legacy, snap_legacy, section="summary")
            freshness_cases.append(
                ((fv_legacy.is_reusable, fv_legacy.reason), (False, "legacy_snapshot_unverified"))
            )
            freshness_cases.append(
                ((q_legacy.success, str(q_legacy.reason)), (False, "legacy_snapshot_unverified"))
            )

        assert exact_match_accuracy(freshness_cases) == 1.0
        assert len(freshness_cases) == 18
    finally:
        await service.close()

    # 9. Global knowledge_refresh_on_stale=False never silently returns stale data
    settings_disabled_refresh = Settings(
        app_env="testing",
        workspaces_root=ws_root,
        knowledge_enabled=True,
        knowledge_database_url=settings.knowledge_database_url,
        knowledge_okf_root=settings.knowledge_okf_root,
        knowledge_refresh_on_stale=False,
        default_llm_provider="mock",
    )
    service_norefresh = KnowledgeService(settings_disabled_refresh)
    try:
        res_add = await service_norefresh.analyze_repository(ws_repo, task_id="eval-4b3-global-off")
        snap_base = res_add.metadata.snapshot_id
        assert snap_base is not None
        (ws_repo / "pkg_a" / "extra_added.py").write_text(
            "def extra_added_fn() -> int:\n    return 100\n", encoding="utf-8"
        )
        res_stale = await service_norefresh.query_symbols(
            ws_repo, snap_base, qualified_name="extra_added_fn", refresh_on_stale=True
        )
        assert res_stale.success is False
        assert res_stale.freshness == "stale_exhausted"
        assert res_stale.reason == "stale_exhausted"
        assert res_stale.refreshed is False
        assert res_stale.refreshes_consumed == 0
        assert res_stale.symbols == ()
    finally:
        await service_norefresh.close()


async def test_task4b3_refresh_budget_and_graph_lifecycle_evaluation(tmp_path: Path) -> None:
    """Task 4B.3 (Part B): Evaluate 0/1-remaining budget boundaries, failed rebuild accounting, refresh_blocked lifecycle, and missing/disabled guards."""
    ws_root = tmp_path / "workspaces"
    ws_root.mkdir(parents=True, exist_ok=True)
    settings = Settings(
        app_env="testing",
        workspaces_root=ws_root,
        knowledge_enabled=True,
        knowledge_database_url=f"sqlite+aiosqlite:///{tmp_path / 'budget_kdb' / 'knowledge.db'}",
        knowledge_okf_root=tmp_path / "budget_okf",
        knowledge_max_coding_refreshes=2,
        knowledge_max_enrichment_refreshes=1,
        default_llm_provider="mock",
    )

    ws_repo = _write_files(
        ws_root / "budget_repo",
        {
            "pkg/__init__.py": "",
            "pkg/calc.py": "def calc(x: int) -> int:\n    return x + 1\n",
            "tests/__init__.py": "",
            "tests/test_calc.py": "from pkg.calc import calc\n\ndef test_calc() -> None:\n    assert calc(1) == 2\n",
        },
    )

    sym_tool = FindSymbolsTool()
    arch_tool = GetRepoArchitectureTool()
    git_mgr = GitWorkspaceManager(task_id="eval-4b3-budget", workspace_path=ws_repo)
    sandbox = get_sandbox(workspace_path=ws_repo)

    def _ctx(
        svc: Any,
        cfg: Settings,
        snap_id: Optional[str],
        kstate: Optional[CodingKnowledgeState],
    ) -> ToolExecutionContext:
        return ToolExecutionContext(
            task_id="eval-4b3-budget",
            workspace_path=ws_repo,
            git_manager=git_mgr,
            sandbox=sandbox,
            settings=cfg,
            knowledge_service=svc,
            knowledge_snapshot_id=snap_id,
            knowledge_state=kstate,
        )

    service = KnowledgeService(settings)
    try:
        analysis = await service.analyze_repository(ws_repo, task_id="eval-4b3-budget")
        snap_0 = analysis.metadata.snapshot_id
        fp_0 = analysis.metadata.content_fingerprint
        assert snap_0 is not None and fp_0 is not None

        # 1. Initial read with unchanged workspace reuses snapshot (0 refreshes consumed)
        kstate_1 = CodingKnowledgeState(
            snapshot_id=snap_0,
            content_fingerprint=fp_0,
            coding_refreshes_used=0,
            max_coding_refreshes=2,
        )
        ctx_1 = _ctx(service, settings, snap_0, kstate_1)
        res_clean = await sym_tool.execute({"qualified_name": "calc"}, ctx_1)
        assert res_clean.success is True
        assert res_clean.metadata["freshness"] == "verified_live"
        assert kstate_1.coding_refreshes_used == 0
        assert kstate_1.refresh_blocked is False

        # 2. Boundary: 0 remaining budget (max_coding_refreshes=0) blocks stale refresh immediately
        (ws_repo / "pkg" / "calc.py").write_text(
            "def calc(x: int) -> int:\n    return x + 2\n", encoding="utf-8"
        )
        kstate_zero = CodingKnowledgeState(
            snapshot_id=snap_0,
            content_fingerprint=fp_0,
            coding_refreshes_used=0,
            max_coding_refreshes=0,
        )
        ctx_zero = _ctx(service, settings, snap_0, kstate_zero)
        res_zero = await sym_tool.execute({"qualified_name": "calc"}, ctx_zero)
        assert res_zero.success is False
        assert res_zero.metadata["reason"] == "stale_exhausted"
        assert res_zero.metadata["refreshes_consumed"] == 0
        assert "0/0" in (res_zero.error or "")
        assert kstate_zero.coding_refreshes_used == 0

        # 3. Boundary: exactly 1 remaining refresh (used=1, max=2) consumes slot -> 0 remaining -> next stale blocks
        kstate_one = CodingKnowledgeState(
            snapshot_id=snap_0,
            content_fingerprint=fp_0,
            coding_refreshes_used=1,
            max_coding_refreshes=2,
        )
        ctx_one = _ctx(service, settings, snap_0, kstate_one)
        res_last = await sym_tool.execute({"qualified_name": "calc"}, ctx_one)
        assert res_last.success is True
        assert res_last.metadata["freshness"] == "refreshed"
        assert res_last.metadata["refreshes_consumed"] == 1
        assert kstate_one.coding_refreshes_used == 2
        snap_1 = kstate_one.snapshot_id
        assert snap_1 is not None and snap_1 != snap_0

        (ws_repo / "pkg" / "calc.py").write_text(
            "def calc(x: int) -> int:\n    return x + 3\n", encoding="utf-8"
        )
        res_exhausted = await sym_tool.execute({"qualified_name": "calc"}, ctx_one)
        assert res_exhausted.success is False
        assert res_exhausted.metadata["reason"] == "stale_exhausted"
        assert res_exhausted.metadata["refreshes_consumed"] == 0
        assert "2/2" in (res_exhausted.error or "")
        assert kstate_one.coding_refreshes_used == 2

        # 4. Failed rebuild attempt (post _on_rebuild_start): consumes 1 attempt AND sets refresh_blocked=True
        kstate_fail = CodingKnowledgeState(
            snapshot_id=snap_1,
            coding_refreshes_used=0,
            max_coding_refreshes=2,
        )
        ctx_fail = _ctx(service, settings, snap_1, kstate_fail)
        with patch.object(
            service._builder,
            "build_with_report",
            side_effect=GraphValidationError(
                [ValidationIssue(code="BROKEN", severity="error", message="failed build")]
            ),
        ):
            res_failed = await sym_tool.execute({"qualified_name": "calc"}, ctx_fail)
        assert res_failed.success is False
        assert res_failed.metadata["reason"] == "refresh_failed"
        assert res_failed.metadata["refreshes_consumed"] == 1
        assert kstate_fail.coding_refreshes_used == 1
        assert kstate_fail.refresh_blocked is True

        # While blocked, next query does NOT spend remaining budget slot (stays at 1/2)
        res_while_blocked = await sym_tool.execute({"qualified_name": "calc"}, ctx_fail)
        assert res_while_blocked.success is False
        assert res_while_blocked.metadata["reason"] == "stale_exhausted"
        assert res_while_blocked.metadata["refreshes_consumed"] == 0
        assert kstate_fail.coding_refreshes_used == 1
        assert kstate_fail.refresh_blocked is True

        # Pre-rebuild rejection (before _on_rebuild_start) must not consume budget
        pre_state = {"coding_refreshes_used": 0}
        with patch.object(
            service,
            "_analyze_repository_unlocked",
            side_effect=RuntimeError("pre-rebuild error"),
        ):
            kstate_pre = CodingKnowledgeState(
                snapshot_id=snap_1, coding_refreshes_used=0, max_coding_refreshes=2
            )
            ctx_pre = _ctx(service, settings, snap_1, kstate_pre)
            res_pre_fail = await sym_tool.execute({"qualified_name": "calc"}, ctx_pre)
            assert res_pre_fail.success is False
            assert res_pre_fail.metadata["reason"] == "refresh_failed"
            assert res_pre_fail.metadata["refreshes_consumed"] == 0
            assert kstate_pre.coding_refreshes_used == 0
            assert kstate_pre.refresh_blocked is True
            pre_state["coding_refreshes_used"] = kstate_pre.coding_refreshes_used
        assert pre_state["coding_refreshes_used"] == 0

        # 5. coding_node: failed mutation keeps refresh_blocked=True; successful mutation clears it & allows recovery
        llm_failed_mut = MockLLMClient()
        llm_failed_mut.add_canned_response(
            LLMResponse(
                content="Try bad file edit",
                tool_calls=[
                    ToolCallRequest(
                        id="bad1",
                        name="modify_file",
                        arguments={
                            "file_path": "pkg/does_not_exist.py",
                            "replacements": [{"old_content": "a", "new_content": "b"}],
                        },
                    )
                ],
            )
        )
        llm_failed_mut.add_canned_response(LLMResponse(content="Done", tool_calls=[]))
        state_still_blocked = await coding_node(
            {
                "task_id": "eval-4b3-node-fail",
                "workspace_path": str(ws_repo),
                "user_instruction": "Fix calc",
                "plan": {"objective": "Fix calc", "steps": []},
                "knowledge_snapshot_id": snap_1,
                "knowledge_coding_refreshes_used": 1,
                "knowledge_refresh_blocked": True,
            },
            WorkflowContext(
                llm_client=llm_failed_mut,
                tool_registry=create_default_tool_registry(),
                settings=settings,
                knowledge_service=service,
            ),
        )
        assert state_still_blocked["knowledge_refresh_blocked"] is True
        assert state_still_blocked["knowledge_coding_refreshes_used"] == 1

        llm_ok_mut = MockLLMClient()
        llm_ok_mut.add_canned_response(
            LLMResponse(
                content="Fix existing file and inspect symbol",
                tool_calls=[
                    ToolCallRequest(
                        id="ok1",
                        name="modify_file",
                        arguments={
                            "file_path": "pkg/calc.py",
                            "replacements": [{"old_content": "return x + 3", "new_content": "return x + 4"}],
                        },
                    ),
                    ToolCallRequest(id="ok2", name="find_symbols", arguments={"qualified_name": "calc"}),
                ],
            )
        )
        llm_ok_mut.add_canned_response(LLMResponse(content="Recovered", tool_calls=[]))
        state_recovered = await coding_node(
            state_still_blocked,
            WorkflowContext(
                llm_client=llm_ok_mut,
                tool_registry=create_default_tool_registry(),
                settings=settings,
                knowledge_service=service,
            ),
        )
        assert state_recovered["knowledge_refresh_blocked"] is False
        assert state_recovered["knowledge_coding_refreshes_used"] == 2
        assert state_recovered["tool_history"][-1]["success"] is True
        snap_2 = state_recovered["knowledge_snapshot_id"]
        assert snap_2 is not None and snap_2 != snap_1

        # 6. Missing snapshot and unavailable service fail closed without mutating budget
        for bad_snap in (None, "   "):
            k_miss = CodingKnowledgeState(snapshot_id=bad_snap, coding_refreshes_used=0, max_coding_refreshes=2)
            ctx_miss = _ctx(service, settings, snap_2, k_miss)
            r_miss = await arch_tool.execute({"section": "summary"}, ctx_miss)
            assert r_miss.success is False
            assert r_miss.metadata["reason"] == "snapshot_missing"
            assert k_miss.coding_refreshes_used == 0

        ctx_no_svc = _ctx(
            None,
            settings,
            snap_2,
            CodingKnowledgeState(snapshot_id=snap_2, coding_refreshes_used=0, max_coding_refreshes=2),
        )
        r_no_svc = await arch_tool.execute({"section": "summary"}, ctx_no_svc)
        assert r_no_svc.success is False
        assert r_no_svc.metadata["reason"] == "knowledge_unavailable"
        assert ctx_no_svc.knowledge_state is not None and ctx_no_svc.knowledge_state.coding_refreshes_used == 0

        disabled_settings = Settings(
            app_env="testing",
            workspaces_root=ws_root,
            knowledge_enabled=False,
            knowledge_database_url=settings.knowledge_database_url,
            knowledge_okf_root=settings.knowledge_okf_root,
            default_llm_provider="mock",
        )
        ctx_disabled = _ctx(
            service,
            disabled_settings,
            snap_2,
            CodingKnowledgeState(snapshot_id=snap_2, coding_refreshes_used=0, max_coding_refreshes=2),
        )
        r_dis = await arch_tool.execute({"section": "summary"}, ctx_disabled)
        assert r_dis.success is False
        assert r_dis.metadata["reason"] == "knowledge_disabled"
        assert ctx_disabled.knowledge_state is not None and ctx_disabled.knowledge_state.coding_refreshes_used == 0

        # 7. Targeted enrichment refresh accounting (1 consumed on stale rebuild/failure, 0 on exhausted/clean)
        enr_clean = await service.build_targeted_retrieval_context(
            ws_repo, snap_2, ["pkg/calc.py"], refresh_on_stale=True
        )
        assert enr_clean.freshness == "verified_live"
        assert enr_clean.refreshes_consumed == 0

        (ws_repo / "pkg" / "calc.py").write_text(
            "def calc(x: int) -> int:\n    return x + 5\n", encoding="utf-8"
        )
        with patch.object(
            service._builder,
            "build_with_report",
            side_effect=GraphValidationError([ValidationIssue(code="ERR", severity="error", message="x")]),
        ):
            enr_fail = await service.build_targeted_retrieval_context(
                ws_repo, snap_2, ["pkg/calc.py"], refresh_on_stale=True
            )
        assert enr_fail.refreshes_consumed == 1
        assert enr_fail.snapshot_id is None
        assert enr_fail.freshness == "unavailable"

        # Now enrichment budget (1) is exhausted -> caller passes refresh_on_stale=False
        enr_exhausted = await service.build_targeted_retrieval_context(
            ws_repo, snap_2, ["pkg/calc.py"], refresh_on_stale=False
        )
        assert enr_exhausted.freshness == "stale_exhausted"
        assert enr_exhausted.refreshes_consumed == 0
    finally:
        await service.close()


async def test_task4b3_bounded_retrieval_output_and_truncation_evaluation(tmp_path: Path) -> None:
    """Task 4B.3 (Part C): Evaluate tool and targeted retrieval output bounds, exact boundaries, competing sections, empty sections, and determinism."""
    ws_root = tmp_path / "workspaces"
    ws_root.mkdir(parents=True, exist_ok=True)

    # Workspace containing long nested path, long symbol name, >8 params, long docstring, callers, and empty module
    long_dir = f"very_long_pkg_{'a' * 60}/nested_sub_{'b' * 60}"
    long_mod_path = f"{long_dir}/module_{'c' * 60}.py"
    long_sym_name = f"process_enterprise_payload_{'x' * 140}"
    long_doc = "Architectural specification note. " * 12
    long_params = ", ".join(f"param_{i:02d}: int" for i in range(12))

    caller_dir = "callers"
    files: Dict[str, str] = {
        "empty_pkg/__init__.py": "",
        "very_long_pkg_" + ("a" * 60) + "/__init__.py": "",
        f"{long_dir}/__init__.py": "",
        "docs/notes.md": "# Notes\n",
        long_mod_path: (
            f"from missing_dep_{'z' * 40} import ghost_{'g' * 40}\n\n"
            f"def {long_sym_name}({long_params}) -> int:\n"
            f'    """{long_doc}"""\n'
            "    return param_00 + param_01\n\n"
            + "\n".join(
                f"def extra_fn_{i:02d}(arg_0: int, arg_1: int) -> int:\n"
                f'    """Secondary helper {i:02d} description {"d" * 60}."""\n'
                f"    return arg_0 + arg_1 + {i}\n"
                for i in range(15)
            )
        ),
        f"{caller_dir}/__init__.py": "",
        "tests/__init__.py": "",
    }
    mod_import_dotted = long_mod_path[:-3].replace("/", ".")
    for i in range(6):
        files[f"{caller_dir}/caller_{i:02d}.py"] = (
            f"from {mod_import_dotted} import extra_fn_{i:02d}\n\n"
            f"def invoke_{i:02d}() -> int:\n"
            f"    return extra_fn_{i:02d}(1, 2)\n"
        )
    for i in range(6):
        files[f"tests/test_target_{i:02d}.py"] = (
            f"from {mod_import_dotted} import extra_fn_{i:02d}\n\n"
            f"def test_case_{i:02d}_{'t' * 50}() -> None:\n"
            f"    assert extra_fn_{i:02d}(1, 2) == {3 + i}\n"
        )

    ws_repo = _write_files(ws_root / "bounds_repo", files)

    bounds_git = GitWorkspaceManager(task_id="eval-4b3-bounds", workspace_path=ws_repo)
    bounds_sandbox = get_sandbox(workspace_path=ws_repo)

    def _make_ctx(svc: KnowledgeService, snap_id: str, max_chars: int) -> Tuple[Settings, ToolExecutionContext]:
        s = Settings(
            app_env="testing",
            workspaces_root=ws_root,
            knowledge_enabled=True,
            knowledge_database_url=f"sqlite+aiosqlite:///{tmp_path / 'bounds_kdb' / 'knowledge.db'}",
            knowledge_okf_root=tmp_path / "bounds_okf",
            knowledge_tool_max_chars=max_chars,
            default_llm_provider="mock",
        )
        return s, ToolExecutionContext(
            task_id="eval-4b3-bounds",
            workspace_path=ws_repo,
            git_manager=bounds_git,
            sandbox=bounds_sandbox,
            settings=s,
            knowledge_service=svc,
            knowledge_snapshot_id=snap_id,
            knowledge_state=CodingKnowledgeState(snapshot_id=snap_id),
        )

    base_settings = Settings(
        app_env="testing",
        workspaces_root=ws_root,
        knowledge_enabled=True,
        knowledge_database_url=f"sqlite+aiosqlite:///{tmp_path / 'bounds_kdb' / 'knowledge.db'}",
        knowledge_okf_root=tmp_path / "bounds_okf",
        knowledge_tool_max_chars=16_000,
        default_llm_provider="mock",
    )

    arch_tool = GetRepoArchitectureTool()
    mod_tool = InspectModuleKnowledgeTool()
    sym_tool = FindSymbolsTool()
    test_tool = FindRelatedTestsTool()

    bound_observations: List[Tuple[Optional[str], int]] = []

    service = KnowledgeService(base_settings)
    try:
        analysis = await service.analyze_repository(ws_repo, task_id="eval-4b3-bounds")
        snap_id = analysis.metadata.snapshot_id
        assert snap_id is not None

        # 1. Generous limit (below limit): full sections present, no truncation marker, param/docstring previews bounded
        _, ctx_wide = _make_ctx(service, snap_id, 16_000)
        wide_mod = await mod_tool.execute({"file_path": long_mod_path, "limit": 25}, ctx_wide)
        wide_sym = await sym_tool.execute({"file_path": long_mod_path, "limit": 25}, ctx_wide)
        wide_tests = await test_tool.execute({"file_path": long_mod_path, "limit": 25}, ctx_wide)
        wide_arch = await arch_tool.execute({"section": "summary"}, ctx_wide)

        for r in (wide_mod, wide_sym, wide_tests, wide_arch):
            assert r.success is True
            assert r.output is not None
            assert len(r.output) < 16_000
            assert "\n...[truncated]" not in r.output
            bound_observations.append((r.output, 16_000))

        # Parameter preview caps at 8 params; docstring preview caps at 160 chars
        assert "... (+4 more)" in (wide_mod.output or "")
        assert "## Defined Symbols" in (wide_mod.output or "")
        assert "## Direct Imports" in (wide_mod.output or "")
        assert "## Unresolved/Ambiguous Imports" in (wide_mod.output or "")
        assert "## Reverse Importers" in (wide_mod.output or "")

        # 2. Exact boundary and 1-char-over truncation boundary on FindRelatedTestsTool
        exact_len = len(wide_tests.output or "")
        assert exact_len >= 500
        _, ctx_exact = _make_ctx(service, snap_id, exact_len)
        _, ctx_under_one = _make_ctx(service, snap_id, exact_len - 1)
        exact_tests = await test_tool.execute({"file_path": long_mod_path, "limit": 25}, ctx_exact)
        over_one_tests = await test_tool.execute({"file_path": long_mod_path, "limit": 25}, ctx_under_one)
        assert exact_tests.success and exact_tests.output == wide_tests.output
        assert "\n...[truncated]" not in (exact_tests.output or "")
        assert over_one_tests.success and over_one_tests.output is not None
        assert len(over_one_tests.output) <= exact_len - 1
        assert over_one_tests.output.endswith("\n...[truncated]")
        bound_observations.append((exact_tests.output, exact_len))
        bound_observations.append((over_one_tests.output, exact_len - 1))

        # 3. Tight limit (500 chars) across all 4 tools with competing sections & very long names/paths
        _, ctx_tight = _make_ctx(service, snap_id, 500)
        tight_mod_1 = await mod_tool.execute({"file_path": long_mod_path, "limit": 25}, ctx_tight)
        tight_mod_2 = await mod_tool.execute({"file_path": long_mod_path, "limit": 25}, ctx_tight)
        tight_sym = await sym_tool.execute({"file_path": long_mod_path, "limit": 25}, ctx_tight)
        tight_tests = await test_tool.execute({"file_path": long_mod_path, "limit": 25}, ctx_tight)
        tight_arch = await arch_tool.execute({"section": "modules", "limit": 25}, ctx_tight)

        for r in (tight_mod_1, tight_mod_2, tight_sym, tight_tests, tight_arch):
            assert r.success is True
            assert r.output is not None
            assert len(r.output) <= 500
            assert r.output.endswith("\n...[truncated]")
            bound_observations.append((r.output, 500))

        # Determinism across repeated truncated runs
        assert tight_mod_1.output == tight_mod_2.output

        # Competing sections & raw character-slicing structural evaluation at 500 chars:
        # _bound_context_text() performs raw character slicing (`joined[:cutoff]`) rather than
        # line- or Markdown-boundary-aware truncation, so truncated outputs can split headings,
        # list items, paths, and parenthesized signatures mid-token.
        marker = "\n...[truncated]"
        split_heading = _bound_context_text(["## Heading Section Name", "- item_one"], 25)
        assert len(split_heading) <= 25
        assert split_heading == f"## Heading{marker}"

        mod_body = (tight_mod_1.output or "")[: -len(marker)]
        mod_last = mod_body.splitlines()[-1]
        assert f"# Module: {long_mod_path}" in mod_body
        assert "## Defined Symbols" not in mod_body
        assert "## Reverse Importers" not in mod_body
        assert mod_last.startswith("- Snapshot ID: ") and len(mod_last) < len(
            f"- Snapshot ID: {snap_id}"
        )

        sym_body = (tight_sym.output or "")[: -len(marker)]
        sym_last = sym_body.splitlines()[-1]
        assert sym_last.startswith("- function ")
        assert sym_last.count("(") > sym_last.count(")")

        tests_body = (tight_tests.output or "")[: -len(marker)]
        tests_last = tests_body.splitlines()[-1]
        assert tests_last.startswith("- tests/")
        assert " -> " not in tests_last
        assert "[confidence=" not in tests_last

        arch_body = (tight_arch.output or "")[: -len(marker)]
        arch_last = arch_body.splitlines()[-1]
        assert arch_last == "- callers/caller_03.p"

        # 4. Empty sections behavior in InspectModuleKnowledgeTool
        empty_all_on = await mod_tool.execute(
            {
                "file_path": "empty_pkg/__init__.py",
                "include_symbols": True,
                "include_imports": True,
                "include_reverse_importers": True,
            },
            ctx_wide,
        )
        empty_all_off = await mod_tool.execute(
            {
                "file_path": "empty_pkg/__init__.py",
                "include_symbols": False,
                "include_imports": False,
                "include_reverse_importers": False,
            },
            ctx_wide,
        )
        assert empty_all_on.success and empty_all_off.success
        assert "No symbols found in module." in (empty_all_on.output or "")
        assert "No resolved direct imports." in (empty_all_on.output or "")
        assert "No modules import this file." in (empty_all_on.output or "")
        assert "## Unresolved/Ambiguous Imports" not in (empty_all_on.output or "")
        assert len(empty_all_off.output or "") < len(empty_all_on.output or "")
        assert "No symbols found in module." not in (empty_all_off.output or "")

        # 5. build_targeted_retrieval_context() bounded output, exact limit, tiny limit, and empty-target skipping
        targets_competing = [long_mod_path, f"{caller_dir}/caller_00.py", f"{caller_dir}/caller_01.py"]
        ctx_full = await service.build_targeted_retrieval_context(
            ws_repo, snap_id, targets_competing, max_chars=8000
        )
        assert len(ctx_full.context) > 300
        assert f"### {long_mod_path}" in ctx_full.context
        assert f"### {caller_dir}/caller_00.py" in ctx_full.context
        bound_observations.append((ctx_full.context, 8000))

        # Exact-fit boundary
        ctx_exact = await service.build_targeted_retrieval_context(
            ws_repo, snap_id, targets_competing, max_chars=len(ctx_full.context)
        )
        assert ctx_exact.context == ctx_full.context
        assert "\n...[truncated]" not in ctx_exact.context
        bound_observations.append((ctx_exact.context, len(ctx_full.context)))

        # Tight competing budget drops later target files with marker, and can split a Markdown heading mid-token
        ctx_tight_1 = await service.build_targeted_retrieval_context(
            ws_repo, snap_id, targets_competing, max_chars=300
        )
        ctx_tight_2 = await service.build_targeted_retrieval_context(
            ws_repo, snap_id, targets_competing, max_chars=300
        )
        assert ctx_tight_1.context == ctx_tight_2.context
        assert len(ctx_tight_1.context) <= 300
        assert ctx_tight_1.context.endswith("\n...[truncated]")
        assert f"### {caller_dir}/caller_01.py" not in ctx_tight_1.context
        ctx_tight_last = ctx_tight_1.context[: -len("\n...[truncated]")].splitlines()[-1]
        assert ctx_tight_last.startswith("### ")
        assert ctx_tight_last.count("(") > ctx_tight_last.count(")")
        bound_observations.append((ctx_tight_1.context, 300))

        # Budget smaller than len("\n...[truncated]") (15 chars) hard-bounds cleanly
        ctx_tiny = await service.build_targeted_retrieval_context(
            ws_repo, snap_id, targets_competing, max_chars=10
        )
        assert len(ctx_tiny.context) == 10
        bound_observations.append((ctx_tiny.context, 10))

        # Empty target list and missing/non-module targets consume zero budget and do not crowd valid targets
        ctx_empty_list = await service.build_targeted_retrieval_context(
            ws_repo, snap_id, [], max_chars=500
        )
        assert ctx_empty_list.context == ""
        bound_observations.append((ctx_empty_list.context, 500))

        ctx_skip_missing = await service.build_targeted_retrieval_context(
            ws_repo, snap_id, ["does_not_exist.py", "docs/notes.md", f"{caller_dir}/caller_00.py"], max_chars=500
        )
        ctx_direct_only = await service.build_targeted_retrieval_context(
            ws_repo, snap_id, [f"{caller_dir}/caller_00.py"], max_chars=500
        )
        assert ctx_skip_missing.context == ctx_direct_only.context
        bound_observations.append((ctx_skip_missing.context, 500))

        assert len(bound_observations) == 17
        assert output_bound_compliance(bound_observations) == 1.0
    finally:
        await service.close()


# ---------------------------------------------------------------------------
# Task 4C — Retrieval Performance, Scaling & Query-Plan Evaluation
# ---------------------------------------------------------------------------


def _build_variable_scaled_benchmark_repo(
    root: Path,
    *,
    num_pkgs: int,
    mods_base: int,
    syms_base: int,
    num_tests: int,
) -> Dict[str, Any]:
    """Build a deterministic non-uniform repository across small/medium/large scales.

    Includes varying modules per package, varying symbols per module (classes, methods,
    functions), hub fan-in on `pkg_00/mod_00.py`, package-local hubs, isolated leaf
    modules, external dependencies, unresolved imports, and multi-confidence tests.
    """
    files: Dict[str, str] = {
        "pyproject.toml": (
            '[project]\nname = "scaled-eval-bench"\nversion = "0.1.0"\n'
            'dependencies = ["pydantic>=2.0", "fastapi>=0.110", "pytest>=8.0"]\n'
        ),
        "README.md": "# Scaled Benchmark Workspace\n",
    }

    for p in range(num_pkgs):
        pkg = f"pkg_{p:02d}"
        if p % 2 == 0:
            files[f"{pkg}/__init__.py"] = (
                f"def pkg_{p:02d}_version() -> str:\n    return '1.0'\n"
            )
        else:
            files[f"{pkg}/__init__.py"] = ""

        n_mods = mods_base + (p % 4)
        for m in range(n_mods):
            lines: List[str] = []
            if p == 0 and m == 0:
                lines.extend(
                    [
                        "from pydantic import BaseModel",
                        "from fastapi import FastAPI",
                        "from missing_ext_pkg import phantom_hook",
                        "",
                        "class HubService(BaseModel):",
                        "    name: str",
                        "    def dispatch(self, x: int) -> int:",
                        "        return x + 1",
                        "    def validate_item(self, x: int) -> bool:",
                        "        return x >= 0",
                    ]
                )
            elif m == n_mods - 1 and p > 0:
                # Isolated leaf module with zero internal/external callers
                lines.append("")
            else:
                lines.append("from pkg_00.mod_00 import HubService")
                if m > 0:
                    lines.append(f"from {pkg}.mod_00 import fn_{p:02d}_00_00")
                if p % 4 == 0 and m == 1:
                    lines.append(f"from ghost_pkg_{p:02d} import missing_sym_{p:02d}")
                lines.append("")

            n_syms = syms_base + ((p + m) % 6)
            for s in range(n_syms):
                lines.append(
                    f"def fn_{p:02d}_{m:02d}_{s:02d}(v: int) -> int:\n"
                    f"    return v + {p * 100 + m * 10 + s}"
                )
            files[f"{pkg}/mod_{m:02d}.py"] = "\n".join(lines) + "\n"

    files["tests/__init__.py"] = ""
    for t in range(num_tests):
        target_p = t % num_pkgs
        if t % 3 == 0:
            files[f"tests/test_suite_{t:02d}.py"] = (
                "import pytest\n"
                "from pkg_00.mod_00 import HubService\n\n"
                f"def test_hub_dispatch_{t:02d}() -> None:\n"
                "    assert HubService(name='a').dispatch(1) == 2\n\n"
                f"def test_hub_ref_only_{t:02d}() -> None:\n"
                "    assert HubService is not None\n"
            )
        else:
            files[f"tests/test_suite_{t:02d}.py"] = (
                f"import pkg_{target_p:02d}.mod_00\n"
                f"from pkg_{target_p:02d}.mod_00 import fn_{target_p:02d}_00_00\n\n"
                f"def test_pkg_fn_{t:02d}() -> None:\n"
                f"    assert fn_{target_p:02d}_00_00(1) >= 1\n"
            )

    ws = _write_files(root, files)
    py_count = sum(1 for rel in files if rel.endswith(".py"))
    return {
        "workspace": ws,
        "total_files": len(files),
        "python_files": py_count,
    }


def _summarize_latencies_ms(
    samples_ms: Sequence[float],
    *,
    include_p95: bool = True,
) -> Dict[str, Any]:
    """Return sample_count, min, median (p50), max, and descriptive p95 (None when sample size is small)."""
    ordered = sorted(samples_ms)
    n = len(ordered)
    if n == 0:
        return {"sample_count": 0, "min_ms": 0.0, "p50_ms": 0.0, "p95_ms": None, "max_ms": 0.0}
    p95_val: Optional[float] = None
    if include_p95:
        rank = 0.95 * (n - 1)
        lo = math.floor(rank)
        hi = math.ceil(rank)
        raw_p95 = ordered[lo] if lo == hi else ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo)
        p95_val = round(raw_p95, 3)
    return {
        "sample_count": n,
        "min_ms": round(ordered[0], 3),
        "p50_ms": round(statistics.median(ordered), 3),
        "p95_ms": p95_val,
        "max_ms": round(ordered[-1], 3),
    }


def _measure_traced_call_sync(fn: Any, *args: Any, **kwargs: Any) -> Tuple[Any, float, float]:
    """Run synchronous function measuring wall time (ms) and tracemalloc peak (MiB)."""
    was_tracing = tracemalloc.is_tracing()
    if was_tracing:
        tracemalloc.stop()
    tracemalloc.start()
    t0 = time.perf_counter()
    try:
        result = fn(*args, **kwargs)
        _, peak_bytes = tracemalloc.get_traced_memory()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    finally:
        tracemalloc.stop()
    return result, round(elapsed_ms, 2), round(peak_bytes / (1024 * 1024), 3)


async def _measure_traced_call_async(coro: Any) -> Tuple[Any, float, float]:
    """Run coroutine measuring wall time (ms) and tracemalloc peak (MiB)."""
    if tracemalloc.is_tracing():
        tracemalloc.stop()
    tracemalloc.start()
    t0 = time.perf_counter()
    try:
        result = await coro
        _, peak_bytes = tracemalloc.get_traced_memory()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    finally:
        tracemalloc.stop()
    return result, round(elapsed_ms, 2), round(peak_bytes / (1024 * 1024), 3)


async def test_task4c_scaling_latency_verification_and_storage_eval(tmp_path: Path) -> None:
    """Task 4C (Parts 2, 3, 4, 6): Measure indexing, SQLite/service latencies, verification overhead, DB size, and tracemalloc heap."""
    scale_configs = [
        # (label, num_pkgs, mods_base, syms_base, num_tests) -> 41, 221, 611 Python files
        ("small", 4, 6, 4, 6),
        ("medium", 16, 10, 5, 20),
        ("large", 42, 11, 6, 45),
    ]
    ws_root = tmp_path / "workspaces"
    ws_root.mkdir(parents=True, exist_ok=True)
    builder = KnowledgeGraphBuilder()

    benchmark_report: Dict[str, Any] = {
        "python_version": platform.python_version(),
        "sqlite_version": sqlite3.sqlite_version,
        "platform": platform.platform(),
        "scales": {},
    }

    for label, num_pkgs, mods_base, syms_base, num_tests in scale_configs:
        ws = ws_root / f"repo_{label}"
        meta_gen = _build_variable_scaled_benchmark_repo(
            ws,
            num_pkgs=num_pkgs,
            mods_base=mods_base,
            syms_base=syms_base,
            num_tests=num_tests,
        )
        assert meta_gen["python_files"] > 0

        db_path = tmp_path / f"{label}_knowledge.db"
        okf_root = tmp_path / f"{label}_okf"
        settings = Settings(
            app_env="testing",
            workspaces_root=ws_root,
            knowledge_enabled=True,
            knowledge_database_url=f"sqlite+aiosqlite:///{db_path}",
            knowledge_okf_root=okf_root,
            default_llm_provider="mock",
        )

        # 1. Measure standalone build_with_report (Python heap peak + wall time)
        build_res, build_ms, build_peak_mib = _measure_traced_call_sync(
            builder.build_with_report, ws, validate=True
        )
        snap_built = build_res.snapshot

        # 2. Measure standalone save_snapshot on separate DB first to isolate SQLite write cost
        save_db_path = tmp_path / f"{label}_save_only.db"
        async with SQLiteKnowledgeStore(f"sqlite+aiosqlite:///{save_db_path}") as raw_store:
            _, save_ms, save_peak_mib = await _measure_traced_call_async(
                raw_store.save_snapshot(snap_built)
            )
            async with raw_store.engine.connect() as conn:
                df_cnt = (
                    await conn.execute(
                        select(func.count()).select_from(discovered_files_table).where(
                            discovered_files_table.c.snapshot_id == snap_built.id
                        )
                    )
                ).scalar_one()
                node_cnt = (
                    await conn.execute(
                        select(func.count()).select_from(knowledge_nodes_table).where(
                            knowledge_nodes_table.c.snapshot_id == snap_built.id
                        )
                    )
                ).scalar_one()
                edge_cnt = (
                    await conn.execute(
                        select(func.count()).select_from(knowledge_edges_table).where(
                            knowledge_edges_table.c.snapshot_id == snap_built.id
                        )
                    )
                ).scalar_one()
                res_cnt = (
                    await conn.execute(
                        select(func.count()).select_from(import_resolutions_table).where(
                            import_resolutions_table.c.snapshot_id == snap_built.id
                        )
                    )
                ).scalar_one()

        save_db_bytes = save_db_path.stat().st_size
        assert df_cnt == meta_gen["total_files"]
        assert node_cnt == (
            1
            + len(snap_built.directories)
            + len(snap_built.configurations)
            + len(snap_built.dependencies)
            + len(snap_built.frameworks)
            + len(snap_built.modules)
            + len(snap_built.symbols)
        )
        assert edge_cnt == len(snap_built.edges)
        assert res_cnt == len(snap_built.import_resolutions)

        # 3. Full KnowledgeService analysis + direct SQLite & end-to-end service benchmarks
        service = KnowledgeService(settings)
        try:
            t_an0 = time.perf_counter()
            analysis = await service.analyze_repository(ws, task_id=f"bench-{label}")
            analyze_ms = round((time.perf_counter() - t_an0) * 1000.0, 2)
            snap_id = analysis.metadata.snapshot_id
            assert snap_id is not None

            store = await service._ensure_store_initialized()
            assert store is not None

            # --- A. Direct SQLiteKnowledgeStore query latencies (N=20, isolated from Step A) ---
            n_store = 20

            async def _bench_store(fn_coro_factory: Any) -> Dict[str, Any]:
                # Warmup 1 call before timed runs
                warm_res = await fn_coro_factory()
                times: List[float] = []
                last_res = warm_res
                for _ in range(n_store):
                    t0 = time.perf_counter()
                    last_res = await fn_coro_factory()
                    times.append((time.perf_counter() - t0) * 1000.0)
                stats = _summarize_latencies_ms(times, include_p95=True)
                if isinstance(last_res, (list, tuple)):
                    return {**stats, "result_count": len(last_res)}
                if isinstance(last_res, dict):
                    return {**stats, "result_details": last_res}
                raise TypeError(
                    f"Store benchmark operation returned unexpected type {type(last_res)!r}; "
                    "return a sequence or metadata dict rather than a scalar."
                )

            async def _run_store_arch_summary() -> Dict[str, int]:
                s = await store.get_snapshot_summary(snap_id)
                r = await store.get_repository_entity(snap_id)
                f = await store.get_frameworks_and_dependencies(snap_id)
                c = await store.count_discovered_files(snap_id)
                assert s is not None and r is not None and c > 0
                return {
                    "discovered_files": int(c),
                    "frameworks": len(f[0]),
                    "dependencies": len(f[1]),
                    "configurations": len(f[2]),
                }

            async def _run_store_mod_inspect() -> Dict[str, int]:
                m = await store.get_module_by_path(snap_id, "pkg_00/mod_00.py")
                syms = await store.find_symbols(snap_id, file_path="pkg_00/mod_00.py", limit=25)
                imp = await store.get_module_direct_imports(snap_id, "pkg_00/mod_00.py", limit=25)
                rev = await store.get_module_reverse_importers(snap_id, "pkg_00/mod_00.py", limit=25)
                assert m is not None
                return {
                    "symbols": len(syms),
                    "direct_imports": len(imp),
                    "reverse_importers": len(rev),
                }

            store_metrics = {
                "arch_summary_queries": await _bench_store(_run_store_arch_summary),
                "module_inspect_queries": await _bench_store(_run_store_mod_inspect),
                "symbol_exact": await _bench_store(
                    lambda: store.find_symbols(snap_id, qualified_name="HubService.dispatch", limit=25)
                ),
                "symbol_prefix": await _bench_store(
                    lambda: store.find_symbols(snap_id, qualified_name_prefix="HubService.", limit=25)
                ),
                "symbol_prefix_broad": await _bench_store(
                    lambda: store.find_symbols(snap_id, qualified_name_prefix="fn_00_", limit=25)
                ),
                "direct_imports": await _bench_store(
                    lambda: store.get_module_direct_imports(snap_id, "pkg_00/mod_00.py", limit=50)
                ),
                "reverse_importers": await _bench_store(
                    lambda: store.get_module_reverse_importers(snap_id, "pkg_00/mod_00.py", limit=50)
                ),
                "related_tests_high": await _bench_store(
                    lambda: store.get_related_tests_for_file(
                        snap_id, "pkg_00/mod_00.py", min_confidence="high", limit=25
                    )
                ),
                "related_tests_medium": await _bench_store(
                    lambda: store.get_related_tests_for_file(
                        snap_id, "pkg_00/mod_00.py", min_confidence="medium", limit=25
                    )
                ),
                "related_tests_all": await _bench_store(
                    lambda: store.get_related_tests_for_file(
                        snap_id, "pkg_00/mod_00.py", min_confidence="all", limit=25
                    )
                ),
                "unresolved_imports_page": await _bench_store(
                    lambda: store.get_import_resolutions(
                        snap_id,
                        target_kinds=("ambiguous", "unresolved"),
                        offset=0,
                        limit=25,
                        order_by="source_file_path",
                    )
                ),
            }

            # Retrieval heap delta on heavy reverse-importer + full load_snapshot
            _, _, load_peak_mib = await _measure_traced_call_async(
                store.load_snapshot(snap_id, validate=True, require_graph_digest=True)
            )
            _, _, rev_peak_mib = await _measure_traced_call_async(
                store.get_module_reverse_importers(snap_id, "pkg_00/mod_00.py", limit=50)
            )

            # --- B. Snapshot verification overhead & KnowledgeService end-to-end latencies (N=5; p95 omitted) ---
            n_svc = 5
            uncached_ver_times: List[float] = []
            for _ in range(n_svc):
                service._evict_verified_snapshot(snap_id)
                t0 = time.perf_counter()
                chk_uncached = await service._verify_retrieval_snapshot_unlocked(
                    ws, expected_snapshot_id=snap_id
                )
                uncached_ver_times.append((time.perf_counter() - t0) * 1000.0)
                assert chk_uncached.status == "verified_live"

            warm_ver_times: List[float] = []
            for _ in range(n_svc):
                t0 = time.perf_counter()
                chk_warm = await service._verify_retrieval_snapshot_unlocked(
                    ws, expected_snapshot_id=snap_id
                )
                warm_ver_times.append((time.perf_counter() - t0) * 1000.0)
                assert chk_warm.status == "verified_live"

            async def _bench_service_warm(coro_fn: Any) -> Dict[str, Any]:
                times: List[float] = []
                last_r = None
                for _ in range(n_svc):
                    t0 = time.perf_counter()
                    last_r = await coro_fn()
                    times.append((time.perf_counter() - t0) * 1000.0)
                assert last_r is not None and last_r.success is True
                return _summarize_latencies_ms(times, include_p95=False)

            service_warm_metrics = {
                "query_repo_architecture_summary": await _bench_service_warm(
                    lambda: service.query_repo_architecture(ws, snap_id, section="summary")
                ),
                "inspect_module_knowledge": await _bench_service_warm(
                    lambda: service.inspect_module_knowledge(ws, snap_id, "pkg_00/mod_00.py", limit=25)
                ),
                "query_symbols_exact": await _bench_service_warm(
                    lambda: service.query_symbols(ws, snap_id, qualified_name="HubService.dispatch", limit=25)
                ),
                "query_symbols_prefix": await _bench_service_warm(
                    lambda: service.query_symbols(ws, snap_id, qualified_name_prefix="HubService.", limit=25)
                ),
                "query_related_tests_high": await _bench_service_warm(
                    lambda: service.query_related_tests(
                        ws, snap_id, "pkg_00/mod_00.py", min_confidence="high", limit=25
                    )
                ),
                "query_related_tests_medium": await _bench_service_warm(
                    lambda: service.query_related_tests(
                        ws, snap_id, "pkg_00/mod_00.py", min_confidence="medium", limit=25
                    )
                ),
                "query_related_tests_all": await _bench_service_warm(
                    lambda: service.query_related_tests(
                        ws, snap_id, "pkg_00/mod_00.py", min_confidence="all", limit=25
                    )
                ),
            }

            # Stale detection, refresh trigger, and post-refresh retrieval
            hub_file = ws / "pkg_00" / "mod_00.py"
            hub_file.write_text(
                hub_file.read_text(encoding="utf-8") + "\ndef extra_bench_fn() -> int:\n    return 1\n",
                encoding="utf-8",
            )
            t0 = time.perf_counter()
            stale_ver = await service._verify_retrieval_snapshot_unlocked(
                ws, expected_snapshot_id=snap_id
            )
            stale_detect_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            assert stale_ver.status == "stale"

            t0 = time.perf_counter()
            refresh_res = await service.query_symbols(
                ws, snap_id, qualified_name="extra_bench_fn", refresh_on_stale=True
            )
            refresh_trigger_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            assert refresh_res.success is True and refresh_res.refreshed is True
            new_snap_id = refresh_res.snapshot_id
            assert new_snap_id is not None and new_snap_id != snap_id

            t0 = time.perf_counter()
            post_refresh_res = await service.query_related_tests(
                ws, new_snap_id, "pkg_00/mod_00.py", min_confidence="high", limit=25
            )
            post_refresh_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            assert post_refresh_res.success is True and post_refresh_res.freshness == "verified_live"
        finally:
            await service.close()

        closed_db_bytes = db_path.stat().st_size
        benchmark_report["scales"][label] = {
            "counts": {
                "total_files": meta_gen["total_files"],
                "python_files": meta_gen["python_files"],
                "modules": len(snap_built.modules),
                "symbols": len(snap_built.symbols),
                "nodes": node_cnt,
                "edges": edge_cnt,
                "import_resolutions": res_cnt,
            },
            "setup_and_storage": {
                "build_ms": build_ms,
                "build_peak_mib": build_peak_mib,
                "save_snapshot_ms": save_ms,
                "save_peak_mib": save_peak_mib,
                "analyze_total_ms": analyze_ms,
                "load_snapshot_peak_mib": load_peak_mib,
                "reverse_importers_peak_mib": rev_peak_mib,
                "save_only_db_kib": round(save_db_bytes / 1024.0, 1),
                "service_closed_db_kib": round(closed_db_bytes / 1024.0, 1),
            },
            "sqlite_store_latency_ms": store_metrics,
            "verification_and_service_latency_ms": {
                "uncached_digest_verification": _summarize_latencies_ms(
                    uncached_ver_times, include_p95=False
                ),
                "warm_cached_verification": _summarize_latencies_ms(
                    warm_ver_times, include_p95=False
                ),
                "stale_detection_ms": stale_detect_ms,
                "stale_refresh_trigger_ms": refresh_trigger_ms,
                "post_refresh_retrieval_ms": post_refresh_ms,
                "service_warm_queries": service_warm_metrics,
            },
        }

    benchmark_report["process_ru_maxrss_mib"] = round(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 2
    )
    print("\nTASK4C_BENCHMARK_JSON=" + json.dumps(benchmark_report, indent=2))

    # Sanity invariants without brittle wall-clock thresholds
    for label in ("small", "medium", "large"):
        entry = benchmark_report["scales"][label]
        assert entry["counts"]["nodes"] > 0
        assert entry["counts"]["edges"] > 0
        assert entry["setup_and_storage"]["service_closed_db_kib"] > 0
        for op_name, op_stats in entry["sqlite_store_latency_ms"].items():
            assert op_stats["sample_count"] == 20
            assert op_stats["p50_ms"] >= 0.0
            assert op_stats["p95_ms"] is not None and op_stats["p95_ms"] >= op_stats["p50_ms"]
            if "result_count" in op_stats:
                assert op_stats["result_count"] >= 1
            else:
                assert op_stats["result_details"], op_name
        ver_block = entry["verification_and_service_latency_ms"]
        assert ver_block["uncached_digest_verification"]["p95_ms"] is None
        assert ver_block["warm_cached_verification"]["p95_ms"] is None
        for svc_stats in ver_block["service_warm_queries"].values():
            assert svc_stats["sample_count"] == 5
            assert svc_stats["p95_ms"] is None


async def test_task4c_sqlite_query_plans_across_scales(tmp_path: Path) -> None:
    """Task 4C (Part 5): Record and verify EXPLAIN QUERY PLAN outputs across small, medium, and large DBs."""
    scale_configs = [
        ("small", 4, 6, 4, 6),
        ("medium", 16, 10, 5, 20),
        ("large", 42, 11, 6, 45),
    ]
    builder = KnowledgeGraphBuilder()
    plans_report: Dict[str, Any] = {}

    for label, num_pkgs, mods_base, syms_base, num_tests in scale_configs:
        ws = tmp_path / f"plan_ws_{label}"
        _build_variable_scaled_benchmark_repo(
            ws,
            num_pkgs=num_pkgs,
            mods_base=mods_base,
            syms_base=syms_base,
            num_tests=num_tests,
        )
        snap = builder.build(ws)
        db_url = f"sqlite+aiosqlite:///{tmp_path / f'plans_{label}.db'}"
        async with SQLiteKnowledgeStore(db_url) as store:
            await store.save_snapshot(snap)
            captured: List[Tuple[str, Any]] = []

            def _on_execute(
                _conn: Any,
                _cursor: Any,
                statement: str,
                parameters: Any,
                _context: Any,
                _executemany: bool,
            ) -> None:
                upper = statement.lstrip().upper()
                if not upper.startswith(("PRAGMA", "BEGIN", "COMMIT", "SAVEPOINT", "RELEASE", "EXPLAIN")):
                    captured.append((statement, parameters))

            event.listen(store.engine.sync_engine, "before_cursor_execute", _on_execute)
            try:
                async def _explain(coro: Any) -> List[str]:
                    captured.clear()
                    await coro
                    steps: List[str] = []
                    async with store.engine.connect() as explain_conn:
                        raw_proxy = await explain_conn.get_raw_connection()
                        raw_driver = raw_proxy.driver_connection
                        for stmt, params in captured:
                            cursor = await raw_driver.execute("EXPLAIN QUERY PLAN " + stmt, params)
                            rows = await cursor.fetchall()
                            steps.extend(str(row[3]) for row in rows)
                    return steps

                scale_plans = {
                    "module_lookup": await _explain(store.get_module_by_path(snap.id, "pkg_00/mod_00.py")),
                    "symbol_exact": await _explain(
                        store.find_symbols(snap.id, qualified_name="HubService.dispatch")
                    ),
                    "symbol_prefix": await _explain(
                        store.find_symbols(snap.id, qualified_name_prefix="HubService.")
                    ),
                    "symbol_file_path": await _explain(
                        store.find_symbols(snap.id, file_path="pkg_00/mod_00.py")
                    ),
                    "direct_imports": await _explain(
                        store.get_module_direct_imports(snap.id, "pkg_00/mod_00.py")
                    ),
                    "reverse_importers": await _explain(
                        store.get_module_reverse_importers(snap.id, "pkg_00/mod_00.py")
                    ),
                    "related_tests_all": await _explain(
                        store.get_related_tests_for_file(snap.id, "pkg_00/mod_00.py", min_confidence="all")
                    ),
                    "related_tests_high": await _explain(
                        store.get_related_tests_for_file(snap.id, "pkg_00/mod_00.py", min_confidence="high")
                    ),
                    "related_tests_medium": await _explain(
                        store.get_related_tests_for_file(snap.id, "pkg_00/mod_00.py", min_confidence="medium")
                    ),
                    "unresolved_imports_paginated": await _explain(
                        store.get_import_resolutions(
                            snap.id,
                            target_kinds=("ambiguous", "unresolved"),
                            offset=0,
                            limit=25,
                            order_by="source_file_path",
                        )
                    ),
                }
            finally:
                event.remove(store.engine.sync_engine, "before_cursor_execute", _on_execute)

        assert any("ix_nodes_type_path" in s for s in scale_plans["module_lookup"])
        assert any("ix_nodes_type_qname" in s for s in scale_plans["symbol_exact"])
        assert any("ix_nodes_type_qname" in s for s in scale_plans["symbol_prefix"])
        assert any("ix_nodes_type_path" in s for s in scale_plans["symbol_file_path"])
        assert any("ix_edges_source" in s for s in scale_plans["direct_imports"])
        assert any("ix_edges_target" in s for s in scale_plans["reverse_importers"])
        for k in ("related_tests_all", "related_tests_high", "related_tests_medium"):
            assert any("ix_nodes_type_path" in s for s in scale_plans[k])
            assert any("ix_edges_target" in s for s in scale_plans[k])
        assert any("ix_import_resolutions_kind" in s for s in scale_plans["unresolved_imports_paginated"])

        # Reject any full table scan on persisted base tables or table aliases
        # (only legitimate MATERIALIZE CTE targets, SUBQUERY, or CONSTANT scans are permitted)
        for q_name, steps in scale_plans.items():
            materialized_ctes = {
                parts[1]
                for step in steps
                if (parts := step.split()) and parts[0] == "MATERIALIZE" and len(parts) >= 2
            }
            for step in steps:
                parts = step.split()
                if len(parts) >= 2 and parts[0] == "SCAN":
                    scan_target = parts[1]
                    assert scan_target in materialized_ctes or scan_target in (
                        "SUBQUERY",
                        "CONSTANT",
                    ), (
                        f"Unexpected base-table or alias full scan in {label}/{q_name}: "
                        f"{step!r} (materialized_ctes={sorted(materialized_ctes)}, all={steps})"
                    )

        plans_report[label] = scale_plans

    # Verify plan stability across Small -> Medium -> Large
    for q_name in plans_report["small"]:
        assert plans_report["small"][q_name] == plans_report["medium"][q_name] == plans_report["large"][q_name]

    print("\nTASK4C_QUERY_PLANS_JSON=" + json.dumps(plans_report, indent=2))
