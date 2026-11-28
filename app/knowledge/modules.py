"""ModuleEntity, SymbolEntity, ImportObservation, and CONTAINS/DEFINES builders (M2B.2c)."""

from __future__ import annotations

import ast
from collections import defaultdict
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Dict, Iterable, List, Literal, Optional, Set, Tuple, Union

from app.knowledge.fingerprints import SnapshotConsistencyError
from app.knowledge.ids import (
    make_edge_id,
    make_import_observation_id,
    make_module_id,
    make_symbol_id,
)
from app.knowledge.schema import (
    DirectoryEntity,
    FactProvenance,
    ImportBinding,
    ImportObservation,
    KnowledgeEdge,
    ModuleEntity,
    RepositoryEntity,
    SymbolEntity,
)
from app.repository_scanner.models import (
    ClassInfo,
    DiscoveredFile,
    FunctionInfo,
    ImportInfo,
    PythonModuleInfo,
)

SymbolRole = Literal["test_case", "test_fixture"]
_UNITTEST_BASE_NAMES = frozenset({"TestCase", "IsolatedAsyncioTestCase"})


@dataclass(frozen=True)
class _TestEvidenceContext:
    """Resolved test-import evidence extracted from a module's ImportObservations."""

    pytest_module_aliases: Set[str]
    pytest_fixture_aliases: Set[str]
    unittest_module_aliases: Set[str]
    unittest_case_aliases: Set[str]
    has_pytest_import: bool


def _derive_module_extraction_method(parse_error: Optional[str]) -> str:
    """Select FactProvenance.extraction_method for ModuleEntity."""
    if parse_error is None or parse_error.startswith("SyntaxError:"):
        return "ast_parser"
    return "file_discovery"


def _decorator_target_name(decorator_expr: str) -> Optional[str]:
    """Extract the uncalled target name from a decorator expression string."""
    try:
        node = ast.parse(decorator_expr, mode="eval").body
    except SyntaxError:
        return None
    if isinstance(node, ast.Call):
        node = node.func
    try:
        return ast.unparse(node)
    except Exception:
        return None


def _base_target_name(base_expr: str) -> str:
    """Extract normalized class base expression without trailing subscripts if any."""
    try:
        node = ast.parse(base_expr, mode="eval").body
    except SyntaxError:
        return base_expr.strip()
    if isinstance(node, ast.Subscript):
        node = node.value
    try:
        return ast.unparse(node)
    except Exception:
        return base_expr.strip()


def _extract_test_evidence(observations: Iterable[ImportObservation]) -> _TestEvidenceContext:
    """Collect deterministic pytest/unittest import evidence from ImportObservations."""
    pytest_module_aliases: Set[str] = set()
    pytest_fixture_aliases: Set[str] = set()
    unittest_module_aliases: Set[str] = set()
    unittest_case_aliases: Set[str] = set()
    has_pytest_import = False

    for obs in observations:
        if obs.level > 0:
            continue

        if not obs.is_from_import:
            for b in obs.bindings:
                name = b.imported_name
                if name == "pytest" or name.startswith("pytest."):
                    has_pytest_import = True
                if name == "pytest":
                    pytest_module_aliases.add(b.local_alias or "pytest")
                elif name == "unittest":
                    unittest_module_aliases.add(b.local_alias or "unittest")
                elif name == "unittest.case":
                    if b.local_alias:
                        unittest_module_aliases.add(b.local_alias)
                    else:
                        unittest_module_aliases.add("unittest.case")
                # unittest.mock is explicitly NOT treated as unittest test-runner evidence.
        else:
            mod = obs.module
            if mod == "pytest" or mod.startswith("pytest."):
                has_pytest_import = True
            if mod == "pytest":
                for b in obs.bindings:
                    if b.imported_name == "fixture":
                        pytest_fixture_aliases.add(b.local_alias or "fixture")
            elif mod == "unittest":
                for b in obs.bindings:
                    if b.imported_name in _UNITTEST_BASE_NAMES:
                        unittest_case_aliases.add(b.local_alias or b.imported_name)
                    elif b.imported_name == "case":
                        unittest_module_aliases.add(b.local_alias or "case")
                    # `from unittest import mock` is explicitly ignored.
            elif mod == "unittest.case":
                for b in obs.bindings:
                    if b.imported_name in _UNITTEST_BASE_NAMES:
                        unittest_case_aliases.add(b.local_alias or b.imported_name)

    return _TestEvidenceContext(
        pytest_module_aliases=pytest_module_aliases,
        pytest_fixture_aliases=pytest_fixture_aliases,
        unittest_module_aliases=unittest_module_aliases,
        unittest_case_aliases=unittest_case_aliases,
        has_pytest_import=has_pytest_import,
    )


def _is_pytest_fixture(decorators: Iterable[str], evidence: _TestEvidenceContext) -> bool:
    """Return True if any decorator resolves via ImportObservations to pytest.fixture."""
    for dec in decorators:
        target = _decorator_target_name(dec)
        if not target:
            continue
        if target in evidence.pytest_fixture_aliases:
            return True
        for alias in evidence.pytest_module_aliases:
            if target == f"{alias}.fixture":
                return True
    return False


def _is_verified_unittest_class(cls_info: ClassInfo, evidence: _TestEvidenceContext) -> bool:
    """Return True if a module-level ClassInfo inherits from a verified unittest TestCase base."""
    for base in cls_info.bases:
        target = _base_target_name(base)
        if target in evidence.unittest_case_aliases:
            return True
        for mod_alias in evidence.unittest_module_aliases:
            if target in (f"{mod_alias}.TestCase", f"{mod_alias}.IsolatedAsyncioTestCase"):
                return True
    return False


def _is_pytest_test_class(cls_info: ClassInfo) -> bool:
    """Return True if a module-level ClassInfo follows pytest Test* collection rules."""
    if not cls_info.name.startswith("Test"):
        return False
    return not any(m.name in ("__init__", "__new__") for m in cls_info.methods)


def _build_import_observations(
    module_id: str,
    file_path: str,
    imports: Iterable[ImportInfo],
    commit_sha: Optional[str],
    scanner_version: str,
) -> List[ImportObservation]:
    """Build lossless ImportObservation records in source order."""
    per_line_counts: Dict[int, int] = defaultdict(int)
    observations: List[ImportObservation] = []

    for imp in imports:
        ordinal = per_line_counts[imp.line_number]
        per_line_counts[imp.line_number] = ordinal + 1
        obs_id = make_import_observation_id(module_id, imp.line_number, ordinal)

        bindings = [
            ImportBinding(
                binding_ordinal=b.binding_ordinal,
                imported_name=b.imported_name,
                local_alias=b.local_alias,
            )
            for b in imp.bindings
        ]
        observations.append(
            ImportObservation(
                id=obs_id,
                module=imp.module,
                bindings=bindings,
                is_from_import=imp.is_from_import,
                level=imp.level,
                line_number=imp.line_number,
                provenance=FactProvenance(
                    source_file=file_path,
                    start_line=imp.line_number,
                    end_line=imp.line_number,
                    extraction_method="ast_parser",
                    commit_sha=commit_sha,
                    scanner_version=scanner_version,
                ),
            )
        )

    return observations


def _ordered_declarations(
    functions: Iterable[FunctionInfo],
    classes: Iterable[ClassInfo],
) -> List[Tuple[int, int, str, Union[FunctionInfo, ClassInfo]]]:
    """Reconstruct source declaration order across separate function/class scanner lists."""
    items: List[Tuple[int, int, str, Union[FunctionInfo, ClassInfo]]] = []
    for cls in classes:
        items.append((cls.start_line, 0, cls.qualified_name, cls))
    for fn in functions:
        items.append((fn.start_line, 1, fn.qualified_name, fn))
    items.sort(key=lambda entry: (entry[0], entry[1], entry[2]))
    return items


def _flatten_module_symbols(
    repo_id: str,
    module_id: str,
    file_path: str,
    is_test_file: bool,
    mod_info: PythonModuleInfo,
    evidence: _TestEvidenceContext,
    commit_sha: Optional[str],
    scanner_version: str,
) -> Tuple[List[SymbolEntity], bool, bool]:
    """Flatten symbols in source order, classify roles, and return (symbols, has_pytest, has_unittest)."""
    occ_counts: Dict[str, int] = defaultdict(int)
    symbols: List[SymbolEntity] = []
    has_pytest_role = False
    has_verified_unittest_class = False

    def next_symbol_id(qualified_name: str) -> str:
        occ_counts[qualified_name] += 1
        return make_symbol_id(
            repo_id=repo_id,
            file_path=file_path,
            qualified_name=qualified_name,
            occurrence_index=occ_counts[qualified_name],
        )

    def build_roles(
        *,
        is_test_case: bool,
        decorators: List[str],
    ) -> List[SymbolRole]:
        nonlocal has_pytest_role
        if not is_test_file:
            return []
        roles: List[SymbolRole] = []
        if is_test_case:
            roles.append("test_case")
        if _is_pytest_fixture(decorators, evidence):
            roles.append("test_fixture")
            has_pytest_role = True
        return roles

    def visit_function(
        fn: FunctionInfo,
        *,
        kind: Literal["function", "method", "nested_function"],
        parent_symbol_id: Optional[str],
        class_test_style: Optional[Literal["pytest", "unittest"]],
    ) -> None:
        nonlocal has_pytest_role
        is_pytest_case = is_test_file and (
            (kind == "function" and fn.name.startswith("test_"))
            or (kind == "method" and class_test_style == "pytest" and fn.name.startswith("test_"))
        )
        is_unittest_case = is_test_file and (
            kind == "method" and class_test_style == "unittest" and fn.name.startswith("test_")
        )
        if is_pytest_case:
            has_pytest_role = True

        sym_id = next_symbol_id(fn.qualified_name)
        roles = build_roles(
            is_test_case=(is_pytest_case or is_unittest_case),
            decorators=fn.decorators,
        )
        symbols.append(
            SymbolEntity(
                id=sym_id,
                repo_id=repo_id,
                module_id=module_id,
                kind=kind,
                name=fn.name,
                qualified_name=fn.qualified_name,
                start_line=fn.start_line,
                end_line=fn.end_line,
                parent_symbol_id=parent_symbol_id,
                signature=fn.signature,
                parameters=list(fn.parameters),
                return_annotation=fn.return_annotation,
                is_async=fn.is_async,
                bases=[],
                decorators=list(fn.decorators),
                docstring=fn.docstring,
                roles=roles,
                provenance=FactProvenance(
                    source_file=file_path,
                    start_line=fn.start_line,
                    end_line=fn.end_line,
                    extraction_method="ast_parser",
                    commit_sha=commit_sha,
                    scanner_version=scanner_version,
                ),
            )
        )

        for nested_fn in sorted(fn.nested_functions, key=lambda n: (n.start_line, n.qualified_name)):
            visit_function(
                nested_fn,
                kind="nested_function",
                parent_symbol_id=sym_id,
                class_test_style=None,
            )

    def visit_class(
        cls: ClassInfo,
        *,
        kind: Literal["class", "nested_class"],
        parent_symbol_id: Optional[str],
    ) -> None:
        nonlocal has_verified_unittest_class
        sym_id = next_symbol_id(cls.qualified_name)

        class_test_style: Optional[Literal["pytest", "unittest"]] = None
        if is_test_file and kind == "class":
            # Verified unittest base takes precedence over pytest Test* heuristic.
            if _is_verified_unittest_class(cls, evidence):
                class_test_style = "unittest"
                has_verified_unittest_class = True
            elif _is_pytest_test_class(cls):
                class_test_style = "pytest"

        symbols.append(
            SymbolEntity(
                id=sym_id,
                repo_id=repo_id,
                module_id=module_id,
                kind=kind,
                name=cls.name,
                qualified_name=cls.qualified_name,
                start_line=cls.start_line,
                end_line=cls.end_line,
                parent_symbol_id=parent_symbol_id,
                signature=None,
                parameters=[],
                return_annotation=None,
                is_async=None,
                bases=list(cls.bases),
                decorators=list(cls.decorators),
                docstring=cls.docstring,
                roles=[],
                provenance=FactProvenance(
                    source_file=file_path,
                    start_line=cls.start_line,
                    end_line=cls.end_line,
                    extraction_method="ast_parser",
                    commit_sha=commit_sha,
                    scanner_version=scanner_version,
                ),
            )
        )

        for _, _, _, member in _ordered_declarations(cls.methods, cls.nested_classes):
            if isinstance(member, ClassInfo):
                visit_class(
                    member,
                    kind="nested_class",
                    parent_symbol_id=sym_id,
                )
            else:
                visit_function(
                    member,
                    kind="method",
                    parent_symbol_id=sym_id,
                    class_test_style=class_test_style,
                )

    for _, _, _, top_decl in _ordered_declarations(mod_info.functions, mod_info.classes):
        if isinstance(top_decl, ClassInfo):
            visit_class(top_decl, kind="class", parent_symbol_id=None)
        else:
            visit_function(
                top_decl,
                kind="function",
                parent_symbol_id=None,
                class_test_style=None,
            )

    return symbols, has_pytest_role, has_verified_unittest_class


def _derive_test_framework(
    is_test_file: bool,
    parse_error: Optional[str],
    evidence: _TestEvidenceContext,
    has_pytest_role: bool,
    has_verified_unittest_class: bool,
) -> Optional[str]:
    """Deterministically derive ModuleEntity.test_framework without filename heuristics."""
    if not is_test_file or parse_error is not None:
        return None
    has_pytest = evidence.has_pytest_import or has_pytest_role
    if has_pytest:
        return "pytest"
    if has_verified_unittest_class:
        return "unittest"
    return None


def build_modules_and_symbols(
    repository: RepositoryEntity,
    directories: Iterable[DirectoryEntity],
    discovered_files: Iterable[DiscoveredFile],
    python_modules: Iterable[PythonModuleInfo],
    excluded_manifest_paths: Iterable[str] = (),
    commit_sha: Optional[str] = None,
    scanner_version: str = "0.1.0",
) -> Tuple[List[ModuleEntity], List[SymbolEntity], List[KnowledgeEdge]]:
    """Build ModuleEntity, ImportObservation, SymbolEntity, CONTAINS, and DEFINES edges."""
    dirs_by_path: Dict[str, DirectoryEntity] = {d.path: d for d in directories}
    excluded_set = set(excluded_manifest_paths)

    parser_by_path: Dict[str, PythonModuleInfo] = {}
    for mod_info in python_modules:
        if mod_info.file_path in parser_by_path:
            raise SnapshotConsistencyError(
                f"Duplicate parser PythonModuleInfo entry for '{mod_info.file_path}'"
            )
        parser_by_path[mod_info.file_path] = mod_info

    eligible_files: Dict[str, DiscoveredFile] = {}
    for df in discovered_files:
        if df.extension != ".py" or df.skipped_reason is not None or df.path in excluded_set:
            continue
        if df.path in eligible_files:
            raise SnapshotConsistencyError(
                f"Duplicate eligible discovered Python file entry for '{df.path}'"
            )
        eligible_files[df.path] = df

    modules: List[ModuleEntity] = []
    symbols: List[SymbolEntity] = []
    edges_by_id: Dict[str, KnowledgeEdge] = {}

    for rel_path in sorted(eligible_files.keys()):
        df = eligible_files[rel_path]
        mod_info = parser_by_path.get(rel_path)
        if mod_info is None:
            raise SnapshotConsistencyError(
                f"Eligible Python file '{rel_path}' has no matching PythonModuleInfo"
            )

        parent_rel = PurePosixPath(rel_path).parent.as_posix()
        if parent_rel in ("", "."):
            directory_id: Optional[str] = None
            container_id = repository.id
        else:
            parent_dir = dirs_by_path.get(parent_rel)
            if parent_dir is None:
                raise ValueError(
                    f"Missing parent DirectoryEntity for module '{rel_path}' "
                    f"(expected directory '{parent_rel}')"
                )
            directory_id = parent_dir.id
            container_id = parent_dir.id

        module_id = make_module_id(repository.id, rel_path)

        # 1. Build ImportObservation records
        if mod_info.parse_error is None:
            import_observations = _build_import_observations(
                module_id=module_id,
                file_path=rel_path,
                imports=mod_info.imports,
                commit_sha=commit_sha,
                scanner_version=scanner_version,
            )
            evidence = _extract_test_evidence(import_observations)

            # 2. Flatten symbols and classify roles
            mod_symbols, has_pytest_role, has_verified_unittest_class = _flatten_module_symbols(
                repo_id=repository.id,
                module_id=module_id,
                file_path=rel_path,
                is_test_file=df.is_test_file,
                mod_info=mod_info,
                evidence=evidence,
                commit_sha=commit_sha,
                scanner_version=scanner_version,
            )
        else:
            import_observations = []
            evidence = _extract_test_evidence(())
            mod_symbols = []
            has_pytest_role = False
            has_verified_unittest_class = False

        # 3. Derive test_framework
        test_framework = _derive_test_framework(
            is_test_file=df.is_test_file,
            parse_error=mod_info.parse_error,
            evidence=evidence,
            has_pytest_role=has_pytest_role,
            has_verified_unittest_class=has_verified_unittest_class,
        )

        # 4. Construct ModuleEntity
        module_entity = ModuleEntity(
            id=module_id,
            repo_id=repository.id,
            file_path=rel_path,
            module_name=mod_info.module_name,
            language="Python",
            size_bytes=df.size_bytes,
            is_test_file=df.is_test_file,
            line_count=mod_info.line_count,
            docstring=mod_info.docstring,
            parse_error=mod_info.parse_error,
            directory_id=directory_id,
            test_framework=test_framework,
            import_observations=import_observations,
            provenance=FactProvenance(
                source_file=rel_path,
                extraction_method=_derive_module_extraction_method(mod_info.parse_error),
                commit_sha=commit_sha,
                scanner_version=scanner_version,
            ),
        )
        modules.append(module_entity)
        symbols.extend(mod_symbols)

        # 5. Emit CONTAINS and DEFINES edges
        contains_id = make_edge_id("CONTAINS", container_id, module_id)
        edges_by_id[contains_id] = KnowledgeEdge(
            id=contains_id,
            source_id=container_id,
            target_id=module_id,
            relation_type="CONTAINS",
            metadata={"path": rel_path},
            provenance=FactProvenance(
                source_file=rel_path,
                extraction_method="file_discovery",
                commit_sha=commit_sha,
                scanner_version=scanner_version,
            ),
        )

        for sym in mod_symbols:
            defines_id = make_edge_id("DEFINES", module_id, sym.id)
            edges_by_id[defines_id] = KnowledgeEdge(
                id=defines_id,
                source_id=module_id,
                target_id=sym.id,
                relation_type="DEFINES",
                metadata={
                    "kind": sym.kind,
                    "start_line": sym.start_line,
                    "end_line": sym.end_line,
                },
                provenance=FactProvenance(
                    source_file=rel_path,
                    start_line=sym.start_line,
                    end_line=sym.end_line,
                    extraction_method="ast_parser",
                    commit_sha=commit_sha,
                    scanner_version=scanner_version,
                ),
            )

    edges = [edges_by_id[eid] for eid in sorted(edges_by_id.keys())]
    return modules, symbols, edges
