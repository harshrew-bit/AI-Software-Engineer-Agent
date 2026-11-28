"""Static Python AST parser extracting module structure without code execution."""

from __future__ import annotations

import ast
from pathlib import Path, PurePosixPath
from typing import Dict, List, Optional, Tuple

from app.repository_scanner.file_discovery import safe_read_text
from app.repository_scanner.models import (
    ClassInfo,
    FunctionInfo,
    ImportBindingInfo,
    ImportInfo,
    PythonModuleInfo,
    ScanWarning,
)


def _derive_module_name(rel_posix_path: str) -> str:
    """Convert a relative POSIX .py file path into a dotted Python module path."""
    posix = PurePosixPath(rel_posix_path)
    parts = list(posix.with_suffix("").parts)
    if len(parts) > 1 and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _safe_unparse(node: Optional[ast.AST]) -> Optional[str]:
    """Unparse an AST node to source text safely."""
    if node is None:
        return None
    try:
        return ast.unparse(node)
    except Exception:
        return None


def _format_arg(arg: ast.arg, default: Optional[ast.AST] = None, prefix: str = "") -> str:
    """Format a single function parameter with optional prefix, annotation, and default."""
    text = f"{prefix}{arg.arg}"
    annotation = _safe_unparse(arg.annotation)
    if annotation:
        text += f": {annotation}"
    if default is not None:
        default_str = _safe_unparse(default)
        if default_str is not None:
            text += f" = {default_str}"
    return text


def _extract_parameters(node: ast.FunctionDef | ast.AsyncFunctionDef) -> List[str]:
    """Extract formatted parameter list from a function AST node."""
    args_obj = node.args
    params: List[str] = []

    positional = list(args_obj.posonlyargs) + list(args_obj.args)
    pos_defaults: List[Optional[ast.AST]] = [None] * (
        len(positional) - len(args_obj.defaults)
    ) + list(args_obj.defaults)

    for idx, (arg, default) in enumerate(zip(positional, pos_defaults)):
        params.append(_format_arg(arg, default))
        if args_obj.posonlyargs and idx == len(args_obj.posonlyargs) - 1:
            params.append("/")

    if args_obj.vararg:
        params.append(_format_arg(args_obj.vararg, prefix="*"))
    elif args_obj.kwonlyargs:
        params.append("*")

    for kwarg, kw_default in zip(args_obj.kwonlyargs, args_obj.kw_defaults):
        params.append(_format_arg(kwarg, kw_default))

    if args_obj.kwarg:
        params.append(_format_arg(args_obj.kwarg, prefix="**"))

    return params


def _extract_function(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    parent_qualname: Optional[str] = None,
) -> FunctionInfo:
    """Extract FunctionInfo from a FunctionDef or AsyncFunctionDef node."""
    is_async = isinstance(node, ast.AsyncFunctionDef)
    qualname = f"{parent_qualname}.{node.name}" if parent_qualname else node.name
    params = _extract_parameters(node)
    return_ann = _safe_unparse(node.returns)
    prefix = "async def" if is_async else "def"
    sig = f"{prefix} {node.name}({', '.join(params)})"
    if return_ann:
        sig += f" -> {return_ann}"

    decorators = [d for d in (_safe_unparse(dec) for dec in node.decorator_list) if d is not None]
    nested_functions = [
        _extract_function(child, parent_qualname=qualname)
        for child in node.body
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]

    return FunctionInfo(
        name=node.name,
        qualified_name=qualname,
        signature=sig,
        parameters=params,
        return_annotation=return_ann,
        is_async=is_async,
        decorators=decorators,
        docstring=ast.get_docstring(node),
        start_line=node.lineno,
        end_line=getattr(node, "end_lineno", None),
        nested_functions=nested_functions,
    )


def _extract_class(
    node: ast.ClassDef,
    parent_qualname: Optional[str] = None,
) -> ClassInfo:
    """Recursively extract ClassInfo, its methods, and any nested classes."""
    qualname = f"{parent_qualname}.{node.name}" if parent_qualname else node.name
    bases = [b for b in (_safe_unparse(base) for base in node.bases) if b is not None]
    decorators = [d for d in (_safe_unparse(dec) for dec in node.decorator_list) if d is not None]

    methods: List[FunctionInfo] = []
    nested_classes: List[ClassInfo] = []

    for child in node.body:
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            methods.append(_extract_function(child, parent_qualname=qualname))
        elif isinstance(child, ast.ClassDef):
            nested_classes.append(_extract_class(child, parent_qualname=qualname))

    return ClassInfo(
        name=node.name,
        qualified_name=qualname,
        bases=bases,
        decorators=decorators,
        docstring=ast.get_docstring(node),
        start_line=node.lineno,
        end_line=getattr(node, "end_lineno", None),
        methods=methods,
        nested_classes=nested_classes,
    )


def _extract_imports(tree: ast.Module) -> List[ImportInfo]:
    """Extract all import and from-import statements from the module AST in source order."""
    collected: List[Tuple[int, int, ImportInfo]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
            aliases = {
                alias.name: alias.asname
                for alias in node.names
                if alias.asname
            }
            bindings = [
                ImportBindingInfo(
                    binding_ordinal=idx,
                    imported_name=alias.name,
                    local_alias=alias.asname,
                )
                for idx, alias in enumerate(node.names)
            ]
            collected.append(
                (
                    node.lineno,
                    getattr(node, "col_offset", 0),
                    ImportInfo(
                        module=names[0] if names else "",
                        bindings=bindings,
                        names=names,
                        aliases=aliases,
                        is_from_import=False,
                        level=0,
                        line_number=node.lineno,
                    ),
                )
            )
        elif isinstance(node, ast.ImportFrom):
            names = [alias.name for alias in node.names]
            aliases = {
                alias.name: alias.asname
                for alias in node.names
                if alias.asname
            }
            bindings = [
                ImportBindingInfo(
                    binding_ordinal=idx,
                    imported_name=alias.name,
                    local_alias=alias.asname,
                )
                for idx, alias in enumerate(node.names)
            ]
            collected.append(
                (
                    node.lineno,
                    getattr(node, "col_offset", 0),
                    ImportInfo(
                        module=node.module or "",
                        bindings=bindings,
                        names=names,
                        aliases=aliases,
                        is_from_import=True,
                        level=node.level,
                        line_number=node.lineno,
                    ),
                )
            )

    collected.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in collected]


def parse_python_file(
    repo_root: Path,
    rel_posix_path: str,
    max_bytes: int = 512_000,
    follow_symlinks: bool = False,
) -> Tuple[PythonModuleInfo, List[ScanWarning]]:
    """Parse a single Python file using ast.parse() without importing or executing it."""
    module_name = _derive_module_name(rel_posix_path)
    warnings: List[ScanWarning] = []

    try:
        source = safe_read_text(
            repo_root=repo_root,
            rel_posix=rel_posix_path,
            max_bytes=max_bytes,
            follow_symlinks=follow_symlinks,
        )
    except OSError as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        warnings.append(
            ScanWarning(
                file_path=rel_posix_path,
                stage="python_parser",
                error_type=type(exc).__name__,
                message=f"Unable to read Python file: {exc}",
            )
        )
        return (
            PythonModuleInfo(
                file_path=rel_posix_path,
                module_name=module_name,
                parse_error=err_msg,
            ),
            warnings,
        )

    line_count = len(source.splitlines())

    try:
        tree = ast.parse(source, filename=rel_posix_path)
    except SyntaxError as exc:
        err_msg = f"SyntaxError: {exc.msg} (line {exc.lineno})"
        warnings.append(
            ScanWarning(
                file_path=rel_posix_path,
                stage="python_parser",
                error_type="SyntaxError",
                message=str(exc.msg),
                line_number=exc.lineno,
            )
        )
        return (
            PythonModuleInfo(
                file_path=rel_posix_path,
                module_name=module_name,
                parse_error=err_msg,
                line_count=line_count,
            ),
            warnings,
        )

    imports = _extract_imports(tree)
    functions: List[FunctionInfo] = []
    classes: List[ClassInfo] = []

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.append(_extract_function(node))
        elif isinstance(node, ast.ClassDef):
            classes.append(_extract_class(node))

    return (
        PythonModuleInfo(
            file_path=rel_posix_path,
            module_name=module_name,
            docstring=ast.get_docstring(tree),
            imports=imports,
            functions=functions,
            classes=classes,
            line_count=line_count,
        ),
        warnings,
    )
