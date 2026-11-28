"""Configuration, dependency manifest, and deterministic framework analyzer."""

from __future__ import annotations

import ast
import configparser
import json
import re
import tomllib
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from app.repository_scanner.file_discovery import safe_read_text
from app.repository_scanner.models import (
    ConfigFileInfo,
    DependencyInfo,
    DiscoveredFile,
    FrameworkDetection,
    PythonModuleInfo,
    ScanWarning,
)

_REQ_NAME_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")


def normalize_package_name(name: str) -> str:
    """Normalize a Python package name for consistent matching (PEP 503 style)."""
    return re.sub(r"[-_.]+", "-", name.strip()).lower()


def _parse_requirement_line(raw: str) -> Optional[Tuple[str, str]]:
    """Extract (normalized_name, raw_specifier) from a PEP 508 / requirements.txt entry."""
    # Preserve fragment before stripping inline comments so `#egg=<name>` works on editable URLs.
    stripped = raw.strip()
    if not stripped or stripped.startswith("#"):
        return None

    # Handle editable requirements (`-e git+...#egg=pkg` or `--editable ...#egg=pkg`)
    if stripped.startswith(("-e ", "--editable ")):
        egg_match = re.search(r"#egg=([A-Za-z0-9._-]+)", stripped)
        if egg_match:
            return normalize_package_name(egg_match.group(1)), stripped
        return None

    line = re.split(r"\s+#", stripped, maxsplit=1)[0].strip()
    if not line or line.startswith(("-", "--")):
        return None

    # Strip environment markers (`; python_version >= "3.11"`)
    spec_part = line.split(";", 1)[0].strip()
    if not spec_part:
        return None

    # Handle direct URL / VCS references like `pkg @ https://...`
    if " @ " in spec_part:
        pkg_part = spec_part.split(" @ ", 1)[0].strip()
    else:
        pkg_part = spec_part

    # Strip extras `[standard]`
    pkg_base = pkg_part.split("[", 1)[0].strip()
    match = _REQ_NAME_RE.match(pkg_base)
    if not match:
        return None

    return normalize_package_name(match.group(1)), line


def _parse_pyproject_toml(
    repo_root: Path,
    rel_path: str,
    max_bytes: int,
    follow_symlinks: bool,
) -> Tuple[ConfigFileInfo, List[ScanWarning]]:
    """Parse pyproject.toml safely using stdlib tomllib."""
    warnings: List[ScanWarning] = []
    deps: List[DependencyInfo] = []
    metadata: Dict[str, Any] = {}

    try:
        content = safe_read_text(repo_root, rel_path, max_bytes=max_bytes, follow_symlinks=follow_symlinks)
        data = tomllib.loads(content)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        warnings.append(
            ScanWarning(
                file_path=rel_path,
                stage="config_analyzer",
                error_type=type(exc).__name__,
                message=f"Failed to parse pyproject.toml: {exc}",
            )
        )
        return ConfigFileInfo(file_path=rel_path, file_type="pyproject.toml"), warnings

    project = data.get("project", {}) if isinstance(data.get("project"), dict) else {}
    project_name = project.get("name") if isinstance(project.get("name"), str) else None
    project_version = project.get("version") if isinstance(project.get("version"), str) else None
    requires_python = (
        project.get("requires-python") if isinstance(project.get("requires-python"), str) else None
    )

    for raw_dep in project.get("dependencies", []) or []:
        if isinstance(raw_dep, str):
            parsed = _parse_requirement_line(raw_dep)
            if parsed:
                deps.append(
                    DependencyInfo(
                        name=parsed[0],
                        specifier=parsed[1],
                        source_file=rel_path,
                        group="default",
                    )
                )

    opt_deps = project.get("optional-dependencies", {})
    if isinstance(opt_deps, dict):
        for group_name, group_list in sorted(opt_deps.items()):
            if isinstance(group_list, list):
                for raw_dep in group_list:
                    if isinstance(raw_dep, str):
                        parsed = _parse_requirement_line(raw_dep)
                        if parsed:
                            deps.append(
                                DependencyInfo(
                                    name=parsed[0],
                                    specifier=parsed[1],
                                    source_file=rel_path,
                                    group=f"optional:{group_name}",
                                )
                            )

    # Support PEP 735 [dependency-groups]
    dep_groups = data.get("dependency-groups", {})
    if isinstance(dep_groups, dict):
        for group_name, group_list in sorted(dep_groups.items()):
            if isinstance(group_list, list):
                for raw_dep in group_list:
                    if isinstance(raw_dep, str):
                        parsed = _parse_requirement_line(raw_dep)
                        if parsed:
                            deps.append(
                                DependencyInfo(
                                    name=parsed[0],
                                    specifier=parsed[1],
                                    source_file=rel_path,
                                    group=f"group:{group_name}",
                                )
                            )

    # Support Poetry-style [tool.poetry.dependencies] and [tool.poetry.group.*.dependencies]
    tool_poetry = data.get("tool", {}).get("poetry", {})
    if isinstance(tool_poetry, dict):
        if not project_name and isinstance(tool_poetry.get("name"), str):
            project_name = tool_poetry.get("name")
        if not project_version and isinstance(tool_poetry.get("version"), str):
            project_version = tool_poetry.get("version")

        poetry_deps = tool_poetry.get("dependencies", {})
        if isinstance(poetry_deps, dict):
            for pkg_name, spec in sorted(poetry_deps.items()):
                if pkg_name.lower() == "python":
                    if not requires_python and isinstance(spec, str):
                        requires_python = spec
                    continue
                deps.append(
                    DependencyInfo(
                        name=normalize_package_name(pkg_name),
                        specifier=str(spec),
                        source_file=rel_path,
                        group="default",
                    )
                )

        poetry_groups = tool_poetry.get("group", {})
        if isinstance(poetry_groups, dict):
            for grp_name, grp_val in sorted(poetry_groups.items()):
                if isinstance(grp_val, dict) and isinstance(grp_val.get("dependencies"), dict):
                    for pkg_name, spec in sorted(grp_val["dependencies"].items()):
                        deps.append(
                            DependencyInfo(
                                name=normalize_package_name(pkg_name),
                                specifier=str(spec),
                                source_file=rel_path,
                                group=f"group:{grp_name}",
                            )
                        )

    build_system = data.get("build-system", {})
    if isinstance(build_system, dict) and "build-backend" in build_system:
        metadata["build_backend"] = build_system["build-backend"]

    tool_section = data.get("tool", {})
    if isinstance(tool_section, dict) and tool_section:
        metadata["configured_tools"] = sorted(tool_section.keys())

    return (
        ConfigFileInfo(
            file_path=rel_path,
            file_type="pyproject.toml",
            project_name=project_name,
            project_version=project_version,
            requires_python=requires_python,
            dependencies=deps,
            metadata=metadata,
        ),
        warnings,
    )


def _parse_requirements_txt(
    repo_root: Path,
    rel_path: str,
    max_bytes: int,
    follow_symlinks: bool,
) -> Tuple[ConfigFileInfo, List[ScanWarning]]:
    """Parse a requirements.txt-style file."""
    warnings: List[ScanWarning] = []
    deps: List[DependencyInfo] = []

    name_lower = PurePosixPath(rel_path).name.lower()
    group = "dev" if "dev" in name_lower or "test" in name_lower else "default"

    try:
        lines = safe_read_text(
            repo_root, rel_path, max_bytes=max_bytes, follow_symlinks=follow_symlinks
        ).splitlines()
    except OSError as exc:
        warnings.append(
            ScanWarning(
                file_path=rel_path,
                stage="config_analyzer",
                error_type=type(exc).__name__,
                message=f"Failed to read {rel_path}: {exc}",
            )
        )
        return ConfigFileInfo(file_path=rel_path, file_type="requirements.txt"), warnings

    for raw_line in lines:
        parsed = _parse_requirement_line(raw_line)
        if parsed:
            deps.append(
                DependencyInfo(
                    name=parsed[0],
                    specifier=parsed[1],
                    source_file=rel_path,
                    group=group,
                )
            )

    return (
        ConfigFileInfo(
            file_path=rel_path,
            file_type="requirements.txt",
            dependencies=deps,
        ),
        warnings,
    )


def _parse_setup_cfg(
    repo_root: Path,
    rel_path: str,
    max_bytes: int,
    follow_symlinks: bool,
) -> Tuple[ConfigFileInfo, List[ScanWarning]]:
    """Parse setup.cfg using configparser without code execution."""
    warnings: List[ScanWarning] = []
    deps: List[DependencyInfo] = []
    parser = configparser.ConfigParser()

    try:
        parser.read_string(
            safe_read_text(repo_root, rel_path, max_bytes=max_bytes, follow_symlinks=follow_symlinks)
        )
    except (OSError, configparser.Error) as exc:
        warnings.append(
            ScanWarning(
                file_path=rel_path,
                stage="config_analyzer",
                error_type=type(exc).__name__,
                message=f"Failed to parse setup.cfg: {exc}",
            )
        )
        return ConfigFileInfo(file_path=rel_path, file_type="setup.cfg"), warnings

    project_name = parser.get("metadata", "name", fallback=None)
    project_version = parser.get("metadata", "version", fallback=None)
    requires_python = parser.get("options", "python_requires", fallback=None)

    install_requires = parser.get("options", "install_requires", fallback="")
    for line in install_requires.splitlines():
        parsed = _parse_requirement_line(line)
        if parsed:
            deps.append(
                DependencyInfo(
                    name=parsed[0],
                    specifier=parsed[1],
                    source_file=rel_path,
                    group="default",
                )
            )

    return (
        ConfigFileInfo(
            file_path=rel_path,
            file_type="setup.cfg",
            project_name=project_name,
            project_version=project_version,
            requires_python=requires_python,
            dependencies=deps,
        ),
        warnings,
    )


def _parse_setup_py(
    repo_root: Path,
    rel_path: str,
    max_bytes: int,
    follow_symlinks: bool,
) -> Tuple[ConfigFileInfo, List[ScanWarning]]:
    """Statically inspect setup.py via AST without executing it."""
    warnings: List[ScanWarning] = []
    deps: List[DependencyInfo] = []
    project_name: Optional[str] = None
    project_version: Optional[str] = None

    try:
        source = safe_read_text(
            repo_root, rel_path, max_bytes=max_bytes, follow_symlinks=follow_symlinks
        )
        tree = ast.parse(source, filename=rel_path)
    except (OSError, SyntaxError) as exc:
        warnings.append(
            ScanWarning(
                file_path=rel_path,
                stage="config_analyzer",
                error_type=type(exc).__name__,
                message=f"Failed to inspect setup.py: {exc}",
            )
        )
        return ConfigFileInfo(file_path=rel_path, file_type="setup.py"), warnings

    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and (
            (isinstance(node.func, ast.Name) and node.func.id == "setup")
            or (isinstance(node.func, ast.Attribute) and node.func.attr == "setup")
        ):
            for kw in node.keywords:
                if kw.arg == "name" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                    project_name = kw.value.value
                elif kw.arg == "version" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                    project_version = kw.value.value
                elif kw.arg == "install_requires" and isinstance(kw.value, (ast.List, ast.Tuple)):
                    for elt in kw.value.elts:
                        if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                            parsed = _parse_requirement_line(elt.value)
                            if parsed:
                                deps.append(
                                    DependencyInfo(
                                        name=parsed[0],
                                        specifier=parsed[1],
                                        source_file=rel_path,
                                        group="default",
                                    )
                                )

    return (
        ConfigFileInfo(
            file_path=rel_path,
            file_type="setup.py",
            project_name=project_name,
            project_version=project_version,
            dependencies=deps,
        ),
        warnings,
    )


def _parse_pipfile(
    repo_root: Path,
    rel_path: str,
    max_bytes: int,
    follow_symlinks: bool,
) -> Tuple[ConfigFileInfo, List[ScanWarning]]:
    """Parse Pipfile as TOML."""
    warnings: List[ScanWarning] = []
    deps: List[DependencyInfo] = []

    try:
        data = tomllib.loads(
            safe_read_text(repo_root, rel_path, max_bytes=max_bytes, follow_symlinks=follow_symlinks)
        )
    except (OSError, tomllib.TOMLDecodeError) as exc:
        warnings.append(
            ScanWarning(
                file_path=rel_path,
                stage="config_analyzer",
                error_type=type(exc).__name__,
                message=f"Failed to parse Pipfile: {exc}",
            )
        )
        return ConfigFileInfo(file_path=rel_path, file_type="Pipfile"), warnings

    for section, group in (("packages", "default"), ("dev-packages", "dev")):
        sec_data = data.get(section, {})
        if isinstance(sec_data, dict):
            for pkg, spec in sorted(sec_data.items()):
                deps.append(
                    DependencyInfo(
                        name=normalize_package_name(pkg),
                        specifier=str(spec),
                        source_file=rel_path,
                        group=group,
                    )
                )

    return ConfigFileInfo(file_path=rel_path, file_type="Pipfile", dependencies=deps), warnings


def _parse_package_json(
    repo_root: Path,
    rel_path: str,
    max_bytes: int,
    follow_symlinks: bool,
) -> Tuple[ConfigFileInfo, List[ScanWarning]]:
    """Record package.json metadata and JS/TS dependencies."""
    warnings: List[ScanWarning] = []
    deps: List[DependencyInfo] = []

    try:
        data = json.loads(
            safe_read_text(repo_root, rel_path, max_bytes=max_bytes, follow_symlinks=follow_symlinks)
        )
    except (OSError, json.JSONDecodeError) as exc:
        warnings.append(
            ScanWarning(
                file_path=rel_path,
                stage="config_analyzer",
                error_type=type(exc).__name__,
                message=f"Failed to parse package.json: {exc}",
            )
        )
        return ConfigFileInfo(file_path=rel_path, file_type="package.json"), warnings

    if not isinstance(data, dict):
        return ConfigFileInfo(file_path=rel_path, file_type="package.json"), warnings

    for field, group in (("dependencies", "default"), ("devDependencies", "dev")):
        sec = data.get(field, {})
        if isinstance(sec, dict):
            for pkg, spec in sorted(sec.items()):
                deps.append(
                    DependencyInfo(
                        name=pkg,
                        specifier=str(spec),
                        source_file=rel_path,
                        group=group,
                    )
                )

    return (
        ConfigFileInfo(
            file_path=rel_path,
            file_type="package.json",
            project_name=data.get("name") if isinstance(data.get("name"), str) else None,
            project_version=data.get("version") if isinstance(data.get("version"), str) else None,
            dependencies=deps,
        ),
        warnings,
    )


def _parse_cargo_toml(
    repo_root: Path,
    rel_path: str,
    max_bytes: int,
    follow_symlinks: bool,
) -> Tuple[ConfigFileInfo, List[ScanWarning]]:
    """Record Cargo.toml metadata and Rust dependencies using tomllib."""
    warnings: List[ScanWarning] = []
    deps: List[DependencyInfo] = []

    try:
        data = tomllib.loads(
            safe_read_text(repo_root, rel_path, max_bytes=max_bytes, follow_symlinks=follow_symlinks)
        )
    except (OSError, tomllib.TOMLDecodeError) as exc:
        warnings.append(
            ScanWarning(
                file_path=rel_path,
                stage="config_analyzer",
                error_type=type(exc).__name__,
                message=f"Failed to parse Cargo.toml: {exc}",
            )
        )
        return ConfigFileInfo(file_path=rel_path, file_type="Cargo.toml"), warnings

    pkg = data.get("package", {}) if isinstance(data.get("package"), dict) else {}
    cargo_deps = data.get("dependencies", {})
    if isinstance(cargo_deps, dict):
        for name, spec in sorted(cargo_deps.items()):
            deps.append(
                DependencyInfo(
                    name=name,
                    specifier=str(spec),
                    source_file=rel_path,
                    group="default",
                )
            )

    return (
        ConfigFileInfo(
            file_path=rel_path,
            file_type="Cargo.toml",
            project_name=pkg.get("name") if isinstance(pkg.get("name"), str) else None,
            project_version=pkg.get("version") if isinstance(pkg.get("version"), str) else None,
            dependencies=deps,
        ),
        warnings,
    )


def analyze_configs(
    repo_root: Path,
    discovered_files: Iterable[DiscoveredFile],
    max_bytes: int = 512_000,
    follow_symlinks: bool = False,
) -> Tuple[List[ConfigFileInfo], List[DependencyInfo], List[ScanWarning]]:
    """Analyze known project configuration and dependency manifests."""
    config_files: List[ConfigFileInfo] = []
    all_deps: List[DependencyInfo] = []
    warnings: List[ScanWarning] = []

    for df in discovered_files:
        if df.skipped_reason is not None:
            continue

        rel_path = df.path
        name = PurePosixPath(rel_path).name

        parsed_cfg: Optional[ConfigFileInfo] = None
        cfg_warnings: List[ScanWarning] = []

        if name == "pyproject.toml":
            parsed_cfg, cfg_warnings = _parse_pyproject_toml(repo_root, rel_path, max_bytes, follow_symlinks)
        elif name == "setup.cfg":
            parsed_cfg, cfg_warnings = _parse_setup_cfg(repo_root, rel_path, max_bytes, follow_symlinks)
        elif name == "setup.py":
            parsed_cfg, cfg_warnings = _parse_setup_py(repo_root, rel_path, max_bytes, follow_symlinks)
        elif name == "Pipfile":
            parsed_cfg, cfg_warnings = _parse_pipfile(repo_root, rel_path, max_bytes, follow_symlinks)
        elif name == "package.json":
            parsed_cfg, cfg_warnings = _parse_package_json(repo_root, rel_path, max_bytes, follow_symlinks)
        elif name == "Cargo.toml":
            parsed_cfg, cfg_warnings = _parse_cargo_toml(repo_root, rel_path, max_bytes, follow_symlinks)
        elif name == "requirements.txt" or (
            name.startswith("requirements") and name.endswith(".txt")
        ):
            parsed_cfg, cfg_warnings = _parse_requirements_txt(repo_root, rel_path, max_bytes, follow_symlinks)

        if parsed_cfg is not None:
            config_files.append(parsed_cfg)
            all_deps.extend(parsed_cfg.dependencies)
        warnings.extend(cfg_warnings)

    config_files.sort(key=lambda c: c.file_path)
    all_deps.sort(key=lambda d: (d.source_file, d.group, d.name, d.specifier))
    return config_files, all_deps, warnings


# Mapping: (Framework Name, Category, normalized manifest pkg names, top-level python import roots)
_FRAMEWORK_RULES: List[Tuple[str, str, Set[str], Set[str]]] = [
    ("FastAPI", "web_framework", {"fastapi"}, {"fastapi"}),
    ("Flask", "web_framework", {"flask"}, {"flask"}),
    ("Django", "web_framework", {"django"}, {"django"}),
    (
        "LangChain",
        "agent_framework",
        {"langchain", "langchain-core", "langchain-community", "langchain-openai"},
        {"langchain", "langchain_core", "langchain_community", "langchain_openai"},
    ),
    ("LangGraph", "agent_framework", {"langgraph"}, {"langgraph"}),
    ("SQLAlchemy", "orm", {"sqlalchemy"}, {"sqlalchemy"}),
    ("pytest", "testing", {"pytest", "pytest-asyncio", "pytest-mock"}, {"pytest"}),
    ("Pydantic", "validation", {"pydantic", "pydantic-settings"}, {"pydantic", "pydantic_settings"}),
    ("Uvicorn", "asgi_server", {"uvicorn"}, {"uvicorn"}),
    ("HTTPX", "http_client", {"httpx"}, {"httpx"}),
]


def detect_frameworks(
    dependencies: Iterable[DependencyInfo],
    python_modules: Iterable[PythonModuleInfo],
) -> List[FrameworkDetection]:
    """Deterministically detect frameworks using manifest and import evidence only."""
    deps_by_pkg: Dict[str, List[DependencyInfo]] = {}
    for dep in dependencies:
        deps_by_pkg.setdefault(normalize_package_name(dep.name), []).append(dep)

    imports_by_root: Dict[str, List[Tuple[str, int, str]]] = {}
    for mod in python_modules:
        for imp in mod.imports:
            if imp.level > 0:
                continue
            if imp.is_from_import:
                if not imp.module:
                    continue
                root = imp.module.split(".", 1)[0]
                imports_by_root.setdefault(root, []).append((mod.file_path, imp.line_number, imp.module))
            else:
                imported_mods = (
                    [b.imported_name for b in imp.bindings]
                    if imp.bindings
                    else (imp.names or ([imp.module] if imp.module else []))
                )
                for mod_name in imported_mods:
                    root = mod_name.split(".", 1)[0]
                    imports_by_root.setdefault(root, []).append((mod.file_path, imp.line_number, mod_name))

    detections: List[FrameworkDetection] = []
    for fw_name, category, pkg_names, import_roots in _FRAMEWORK_RULES:
        manifest_evidence: List[str] = []
        import_evidence: List[str] = []

        for pkg in sorted(pkg_names):
            for dep in deps_by_pkg.get(pkg, []):
                manifest_evidence.append(
                    f"dependency '{dep.name}' ({dep.specifier}) in {dep.source_file}"
                )

        for root in sorted(import_roots):
            for file_path, line_no, full_mod in imports_by_root.get(root, []):
                import_evidence.append(
                    f"import '{full_mod}' in {file_path}:{line_no}"
                )

        if not manifest_evidence and not import_evidence:
            continue

        # Deduplicate while preserving deterministic order
        combined = list(dict.fromkeys(manifest_evidence + import_evidence))
        confidence = "high" if (manifest_evidence and import_evidence) else "medium"
        detections.append(
            FrameworkDetection(
                name=fw_name,
                category=category,
                confidence=confidence,
                evidence=combined,
            )
        )

    detections.sort(key=lambda d: d.name.lower())
    return detections
