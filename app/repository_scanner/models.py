"""Structured Pydantic models for deterministic repository scanning."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


DEFAULT_EXCLUDED_DIRS: List[str] = [
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".venv",
    "venv",
    "env",
    ".tox",
    ".nox",
    "node_modules",
    ".idea",
    ".vscode",
    "dist",
    "build",
    ".eggs",
    "htmlcov",
]


class ScanConfig(BaseModel):
    """Configuration options controlling repository scanning."""

    max_file_size_bytes: int = Field(
        default=512_000,
        ge=1,
        description="Maximum file size in bytes to read for source/config parsing.",
    )
    excluded_dirs: List[str] = Field(
        default_factory=lambda: list(DEFAULT_EXCLUDED_DIRS),
        description="Directory names excluded from recursive discovery.",
    )
    respect_gitignore: bool = Field(
        default=True,
        description="Whether to apply .gitignore rules during file discovery.",
    )
    follow_symlinks: bool = Field(
        default=False,
        description="Whether to follow directory symlinks (always bounded to repo root).",
    )


class ScanWarning(BaseModel):
    """Non-fatal warning or parse error encountered during scanning."""

    file_path: Optional[str] = None
    stage: str
    error_type: str
    message: str
    line_number: Optional[int] = None


class ScanFileIdentity(BaseModel):
    """Internal filesystem identity captured during scanning for consistency checks."""

    st_dev: int
    st_ino: int
    size_bytes: int
    st_mtime_ns: int
    st_ctime_ns: int


class DiscoveredFile(BaseModel):
    """Metadata for a single file discovered inside the repository."""

    path: str
    size_bytes: int
    extension: str = ""
    language: Optional[str] = None
    is_binary: bool = False
    is_test_file: bool = False
    skipped_reason: Optional[str] = None


class ImportBindingInfo(BaseModel):
    """Single ordered binding inside a Python import statement."""

    binding_ordinal: int = Field(ge=0)
    imported_name: str = Field(min_length=1)
    local_alias: Optional[str] = None


class ImportInfo(BaseModel):
    """Extracted Python import or from-import statement."""

    module: str
    bindings: List[ImportBindingInfo] = Field(default_factory=list)
    names: List[str] = Field(default_factory=list)
    aliases: Dict[str, str] = Field(default_factory=dict)
    is_from_import: bool = False
    level: int = 0
    line_number: int


class FunctionInfo(BaseModel):
    """Extracted Python function or class method."""

    name: str
    qualified_name: str
    signature: str
    parameters: List[str] = Field(default_factory=list)
    return_annotation: Optional[str] = None
    is_async: bool = False
    decorators: List[str] = Field(default_factory=list)
    docstring: Optional[str] = None
    start_line: int
    end_line: Optional[int] = None
    nested_functions: List[FunctionInfo] = Field(default_factory=list)


class ClassInfo(BaseModel):
    """Extracted Python class including methods and nested classes."""

    name: str
    qualified_name: str
    bases: List[str] = Field(default_factory=list)
    decorators: List[str] = Field(default_factory=list)
    docstring: Optional[str] = None
    start_line: int
    end_line: Optional[int] = None
    methods: List[FunctionInfo] = Field(default_factory=list)
    nested_classes: List[ClassInfo] = Field(default_factory=list)


class PythonModuleInfo(BaseModel):
    """Structural AST summary for a single Python source file."""

    file_path: str
    module_name: str
    docstring: Optional[str] = None
    imports: List[ImportInfo] = Field(default_factory=list)
    functions: List[FunctionInfo] = Field(default_factory=list)
    classes: List[ClassInfo] = Field(default_factory=list)
    parse_error: Optional[str] = None
    line_count: int = 0


class DependencyInfo(BaseModel):
    """Declared project dependency extracted from a manifest file."""

    name: str
    specifier: str = ""
    source_file: str
    group: str = "default"


class ConfigFileInfo(BaseModel):
    """Parsed metadata from a project configuration or manifest file."""

    file_path: str
    file_type: str
    project_name: Optional[str] = None
    project_version: Optional[str] = None
    requires_python: Optional[str] = None
    dependencies: List[DependencyInfo] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class FrameworkDetection(BaseModel):
    """Deterministic framework detection with supporting evidence."""

    name: str
    category: str
    confidence: str
    evidence: List[str] = Field(default_factory=list)


class LanguageStat(BaseModel):
    """Aggregated file count and byte size for a language."""

    language: str
    file_count: int
    total_bytes: int


class RepositoryRootMetadata(BaseModel):
    """Top-level metadata describing the scanned repository root."""

    root_path: str
    repo_name: str
    total_files_discovered: int
    total_bytes: int
    skipped_files_count: int


class RepositoryScanResult(BaseModel):
    """Complete deterministic, JSON-serializable repository scan output."""

    root: RepositoryRootMetadata
    files: List[DiscoveredFile] = Field(default_factory=list)
    language_stats: List[LanguageStat] = Field(default_factory=list)
    frameworks: List[FrameworkDetection] = Field(default_factory=list)
    python_modules: List[PythonModuleInfo] = Field(default_factory=list)
    dependencies: List[DependencyInfo] = Field(default_factory=list)
    config_files: List[ConfigFileInfo] = Field(default_factory=list)
    test_files: List[str] = Field(default_factory=list)
    warnings: List[ScanWarning] = Field(default_factory=list)
    file_identities: Dict[str, ScanFileIdentity] = Field(default_factory=dict, exclude=True)
