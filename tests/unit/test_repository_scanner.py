"""Unit tests for the standalone deterministic repository scanner."""

import json
import os
import stat
import pytest

from app.repository_scanner import RepositoryScanner, ScanConfig


def test_basic_file_discovery_and_json_serializable(tmp_path):
    """Test recursive discovery returns sorted relative POSIX paths and JSON-serializable output."""
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("def main():\n    return 1\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# Demo\n", encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_app.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")

    result = RepositoryScanner().scan(tmp_path)

    assert result.root.repo_name == tmp_path.name
    assert result.root.total_files_discovered == 3
    assert [f.path for f in result.files] == [
        "README.md",
        "src/app.py",
        "tests/test_app.py",
    ]
    assert result.test_files == ["tests/test_app.py"]

    lang_map = {s.language: s.file_count for s in result.language_stats}
    assert lang_map["Python"] == 2
    assert lang_map["Markdown"] == 1

    # Must be JSON-serializable without custom encoders
    payload = json.loads(result.model_dump_json())
    assert payload["root"]["total_files_discovered"] == 3


def test_directory_exclusions(tmp_path):
    """Test default excluded directories and .egg-info directories are skipped."""
    for excluded in (
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        "dist",
        "build",
        "demo.egg-info",
    ):
        d = tmp_path / excluded
        d.mkdir()
        (d / "ignored.py").write_text("x = 1\n", encoding="utf-8")

    (tmp_path / "main.py").write_text("x = 2\n", encoding="utf-8")

    result = RepositoryScanner().scan(tmp_path)
    assert [f.path for f in result.files] == ["main.py"]


def test_gitignore_handling(tmp_path):
    """Test .gitignore rules including comments, dirs, globs, negation, and nested rules."""
    (tmp_path / ".gitignore").write_text(
        "# Ignore logs and temp files\n"
        "*.log\n"
        "!important.log\n"
        "ignored_dir/\n"
        "/root_only.txt\n",
        encoding="utf-8",
    )
    (tmp_path / "debug.log").write_text("noise\n", encoding="utf-8")
    (tmp_path / "important.log").write_text("keep\n", encoding="utf-8")
    (tmp_path / "root_only.txt").write_text("secret\n", encoding="utf-8")
    (tmp_path / "ignored_dir").mkdir()
    (tmp_path / "ignored_dir" / "a.py").write_text("x = 1\n", encoding="utf-8")

    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "root_only.txt").write_text("nested keep\n", encoding="utf-8")
    (tmp_path / "sub" / ".gitignore").write_text("*.tmp\n", encoding="utf-8")
    (tmp_path / "sub" / "cache.tmp").write_text("tmp\n", encoding="utf-8")
    (tmp_path / "sub" / "keep.py").write_text("y = 2\n", encoding="utf-8")

    result = RepositoryScanner().scan(tmp_path)
    paths = [f.path for f in result.files]

    assert ".gitignore" in paths
    assert "important.log" in paths
    assert "sub/keep.py" in paths
    assert "sub/root_only.txt" in paths
    assert "debug.log" not in paths
    assert "root_only.txt" not in paths
    assert "ignored_dir/a.py" not in paths
    assert "sub/cache.tmp" not in paths


def test_symlink_safety(tmp_path):
    """Test symlinks pointing outside repository root are never followed or read."""
    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    secret_file = outside / "secret.py"
    secret_file.write_text("SECRET = 'leak'\n", encoding="utf-8")

    (repo / "safe.py").write_text("OK = True\n", encoding="utf-8")
    (repo / "escape_file.py").symlink_to(secret_file)
    (repo / "escape_dir").symlink_to(outside)

    result = RepositoryScanner().scan(repo)
    paths = [f.path for f in result.files]

    assert paths == ["safe.py"]
    warning_types = {w.error_type for w in result.warnings}
    assert "SymlinkOutsideRoot" in warning_types


def test_binary_file_handling(tmp_path):
    """Test binary files are detected and excluded from Python/text parsing."""
    (tmp_path / "image.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00")
    (tmp_path / "blob.bin").write_bytes(b"header\x00binary\x00data")
    (tmp_path / "script.py").write_text("x = 1\n", encoding="utf-8")

    result = RepositoryScanner().scan(tmp_path)
    by_path = {f.path: f for f in result.files}

    assert by_path["image.png"].is_binary is True
    assert by_path["image.png"].skipped_reason == "binary"
    assert by_path["blob.bin"].is_binary is True
    assert by_path["blob.bin"].skipped_reason == "binary"
    assert by_path["script.py"].is_binary is False
    assert [m.file_path for m in result.python_modules] == ["script.py"]


def test_max_file_size_handling(tmp_path):
    """Test files exceeding max_file_size_bytes are recorded as skipped with a warning."""
    (tmp_path / "small.py").write_text("a = 1\n", encoding="utf-8")
    (tmp_path / "large.py").write_text("x = 'a' * 500\n" * 20, encoding="utf-8")

    cfg = ScanConfig(max_file_size_bytes=100)
    result = RepositoryScanner(config=cfg).scan(tmp_path)

    by_path = {f.path: f for f in result.files}
    assert by_path["small.py"].skipped_reason is None
    assert by_path["large.py"].skipped_reason == "exceeds_max_size"
    assert [m.file_path for m in result.python_modules] == ["small.py"]
    assert any(w.error_type == "FileTooLarge" and w.file_path == "large.py" for w in result.warnings)


def test_python_imports_extraction(tmp_path):
    """Test extraction of import, from-import, aliases, and relative imports."""
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "mod.py").write_text(
        "import os\n"
        "import json as j\n"
        "from typing import Dict, List as L\n"
        "from .utils import helper\n",
        encoding="utf-8",
    )

    result = RepositoryScanner().scan(tmp_path)
    assert len(result.python_modules) == 1
    mod = result.python_modules[0]
    assert mod.module_name == "pkg.mod"

    assert len(mod.imports) == 4
    assert mod.imports[0].module == "os"
    assert mod.imports[0].is_from_import is False

    assert mod.imports[1].module == "json"
    assert mod.imports[1].aliases == {"json": "j"}

    assert mod.imports[2].module == "typing"
    assert mod.imports[2].names == ["Dict", "List"]
    assert mod.imports[2].aliases == {"List": "L"}
    assert mod.imports[2].is_from_import is True

    assert mod.imports[3].module == "utils"
    assert mod.imports[3].level == 1
    assert mod.imports[3].is_from_import is True


def test_nested_classes_and_methods(tmp_path):
    """Test extraction of classes, methods, async methods, and nested classes."""
    (tmp_path / "models.py").write_text(
        "class Outer(Base):\n"
        '    """Outer doc."""\n'
        "    class Inner:\n"
        "        def inner_method(self, x: int) -> str:\n"
        "            return str(x)\n"
        "    async def fetch(self) -> None:\n"
        "        pass\n",
        encoding="utf-8",
    )

    result = RepositoryScanner().scan(tmp_path)
    mod = result.python_modules[0]
    assert len(mod.classes) == 1

    outer = mod.classes[0]
    assert outer.name == "Outer"
    assert outer.qualified_name == "Outer"
    assert outer.bases == ["Base"]
    assert outer.docstring == "Outer doc."
    assert len(outer.methods) == 1
    assert outer.methods[0].name == "fetch"
    assert outer.methods[0].is_async is True
    assert outer.methods[0].qualified_name == "Outer.fetch"

    assert len(outer.nested_classes) == 1
    inner = outer.nested_classes[0]
    assert inner.name == "Inner"
    assert inner.qualified_name == "Outer.Inner"
    assert len(inner.methods) == 1
    assert inner.methods[0].qualified_name == "Outer.Inner.inner_method"
    assert "x: int" in inner.methods[0].signature


def test_function_signatures_and_docstrings(tmp_path):
    """Test extraction of module docstring, top-level function signatures, decorators, and lines."""
    (tmp_path / "funcs.py").write_text(
        '"""Module docstring."""\n\n'
        "@staticmethod\n"
        "def compute(a: int, b: str = 'ok', *args: float, flag: bool = True) -> dict[str, int]:\n"
        '    """Compute something."""\n'
        "    return {'a': a}\n",
        encoding="utf-8",
    )

    result = RepositoryScanner().scan(tmp_path)
    mod = result.python_modules[0]
    assert mod.docstring == "Module docstring."
    assert len(mod.functions) == 1

    fn = mod.functions[0]
    assert fn.name == "compute"
    assert fn.docstring == "Compute something."
    assert fn.decorators == ["staticmethod"]
    assert fn.return_annotation == "dict[str, int]"
    assert fn.start_line == 4
    assert fn.end_line == 6
    assert "def compute(" in fn.signature
    assert "-> dict[str, int]" in fn.signature


def test_syntax_error_handling(tmp_path):
    """Test invalid Python syntax is recorded gracefully without aborting the scan."""
    (tmp_path / "broken.py").write_text("def bad(:\n    pass\n", encoding="utf-8")
    (tmp_path / "good.py").write_text("def ok():\n    return 42\n", encoding="utf-8")

    result = RepositoryScanner().scan(tmp_path)
    by_path = {m.file_path: m for m in result.python_modules}

    assert by_path["broken.py"].parse_error is not None
    assert "SyntaxError" in by_path["broken.py"].parse_error
    assert by_path["good.py"].parse_error is None
    assert len(by_path["good.py"].functions) == 1
    assert any(w.error_type == "SyntaxError" and w.file_path == "broken.py" for w in result.warnings)


def test_toml_dependency_extraction(tmp_path):
    """Test pyproject.toml parsing via tomllib."""
    (tmp_path / "pyproject.toml").write_text(
        '[project]\n'
        'name = "sample-service"\n'
        'version = "1.2.3"\n'
        'requires-python = ">=3.11"\n'
        'dependencies = [\n'
        '  "fastapi>=0.110.0",\n'
        '  "uvicorn[standard]>=0.28.0",\n'
        ']\n\n'
        '[project.optional-dependencies]\n'
        'dev = ["pytest>=8.0.0"]\n',
        encoding="utf-8",
    )

    result = RepositoryScanner().scan(tmp_path)
    assert len(result.config_files) == 1
    cfg = result.config_files[0]
    assert cfg.project_name == "sample-service"
    assert cfg.project_version == "1.2.3"
    assert cfg.requires_python == ">=3.11"

    dep_names = {d.name: d.group for d in result.dependencies}
    assert dep_names["fastapi"] == "default"
    assert dep_names["uvicorn"] == "default"
    assert dep_names["pytest"] == "optional:dev"


def test_requirements_txt_parsing(tmp_path):
    """Test requirements.txt and requirements-dev.txt parsing."""
    (tmp_path / "requirements.txt").write_text(
        "# Core deps\n"
        "-r base.txt\n"
        "Flask==3.0.0\n"
        "pydantic_settings>=2.2.0; python_version >= '3.11'\n",
        encoding="utf-8",
    )
    (tmp_path / "requirements-dev.txt").write_text("pytest>=8.1.0\n", encoding="utf-8")

    result = RepositoryScanner().scan(tmp_path)
    deps = {(d.name, d.group, d.source_file) for d in result.dependencies}

    assert ("flask", "default", "requirements.txt") in deps
    assert ("pydantic-settings", "default", "requirements.txt") in deps
    assert ("pytest", "dev", "requirements-dev.txt") in deps


def test_framework_detection_with_evidence_and_no_filename_false_positives(tmp_path):
    """Test frameworks are detected via manifest/import evidence, never unrelated filenames."""
    (tmp_path / "django_notes.md").write_text("Notes about Django.\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text(
        '[project]\n'
        'name = "demo"\n'
        'dependencies = ["fastapi>=0.110.0", "sqlalchemy>=2.0"]\n',
        encoding="utf-8",
    )
    (tmp_path / "app.py").write_text(
        "from fastapi import FastAPI\n"
        "import langgraph\n",
        encoding="utf-8",
    )

    result = RepositoryScanner().scan(tmp_path)
    fw_map = {fw.name: fw for fw in result.frameworks}

    assert "FastAPI" in fw_map
    assert fw_map["FastAPI"].confidence == "high"
    assert any("pyproject.toml" in ev for ev in fw_map["FastAPI"].evidence)
    assert any("app.py:1" in ev for ev in fw_map["FastAPI"].evidence)

    assert "SQLAlchemy" in fw_map
    assert fw_map["SQLAlchemy"].confidence == "medium"

    assert "LangGraph" in fw_map
    assert fw_map["LangGraph"].confidence == "medium"

    # Unrelated filename django_notes.md must NOT trigger Django
    assert "Django" not in fw_map


def test_deterministic_output_across_repeated_scans(tmp_path):
    """Test repeated scans of identical repository contents produce identical JSON."""
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "det"\ndependencies = ["pydantic"]\n')
    (tmp_path / "b.py").write_text("import pydantic\ndef b(): pass\n")
    (tmp_path / "a.py").write_text("def a(): pass\n")

    scanner = RepositoryScanner()
    scan1 = scanner.scan(tmp_path).model_dump_json()
    scan2 = scanner.scan(tmp_path).model_dump_json()
    assert scan1 == scan2


def test_empty_repository_handling(tmp_path):
    """Test scanning an empty directory succeeds cleanly."""
    result = RepositoryScanner().scan(tmp_path)
    assert result.root.total_files_discovered == 0
    assert result.files == []
    assert result.python_modules == []
    assert result.frameworks == []
    assert result.warnings == []


def test_unreadable_file_and_no_setup_py_execution(tmp_path):
    """Test unreadable files do not crash scan and setup.py is never executed."""
    sentinel = tmp_path / "executed.txt"
    (tmp_path / "setup.py").write_text(
        "from setuptools import setup\n"
        f"open({str(sentinel)!r}, 'w').write('EXECUTED')\n"
        "setup(name='safe-pkg', install_requires=['httpx>=0.27'])\n",
        encoding="utf-8",
    )

    locked = tmp_path / "locked.py"
    locked.write_text("x = 1\n", encoding="utf-8")
    os.chmod(locked, 0)
    try:
        result = RepositoryScanner().scan(tmp_path)
    finally:
        os.chmod(locked, stat.S_IRUSR | stat.S_IWUSR)

    # setup.py must NOT have been executed
    assert not sentinel.exists()
    assert any(d.name == "httpx" for d in result.dependencies)

    # If running as non-root, locked.py should be marked unreadable with a warning
    if os.geteuid() != 0:
        by_path = {f.path: f for f in result.files}
        assert by_path["locked.py"].skipped_reason == "unreadable"
        assert any(w.file_path == "locked.py" for w in result.warnings)


def test_toctou_symlink_swap_and_size_growth_blocked(tmp_path):
    """Test safe_read_text blocks symlink swaps outside root and post-stat size growth."""
    from app.repository_scanner.file_discovery import (
        FileSizeExceededError,
        UnsafePathError,
        safe_read_text,
    )

    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("SECRET", encoding="utf-8")

    # 1. Symlink pointing outside root must be rejected at read time
    escape_link = repo / "swap.py"
    escape_link.symlink_to(outside)
    with pytest.raises(UnsafePathError):
        safe_read_text(repo, "swap.py", max_bytes=1024, follow_symlinks=False)

    # 2. Internal symlink must also be rejected when follow_symlinks=False (O_NOFOLLOW)
    target = repo / "real.py"
    target.write_text("x = 1\n", encoding="utf-8")
    internal_link = repo / "internal_link.py"
    internal_link.symlink_to(target)
    with pytest.raises(OSError):
        safe_read_text(repo, "internal_link.py", max_bytes=1024, follow_symlinks=False)

    # 3. File exceeding max_bytes at read time raises FileSizeExceededError
    big = repo / "grew.py"
    big.write_text("x = '" + "a" * 500 + "'\n", encoding="utf-8")
    with pytest.raises(FileSizeExceededError):
        safe_read_text(repo, "grew.py", max_bytes=50, follow_symlinks=False)


def test_utf8_multibyte_file_not_classified_as_binary(tmp_path):
    """Test UTF-8 source files with multi-byte characters spanning 8KB are not flagged binary."""
    # Place a 4-byte UTF-8 emoji right across byte 8192
    prefix = "a" * 8190
    content = f'# {prefix} 🚀 café 日本語\nx = "{prefix}"\n'
    (tmp_path / "unicode_mod.py").write_text(content, encoding="utf-8")

    result = RepositoryScanner().scan(tmp_path)
    by_path = {f.path: f for f in result.files}
    assert by_path["unicode_mod.py"].is_binary is False
    assert by_path["unicode_mod.py"].skipped_reason is None
    assert len(result.python_modules) == 1


def test_nested_functions_posonly_kwonly_multiline_and_complex_annotations(tmp_path):
    """Test nested functions, qualified names, /, *, **kwargs, multiline & complex annotations."""
    (tmp_path / "complex_ast.py").write_text(
        "from typing import Any, Callable\n\n"
        "def outer(\n"
        "    pos_only: int,\n"
        "    /,\n"
        "    standard: str = 'hi',\n"
        "    *args: float,\n"
        "    kw_only: Callable[[int, str], dict[str, list[int]]],\n"
        "    **kwargs: Any,\n"
        ") -> tuple[int, str]:\n"
        "    def inner(val: int) -> int:\n"
        "        return val + 1\n"
        "    return (inner(pos_only), standard)\n",
        encoding="utf-8",
    )

    result = RepositoryScanner().scan(tmp_path)
    mod = result.python_modules[0]
    assert len(mod.functions) == 1
    outer = mod.functions[0]
    assert outer.qualified_name == "outer"
    assert "/" in outer.parameters
    assert "*args: float" in outer.parameters
    assert "**kwargs: Any" in outer.parameters
    assert "Callable[[int, str], dict[str, list[int]]]" in outer.signature
    assert outer.return_annotation == "tuple[int, str]"

    assert len(outer.nested_functions) == 1
    assert outer.nested_functions[0].name == "inner"
    assert outer.nested_functions[0].qualified_name == "outer.inner"


def test_editable_requirements_dependency_groups_and_malformed_manifests(tmp_path):
    """Test PEP 735 dependency-groups, editable requirements, and malformed TOML/JSON."""
    (tmp_path / "pyproject.toml").write_text(
        '[project]\n'
        'name = "grp-demo"\n'
        'dependencies = ["fastapi>=0.110"]\n\n'
        '[dependency-groups]\n'
        'lint = ["ruff>=0.3.0"]\n',
        encoding="utf-8",
    )
    (tmp_path / "requirements.txt").write_text(
        "-e git+https://github.com/org/custom-pkg.git#egg=custom_pkg\n"
        "uvicorn[standard]>=0.28.0  # inline comment\n",
        encoding="utf-8",
    )
    (tmp_path / "package.json").write_text("{not valid json", encoding="utf-8")

    result = RepositoryScanner().scan(tmp_path)
    deps = {(d.name, d.group) for d in result.dependencies}
    assert ("fastapi", "default") in deps
    assert ("ruff", "group:lint") in deps
    assert ("custom-pkg", "default") in deps
    assert ("uvicorn", "default") in deps
    assert any(w.file_path == "package.json" and w.stage == "config_analyzer" for w in result.warnings)


def test_framework_detection_aliases_submodules_relative_imports_and_dedup(tmp_path):
    """Test aliased/submodule imports, deduplication, and relative import non-false-positives."""
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "fastapi.py").write_text("FastAPI = object\n", encoding="utf-8")
    (tmp_path / "pkg" / "local_only.py").write_text(
        "from .fastapi import FastAPI\n",
        encoding="utf-8",
    )
    (tmp_path / "pkg" / "real.py").write_text(
        "import sqlalchemy as sa\n"
        "from sqlalchemy.orm import Session\n"
        "from pydantic.dataclasses import dataclass\n",
        encoding="utf-8",
    )

    result = RepositoryScanner().scan(tmp_path)
    fw_map = {fw.name: fw for fw in result.frameworks}

    # Relative import `from .fastapi` must NOT trigger FastAPI
    assert "FastAPI" not in fw_map
    assert "SQLAlchemy" in fw_map
    assert "Pydantic" in fw_map
    # Evidence list must not contain duplicates
    assert len(fw_map["SQLAlchemy"].evidence) == len(set(fw_map["SQLAlchemy"].evidence))


def test_lossless_import_bindings_with_repeated_names_aliases_and_dotted_imports(tmp_path):
    """Test ImportInfo.bindings preserves repeated names, aliases, dotted, and relative imports."""
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "sample.py").write_text(
        "from pkg import a, a as b\n"
        "from pkg import Calculator as C, helper\n"
        "import x.y\n"
        "import x.y as z\n"
        "from . import foo, bar as b2\n",
        encoding="utf-8",
    )

    result = RepositoryScanner().scan(tmp_path)
    assert len(result.python_modules) == 1
    imports = result.python_modules[0].imports
    assert len(imports) == 5

    # 1. from pkg import a, a as b -> lossless ordered bindings
    imp0 = imports[0]
    assert imp0.module == "pkg"
    assert imp0.is_from_import is True
    assert [(b.binding_ordinal, b.imported_name, b.local_alias) for b in imp0.bindings] == [
        (0, "a", None),
        (1, "a", "b"),
    ]

    # 2. from pkg import Calculator as C, helper
    imp1 = imports[1]
    assert [(b.binding_ordinal, b.imported_name, b.local_alias) for b in imp1.bindings] == [
        (0, "Calculator", "C"),
        (1, "helper", None),
    ]

    # 3. import x.y
    imp2 = imports[2]
    assert imp2.module == "x.y"
    assert imp2.is_from_import is False
    assert [(b.binding_ordinal, b.imported_name, b.local_alias) for b in imp2.bindings] == [
        (0, "x.y", None),
    ]

    # 4. import x.y as z
    imp3 = imports[3]
    assert imp3.module == "x.y"
    assert [(b.binding_ordinal, b.imported_name, b.local_alias) for b in imp3.bindings] == [
        (0, "x.y", "z"),
    ]

    # 5. from . import foo, bar as b2
    imp4 = imports[4]
    assert imp4.module == ""
    assert imp4.level == 1
    assert imp4.is_from_import is True
    assert [(b.binding_ordinal, b.imported_name, b.local_alias) for b in imp4.bindings] == [
        (0, "foo", None),
        (1, "bar", "b2"),
    ]


def test_statement_level_import_preservation_and_source_order(tmp_path):
    """Test each ast.Import produces one ImportInfo with ordered bindings and source order."""
    (tmp_path / "stmt_order.py").write_text(
        "import z, a\n"
        "import pkg.one, pkg.two as two\n"
        "import x, x as y\n"
        "import z; import a\n",
        encoding="utf-8",
    )

    result = RepositoryScanner().scan(tmp_path)
    imports = result.python_modules[0].imports
    assert len(imports) == 5

    # 1. import z, a -> single ImportInfo preserving source order (z then a)
    assert imports[0].module == "z"
    assert imports[0].names == ["z", "a"]
    assert [(b.binding_ordinal, b.imported_name, b.local_alias) for b in imports[0].bindings] == [
        (0, "z", None),
        (1, "a", None),
    ]

    # 2. import pkg.one, pkg.two as two
    assert imports[1].names == ["pkg.one", "pkg.two"]
    assert imports[1].aliases == {"pkg.two": "two"}
    assert [(b.binding_ordinal, b.imported_name, b.local_alias) for b in imports[1].bindings] == [
        (0, "pkg.one", None),
        (1, "pkg.two", "two"),
    ]

    # 3. import x, x as y -> repeated imported name preserved without loss
    assert imports[2].names == ["x", "x"]
    assert [(b.binding_ordinal, b.imported_name, b.local_alias) for b in imports[2].bindings] == [
        (0, "x", None),
        (1, "x", "y"),
    ]

    # 4 & 5. import z; import a -> same line preserves col_offset source order (z before a)
    assert imports[3].line_number == 4
    assert imports[3].bindings[0].imported_name == "z"
    assert imports[4].line_number == 4
    assert imports[4].bindings[0].imported_name == "a"
