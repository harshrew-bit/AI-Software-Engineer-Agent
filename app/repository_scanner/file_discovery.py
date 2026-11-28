"""Safe, deterministic recursive file discovery with .gitignore and symlink guards."""

from __future__ import annotations

import fnmatch
import os
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Dict, List, Optional, Sequence, Tuple

from app.repository_scanner.models import DiscoveredFile, ScanConfig, ScanWarning

BINARY_EXTENSIONS = frozenset({
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico", ".webp", ".svgz",
    ".pdf", ".zip", ".tar", ".gz", ".bz2", ".xz", ".7z", ".rar",
    ".whl", ".egg", ".so", ".dylib", ".dll", ".exe", ".bin", ".o", ".a",
    ".pyc", ".pyo", ".pyd", ".class", ".jar",
    ".db", ".sqlite", ".sqlite3",
    ".woff", ".woff2", ".ttf", ".otf", ".eot",
    ".mp3", ".mp4", ".wav", ".avi", ".mov",
})

EXTENSION_LANGUAGE_MAP: Dict[str, str] = {
    ".py": "Python",
    ".pyi": "Python",
    ".js": "JavaScript",
    ".jsx": "JavaScript",
    ".mjs": "JavaScript",
    ".cjs": "JavaScript",
    ".ts": "TypeScript",
    ".tsx": "TypeScript",
    ".rs": "Rust",
    ".go": "Go",
    ".java": "Java",
    ".kt": "Kotlin",
    ".rb": "Ruby",
    ".php": "PHP",
    ".c": "C",
    ".h": "C",
    ".cpp": "C++",
    ".hpp": "C++",
    ".cs": "C#",
    ".sh": "Shell",
    ".bash": "Shell",
    ".zsh": "Shell",
    ".sql": "SQL",
    ".html": "HTML",
    ".css": "CSS",
    ".scss": "SCSS",
    ".json": "JSON",
    ".toml": "TOML",
    ".yaml": "YAML",
    ".yml": "YAML",
    ".md": "Markdown",
    ".rst": "reStructuredText",
    ".txt": "Text",
    ".xml": "XML",
    ".ini": "INI",
    ".cfg": "INI",
}


@dataclass(frozen=True)
class _GitignoreRule:
    """Single parsed .gitignore rule scoped to a base relative POSIX directory."""

    base_dir: str
    pattern: str
    negated: bool
    dir_only: bool
    anchored: bool
    has_slash: bool


def _parse_gitignore_file(gitignore_path: Path, base_dir: str) -> List[_GitignoreRule]:
    """Parse a .gitignore file into structured rules without external dependencies."""
    rules: List[_GitignoreRule] = []
    try:
        raw_lines = gitignore_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return rules

    for raw_line in raw_lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        negated = False
        if line.startswith("!"):
            negated = True
            line = line[1:]
            if not line:
                continue

        dir_only = line.endswith("/")
        if dir_only:
            line = line.rstrip("/")
            if not line:
                continue

        anchored = line.startswith("/")
        if anchored:
            line = line.lstrip("/")

        if line.startswith("**/"):
            line = line[3:]
            anchored = False

        has_slash = "/" in line
        rules.append(
            _GitignoreRule(
                base_dir=base_dir,
                pattern=line,
                negated=negated,
                dir_only=dir_only,
                anchored=anchored,
                has_slash=has_slash,
            )
        )
    return rules


def _rule_matches(rule: _GitignoreRule, rel_posix: str, is_dir: bool) -> bool:
    """Check whether a single .gitignore rule matches a relative POSIX path."""
    if rule.dir_only and not is_dir:
        return False

    if rule.base_dir:
        prefix = f"{rule.base_dir}/"
        if not rel_posix.startswith(prefix):
            return False
        scoped_path = rel_posix[len(prefix):]
    else:
        scoped_path = rel_posix

    if not scoped_path:
        return False

    if rule.anchored or rule.has_slash:
        if fnmatch.fnmatch(scoped_path, rule.pattern):
            return True
        if rule.dir_only and fnmatch.fnmatch(scoped_path, f"{rule.pattern}/*"):
            return True
        return False

    basename = scoped_path.rsplit("/", 1)[-1]
    return fnmatch.fnmatch(basename, rule.pattern)


def _is_ignored_by_rules(
    rules: Sequence[_GitignoreRule],
    rel_posix: str,
    is_dir: bool,
) -> bool:
    """Evaluate ordered .gitignore rules (last matching rule wins)."""
    ignored = False
    for rule in rules:
        if _rule_matches(rule, rel_posix, is_dir):
            ignored = not rule.negated
    return ignored


def _detect_language(rel_posix: str, extension: str) -> Optional[str]:
    """Infer language from file extension or well-known filename."""
    if extension in EXTENSION_LANGUAGE_MAP:
        return EXTENSION_LANGUAGE_MAP[extension]
    name = PurePosixPath(rel_posix).name
    if name in ("Dockerfile", "Containerfile"):
        return "Docker"
    if name == "Makefile":
        return "Makefile"
    if name in ("Pipfile",):
        return "TOML"
    return None


def _is_test_file(rel_posix: str) -> bool:
    """Heuristically identify test files by path and naming convention."""
    posix = PurePosixPath(rel_posix)
    name = posix.name
    parts = posix.parts
    if name.startswith("test_") and name.endswith(".py"):
        return True
    if name.endswith("_test.py"):
        return True
    if any(p in ("tests", "test") for p in parts[:-1]) and name.endswith(".py"):
        if name != "__init__.py" and name != "conftest.py":
            return True
    if name.endswith((".test.ts", ".test.tsx", ".test.js", ".test.jsx", ".spec.ts", ".spec.js")):
        return True
    return False


class UnsafePathError(OSError):
    """Raised when a path resolves outside the repository root or violates symlink policy."""


class FileSizeExceededError(OSError):
    """Raised when a file exceeds the configured maximum byte size at read time."""


def safe_read_bytes(
    repo_root: Path,
    rel_posix: str,
    max_bytes: int,
    follow_symlinks: bool = False,
) -> bytes:
    """Safely read up to max_bytes from a path inside repo_root, guarding against TOCTOU."""
    resolved_root = repo_root.resolve()
    candidate = resolved_root / rel_posix
    real_target = Path(os.path.realpath(candidate))
    if not real_target.is_relative_to(resolved_root):
        raise UnsafePathError(
            f"Path '{rel_posix}' resolves outside repository root: {real_target}"
        )

    flags = os.O_RDONLY
    if not follow_symlinks and hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW

    fd = os.open(candidate, flags)
    try:
        st = os.fstat(fd)
        if st.st_size > max_bytes:
            raise FileSizeExceededError(
                f"File size ({st.st_size} bytes) exceeds max_file_size_bytes ({max_bytes} bytes)"
            )
        with os.fdopen(fd, "rb") as fh:
            fd = -1  # fdopen owns fd now
            data = fh.read(max_bytes + 1)
    finally:
        if fd != -1:
            os.close(fd)

    if len(data) > max_bytes:
        raise FileSizeExceededError(
            f"File content exceeds max_file_size_bytes ({max_bytes} bytes)"
        )
    return data


def safe_read_text(
    repo_root: Path,
    rel_posix: str,
    max_bytes: int,
    follow_symlinks: bool = False,
) -> str:
    """Safely read UTF-8 text from a path inside repo_root with size and symlink guards."""
    raw = safe_read_bytes(
        repo_root=repo_root,
        rel_posix=rel_posix,
        max_bytes=max_bytes,
        follow_symlinks=follow_symlinks,
    )
    return raw.decode("utf-8", errors="replace")


def _is_binary_file(
    repo_root: Path,
    rel_posix: str,
    extension: str,
    follow_symlinks: bool = False,
) -> bool:
    """Determine if a file is binary by extension or inspecting its first 8 KB."""
    if extension in BINARY_EXTENSIONS:
        return True

    resolved_root = repo_root.resolve()
    candidate = resolved_root / rel_posix
    real_target = Path(os.path.realpath(candidate))
    if not real_target.is_relative_to(resolved_root):
        raise UnsafePathError(
            f"Path '{rel_posix}' resolves outside repository root: {real_target}"
        )

    flags = os.O_RDONLY
    if not follow_symlinks and hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW

    fd = os.open(candidate, flags)
    try:
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            chunk = fh.read(8192)
    finally:
        if fd != -1:
            os.close(fd)

    if not chunk:
        return False

    if b"\x00" in chunk:
        return True

    # Try UTF-8 decoding; trim up to 3 trailing bytes in case chunk split a multi-byte char.
    for trim in range(0, min(4, len(chunk))):
        candidate_bytes = chunk if trim == 0 else chunk[:-trim]
        try:
            candidate_bytes.decode("utf-8")
            return False
        except UnicodeDecodeError:
            continue
    return True


def discover_files(
    repo_root: Path,
    config: Optional[ScanConfig] = None,
) -> Tuple[List[DiscoveredFile], List[ScanWarning]]:
    """Deterministically discover files inside repo_root with safety guards."""
    cfg = config or ScanConfig()
    resolved_root = repo_root.resolve()
    excluded_set = set(cfg.excluded_dirs)

    discovered: List[DiscoveredFile] = []
    warnings: List[ScanWarning] = []
    rules_by_dir: Dict[str, List[_GitignoreRule]] = {}
    visited_real_dirs = {resolved_root}

    for current_root, dirs, files in os.walk(resolved_root, topdown=True, followlinks=False):
        current_path = Path(current_root)
        try:
            rel_dir = current_path.relative_to(resolved_root).as_posix()
        except ValueError:
            dirs[:] = []
            continue

        if rel_dir == ".":
            rel_dir = ""

        # Inherit parent .gitignore rules and append current directory's .gitignore
        parent_rel = "" if not rel_dir else (rel_dir.rsplit("/", 1)[0] if "/" in rel_dir else "")
        active_rules: List[_GitignoreRule] = list(rules_by_dir.get(parent_rel, []))
        if cfg.respect_gitignore:
            gitignore_path = current_path / ".gitignore"
            if gitignore_path.is_file() and not gitignore_path.is_symlink():
                active_rules.extend(_parse_gitignore_file(gitignore_path, rel_dir))
        rules_by_dir[rel_dir] = active_rules

        # Filter and sort subdirectories deterministically
        kept_dirs: List[str] = []
        for d in sorted(dirs):
            if d in excluded_set or d.endswith(".egg-info"):
                continue

            dir_path = current_path / d
            rel_subdir = f"{rel_dir}/{d}" if rel_dir else d

            if dir_path.is_symlink():
                real_dir = Path(os.path.realpath(dir_path))
                if not real_dir.is_relative_to(resolved_root):
                    warnings.append(
                        ScanWarning(
                            file_path=rel_subdir,
                            stage="file_discovery",
                            error_type="SymlinkOutsideRoot",
                            message=f"Skipped directory symlink pointing outside repository root: {real_dir}",
                        )
                    )
                    continue
                if not cfg.follow_symlinks:
                    warnings.append(
                        ScanWarning(
                            file_path=rel_subdir,
                            stage="file_discovery",
                            error_type="SymlinkSkipped",
                            message="Skipped directory symlink (follow_symlinks=False).",
                        )
                    )
                    continue
                if real_dir in visited_real_dirs:
                    continue
                visited_real_dirs.add(real_dir)

            if cfg.respect_gitignore and _is_ignored_by_rules(active_rules, rel_subdir, is_dir=True):
                continue

            kept_dirs.append(d)

        dirs[:] = kept_dirs

        # Process files in sorted order
        for filename in sorted(files):
            file_path = current_path / filename
            rel_file = f"{rel_dir}/{filename}" if rel_dir else filename

            if file_path.is_symlink():
                real_file = Path(os.path.realpath(file_path))
                if not real_file.is_relative_to(resolved_root):
                    warnings.append(
                        ScanWarning(
                            file_path=rel_file,
                            stage="file_discovery",
                            error_type="SymlinkOutsideRoot",
                            message=f"Skipped file symlink pointing outside repository root: {real_file}",
                        )
                    )
                    continue
                if not cfg.follow_symlinks:
                    warnings.append(
                        ScanWarning(
                            file_path=rel_file,
                            stage="file_discovery",
                            error_type="SymlinkSkipped",
                            message="Skipped file symlink (follow_symlinks=False).",
                        )
                    )
                    continue

            if cfg.respect_gitignore and _is_ignored_by_rules(active_rules, rel_file, is_dir=False):
                continue

            try:
                stat_res = file_path.stat()
                size_bytes = stat_res.st_size
            except OSError as exc:
                warnings.append(
                    ScanWarning(
                        file_path=rel_file,
                        stage="file_discovery",
                        error_type=type(exc).__name__,
                        message=f"Unable to stat file: {exc}",
                    )
                )
                discovered.append(
                    DiscoveredFile(
                        path=rel_file,
                        size_bytes=0,
                        extension=file_path.suffix.lower(),
                        skipped_reason="unreadable",
                    )
                )
                continue

            ext = file_path.suffix.lower()
            language = _detect_language(rel_file, ext)
            is_test = _is_test_file(rel_file)

            if size_bytes > cfg.max_file_size_bytes:
                warnings.append(
                    ScanWarning(
                        file_path=rel_file,
                        stage="file_discovery",
                        error_type="FileTooLarge",
                        message=(
                            f"File size ({size_bytes} bytes) exceeds max_file_size_bytes "
                            f"({cfg.max_file_size_bytes} bytes); skipped content parsing."
                        ),
                    )
                )
                discovered.append(
                    DiscoveredFile(
                        path=rel_file,
                        size_bytes=size_bytes,
                        extension=ext,
                        language=language,
                        is_test_file=is_test,
                        skipped_reason="exceeds_max_size",
                    )
                )
                continue

            try:
                is_binary = _is_binary_file(
                    resolved_root, rel_file, ext, follow_symlinks=cfg.follow_symlinks
                )
            except OSError as exc:
                warnings.append(
                    ScanWarning(
                        file_path=rel_file,
                        stage="file_discovery",
                        error_type=type(exc).__name__,
                        message=f"Unable to read file: {exc}",
                    )
                )
                discovered.append(
                    DiscoveredFile(
                        path=rel_file,
                        size_bytes=size_bytes,
                        extension=ext,
                        language=language,
                        is_test_file=is_test,
                        skipped_reason="unreadable",
                    )
                )
                continue

            discovered.append(
                DiscoveredFile(
                    path=rel_file,
                    size_bytes=size_bytes,
                    extension=ext,
                    language=language,
                    is_binary=is_binary,
                    is_test_file=is_test,
                    skipped_reason="binary" if is_binary else None,
                )
            )

    discovered.sort(key=lambda item: item.path)
    return discovered, warnings
