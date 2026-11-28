"""Safe, deterministic recursive file discovery with .gitignore and symlink guards."""

from __future__ import annotations

import fnmatch
import os
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Dict, List, Optional, Sequence, Tuple

from app.repository_scanner.models import DiscoveredFile, ScanConfig, ScanFileIdentity, ScanWarning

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


def _stat_tuple(st: os.stat_result) -> Tuple[int, int, int, int, int]:
    """Return canonical (st_dev, st_ino, st_size, st_mtime_ns, st_ctime_ns) tuple."""
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _identity_from_stat(st: os.stat_result) -> ScanFileIdentity:
    """Build ScanFileIdentity from an os.stat_result."""
    return ScanFileIdentity(
        st_dev=st.st_dev,
        st_ino=st.st_ino,
        size_bytes=st.st_size,
        st_mtime_ns=st.st_mtime_ns,
        st_ctime_ns=st.st_ctime_ns,
    )


def _open_safe_fd(
    repo_root: Path,
    rel_posix: str,
    follow_symlinks: bool = False,
) -> int:
    """Safely open a read-only file descriptor inside repo_root with symlink guards."""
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

    return os.open(candidate, flags)


def safe_stat_file(
    repo_root: Path,
    rel_posix: str,
    follow_symlinks: bool = False,
) -> os.stat_result:
    """Safely stat a file inside repo_root using an open file descriptor."""
    fd = _open_safe_fd(repo_root=repo_root, rel_posix=rel_posix, follow_symlinks=follow_symlinks)
    try:
        return os.fstat(fd)
    finally:
        os.close(fd)


def safe_read_bytes_with_stat(
    repo_root: Path,
    rel_posix: str,
    max_bytes: int,
    follow_symlinks: bool = False,
) -> Tuple[bytes, os.stat_result, os.stat_result]:
    """Safely read up to max_bytes from repo_root, returning (data, st_before, st_after)."""
    fd = _open_safe_fd(repo_root=repo_root, rel_posix=rel_posix, follow_symlinks=follow_symlinks)
    try:
        st_before = os.fstat(fd)
        if st_before.st_size > max_bytes:
            raise FileSizeExceededError(
                f"File size ({st_before.st_size} bytes) exceeds max_file_size_bytes ({max_bytes} bytes)"
            )
        with os.fdopen(fd, "rb") as fh:
            fd = -1  # fdopen owns fd now
            data = fh.read(max_bytes + 1)
            st_after = os.fstat(fh.fileno())
    finally:
        if fd != -1:
            os.close(fd)

    if len(data) > max_bytes:
        raise FileSizeExceededError(
            f"File content exceeds max_file_size_bytes ({max_bytes} bytes)"
        )
    return data, st_before, st_after


def safe_read_bytes(
    repo_root: Path,
    rel_posix: str,
    max_bytes: int,
    follow_symlinks: bool = False,
) -> bytes:
    """Safely read up to max_bytes from a path inside repo_root, guarding against TOCTOU."""
    data, _, _ = safe_read_bytes_with_stat(
        repo_root=repo_root,
        rel_posix=rel_posix,
        max_bytes=max_bytes,
        follow_symlinks=follow_symlinks,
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


def _is_binary_chunk(chunk: bytes) -> bool:
    """Determine if a leading byte chunk represents binary content."""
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


def _inspect_discovered_file(
    repo_root: Path,
    rel_posix: str,
    extension: str,
    max_bytes: int,
    follow_symlinks: bool = False,
) -> Tuple[int, bool, Optional[str], ScanFileIdentity]:
    """Inspect a file using a single safely opened descriptor with before/after fstat checks."""
    fd = _open_safe_fd(repo_root=repo_root, rel_posix=rel_posix, follow_symlinks=follow_symlinks)
    try:
        st_before = os.fstat(fd)
        size_bytes = st_before.st_size
        if size_bytes > max_bytes:
            return size_bytes, False, "exceeds_max_size", _identity_from_stat(st_before)

        if extension in BINARY_EXTENSIONS:
            return size_bytes, True, "binary", _identity_from_stat(st_before)

        with os.fdopen(fd, "rb") as fh:
            fd = -1  # fdopen owns fd now
            chunk = fh.read(8192)
            st_after = os.fstat(fh.fileno())
    finally:
        if fd != -1:
            os.close(fd)

    if _stat_tuple(st_before) != _stat_tuple(st_after):
        raise OSError(f"File '{rel_posix}' identity changed during discovery read")

    is_binary = _is_binary_chunk(chunk)
    return size_bytes, is_binary, ("binary" if is_binary else None), _identity_from_stat(st_before)


def discover_files(
    repo_root: Path,
    config: Optional[ScanConfig] = None,
    out_identities: Optional[Dict[str, ScanFileIdentity]] = None,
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

            ext = file_path.suffix.lower()
            language = _detect_language(rel_file, ext)
            is_test = _is_test_file(rel_file)

            try:
                size_bytes, is_binary, skipped_reason, identity = _inspect_discovered_file(
                    resolved_root,
                    rel_file,
                    ext,
                    max_bytes=cfg.max_file_size_bytes,
                    follow_symlinks=cfg.follow_symlinks,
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
                        size_bytes=0,
                        extension=ext,
                        language=language,
                        is_test_file=is_test,
                        skipped_reason="unreadable",
                    )
                )
                continue

            if out_identities is not None:
                out_identities[rel_file] = identity

            if skipped_reason == "exceeds_max_size":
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
                    is_binary=is_binary,
                    is_test_file=is_test,
                    skipped_reason=skipped_reason,
                )
            )

    discovered.sort(key=lambda item: item.path)
    return discovered, warnings
