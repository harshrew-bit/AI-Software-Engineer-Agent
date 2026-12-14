"""Git Workspace Manager for isolated repository operations."""

import asyncio
import base64
import ipaddress
import logging
import os
import re
import shutil
import signal
import socket
import stat
import subprocess
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urlsplit
import git
from git import Repo

from app.config import get_settings
from app.config.settings import Settings

logger = logging.getLogger(__name__)


class GitWorkspaceError(Exception):
    """Exception raised for errors during Git workspace management."""
    pass


_MAX_GIT_CONFIG_BYTES = 262_144
DEFAULT_GIT_LOCAL_TIMEOUT_SECONDS = 30.0
DEFAULT_GIT_REMOTE_TIMEOUT_SECONDS = 120.0
_SAFE_GIT_CONFIG_ARGS: Tuple[str, ...] = (
    "-c", "core.hooksPath=/dev/null",
    "-c", "core.fsmonitor=false",
    "-c", "diff.external=",
    "-c", "core.sshCommand=/bin/false",
    "-c", "credential.helper=",
    "-c", "init.templateDir=",
)
_CORE_ALLOWED_KEYS = frozenset({
    "repositoryformatversion",
    "filemode",
    "bare",
    "logallrefupdates",
    "ignorecase",
    "precomposeunicode",
    "autocrlf",
    "symlinks",
})
_REMOTE_ORIGIN_ALLOWED_KEYS = frozenset({"url", "fetch"})
_BRANCH_ALLOWED_KEYS = frozenset({"remote", "merge", "vscode-merge-base"})
_USER_ALLOWED_KEYS = frozenset({"name", "email"})
_INIT_ALLOWED_KEYS = frozenset({"defaultbranch"})

_SECTION_RE = re.compile(r'^\[([A-Za-z0-9-]+)(?:\s+"([^"\\]+)"|\.([A-Za-z0-9-]+))?\]$')
_KEY_RE = re.compile(r'^([A-Za-z][A-Za-z0-9-]*)\s*=\s*(.*)$')
_REMOTE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SCP_STYLE_RE = re.compile(r"^[^/\\]+@[^/\\]+:.*$")


def _build_safe_git_env(
    workspace_path: Optional[Path] = None,
    *,
    pin_repo_paths: bool = True,
) -> Dict[str, str]:
    """Construct a minimal, controlled environment for host-side Git subprocesses."""
    env: Dict[str, str] = {}
    for key in ("PATH", "LANG", "LC_ALL", "TMPDIR"):
        val = os.environ.get(key)
        if val is not None:
            env[key] = val

    env.update({
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_SYSTEM": "/dev/null",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_TEMPLATE_DIR": "",
    })
    if pin_repo_paths and workspace_path is not None:
        resolved = workspace_path.resolve()
        env["GIT_DIR"] = str(resolved / ".git")
        env["GIT_WORK_TREE"] = str(resolved)
    return env


def _strip_unquoted_comment_and_check_quotes(value: str) -> str:
    """Strip trailing unquoted comments and reject unclosed quotes or ambiguous escapes."""
    in_quotes = False
    escaped = False
    out_chars: List[str] = []
    for ch in value:
        if escaped:
            out_chars.append(ch)
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            out_chars.append(ch)
            continue
        if ch == '"':
            in_quotes = not in_quotes
            out_chars.append(ch)
            continue
        if not in_quotes and ch in ("#", ";"):
            break
        out_chars.append(ch)
    if escaped or in_quotes:
        raise GitWorkspaceError("Malformed or unclosed quote/escape in .git/config value")
    cleaned = "".join(out_chars).strip()
    if len(cleaned) >= 2 and cleaned[0] == '"' and cleaned[-1] == '"':
        cleaned = cleaned[1:-1]
    return cleaned


def _assert_safe_repo_git_config(workspace_path: Path) -> None:
    """Atomically open and validate .git/config against a strict allowlist without running git."""
    resolved_ws = workspace_path.resolve()
    git_dir = resolved_ws / ".git"
    try:
        git_st = os.lstat(git_dir)
    except OSError as exc:
        raise GitWorkspaceError(f"Failed inspecting .git directory: {exc}") from exc

    if stat.S_ISLNK(git_st.st_mode) or not stat.S_ISDIR(git_st.st_mode):
        raise GitWorkspaceError(".git must be a real directory, not a symlink or file")

    config_path = git_dir / "config"
    open_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(config_path, open_flags)
    except OSError as exc:
        raise GitWorkspaceError(f"Cannot safely open .git/config: {exc}") from exc

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise GitWorkspaceError(".git/config must be a regular file")
        if st.st_size > _MAX_GIT_CONFIG_BYTES:
            raise GitWorkspaceError(".git/config exceeds maximum allowed size")
        with os.fdopen(fd, "rb") as fp:
            fd = -1
            raw = fp.read(_MAX_GIT_CONFIG_BYTES + 1)
    finally:
        if fd >= 0:
            os.close(fd)

    if len(raw) > _MAX_GIT_CONFIG_BYTES:
        raise GitWorkspaceError(".git/config exceeds maximum allowed size")
    if b"\x00" in raw:
        raise GitWorkspaceError(".git/config contains NUL bytes")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise GitWorkspaceError(".git/config is not valid UTF-8") from exc

    current_section: Optional[Tuple[str, Optional[str]]] = None
    seen_singletons: Set[Tuple[str, Optional[str], str]] = set()

    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped[0] in ("#", ";"):
            continue
        if stripped.endswith("\\"):
            raise GitWorkspaceError(
                f"Unsupported line continuation in .git/config at line {lineno}"
            )

        if stripped.startswith("["):
            sec_match = _SECTION_RE.match(stripped)
            if not sec_match:
                raise GitWorkspaceError(
                    f"Malformed or unsupported section header in .git/config at line {lineno}"
                )
            sec_name = sec_match.group(1).lower()
            sub_name = sec_match.group(2) if sec_match.group(2) is not None else sec_match.group(3)
            if sec_name in ("core", "init"):
                if sub_name is not None:
                    raise GitWorkspaceError(f"Unexpected subsection in [{sec_name}] at line {lineno}")
            elif sec_name == "remote":
                if sub_name != "origin":
                    raise GitWorkspaceError(f"Unsupported remote section [{sec_name} {sub_name!r}]")
            elif sec_name in ("branch", "user"):
                if sec_name == "branch" and not sub_name:
                    raise GitWorkspaceError(f"Malformed [branch] header at line {lineno}")
            else:
                raise GitWorkspaceError(
                    f"Disallowed section [{sec_name}] in .git/config at line {lineno}"
                )
            current_section = (sec_name, sub_name)
            continue

        if current_section is None:
            raise GitWorkspaceError(f"Option outside section in .git/config at line {lineno}")

        key_match = _KEY_RE.match(stripped)
        if not key_match:
            raise GitWorkspaceError(f"Malformed config entry in .git/config at line {lineno}")

        key_lower = key_match.group(1).lower()
        val_clean = _strip_unquoted_comment_and_check_quotes(key_match.group(2))
        sec_name, sub_name = current_section

        allowed = {
            "core": _CORE_ALLOWED_KEYS,
            "remote": _REMOTE_ORIGIN_ALLOWED_KEYS,
            "branch": _BRANCH_ALLOWED_KEYS,
            "user": _USER_ALLOWED_KEYS,
            "init": _INIT_ALLOWED_KEYS,
        }[sec_name]
        if key_lower not in allowed:
            raise GitWorkspaceError(
                f"Disallowed git config key '{sec_name}.{key_lower}' at line {lineno}"
            )

        if (sec_name, sub_name, key_lower) == ("remote", "origin", "fetch"):
            if not val_clean or ":" not in val_clean or any(c.isspace() for c in val_clean):
                raise GitWorkspaceError(f"Invalid remote.origin.fetch refspec at line {lineno}")
        else:
            singleton_id = (sec_name, sub_name, key_lower)
            if singleton_id in seen_singletons:
                raise GitWorkspaceError(
                    f"Duplicate git config key '{sec_name}.{key_lower}' at line {lineno}"
                )
            seen_singletons.add(singleton_id)


def _is_prohibited_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True if an IP address is private, loopback, link-local, or otherwise non-public."""
    if (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
        or not ip_obj.is_global
    ):
        return True
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        return _is_prohibited_ip(ip_obj.ipv4_mapped)
    return False


def validate_git_ref_name(ref_name: str, *, kind: str = "branch") -> str:
    """Validate a Git branch/ref name using strict syntax checks and git check-ref-format."""
    if not isinstance(ref_name, str) or not ref_name:
        raise GitWorkspaceError(f"Invalid Git {kind} name: must be a non-empty string")
    if ref_name.startswith("-"):
        raise GitWorkspaceError(f"Invalid Git {kind} name: cannot start with '-'")
    if ref_name == "@":
        raise GitWorkspaceError(f"Invalid Git {kind} name: '@' is not permitted")
    if len(ref_name) > 255:
        raise GitWorkspaceError(f"Invalid Git {kind} name: exceeds maximum length")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F or ch.isspace() for ch in ref_name):
        raise GitWorkspaceError(f"Invalid Git {kind} name: contains whitespace or control characters")
    if any(ch in ref_name for ch in ("~", "^", ":", "?", "*", "[", "\\")):
        raise GitWorkspaceError(f"Invalid Git {kind} name: contains forbidden characters")
    if ".." in ref_name or "@{" in ref_name:
        raise GitWorkspaceError(f"Invalid Git {kind} name: contains '..' or '@{{'")
    if ref_name.startswith("/") or ref_name.endswith("/") or "//" in ref_name:
        raise GitWorkspaceError(f"Invalid Git {kind} name: invalid '/' placement")
    if ref_name.endswith("."):
        raise GitWorkspaceError(f"Invalid Git {kind} name: cannot end with '.'")
    for part in ref_name.split("/"):
        if not part or part.startswith(".") or part.endswith(".lock"):
            raise GitWorkspaceError(
                f"Invalid Git {kind} name: component {part!r} violates Git ref rules"
            )

    proc = subprocess.run(
        ["git", *_SAFE_GIT_CONFIG_ARGS, "check-ref-format", "--branch", ref_name],
        env=_build_safe_git_env(pin_repo_paths=False),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise GitWorkspaceError(f"Invalid Git {kind} name: {ref_name!r}")
    return ref_name


def validate_workspace_containment(workspace_path: Path, workspaces_root: Path) -> Path:
    """Ensure workspace_path is a real directory strictly inside workspaces_root without symlink escapes."""
    raw_ws = os.fspath(workspace_path)
    if not raw_ws or not raw_ws.strip() or "\x00" in raw_ws:
        raise GitWorkspaceError("Workspace path must be a non-empty path")

    ws_root_abs = Path(os.path.abspath(os.fspath(workspaces_root)))
    ws_root = ws_root_abs.resolve(strict=False)
    ws_abs = Path(os.path.abspath(raw_ws))

    # Derive relative path against either the raw or canonically resolved workspaces_root
    # so OS-level symlinked parents (e.g., /tmp -> /private/tmp on macOS) work reliably.
    probe_base: Optional[Path] = None
    rel_parts: Tuple[str, ...] = ()
    for candidate_base in (ws_root_abs, ws_root):
        if ws_abs == candidate_base:
            raise GitWorkspaceError(
                f"Workspace path '{ws_abs}' cannot equal configured workspaces_root '{ws_root}'"
            )
        try:
            rel_parts = ws_abs.relative_to(candidate_base).parts
            probe_base = candidate_base
            break
        except ValueError:
            continue

    if probe_base is None:
        raise GitWorkspaceError(
            f"Workspace path '{ws_abs}' is outside configured workspaces_root '{ws_root}'"
        )

    probe = probe_base
    for part in rel_parts:
        probe = probe / part
        try:
            st = os.lstat(probe)
        except FileNotFoundError:
            break
        except OSError as exc:
            raise GitWorkspaceError(f"Failed inspecting workspace path '{probe}': {exc}") from exc
        if stat.S_ISLNK(st.st_mode):
            raise GitWorkspaceError(
                f"Workspace path contains symlink component '{probe}'"
            )

    ws_resolved = ws_abs.resolve(strict=False)
    if ws_resolved == ws_root or not ws_resolved.is_relative_to(ws_root):
        raise GitWorkspaceError(
            f"Workspace path '{ws_resolved}' is outside configured workspaces_root '{ws_root}'"
        )
    if ws_abs.exists():
        st = os.lstat(ws_abs)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            raise GitWorkspaceError(
                f"Workspace path '{ws_abs}' must be a real directory"
            )
    return ws_resolved


def _normalize_repo_url(url: str, *, allow_http: bool = True) -> Tuple[str, str, str]:
    """Parse and normalize a repository URL into (scheme, hostname, normalized_path)."""
    if not isinstance(url, str):
        raise GitWorkspaceError("Repository URL must be a string")
    raw = url.strip()
    if not raw or "\x00" in raw or any(ch.isspace() for ch in raw):
        raise GitWorkspaceError("Repository URL must be a non-empty URL without whitespace")
    if raw.startswith("-"):
        raise GitWorkspaceError("Repository URL cannot start with '-'")
    if _SCP_STYLE_RE.match(raw):
        raise GitWorkspaceError("SCP-style Git URLs are not permitted")

    try:
        parsed = urlsplit(raw)
    except ValueError as exc:
        raise GitWorkspaceError(f"Malformed repository URL: {url!r}") from exc

    if parsed.username or parsed.password:
        raise GitWorkspaceError("Remote URL must not contain embedded credentials")
    if parsed.query or parsed.fragment:
        raise GitWorkspaceError("Remote URL must not contain query or fragment components")

    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower().rstrip(".")
    allowed_schemes = ("https", "http") if allow_http else ("https",)
    if scheme not in allowed_schemes or not host:
        raise GitWorkspaceError(f"Unsupported or invalid remote URL scheme/host: {url!r}")

    try:
        port = parsed.port
    except ValueError as exc:
        raise GitWorkspaceError(f"Invalid port in remote URL: {url!r}") from exc
    if port is not None:
        expected_port = 443 if scheme == "https" else 80
        if port != expected_port:
            raise GitWorkspaceError(
                f"Non-standard port {port} is not permitted for {scheme.upper()} repository URLs"
            )

    path = parsed.path.strip("/")
    if ".." in path.split("/"):
        raise GitWorkspaceError("Remote URL path contains invalid '..' segment")
    if path.endswith(".git"):
        path = path[:-4]
    if not path:
        raise GitWorkspaceError("Remote URL must specify a repository path")
    return scheme, host, path


def _validate_local_repository_path(repository_url: str, settings: Settings) -> Path:
    """Validate an explicit local Git repository path against policy and canonical roots."""
    if settings.app_env == "production":
        raise GitWorkspaceError("Local filesystem repository cloning is forbidden in production")
    if not settings.allow_local_git_repositories:
        raise GitWorkspaceError("Local filesystem repository cloning is disabled")
    if not settings.allowed_local_git_roots:
        raise GitWorkspaceError("No allowed_local_git_roots configured for local repository cloning")

    raw = repository_url.strip()
    if not raw or "\x00" in raw or raw.startswith("-"):
        raise GitWorkspaceError(f"Invalid local repository path: {repository_url!r}")

    candidate_abs = Path(os.path.abspath(raw))
    try:
        target_st = os.lstat(candidate_abs)
    except FileNotFoundError as exc:
        raise GitWorkspaceError(f"Local repository path does not exist: {repository_url!r}") from exc
    except OSError as exc:
        raise GitWorkspaceError(f"Failed inspecting local repository path: {exc}") from exc

    if stat.S_ISLNK(target_st.st_mode) or not stat.S_ISDIR(target_st.st_mode):
        raise GitWorkspaceError("Local repository path must be a real directory, not a symlink")

    resolved = candidate_abs.resolve(strict=True)
    matched_root: Optional[Path] = None
    for root in settings.allowed_local_git_roots:
        resolved_root = Path(os.path.abspath(os.fspath(root))).resolve(strict=False)
        if resolved == resolved_root or resolved.is_relative_to(resolved_root):
            matched_root = resolved_root
            break

    if matched_root is None:
        raise GitWorkspaceError(
            f"Local repository path '{resolved}' is outside allowed_local_git_roots"
        )

    # Reject any symlink component between matched_root and candidate_abs.
    if candidate_abs != matched_root:
        probe = matched_root
        try:
            rel = candidate_abs.relative_to(matched_root)
        except ValueError as exc:
            raise GitWorkspaceError(
                f"Local repository path '{candidate_abs}' escapes allowed root '{matched_root}'"
            ) from exc
        for part in rel.parts:
            probe = probe / part
            st = os.lstat(probe)
            if stat.S_ISLNK(st.st_mode):
                raise GitWorkspaceError(
                    f"Local repository path contains symlink component '{probe}'"
                )

    git_entry = resolved / ".git"
    try:
        git_st = os.lstat(git_entry)
    except FileNotFoundError:
        git_st = None
    if git_st is not None:
        if stat.S_ISLNK(git_st.st_mode) or not stat.S_ISDIR(git_st.st_mode):
            raise GitWorkspaceError(
                f"Unsafe .git entry in local repository '{resolved}': must be a real directory"
            )
    else:
        # Support bare repositories created for local testing if HEAD and objects are real.
        head_entry = resolved / "HEAD"
        objects_entry = resolved / "objects"
        try:
            head_st = os.lstat(head_entry)
            obj_st = os.lstat(objects_entry)
        except FileNotFoundError as exc:
            raise GitWorkspaceError(
                f"Local path '{resolved}' is not a valid Git repository"
            ) from exc
        if (
            stat.S_ISLNK(head_st.st_mode)
            or not stat.S_ISREG(head_st.st_mode)
            or stat.S_ISLNK(obj_st.st_mode)
            or not stat.S_ISDIR(obj_st.st_mode)
        ):
            raise GitWorkspaceError(
                f"Local bare repository '{resolved}' has unsafe HEAD or objects entry"
            )

    return resolved


def _validate_remote_repository_url(url: str, settings: Settings) -> Tuple[str, str, str]:
    """Validate remote repository URL scheme, host allowlist, port, IP literals, and DNS IPs."""
    allow_http = settings.allow_http_git_urls and settings.app_env != "production"
    scheme, host, path = _normalize_repo_url(url, allow_http=allow_http)

    ip_candidate = host.strip("[]")
    try:
        ipaddress.ip_address(ip_candidate)
    except ValueError:
        pass
    else:
        raise GitWorkspaceError(f"IP literal repository destinations are not permitted: {host!r}")

    if not settings.allow_arbitrary_git_hosts:
        allowed_hosts = {h.lower().rstrip(".") for h in settings.allowed_git_hosts}
        if host not in allowed_hosts:
            raise GitWorkspaceError(f"Repository host {host!r} is not in allowed_git_hosts")

    target_port = 443 if scheme == "https" else 80
    try:
        addr_infos = socket.getaddrinfo(host, target_port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise GitWorkspaceError(
            f"DNS resolution failed for repository host {host!r}: {exc}"
        ) from exc

    if not addr_infos:
        raise GitWorkspaceError(f"DNS resolution returned no addresses for {host!r}")

    for _, _, _, _, sockaddr in addr_infos:
        raw_ip = str(sockaddr[0]).split("%", 1)[0]
        try:
            ip_obj = ipaddress.ip_address(raw_ip)
        except ValueError as exc:
            raise GitWorkspaceError(
                f"Invalid IP address {raw_ip!r} returned by DNS for {host!r}"
            ) from exc
        if _is_prohibited_ip(ip_obj):
            raise GitWorkspaceError(
                f"Repository host {host!r} resolved to prohibited IP address {ip_obj}"
            )

    return scheme, host, path


def _scrub_git_secrets(message: str, token: Optional[str] = None) -> str:
    """Scrub raw tokens, base64 Basic auth headers, and embedded URL credentials from messages."""
    cleaned = message
    if token:
        cleaned = cleaned.replace(token, "***")
        basic_b64 = base64.b64encode(f"x-access-token:{token}".encode("utf-8")).decode("ascii")
        cleaned = cleaned.replace(basic_b64, "***")
    cleaned = re.sub(r"(Authorization:\s*Basic\s+)[A-Za-z0-9+/=]+", r"\1***", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"(https?://)[^:@/\s]+:[^@/\s]+@", r"\1***:***@", cleaned, flags=re.IGNORECASE)
    return cleaned


def sanitize_repository_validation_error(exc: Exception) -> str:
    """Map repository/branch validation exceptions to safe API error messages without internal paths or secrets."""
    msg = str(exc).lower()
    if "branch" in msg or "git ref" in msg or "base_branch" in msg or "working_branch" in msg:
        return "Invalid Git branch name."
    if "production" in msg and "local" in msg:
        return "Local filesystem repository access is not permitted."
    if "local" in msg:
        return "Local repository target is disabled or outside permitted configuration."
    if "allowed_git_hosts" in msg:
        return "Repository host is not permitted."
    if "prohibited ip" in msg or "ip literal" in msg or "dns resolution" in msg:
        return "Repository destination failed network security validation."
    if "port" in msg:
        return "Repository URL uses a disallowed port."
    if "scp-style" in msg or "scheme" in msg:
        return "Unsupported repository URL protocol."
    if "embedded credentials" in msg or "query or fragment" in msg:
        return "Repository URL must not contain credentials, query parameters, or fragments."
    return "Invalid repository URL or target."


def validate_repository_target(repository_url: str, settings: Settings) -> Tuple[bool, str]:
    """Public repository target validator returning (is_local_repo, validated_target)."""
    return _validate_repository_target(repository_url, settings)


def _validate_repository_target(repository_url: str, settings: Settings) -> Tuple[bool, str]:
    """Classify and validate a repository target as either (True, local_path) or (False, remote_url)."""
    if not isinstance(repository_url, str) or not repository_url.strip() or "\x00" in repository_url:
        raise GitWorkspaceError("Repository target must be a non-empty string")
    raw = repository_url.strip()
    if raw.startswith("-"):
        raise GitWorkspaceError("Repository target cannot start with '-'")
    if _SCP_STYLE_RE.match(raw):
        raise GitWorkspaceError("SCP-style Git URLs are not permitted")

    try:
        parsed = urlsplit(raw)
    except ValueError as exc:
        raise GitWorkspaceError(f"Malformed repository URL: {repository_url!r}") from exc

    if parsed.scheme or "://" in raw:
        _validate_remote_repository_url(raw, settings)
        return False, raw

    resolved_local = _validate_local_repository_path(raw, settings)
    return True, str(resolved_local)


def _validate_egress_proxy_url(proxy_url: str) -> str:
    """Validate an egress proxy URL at execution time, rejecting credentials, paths, or bad schemes."""
    if not isinstance(proxy_url, str):
        raise GitWorkspaceError("Egress proxy URL must be a string")
    cleaned = proxy_url.strip()
    if not cleaned or "\x00" in cleaned or any(ch.isspace() for ch in cleaned):
        raise GitWorkspaceError("Invalid egress proxy URL")
    try:
        parsed = urlsplit(cleaned)
    except ValueError as exc:
        raise GitWorkspaceError(f"Malformed egress proxy URL: {proxy_url!r}") from exc
    if parsed.scheme.lower() not in ("http", "https"):
        raise GitWorkspaceError(f"Unsupported egress proxy scheme: {parsed.scheme!r}")
    if parsed.username or parsed.password:
        raise GitWorkspaceError("Egress proxy URL must not contain embedded credentials")
    if parsed.query or parsed.fragment or parsed.path not in ("", "/"):
        raise GitWorkspaceError("Egress proxy URL must not contain query, fragment, or path")
    if not parsed.hostname:
        raise GitWorkspaceError("Egress proxy URL must specify a hostname")
    try:
        _ = parsed.port
    except ValueError as exc:
        raise GitWorkspaceError(f"Invalid egress proxy port in {proxy_url!r}") from exc
    return cleaned


def _build_remote_git_security(
    settings: Settings,
    *,
    scheme: Optional[str] = None,
    host: Optional[str] = None,
    token: Optional[str] = None,
) -> Tuple[Tuple[str, ...], Dict[str, str]]:
    """Build highest-precedence CLI -c flags and controlled env for remote Git operations."""
    if settings.git_follow_redirects:
        raise GitWorkspaceError("Git HTTP redirects are disabled and cannot be enabled")

    allow_http = settings.allow_http_git_urls and settings.app_env != "production"
    cfg_pairs: List[Tuple[str, str]] = [
        ("protocol.allow", "never"),
        ("protocol.https.allow", "always"),
        ("protocol.http.allow", "always" if allow_http else "never"),
        ("http.followRedirects", "false"),
        ("submodule.recurse", "false"),
    ]

    extra_env: Dict[str, str] = {}
    if settings.git_egress_proxy_url:
        proxy_url = _validate_egress_proxy_url(settings.git_egress_proxy_url)
        cfg_pairs.append(("http.proxy", proxy_url))
        extra_env["HTTP_PROXY"] = proxy_url
        extra_env["http_proxy"] = proxy_url
        extra_env["HTTPS_PROXY"] = proxy_url
        extra_env["https_proxy"] = proxy_url
        extra_env["NO_PROXY"] = ""
        extra_env["no_proxy"] = ""

    env_cfg_pairs: List[Tuple[str, str]] = list(cfg_pairs)
    if token:
        if host == "github.com" and scheme != "https":
            raise GitWorkspaceError("Refusing to attach GITHUB_TOKEN over non-HTTPS remote URL")
        if scheme == "https" and host == "github.com":
            basic_b64 = base64.b64encode(f"x-access-token:{token}".encode("utf-8")).decode("ascii")
            env_cfg_pairs.append(
                ("http.https://github.com/.extraHeader", f"Authorization: Basic {basic_b64}")
            )

    extra_env["GIT_CONFIG_COUNT"] = str(len(env_cfg_pairs))
    for idx, (cfg_k, cfg_v) in enumerate(env_cfg_pairs):
        extra_env[f"GIT_CONFIG_KEY_{idx}"] = cfg_k
        extra_env[f"GIT_CONFIG_VALUE_{idx}"] = cfg_v

    cli_args: List[str] = []
    for cfg_k, cfg_v in cfg_pairs:
        cli_args.extend(["-c", f"{cfg_k}={cfg_v}"])

    return tuple(cli_args), extra_env


async def _terminate_git_process_tree(
    process: asyncio.subprocess.Process,
    *,
    grace_seconds: float = 0.5,
) -> None:
    """Terminate an async git subprocess and its owned POSIX process group, then reap it."""
    if process.returncode is not None:
        return

    pid = getattr(process, "pid", None)
    owned_pgid: Optional[int] = None
    if os.name == "posix" and hasattr(os, "killpg") and isinstance(pid, int) and pid > 0:
        try:
            pgid = os.getpgid(pid)
            if pgid == pid:
                owned_pgid = pgid
        except (ProcessLookupError, PermissionError, OSError):
            owned_pgid = None

    def _signal_pg_or_process(sig: int) -> None:
        if owned_pgid is not None:
            try:
                os.killpg(owned_pgid, sig)
                return
            except (ProcessLookupError, PermissionError, OSError):
                pass
        if process.returncode is not None:
            return
        try:
            if sig == signal.SIGTERM:
                process.terminate()
            else:
                process.kill()
        except ProcessLookupError:
            pass

    try:
        _signal_pg_or_process(signal.SIGTERM)
        try:
            await asyncio.wait_for(process.wait(), timeout=grace_seconds)
        except asyncio.TimeoutError:
            pass

        if owned_pgid is not None:
            try:
                os.killpg(owned_pgid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                pass
        elif process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass

        if process.returncode is None:
            try:
                await asyncio.wait_for(process.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                logger.warning("Timed out waiting for killed git process %s to exit", pid)
    except Exception as kill_err:
        logger.warning(f"Error terminating git process tree: {kill_err}")


async def _run_async_git_subprocess(
    cmd: List[str],
    *,
    env: Dict[str, str],
    cwd: Optional[str] = None,
    timeout_seconds: float = DEFAULT_GIT_LOCAL_TIMEOUT_SECONDS,
) -> Tuple[str, str, int]:
    """Run a git subprocess asynchronously with bounded timeout and cancellation process-group cleanup."""
    kwargs: Dict[str, Any] = {
        "env": env,
        "stdout": asyncio.subprocess.PIPE,
        "stderr": asyncio.subprocess.PIPE,
    }
    if cwd is not None:
        kwargs["cwd"] = cwd
    if os.name == "posix":
        kwargs["start_new_session"] = True

    process = await asyncio.create_subprocess_exec(*cmd, **kwargs)
    try:
        stdout_b, stderr_b = await asyncio.wait_for(
            process.communicate(),
            timeout=float(timeout_seconds),
        )
        return (
            stdout_b.decode("utf-8", errors="replace"),
            stderr_b.decode("utf-8", errors="replace"),
            int(process.returncode or 0),
        )
    except asyncio.CancelledError:
        await _terminate_git_process_tree(process)
        raise
    except asyncio.TimeoutError as exc:
        await _terminate_git_process_tree(process)
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout_seconds) from exc


class GitWorkspaceManager:
    """Manages cloning, branch isolation, diffing, and committing for an engineering task."""

    def __init__(
        self,
        task_id: str,
        workspace_path: Optional[Path] = None,
        settings: Optional[Settings] = None,
    ):
        self.task_id = task_id
        self.settings = settings or get_settings()
        self.workspace_path = workspace_path or (self.settings.workspaces_root / task_id).resolve()
        self._repo: Optional[Repo] = None
        self._expected_repository_url: Optional[str] = None
        self._expected_is_local: Optional[bool] = None
        self._active_init_id: Optional[str] = None
        self._state_lock = threading.RLock()

    @staticmethod
    def _get_authenticated_url(url: str, token: Optional[str] = None) -> str:
        """Format GitHub HTTPS URL with token authentication if token is provided."""
        if not token or not isinstance(url, str):
            return url
        clean_url = url.strip()
        if clean_url.lower().startswith("https://github.com/"):
            stripped = re.sub(r"^https://[^@]+@github\.com/", "https://github.com/", clean_url, flags=re.IGNORECASE)
            return re.sub(
                r"^https://github\.com/",
                f"https://x-access-token:{token}@github.com/",
                stripped,
                flags=re.IGNORECASE,
            )
        return clean_url

    @staticmethod
    def _sanitize_url(url: str) -> str:
        """Mask credentials in URLs to prevent secret leakage in logs."""
        if not isinstance(url, str):
            return str(url)
        return re.sub(r"https?://([^:]+):([^@]+)@", r"https://\1:***@", url)

    def _apply_safe_git_env(self, repo: Repo, *, pin_repo_paths: bool = True) -> None:
        """Replace GitPython's subprocess environment with a strictly controlled environment."""
        with self._state_lock:
            clear_env = {k: None for k in list(repo.git._environment.keys())}
            repo.git.update_environment(**clear_env)
            repo.git.update_environment(
                **_build_safe_git_env(self.workspace_path, pin_repo_paths=pin_repo_paths)
            )

    def _run_safe_git(
        self,
        repo: Repo,
        *args: str,
        extra_env: Optional[Dict[str, str]] = None,
        extra_config_args: Tuple[str, ...] = (),
        timeout_seconds: float = DEFAULT_GIT_LOCAL_TIMEOUT_SECONDS,
    ) -> str:
        """Validate workspace containment and .git/config, then run git in a controlled env."""
        with self._state_lock:
            validate_workspace_containment(self.workspace_path, self.settings.workspaces_root)
            _assert_safe_repo_git_config(self.workspace_path)
            self._apply_safe_git_env(repo, pin_repo_paths=True)
            safe_env = _build_safe_git_env(self.workspace_path, pin_repo_paths=True)
            if extra_env:
                safe_env.update(extra_env)
            cmd = ["git", *_SAFE_GIT_CONFIG_ARGS, *extra_config_args, *args]
            proc = subprocess.run(
                cmd,
                cwd=str(self.workspace_path.resolve()),
                env=safe_env,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
            if proc.returncode != 0:
                raise git.GitCommandError(
                    cmd,
                    proc.returncode,
                    proc.stderr.encode("utf-8", errors="replace"),
                    proc.stdout.encode("utf-8", errors="replace"),
                )
            return proc.stdout

    @property
    def repo(self) -> Repo:
        """Access the underlying GitPython Repo instance (thread-safe initialization)."""
        with self._state_lock:
            validate_workspace_containment(self.workspace_path, self.settings.workspaces_root)
            if self._repo is None:
                if not (self.workspace_path / ".git").exists():
                    raise GitWorkspaceError(
                        f"No git repository initialized at {self.workspace_path}"
                    )
                _assert_safe_repo_git_config(self.workspace_path)
                self._repo = Repo(str(self.workspace_path))
                self._apply_safe_git_env(self._repo, pin_repo_paths=True)
            return self._repo

    def validate_safe_path(self, relative_or_abs_path: str | Path) -> Path:
        """Validate and normalize a file path, ensuring it stays strictly inside the workspace and outside .git/."""
        path = Path(relative_or_abs_path)
        workspace_root = self.workspace_path.resolve()
        if not path.is_absolute():
            resolved = (workspace_root / path).resolve()
        else:
            resolved = path.resolve()

        # Guard against directory traversal attacks (e.g. ../../etc/passwd)
        try:
            rel = resolved.relative_to(workspace_root)
        except ValueError:
            raise GitWorkspaceError(
                f"Path traversal detected: '{relative_or_abs_path}' escapes workspace '{self.workspace_path}'"
            )
        if any(part.lower() == ".git" for part in rel.parts):
            raise GitWorkspaceError(
                f"Access to '.git' metadata directory is forbidden: '{relative_or_abs_path}'"
            )
        return resolved

    def _prepare_initialize_workspace(
        self,
        repository_url: str,
        base_branch: str,
        working_branch: Optional[str],
        shallow_clone: bool,
        token: Optional[str],
    ) -> Tuple[str, str, str, bool, str, str, List[str], Dict[str, str], Optional[str]]:
        """Validate targets, prepare fresh workspace dir, and build hardened git clone command/env."""
        with self._state_lock:
            validate_workspace_containment(self.workspace_path, self.settings.workspaces_root)
            branch_name = working_branch or f"agent-fix/{self.task_id}"
            validate_git_ref_name(base_branch, kind="base_branch")
            validate_git_ref_name(branch_name, kind="working_branch")

            effective_token = token or self.settings.github_token
            is_local_repo, validated_target = _validate_repository_target(repository_url, self.settings)
            init_id = uuid.uuid4().hex
            self._active_init_id = init_id
            self._expected_repository_url = validated_target
            self._expected_is_local = is_local_repo
            if self._repo is not None:
                self._repo.close()
                self._repo = None

            # Ensure fresh workspace directory only after target and branch validation succeed.
            if self.workspace_path.exists():
                shutil.rmtree(self.workspace_path, ignore_errors=True)
            self.workspace_path.mkdir(parents=True, exist_ok=True)

            safe_clone_env = _build_safe_git_env(pin_repo_paths=False)
            remote_cli_args: Tuple[str, ...] = ()
            if not is_local_repo:
                allow_http = self.settings.allow_http_git_urls and self.settings.app_env != "production"
                scheme, host, _ = _normalize_repo_url(validated_target, allow_http=allow_http)
                remote_cli_args, remote_env = _build_remote_git_security(
                    self.settings,
                    scheme=scheme,
                    host=host,
                    token=effective_token,
                )
                safe_clone_env.update(remote_env)
            else:
                clone_cfg_pairs: List[Tuple[str, str]] = [
                    ("init.templateDir", ""),
                    ("core.hooksPath", "/dev/null"),
                    ("core.fsmonitor", "false"),
                ]
                safe_clone_env["GIT_CONFIG_COUNT"] = str(len(clone_cfg_pairs))
                for idx, (cfg_k, cfg_v) in enumerate(clone_cfg_pairs):
                    safe_clone_env[f"GIT_CONFIG_KEY_{idx}"] = cfg_k
                    safe_clone_env[f"GIT_CONFIG_VALUE_{idx}"] = cfg_v

            sanitized_url = self._sanitize_url(validated_target)
            clone_cmd = ["git", *_SAFE_GIT_CONFIG_ARGS, *remote_cli_args, "clone"]
            if is_local_repo:
                clone_cmd.extend(["--", validated_target, str(self.workspace_path)])
            else:
                if shallow_clone:
                    clone_cmd.extend(["--depth", "1"])
                clone_cmd.append("--no-checkout")
                clone_cmd.extend(["--", validated_target, str(self.workspace_path)])

            return (
                init_id,
                branch_name,
                base_branch,
                is_local_repo,
                validated_target,
                sanitized_url,
                clone_cmd,
                safe_clone_env,
                effective_token,
            )

    def _cleanup_failed_initialize(self, init_id: str) -> None:
        """Remove partial clone artifacts only if this initialization still owns the workspace."""
        with self._state_lock:
            if self._active_init_id != init_id:
                return
            self._active_init_id = None
            if self._repo is not None:
                try:
                    self._repo.close()
                except Exception:
                    pass
                self._repo = None
            try:
                validate_workspace_containment(self.workspace_path, self.settings.workspaces_root)
                if self.workspace_path.exists():
                    shutil.rmtree(self.workspace_path, ignore_errors=True)
            except Exception as cleanup_err:
                logger.warning(f"Failed cleaning partial workspace {self.workspace_path}: {cleanup_err}")

    def _finalize_initialize_workspace(
        self,
        base_branch: str,
        branch_name: str,
        init_id: Optional[str] = None,
    ) -> str:
        """Validate cloned .git/config, attach Repo safely, and checkout working branch."""
        with self._state_lock:
            if init_id is not None and self._active_init_id != init_id:
                raise GitWorkspaceError("Workspace initialization was superseded by another operation")
            repo = Repo(str(self.workspace_path))
            self._repo = repo
            _assert_safe_repo_git_config(self.workspace_path)
            self._apply_safe_git_env(repo, pin_repo_paths=True)

            # Ensure we are on the base branch or checkout base
            try:
                self._run_safe_git(repo, "checkout", base_branch)
            except git.GitCommandError:
                # If remote default branch is master/other, stay on current head
                base_branch = repo.active_branch.name

            # Create and switch to working branch
            new_branch = repo.create_head(branch_name, force=True)
            self._run_safe_git(repo, "checkout", new_branch.name)
            if init_id is not None and self._active_init_id == init_id:
                self._active_init_id = None

        logger.info(f"Created and checked out working branch '{branch_name}' from '{base_branch}'")
        return branch_name

    def initialize_workspace(
        self,
        repository_url: str,
        base_branch: str = "main",
        working_branch: Optional[str] = None,
        shallow_clone: bool = True,
        token: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
    ) -> str:
        """Clone remote repository or local repository after strict validation and create working branch."""
        (
            init_id,
            branch_name,
            resolved_base_branch,
            is_local_repo,
            _validated_target,
            sanitized_url,
            clone_cmd,
            safe_clone_env,
            effective_token,
        ) = self._prepare_initialize_workspace(
            repository_url, base_branch, working_branch, shallow_clone, token
        )
        resolved_timeout = timeout_seconds or (
            DEFAULT_GIT_LOCAL_TIMEOUT_SECONDS if is_local_repo else DEFAULT_GIT_REMOTE_TIMEOUT_SECONDS
        )

        try:
            logger.info(f"Cloning {sanitized_url} into {self.workspace_path}")
            proc = subprocess.run(
                clone_cmd,
                env=safe_clone_env,
                capture_output=True,
                text=True,
                timeout=resolved_timeout,
                check=False,
            )
            if proc.returncode != 0:
                raise git.GitCommandError(
                    ["git", "clone", "--", sanitized_url, str(self.workspace_path)],
                    proc.returncode,
                    proc.stderr.encode("utf-8", errors="replace"),
                    proc.stdout.encode("utf-8", errors="replace"),
                )
            return self._finalize_initialize_workspace(resolved_base_branch, branch_name, init_id=init_id)

        except Exception as e:
            self._cleanup_failed_initialize(init_id)
            error_msg = _scrub_git_secrets(str(e), effective_token)
            logger.error(f"Failed to initialize workspace for {self._sanitize_url(repository_url)}: {error_msg}")
            raise GitWorkspaceError(f"Failed to clone/initialize repository: {error_msg}") from e

    async def ainitialize_workspace(
        self,
        repository_url: str,
        base_branch: str = "main",
        working_branch: Optional[str] = None,
        shallow_clone: bool = True,
        token: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
    ) -> str:
        """Asynchronously clone and initialize repository without blocking the event loop."""
        (
            init_id,
            branch_name,
            resolved_base_branch,
            is_local_repo,
            _validated_target,
            sanitized_url,
            clone_cmd,
            safe_clone_env,
            effective_token,
        ) = await asyncio.to_thread(
            self._prepare_initialize_workspace,
            repository_url,
            base_branch,
            working_branch,
            shallow_clone,
            token,
        )
        resolved_timeout = timeout_seconds or (
            DEFAULT_GIT_LOCAL_TIMEOUT_SECONDS if is_local_repo else DEFAULT_GIT_REMOTE_TIMEOUT_SECONDS
        )

        try:
            logger.info(f"Cloning {sanitized_url} into {self.workspace_path}")
            stdout_text, stderr_text, returncode = await _run_async_git_subprocess(
                clone_cmd,
                env=safe_clone_env,
                timeout_seconds=resolved_timeout,
            )
            if returncode != 0:
                raise git.GitCommandError(
                    ["git", "clone", "--", sanitized_url, str(self.workspace_path)],
                    returncode,
                    stderr_text.encode("utf-8", errors="replace"),
                    stdout_text.encode("utf-8", errors="replace"),
                )
            return await asyncio.to_thread(
                self._finalize_initialize_workspace,
                resolved_base_branch,
                branch_name,
                init_id,
            )

        except asyncio.CancelledError:
            try:
                await asyncio.shield(asyncio.to_thread(self._cleanup_failed_initialize, init_id))
            except Exception as cleanup_err:
                logger.warning(f"Failed cleaning workspace after clone cancellation: {cleanup_err}")
            raise
        except Exception as e:
            try:
                await asyncio.to_thread(self._cleanup_failed_initialize, init_id)
            except Exception as cleanup_err:
                logger.warning(f"Failed cleaning workspace after clone failure: {cleanup_err}")
            error_msg = _scrub_git_secrets(str(e), effective_token)
            logger.error(f"Failed to initialize workspace for {self._sanitize_url(repository_url)}: {error_msg}")
            raise GitWorkspaceError(f"Failed to clone/initialize repository: {error_msg}") from e

    def init_local_empty_repo(self, default_branch: str = "main") -> Repo:
        """Initialize a fresh Git repo locally for testing or new project bootstrapping."""
        validate_workspace_containment(self.workspace_path, self.settings.workspaces_root)
        validate_git_ref_name(default_branch, kind="branch")
        if self.workspace_path.exists():
            shutil.rmtree(self.workspace_path, ignore_errors=True)
        self.workspace_path.mkdir(parents=True, exist_ok=True)

        safe_init_env = _build_safe_git_env(pin_repo_paths=False)
        cmd = [
            "git",
            *_SAFE_GIT_CONFIG_ARGS,
            "init",
            f"--initial-branch={default_branch}",
            str(self.workspace_path),
        ]
        proc = subprocess.run(
            cmd,
            env=safe_init_env,
            capture_output=True,
            text=True,
            timeout=DEFAULT_GIT_LOCAL_TIMEOUT_SECONDS,
            check=False,
        )
        if proc.returncode != 0:
            raise GitWorkspaceError(
                f"Failed to initialize local repository: {proc.stderr.strip() or proc.stdout.strip()}"
            )

        with self._state_lock:
            _assert_safe_repo_git_config(self.workspace_path)
            self._repo = Repo(str(self.workspace_path))
            self._apply_safe_git_env(self._repo, pin_repo_paths=True)
            return self._repo

    def get_status(self) -> Dict[str, List[str]]:
        """Return categorized git status using hardened host git status subprocess."""
        with self._state_lock:
            repo = self.repo
            staged_files: List[str] = []
            modified_files: List[str] = []
            deleted_files: List[str] = []
            untracked_files: List[str] = []

            raw = self._run_safe_git(repo, "status", "--porcelain=v1", "-z", "--untracked-files=all")
            entries = raw.split("\x00")
            idx = 0
            while idx < len(entries):
                entry = entries[idx]
                idx += 1
                if not entry or len(entry) < 4:
                    continue
                x, y = entry[0], entry[1]
                path = entry[3:]
                if x in ("R", "C") and idx < len(entries):
                    # Porcelain -z emits an extra NUL-separated source path for renames/copies.
                    idx += 1
                if x == "?" and y == "?":
                    untracked_files.append(path)
                    continue
                if x not in (" ", "?"):
                    staged_files.append(path)
                if y == "M":
                    modified_files.append(path)
                elif y == "D":
                    deleted_files.append(path)

            return {
                "untracked": untracked_files,
                "modified": modified_files,
                "deleted": deleted_files,
                "staged": staged_files,
            }

    def get_diff(self, against_branch: Optional[str] = None) -> str:
        """Get git diff output either working-tree vs HEAD or against a base branch."""
        with self._state_lock:
            repo = self.repo
            if against_branch is not None:
                validate_git_ref_name(against_branch, kind="branch")
            try:
                if against_branch:
                    return self._run_safe_git(repo, "diff", "--no-ext-diff", "--no-textconv", against_branch)
                if repo.head.is_valid():
                    return self._run_safe_git(repo, "diff", "--no-ext-diff", "--no-textconv", "HEAD")
                return self._run_safe_git(repo, "diff", "--no-ext-diff", "--no-textconv")
            except git.GitCommandError as e:
                logger.warning(f"Error fetching git diff: {e}")
                return ""

    def stage_all(self) -> None:
        """Stage all tracked and untracked changes."""
        with self._state_lock:
            self._run_safe_git(self.repo, "add", "-A")

    def commit(
        self,
        message: str,
        author_name: str = "AI Software Engineer Agent",
        author_email: str = "agent@autonomous-swe.local",
    ) -> str:
        """Stage all modifications and create a commit without executing repo hooks."""
        with self._state_lock:
            repo = self.repo
            _assert_safe_repo_git_config(self.workspace_path)
            self.stage_all()

            status_now = self.get_status()
            if not any(status_now.values()):
                logger.warning("No changes to commit.")
                if repo.head.is_valid():
                    return repo.head.commit.hexsha
                return ""

            author = git.Actor(author_name, author_email)
            commit = repo.index.commit(message, author=author, committer=author, skip_hooks=True)
            logger.info(f"Created commit {commit.hexsha[:7]}: {message.splitlines()[0]}")
            return commit.hexsha

    def _prepare_push(
        self,
        branch_name: Optional[str],
        remote_name: str,
        token: Optional[str],
        force: bool,
    ) -> Tuple[Repo, str, str, Tuple[str, ...], Tuple[str, ...], Dict[str, str], Optional[str]]:
        """Validate workspace, remote, and ref before pushing, returning hardened args and env."""
        with self._state_lock:
            validate_workspace_containment(self.workspace_path, self.settings.workspaces_root)
            _assert_safe_repo_git_config(self.workspace_path)
            if not isinstance(remote_name, str) or not _REMOTE_NAME_RE.match(remote_name):
                raise GitWorkspaceError(f"Invalid Git remote name: {remote_name!r}")
            repo = self.repo
            target_branch = branch_name or repo.active_branch.name
            validate_git_ref_name(target_branch, kind="branch")
            effective_token = token or self.settings.github_token

            remotes_dict = {r.name: r for r in repo.remotes}
            if remote_name not in remotes_dict:
                raise GitWorkspaceError(
                    f"Remote '{remote_name}' does not exist in workspace repository."
                )

            remote = remotes_dict[remote_name]
            remote_url = remote.url

            # Reject any configured pushurl override in .git/config
            with remote.config_reader as cr:
                if cr.has_option("pushurl"):
                    raise GitWorkspaceError("Unexpected pushurl configured in .git/config")

            is_local_remote, validated_remote_url = _validate_repository_target(remote_url, self.settings)
            expected_url = self._expected_repository_url
            if expected_url is not None:
                expected_is_local, expected_target = _validate_repository_target(
                    expected_url, self.settings
                )
                if is_local_remote != expected_is_local:
                    raise GitWorkspaceError("Remote origin URL type does not match expected repository")
                if is_local_remote:
                    if Path(validated_remote_url).resolve() != Path(expected_target).resolve():
                        raise GitWorkspaceError("Remote origin URL does not match expected local repository")
                else:
                    allow_http = self.settings.allow_http_git_urls and self.settings.app_env != "production"
                    if _normalize_repo_url(validated_remote_url, allow_http=allow_http) != _normalize_repo_url(
                        expected_target, allow_http=allow_http
                    ):
                        raise GitWorkspaceError("Remote origin URL does not match expected repository URL")

            remote_cli_args: Tuple[str, ...] = ()
            remote_extra_env: Dict[str, str] = {}
            if not is_local_remote:
                allow_http = self.settings.allow_http_git_urls and self.settings.app_env != "production"
                scheme, host, _ = _normalize_repo_url(validated_remote_url, allow_http=allow_http)
                remote_cli_args, remote_extra_env = _build_remote_git_security(
                    self.settings,
                    scheme=scheme,
                    host=host,
                    token=effective_token,
                )

            refspec = f"refs/heads/{target_branch}:refs/heads/{target_branch}"
            push_args: List[str] = ["push"]
            if force:
                push_args.append("--force")
            push_args.extend([remote_name, refspec])
            sanitized_url = self._sanitize_url(remote_url)
            return (
                repo,
                target_branch,
                sanitized_url,
                tuple(push_args),
                remote_cli_args,
                remote_extra_env,
                effective_token,
            )

    def push(
        self,
        branch_name: Optional[str] = None,
        remote_name: str = "origin",
        token: Optional[str] = None,
        force: bool = False,
        timeout_seconds: float = DEFAULT_GIT_REMOTE_TIMEOUT_SECONDS,
    ) -> str:
        """Push local working branch to the remote origin repository."""
        with self._state_lock:
            (
                repo,
                target_branch,
                sanitized_url,
                push_args,
                remote_cli_args,
                remote_extra_env,
                effective_token,
            ) = self._prepare_push(branch_name, remote_name, token, force)

            try:
                logger.info(f"Pushing branch '{target_branch}' to {remote_name} ({sanitized_url})")
                self._run_safe_git(
                    repo,
                    *push_args,
                    extra_env=remote_extra_env,
                    extra_config_args=remote_cli_args,
                    timeout_seconds=timeout_seconds,
                )
                logger.info(f"Successfully pushed '{target_branch}' to {remote_name}")
                return target_branch

            except git.GitCommandError as e:
                error_msg = _scrub_git_secrets(str(e), effective_token)
                logger.error(f"Failed to push branch '{target_branch}' to {remote_name}: {error_msg}")
                raise GitWorkspaceError(f"Failed to push branch '{target_branch}' to remote: {error_msg}") from e
            except Exception as e:
                error_msg = _scrub_git_secrets(str(e), effective_token)
                logger.error(f"Unexpected error pushing branch '{target_branch}': {error_msg}")
                raise GitWorkspaceError(f"Failed to push branch '{target_branch}': {error_msg}") from e

    async def apush(
        self,
        branch_name: Optional[str] = None,
        remote_name: str = "origin",
        token: Optional[str] = None,
        force: bool = False,
        timeout_seconds: float = DEFAULT_GIT_REMOTE_TIMEOUT_SECONDS,
    ) -> str:
        """Asynchronously push local working branch without blocking the event loop."""
        (
            repo,
            target_branch,
            sanitized_url,
            push_args,
            remote_cli_args,
            remote_extra_env,
            effective_token,
        ) = await asyncio.to_thread(self._prepare_push, branch_name, remote_name, token, force)

        safe_env = _build_safe_git_env(self.workspace_path, pin_repo_paths=True)
        safe_env.update(remote_extra_env)
        cmd = ["git", *_SAFE_GIT_CONFIG_ARGS, *remote_cli_args, *push_args]

        try:
            logger.info(f"Pushing branch '{target_branch}' to {remote_name} ({sanitized_url})")
            stdout_text, stderr_text, returncode = await _run_async_git_subprocess(
                cmd,
                cwd=str(self.workspace_path.resolve()),
                env=safe_env,
                timeout_seconds=timeout_seconds,
            )
            if returncode != 0:
                raise git.GitCommandError(
                    cmd,
                    returncode,
                    stderr_text.encode("utf-8", errors="replace"),
                    stdout_text.encode("utf-8", errors="replace"),
                )
            logger.info(f"Successfully pushed '{target_branch}' to {remote_name}")
            return target_branch

        except asyncio.CancelledError:
            raise
        except git.GitCommandError as e:
            error_msg = _scrub_git_secrets(str(e), effective_token)
            logger.error(f"Failed to push branch '{target_branch}' to {remote_name}: {error_msg}")
            raise GitWorkspaceError(f"Failed to push branch '{target_branch}' to remote: {error_msg}") from e
        except Exception as e:
            error_msg = _scrub_git_secrets(str(e), effective_token)
            logger.error(f"Unexpected error pushing branch '{target_branch}': {error_msg}")
            raise GitWorkspaceError(f"Failed to push branch '{target_branch}': {error_msg}") from e

    async def aget_status(self) -> Dict[str, List[str]]:
        """Asynchronously return categorized git status."""
        return await asyncio.to_thread(self.get_status)

    async def aget_diff(self, against_branch: Optional[str] = None) -> str:
        """Asynchronously return unified git diff."""
        return await asyncio.to_thread(self.get_diff, against_branch)

    async def acommit(
        self,
        message: str,
        author_name: str = "AI Software Engineer Agent",
        author_email: str = "agent@autonomous-swe.local",
    ) -> str:
        """Asynchronously stage and commit changes."""
        return await asyncio.to_thread(self.commit, message, author_name, author_email)

    async def aget_active_branch_name(self) -> str:
        """Asynchronously read the active branch name."""
        def _read() -> str:
            with self._state_lock:
                return self.repo.active_branch.name
        return await asyncio.to_thread(_read)

    async def aget_origin_url(self) -> Optional[str]:
        """Asynchronously read the origin remote URL if configured."""
        def _read() -> Optional[str]:
            with self._state_lock:
                return self.repo.remotes.origin.url if hasattr(self.repo.remotes, "origin") else None
        return await asyncio.to_thread(_read)

    def get_commit_log(self, max_count: int = 10) -> List[Dict[str, Any]]:
        """Retrieve recent commit history."""
        with self._state_lock:
            repo = self.repo
            commits = []
            try:
                for commit in repo.iter_commits(max_count=max_count):
                    commits.append({
                        "sha": commit.hexsha,
                        "short_sha": commit.hexsha[:7],
                        "message": commit.message.strip(),
                        "author": commit.author.name,
                        "authored_datetime": commit.authored_datetime.isoformat(),
                    })
            except ValueError:
                # Empty repository without commits
                pass
            return commits

    def cleanup(self) -> None:
        """Remove the workspace directory from disk."""
        with self._state_lock:
            validate_workspace_containment(self.workspace_path, self.settings.workspaces_root)
            if self._repo:
                self._repo.close()
                self._repo = None
            if self.workspace_path.exists():
                shutil.rmtree(self.workspace_path, ignore_errors=True)
                logger.info(f"Cleaned up workspace at {self.workspace_path}")
