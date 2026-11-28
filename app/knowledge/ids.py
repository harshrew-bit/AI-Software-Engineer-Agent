"""Deterministic identifier and path-encoding helpers (Milestone 2B.2a)."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Optional
from urllib.parse import quote, urlsplit

_SCP_REMOTE_RE = re.compile(r"^(?:[^@/\s]+@)?([^:/\s]+):(.+)$")


def encode_id_path(path: str) -> str:
    """URL-escape reserved ID delimiters while keeping '/' readable."""
    return quote(path, safe="/-._~")


def _strip_netloc_userinfo(netloc: str) -> str:
    """Remove any userinfo component ('user@' or 'user:pass@') from a URL netloc."""
    if "@" in netloc:
        return netloc.rsplit("@", 1)[1]
    return netloc


def sanitize_remote_url(remote_url: Optional[str]) -> Optional[str]:
    """Strip all user-information from HTTP(S)/SSH URLs while preserving host, port, and path."""
    if not remote_url:
        return None
    raw = remote_url.strip()
    if not raw:
        return None
    if "://" not in raw:
        return raw

    try:
        parts = urlsplit(raw)
    except ValueError:
        return None

    sanitized_netloc = _strip_netloc_userinfo(parts.netloc)
    if not sanitized_netloc:
        return None
    return parts._replace(netloc=sanitized_netloc).geturl()


def normalize_remote_slug(remote_url: Optional[str]) -> Optional[str]:
    """Normalize a Git remote URL into '<host>/<owner>/<repo>' or return None if unusable."""
    if not remote_url:
        return None
    raw = remote_url.strip()
    if not raw:
        return None

    host = ""
    repo_path = ""

    if "://" in raw:
        try:
            parts = urlsplit(raw)
            port = parts.port
        except ValueError:
            return None
        if parts.scheme.lower() == "file" or not parts.hostname:
            return None
        host = parts.hostname.lower()
        if port is not None:
            host = f"{host}:{port}"
        repo_path = parts.path
    else:
        scp_match = _SCP_REMOTE_RE.fullmatch(raw)
        if not scp_match:
            return None
        host = scp_match.group(1).lower()
        repo_path = scp_match.group(2)

    cleaned_path = repo_path.strip("/")
    if cleaned_path.lower().endswith(".git"):
        cleaned_path = cleaned_path[:-4]
    cleaned_path = cleaned_path.strip("/").lower()

    if not host or not cleaned_path:
        return None
    return f"{host}/{cleaned_path}"


def make_repository_id(repo_root: Path, remote_url: Optional[str] = None) -> str:
    """Build canonical RepositoryEntity ID from normalized remote or resolved local path."""
    slug = normalize_remote_slug(remote_url)
    if slug is not None:
        return f"repo:git:{encode_id_path(slug)}"
    resolved = str(repo_root.resolve())
    digest12 = hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:12]
    return f"repo:local:{digest12}"


def make_directory_id(repo_id: str, rel_posix_path: str) -> str:
    """Build deterministic DirectoryEntity ID."""
    return f"dir:{repo_id}:{encode_id_path(rel_posix_path)}"


def make_module_id(repo_id: str, file_path: str) -> str:
    """Build deterministic ModuleEntity ID."""
    return f"mod:{repo_id}:{encode_id_path(file_path)}"


def make_symbol_id(
    repo_id: str,
    file_path: str,
    qualified_name: str,
    occurrence_index: int = 1,
) -> str:
    """Build deterministic SymbolEntity ID with @<occurrence_index> for duplicates."""
    base = f"sym:{repo_id}:{encode_id_path(file_path)}#{encode_id_path(qualified_name)}"
    if occurrence_index > 1:
        return f"{base}@{occurrence_index}"
    return base


def make_configuration_id(repo_id: str, file_path: str) -> str:
    """Build deterministic ConfigurationEntity ID."""
    return f"cfg:{repo_id}:{encode_id_path(file_path)}"


def make_dependency_id(repo_id: str, ecosystem: str, normalized_name: str) -> str:
    """Build deterministic DependencyEntity ID."""
    return f"dep:{repo_id}:{ecosystem}:{normalized_name}"


def make_framework_id(repo_id: str, normalized_name: str) -> str:
    """Build deterministic FrameworkEntity ID."""
    return f"fw:{repo_id}:{normalized_name}"


def make_import_observation_id(module_id: str, line_number: int, ordinal: int = 0) -> str:
    """Build deterministic ImportObservation ID."""
    return f"imp:{module_id}:L{line_number}:{ordinal}"


def make_import_resolution_id(observation_id: str, binding_ordinal: int) -> str:
    """Build deterministic ImportResolution ID."""
    return f"res:{observation_id}:{binding_ordinal}"


def make_edge_id(
    relation_type: str,
    source_id: str,
    target_id: str,
    observation_id: Optional[str] = None,
) -> str:
    """Build deterministic KnowledgeEdge ID."""
    if relation_type == "IMPORTS":
        if not observation_id:
            raise ValueError("IMPORTS edge ID requires observation_id")
        return f"edge:IMPORTS:{source_id}->{target_id}#{observation_id}"
    return f"edge:{relation_type}:{source_id}->{target_id}"


def make_snapshot_id(
    repo_id: str,
    commit_or_dirty: str,
    content_fingerprint: str,
    schema_version: str,
    scanner_version: str,
) -> str:
    """Build deterministic RepositorySnapshot ID."""
    return f"snap:{repo_id}:{commit_or_dirty}:{content_fingerprint}:{schema_version}:{scanner_version}"
