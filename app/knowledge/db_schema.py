"""Independent SQLAlchemy Core SQLite DDL schema for repository knowledge snapshots (M2C.1)."""

from __future__ import annotations

import re

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    MetaData,
    PrimaryKeyConstraint,
    Table,
    Text,
    UniqueConstraint,
)

from app.knowledge.hashing import SUPPORTED_SNAPSHOT_GRAPH_DIGEST_VERSIONS

_DIGEST_VERSION_TOKEN_RE = re.compile(r"^[a-z0-9_]+$")
if not SUPPORTED_SNAPSHOT_GRAPH_DIGEST_VERSIONS:
    raise RuntimeError("SUPPORTED_SNAPSHOT_GRAPH_DIGEST_VERSIONS must not be empty")
for _digest_ver in SUPPORTED_SNAPSHOT_GRAPH_DIGEST_VERSIONS:
    if not _DIGEST_VERSION_TOKEN_RE.fullmatch(_digest_ver):
        raise RuntimeError(
            f"Invalid snapshot graph digest version token in registry: {_digest_ver!r}"
        )
_SUPPORTED_GRAPH_DIGEST_VERSIONS_SQL = ", ".join(
    f"'{ver}'" for ver in SUPPORTED_SNAPSHOT_GRAPH_DIGEST_VERSIONS
)

# Dedicated MetaData keeps M2C knowledge tables independent of app.models.db_models.Base.
knowledge_metadata = MetaData()

repository_snapshots_table = Table(
    "repository_snapshots",
    knowledge_metadata,
    Column("id", Text, primary_key=True),
    Column("repo_id", Text, nullable=False),
    Column("commit_sha", Text, nullable=True),
    Column("content_fingerprint", Text, nullable=False),
    Column("schema_version", Text, nullable=False),
    Column("scanner_version", Text, nullable=False),
    Column("graph_digest_version", Text, nullable=True),
    Column("graph_sha256", Text, nullable=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
    CheckConstraint(
        "length(content_fingerprint) = 64",
        name="ck_snapshots_content_fingerprint_len",
    ),
    CheckConstraint(
        "(graph_sha256 IS NULL AND graph_digest_version IS NULL) "
        "OR ("
        "graph_sha256 IS NOT NULL "
        "AND graph_digest_version IS NOT NULL "
        "AND length(graph_sha256) = 64 "
        f"AND graph_digest_version IN ({_SUPPORTED_GRAPH_DIGEST_VERSIONS_SQL})"
        ")",
        name="ck_snapshots_graph_digest",
    ),
    Index("ix_snapshots_repo_commit", "repo_id", "commit_sha"),
    Index("ix_snapshots_repo_created", "repo_id", "created_at", "id"),
)

discovered_files_table = Table(
    "discovered_files",
    knowledge_metadata,
    Column(
        "snapshot_id",
        Text,
        ForeignKey("repository_snapshots.id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column("file_path", Text, nullable=False),
    Column("size_bytes", Integer, nullable=False),
    Column("extension", Text, nullable=False),
    Column("language", Text, nullable=True),
    Column("is_binary", Boolean, nullable=False),
    Column("is_test_file", Boolean, nullable=False),
    Column("skipped_reason", Text, nullable=True),
    PrimaryKeyConstraint("snapshot_id", "file_path", name="pk_discovered_files"),
    CheckConstraint("size_bytes >= 0", name="ck_discovered_files_size_nonneg"),
    Index("ix_discovered_files_lang", "snapshot_id", "language"),
)

file_fingerprints_table = Table(
    "file_fingerprints",
    knowledge_metadata,
    Column(
        "snapshot_id",
        Text,
        ForeignKey("repository_snapshots.id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column("file_path", Text, nullable=False),
    Column("size_bytes", Integer, nullable=False),
    Column("content_status", Text, nullable=False),
    Column("file_sha256", Text, nullable=True),
    PrimaryKeyConstraint("snapshot_id", "file_path", name="pk_file_fingerprints"),
    ForeignKeyConstraint(
        ["snapshot_id", "file_path"],
        ["discovered_files.snapshot_id", "discovered_files.file_path"],
        ondelete="RESTRICT",
        name="fk_file_fingerprints_discovered_file",
    ),
    CheckConstraint("size_bytes >= 0", name="ck_file_fingerprints_size_nonneg"),
    CheckConstraint(
        "content_status IN ('hashed', 'skipped_oversized', 'skipped_binary', 'unreadable')",
        name="ck_file_fingerprints_status",
    ),
    CheckConstraint(
        "(content_status = 'hashed' AND file_sha256 IS NOT NULL AND length(file_sha256) = 64) "
        "OR (content_status != 'hashed' AND file_sha256 IS NULL)",
        name="ck_file_fingerprints_sha256",
    ),
)

knowledge_nodes_table = Table(
    "knowledge_nodes",
    knowledge_metadata,
    Column(
        "snapshot_id",
        Text,
        ForeignKey("repository_snapshots.id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column("entity_id", Text, nullable=False),
    Column("entity_type", Text, nullable=False),
    Column("ordinal", Integer, nullable=False),
    Column("file_path", Text, nullable=True),
    Column("qualified_name", Text, nullable=True),
    Column("content_hash", Text, nullable=False),
    Column("payload_json", Text, nullable=False),
    PrimaryKeyConstraint("snapshot_id", "entity_id", name="pk_knowledge_nodes"),
    UniqueConstraint(
        "snapshot_id",
        "entity_type",
        "ordinal",
        name="uq_knowledge_nodes_type_ordinal",
    ),
    CheckConstraint(
        "entity_type IN ('Repository', 'Directory', 'Configuration', 'Dependency', 'Framework', 'Module', 'Symbol')",
        name="ck_knowledge_nodes_entity_type",
    ),
    CheckConstraint("ordinal >= 0", name="ck_knowledge_nodes_ordinal_nonneg"),
    CheckConstraint(
        "length(content_hash) = 64",
        name="ck_knowledge_nodes_content_hash_len",
    ),
    Index("ix_nodes_type_path", "snapshot_id", "entity_type", "file_path"),
    Index("ix_nodes_type_qname", "snapshot_id", "entity_type", "qualified_name"),
)

knowledge_edges_table = Table(
    "knowledge_edges",
    knowledge_metadata,
    Column(
        "snapshot_id",
        Text,
        ForeignKey("repository_snapshots.id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column("edge_id", Text, nullable=False),
    Column("relation_type", Text, nullable=False),
    Column("source_id", Text, nullable=False),
    Column("target_id", Text, nullable=False),
    Column("origin", Text, nullable=False),
    Column("payload_json", Text, nullable=False),
    PrimaryKeyConstraint("snapshot_id", "edge_id", name="pk_knowledge_edges"),
    ForeignKeyConstraint(
        ["snapshot_id", "source_id"],
        ["knowledge_nodes.snapshot_id", "knowledge_nodes.entity_id"],
        ondelete="RESTRICT",
        name="fk_knowledge_edges_source_node",
    ),
    ForeignKeyConstraint(
        ["snapshot_id", "target_id"],
        ["knowledge_nodes.snapshot_id", "knowledge_nodes.entity_id"],
        ondelete="RESTRICT",
        name="fk_knowledge_edges_target_node",
    ),
    CheckConstraint(
        "relation_type IN ('CONTAINS', 'DEFINES', 'IMPORTS', 'DECLARES', 'USES_FRAMEWORK', 'TESTS')",
        name="ck_knowledge_edges_relation_type",
    ),
    CheckConstraint(
        "origin IN ('FACT', 'INFERENCE')",
        name="ck_knowledge_edges_origin",
    ),
    Index("ix_edges_source", "snapshot_id", "source_id", "relation_type"),
    Index("ix_edges_target", "snapshot_id", "target_id", "relation_type"),
)

import_resolutions_table = Table(
    "import_resolutions",
    knowledge_metadata,
    Column(
        "snapshot_id",
        Text,
        ForeignKey("repository_snapshots.id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column("resolution_id", Text, nullable=False),
    Column("observation_id", Text, nullable=False),
    Column("binding_ordinal", Integer, nullable=False),
    Column("imported_name", Text, nullable=False),
    Column("local_name", Text, nullable=False),
    Column("local_alias", Text, nullable=True),
    Column("source_module_id", Text, nullable=False),
    Column("target_kind", Text, nullable=False),
    Column("target_id", Text, nullable=True),
    Column("resolved_symbol_id", Text, nullable=True),
    Column("payload_json", Text, nullable=False),
    PrimaryKeyConstraint(
        "snapshot_id",
        "observation_id",
        "binding_ordinal",
        name="pk_import_resolutions",
    ),
    UniqueConstraint(
        "snapshot_id",
        "resolution_id",
        name="uq_import_resolutions_id",
    ),
    ForeignKeyConstraint(
        ["snapshot_id", "source_module_id"],
        ["knowledge_nodes.snapshot_id", "knowledge_nodes.entity_id"],
        ondelete="RESTRICT",
        name="fk_import_resolutions_source_module",
    ),
    ForeignKeyConstraint(
        ["snapshot_id", "target_id"],
        ["knowledge_nodes.snapshot_id", "knowledge_nodes.entity_id"],
        ondelete="RESTRICT",
        name="fk_import_resolutions_target_node",
    ),
    ForeignKeyConstraint(
        ["snapshot_id", "resolved_symbol_id"],
        ["knowledge_nodes.snapshot_id", "knowledge_nodes.entity_id"],
        ondelete="RESTRICT",
        name="fk_import_resolutions_resolved_symbol",
    ),
    CheckConstraint("binding_ordinal >= 0", name="ck_import_resolutions_ordinal_nonneg"),
    CheckConstraint(
        "target_kind IN ('internal_module', 'stdlib', 'external_dependency', 'ambiguous', 'unresolved')",
        name="ck_import_resolutions_target_kind",
    ),
    CheckConstraint(
        "(target_kind IN ('internal_module', 'external_dependency') AND target_id IS NOT NULL) "
        "OR (target_kind NOT IN ('internal_module', 'external_dependency') AND target_id IS NULL)",
        name="ck_import_resolutions_target_id",
    ),
    CheckConstraint(
        "resolved_symbol_id IS NULL OR target_kind = 'internal_module'",
        name="ck_import_resolutions_resolved_symbol_kind",
    ),
    Index("ix_import_resolutions_kind", "snapshot_id", "target_kind"),
    Index("ix_import_resolutions_module", "snapshot_id", "source_module_id"),
)

generated_annotations_table = Table(
    "generated_annotations",
    knowledge_metadata,
    Column("entity_id", Text, nullable=False),
    Column("content_hash", Text, nullable=False),
    Column("summary", Text, nullable=False),
    Column("provider", Text, nullable=False),
    Column("model", Text, nullable=False),
    Column("generated_at", DateTime(timezone=True), nullable=False),
    PrimaryKeyConstraint("entity_id", "content_hash", name="pk_generated_annotations"),
)

__all__ = [
    "discovered_files_table",
    "file_fingerprints_table",
    "generated_annotations_table",
    "import_resolutions_table",
    "knowledge_edges_table",
    "knowledge_metadata",
    "knowledge_nodes_table",
    "repository_snapshots_table",
]
