# M2D.1 Design Proposal — OKF (Open Knowledge Format) Serialization

**Status**: Revised Design Proposal (No Code Implemented)
**Target Milestone**: M2D — OKF Markdown Serialization
**Baseline**: M2C.2b (`7c4dc1b38d68965ac3e23aa90248e4bbbe05e274`, 199 passing tests)
**Primary Inspected Sources**:
- [`app/knowledge/schema.py`](../../app/knowledge/schema.py)
- [`app/knowledge/builder.py`](../../app/knowledge/builder.py)
- [`app/knowledge/validator.py`](../../app/knowledge/validator.py)
- [`app/knowledge/hashing.py`](../../app/knowledge/hashing.py)
- [`app/knowledge/db_schema.py`](../../app/knowledge/db_schema.py)
- [`app/knowledge/sqlite_store.py`](../../app/knowledge/sqlite_store.py)
- [`docs/design/repository-knowledge-schema.md`](repository-knowledge-schema.md)
- [`docs/design/sqlite-persistence-plan.md`](sqlite-persistence-plan.md)
- [`pyproject.toml`](../../pyproject.toml)
- [`tests/unit/test_knowledge_builder_and_validator.py`](../../tests/unit/test_knowledge_builder_and_validator.py)
- [`tests/unit/test_knowledge_sqlite_store.py`](../../tests/unit/test_knowledge_sqlite_store.py)

---

## 1. Current Architecture Findings

Inspecting the repository establishes the following facts about the implemented knowledge stack:

1. **Canonical Domain Model (`app/knowledge/schema.py`)**:
   - `RepositorySnapshot` is the validated top-level graph container holding `repository` (`RepositoryEntity`), `directories` (`DirectoryEntity`), `configurations` (`ConfigurationEntity`), `dependencies` (`DependencyEntity`), `frameworks` (`FrameworkEntity`), `modules` (`ModuleEntity`), `symbols` (`SymbolEntity`), `file_inventory` (`DiscoveredFile`), `file_fingerprints` (`FileFingerprint`), `import_resolutions` (`ImportResolution`), and `edges` (`KnowledgeEdge`).
   - `ModuleEntity.import_observations` embeds lossless `ImportObservation` records (`bindings` with contiguous `binding_ordinal`, `imported_name`, `local_alias`, `is_from_import`, `level`, `line_number`, `FactProvenance`).
   - `KnowledgeEdge` enforces 6 relation types (`CONTAINS`, `DEFINES`, `IMPORTS`, `DECLARES`, `USES_FRAMEWORK`, `TESTS`) with strict `FactProvenance` vs `InferenceProvenance` discrimination and structured `metadata`.
   - `ArchitectureComponentEntity`, `BELONGS_TO` edges, and `KnowledgeDocumentEntity` are **not** defined in `schema.py` (intentionally deferred/excluded per `repository-knowledge-schema.md` Sections 1.1 & 2.9).

2. **Assembly & Validation (`app/knowledge/builder.py`, `app/knowledge/validator.py`)**:
   - `KnowledgeGraphBuilder` produces deterministic canonical ordering (`directories` by `path`, `configurations` by `file_path`, `dependencies`/`frameworks`/`edges` by `id`, `modules` by `file_path`, `symbols` grouped by `modules` in AST DFS preorder, `import_resolutions` by `(observation_id, binding_ordinal)`).
   - `validate_repository_snapshot(..., raise_on_error=True)` enforces ID uniqueness, referential integrity, edge/collection parity, `supporting_fact_ids` closure, and canonical ordering.

3. **Persistence, Hashing, & Dependencies (`app/knowledge/sqlite_store.py`, `app/knowledge/hashing.py`, `pyproject.toml`)**:
   - `SQLiteKnowledgeStore` persists and reconstructs an exact, validated `RepositorySnapshot` asynchronously (`load_snapshot()`, `get_latest_snapshot()`).
   - `hashing.py` computes deterministic 64-char SHA-256 `content_hash` digests (`fact_hash`, `import_observation_hash`, `inference_hash`) stored in `knowledge_nodes.content_hash`.
   - `generated_annotations` exists in `db_schema.py` keyed by `(entity_id, content_hash)` and remains empty in M2C/M2D.
   - `PyYAML` (`yaml`) is installed transitively in `.venv`, but is **not** yet declared as a direct dependency in `pyproject.toml`.

---

## 2. Proposed Directory Structure

OKF exports a self-contained, deterministic directory tree per export target (`output_dir`):

```text
<output_dir>/
├── okf_manifest.json
├── repository.md
├── configurations/
│   ├── pyproject_toml__4a91c2.md
│   └── setup_py__8f10d4.md
├── dependencies/
│   ├── python__fastapi__3c81e0.md
│   └── python__scikit-learn__91b20a.md
├── modules/
│   ├── app__init_py__0e12a9.md
│   ├── app_calc_py__7d44b1.md
│   └── app_service_py__c309f8.md
└── tests/
    └── tests_test_calc_py__51e8c3.md
```

- **Why no `architecture/` directory in M2D**: `ArchitectureComponentEntity` and `BELONGS_TO` are deferred to M2D+/M2F (`repository-knowledge-schema.md` Section 1.1).
- **Why `okf_manifest.json` lives alongside Markdown**: Preserves Option B (`repository-knowledge-schema.md` Section 2.9), keeping OKF document index records out of SQLite `knowledge_nodes` and `knowledge_edges`.
- **Collision-safe naming**: Base names use `<sanitized_slug>__<sha256_12(entity.id)>.md`, verified against a registry-wide uniqueness set (`seen_doc_paths`) in canonical order with deterministic fallback to the full 64-character SHA-256 digest and counter (`-dup2`, ...) if any suffix collision ever occurs.

---

## 3. Entity-to-Document & Relationship Mapping

### 3.1 Complete Entity Location Registry

Before rendering any Markdown, the serializer builds a deterministic `_EntityTarget(doc_path: str, anchor: Optional[str])` registry covering **every** entity ID in `RepositorySnapshot`:

| Entity / Record Type | Granularity | `doc_path` | Deterministic `anchor` |
|---|---|---|---|
| `RepositoryEntity` (`repo.id`) | Standalone | `repository.md` | `None` |
| `DirectoryEntity` (`dir.id`) | Embedded in `repository.md` | `repository.md` | `#dir-<slug>--<hash12(dir.id)>` |
| `FrameworkEntity` (`fw.id`) | Embedded in `repository.md` | `repository.md` | `#fw-<slug>--<hash12(fw.id)>` |
| `DiscoveredFile` & `FileFingerprint` | Embedded table row in `repository.md` | `repository.md` | `#file-<slug(path)>--<hash12(path)>` *(shared section anchor `#file-inventory` preserved above table)* |
| `ConfigurationEntity` (`cfg.id`) | Standalone | `configurations/<slug>__<hash12(cfg.id)>.md` | `None` |
| `DependencyEntity` (`dep.id`) | Standalone | `dependencies/<eco>__<pkg>__<hash12(dep.id)>.md` | `None` |
| `ModuleEntity` (`is_test_file=False`) | Standalone | `modules/<slug>__<hash12(mod.id)>.md` | `None` |
| `ModuleEntity` (`is_test_file=True`) | Standalone | `tests/<slug>__<hash12(mod.id)>.md` | `None` |
| `SymbolEntity` (`sym.id`) | Embedded in owning module doc | `<owner_module_doc_path>` | `#sym-<qname_slug>--<hash12(sym.id)>` |
| `ImportObservation` (`obs.id`) | Embedded in owning module doc | `<owner_module_doc_path>` | `#imp-l<line>--<hash12(obs.id)>` |
| `ImportResolution` (`res.resolution_id`) | Embedded in owning module doc | `<owner_module_doc_path>` | `#res-l<line>-<ord>--<hash12(res.resolution_id)>` |

- **Deterministic Collision Detection & Resolution**: Truncated hash prefixes (e.g., 12-char SHA-256) reduce slug overlap but do **not** by themselves guarantee zero collisions. Therefore, registry construction walks entities in deterministic canonical order (`Repository`, `Directory` by `path`, `Framework` by `id`, `Configuration` by `file_path`, `Dependency` by `id`, `Module` by `file_path`, `Symbol` in module-grouped AST DFS preorder, `ImportObservation` in statement order, `ImportResolution` by `(observation_id, binding_ordinal)`, and `file_inventory` by `path`) while maintaining `seen_doc_paths` and per-document `seen_anchors[doc_path]`:
  1. Start from `<slug>--<sha256_12(canonical_key)>` (or `__<sha256_12(canonical_key)>` for filenames).
  2. If that candidate already exists in `seen_doc_paths` / `seen_anchors[doc_path]`, promote immediately to the **full 64-character SHA-256 hex digest** (`<sha256_64(canonical_key)>`).
  3. If a conflict still remains, append a deterministic monotonic suffix (`-dup2`, `-dup3`, ...) until unique, and assert final registry cardinality before rendering.
- Each `DiscoveredFile(path=...)` and its paired `FileFingerprint(file_path=...)` resolve to the **same** row anchor `#file-<slug(path)>--<hash12(path)>` inside `repository.md`, while `#file-inventory` is preserved as the top-level section heading anchor for navigation. Non-Python, binary, oversized, and unreadable files all receive row anchors so no discovered-file fact is dropped.

### 3.2 All Six Graph Relation Types & Missing-Target Handling

Every persisted `KnowledgeEdge` in `snapshot.edges` resolves both `source_id` and `target_id` (plus any `supporting_fact_ids`) through the Entity Location Registry:

1. **`CONTAINS`** (`Repository|Directory -> Directory|Module|Configuration`): Rendered as the directory tree in `repository.md` linking to each child document/anchor, plus a reciprocal `contained_by` backlink in each child document (`edge_id`, `metadata["path"]`).
2. **`DEFINES`** (`Module -> Symbol`): Rendered inside the owning module doc in AST DFS preorder (`#sym-...` anchor, `kind`, `start_line`–`end_line`, `parent_symbol_id` link if nested).
3. **`IMPORTS`** (`Module -> Module|Dependency`): Rendered in the importing module doc with `edge_id`, `observation_id` anchor (`#imp-...`), `line_number`, `bindings`, target relative link (`../modules/...` or `../dependencies/...`), and `InferenceProvenance`; reciprocal incoming `IMPORTS` backlinks appear on the target module/dependency doc. Non-edge `ImportResolution` records (`stdlib`, `ambiguous`, `unresolved`) are rendered in the importing module doc's import table (`candidate_target_ids` linked when `ambiguous`).
4. **`DECLARES`** (`Configuration -> Dependency`): Rendered in `configurations/*.md` linking to `../dependencies/...` with `declarations: [{group, specifier}]`, and reciprocally in `dependencies/*.md` linking back to `../configurations/...`.
5. **`USES_FRAMEWORK`** (`Repository -> Framework`): Rendered in `repository.md` linking to `#fw-...`, with clickable links for every `supporting_fact_ids` entry (`DependencyEntity` -> `dependencies/*.md`, `ImportObservation` -> `modules/*.md#imp-...`).
6. **`TESTS`** (`Symbol[test_case] -> Symbol|Module`): Rendered in `tests/*.md` linking test symbol (`#sym-...`) to target module/symbol (`../modules/...#sym-...`) with all `TestEvidenceRecord`s and `supporting_fact_ids` links; reciprocal incoming `TESTS` backlinks appear on the target module doc.

**Missing or invalid relationship targets**:
- When `validate=True` (default), `validate_repository_snapshot(snapshot, raise_on_error=True)` rejects dangling edge endpoints, dangling `supporting_fact_ids`, or missing `ImportObservation`s upfront with `GraphValidationError`.
- When `validate=False`, `_resolve_entity_target(entity_id)` **still** fails loudly with `OKFSerializationError` if any persisted `KnowledgeEdge` (`source_id`, `target_id`) or `supporting_fact_ids` entry is missing from the Entity Location Registry — **never** silently omitting a persisted relationship or emitting a broken link.

### 3.3 Deterministic Relative Link Generation

All Markdown cross-links are computed by a single pure helper that validates both paths as normalized relative POSIX paths (rejecting empty strings, absolute paths starting with `/`, backslashes `\`, `.` / `..` traversal segments, and empty segments `//`) and uses `posixpath.relpath` — **never** hardcoded `"../"` prefixes:

```python
def _validate_relative_doc_path(path: str) -> PurePosixPath:
    if not path or "\\" in path or path.startswith("/"):
        raise OKFSerializationError(f"Invalid OKF relative document path: {path!r}")
    posix = PurePosixPath(path)
    if any(part in ("", ".", "..") for part in path.split("/")) or posix.as_posix() != path:
        raise OKFSerializationError(f"Unnormalized or traversing OKF document path: {path!r}")
    return posix


def compute_relative_link(
    source_doc_path: str,
    target_doc_path: str,
    target_anchor: Optional[str] = None,
) -> str:
    """Compute a deterministic POSIX relative Markdown link from source_doc_path to target_doc_path."""
    _validate_relative_doc_path(source_doc_path)
    target_posix = _validate_relative_doc_path(target_doc_path)

    if source_doc_path == target_doc_path:
        if target_anchor:
            return target_anchor if target_anchor.startswith("#") else f"#{target_anchor}"
        return target_posix.name

    source_dir = PurePosixPath(source_doc_path).parent.as_posix()
    rel_path = posixpath.relpath(target_doc_path, start=source_dir)
    if target_anchor:
        anchor = target_anchor if target_anchor.startswith("#") else f"#{target_anchor}"
        return f"{rel_path}{anchor}"
    return rel_path
```

| Link Direction | `source_doc_path` | `target_doc_path` (+ optional anchor) | Resolved Markdown Link |
|---|---|---|---|
| `modules/` → `modules/` | `modules/app_service_py__c309f8.md` | `modules/app_calc_py__7d44b1.md` + `#sym-calculator--f019a2` | `app_calc_py__7d44b1.md#sym-calculator--f019a2` |
| `tests/` → `modules/` | `tests/tests_test_calc_py__51e8c3.md` | `modules/app_calc_py__7d44b1.md` + `#sym-calculator-add--a921b4` | `../modules/app_calc_py__7d44b1.md#sym-calculator-add--a921b4` |
| `modules/` → `dependencies/` | `modules/app_calc_py__7d44b1.md` | `dependencies/python__pydantic__3c81e0.md` | `../dependencies/python__pydantic__3c81e0.md` |
| `configurations/` → `dependencies/` | `configurations/pyproject_toml__4a91c2.md` | `dependencies/python__pydantic__3c81e0.md` | `../dependencies/python__pydantic__3c81e0.md` |
| `repository.md` → embedded anchor | `repository.md` | `repository.md` + `#dir-app--a1b2c3` | `#dir-app--a1b2c3` |
| Same-document without anchor | `repository.md` | `repository.md` (`None`) | `repository.md` |

---

## 4. YAML Frontmatter, Composite Provenance, & Hash Semantics

### 4.1 Three-Tier Hash Semantics (Entity vs. Aggregate Document vs. Rendered Bytes)

OKF maintains three distinct SHA-256 digests without modifying [`app/knowledge/hashing.py`](../../app/knowledge/hashing.py):

| Digest | Covered Types & Computation (Verified Against `hashing.py`) | Sensitivity & Purpose |
|---|---|---|
| **`entity_content_hashes`** *(per-entity map)* | Computed **strictly** by [`hashing.py`](../../app/knowledge/hashing.py):<br>• `fact_hash()`: `RepositoryEntity`, `DirectoryEntity`, `ModuleEntity`, `SymbolEntity`, `ConfigurationEntity`, `DependencyEntity`<br>• `import_observation_hash()`: `ImportObservation`<br>• `inference_hash()`: `FrameworkEntity` | Directly verified in `hashing.py`: `ImportObservation` hashes `[module, bindings, is_from_import, level]` (excluding `id`, `line_number`, `provenance`); `SymbolEntity` excludes `repo_id`, `start_line`, `end_line`, `roles`, `provenance`; `ModuleEntity` excludes `repo_id`, `directory_id`, `size_bytes`, `line_count`, `test_framework`, `provenance` and hashes `sorted(import_observation_hash(...))`; `FrameworkEntity` hashes `[id, name, category, rule, confidence, sorted(supporting_fact_hashes)]`. Accordingly, `ModuleEntity`, `SymbolEntity`, and `ImportObservation` hashes are invariant to source-line shifts when their hashed projection fields remain unchanged; `RepositoryEntity` `fact_hash()` includes `language_stats.total_bytes` and can therefore change after blank lines are added; and `FrameworkEntity` hash stability depends on its supporting fact hashes remaining unchanged (since `inference_hash()` hashes the supporting facts listed in `provenance.supporting_fact_ids`, a supporting `RepositoryEntity` hash change when blank lines alter `language_stats.total_bytes` also changes the `FrameworkEntity` hash). Keys future `GeneratedAnnotation(entity_id, content_hash)` in SQLite. |
| **`aggregate_content_hash`** *(per-document semantic digest)* | Canonical JSON SHA-256 (`json.dumps(projection, sort_keys=True, separators=(",", ":"), ensure_ascii=False)`) over all records rendered in the document, explicitly covering **`ImportResolution`**, **`KnowledgeEdge`**, and **`DiscoveredFile`/`FileFingerprint`** (which do not have individual hashes in `hashing.py`). | Captures changes to **any** embedded entity, `ImportResolution`, outgoing/incoming `KnowledgeEdge`, or `repository.md` inventory row. Because `ImportResolution` (`observation_id`, `resolution_id`, `supporting_fact_ids`) and `KnowledgeEdge` (`edge.id`, `DEFINES` `start_line`/`end_line`, `IMPORTS` `line_number`) embed source line numbers, `aggregate_content_hash` is intentionally sensitive to line-number shifts even when `ModuleEntity`/`SymbolEntity`/`ImportObservation` entity hashes remain unchanged. |
| **`document_sha256`** *(per-file byte digest)* | `hashlib.sha256(rendered_utf8_lf_bytes).hexdigest()` over the exact UTF-8 LF-normalized Markdown file bytes written to disk. | Sensitive to every byte (frontmatter + Markdown prose + line numbers). Verifies export determinism and detects on-disk tampering/truncation via `okf_manifest.json`. |

**Canonical `aggregate_content_hash` Projection**:
1. `doc_type` and `primary_entity_id`.
2. `entity_hashes`: `sorted([eid, h] for eid, h in entity_content_hashes.items())` (covers primary entity + all embedded `SymbolEntity`, `DirectoryEntity`, `FrameworkEntity`, and `ImportObservation` hashes).
3. `import_resolutions`: for module/test docs, each `ImportResolution` ordered by `(observation_id, binding_ordinal)` projected to `(resolution_id, observation_id, binding_ordinal, imported_name, local_name, local_alias, target_kind, target_id, resolved_symbol_id, candidate_target_ids, resolved_module_name, unresolved_reason, provenance.rule, provenance.confidence, provenance.supporting_fact_ids)`.
4. `relationships`: all outgoing and incoming `KnowledgeEdge` records rendered in the document, sorted by `edge.id`, projected to `(edge.id, edge.relation_type, edge.source_id, edge.target_id, edge.metadata, edge.provenance.category, edge.provenance.rule_or_extraction_method, edge.provenance.confidence_or_none, edge.provenance.supporting_fact_ids_or_empty)`.
5. `file_inventory` (`repository.md` only): sorted `[df.path, df.size_bytes, df.extension, df.language, df.is_binary, df.is_test_file, df.skipped_reason, fp.content_status, fp.file_sha256]` pairs.

### 4.2 Composite Document Provenance

Because a single OKF Markdown document combines records with different provenance categories (e.g., `modules/*.md` combines `FACT` `ModuleEntity`/`SymbolEntity`/`ImportObservation`/`DEFINES` with `INFERENCE` `ImportResolution`/`IMPORTS`/`TESTS`; `repository.md` combines `FACT` `RepositoryEntity`/`DirectoryEntity`/`CONTAINS` with `INFERENCE` `FrameworkEntity`/`USES_FRAMEWORK`), **a composite document must never expose a single top-level `provenance:` block**.

Instead, OKF preserves per-record provenance at every level:
- **YAML Frontmatter**:
  - `primary_entity`: carries `id`, `entity_type`, `content_hash`, and its own `provenance` (`FactProvenance`).
  - `embedded_entities`: each embedded `SymbolEntity`, `DirectoryEntity`, `FrameworkEntity`, or `ImportObservation` carries its own `id`, `entity_type`, `content_hash`, and exact `provenance` (`FactProvenance` or `InferenceProvenance`).
  - `import_resolutions`: each carries its own `InferenceProvenance` (`category: "INFERENCE"`, `rule`, `confidence`, `supporting_fact_ids`).
  - `relationships`: each `CONTAINS`, `DEFINES`, `IMPORTS`, `DECLARES`, `USES_FRAMEWORK`, or `TESTS` entry carries its own `provenance`.
- **Markdown Body**: Each section/table explicitly displays the record's provenance category (`FACT` vs `INFERENCE`), `extraction_method` or `rule` + `confidence`, and clickable `supporting_fact_ids` links.

### 4.3 YAML Frontmatter Example (`modules/app_calc_py__7d44b1.md`)

```yaml
---
okf_version: "1.0.0"
doc_id: "doc:repo:git:github.com/example/calc:modules/app_calc_py__7d44b1.md"
doc_type: "module"
snapshot_id: "snap:repo:git:github.com/example/calc:a1b2c3d4...:9f8e7d6c...:1.0.0:0.1.0"
repo_id: "repo:git:github.com/example/calc"
commit_sha: "a1b2c3d4e5f6789012345678901234567890abcd"
content_fingerprint: "9f8e7d6c5b4a3210fedcba98765432100123456789abcdef0123456789abcdef"
schema_version: "1.0.0"
scanner_version: "0.1.0"
entity_id: "mod:repo:git:github.com/example/calc:app/calc.py"
entity_ids:
  - "mod:repo:git:github.com/example/calc:app/calc.py"
  - "sym:repo:git:github.com/example/calc:app/calc.py#Calculator"
  - "sym:repo:git:github.com/example/calc:app/calc.py#Calculator.add"
entity_content_hashes:
  "mod:repo:git:github.com/example/calc:app/calc.py": "8c2e..."
  "sym:repo:git:github.com/example/calc:app/calc.py#Calculator": "19af..."
  "sym:repo:git:github.com/example/calc:app/calc.py#Calculator.add": "3b71..."
aggregate_content_hash: "5e90..."
file_path: "app/calc.py"
module_name: "app.calc"
language: "Python"
is_test_file: false
primary_entity:
  id: "mod:repo:git:github.com/example/calc:app/calc.py"
  entity_type: "Module"
  content_hash: "8c2e..."
  provenance:
    category: "FACT"
    source_file: "app/calc.py"
    start_line: null
    end_line: null
    extraction_method: "ast_parser"
    commit_sha: "a1b2c3d4e5f6789012345678901234567890abcd"
    scanner_version: "0.1.0"
embedded_entities:
  - id: "sym:repo:git:github.com/example/calc:app/calc.py#Calculator"
    entity_type: "Symbol"
    content_hash: "19af..."
    anchor: "#sym-calculator--f019a2"
    provenance:
      category: "FACT"
      source_file: "app/calc.py"
      start_line: 3
      end_line: 6
      extraction_method: "ast_parser"
      commit_sha: "a1b2c3d4e5f6789012345678901234567890abcd"
      scanner_version: "0.1.0"
relationships:
  contained_by:
    edge_id: "edge:CONTAINS:dir:repo:git:github.com/example/calc:app->mod:repo:git:github.com/example/calc:app/calc.py"
    target_doc: "../repository.md#dir-app--a1b2c3"
    provenance:
      category: "FACT"
      source_file: "app/calc.py"
      extraction_method: "file_discovery"
      commit_sha: "a1b2c3d4e5f6789012345678901234567890abcd"
      scanner_version: "0.1.0"
  imports:
    - edge_id: "edge:IMPORTS:mod:repo:git:github.com/example/calc:app/calc.py->dep:repo:git:github.com/example/calc:python:pydantic#imp:mod:repo:git:github.com/example/calc:app/calc.py:L1:0"
      target_doc: "../dependencies/python__pydantic__3c81e0.md"
      provenance:
        category: "INFERENCE"
        rule: "normalized_dep_match"
        confidence: "high"
        supporting_fact_ids:
          - "imp:mod:repo:git:github.com/example/calc:app/calc.py:L1:0"
          - "dep:repo:git:github.com/example/calc:python:pydantic"
        commit_sha: "a1b2c3d4e5f6789012345678901234567890abcd"
        scanner_version: "0.1.0"
---
```

---

## 5. Manifest Responsibilities (`okf_manifest.json`)

Even with full-directory replacement, `okf_manifest.json` serves three essential roles without duplicating entity payloads, edge objects, or provenance trees (which already live in SQLite and `.md` frontmatter):

1. **Self-Contained Integrity Verification**: `validate_okf_directory(output_dir)` verifies that every listed `doc_path` exists on disk, no unexpected `.md` files exist, and every file's actual SHA-256 matches `document_sha256` (catching partial writes, external edits, or truncation).
2. **Fast Machine Index**: Exposes `snapshot_id`, `repo_id`, `commit_sha`, `content_fingerprint`, and per-document `(doc_id, doc_type, doc_path, entity_ids, entity_content_hash, document_sha256)` in one JSON read without parsing every Markdown file.
3. **M2E Readiness**: Stores `entity_content_hash` and `document_sha256` so future incremental updates can diff unchanged documents cleanly.

### Minimal `okf_manifest.json` Schema

```json
{
  "okf_version": "1.0.0",
  "snapshot_id": "snap:repo:git:github.com/example/calc:...",
  "repo_id": "repo:git:github.com/example/calc",
  "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
  "content_fingerprint": "9f8e7d6c...",
  "schema_version": "1.0.0",
  "scanner_version": "0.1.0",
  "documents": [
    {
      "doc_id": "doc:repo:git:github.com/example/calc:modules/app_calc_py__7d44b1.md",
      "doc_path": "modules/app_calc_py__7d44b1.md",
      "doc_type": "module",
      "entity_ids": [
        "mod:repo:git:github.com/example/calc:app/calc.py",
        "sym:repo:git:github.com/example/calc:app/calc.py#Calculator"
      ],
      "primary_entity_content_hash": "8c2e...",
      "aggregate_content_hash": "5e90...",
      "document_sha256": "d41d..."
    }
  ]
}
```

---

## 6. Architecture Decision: `RepositorySnapshot` vs. Direct SQLite Querying

- **Decision**: `OKFSerializer` operates synchronously on a validated **`RepositorySnapshot`** (`app/knowledge/okf_serializer.py`), paired with an optional thin async helper `export_snapshot_from_store(store, snapshot_id, output_dir)` that loads via `SQLiteKnowledgeStore.load_snapshot()` and offloads serialization with `await asyncio.to_thread(...)`.
- **Rationale**: Reuses `RepositorySnapshot`, `builder.py`, and `validator.py` invariants without duplicating JSON deserialization or edge-parity checks in SQL queries, keeps `OKFSerializer` pure and independent of SQLite and LangGraph, and prevents blocking export locks/disk I/O from stalling async event loops.

---

## 7. Staging, Directory Replacement, Concurrent Protection, & Crash Recovery

POSIX `os.replace(src, dst)` **cannot** atomically replace an existing **non-empty** directory (`ENOTEMPTY` / `EEXIST` on macOS and Linux), and concurrent exports targeting the same `output_dir` without synchronization are **not** safe (recovery scans and `os.replace` swaps would race).

### 7.0 Target-Scoped Artifact Namespacing
Every temporary, lock, and recovery artifact in `output_dir.parent` is strictly namespaced to the canonical `output_dir` identity using the **full 64-character SHA-256 digest** of `canonical_target` so sibling export targets sharing `output_dir.parent` never collide or interfere:
```python
canonical_target = str(output_dir.resolve())
target_tag = hashlib.sha256(canonical_target.encode("utf-8")).hexdigest()  # full 64-char hex digest
artifact_prefix = f".okf_{_sanitize_slug(output_dir.name, max_len=32)}__{target_tag}"
```
- Lockfile: `f"{artifact_prefix}.lock"`
- Staging dir: `f"{artifact_prefix}.staging.{os.getpid()}.{uuid4().hex[:8]}"`
- Backup dir: `f"{artifact_prefix}.backup.{os.getpid()}.{uuid4().hex[:8]}"`
- Corrupt quarantine dir: `f"{artifact_prefix}.corrupt.{os.getpid()}.{uuid4().hex[:8]}"`

### 7.1 Single-Writer Concurrent Export Lock (`_acquire_export_lock`)
Every export targeting `output_dir` acquires a **two-level single-writer lock** bounded by **one shared monotonic deadline** (`lock_timeout_seconds: float = 5.0`, `>= 0.0`, where `0.0` is fail-fast) before recovery and holds it across recovery, staging, validation, promotion, and cleanup:
```python
if lock_timeout_seconds < 0.0:
    raise ValueError("lock_timeout_seconds must be >= 0.0")
deadline = time.monotonic() + lock_timeout_seconds
```
1. **In-process lock acquisition against shared deadline**:
   - Retrieve a per-target `threading.Lock` keyed by `canonical_target` under a module-level registry mutex.
   - Compute `remaining = deadline - time.monotonic()`. If `lock_timeout_seconds == 0.0` or `remaining <= 0.0`, call `in_proc_lock.acquire(blocking=False)`; otherwise call `in_proc_lock.acquire(blocking=True, timeout=remaining)`.
   - If acquisition returns `False`, raise `OKFSerializationError` immediately.
2. **Cross-process advisory lock acquisition, guaranteed cleanup, & exception preservation**:
   - Once `in_proc_lock` is held, open `fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)`, poll `fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)` against the **same** `deadline` (`remaining = deadline - time.monotonic()`, sleeping `min(0.05, remaining)` on `BlockingIOError`), and never raise inside `finally` blocks so cleanup steps always run without masking an already-propagating exception:
     ```python
     in_proc_lock.acquire(...)  # Step 1 (against deadline)
     fd: Optional[int] = None
     flock_acquired = False
     primary_exc: Optional[BaseException] = None
     cleanup_errors: List[OSError] = []
     try:
         try:
             try:
                 output_dir.parent.mkdir(parents=True, exist_ok=True)
                 fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
                 while True:
                     try:
                         fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                         flock_acquired = True
                         break
                     except BlockingIOError as lock_err:
                         remaining = deadline - time.monotonic()
                         if lock_timeout_seconds == 0.0 or remaining <= 0.0:
                             raise OKFSerializationError(
                                 f"Timed out acquiring cross-process OKF lock for '{output_dir}'"
                             ) from lock_err
                         time.sleep(min(0.05, remaining))
             except OKFSerializationError:
                 raise
             except OSError as os_err:
                 raise OKFSerializationError(
                     f"Failed acquiring cross-process OKF lock for '{output_dir}': {os_err}"
                 ) from os_err

             yield
         except BaseException as exc:
             primary_exc = exc
             raise
         finally:
             if flock_acquired and fd is not None:
                 try:
                     fcntl.flock(fd, fcntl.LOCK_UN)
                 except OSError as unlock_err:
                     cleanup_errors.append(unlock_err)
             if fd is not None:
                 try:
                     os.close(fd)  # always attempted even if flock(LOCK_UN) failed
                 except OSError as close_err:
                     cleanup_errors.append(close_err)
     finally:
         in_proc_lock.release()  # always attempted even if unlock or close failed

     if primary_exc is None and cleanup_errors:
         details = "; ".join(str(err) for err in cleanup_errors)
         raise OKFSerializationError(
             f"OKF lock cleanup failed for '{output_dir}': {details}"
         ) from cleanup_errors[0]
     ```
   - This structure guarantees:
     1. `flock(LOCK_UN)` is always attempted when `flock_acquired` is `True`.
     2. `os.close(fd)` is always attempted when `fd` was opened, even if `flock(LOCK_UN)` failed.
     3. `in_proc_lock.release()` is always executed, even if unlocking or closing failed.
     4. If acquisition or `yield` already raised (`primary_exc is not None`), `finally` never raises, so `primary_exc` propagates untouched rather than being masked by a cleanup error.
     5. If acquisition and export succeeded (`primary_exc is None`) but unlock/close failed (`cleanup_errors` non-empty), the cleanup failure is raised after all three cleanup steps have run (leaving the lockfile on disk so `flock` inode semantics remain race-free for waiting processes; `validate_okf_directory()` only inspects `output_dir`).
3. **Async event loop behavior**:
   - Because `OKFSerializer.serialize()` is synchronous and performs blocking lock acquisition (`threading.Lock.acquire(timeout=...)`, `time.sleep` polling for `flock`) and synchronous filesystem I/O, calling it directly on an asyncio event loop thread would stall the event loop and risk self-contention/starvation across tasks on the same loop. Async callers (such as `export_snapshot_from_store()`) **must** run serialization via `await asyncio.to_thread(...)`.

### 7.2 Validity Criterion
A directory `D` is considered a **valid OKF export** if and only if `D.is_dir()` and `validate_okf_directory(D)` passes (`okf_manifest.json` parses cleanly, every listed `doc_path` exists with matching `document_sha256`, every frontmatter block is valid, and all Markdown links/anchors resolve).

### 7.3 Pre-Export Recovery Algorithm (`_recover_and_prepare_output_dir(output_dir, artifact_prefix)`)
Before creating a new staging directory, scan `output_dir.parent` using **only** `artifact_prefix`:
- `staging_dirs = sorted(parent.glob(f"{artifact_prefix}.staging.*"))`
- `backup_dirs = sorted(parent.glob(f"{artifact_prefix}.backup.*"))`
- `corrupt_dirs = sorted(parent.glob(f"{artifact_prefix}.corrupt.*"))`

Artifact directories belonging to sibling targets in the same parent directory are never scanned or touched.

1. **Staging & quarantine directories (`*.staging.*`, `*.corrupt.*`)**: Safe to delete (`shutil.rmtree`) *after* `output_dir` / `backup_dirs` recovery succeeds below.
2. **Case A — `backup_dirs` non-empty and `output_dir` missing** *(crash occurred between Step A and Step B)*:
   - Validate every directory in `backup_dirs`.
   - If **exactly 1** valid backup exists: restore `os.replace(valid_backup, output_dir)` (removing only invalid sibling backups after restore succeeds).
   - If **> 1** valid backups exist: **do not delete or guess**; raise `OKFSerializationError` listing the valid backup paths for manual selection.
   - If **0** valid backups exist: **do not delete** `backup_dirs`; raise `OKFSerializationError` requiring manual inspection.
3. **Case B — `backup_dirs` non-empty and `output_dir` exists** *(crash occurred right before Step C cleanup, or after partial swap)*:
   - Validate `output_dir`:
     - If `output_dir` is **valid**: all prior backups for `artifact_prefix` are obsolete; delete `backup_dirs` (`shutil.rmtree`).
     - If `output_dir` is **invalid/corrupt**: validate `backup_dirs`:
       - If **exactly 1** valid backup exists: **never delete that backup** — move corrupt `output_dir` to `f"{artifact_prefix}.corrupt.{os.getpid()}.{uuid4().hex[:8]}"`, execute `os.replace(valid_backup, output_dir)`, verify `output_dir` is valid, and only then delete the corrupt quarantine dir (plus any invalid backups).
       - If **0** or **> 1** valid backups exist: **do not delete anything**; raise `OKFSerializationError` requiring manual intervention.
4. **Case C — `output_dir` exists and `backup_dirs` is empty**: Delete any leftover `staging_dirs` and `corrupt_dirs` matching `artifact_prefix`; proceed normally.
5. **Case D — `output_dir` is missing and `backup_dirs` is empty** *(interrupted initial export or previously cleaned failed export with no prior valid `output_dir`)*: Delete **only** stale `staging_dirs` and `corrupt_dirs` matching the current `artifact_prefix` (`shutil.rmtree`), leaving all sibling-target directories untouched, and proceed cleanly with a fresh export.
6. **Restore / Cleanup Failure Handling**:
   - If `os.replace(backup_dir, output_dir)` fails during recovery or Step B rollback: raise `OKFSerializationError` naming both `backup_dir` and `output_dir` and **never** delete `backup_dir`.
   - If `shutil.rmtree(backup_dir)` fails in Step C *after* `output_dir` is already live and valid: do **not** roll back or fail the valid `output_dir`; record a structured cleanup warning on `OKFExportResult.warnings` so callers know `output_dir` succeeded and the stale backup remains for retry/cleanup.

### 7.4 Export & Swap Pipeline
1. Acquire `_acquire_export_lock(output_dir, lock_timeout_seconds=...)`.
2. Run `_recover_and_prepare_output_dir(output_dir, artifact_prefix)`.
3. Stage all `.md` files (UTF-8, `\n`) and `okf_manifest.json` in `output_dir.parent / f"{artifact_prefix}.staging.{os.getpid()}.{uuid4().hex[:8]}"` and run `validate_okf_directory(staging_dir)`. On any failure, remove `staging_dir` in `finally:` — `output_dir` stays untouched.
4. If `output_dir` does not exist: `os.replace(staging_dir, output_dir)`.
5. If `output_dir` exists:
   - Step A: `os.replace(output_dir, backup_dir)` (`backup_dir = output_dir.parent / f"{artifact_prefix}.backup.{os.getpid()}.{uuid4().hex[:8]}"`)
   - Step B: `os.replace(staging_dir, output_dir)` (on `OSError`, attempt `os.replace(backup_dir, output_dir)` before raising `OKFSerializationError`; never delete `backup_dir` on failed restore)
   - Step C: `shutil.rmtree(backup_dir)` (recording a warning in `OKFExportResult.warnings` if cleanup fails).

---

## 8. Dependency Management (`PyYAML`)

- **Decision**: Make **`PyYAML>=6.0`** an **explicit** direct dependency in `pyproject.toml` during **M2D.2** (not in M2D.1).
- **Rationale**: `PyYAML` is already installed transitively in `.venv`, so adding it explicitly introduces zero new external packages at runtime while eliminating fragile reliance on transitive installation. `yaml.safe_dump(..., sort_keys=False, allow_unicode=True)` and `yaml.safe_load(...)` ensure safe, spec-compliant YAML escaping for special characters, multiline docstrings, and `null`/boolean values.

---

## 9. Testing Strategy (`tests/unit/test_knowledge_okf_serializer.py`)

Tests are explicitly separated into **unit tests** and **filesystem integration tests**:

### 9.1 Unit Tests (In-Memory / Rendering & Validation Logic)
1. **Entity-to-Document & Anchor Mapping**: Deterministic paths and anchors for all entity types, duplicate `@overload` symbols (`@2`), path slug collisions (`app/utils.py` vs `app_utils.py`), and special characters/Unicode.
2. **100% Relationship & Resolution Coverage**: Verify all 6 edge types (`CONTAINS`, `DEFINES`, `IMPORTS`, `DECLARES`, `USES_FRAMEWORK`, `TESTS`) and all 5 `ImportResolution` kinds (`internal_module`, `stdlib`, `external_dependency`, `ambiguous`, `unresolved`) appear with exact IDs and provenance.
3. **Missing/Invalid Target Rejection**: Verify dangling edge endpoints or `supporting_fact_ids` raise `GraphValidationError` (`validate=True`) and `OKFSerializationError` (`validate=False`) without silent omission.
4. **Hash Semantics & Document Determinism**: Verify `entity_content_hash` matches `hashing.py`, `document_sha256` matches rendered bytes, and repeated exports produce identical `document_sha256` digests across all files.
5. **Validator Negative Cases**: Broken relative link, missing `#anchor`, malformed YAML frontmatter, and `document_sha256` mismatch against `okf_manifest.json` all raise `OKFValidationError`.

### 9.2 Filesystem Integration Tests (`tmp_path` + `SQLiteKnowledgeStore`)
1. **Full Export & Stale-File Pruning**: Export complex snapshot, remove a module/dependency, re-export to same `output_dir`, and verify stale `.md` files are gone and `validate_okf_directory()` passes.
2. **Failed Export Recovery**: Inject an `OSError` during `os.replace(staging_dir, output_dir)` (Step B) and a validation failure during staging when `output_dir` already holds an earlier valid export -> verify prior `output_dir` files and `okf_manifest.json` remain byte-for-byte intact and no target-scoped staging/backup dirs leak.
3. **Interrupted Export & Sibling Target Isolation Recovery**: Place simulated leftover `<prefix>.staging.*` / `<prefix>.backup.*` directories next to `output_dir`, alongside an active export/staging dir belonging to a sibling target (`sibling_target`) in the same `parent` -> verify recovery restores/cleans only `output_dir`'s artifacts and leaves the sibling target completely untouched.
4. **Concurrent Export Lock & Async Integration**: Verify fail-fast/timeout `OKFSerializationError` when lock is held, partial-acquisition release of `threading.Lock` if `flock` fails, and non-blocking `await asyncio.to_thread(...)` execution via `export_snapshot_from_store()` + `SQLiteKnowledgeStore`.

---

## 10. Proposed Implementation Milestones & Deferred Decisions

1. **M2D.2 — Core OKF Serializer & Validator**:
   - Declare `PyYAML>=6.0` in `pyproject.toml`.
   - Implement `app/knowledge/okf_serializer.py` (`OKFSerializer`, `OKFExportResult`, `KnowledgeDocumentRecord`, `validate_okf_directory()`, `export_snapshot_from_store()`, `OKFSerializationError`, `OKFValidationError`).
2. **M2D.3 — OKF Unit & Filesystem Integration Test Suite**:
   - Implement `tests/unit/test_knowledge_okf_serializer.py` covering Section 9 and run the full isolated repository test suite.

### Explicit Tradeoffs & Deferred Decisions
- **Curated multi-entity docs vs 1:1 per symbol**: Avoids thousands of tiny files at the cost of anchor-level link validation.
- **Full backup-swap export vs incremental updates in M2D**: Guarantees zero stale files now; incremental updates via `okf_manifest.json` + `entity_content_hash` belong to M2E.
- **Deferred to M2D+/M2E/M2F**: `ArchitectureComponentEntity` (`architecture/*.md`), `GeneratedAnnotation` prose rendering, incremental OKF updates, and LangGraph integration.
