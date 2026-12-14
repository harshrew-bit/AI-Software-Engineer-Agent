# M2E Design Proposal — Incremental OKF Updates

**Status**: Final Design Proposal (No Code Implemented)
**Target Milestone**: M2E — Incremental OKF Updates
**Primary Inspected Sources**:
- [`app/knowledge/okf_serializer.py`](../../app/knowledge/okf_serializer.py)
- [`app/knowledge/hashing.py`](../../app/knowledge/hashing.py)
- [`app/knowledge/schema.py`](../../app/knowledge/schema.py)
- [`app/knowledge/ids.py`](../../app/knowledge/ids.py)
- [`app/knowledge/builder.py`](../../app/knowledge/builder.py)
- [`app/knowledge/db_schema.py`](../../app/knowledge/db_schema.py)
- [`app/knowledge/sqlite_store.py`](../../app/knowledge/sqlite_store.py)
- [`docs/design/okf-serialization-plan.md`](okf-serialization-plan.md)
- [`docs/design/sqlite-persistence-plan.md`](sqlite-persistence-plan.md)

---

## 1. Goals and Non-Goals

### Goals
1. **Manifest-driven incremental OKF updates** directly from `(snapshot: RepositorySnapshot, output_dir)` by comparing the incoming `RepositorySnapshot` against the existing `okf_manifest.json` and verified files in `output_dir`—without requiring SQLite persistence or retaining an in-memory previous `RepositorySnapshot`.
2. **Exact change detection and relationship-aware impact propagation** across added, modified, deleted, and renamed/moved files, symbols, imports, configurations, dependencies, frameworks, graph edges, and provenance.
3. **Byte-equivalent parity with full export**: an incremental export must produce the exact same document set, entity registry, relationships, frontmatter, and Markdown bytes as `OKFSerializer.serialize(snapshot, output_dir)`.
4. **Verified no-op fast path & safe unimpacted-document reuse**: avoid redundant Markdown rendering and full-document YAML serialization when documents are unimpacted, and perform zero filesystem writes when the live directory already matches the target snapshot.
5. **Strict manifest path & symlink security**: never read, hash, copy, or delete any path from a previous manifest until path normalization, directory allowlisting, and component-wise `os.lstat` symlink checks pass.
6. **Automatic fail-safe fallback to full export** whenever `okf_manifest.json` or `output_dir` is missing, malformed, corrupted, unsafe, from an incompatible version, or reflects a snapshot-wide provenance shift (`commit_sha`, `schema_version`, `scanner_version`).
7. **Preservation of all M2D.2 and M2D.3 invariants**: preserve `validate_okf_directory()`, `OKFSerializer.serialize()` full-export default behavior, target/symlink validation, single-writer locking, pre-export crash recovery, and the two-rename backup-swap pipeline.

### Non-Goals
1. **No SQLite or LangGraph integration**: SQLite snapshot diffing, `export_snapshot_from_store()`, and LangGraph workflow orchestration remain out of scope (no concrete dependency exists because `okf_manifest.json` + on-disk OKF files provide all prior state needed).
2. **No embeddings, vector databases, or LLM calls**: no `generated_annotations` generation or semantic search.
3. **No changes to `hashing.py`, `schema.py`, `db_schema.py`, or `sqlite_store.py`**: M2E builds strictly atop existing M2B/M2C/M2D data models and canonical entity hashes.
4. **No in-place partial directory mutation**: M2E does not write `.md` files directly into the live `output_dir` without staging and backup-swap protection.
5. **No redesign of M2D.2 frontmatter envelope rules**: every Markdown document continues to carry `snapshot_id`, `commit_sha`, and `content_fingerprint` matching `okf_manifest.json` so existing M2D.2/M2D.3 validators pass unmodified.
6. **No selective post-staging validation optimization in M2E**: full `validate_okf_directory()` on `staging_dir` is retained in M2E; selective validation of reused documents is deferred to a future milestone.

---

## 2. Existing Architecture

Inspecting the repository establishes the exact current behavior of M2B, M2C, M2D.2, and M2D.3:

1. **Snapshot & ID Model (`app/knowledge/schema.py`, `app/knowledge/ids.py`, `app/knowledge/builder.py`)**:
   - `RepositorySnapshot` carries `id`, `schema_version`, `scanner_version`, `commit_sha`, `content_fingerprint`, `repository`, `directories`, `configurations`, `dependencies`, `frameworks`, `modules`, `symbols`, `file_inventory`, `file_fingerprints`, `import_resolutions`, and `edges` (`CONTAINS`, `DEFINES`, `IMPORTS`, `DECLARES`, `USES_FRAMEWORK`, `TESTS`).
   - Entity IDs for `Directory`, `Module`, `Symbol`, and `Configuration` encode `file_path` (`make_module_id`, `make_symbol_id`, `make_configuration_id`). `ImportObservation` IDs (`imp:{module_id}:L{line_number}:{ordinal}`) and `IMPORTS` edge IDs (`edge:IMPORTS:{source}->{target}#{obs_id}`) encode both `file_path` and `line_number`.
   - `KnowledgeGraphBuilder` stamps snapshot-level `commit_sha` and `scanner_version` onto every `FactProvenance` and `InferenceProvenance` record.

2. **Canonical Hashing (`app/knowledge/hashing.py`)**:
   - `fact_hash()` and `import_observation_hash()` intentionally exclude volatile fields (`RepositoryEntity`: `root_path`, `remote_url`, `default_branch`, `commit_sha`, `provenance`; `ModuleEntity`: `repo_id`, `directory_id`, `size_bytes`, `line_count`, `test_framework`, `provenance`; `SymbolEntity`: `repo_id`, `start_line`, `end_line`, `roles`, `provenance`; `DependencyEntity`: `repo_id`, `known_import_roots`, `provenance`; `ImportObservation`: `id`, `line_number`, `provenance`).
   - Therefore, `hashing.py` hashes alone **cannot** detect all rendered Markdown/YAML changes.

3. **OKF Serialization & Three-Tier Digests (`app/knowledge/okf_serializer.py`)**:
   - `_build_registry(snapshot)` maps every entity ID to `EntityTarget(doc_path, anchor)` with collision promotion (`__<hash12>.md` → `__<hash64>.md` → `-dupN.md`). Allowed document paths are strictly `repository.md`, `configurations/<name>.md`, `dependencies/<name>.md`, `modules/<name>.md`, and `tests/<name>.md`.
   - `_base_envelope()` (`okf_serializer.py:2149-2176`) embeds `okf_version`, `doc_id`, `doc_type`, `snapshot_id`, `repo_id`, `commit_sha`, `content_fingerprint`, `schema_version`, `scanner_version`, `entity_id`, `entity_ids`, `entity_content_hashes` (sorted by entity ID: `{eid: doc_entity_hashes[eid] for eid in sorted(doc_entity_hashes)}`), and `aggregate_content_hash` into every document's YAML frontmatter.
   - `aggregate_content_hash` hashes `(doc_type, primary_entity_id, entity_hashes, import_resolutions, relationships, file_inventory)`. It omits non-hashed entity fields (`size_bytes`, `line_count`, `roles`, `known_import_roots`, `provenance`) and resolved counterpart `(doc_path, anchor)` links.
   - `okf_manifest.json` stores snapshot envelope metadata, `entity_registry`, and `documents[]` records (`doc_id`, `doc_path`, `doc_type`, `entity_ids`, `primary_entity_content_hash`, `aggregate_content_hash`, `document_sha256`).
   - `validate_okf_directory()` verifies manifest keys, `document_sha256` of every `.md` file, absence of extra `.md` files, LF endings, frontmatter metadata parity against `manifest` (including `snapshot_id`, `commit_sha`, `content_fingerprint`), `entity_registry` completeness, and all Markdown/frontmatter relative links and `#anchor`s.

4. **Atomic Export, Locking, & Crash Recovery (M2D.3 in `app/knowledge/okf_serializer.py`)**:
   - `OKFSerializer.serialize()` validates `lock_timeout_seconds` (`_validate_lock_timeout`), renders in memory, validates and resolves `output_dir` (`_validate_and_resolve_output_dir`, rejecting symlinks, regular files, and roots before recovery), acquires the two-level single-writer lock (`_acquire_export_lock` with `O_NOFOLLOW | O_NONBLOCK`, `fstat` regular-file check, and bounded `threading.TIMEOUT_MAX` slices), runs `_recover_and_prepare_output_dir()` (Cases A–D with `lstat` real-directory validation and Case B rollback), stages and validates in `staging_dir`, and promotes via the two-rename backup-swap (`canonical_target -> backup_dir`, `staging_dir -> canonical_target`, `rmtree(backup_dir)`).

---

## 3. Proposed Design

### Core Architectural Decisions

1. **Exact Per-Document `render_input_hash` in `okf_manifest.json`**:
   - Add an additive SHA-256 digest `render_input_hash` to `KnowledgeDocumentRecord` and `documents[]` manifest entries, computed via `_canonical_sha256()` from a complete, type-specific render-input descriptor (`_<Type>RenderInputs`).
   - Every `_render_*_doc()` consumes **only** its corresponding `_<Type>RenderInputs` object so omitted fields cannot cause stale document reuse.

2. **Manifest Path & Component-Wise `lstat` Security**:
   - Every `doc_path` read from `prev_manifest["documents"]` and `prev_manifest["entity_registry"]` is validated for normalized POSIX shape and allowed OKF document paths (`repository.md` or `<allowed_dir>/<filename>.md`) and inspected component-by-component with `os.lstat()` before any file is read, hashed, copied, or deleted.

3. **Safe Reused-Document Envelope Refresh (with Unconditional Per-Doc Render Fallback)**:
   - Across all five document types (`repository`, `configuration`, `dependency`, `module`, `test_module`), `snapshot_id` and `content_fingerprint` are excluded consistently from `render_input_hash` while still emitted in YAML frontmatter.
   - Unimpacted documents reuse their verified on-disk Markdown body and non-envelope frontmatter while updating **only** the top-level `snapshot_id` and `content_fingerprint` YAML scalars using a strict AST-marked PyYAML rewriter (`yaml.compose`) that rejects duplicate keys, malformed frontmatter, non-scalar/multiline/aliased targets, or structural anomalies.
   - **Exception for `repository.md` on `snapshot_id` change**: Because `repository.md` additionally renders `- **Snapshot ID**: \`{snapshot.id}\`` in its Markdown body, whenever `prev_manifest["snapshot_id"] != snapshot.id`, `repository.md` **MUST** be marked for full re-render (`updated_doc_paths`) even when its `render_input_hash` is unchanged (never reused solely on `render_input_hash` equality). Other document types reuse via YAML envelope refresh when their semantic render inputs are unchanged.
   - If byte-for-byte parity cannot be guaranteed for an individual candidate reused document, that single document falls back to full rendering (`_render_*_doc()`) and is reclassified from `reused_doc_paths` to `updated_doc_paths`—**even when `allow_fallback=False`** (`allow_fallback` governs full-export fallback only).

4. **Three Execution Outcomes & Stable `OKFExportResult` Contract**:
   - **`"no_op"`**: Zero disk writes and zero swaps when `prev_manifest` matches `snapshot` and on-disk verification passes; `rendered_files` is still populated from verified on-disk bytes.
   - **`"incremental"`**: Renders only `added` and `updated` documents, refreshes reused documents, omits `deleted` documents from `staging_dir`, runs full `validate_okf_directory(staging_dir, ...)`, and promotes via M2D.3 backup-swap.
   - **`"full"` (fallback)**: Triggered automatically when `allow_fallback=True` and the prior export cannot be trusted or `commit_sha` / `schema_version` / `scanner_version` / `okf_version` / `repo_id` changed (or raises `OKFSerializationError` if `allow_fallback=False`). Whenever the prior export is untrusted, `previous_snapshot_id` in `OKFIncrementalReport` is `None`.

---

## 4. Manifest Path Security & Pre-Reuse Trust Verification

### 4.1 Strict `doc_path` Validation (`_validate_previous_manifest_doc_path`)
Every `doc_path` present in `prev_manifest["documents"]` and `prev_manifest["entity_registry"]` **must** pass all of the following checks **before** any `open()`, `read_bytes()`, hashing, copying, or deletion occurs:

1. **String & Relative POSIX Checks**:
   - Must be a non-empty `str`.
   - Reject backslashes (`"\\"`), NUL bytes (`"\x00"`), leading `"/"` (absolute paths), trailing `"/"`, and empty path segments (`"//"`).
   - Split on `"/"`: reject any segment in `("", ".", "..")`.
   - Verify `PurePosixPath(doc_path).as_posix() == doc_path`.
2. **Allowed OKF Document Location Allowlist**:
   - `parts = PurePosixPath(doc_path).parts` must satisfy either:
     - `parts == ("repository.md",)`, OR
     - `len(parts) == 2`, `parts[0] in {"configurations", "dependencies", "modules", "tests"}`, `parts[1].endswith(".md")`, `len(parts[1]) > 3`, and `not parts[1].startswith(".")`.
   - Paths outside these exact locations (e.g., `../escape.md`, `/etc/passwd`, `modules/sub/nested.md`, `other/doc.md`, `okf_manifest.json`, `.hidden.md`) are rejected immediately.

### 4.2 Component-Wise `os.lstat` Symlink & File-Type Validation (`_verify_safe_existing_path`)
For every validated `doc_path` (and for `canonical_target / "okf_manifest.json"`):
1. Verify `canonical_target` itself via `os.lstat(canonical_target)`: must exist and satisfy `not stat.S_ISLNK(st.st_mode) and stat.S_ISDIR(st.st_mode)`.
2. Walk each relative segment `parts[:-1]` from `canonical_target`:
   - `cur = cur / part`
   - Call `st = os.lstat(cur)` (catching `OSError` / `FileNotFoundError`).
   - Require `not stat.S_ISLNK(st.st_mode)` and `stat.S_ISDIR(st.st_mode)`.
3. Inspect the leaf file `leaf = cur / parts[-1]` via `st = os.lstat(leaf)`:
   - Require `not stat.S_ISLNK(st.st_mode)` and `stat.S_ISREG(st.st_mode)`.
4. **Directory walk for unexpected files**:
   - Walk `canonical_target` using `os.walk(canonical_target, followlinks=False)` and inspect every directory entry and file via `os.lstat()`.
   - If **any** symlink (directory or file), unexpected subdirectory, or unexpected/unmanifested `.md` file is found, reject trust in the prior export immediately without following or reading the symlinked entry.

### 4.3 Ordering Guarantee
```python
# Pseudocode: No file under prev_manifest is ever read/hashed/copied/deleted before validation
for rec in prev_docs:
    _validate_previous_manifest_doc_path(rec["doc_path"])  # pure string check first
    _verify_safe_existing_path(canonical_target, rec["doc_path"])  # lstat every component
# Only AFTER all paths and components pass lstat checks may bytes be read & SHA-256 verified:
raw_bytes = (canonical_target / rec["doc_path"]).read_bytes()
```
If any path or `lstat` check fails during incremental verification, the prior export is marked untrusted (`fallback_reason = "unsafe_or_corrupt_existing_tree"`): incremental mode falls back to full export (`allow_fallback=True`) with `previous_snapshot_id=None`, or raises `OKFSerializationError` (`allow_fallback=False`), without touching the untrusted path.

---

## 5. Exact `render_input_hash` Specification

### 5.1 Synchronization Design (Single Source of Truth)
To guarantee that no rendered field can ever be omitted from `render_input_hash`, M2E splits each renderer into two stages:
1. `_build_<type>_render_inputs(...) -> _<Type>RenderInputs`: constructs the complete, deterministic projection dictionary covering **every** field read by frontmatter and Markdown generation.
2. `render_input_hash = _canonical_sha256(render_inputs_dict)` is hashed directly from that projection (`json.dumps(projection, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")` → lowercase 64-char SHA-256 hex digest).
3. `_render_<type>_doc_from_inputs(render_inputs, ...)` renders frontmatter and Markdown **exclusively from `render_inputs`** (taking no raw entity or edge fields outside `render_inputs`).

### 5.2 Explicit `entity_content_hashes` Projection (from `_base_envelope()`)
Inspecting `_base_envelope()` (`app/knowledge/okf_serializer.py:2149-2176`) shows every rendered document emits:
```python
"entity_id": primary_id,
"entity_ids": list(entity_ids),
"entity_content_hashes": {
    eid: doc_entity_hashes[eid] for eid in sorted(doc_entity_hashes)
},
"aggregate_content_hash": aggregate_hash,
```
Per document type, `entity_content_hashes` covers **strictly** the sorted `(entity_id, hash)` pairs rendered into frontmatter:
- **`repository`**: `[[eid, entity_hashes[eid]] for eid in sorted([repo.id, *(d.id for d in sorted_dirs), *(fw.id for fw in sorted_fws)])]` (`RepositoryEntity` and `DirectoryEntity` via `fact_hash()`, `FrameworkEntity` via `inference_hash()`).
- **`configuration`**: `[[cfg.id, entity_hashes[cfg.id]]]` (`ConfigurationEntity` via `fact_hash()`).
- **`dependency`**: `[[dep.id, entity_hashes[dep.id]]]` (`DependencyEntity` via `fact_hash()`).
- **`module` / `test_module`**: `[[eid, entity_hashes[eid]] for eid in sorted([mod.id, *(s.id for s in symbols), *(o.id for o in mod.import_observations)])]` (`ModuleEntity` and `SymbolEntity` via `fact_hash()`, `ImportObservation` via `import_observation_hash()`; `ImportResolution` IDs appear in `entity_ids` and `aggregate_content_hash` and are intentionally excluded from `entity_content_hashes` per `hashing.py`).

`entity_id`, `entity_ids`, `entity_content_hashes` (as sorted `[[eid, hash], ...]` pairs), and `aggregate_content_hash` are all included explicitly in the common top-level keys of every `render_input_hash` payload.

### 5.3 Shared Projection Helpers

```python
def _target_ref_proj(reg: _RegistryState, entity_id: str) -> List[Optional[str]]:
    target = reg.entity_registry[entity_id]
    return [entity_id, target.doc_path, target.anchor]

def _provenance_proj(prov: Union[FactProvenance, InferenceProvenance]) -> Dict[str, Any]:
    # Exact fields:
    # FactProvenance: category, source_file, start_line, end_line, extraction_method, commit_sha, scanner_version
    # InferenceProvenance: category, rule, supporting_fact_ids, confidence, commit_sha, scanner_version
    return prov.model_dump(mode="json")

def _edge_render_proj(
    edge: KnowledgeEdge,
    *,
    reg: _RegistryState,
    direction: Literal["outgoing", "incoming"],
) -> Dict[str, Any]:
    counterpart_id = edge.target_id if direction == "outgoing" else edge.source_id
    proj: Dict[str, Any] = {
        "edge_id": edge.id,
        "relation_type": edge.relation_type,
        "source_id": edge.source_id,
        "target_id": edge.target_id,
        "counterpart_ref": _target_ref_proj(reg, counterpart_id),
        "metadata": _json_safe(edge.metadata),
        "provenance": _provenance_proj(edge.provenance),
    }
    if edge.relation_type == "TESTS":
        evidence_proj = []
        for raw_rec in edge.metadata.get("evidence_records", ()):
            rec = (
                raw_rec
                if isinstance(raw_rec, TestEvidenceRecord)
                else TestEvidenceRecord.model_validate(raw_rec)
            )
            evidence_proj.append(
                {
                    "evidence_type": rec.evidence_type,
                    "import_observation_id": rec.import_observation_id,
                    "observation_ref": _target_ref_proj(reg, rec.import_observation_id),
                    "rule": rec.rule,
                    "confidence": rec.confidence,
                    "supporting_fact_refs": [
                        _target_ref_proj(reg, fid) for fid in rec.supporting_fact_ids
                    ],
                }
            )
        proj["evidence_links"] = evidence_proj
    elif isinstance(edge.provenance, InferenceProvenance):
        proj["supporting_fact_refs"] = [
            _target_ref_proj(reg, fid) for fid in edge.provenance.supporting_fact_ids
        ]

    # Incoming IMPORTS markdown body renders an additional link to observation_id anchor
    if edge.relation_type == "IMPORTS" and direction == "incoming":
        obs_id = str(edge.metadata.get("observation_id", ""))
        proj["observation_ref"] = _target_ref_proj(reg, obs_id)
    return proj
```

### 5.4 Complete Canonical Payloads by Document Type

Every document type includes the common non-envelope header keys matching `_base_envelope()`:
- `okf_version`, `doc_id`, `doc_path`, `doc_type`, `repo_id`, `commit_sha`, `schema_version`, `scanner_version`, `entity_id`, `entity_ids` (exact document `entity_ids` list order), `entity_content_hashes` (sorted `[[eid, doc_entity_hashes[eid]], ...]` pairs), `aggregate_content_hash`.

**Envelope Metadata Consistency Rule**:
- `snapshot_id` and `content_fingerprint` are excluded consistently from **all five** document types' `render_input_hash` canonical payloads (`repository`, `configuration`, `dependency`, `module`, `test_module`).
- Both `snapshot_id` and `content_fingerprint` are still emitted in every document's YAML frontmatter at render time.
- Because `repository.md` additionally renders `- **Snapshot ID**: \`{snapshot.id}\`` in its Markdown body (`okf_serializer.py`), `repository.md` requires full re-render (never YAML-only envelope reuse) whenever `prev_manifest["snapshot_id"] != new_snapshot.id`, as enforced in Section 6.2.

#### A. `repository` (`repository.md`)
- Common keys (excludes `snapshot_id`, `content_fingerprint`; note Section 6.2 `snapshot_id` body-coupling rule)
- `primary_entity`: `id`, `entity_type="Repository"`, `name`, `root_path`, `remote_url`, `default_branch`, `language_stats` (preserving snapshot order: `[s.language, s.file_count, s.total_bytes]`), `content_hash`, `provenance` (`_provenance_proj`)
- `directories` (sorted by `d.path`): `{"id", "path", "content_hash", "anchor", "provenance"}`
- `frameworks` (sorted by `fw.id`): `{"id", "name", "category", "content_hash", "anchor", "provenance", "supporting_fact_refs": [_target_ref_proj(reg, fid) for fid in fw.provenance.supporting_fact_ids]}`
- `relationships`:
  - `contains` (sorted by `e.id`): `{"edge": _edge_render_proj(e, reg=reg, direction="outgoing"), "source_ref": _target_ref_proj(reg, e.source_id), "target_ref": _target_ref_proj(reg, e.target_id)}`
  - `uses_framework` (sorted by `e.id`): `_edge_render_proj(e, reg=reg, direction="outgoing")`
- `file_inventory` (sorted by `df.path`): `[df.path, reg.file_inventory_anchors[df.path], df.size_bytes, df.extension, df.language, df.is_binary, df.is_test_file, df.skipped_reason, fp.content_status, fp.file_sha256]`

#### B. `configuration` (`configurations/*.md`)
- Common keys (excludes `snapshot_id`, `content_fingerprint`)
- `primary_entity`: `id`, `entity_type="Configuration"`, `file_path`, `file_type`, `project_name`, `project_version`, `requires_python`, `metadata` (`_json_safe(cfg.metadata)`), `content_hash`, `provenance` (`_provenance_proj`)
- `relationships`:
  - `contained_by`: `_edge_render_proj(contained_by[0], reg=reg, direction="incoming")` if present else `None`
  - `declares` (sorted by `e.id`): `_edge_render_proj(e, reg=reg, direction="outgoing")`

#### C. `dependency` (`dependencies/*.md`)
- Common keys (excludes `snapshot_id`, `content_fingerprint`)
- `primary_entity`: `id`, `entity_type="Dependency"`, `normalized_name`, `ecosystem`, `known_import_roots` (list in exact order), `specifiers` (`[s.model_dump(mode="json") for s in dep.specifiers]`), `content_hash`, `provenance` (`_provenance_proj`)
- `relationships`:
  - `declared_by` (sorted by `e.id`): `_edge_render_proj(e, reg=reg, direction="incoming")`
  - `imported_by` (sorted by `e.id`): `_edge_render_proj(e, reg=reg, direction="incoming")`

#### D. `module` & `test_module` (`modules/*.md`, `tests/*.md`) — Complete `SymbolEntity` Accounting
Comparing `SymbolEntity` (`app/knowledge/schema.py:335-356`) against `_render_module_doc()` (`app/knowledge/okf_serializer.py:2756-2768, 2894-2926`):

| `SymbolEntity` Field | Directly Consumed by `_render_module_doc()`? | Hash / Rendering Basis | Included in `_SymbolRenderInputs`? |
|---|---|---|---|
| `id`, `kind`, `qualified_name` | **Yes** (`embedded_entities` frontmatter & Markdown heading/bullet) | `okf_serializer.py:2760-2763, 2898-2900`; also in `fact_hash(sym)` | **Yes** |
| `start_line`, `end_line`, `roles` | **Yes** (Markdown `DEFINES Edge` line span & `- **Roles**:`) | `okf_serializer.py:2904, 2921-2922`; excluded from `fact_hash(sym)` | **Yes** |
| `parent_symbol_id` | **Yes** (Markdown `- **Parent Symbol**:` link + `parent_symbol_ref`) | `okf_serializer.py:2909-2918`; also in `fact_hash(sym)` | **Yes** |
| `signature`, `docstring` | **Yes** (Markdown `- **Signature**:` & fenced docstring block) | `okf_serializer.py:2919-2924`; also in `fact_hash(sym)` | **Yes** |
| `provenance` | **Yes** (`embedded_entities[*].provenance` & Markdown extraction_method) | `okf_serializer.py:2766, 2907`; excluded from `fact_hash(sym)` | **Yes** |
| `name`, `parameters`, `return_annotation`, `is_async`, `bases`, `decorators` | **No** as standalone YAML/Markdown fields in `okf_serializer.py:2758-2767, 2894-2925` | **Indirectly rendered** via `fact_hash(sym)` (`hashing.py:90-105`), which populates `entity_content_hashes[sym.id]` (`_base_envelope`, line 2172) and `embedded_entities[*].content_hash` (line 2764) | **Yes** (explicitly included alongside `content_hash = fact_hash(sym)`) |
| `module_id` | **No** as standalone field on symbol entries (`sym` lives inside owning module doc) | Owning module context + hashed in `fact_hash(sym)` (`hashing.py:93`) | **Yes** (`module_id` + `content_hash`) |
| `repo_id` | **No** on symbol entries (emitted once in `_base_envelope` `repo_id`) | `okf_serializer.py:2165`; excluded from `fact_hash(sym)` (`hashing.py:90-105`) | Covered by document-level `repo_id` |

Complete `module` / `test_module` `render_input_hash` payload:
- Common keys (`doc_type` is `"module"` or `"test_module"`, excludes `snapshot_id`, `content_fingerprint`)
- `primary_entity`: `id`, `entity_type="Module"`, `file_path`, `module_name`, `language`, `size_bytes`, `line_count`, `is_test_file`, `test_framework`, `parse_error`, `directory_id`, `docstring`, `content_hash`, `provenance` (`_provenance_proj`)
- `symbols` (`_SymbolRenderInputs`, in canonical module AST DFS preorder):
  - `id`, `module_id`, `kind`, `name`, `qualified_name`, `start_line`, `end_line`, `parent_symbol_id`, `parent_symbol_ref` (`_target_ref_proj` if `parent_symbol_id` else `None`), `signature`, `parameters` (list in order), `return_annotation`, `is_async`, `bases` (list in order), `decorators` (list in order), `roles` (list in order), `docstring`, `content_hash` (`doc_entity_hashes[sym.id]`), `anchor`, `provenance` (`_provenance_proj`)
- `import_observations` (in module statement order):
  - `id`, `module`, `bindings` (`[[b.binding_ordinal, b.imported_name, b.local_alias] ...]`), `is_from_import`, `level`, `line_number`, `content_hash`, `anchor`, `provenance` (`_provenance_proj`)
- `import_resolutions` (sorted by `(observation_id, binding_ordinal)`):
  - `resolution` (`res.model_dump(mode="json")`), `anchor` (`reg.entity_registry[res.resolution_id].anchor`), `resolved_target_ref` (`_target_ref_proj(reg, res.resolved_symbol_id or res.target_id)` if `res.target_id` else `None`), `candidate_target_refs` (`[_target_ref_proj(reg, cid) for cid in res.candidate_target_ids]`)
- `relationships`:
  - `contained_by`: `_edge_render_proj(contained_by[0], reg=reg, direction="incoming")` if present else `None`
  - `defines` (sorted by `e.id`): `_edge_render_proj(e, reg=reg, direction="outgoing")`
  - `imports` (sorted by `e.id`): `_edge_render_proj(e, reg=reg, direction="outgoing")`
  - `imported_by` (sorted by `e.id`): `_edge_render_proj(e, reg=reg, direction="incoming")`
  - `tests` (sorted by `e.id`): `{"edge": _edge_render_proj(e, reg=reg, direction="outgoing"), "source_ref": _target_ref_proj(reg, e.source_id), "target_ref": _target_ref_proj(reg, e.target_id)}`
  - `tested_by` (sorted by `e.id`): `{"edge": _edge_render_proj(e, reg=reg, direction="incoming"), "source_ref": _target_ref_proj(reg, e.source_id), "target_ref": _target_ref_proj(reg, e.target_id)}`

### 5.5 Representative Canonical Payload Examples

#### Example 1: `configuration` (`configurations/pyproject_toml__4a91c2.md`)
```json
{
  "aggregate_content_hash": "8e12...",
  "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
  "doc_id": "doc:repo:git:github.com/example/calc:configurations/pyproject_toml__4a91c2.md",
  "doc_path": "configurations/pyproject_toml__4a91c2.md",
  "doc_type": "configuration",
  "entity_content_hashes": [
    ["cfg:repo:git:github.com/example/calc:pyproject.toml", "71ab..."]
  ],
  "entity_id": "cfg:repo:git:github.com/example/calc:pyproject.toml",
  "entity_ids": ["cfg:repo:git:github.com/example/calc:pyproject.toml"],
  "okf_version": "1.0.0",
  "primary_entity": {
    "content_hash": "71ab...",
    "entity_type": "Configuration",
    "file_path": "pyproject.toml",
    "file_type": "pyproject",
    "id": "cfg:repo:git:github.com/example/calc:pyproject.toml",
    "metadata": {"dependencies": ["fastapi>=0.110"]},
    "project_name": "calc",
    "project_version": "0.1.0",
    "provenance": {
      "category": "FACT",
      "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
      "end_line": null,
      "extraction_method": "pyproject_toml",
      "scanner_version": "0.1.0",
      "source_file": "pyproject.toml",
      "start_line": null
    },
    "requires_python": ">=3.11"
  },
  "relationships": {
    "contained_by": {
      "counterpart_ref": ["repo:git:github.com/example/calc", "repository.md", null],
      "edge_id": "edge:CONTAINS:repo:git:github.com/example/calc->cfg:repo:git:github.com/example/calc:pyproject.toml",
      "metadata": {"path": "pyproject.toml"},
      "provenance": {"category": "FACT", "commit_sha": "a1b2...", "end_line": null, "extraction_method": "file_discovery", "scanner_version": "0.1.0", "source_file": "pyproject.toml", "start_line": null},
      "relation_type": "CONTAINS",
      "source_id": "repo:git:github.com/example/calc",
      "target_id": "cfg:repo:git:github.com/example/calc:pyproject.toml"
    },
    "declares": [
      {
        "counterpart_ref": ["dep:repo:git:github.com/example/calc:python:fastapi", "dependencies/python__fastapi__3c81e0.md", null],
        "edge_id": "edge:DECLARES:cfg:...->dep:...:python:fastapi",
        "metadata": {"declarations": [{"group": "main", "specifier": ">=0.110"}]},
        "provenance": {"category": "FACT", "commit_sha": "a1b2...", "end_line": null, "extraction_method": "pyproject_toml", "scanner_version": "0.1.0", "source_file": "pyproject.toml", "start_line": null},
        "relation_type": "DECLARES",
        "source_id": "cfg:repo:git:github.com/example/calc:pyproject.toml",
        "target_id": "dep:repo:git:github.com/example/calc:python:fastapi"
      }
    ]
  },
  "repo_id": "repo:git:github.com/example/calc",
  "scanner_version": "0.1.0",
  "schema_version": "1.0.0"
}
```

#### Example 2: `module` (`modules/app_calc_py__7d44b1.md`)
```json
{
  "aggregate_content_hash": "5e90...",
  "commit_sha": null,
  "doc_id": "doc:repo:local:1234567890ab:modules/app_calc_py__7d44b1.md",
  "doc_path": "modules/app_calc_py__7d44b1.md",
  "doc_type": "module",
  "entity_content_hashes": [
    ["imp:mod:repo:local:1234567890ab:app/calc.py:L1:0", "4d21..."],
    ["mod:repo:local:1234567890ab:app/calc.py", "8c2e..."],
    ["sym:repo:local:1234567890ab:app/calc.py#add", "3b71..."]
  ],
  "entity_id": "mod:repo:local:1234567890ab:app/calc.py",
  "entity_ids": [
    "mod:repo:local:1234567890ab:app/calc.py",
    "sym:repo:local:1234567890ab:app/calc.py#add",
    "imp:mod:repo:local:1234567890ab:app/calc.py:L1:0",
    "res:imp:mod:repo:local:1234567890ab:app/calc.py:L1:0:0"
  ],
  "import_observations": [
    {
      "anchor": "#imp-l1--99aa11bbccdd",
      "bindings": [[0, "FastAPI", null]],
      "content_hash": "4d21...",
      "id": "imp:mod:repo:local:1234567890ab:app/calc.py:L1:0",
      "is_from_import": true,
      "level": 0,
      "line_number": 1,
      "module": "fastapi",
      "provenance": {"category": "FACT", "commit_sha": null, "end_line": 1, "extraction_method": "ast_parser", "scanner_version": "0.1.0", "source_file": "app/calc.py", "start_line": 1}
    }
  ],
  "import_resolutions": [
    {
      "anchor": "#res-l1-0--77ee88990011",
      "candidate_target_refs": [],
      "resolution": {
        "binding_ordinal": 0,
        "candidate_target_ids": [],
        "imported_name": "FastAPI",
        "local_alias": null,
        "local_name": "FastAPI",
        "observation_id": "imp:mod:repo:local:1234567890ab:app/calc.py:L1:0",
        "provenance": {"category": "INFERENCE", "commit_sha": null, "confidence": "high", "rule": "normalized_dep_match", "scanner_version": "0.1.0", "supporting_fact_ids": ["imp:...", "dep:..."]},
        "resolution_id": "res:imp:mod:repo:local:1234567890ab:app/calc.py:L1:0:0",
        "resolved_module_name": null,
        "resolved_symbol_id": null,
        "target_id": "dep:repo:local:1234567890ab:python:fastapi",
        "target_kind": "external_dependency",
        "unresolved_reason": null
      },
      "resolved_target_ref": ["dep:repo:local:1234567890ab:python:fastapi", "dependencies/python__fastapi__3c81e0.md", null]
    }
  ],
  "okf_version": "1.0.0",
  "primary_entity": {
    "content_hash": "8c2e...",
    "directory_id": "dir:repo:local:1234567890ab:app",
    "docstring": null,
    "entity_type": "Module",
    "file_path": "app/calc.py",
    "id": "mod:repo:local:1234567890ab:app/calc.py",
    "is_test_file": false,
    "language": "Python",
    "line_count": 5,
    "module_name": "app.calc",
    "parse_error": null,
    "provenance": {"category": "FACT", "commit_sha": null, "end_line": null, "extraction_method": "ast_parser", "scanner_version": "0.1.0", "source_file": "app/calc.py", "start_line": null},
    "size_bytes": 72,
    "test_framework": null
  },
  "relationships": {
    "contained_by": {"counterpart_ref": ["dir:...", "repository.md", "#dir-app--a1b2c3d4e5f6"], "edge_id": "...", "metadata": {"path": "app/calc.py"}, "provenance": {"...": "..."}, "relation_type": "CONTAINS", "source_id": "dir:...", "target_id": "mod:..."},
    "defines": [{"counterpart_ref": ["sym:...", "modules/app_calc_py__7d44b1.md", "#sym-add--112233445566"], "edge_id": "...", "metadata": {"kind": "function"}, "provenance": {"...": "..."}, "relation_type": "DEFINES", "source_id": "mod:...", "target_id": "sym:..."}],
    "imported_by": [],
    "imports": [{"counterpart_ref": ["dep:...", "dependencies/python__fastapi__3c81e0.md", null], "edge_id": "...", "metadata": {"...": "..."}, "provenance": {"...": "..."}, "relation_type": "IMPORTS", "source_id": "mod:...", "supporting_fact_refs": [["imp:...", "modules/app_calc_py__7d44b1.md", "#imp-l1--99aa11bbccdd"], ["dep:...", "dependencies/python__fastapi__3c81e0.md", null]], "target_id": "dep:..."}],
    "tested_by": [],
    "tests": []
  },
  "repo_id": "repo:local:1234567890ab",
  "scanner_version": "0.1.0",
  "schema_version": "1.0.0",
  "symbols": [
    {
      "anchor": "#sym-add--112233445566",
      "bases": [],
      "content_hash": "3b71...",
      "decorators": [],
      "docstring": null,
      "end_line": 5,
      "id": "sym:repo:local:1234567890ab:app/calc.py#add",
      "is_async": false,
      "kind": "function",
      "module_id": "mod:repo:local:1234567890ab:app/calc.py",
      "name": "add",
      "parameters": ["a", "b"],
      "parent_symbol_id": null,
      "parent_symbol_ref": null,
      "provenance": {"category": "FACT", "commit_sha": null, "end_line": 5, "extraction_method": "ast_parser", "scanner_version": "0.1.0", "source_file": "app/calc.py", "start_line": 3},
      "qualified_name": "add",
      "return_annotation": "int",
      "roles": [],
      "signature": "def add(a: int, b: int) -> int",
      "start_line": 3
    }
  ]
}
```

---

## 6. Change-Detection & Document Impact Algorithms

### 6.1 Snapshot-Level Preconditions
Given verified `prev_manifest` and `new_snapshot`:
1. Check structural envelope compatibility:
   `compatible = (prev_manifest["okf_version"] == OKF_VERSION and prev_manifest["repo_id"] == new_snapshot.repository.id and prev_manifest["schema_version"] == new_snapshot.schema_version and prev_manifest["scanner_version"] == new_snapshot.scanner_version and prev_manifest["commit_sha"] == new_snapshot.commit_sha)`
2. Check every entry in `prev_manifest["documents"]` has a valid 64-char hex `render_input_hash`.
3. If `not compatible` or any `render_input_hash` is missing: trigger full export fallback (`fallback_reason = "snapshot_envelope_incompatible"` or `"missing_render_input_hash"`).
4. If `prev_manifest["snapshot_id"] == new_snapshot.id and prev_manifest["content_fingerprint"] == new_snapshot.content_fingerprint`:
   after full on-disk security & integrity verification (Section 4 & Section 8.2), return **`"no_op"`**.

### 6.2 Document Impact Classification

Explicit reuse / change-detection rule for `snapshot_id` and `content_fingerprint`:
1. `snapshot_id` and `content_fingerprint` are excluded consistently from all five document types' `render_input_hash` values (`repository`, `configuration`, `dependency`, `module`, `test_module`).
2. Both values are still emitted in every document's YAML frontmatter.
3. `repository.md` additionally renders `- **Snapshot ID**: \`{snapshot.id}\`` in its Markdown body.
4. Therefore, if `prev_manifest["snapshot_id"] != new_snapshot.id`, `repository.md` (`doc_type == "repository"`) **MUST** be marked for full re-render (`updated_paths`), even when its `render_input_hash` (and all manifest comparison hashes) are unchanged.
5. Do **not** classify `repository.md` as reusable based solely on `render_input_hash` equality when `prev_manifest["snapshot_id"] != new_snapshot.id`.
6. Other document types (`configuration`, `dependency`, `module`, `test_module`—and `repository.md` only when `prev_manifest["snapshot_id"] == new_snapshot.id` while `content_fingerprint` changed) may use the Section 7 YAML envelope-refresh mechanism when their semantic render inputs are unchanged.

```python
def _plan_document_updates(
    new_plan_by_path: Mapping[str, _DocPlanEntry],
    prev_manifest: Mapping[str, Any],
    *,
    new_snapshot_id: str,
) -> Tuple[List[str], List[str], List[str], List[str]]:
    prev_docs = {rec["doc_path"]: rec for rec in prev_manifest["documents"]}
    snapshot_id_changed = prev_manifest.get("snapshot_id") != new_snapshot_id

    added_paths: List[str] = []
    updated_paths: List[str] = []
    reused_paths: List[str] = []
    deleted_paths: List[str] = sorted(set(prev_docs) - set(new_plan_by_path))

    for doc_path in sorted(new_plan_by_path):
        new_entry = new_plan_by_path[doc_path]
        prev_rec = prev_docs.get(doc_path)
        if prev_rec is None:
            added_paths.append(doc_path)
            continue

        is_identical_doc = (
            prev_rec.get("doc_id") == new_entry.doc_id
            and prev_rec.get("doc_type") == new_entry.doc_type
            and tuple(prev_rec.get("entity_ids", ())) == new_entry.entity_ids
            and prev_rec.get("primary_entity_content_hash") == new_entry.primary_entity_content_hash
            and prev_rec.get("aggregate_content_hash") == new_entry.aggregate_content_hash
            and prev_rec.get("render_input_hash") == new_entry.render_input_hash
        )
        # repository.md renders snapshot_id in its Markdown body, so snapshot_id
        # transitions cannot be satisfied by YAML-only envelope refresh.
        requires_repo_body_rerender = (
            new_entry.doc_type == "repository" and snapshot_id_changed
        )
        if is_identical_doc and not requires_repo_body_rerender:
            reused_paths.append(doc_path)
        else:
            updated_paths.append(doc_path)

    return added_paths, updated_paths, reused_paths, deleted_paths
```

- **Added / Modified / Deleted / Renamed Files**: Handled uniformly through `new_plan_by_path` and `render_input_hash`. Path-derived IDs (`make_module_id`, `make_configuration_id`, `make_symbol_id`) cause moved/renamed files to appear cleanly as `deleted(old_doc_path) + added(new_doc_path) + updated(repository.md + referencing docs)`.
- **Cross-Document Relationships & Provenance**: Every outgoing and incoming `KnowledgeEdge` and resolved link target is part of both endpoints' `render_input_hash`, guaranteeing zero stale links or dangling references.

---

## 7. Safe Reused-Document Envelope Refresh

When a document in `reused_paths` is reused across a partial update (where `snapshot_id` and/or `content_fingerprint` changed while `commit_sha`, `schema_version`, `scanner_version`, `repo_id`, and `okf_version` stayed identical), its YAML frontmatter must update **only** the top-level `snapshot_id` and `content_fingerprint` scalars while preserving the rest of frontmatter and the entire Markdown body verbatim.

**Eligibility Boundary (`repository.md` vs. Other Document Types)**:
- `configuration`, `dependency`, `module`, and `test_module` documents render `snapshot_id` and `content_fingerprint` only in YAML frontmatter, so they are eligible for `_refresh_reused_document_envelope()` whenever their semantic render inputs (`render_input_hash` and manifest hashes) are unchanged.
- `repository.md` additionally renders `- **Snapshot ID**: \`{snapshot.id}\`` in its Markdown body. Accordingly, `_plan_document_updates()` (Section 6.2) **never** places `repository.md` in `reused_paths` when `prev_manifest["snapshot_id"] != snapshot.id`—even if `repository.md`'s `render_input_hash` is unchanged—so `repository.md` undergoes full `_render_repository_doc()` re-rendering whenever `snapshot_id` changes. Envelope refresh applies to `repository.md` only if `snapshot_id` is unchanged while `content_fingerprint` differs and its `render_input_hash` matches.

### 7.1 AST-Guided YAML Scalar Rewriter (`_refresh_reused_document_envelope`)

```python
class _UniqueKeySafeLoader(yaml.SafeLoader):
    """PyYAML SafeLoader that rejects duplicate keys in any YAML mapping."""

def _construct_mapping_unique(loader: yaml.SafeLoader, node: yaml.MappingNode, deep: bool = False) -> Dict[Any, Any]:
    seen_keys: Set[Any] = set()
    for key_node, _ in node.value:
        key_val = loader.construct_object(key_node, deep=deep)
        if key_val in seen_keys:
            raise OKFSerializationError(f"Duplicate YAML mapping key detected: {key_val!r}")
        seen_keys.add(key_val)
    return loader.construct_mapping(node, deep=deep)
```

Exact algorithm:
1. **Strict Frontmatter Split & Encoding Guard**:
   - Require valid UTF-8 with `b"\r"` absent.
   - Require file text starts with `"---\n"` and has closing `"\n---\n"` at `end_idx >= 4`.
   - Preserve `body_tail = text[end_idx:]` (`"\n---\n..."`) **verbatim** (the Markdown body—including `---` horizontal rules, code fences, and trailing newlines—is never modified or re-serialized).
2. **Duplicate-Key & Structural YAML Parsing**:
   - Parse `yaml_text = text[4:end_idx]` using `_UniqueKeySafeLoader` to reject any duplicate mapping keys anywhere in the frontmatter.
   - Compose the YAML AST via `root_node = yaml.compose(yaml_text, Loader=yaml.SafeLoader)`:
     - Require `isinstance(root_node, yaml.MappingNode)` and top-level keys unique.
     - Locate `snapshot_id` and `content_fingerprint` nodes **only at depth 0** (`root_node.value`). Nested keys with the same names are never touched.
     - Both `snapshot_id` and `content_fingerprint` must appear **once** at top level as `yaml.ScalarNode` with `start_mark.column == 0`, `value_node.tag == "tag:yaml.org,2002:str"`, and single-line plain/quoted style (`value_node.style not in ("|", ">")` and no embedded `\n` in the raw source span `yaml_text[key_node.start_mark.index : value_node.end_mark.index]`).
3. **Parity-Guaranteed Scalar Formatting & Replacement**:
   - Format each replacement line using the **exact** `yaml.safe_dump` configuration of `_render_yaml_document()`:
     ```python
     replacement = yaml.safe_dump(
         {key: new_value},
         sort_keys=False,
         allow_unicode=True,
         default_flow_style=False,
         width=1000,
     ).rstrip("\n")
     ```
     This handles quotes, colons, hashes, Unicode, and unusual characters identically to full rendering.
   - **Pre-conditions for exact single-line span splicing**:
     - Verify `"\n"` does not appear in `replacement` (i.e., `new_value` did not wrap or emit a block scalar under `width=1000`) and `new_value` contains no `\r` or `\n`.
     - Verify the source span ends at a newline boundary or end of `yaml_text` (no trailing inline comments on that line).
     - Splice the two replacements in reverse index order into `yaml_text` using exact `[key_node.start_mark.index : value_node.end_mark.index]` spans.
4. **Post-Rewrite Verification & Unconditional Per-Document Full-Render Fallback**:
   - Re-parse the rewritten frontmatter with `_UniqueKeySafeLoader` and assert `parsed["snapshot_id"] == snapshot.id` and `parsed["content_fingerprint"] == snapshot.content_fingerprint` while all other keys remain identical to the original parsed frontmatter.
   - **If any check in steps 1–4 fails or cannot guarantee byte-for-byte parity**: **do not reuse the document—fall back to rendering that individual document fully via `_render_*_doc()`** and move its `doc_path` from `reused_paths` to `updated_paths`.
   - **Explicit `allow_fallback` interaction**: `allow_fallback=False` controls **only full-export fallback** (when the prior export/manifest cannot be trusted or the snapshot envelope is incompatible). Single-document fallback from envelope-refresh to `_render_*_doc()` **is still permitted when `allow_fallback=False`**, because the export remains an incremental export reusing all other unimpacted documents.

---

## 8. Phase 3 Design — Incremental Export Integration & `OKFExportResult` Contract

Phase 3 wires Phase 1 (`_build_*_render_inputs`, `render_input_hash`) and Phase 2 (`_verify_existing_export_for_incremental`, `_plan_document_updates`, `_refresh_reused_document_envelope`, `_refresh_reused_document_or_fallback`) into `OKFSerializer.serialize()` and `OKFSerializer.serialize_incremental()` atop the existing M2D.3 locking, crash-recovery, staging, validation, and two-rename backup-swap pipeline.

### 8.1 Public API Signatures, Exports, and Result Models

Exports added to `__all__` in `app/knowledge/okf_serializer.py`:
- Add `"OKFIncrementalReport"` alongside existing exports (`DocumentType`, `EntityTarget`, `KnowledgeDocumentRecord`, `OKFExportResult`, `OKFSerializationError`, `OKFSerializer`, `OKFValidationError`, `OKFValidationReport`, `OKF_VERSION`, `compute_relative_link`, `validate_okf_directory`).

Result dataclasses & `OKFExportResult` / `OKFValidationReport` extensions (backward-compatible trailing defaults):
```python
@dataclass(frozen=True)
class OKFValidationReport:
    is_valid: bool
    errors: Tuple[str, ...]
    checked_documents: int
    checked_links: int
    status: Literal["validated", "skipped"] = "validated"


@dataclass(frozen=True)
class OKFIncrementalReport:
    mode_requested: Literal["full", "incremental"]
    mode_executed: Literal["full", "incremental", "no_op"]
    fallback_reason: Optional[str]
    added_doc_paths: Tuple[str, ...]
    updated_doc_paths: Tuple[str, ...]
    reused_doc_paths: Tuple[str, ...]
    deleted_doc_paths: Tuple[str, ...]
    previous_snapshot_id: Optional[str]
    target_snapshot_id: str


@dataclass(frozen=True)
class OKFExportResult:
    snapshot_id: str
    output_dir: Optional[Path]
    manifest_path: Optional[Path]
    documents: Tuple[KnowledgeDocumentRecord, ...]
    entity_registry: Mapping[str, EntityTarget]
    rendered_files: Mapping[str, bytes]
    manifest: Mapping[str, Any]
    validation: OKFValidationReport
    warnings: Tuple[str, ...] = ()
    incremental_report: Optional[OKFIncrementalReport] = None
```

Honest validation reporting semantics (preserving all existing field meanings):
- Callers **MUST** inspect `OKFValidationReport.status` before interpreting `is_valid=False`:
  - `status == "validated"` with `is_valid=True` (`errors == ()`) means validation executed and passed.
  - `status == "validated"` with `is_valid=False` (and `errors`) means validation **executed and failed**.
  - `status == "skipped"` (`is_valid=False, errors=(), checked_documents=0, checked_links=0`) means validation was **not executed**; it is **neither a validation pass nor a validation failure**.
- In the `no_op` + `validate=False` path (Branch B), `OKFExportResult.validation` returns:
  `OKFValidationReport(is_valid=False, errors=(), checked_documents=0, checked_links=0, status="skipped")`.
  This avoids falsely reporting `is_valid=True` when bundle validation was skipped while keeping `"validated"` as the default for every existing 4-argument `OKFValidationReport(...)` call.

Serializer method signatures:
```python
def serialize(
    self,
    snapshot: RepositorySnapshot,
    output_dir: Union[str, Path],
    *,
    validate: bool = True,
    lock_timeout_seconds: float = 5.0,
    incremental: bool = False,
    allow_fallback: bool = True,
) -> OKFExportResult:
    ...

def serialize_incremental(
    self,
    snapshot: RepositorySnapshot,
    output_dir: Union[str, Path],
    *,
    validate: bool = True,
    lock_timeout_seconds: float = 5.0,
    allow_fallback: bool = True,
) -> OKFExportResult:
    return self.serialize(
        snapshot,
        output_dir,
        validate=validate,
        lock_timeout_seconds=lock_timeout_seconds,
        incremental=True,
        allow_fallback=allow_fallback,
    )
```

Backward compatibility & flag validation invariants:
- `OKFSerializer.render(...)` and `OKFSerializer.serialize(snapshot, output_dir)` (default `incremental=False, allow_fallback=True`) keep exact M2D.2/M2D.3 behavior and return `incremental_report=None`.
- Passing `incremental=False` with `allow_fallback=False` raises `ValueError` immediately before rendering, lock acquisition, or filesystem inspection: `allow_fallback` applies exclusively to incremental export (`incremental=True`) and must not be silently ignored when explicitly disabled.
- All existing positional/keyword calls to `serialize()` remain valid without modification.

### 8.2 Shared Helpers & Exact Export Control Flow

To avoid duplicating manifest assembly or M2D.3 staging/promotion logic across full export, Branch A fallback, and Branch C incremental export:

1. **Shared Manifest Assembly (`_assemble_manifest_and_bundle`)**:
   - Used by both `OKFSerializer.render()` and incremental Branch C.
   - Accepts `snapshot`, `reg: _RegistryState`, `doc_records: Tuple[KnowledgeDocumentRecord, ...]`, and `rendered_files: Mapping[str, bytes]`.
   - Builds the canonical `manifest` dict (`okf_version`, `snapshot_id`, `repo_id`, `commit_sha`, `content_fingerprint`, `schema_version`, `scanner_version`, sorted `entity_registry`, sorted `documents[]` with `render_input_hash` and `document_sha256`), dumps `json.dumps(manifest, indent=2, sort_keys=False, ensure_ascii=False) + "\n"`, and returns `(manifest, {**rendered_files, "okf_manifest.json": manifest_bytes})`.

2. **Shared M2D.3 Staging & Promotion (`_stage_validate_and_promote_bundle`) & Exclusive Ownership**:
   - **Exclusive Ownership of `canonical_target`**: `canonical_target` (`output_dir`) is exclusively owned by the OKF exporter:
     - **Verified `no_op` (`Branch B`)**: Performs zero filesystem writes or directory swaps, so any unrelated non-Markdown files already inside `canonical_target` remain untouched.
     - **Any non-`no_op` export (`incremental=False`, Branch A fallback, or Branch C incremental update)**: Stages only the target snapshot's OKF documents + `okf_manifest.json` into a fresh `staging_dir` and promotes via the full-directory M2D.3 backup-swap, intentionally removing deleted Markdown files and all unrelated non-Markdown files while strictly preserving sibling files/directories in `canonical_target.parent`.
   - Encapsulates lines 3091–3164 of `okf_serializer.py` without changing any M2D.3 filesystem semantics:
     1. Creates target-scoped `staging_dir = canonical_target.parent / f"{artifact_prefix}.staging.{os.getpid()}.{uuid4().hex[:8]}"` with `mkdir(parents=True, exist_ok=False)`.
     2. Writes every `.md` entry in `sorted(all_files)` (excluding `"okf_manifest.json"`) and writes `okf_manifest.json`.
     3. Executes **mandatory M2D.3 full post-staging structural validation** via `report = validate_okf_directory(staging_dir, snapshot=snapshot if validate else None, raise_on_error=True)`. On every non-`no_op` export, full YAML/frontmatter, hash, anchor, `entity_registry`, and Markdown-link checks remain enabled even when `validate=False`; `validate=False` disables only snapshot-specific validation against the incoming `RepositorySnapshot`.
     4. If `not _target_exists_as_dir(canonical_target)`: executes `os.replace(staging_dir, canonical_target)`.
     5. Else executes M2D.3 two-rename backup-swap:
        - **Step A**: `os.replace(canonical_target, backup_dir)` (`OKFSerializationError` on `OSError`, no rollback needed because `canonical_target` was untouched).
        - **Step B**: `os.replace(staging_dir, canonical_target)`; on `OSError`, rolls back via `os.replace(backup_dir, canonical_target)` and raises `OKFSerializationError` (preserving both errors if rollback also fails).
        - **Step C**: `shutil.rmtree(backup_dir)`; on `OSError`, records the cleanup warning string into a local `staging_warnings: List[str]` and continues successfully.
     6. `finally`: `if staging_dir.exists(): shutil.rmtree(staging_dir, ignore_errors=True)`.
   - Returns `(report: OKFValidationReport, staging_warnings: Tuple[str, ...])` (`report.status == "validated"`, `report.is_valid is True`).
   - **Warning Propagation Contract**: All callers (`incremental=False`, Branch A full fallback, Branch B `no_op`, and Branch C incremental export) run `_acquire_export_lock(..., warnings=warnings)`, store any result components (`documents`, `entity_registry`, `rendered_files`, `manifest`, `validation`, `incremental_report`) into local variables while holding the lock, and construct/return `OKFExportResult(..., warnings=tuple(warnings), ...)` strictly **after exiting** the `with _acquire_export_lock(...)` block. Because `with _acquire_export_lock(...)` executes `__exit__()` only upon block exit (after any `return` expression inside a `with` would otherwise have already been evaluated), constructing `OKFExportResult` outside the `with` block guarantees both Step C `staging_warnings` (`warnings.extend(staging_warnings)`) and `__exit__()` lock-cleanup warnings are preserved in `OKFExportResult.warnings`, while leaving Step A/B/validation exceptions and rollback behavior unchanged.

3. **Exact `serialize()` Control Flow**:
   - **Flag & timeout validation (step 0, common to both paths)**:
     - If `not incremental and not allow_fallback`: raise `ValueError("allow_fallback=False is only valid when incremental=True")`.
     - `timeout_seconds = _validate_lock_timeout(lock_timeout_seconds)`.
   - **Full path (`incremental=False`)**:
     1. `result = self.render(snapshot, validate=validate)`.
     2. `canonical_target = _validate_and_resolve_output_dir(output_dir)`.
     3. Under `with _acquire_export_lock(..., warnings=warnings)`:
        - `_recover_and_prepare_output_dir(canonical_target, artifact_prefix)`
        - `report, staging_warnings = _stage_validate_and_promote_bundle(...)`
        - `warnings.extend(staging_warnings)`
     4. Return `OKFExportResult(..., validation=report, warnings=tuple(warnings), incremental_report=None)`.
   - **Incremental path (`incremental=True`)**:
     1. If `validate=True`: `validate_repository_snapshot(snapshot, raise_on_error=True)` (eager `self.render()` is **not** called yet so `no_op` and reused documents do not pay full rendering cost).
     2. `canonical_target = _validate_and_resolve_output_dir(output_dir)` (rejects filesystem root, live/broken symlinks, non-directories before lock/recovery).
     3. Acquire two-level single-writer lock (`with _acquire_export_lock(canonical_target, artifact_prefix, lock_timeout_seconds=timeout_seconds, warnings=warnings):`) and collect result components locally so `OKFExportResult(..., warnings=tuple(warnings), ...)` is constructed strictly **after** the `with` block exits (`__exit__` completes):
        - Run `_recover_and_prepare_output_dir(canonical_target, artifact_prefix)` **first** so crashed Step A/B backup artifacts are healed before inspecting `okf_manifest.json`.
        - Run `ver = _verify_existing_export_for_incremental(canonical_target, snapshot, validate=validate)`.
        - **Branch A (`not ver.trusted or not ver.compatible`)**:
          - If `not allow_fallback`: raise `OKFSerializationError(f"Incremental OKF export aborted with allow_fallback=False: {ver.fallback_reason}")` (no fallback staging or promotion occurs; lock releases cleanly on exception propagation).
          - Else: compute `full_result = self.render(snapshot, validate=False)` (snapshot already validated in step 1 if `validate=True`, and `_prepare_render_state` still validates all edge/resolution targets), compute `incremental_report` (see Section 8.3), run `validation_report, staging_warnings = _stage_validate_and_promote_bundle(...)`, append `warnings.extend(staging_warnings)`, and record local result components (`snapshot.id`, `full_result.documents`, `full_result.entity_registry`, `full_result.rendered_files`, `full_result.manifest`, `validation_report`, `report_meta`) without returning inside the `with` block.
        - **Branch B (`ver.is_noop`)**:
          - Performs **zero** `staging_dir` writes and **zero** `os.replace` swaps, preserving existing file inodes, `mtime`s, and any preexisting unrelated non-Markdown files inside `canonical_target`.
          - **When `validate=True`**: `_verify_existing_export_for_incremental(..., validate=True)` has already verified `_validate_rendered_bundle(manifest=ver.prev_manifest, file_bytes_by_path=ver.verified_bytes_by_path, snapshot=snapshot, expected_okf_version=OKF_VERSION)`; capture that passed `OKFValidationReport` (`status="validated"`, `is_valid=True`, `errors=()`, checked document & link counts populated).
          - **When `validate=False`**: Do **not** call `_validate_rendered_bundle()`, do **not** parse YAML frontmatter or validate Markdown links, and do **not** route a trusted export into `corrupt_existing_export` merely because optional validation was skipped. Trust the already completed manifest JSON/duplicate-key/schema, path, `lstat`/tree, and `document_sha256` verification (`ver.trusted and ver.compatible and ver.is_noop`) and set:
            `validation_report = OKFValidationReport(is_valid=False, errors=(), checked_documents=0, checked_links=0, status="skipped")`.
          - Reconstruct `doc_records` and `entity_registry` from `ver.prev_manifest` (sorted by `doc_path` / entity ID) and `all_files = {**ver.verified_bytes_by_path, "okf_manifest.json": ver.verified_manifest_bytes}` locally without returning inside the `with` block.
        - **Branch C (`ver.trusted and ver.compatible and not ver.is_noop`)**:
          1. Call `reg, entity_hashes, edges_by_source, edges_by_target, syms_by_mod, resolutions_by_mod = self._prepare_render_state(snapshot)` (fails before staging if any edge/resolution target is missing).
          2. Call `inputs_by_path = self._build_all_render_inputs(...)`.
          3. Partition via `(added_paths, updated_paths, reused_paths, deleted_paths) = _plan_document_updates(inputs_by_path, ver.prev_manifest, new_snapshot_id=snapshot.id)`:
             - `repository.md` is forced into `updated_paths` whenever `ver.prev_manifest.get("snapshot_id") != snapshot.id`, even when its `render_input_hash` is unchanged.
          4. Render `added_paths` and `updated_paths` using `self._render_doc_from_inputs(inputs_by_path[p], snapshot_id=snapshot.id, content_fingerprint=snapshot.content_fingerprint)`.
          5. Reuse `reused_paths` via `rec, payload, fell_back = self._refresh_reused_document_or_fallback(inputs_by_path[p], existing_bytes=ver.verified_bytes_by_path[p], snapshot_id=snapshot.id, content_fingerprint=snapshot.content_fingerprint, allow_fallback=allow_fallback)`:
             - Track `actual_updated = list(updated_paths)` and `actual_reused: List[str] = []`.
             - If `fell_back` is `True`, append `p` to `actual_updated`; else append `p` to `actual_reused`.
             - Sort `actual_updated.sort()` and `actual_reused.sort()` deterministically.
          6. Omit `deleted_paths` from `rendered_files` and `doc_records` (`inputs_by_path` contains only live target documents; promotion via M2D.3 full-directory backup-swap removes deleted Markdown files and any stale non-Markdown files cleanly).
          7. Assemble `(manifest, all_files) = _assemble_manifest_and_bundle(...)`.
          8. Call `validation_report, staging_warnings = _stage_validate_and_promote_bundle(...)` (writes `all_files` to `staging_dir`, runs full `validate_okf_directory(staging_dir, snapshot=snapshot if validate else None, raise_on_error=True)`, promotes via M2D.3 Step A/B/C swap) and `warnings.extend(staging_warnings)`.
          9. Store local result components (`doc_records`, `entity_registry`, `all_files`, `manifest`, `validation_report`, and `OKFIncrementalReport(...)`) without returning inside the `with` block.
     4. After the `with _acquire_export_lock(...)` block exits cleanly (ensuring any lock-cleanup warnings from `__exit__()` are in `warnings`), construct and return `OKFExportResult(snapshot_id=snapshot.id, output_dir=canonical_target, manifest_path=canonical_target / "okf_manifest.json", documents=doc_records, entity_registry=entity_registry, rendered_files=all_files, manifest=manifest, validation=validation_report, warnings=tuple(warnings), incremental_report=incremental_report)`.

### 8.3 `OKFExportResult` & `OKFIncrementalReport` Contract Matrix

| Outcome | `rendered_files` | `validation` (`validate=True`) | `validation` (`validate=False`) | `incremental_report` |
|---|---|---|---|---|
| **Standard full (`incremental=False`)** | All rendered `.md` bytes + `okf_manifest.json` | `validate_okf_directory(staging, snapshot=snapshot)` (`status="validated"`, `is_valid=True`) | `validate_okf_directory(staging, snapshot=None)` (mandatory structural validation: `status="validated"`, `is_valid=True`) | `None` |
| **`no_op` (`incremental=True`)** | Verified on-disk `.md` bytes + `okf_manifest.json` from `canonical_target` | `_validate_rendered_bundle(..., snapshot=snapshot)` (`status="validated"`, `is_valid=True`, `checked_documents > 0`) | `OKFValidationReport(is_valid=False, errors=(), checked_documents=0, checked_links=0, status="skipped")` (not executed: neither pass nor failure; `_validate_rendered_bundle` not called) | `mode_requested="incremental"`, `mode_executed="no_op"`, `fallback_reason=None`, `added_doc_paths=()`, `updated_doc_paths=()`, `reused_doc_paths=tuple(sorted(doc_paths))`, `deleted_doc_paths=()`, `previous_snapshot_id=snapshot.id`, `target_snapshot_id=snapshot.id` |
| **Successful `incremental`** | Staged/promoted `.md` bytes (rendered + refreshed) + `okf_manifest.json` | `validate_okf_directory(staging, snapshot=snapshot)` (`status="validated"`, `is_valid=True`) | `validate_okf_directory(staging, snapshot=None)` (mandatory structural validation: `status="validated"`, `is_valid=True`) | `mode_requested="incremental"`, `mode_executed="incremental"`, `fallback_reason=None`, `added_doc_paths=tuple(sorted(added_paths))`, `updated_doc_paths=tuple(sorted(actual_updated))`, `reused_doc_paths=tuple(sorted(actual_reused))`, `deleted_doc_paths=tuple(sorted(deleted_paths))`, `previous_snapshot_id=prev_manifest["snapshot_id"]`, `target_snapshot_id=snapshot.id` |
| **`full` fallback (`incremental=True`, prior state missing or untrusted)** | Full rendered `.md` bytes + `okf_manifest.json` | `validate_okf_directory(staging, snapshot=snapshot)` (`status="validated"`, `is_valid=True`) | `validate_okf_directory(staging, snapshot=None)` (mandatory structural validation: `status="validated"`, `is_valid=True`) | `mode_requested="incremental"`, `mode_executed="full"`, `fallback_reason=<reason>`, `added_doc_paths=tuple(sorted(new_paths))`, `updated_doc_paths=()`, `reused_doc_paths=()`, `deleted_doc_paths=()`, `previous_snapshot_id=None`, `target_snapshot_id=snapshot.id` |
| **`full` fallback (`incremental=True`, prior state verified & trusted, e.g. `snapshot_envelope_incompatible` or `missing_render_input_hash`)** | Full rendered `.md` bytes + `okf_manifest.json` | `validate_okf_directory(staging, snapshot=snapshot)` (`status="validated"`, `is_valid=True`) | `validate_okf_directory(staging, snapshot=None)` (mandatory structural validation: `status="validated"`, `is_valid=True`) | `mode_requested="incremental"`, `mode_executed="full"`, `fallback_reason=<reason>`, `added_doc_paths=tuple(sorted(new_paths - prev_paths))`, `updated_doc_paths=tuple(sorted(new_paths & prev_paths))`, `reused_doc_paths=()`, `deleted_doc_paths=tuple(sorted(prev_paths - new_paths))`, `previous_snapshot_id=prev_manifest["snapshot_id"]`, `target_snapshot_id=snapshot.id` |

### 8.4 Failure Scenarios, Rollback, & Fallback Semantics Matrix

| Scenario | Behavior (`allow_fallback=True`) | Behavior (`allow_fallback=False`) | Filesystem / Rollback Effect |
|---|---|---|---|
| **Missing previous export or manifest** | Branch A full fallback (`fallback_reason="missing_existing_export"` / `"missing_manifest"`, `previous_snapshot_id=None`) | Raises `OKFSerializationError` under lock | Mandatory pre-verification `_recover_and_prepare_output_dir()` still runs per M2D.3 (may heal/clean pre-existing recovery artifacts); with `allow_fallback=False`, **no fallback staging or promotion occurs**. |
| **Corrupted / duplicate-key / invalid-invariant manifest** | Branch A full fallback (`fallback_reason="corrupt_manifest"`, `previous_snapshot_id=None`) | Raises `OKFSerializationError` | Mandatory `_recover_and_prepare_output_dir()` runs first; with `allow_fallback=False`, no fallback staging or promotion occurs and live tree is not overwritten. |
| **Untrusted prior tree (symlinks, traversal, SHA-256 mismatch, extra/missing `.md`)** | Branch A full fallback (`fallback_reason="unsafe_or_corrupt_existing_tree"` or `"corrupt_existing_export"`, `previous_snapshot_id=None`) | Raises `OKFSerializationError` | Malicious paths never opened/read/copied/deleted; `_recover_and_prepare_output_dir()` runs before verification; with `allow_fallback=False`, no fallback staging or promotion occurs. |
| **Snapshot envelope incompatible (`commit_sha`, `schema_version`, `scanner_version`, `repo_id`, `okf_version`) or legacy manifest missing `render_input_hash`** | Branch A full fallback (`fallback_reason="snapshot_envelope_incompatible"` or `"missing_render_input_hash"`, `previous_snapshot_id=prev_manifest["snapshot_id"]`) | Raises `OKFSerializationError` | Mandatory `_recover_and_prepare_output_dir()` runs first; with `allow_fallback=False`, no fallback staging or promotion occurs and verified `canonical_target` export remains untouched. |
| **Verified no-op (`snapshot_id` + `content_fingerprint` identical)** | Branch B `mode_executed="no_op"` | Branch B `mode_executed="no_op"` | Zero staging writes or swaps; file inodes and `mtime`s preserved |
| **Added / modified / deleted / renamed docs (`snapshot_id` changed)** | Branch C `mode_executed="incremental"`; `repository.md` forced into `updated_doc_paths` | Branch C `mode_executed="incremental"`; `repository.md` in `updated_doc_paths` | Staging omits deleted docs; Step A/B/C removes obsolete docs & re-renders `repository.md` |
| **Unsafe reused-doc frontmatter (block scalar, duplicate YAML key, inline comment)** | Per-doc fallback via `_refresh_reused_document_or_fallback`; doc moved from `reused` to `updated` | **Same**: single-doc fallback still executes (`allow_fallback=False` governs full fallback only) | 100% byte-for-byte parity with full export maintained |
| **Failure while writing `staging_dir`** | Exception propagates | Exception propagates | `finally` deletes partial `staging_dir`; `canonical_target` untouched |
| **Validation failure after staging (`validate_okf_directory`)** | `OKFValidationError` raised before Step A | `OKFValidationError` raised before Step A | `finally` deletes `staging_dir`; `canonical_target` untouched |
| **Step B `os.replace` failure during promotion** | M2D.3 restores `backup_dir -> canonical_target`, raises `OKFSerializationError` | M2D.3 restores `backup_dir -> canonical_target`, raises `OKFSerializationError` | Prior valid export preserved on disk; `staging_dir` cleaned up |
| **Step C backup cleanup failure (`rmtree(backup_dir)`)** | Succeeds and propagates `staging_warnings` into `OKFExportResult.warnings` across full, fallback, and incremental paths | Succeeds and propagates `staging_warnings` into `OKFExportResult.warnings` | New export promoted; cleanup warning surfaced alongside any lock warnings |
| **`incremental=False` with `allow_fallback=False`** | N/A | Raises `ValueError` before rendering, locking, or touching disk | Zero mutations; default `serialize(snapshot, output_dir)` unchanged |
| **Concurrent exports to same `output_dir`** | Serialized by `_acquire_export_lock` up to `lock_timeout_seconds` (`OKFSerializationError` on timeout) | Serialized by `_acquire_export_lock` up to `lock_timeout_seconds` (`OKFSerializationError` on timeout) | Second writer observes first writer's committed manifest & files |

### 8.5 Resolved Decisions & Target Implementation Scope

All Phase 3 architectural questions are resolved:
1. **`allow_fallback=False` with `incremental=False`**: Raises `ValueError` up front because `allow_fallback` is meaningful only when `incremental=True`; default `serialize(snapshot, output_dir)` (`incremental=False, allow_fallback=True`) is unchanged.
2. **`OKFValidationReport.status`**: Uses `status: Literal["validated", "skipped"] = "validated"`, requiring callers to inspect `status` before interpreting `is_valid=False` (`status="skipped"` means unexecuted—neither pass nor failure; `status="validated"` with `is_valid=False` means executed validation failure).
3. **Staging warning propagation**: `_stage_validate_and_promote_bundle()` returns `(report: OKFValidationReport, staging_warnings: Tuple[str, ...])`, merged into `OKFExportResult.warnings` alongside lock/recovery warnings across full export, Branch A fallback, and Branch C incremental export.
4. **Target files & explicit non-goals**: Phase 3 modifies strictly [`app/knowledge/okf_serializer.py`](../../app/knowledge/okf_serializer.py) and [`tests/unit/test_knowledge_okf_serializer.py`](../../tests/unit/test_knowledge_okf_serializer.py). No changes to `hashing.py`, `schema.py`, `db_schema.py`, `sqlite_store.py`, or M2F/LangGraph.

---

## 9. Recovery, Failure Handling, & Honest Determinism Guarantees

- **Recovery & Atomicity**: Unchanged M2D.3 locking (`_acquire_export_lock`), pre-export recovery (`_recover_and_prepare_output_dir`), staging validation, and two-rename backup-swap (`Step A / Step B / Step C`). Failed incremental exports leave the prior valid export intact/recoverable and never expose a partially updated directory.
- **No-op idempotency**: Repeated exports of an identical snapshot write zero bytes and preserve on-disk bytes, `mtime`, and inode numbers.
- **Partial-update filesystem limits (explicitly non-guaranteed)**: Under M2D.3's directory-swap strategy, `staging_dir` creates new file inodes; therefore, during any non-no-op incremental export, reused documents get new inodes, new `mtime`s, and updated `document_sha256` bytes (for refreshed `snapshot_id`/`content_fingerprint`). What M2E guarantees is **skipping redundant Markdown/YAML serialization for unimpacted documents while achieving 100% byte-for-byte parity with a full export**.

---

## 10. API Changes Summary

- Extend `KnowledgeDocumentRecord` with `render_input_hash: Optional[str] = None` *(completed in Phase 1)*.
- Extend `OKFValidationReport` with backward-compatible `status: Literal["validated", "skipped"] = "validated"`; callers must inspect `status` before interpreting `is_valid=False` (`status="skipped"` indicates validation was not executed rather than failed, whereas `status="validated"` with `is_valid=False` indicates an executed validation failure) *(Phase 3)*.
- Add `OKFIncrementalReport` dataclass (exported in `__all__`) and `incremental_report: Optional[OKFIncrementalReport] = None` field on `OKFExportResult` *(Phase 3)*.
- Extend `OKFSerializer.serialize()` with keyword-only `incremental: bool = False` and `allow_fallback: bool = True` (raising `ValueError` when `incremental=False` and `allow_fallback=False`, while keeping default `serialize(snapshot, output_dir)` unchanged) *(Phase 3)*.
- Add `OKFSerializer.serialize_incremental(snapshot, output_dir, *, validate=True, lock_timeout_seconds=5.0, allow_fallback=True) -> OKFExportResult` *(Phase 3)*.

---

## 11. Testing Strategy & Phase 3 Test Matrix (`tests/unit/test_knowledge_okf_serializer.py`)

Phase 1 and Phase 2 unit suites (`test_render_input_*`, `test_m2d2_git_baseline_exact_output_parity`, `test_phase2_*`) are already implemented and passing. Phase 3 integration adds end-to-end pipeline tests covering:

| Matrix ID | Scenario / Target | Key Assertions |
|---|---|---|
| **P3-01** | Default `serialize()` backward compatibility & invalid `allow_fallback=False` guard | `serialize(snapshot, out_dir)` retains `incremental=False` default, returns `incremental_report=None`, preserves M2D.2/M2D.3 parity. Calling `serialize(snapshot, out_dir, incremental=False, allow_fallback=False)` raises `ValueError` before rendering, locking, or filesystem writes. |
| **P3-02** | Initial / missing / corrupt / duplicate-JSON manifest fallback | `serialize_incremental()` falls back to `mode_executed="full"`, `previous_snapshot_id=None`, populates `fallback_reason`, writes valid output (`allow_fallback=True`); with `allow_fallback=False`, `_recover_and_prepare_output_dir()` still runs before verification while raising `OKFSerializationError` with no fallback staging or promotion. |
| **P3-03** | Untrusted existing tree security (traversal / symlinked dir / symlinked `.md` / SHA mismatch) | Malicious paths never opened/read (`Path.read_bytes` / `os.lstat` spies), external symlink targets untouched; `previous_snapshot_id=None` on fallback, and with `allow_fallback=False`, no fallback staging or promotion occurs while raising `OKFSerializationError`. |
| **P3-04** | Verified `no_op` fast path (`validate=True` & `validate=False`), validation-status distinction, & exclusive ownership | With `validate=True`: `_validate_rendered_bundle(..., snapshot=snapshot)` runs and returns `OKFValidationReport(..., status="validated", is_valid=True, checked_documents > 0)`. With `validate=False`: spy confirms `_validate_rendered_bundle` and `yaml.safe_load` are **not** called, trusted SHA-256/manifest match still returns `mode_executed="no_op"`, `validation == OKFValidationReport(is_valid=False, errors=(), checked_documents=0, checked_links=0, status="skipped")` (distinct from an executed failure with `status="validated", is_valid=False` and non-empty `errors`). Both execute zero `os.replace`/staging writes and preserve unrelated non-Markdown files inside `canonical_target`; a subsequent non-`no_op` incremental swap removes them. |
| **P3-05** | Added, modified, deleted, & moved/renamed documents + stale file removal | Spy on `_render_*_doc_from_inputs` proves only `added + updated` (incl. `repository.md`) are rendered; deleted `.md` files and stale non-`.md` files removed on disk while sibling files in `output_dir.parent` stay intact; 100% byte parity with fresh `serialize()`. |
| **P3-06** | `repository.md` forced re-render on `snapshot_id` change vs `content_fingerprint`-only change | On `snapshot_id` shift with identical semantic inputs, `repository.md` is in `updated_doc_paths` with updated body `- **Snapshot ID**:`, while unimpacted non-repo docs stay in `reused_doc_paths`. When only `content_fingerprint` changes, all docs reuse cleanly. |
| **P3-07** | Unsafe reused frontmatter single-doc fallback (`allow_fallback=False`) | Single unsafe reused doc falls back to full render (`updated_doc_paths`), while valid reused docs stay in `reused_doc_paths`; final output matches `serialize()` byte-for-byte. |
| **P3-08** | Envelope incompatibility (`commit_sha`, `schema_version`, `scanner_version`, `repo_id`, `okf_version`) & legacy missing `render_input_hash` | Falls back with `previous_snapshot_id=prev_manifest["snapshot_id"]` when `allow_fallback=True`; raises `OKFSerializationError` with no fallback staging or promotion when `allow_fallback=False` (after mandatory `_recover_and_prepare_output_dir()`). |
| **P3-09** | Staging failure, post-staging `OKFValidationError`, Step B rollback, Step C & Branch A lock-cleanup warning propagation, & crash recovery (Case A/B) | Staging dir cleaned; prior valid export preserved on failure/rollback; crash recovery heals prior backup before incremental verification; Step C `rmtree(backup_dir)` failure surfaces warnings in `OKFExportResult.warnings` across `incremental=False`, Branch A fallback, and Branch C incremental exports; lock-cleanup warning emitted during `_acquire_export_lock` `__exit__()` on Branch A fallback (and incremental/`no_op`/full exports) appears in returned `OKFExportResult.warnings` alongside `incremental_report`, `validation`, `documents`, `entity_registry`, `manifest`, and `rendered_files`. |
| **P3-10** | Concurrent exports & lock timeout (`incremental=True` + mixed full/incremental) | Contended lock raises `OKFSerializationError` on `lock_timeout_seconds=0`; concurrent sequential lock acquisition leaves final disk export valid and consistent. |

---

## 12. Risks, Tradeoffs, and Phase 3 Non-Goals

1. **Frontmatter snapshot coupling**: Updating `snapshot_id`/`content_fingerprint` in reused docs avoids full Markdown/YAML re-dumping while changing `document_sha256` and file inodes across non-no-op swaps.
2. **Post-staging validation cost**: Retaining full `validate_okf_directory(staging_dir)` in M2E parses all staged `.md` files (`O(total bytes)` validation cost); selective validation optimization for reused docs is explicitly deferred to a future milestone.
3. **Commit transitions**: Because `commit_sha` is stamped onto every `FactProvenance`/`InferenceProvenance`, commit changes fall back safely to full export.
4. **Two-rename swap visibility**: Uncoordinated lock-free readers still see the brief Step A→Step B absence window; mitigated by `_acquire_export_lock` and crash recovery.
5. **Explicit Phase 3 Non-Goals**: No SQLite (`sqlite_store.py`) snapshot diffing or `export_snapshot_from_store()`, no M2F/LangGraph integration, no selective validation bypass for reused docs, no in-place partial file overwriting without staging/backup-swap, and no changes to `hashing.py` or `schema.py`.

---

## 13. Implementation Phases

1. **Phase 1 *(Completed in `0a331de`)***: Extract `_<Type>RenderInputs` descriptors (including `_SymbolRenderInputs` and explicit `entity_content_hashes`) and `_canonical_sha256` `render_input_hash` computation; add `render_input_hash` to `KnowledgeDocumentRecord` and `okf_manifest.json`.
2. **Phase 2 *(Completed in `024b0f9`)***: Implement manifest path security (`_validate_previous_manifest_doc_path`, `_verify_safe_existing_path`), `_verify_existing_export_for_incremental()`, `_plan_document_updates()`, and `_refresh_reused_document_envelope()` / `_refresh_reused_document_or_fallback()`.
3. **Phase 3 *(Design Above — Pending Review)***: Wire `OKFIncrementalReport`, `OKFExportResult.incremental_report`, `_assemble_manifest_and_bundle()`, `_stage_validate_and_promote_bundle()`, `OKFSerializer.serialize(..., incremental=..., allow_fallback=...)`, and `OKFSerializer.serialize_incremental()` with the Section 11 Phase 3 test matrix in `app/knowledge/okf_serializer.py` and `tests/unit/test_knowledge_okf_serializer.py`.
