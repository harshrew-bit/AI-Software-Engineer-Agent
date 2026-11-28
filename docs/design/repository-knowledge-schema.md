# Repository Knowledge Schema Design (Milestone 2A.11)

**Status**: Revised Design Proposal (No Code Implemented)  
**Target System**: AI Software Engineer Agent (`app/repository_scanner/`)  
**Baseline**: Milestone 1 (`1c458fe`, 97 passing tests)

---

## 1. Scope & Scanner Baseline

### 1.1 Milestone 2B Scope (Explicit)
Milestone 2B (`KnowledgeGraphBuilder`) will construct:
- **Entities**: `RepositoryEntity`, `DirectoryEntity` (non-root subdirectories), `ModuleEntity` (non-skipped `.py` files excluding manifests), `SymbolEntity` (classes, functions, methods, nested symbols, and `test_case` symbols), `ConfigurationEntity` (manifests supported by `config_analyzer.py`), `DependencyEntity` (declared manifest dependencies), `FrameworkEntity`, `ImportObservation` (`FACT`), `ImportResolution` (`INFERENCE`), and the complete `DiscoveredFile` inventory.
- **Relationships**: **6** persisted knowledge-graph relationship types: `CONTAINS`, `DEFINES`, `IMPORTS`, `DECLARES`, `USES_FRAMEWORK`, and `TESTS`.
- **Explicitly Deferred**:
  - `ArchitectureComponentEntity` and `BELONGS_TO` edges are **deferred to Milestone 2D/2F** (not constructed in M2B and not populated in M2C).
  - SQLite persistence (`M2C`), OKF Markdown serialization (`M2D`), incremental updates (`M2E`), and LangGraph integration (`M2F`).

> [!NOTE]
> JavaScript, TypeScript, and Rust symbol-level AST analysis **does not exist** in the scanner and is **out of scope** for Milestone 2B. Non-Python files are represented only in the `DiscoveredFile` inventory and manifest metadata.

### 1.2 Scanner Baseline vs. Gaps
- **Already Extracted (`FACT`)**: `RepositoryRootMetadata`, `DiscoveredFile`, `LanguageStat`, `PythonModuleInfo` (module path, docstring, `ImportInfo`, `FunctionInfo`, `ClassInfo` including nested classes/functions, line numbers, `parse_error`), `ConfigFileInfo`, `DependencyInfo`, `FrameworkDetection`, `test_files`, `ScanWarning`.
- **Requires Additional Deterministic Analysis**:
  - `DirectoryEntity` hierarchy from `DiscoveredFile.path`.
  - Separating raw `ImportObservation` (`FACT`) from `ImportResolution` (`INFERENCE`), including package-to-import-name mismatch resolution (`PyGithub` → `github`, `Pillow` → `PIL`, etc.) and explicit `UnresolvedImport` tracking.
  - Test-role tagging on `SymbolEntity` and evidence-backed `TESTS` edge inference.
  - Git `HEAD` commit SHA, remote URL, and content-fingerprint calculation.
- **Deferred / Future Inference & LLM**: `ArchitectureComponentEntity` grouping (`INFERENCE` via directory heuristics in M2D/M2F) and natural-language summaries (`GeneratedAnnotation` in M2D+).

---

## 2. Recommended Entity Model

Every entity is defined as a Pydantic v2 `BaseModel`. `FACT` and `INFERENCE` entities never embed `GENERATED` prose directly; generated descriptions live in a separate `GeneratedAnnotation` record keyed by `(entity_id, content_hash)` (where `content_hash = fact_hash` for `FACT` entities and `content_hash = inference_hash` for `INFERENCE` entities).

### 2.1 `RepositoryEntity`
- **Purpose**: Root anchor for a repository.
- **Required**: `id`, `name`, `root_path`, `language_stats`, `provenance` (`FactProvenance`).
- **Optional**: `remote_url`, `default_branch`, `commit_sha`.
- **ID Strategy**: `repo:git:<canonical_slug_or_hash>` (when remote exists) or `repo:local:<sha256_12(resolved_root)>`.

### 2.2 `DirectoryEntity`
- **Purpose**: Non-excluded **subdirectory** in the repository tree (`RepositoryEntity` is the implicit root container, so `path == ""` is not emitted as a separate `DirectoryEntity`).
- **Required**: `id`, `repo_id`, `path` (non-empty relative POSIX path, e.g. `"app"`, `"app/graph"`), `name`, `provenance` (`FactProvenance`).
- **Optional**: `parent_dir_id` (`None` when direct child of `RepositoryEntity`), `role_hint` (`InferenceProvenance`, e.g. `"tests"`, `"api"`).
- **ID Strategy**: `dir:<repo_id>:<encoded_path>`.

### 2.3 `ModuleEntity`
- **Purpose**: Non-skipped Python source or Python test file (`extension == ".py"` and `skipped_reason is None`), excluding manifest files (`setup.py` is represented as `ConfigurationEntity`, keeping `ModuleEntity` and `ConfigurationEntity` mutually exclusive).
- **File Inventory vs. ModuleEntity**:
  - **All discovered files** (including non-Python source like `.ts`/`.rs`, Markdown, binary, oversized, and unreadable files) are recorded in `RepositorySnapshot.file_inventory` (`DiscoveredFile`) and `file_fingerprints`.
  - **Manifests** (`pyproject.toml`, `requirements*.txt`, `setup.cfg`, `setup.py`, `Pipfile`, `package.json`, `Cargo.toml`) become `ConfigurationEntity` nodes.
  - **Python `.py` files** (non-skipped, non-manifest) become `ModuleEntity` nodes. Non-Python source files do **not** become `ModuleEntity` nodes in Milestone 2B.
- **Required**: `id`, `repo_id`, `file_path`, `module_name`, `language`, `size_bytes`, `is_test_file`, `provenance` (`FactProvenance`).
- **Optional**: `line_count`, `docstring`, `parse_error`, `directory_id`, `test_framework` (for test files, e.g. `"pytest"`), `import_observations: List[ImportObservation]`.
- **Note**: `ModuleEntity` does **not** store a separate `unresolved_imports` list; unresolved/ambiguous import state lives canonically in `ImportResolution` (any unresolved-import list is a derived view over `ImportResolution` records where `target_kind in ("unresolved", "ambiguous")`).
- **ID Strategy**: `mod:<repo_id>:<encoded_file_path>`.

### 2.4 `SymbolEntity` (Unified — Includes Test Functions)
- **Purpose**: Single canonical entity for Python classes, functions, methods, nested classes, nested functions, **and test functions/methods** (eliminating a separate `TestFunctionEntity` model).
- **Required**: `id`, `repo_id`, `module_id`, `kind` (`"class" | "function" | "method" | "nested_class" | "nested_function"`), `name`, `qualified_name`, `start_line`, `provenance` (`FactProvenance`).
- **Optional**: `end_line`, `parent_symbol_id`, `signature`, `parameters`, `return_annotation`, `is_async`, `bases`, `decorators`, `docstring`, `roles: List[Literal["test_case", "test_fixture"]]`.
- **Deterministic Test-Role Classification** (separate from `TESTS` edge inference):
  Roles are assigned **only** to symbols inside `ModuleEntity(is_test_file=True)`:
  - `"test_case"`:
    - **pytest**: top-level function or method in a `Test*` class (without `__init__`) whose `name.startswith("test_")`.
    - **unittest**: method named `test_*` inside a class whose `bases` resolve via the module's `ImportObservation`s to `unittest.TestCase` or `unittest.IsolatedAsyncioTestCase` (e.g., `import unittest` + `unittest.TestCase`, `import unittest as u` + `u.TestCase`, or `from unittest import TestCase [as TC]` + `TestCase`/`TC`). A class is **never** classified solely because a base textually contains `"TestCase"` without import evidence.
  - `"test_fixture"`: function/method whose `decorators` resolve via `ImportObservation`s or standard `@pytest.fixture` / `@fixture` forms (e.g. `pytest.fixture`, `pytest.fixture(...)`, or `from pytest import fixture [as f]` + `@f`).
  - **Ambiguous / unsupported**: helper functions in test files (e.g. `make_user()`, `_setup()`), classes with unverified `TestCase` bases, and symbols outside `is_test_file=True` receive `roles = []`.
- **ID Strategy**: `sym:<repo_id>:<encoded_file_path>#<qualified_name>` (appending `@<occurrence_index>` if a file contains duplicate qualified names such as conditional definitions).

### 2.5 `ConfigurationEntity`
- **Purpose**: Project manifest or dependency configuration file.
- **Required**: `id`, `repo_id`, `file_path`, `file_type`, `provenance` (`FactProvenance`).
- **Optional**: `project_name`, `project_version`, `requires_python`, `metadata`.
- **ID Strategy**: `cfg:<repo_id>:<encoded_file_path>`.

### 2.6 `DependencyEntity`
- **Purpose**: External package **declared** in a supported manifest (`pyproject.toml`, `requirements*.txt`, `setup.cfg`, `setup.py`, `Pipfile`, `package.json`, `Cargo.toml`).
- **Creation Semantics**:
  - Created **only** from manifest declarations (`FACT`, `FactProvenance`).
  - An observed Python `import` that matches a declared `DependencyEntity` resolves to that entity (`target_kind="external_dependency"`).
  - An `import` **without** a matching manifest declaration **must not** auto-create a `DependencyEntity` and **never** implies the package is installed; it remains an `ImportObservation` (`FACT`) with `ImportResolution(target_kind="unresolved")`.
- **Required**: `id`, `repo_id`, `normalized_name`, `ecosystem` (`"python" | "npm" | "cargo"`), `provenance` (`FactProvenance`).
- **Optional**: `specifiers: List[DependencySpecifier]` (`source_file`, `group`, `specifier`), `known_import_roots: List[str]`.
- **ID Strategy**: `dep:<repo_id>:<ecosystem>:<normalized_name>`.

### 2.7 `FrameworkEntity`
- **Purpose**: Higher-level technology/framework classification inferred from one or more `DependencyEntity` and `ImportObservation` facts (distinct from `DependencyEntity`, which represents a single installable package).
- **Required**: `id`, `repo_id`, `name`, `category`, `provenance` (`InferenceProvenance` with `confidence` and `supporting_fact_ids`).
- **ID Strategy**: `fw:<repo_id>:<normalized_name>`.

### 2.8 `ArchitectureComponentEntity` *(Deferred to M2D/M2F)*
- **Purpose**: Logical subsystem grouping directories and modules (e.g. `repository_scanner`).
- **Required**: `id`, `repo_id`, `name`, `grouping_strategy` (`"package_dir" | "heuristic"`), `provenance` (`InferenceProvenance`). Any future LLM-generated architectural narrative is stored separately via `GeneratedAnnotation`.
- **ID Strategy**: `comp:<repo_id>:<slug>`.

### 2.9 `KnowledgeDocumentEntity`
- **Purpose**: OKF serialization/index record for a rendered Markdown document (multi-entity summary, not 1:1 per symbol).
- **Persistence Boundary (Option B)**: `KnowledgeDocumentEntity` is **not** persisted in `knowledge_nodes` during Milestone 2B/2C graph construction, and OKF document-to-entity references (`DESCRIBES` links) are **not** persisted as `knowledge_edges` rows. Both are maintained solely by the OKF serializer/index in Milestone 2D (e.g. `okf_manifest.json` + Markdown cross-links), keeping `knowledge_nodes` and `knowledge_edges` focused on repository code, configuration, and architecture.
- **Required**: `id`, `repo_id`, `doc_path`, `doc_type`, `entity_ids: List[str]`, `content_hash`, `provenance`.
- **Optional**: `frontmatter_valid: bool`, `broken_links: List[str]`.
- **ID Strategy**: `doc:<repo_id>:<encoded_doc_path>`.

### 2.10 Supporting Models: `FileFingerprint` & `KnowledgeEdge`
- **`FileFingerprint` (Pydantic `BaseModel`)**: Minimal content-integrity record for `content_fingerprint` and incremental diffing (avoids duplicating `DiscoveredFile` metadata such as `extension`, `language`, `is_binary`, `is_test_file`):
  - `file_path: str` (relative POSIX path)
  - `size_bytes: int` (`ge=0`)
  - `content_status: Literal["hashed", "skipped_oversized", "skipped_binary", "unreadable"]`
  - `file_sha256: Optional[str]` (64-char lowercase hex when `content_status == "hashed"`, `None` otherwise — enforced via `@model_validator`)
- **`KnowledgeEdge` (Pydantic `BaseModel`)**: Directed relationship between two entities in the same snapshot:
  - `id: str`
  - `source_id: str`
  - `target_id: str`
  - `relation_type: Literal["CONTAINS", "DEFINES", "IMPORTS", "DECLARES", "USES_FRAMEWORK", "TESTS"]`
  - `metadata: Dict[str, Any] = Field(default_factory=dict)`
  - `provenance: Union[FactProvenance, InferenceProvenance]` (canonical `origin` is `provenance.category`: `"FACT"` or `"INFERENCE"`)

### 2.11 `RepositorySnapshot` (Graph Return Envelope)
- **Purpose**: Canonical top-level Pydantic `BaseModel` returned by M2B `KnowledgeGraphBuilder` (in-memory, no SQLite/OKF/LangGraph) and persisted across normalized tables in M2C.
- **Fields**:
  - `id: str` (`snap:<repo_id>:<commit_or_dirty>:<content_fingerprint>:<schema_version>:<scanner_version>`)
  - `schema_version: str`, `scanner_version: str`, `commit_sha: Optional[str]`, `content_fingerprint: str`
  - `repository: RepositoryEntity`
  - `directories: List[DirectoryEntity]`
  - `configurations: List[ConfigurationEntity]`
  - `dependencies: List[DependencyEntity]`
  - `frameworks: List[FrameworkEntity]`
  - `modules: List[ModuleEntity]`
  - `symbols: List[SymbolEntity]`
  - `file_inventory: List[DiscoveredFile]` (single canonical owner of discovered-file metadata in M2B; persisted to `discovered_files` in M2C)
  - `file_fingerprints: List[FileFingerprint]` (persisted to `file_fingerprints` in M2C)
  - `import_resolutions: List[ImportResolution]` (persisted to `import_resolutions` in M2C)
  - `edges: List[KnowledgeEdge]` (persisted to `knowledge_edges` in M2C)

---

## 3. Import Observations vs. Import Resolution

Raw imports and resolved targets are strictly separated:

1. **`ImportBinding` & `ImportObservation` (`FACT`)**: Lossless ordered representation of a Python import statement:
   ```python
   class ImportBinding(BaseModel):
       binding_ordinal: int = Field(ge=0)
       imported_name: str = Field(min_length=1)
       local_alias: Optional[str] = None

   class ImportObservation(BaseModel):
       id: str                       # imp:<module_id>:L<line_number>:<ordinal>
       module: str                   # "" for `from . import foo`
       bindings: List[ImportBinding] = Field(min_length=1)
       is_from_import: bool
       level: int = Field(ge=0)      # 0 = absolute, 1+ = relative
       line_number: int = Field(ge=1)
       provenance: FactProvenance

       @model_validator(mode="after")
       def _validate_contiguous_ordinals(self) -> "ImportObservation":
           if [b.binding_ordinal for b in self.bindings] != list(range(len(self.bindings))):
               raise ValueError("bindings must have contiguous 0-based binding_ordinal values")
           return self
   ```
   > [!NOTE]
   > **Required M1 `ImportInfo` Extension (M2B Pre-Step)**: Milestone 1's `ImportInfo` (`app/repository_scanner/models.py`) uses `names: List[str]` + `aliases: Dict[str, str]`, which is lossy for repeated names with different aliases (e.g., `from pkg import a, a as b`). M2B will extend `ImportInfo` / `python_parser.py` minimally to emit ordered `(imported_name, local_alias)` bindings so `ImportObservation.bindings` is 100% lossless.
2. **`ImportResolution` (`INFERENCE`, per-binding cardinality)**:
   `ImportObservation` remains 1:1 with `ImportInfo`. To guarantee unique identity even for repeated names with different aliases (`from package import a, a as b`), **one `ImportResolution` is emitted per `(observation_id, binding_ordinal)`**:
   - `resolution_id`: `res:<observation_id>:<binding_ordinal>` (deterministic, persisted column, collision-free)
   - `observation_id`: `str`
   - `binding_ordinal`: `int` (`0`-based index into `ImportObservation.bindings`)
   - `imported_name`: `str` (`ImportObservation.bindings[binding_ordinal].imported_name`)
   - `local_name`: `str` (the root name bound in the importing module's local scope — e.g. `"x"` for `import x.y`, `"z"` for `import x.y as z`, `"b"` for `from pkg import a as b`)
   - `local_alias`: `Optional[str]` (`ImportObservation.bindings[binding_ordinal].local_alias`)
   - `target_kind`: `"internal_module" | "stdlib" | "external_dependency" | "ambiguous" | "unresolved"`
   - `target_id`: `Optional[str]` (`ModuleEntity.id` for `"internal_module"`, `DependencyEntity.id` for `"external_dependency"`, and `None` for `"stdlib"`, `"ambiguous"`, and `"unresolved"`)
   - `resolved_symbol_id`: `Optional[str]` (`SymbolEntity.id` when `target_kind == "internal_module"` and `is_from_import == True` and `imported_name` matches a top-level symbol in that module; `None` for `import x.y` or when unresolved)
   - `candidate_target_ids`: `List[str]` (populated when `target_kind == "ambiguous"`)
   - `resolved_module_name`: `Optional[str]` (canonical stdlib module name when `target_kind == "stdlib"`, or resolved internal module dotted path)
   - `unresolved_reason`: `Optional[str]` (`"not_in_repo_or_manifests" | "imported_name_not_found" | "ambiguous_distribution_match" | "relative_out_of_bounds" | "dynamic_or_empty"`)
   - `provenance`: `InferenceProvenance` (carries `category="INFERENCE"`, `rule`, `supporting_fact_ids`, `confidence`, `commit_sha`, `scanner_version`)

**Python Import Binding & Dotted-Import Semantics**:
| Statement | `full_module_path` | `imported_name` | `local_name` | `local_alias` | `IMPORTS` Edge Target & Metadata |
|---|---|---|---|---|---|
| `import x.y` | `x.y` | `x.y` | `x` | `None` | Target: `x.y` (or `x` dep); metadata records `bindings: [{0, "x.y", "x", null}]` |
| `import x.y as z` | `x.y` | `x.y` | `z` | `"z"` | Target: `x.y` (or `x` dep); metadata records `bindings: [{0, "x.y", "z", "z"}]` |
| `from x.y import Calculator` | `x.y` | `Calculator` | `Calculator` | `None` | Target: `x.y`; `resolved_symbol_id = x.y#Calculator` (if internal) |
| `from x.y import Calculator as C` | `x.y` | `Calculator` | `C` | `"C"` | Target: `x.y`; `resolved_symbol_id = x.y#Calculator` (if internal) |
| `from package import a, a as b` | `package` | `a` (`#0`), `a` (`#1`) | `a` (`#0`), `b` (`#1`) | `None` (`#0`), `"b"` (`#1`) | Two `ImportResolution`s (`binding_ordinal` `0` and `1`); one deduplicated `IMPORTS` edge per `(source, target, observation_id)` |
| `from . import foo` | `""` (`level=1`) | `foo` | `foo` | `None` | Target: relative `.foo` `ModuleEntity` (or `foo` in `__init__.py`) |

- **Submodule Import Resolution (`from package import name` / `from . import name`)**:
  For `is_from_import == True` where `resolved_pkg` (after resolving `level > 0` relative paths) matches an internal package/module prefix, the builder applies this deterministic precedence without executing code:
  1. **Step A — Submodule check first**: Compute `candidate_mod = f"{resolved_pkg}.{imported_name}"` (or `imported_name` if `resolved_pkg == ""`). If a `ModuleEntity` with `module_name == candidate_mod` exists in the snapshot (e.g., `from app import calc` or `from . import calc` when `app.calc` exists):
     - `target_kind = "internal_module"`, `target_id = submodule.id` (`mod:...:app/calc.py`), `resolved_module_name = candidate_mod`, `resolved_symbol_id = None`, `rule = "submodule_lookup"`.
     - Emits `IMPORTS` edge `source_module -> submodule.id`. Aliases (`from app import calc as c`) set `local_name = "c"`, `local_alias = "c"`.
  2. **Step B — Top-level symbol in containing module**: If no submodule `candidate_mod` exists and a `ModuleEntity` with `module_name == resolved_pkg` exists with a top-level `SymbolEntity` matching `imported_name`:
     - `target_kind = "internal_module"`, `target_id = containing_module.id`, `resolved_module_name = resolved_pkg`, `resolved_symbol_id = symbol.id`.
     - Emits `IMPORTS` edge `source_module -> containing_module.id`.
  3. **Step C — Unresolved**: If neither submodule nor top-level symbol exists (and `containing_module.parse_error is None`, `imported_name != "*"`), emit `target_kind = "unresolved"`, `target_id = None`, `resolved_symbol_id = None`, `resolved_module_name = resolved_pkg`, `unresolved_reason = "imported_name_not_found"`.
- **Module-level `IMPORTS` edges**: Emitted at `(source_module_id, target_id, observation_id)` granularity (deduplicated if multiple bindings in the same `ImportObservation` resolve to the same `target_id`).

**Standard Library vs. Internal vs. External Imports**:
- **Standard library (`"stdlib"`)**: Matched against `sys.stdlib_module_names`. `target_id` is `None` and `resolved_module_name` holds the canonical stdlib module name (e.g., `"os"`, `"typing"`). The raw `ImportObservation` is preserved, **no** fake `DependencyEntity` is created, and **no** `IMPORTS` edge is emitted to a nonexistent stdlib entity.
- **Internal module (`"internal_module"`)**: Matched to a `ModuleEntity` in the same snapshot; `target_id = ModuleEntity.id` and an `IMPORTS` edge (`Module -> Module`) is emitted.
- **External dependency (`"external_dependency"`)**: Matched to a declared `DependencyEntity` from a manifest; `target_id = DependencyEntity.id` and an `IMPORTS` edge (`Module -> Dependency`) is emitted.

**Import Resolution Ambiguity & Package-to-Import Mismatches**:
`IMPORT_ROOT_TO_PACKAGE` is a **heuristic lookup table**, not an authoritative package registry. Multiple PyPI distributions can share an import root or namespace (e.g., `google` with `google-genai` and `google-auth`). The resolver applies deterministic rules in order:
1. **Internal module & relative import resolution**: Resolve against repository `ModuleEntity.module_name` (and `level > 0` package paths) first.
2. **Standard library**: Check `sys.stdlib_module_names`.
3. **Namespace packages**: Check longest-prefix / two-segment heuristic (e.g., `google.genai` → `google-genai`) against declared `DependencyEntity` records before falling back to single-root lookup.
4. **Heuristic alias & normalized match**: Consult `IMPORT_ROOT_TO_PACKAGE` (e.g., `sklearn` → `scikit-learn`, `PIL` → `pillow`, `yaml` → `pyyaml`, `bs4` → `beautifulsoup4`, `dotenv` → `python-dotenv`, `github` → `pygithub`) and PEP 503 normalization (`_` → `-`) against declared dependencies.
5. **Ambiguous or missing matches**:
   - If one import root or namespace maps to **multiple** declared distributions, set `target_kind = "ambiguous"`, `target_id = None`, `candidate_target_ids = [...]`, `unresolved_reason = "ambiguous_distribution_match"`. **Never** emit a confident `IMPORTS` edge to a single dependency when ambiguous.
   - If no declared dependency or internal module matches, set `target_kind = "unresolved"`, `unresolved_reason = "not_in_repo_or_manifests"`.
   - Every raw `ImportObservation` (`FACT`) is always preserved regardless of resolution outcome.

---

## 4. Relationship Model

In **Milestone 2B and 2C**, there are **6 persisted knowledge-graph relationship types** (`CONTAINS`, `DEFINES`, `IMPORTS`, `DECLARES`, `USES_FRAMEWORK`, `TESTS`). `DEPENDS_ON` is removed as redundant with `Module IMPORTS Dependency`, `BELONGS_TO` (`Module -> ArchitectureComponent`) is **deferred to Milestone 2D/2F**, and OKF `DESCRIBES` links live in the M2D OKF index rather than persisted `knowledge_edges`:

| # | Source | Relation | Target | Origin | Required Metadata & Evidence |
|---|---|---|---|---|---|
| 1 | `Repository` / `Directory` | `CONTAINS` | `Directory` / `Module` / `Configuration` | `FACT` | `path`; `FactProvenance` (`Repository` holds root-level items directly; `DirectoryEntity` holds nested items) |
| 2 | `Module` | `DEFINES` | `Symbol` | `FACT` | `kind`, `start_line`, `end_line`; `FactProvenance` |
| 3 | `Module` | `IMPORTS` | `Module` / `Dependency` | `INFERENCE` | `observation_id`, `line_number`, `bindings: List[{binding_ordinal, imported_name, local_name, local_alias}]`, `is_from_import`, `level`; `InferenceProvenance` |
| 4 | `Configuration` | `DECLARES` | `Dependency` | `FACT` | `declarations: List[{group, specifier}]`; `FactProvenance` (aggregated per `(Configuration, Dependency)` pair so multiple groups/specifiers never collide) |
| 5 | `Repository` | `USES_FRAMEWORK` | `Framework` | `INFERENCE` | `confidence`, `supporting_fact_ids`; `InferenceProvenance` |
| 6 | `Symbol` (role=`test_case`) | `TESTS` | `Symbol` (`call_and_import`, `receiver_method_call`) or `Module` (`import_only` only) | `INFERENCE` | One edge per `(test_symbol_id, target_id)` pair. `metadata["evidence_records"]`: non-empty sorted list of `TestEvidenceRecord` (`evidence_type`, `import_observation_id`, `rule`, `confidence`, `supporting_fact_ids`). `InferenceProvenance` (`confidence` = max confidence across `evidence_records`, `supporting_fact_ids` = deduplicated union) |

- **Deferred Relationships (M2D/M2F)**: `BELONGS_TO` (`Module -> ArchitectureComponent`) is deferred alongside `ArchitectureComponentEntity` and is not part of the M2B/M2C graph.
- **OKF Document References (M2D, non-graph)**: `KnowledgeDocumentEntity.entity_ids` and Markdown relative links represent OKF `DESCRIBES` references in `okf_manifest.json`, explicitly separate from persisted `knowledge_edges`.
- **Edge Identity**:
  - Standard edges (`CONTAINS`, `DEFINES`, `DECLARES`, `USES_FRAMEWORK`, `TESTS`): `edge:<relation_type>:<source_id>-><target_id>` (one `TESTS` edge per `(test_symbol_id, target_id)` pair, aggregating all distinct `TestEvidenceRecord`s).
  - `IMPORTS` edges: **always** `edge:IMPORTS:<source_id>-><target_id>#<observation_id>` so every import statement has a unique, traceable edge ID.
- **`TESTS` Evidence Aggregation & Provenance**:
  ```python
  class TestEvidenceRecord(BaseModel):
      evidence_type: Literal["call_and_import", "receiver_method_call", "import_only"]
      import_observation_id: str
      rule: str
      confidence: Literal["high", "medium", "low"]
      supporting_fact_ids: List[str]  # Canonical order per evidence_type
  ```
  - **Deduplication & Ordering**: Deduplicate records by `(evidence_type, import_observation_id, rule, tuple(supporting_fact_ids))` and sort deterministically by `(confidence_rank, evidence_type, import_observation_id, tuple(supporting_fact_ids))` where `{"high": 0, "medium": 1, "low": 2}`.
  - **Edge-Level Provenance**: `edge.provenance.confidence = max_confidence(evidence_records)` (by `"high" > "medium" > "low"`), `edge.provenance.rule = "test_evidence_aggregation"` when `len(evidence_records) > 1` else `evidence_records[0].rule`, and `edge.provenance.supporting_fact_ids` is the deduplicated union `[test_symbol_id, *sorted(other_fact_ids)]`. Every weaker record retains its own `confidence` and `rule` inside `metadata["evidence_records"]` without being discarded or silently promoted.
- **Test-to-Symbol Inference Rules**:
  Importing a symbol or module in a test file does **not** prove a test function exercises it. Deterministic AST matching inside a `SymbolEntity(roles=["test_case"])` body resolves against `ImportResolution.local_name`:
  1. **Direct imported function/class call (`call_and_import`, `confidence="high"`)**: `from x.y import Calculator` + `Calculator(...)` → `test_fn TESTS x.y#Calculator` (`supporting_fact_ids`: `[test_symbol_id, import_observation_id, target_symbol_id]`).
  2. **Dotted-import attribute chain (`call_and_import`, `confidence="high"`)**: For `import app.calc`, `local_name = "app"` binds the root namespace, **not** a symbol. When the AST calls `app.calc.Calculator()`, the builder splits the `Attribute` chain `["app", "calc", "Calculator"]`, matches prefix `"app.calc"` to `ImportResolution(resolved_module_name="app.calc", target_id="mod:...:app/calc.py")`, and resolves the trailing attribute `"Calculator"` to `sym:...:app/calc.py#Calculator`. For `import app.calc as c`, `local_name = "c"` maps directly to `mod:...:app/calc.py`, so `c.Calculator()` resolves to `sym:...:app/calc.py#Calculator`.
  3. **Method call on instantiated variable (`receiver_method_call`, `confidence="high"`)**: `calculator = Calculator()` or `calculator = app.calc.Calculator()` followed by `calculator.add(1, 2)` → `test_fn TESTS app.calc#Calculator.add` (`supporting_fact_ids`: `[test_symbol_id, import_observation_id, class_symbol_id, method_symbol_id]`), **only** when intra-procedural `Assign` / `AnnAssign` binds `calculator` to an imported class resolved by Rules 1–2.
  4. **Aliased imports**: `from x.y import Calculator as C` (`local_name="C"`) or `import x.y as z` (`local_name="z"`) maps directly via `ImportResolution.local_name` before applying Rules 1–3.
  5. **Module-level `import_only` (`confidence="low"`)**: Emitted **only** for `Symbol(role="test_case") -> Module` (**never** `-> Symbol`) when the test module imports an internal `ModuleEntity` **and** the test function's AST body contains an observed reference (`Name` or `Attribute` matching `ImportResolution.local_name`) to that imported module binding, but no finer symbol binding can be resolved statically (`supporting_fact_ids`: `[test_symbol_id, import_observation_id, target_module_id]`). If there is **no** observed reference in the test function body, emit **no** `TESTS` edge.
  6. **Statically unresolvable or unreferenced chains** (e.g. `getattr`, chained untyped calls `a.b().c()`, unannotated fixture parameters, or unused imports in a test file): emit **no** `TESTS` edge.

---

## 5. Stable Identifier Strategy

- **Remote Repository ID**: Normalize Git URL (strip `.git`, lowercase host/owner/repo, normalize SSH/HTTPS) → `repo:git:<url_safe_slug>` (e.g. `repo:git:github.com/example/calc-service`).
- **Local Repository ID (No Remote)**: `repo:local:<sha256_12(resolved_abs_path)>`.
- **Safe Encoding**: Path segments in IDs are URL-escaped for reserved delimiters (`%`, `#`, `:`, whitespace) while keeping `/` readable, or paired with a 6-char SHA-256 suffix in filesystem paths.
- **Duplicate Qualified Symbols**: If a module defines multiple symbols with the same `qualified_name` (e.g., `@overload` or conditional `if/else` definitions), append `@<1_based_occurrence_index>` (e.g. `sym:...#parse@2`).
- **Snapshot Identity**: `snap:<repo_id>:<commit_or_dirty>:<content_fingerprint>:<schema_version>:<scanner_version>`.
  - `commit_or_dirty`: `HEAD` 40-char SHA if clean Git repo, else `"dirty"` or `"nogit"`.
  - `content_fingerprint`: full 64-character lowercase hexadecimal SHA-256 digest over sorted `(file_path, size_bytes, content_status, file_sha256_or_sentinel)` tuples, where:
    - `content_status` is `"hashed"` (content read and hashed), `"skipped_oversized"`, `"skipped_binary"`, or `"unreadable"`.
    - `file_sha256` is the 64-char SHA-256 hex digest when `content_status == "hashed"`, and `None` (sentinel `"UNHASHED"` in the snapshot digest input) when skipped or unreadable — **never** the empty-file SHA-256 (`e3b0c442...`).
    - Additions, removals, size changes, and status transitions of skipped/unreadable files all deterministically alter `content_fingerprint`.
  - `schema_version`: e.g. `"1.0.0"`; `scanner_version`: e.g. `"0.1.0"`.
- **Rename Stability Disclaimer**: `Module` and `Symbol` IDs encode `file_path` and `qualified_name`. They remain stable when unrelated files are added/removed or line numbers shift, **not** across file moves or symbol renames.

---

## 6. Provenance Model (`FACT` / `INFERENCE` / `GENERATED`)

```python
class FactProvenance(BaseModel):
    category: Literal["FACT"] = "FACT"
    source_file: str
    start_line: Optional[int] = None
    end_line: Optional[int] = None
    extraction_method: str        # "file_discovery" | "ast_parser" | "tomllib" | "requirements_parser"
    commit_sha: Optional[str] = None
    scanner_version: str

class InferenceProvenance(BaseModel):
    category: Literal["INFERENCE"] = "INFERENCE"
    rule: str                     # e.g. "relative_import_resolution", "test_ast_call_match"
    supporting_fact_ids: List[str]
    confidence: Literal["high", "medium", "low"]
    commit_sha: Optional[str] = None
    scanner_version: str

class GeneratedAnnotation(BaseModel):
    category: Literal["GENERATED"] = "GENERATED"
    entity_id: str
    content_hash: str             # fact_hash for FACT entities; inference_hash for INFERENCE entities
    summary: str
    provider: str
    model: str
    generated_at: str
```

Facts have **no** arbitrary `confidence: 1.0` field; `confidence` exists only on `InferenceProvenance`. Generated prose is stored in `GeneratedAnnotation` and **never** overwrites `FACT` or `INFERENCE` fields.

### 6.1 Canonical Node Hashing (`fact_hash`, `import_observation_hash`, and `inference_hash`)
Every persisted knowledge node has a deterministic 64-character lowercase SHA-256 `content_hash` computed from `json.dumps(projection, sort_keys=True, separators=(",", ":"), ensure_ascii=False)`:

- **`import_observation_hash(obs: ImportObservation) -> str`**:
  Canonical SHA-256 of `[obs.module, [[b.binding_ordinal, b.imported_name, b.local_alias] for b in obs.bindings], obs.is_from_import, obs.level]`. *(Excludes `obs.id` and `obs.line_number` so harmless blank-line shifts do not invalidate hashes.)*

- **`fact_hash(entity) -> str` (for `FACT` entities)**:
  - **`RepositoryEntity`**: `{"type": "Repository", "id": id, "name": name, "language_stats": sorted([[s.language, s.file_count, s.total_bytes] for s in language_stats])}`. *(Excludes `root_path`, `commit_sha`, `scanner_version`.)*
  - **`DirectoryEntity`**: `{"type": "Directory", "id": id, "path": path, "name": name, "parent_dir_id": parent_dir_id}`. *(Excludes `role_hint` [`INFERENCE`], `commit_sha`, `scanner_version`.)*
  - **`ModuleEntity`**: `{"type": "Module", "id": id, "file_path": file_path, "module_name": module_name, "language": language, "is_test_file": is_test_file, "docstring": docstring, "parse_error": parse_error, "import_hashes": sorted([import_observation_hash(i) for i in import_observations])}`. *(Excludes `size_bytes` and `line_count` [inventory/volatile], `test_framework` [`INFERENCE`], `commit_sha`, `scanner_version`.)*
  - **`SymbolEntity`**: `{"type": "Symbol", "id": id, "module_id": module_id, "parent_symbol_id": parent_symbol_id, "kind": kind, "name": name, "qualified_name": qualified_name, "signature": signature, "parameters": list(parameters), "return_annotation": return_annotation, "is_async": is_async, "bases": list(bases), "decorators": list(decorators), "docstring": docstring}`. *(Preserves `parameters`, `bases`, and `decorators` order; excludes `start_line`, `end_line`, `roles` [`INFERENCE`], `commit_sha`, `scanner_version`.)*
  - **`ConfigurationEntity`**: `{"type": "Configuration", "id": id, "file_path": file_path, "file_type": file_type, "project_name": project_name, "project_version": project_version, "requires_python": requires_python, "metadata": metadata}`.
  - **`DependencyEntity`**: `{"type": "Dependency", "id": id, "normalized_name": normalized_name, "ecosystem": ecosystem, "specifiers": sorted([[s.source_file, s.group, s.specifier] for s in specifiers])}`.

- **`inference_hash(entity) -> str` (for `INFERENCE` entities such as `FrameworkEntity`)**:
  - **`FrameworkEntity`**: `{"type": "Framework", "id": id, "name": name, "category": category, "rule": provenance.rule, "confidence": provenance.confidence, "supporting_fact_hashes": sorted([canonical_fact_hash(f) for f in supporting_facts])}`, where `canonical_fact_hash(f)` dispatches to `import_observation_hash(f)` for `ImportObservation` facts and `fact_hash(f)` for `FACT` entities (`DependencyEntity`, etc.).
  - Changes whenever any supporting `FACT` changes, or when the inference `rule` / `confidence` changes; unaffected by `commit_sha` or harmless line shifts.

- **Annotation Validity**: `GeneratedAnnotation(entity_id, content_hash)` keys on `(entity_id, content_hash)` (`fact_hash` for `FACT` entities, `inference_hash` for `INFERENCE` entities) and remains valid across commits or scanner upgrades as long as `content_hash` is unchanged.

---

## 7. Example JSON Representation (`RepositorySnapshot`, Internally Consistent)

Scenario: `pyproject.toml` declares `pydantic>=2.6.0`; `app/calc.py` defines `Calculator.add`; `app/service.py` imports `Calculator` from `app.calc` and imports an unresolved module `custom_metrics`; `tests/test_calc.py` imports `Calculator` and executes `calculator = Calculator(); assert calculator.add(1, 2) == 3` inside `test_add`.

```json
{
  "id": "snap:repo:git:github.com/example/calc:a1b2c3d4e5f6789012345678901234567890abcd:9f8e7d6c5b4a3210fedcba98765432100123456789abcdef0123456789abcdef:1.0.0:0.1.0",
  "schema_version": "1.0.0",
  "scanner_version": "0.1.0",
  "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
  "content_fingerprint": "9f8e7d6c5b4a3210fedcba98765432100123456789abcdef0123456789abcdef",
  "repository": {
    "id": "repo:git:github.com/example/calc",
    "name": "calc",
    "root_path": "/workspace/calc",
    "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
    "language_stats": [
      { "language": "Python", "file_count": 3, "total_bytes": 420 },
      { "language": "TOML", "file_count": 1, "total_bytes": 48 }
    ],
    "provenance": {
      "category": "FACT",
      "source_file": ".",
      "extraction_method": "file_discovery",
      "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
      "scanner_version": "0.1.0"
    }
  },
  "directories": [
    {
      "id": "dir:repo:git:github.com/example/calc:app",
      "repo_id": "repo:git:github.com/example/calc",
      "path": "app",
      "name": "app",
      "provenance": {
        "category": "FACT",
        "source_file": "app",
        "extraction_method": "file_discovery",
        "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
        "scanner_version": "0.1.0"
      }
    },
    {
      "id": "dir:repo:git:github.com/example/calc:tests",
      "repo_id": "repo:git:github.com/example/calc",
      "path": "tests",
      "name": "tests",
      "provenance": {
        "category": "FACT",
        "source_file": "tests",
        "extraction_method": "file_discovery",
        "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
        "scanner_version": "0.1.0"
      }
    }
  ],
  "configurations": [
    {
      "id": "cfg:repo:git:github.com/example/calc:pyproject.toml",
      "repo_id": "repo:git:github.com/example/calc",
      "file_path": "pyproject.toml",
      "file_type": "pyproject.toml",
      "project_name": "calc",
      "project_version": "0.1.0",
      "provenance": {
        "category": "FACT",
        "source_file": "pyproject.toml",
        "extraction_method": "tomllib",
        "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
        "scanner_version": "0.1.0"
      }
    }
  ],
  "dependencies": [
    {
      "id": "dep:repo:git:github.com/example/calc:python:pydantic",
      "repo_id": "repo:git:github.com/example/calc",
      "normalized_name": "pydantic",
      "ecosystem": "python",
      "specifiers": [{ "source_file": "pyproject.toml", "group": "default", "specifier": "pydantic>=2.6.0" }],
      "provenance": {
        "category": "FACT",
        "source_file": "pyproject.toml",
        "extraction_method": "tomllib",
        "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
        "scanner_version": "0.1.0"
      }
    }
  ],
  "frameworks": [
    {
      "id": "fw:repo:git:github.com/example/calc:pydantic",
      "repo_id": "repo:git:github.com/example/calc",
      "name": "Pydantic",
      "category": "validation",
      "provenance": {
        "category": "INFERENCE",
        "rule": "framework_manifest_and_import_match",
        "supporting_fact_ids": [
          "dep:repo:git:github.com/example/calc:python:pydantic",
          "imp:mod:repo:git:github.com/example/calc:app/calc.py:L1:0"
        ],
        "confidence": "high",
        "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
        "scanner_version": "0.1.0"
      }
    }
  ],
  "modules": [
    {
      "id": "mod:repo:git:github.com/example/calc:app/calc.py",
      "repo_id": "repo:git:github.com/example/calc",
      "file_path": "app/calc.py",
      "module_name": "app.calc",
      "language": "Python",
      "size_bytes": 142,
      "is_test_file": false,
      "import_observations": [
        {
          "id": "imp:mod:repo:git:github.com/example/calc:app/calc.py:L1:0",
          "module": "pydantic",
          "bindings": [{ "binding_ordinal": 0, "imported_name": "BaseModel", "local_alias": null }],
          "is_from_import": true,
          "level": 0,
          "line_number": 1,
          "provenance": {
            "category": "FACT",
            "source_file": "app/calc.py",
            "start_line": 1,
            "end_line": 1,
            "extraction_method": "ast_parser",
            "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
            "scanner_version": "0.1.0"
          }
        }
      ],
      "provenance": {
        "category": "FACT",
        "source_file": "app/calc.py",
        "extraction_method": "ast_parser",
        "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
        "scanner_version": "0.1.0"
      }
    },
    {
      "id": "mod:repo:git:github.com/example/calc:app/service.py",
      "repo_id": "repo:git:github.com/example/calc",
      "file_path": "app/service.py",
      "module_name": "app.service",
      "language": "Python",
      "size_bytes": 168,
      "is_test_file": false,
      "import_observations": [
        {
          "id": "imp:mod:repo:git:github.com/example/calc:app/service.py:L1:0",
          "module": "calc",
          "bindings": [{ "binding_ordinal": 0, "imported_name": "Calculator", "local_alias": null }],
          "is_from_import": true,
          "level": 1,
          "line_number": 1,
          "provenance": {
            "category": "FACT",
            "source_file": "app/service.py",
            "start_line": 1,
            "end_line": 1,
            "extraction_method": "ast_parser",
            "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
            "scanner_version": "0.1.0"
          }
        },
        {
          "id": "imp:mod:repo:git:github.com/example/calc:app/service.py:L2:0",
          "module": "custom_metrics",
          "bindings": [{ "binding_ordinal": 0, "imported_name": "custom_metrics", "local_alias": null }],
          "is_from_import": false,
          "level": 0,
          "line_number": 2,
          "provenance": {
            "category": "FACT",
            "source_file": "app/service.py",
            "start_line": 2,
            "end_line": 2,
            "extraction_method": "ast_parser",
            "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
            "scanner_version": "0.1.0"
          }
        },
        {
          "id": "imp:mod:repo:git:github.com/example/calc:app/service.py:L3:0",
          "module": "app",
          "bindings": [{ "binding_ordinal": 0, "imported_name": "calc", "local_alias": null }],
          "is_from_import": true,
          "level": 0,
          "line_number": 3,
          "provenance": {
            "category": "FACT",
            "source_file": "app/service.py",
            "start_line": 3,
            "end_line": 3,
            "extraction_method": "ast_parser",
            "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
            "scanner_version": "0.1.0"
          }
        }
      ],
      "provenance": {
        "category": "FACT",
        "source_file": "app/service.py",
        "extraction_method": "ast_parser",
        "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
        "scanner_version": "0.1.0"
      }
    },
    {
      "id": "mod:repo:git:github.com/example/calc:tests/test_calc.py",
      "repo_id": "repo:git:github.com/example/calc",
      "file_path": "tests/test_calc.py",
      "module_name": "tests.test_calc",
      "language": "Python",
      "size_bytes": 110,
      "is_test_file": true,
      "test_framework": "pytest",
      "import_observations": [
        {
          "id": "imp:mod:repo:git:github.com/example/calc:tests/test_calc.py:L1:0",
          "module": "app.calc",
          "bindings": [{ "binding_ordinal": 0, "imported_name": "Calculator", "local_alias": null }],
          "is_from_import": true,
          "level": 0,
          "line_number": 1,
          "provenance": {
            "category": "FACT",
            "source_file": "tests/test_calc.py",
            "start_line": 1,
            "end_line": 1,
            "extraction_method": "ast_parser",
            "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
            "scanner_version": "0.1.0"
          }
        }
      ],
      "provenance": {
        "category": "FACT",
        "source_file": "tests/test_calc.py",
        "extraction_method": "ast_parser",
        "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
        "scanner_version": "0.1.0"
      }
    }
  ],
  "symbols": [
    {
      "id": "sym:repo:git:github.com/example/calc:app/calc.py#Calculator",
      "repo_id": "repo:git:github.com/example/calc",
      "module_id": "mod:repo:git:github.com/example/calc:app/calc.py",
      "kind": "class",
      "name": "Calculator",
      "qualified_name": "Calculator",
      "bases": ["BaseModel"],
      "start_line": 3,
      "end_line": 6,
      "roles": [],
      "provenance": {
        "category": "FACT",
        "source_file": "app/calc.py",
        "start_line": 3,
        "end_line": 6,
        "extraction_method": "ast_parser",
        "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
        "scanner_version": "0.1.0"
      }
    },
    {
      "id": "sym:repo:git:github.com/example/calc:app/calc.py#Calculator.add",
      "repo_id": "repo:git:github.com/example/calc",
      "module_id": "mod:repo:git:github.com/example/calc:app/calc.py",
      "parent_symbol_id": "sym:repo:git:github.com/example/calc:app/calc.py#Calculator",
      "kind": "method",
      "name": "add",
      "qualified_name": "Calculator.add",
      "signature": "def add(self, a: int, b: int) -> int",
      "start_line": 4,
      "end_line": 6,
      "roles": [],
      "provenance": {
        "category": "FACT",
        "source_file": "app/calc.py",
        "start_line": 4,
        "end_line": 6,
        "extraction_method": "ast_parser",
        "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
        "scanner_version": "0.1.0"
      }
    },
    {
      "id": "sym:repo:git:github.com/example/calc:tests/test_calc.py#test_add",
      "repo_id": "repo:git:github.com/example/calc",
      "module_id": "mod:repo:git:github.com/example/calc:tests/test_calc.py",
      "kind": "function",
      "name": "test_add",
      "qualified_name": "test_add",
      "signature": "def test_add()",
      "start_line": 3,
      "end_line": 4,
      "roles": ["test_case"],
      "provenance": {
        "category": "FACT",
        "source_file": "tests/test_calc.py",
        "start_line": 3,
        "end_line": 4,
        "extraction_method": "ast_parser",
        "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
        "scanner_version": "0.1.0"
      }
    }
  ],
  "file_inventory": [
    { "path": "app/calc.py", "size_bytes": 142, "extension": ".py", "language": "Python", "is_binary": false, "is_test_file": false, "skipped_reason": null },
    { "path": "app/service.py", "size_bytes": 168, "extension": ".py", "language": "Python", "is_binary": false, "is_test_file": false, "skipped_reason": null },
    { "path": "pyproject.toml", "size_bytes": 48, "extension": ".toml", "language": "TOML", "is_binary": false, "is_test_file": false, "skipped_reason": null },
    { "path": "tests/test_calc.py", "size_bytes": 110, "extension": ".py", "language": "Python", "is_binary": false, "is_test_file": true, "skipped_reason": null }
  ],
  "file_fingerprints": [
    { "file_path": "app/calc.py", "size_bytes": 142, "content_status": "hashed", "file_sha256": "1111111111111111111111111111111111111111111111111111111111111111" },
    { "file_path": "app/service.py", "size_bytes": 168, "content_status": "hashed", "file_sha256": "2222222222222222222222222222222222222222222222222222222222222222" },
    { "file_path": "pyproject.toml", "size_bytes": 48, "content_status": "hashed", "file_sha256": "3333333333333333333333333333333333333333333333333333333333333333" },
    { "file_path": "tests/test_calc.py", "size_bytes": 110, "content_status": "hashed", "file_sha256": "4444444444444444444444444444444444444444444444444444444444444444" }
  ],
  "import_resolutions": [
    {
      "resolution_id": "res:imp:mod:repo:git:github.com/example/calc:app/calc.py:L1:0:0",
      "observation_id": "imp:mod:repo:git:github.com/example/calc:app/calc.py:L1:0",
      "binding_ordinal": 0,
      "imported_name": "BaseModel",
      "local_name": "BaseModel",
      "local_alias": null,
      "target_kind": "external_dependency",
      "target_id": "dep:repo:git:github.com/example/calc:python:pydantic",
      "resolved_symbol_id": null,
      "candidate_target_ids": [],
      "resolved_module_name": "pydantic",
      "unresolved_reason": null,
      "provenance": {
        "category": "INFERENCE",
        "rule": "normalized_dep_match",
        "supporting_fact_ids": [
          "imp:mod:repo:git:github.com/example/calc:app/calc.py:L1:0",
          "dep:repo:git:github.com/example/calc:python:pydantic"
        ],
        "confidence": "high",
        "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
        "scanner_version": "0.1.0"
      }
    },
    {
      "resolution_id": "res:imp:mod:repo:git:github.com/example/calc:app/service.py:L1:0:0",
      "observation_id": "imp:mod:repo:git:github.com/example/calc:app/service.py:L1:0",
      "binding_ordinal": 0,
      "imported_name": "Calculator",
      "local_name": "Calculator",
      "local_alias": null,
      "target_kind": "internal_module",
      "target_id": "mod:repo:git:github.com/example/calc:app/calc.py",
      "resolved_symbol_id": "sym:repo:git:github.com/example/calc:app/calc.py#Calculator",
      "candidate_target_ids": [],
      "resolved_module_name": "app.calc",
      "unresolved_reason": null,
      "provenance": {
        "category": "INFERENCE",
        "rule": "relative_module_lookup",
        "supporting_fact_ids": [
          "imp:mod:repo:git:github.com/example/calc:app/service.py:L1:0",
          "mod:repo:git:github.com/example/calc:app/calc.py",
          "sym:repo:git:github.com/example/calc:app/calc.py#Calculator"
        ],
        "confidence": "high",
        "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
        "scanner_version": "0.1.0"
      }
    },
    {
      "resolution_id": "res:imp:mod:repo:git:github.com/example/calc:app/service.py:L2:0:0",
      "observation_id": "imp:mod:repo:git:github.com/example/calc:app/service.py:L2:0",
      "binding_ordinal": 0,
      "imported_name": "custom_metrics",
      "local_name": "custom_metrics",
      "local_alias": null,
      "target_kind": "unresolved",
      "target_id": null,
      "resolved_symbol_id": null,
      "candidate_target_ids": [],
      "resolved_module_name": null,
      "unresolved_reason": "not_in_repo_or_manifests",
      "provenance": {
        "category": "INFERENCE",
        "rule": "not_in_repo_or_manifests",
        "supporting_fact_ids": [
          "imp:mod:repo:git:github.com/example/calc:app/service.py:L2:0"
        ],
        "confidence": "high",
        "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
        "scanner_version": "0.1.0"
      }
    },
    {
      "resolution_id": "res:imp:mod:repo:git:github.com/example/calc:app/service.py:L3:0:0",
      "observation_id": "imp:mod:repo:git:github.com/example/calc:app/service.py:L3:0",
      "binding_ordinal": 0,
      "imported_name": "calc",
      "local_name": "calc",
      "local_alias": null,
      "target_kind": "internal_module",
      "target_id": "mod:repo:git:github.com/example/calc:app/calc.py",
      "resolved_symbol_id": null,
      "candidate_target_ids": [],
      "resolved_module_name": "app.calc",
      "unresolved_reason": null,
      "provenance": {
        "category": "INFERENCE",
        "rule": "submodule_lookup",
        "supporting_fact_ids": [
          "imp:mod:repo:git:github.com/example/calc:app/service.py:L3:0",
          "mod:repo:git:github.com/example/calc:app/calc.py"
        ],
        "confidence": "high",
        "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
        "scanner_version": "0.1.0"
      }
    },
    {
      "resolution_id": "res:imp:mod:repo:git:github.com/example/calc:tests/test_calc.py:L1:0:0",
      "observation_id": "imp:mod:repo:git:github.com/example/calc:tests/test_calc.py:L1:0",
      "binding_ordinal": 0,
      "imported_name": "Calculator",
      "local_name": "Calculator",
      "local_alias": null,
      "target_kind": "internal_module",
      "target_id": "mod:repo:git:github.com/example/calc:app/calc.py",
      "resolved_symbol_id": "sym:repo:git:github.com/example/calc:app/calc.py#Calculator",
      "candidate_target_ids": [],
      "resolved_module_name": "app.calc",
      "unresolved_reason": null,
      "provenance": {
        "category": "INFERENCE",
        "rule": "internal_module_lookup",
        "supporting_fact_ids": [
          "imp:mod:repo:git:github.com/example/calc:tests/test_calc.py:L1:0",
          "mod:repo:git:github.com/example/calc:app/calc.py",
          "sym:repo:git:github.com/example/calc:app/calc.py#Calculator"
        ],
        "confidence": "high",
        "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
        "scanner_version": "0.1.0"
      }
    }
  ],
  "edges": [
    {
      "id": "edge:CONTAINS:repo:git:github.com/example/calc->cfg:repo:git:github.com/example/calc:pyproject.toml",
      "source_id": "repo:git:github.com/example/calc",
      "target_id": "cfg:repo:git:github.com/example/calc:pyproject.toml",
      "relation_type": "CONTAINS",
      "metadata": { "path": "pyproject.toml" },
      "provenance": {
        "category": "FACT",
        "source_file": "pyproject.toml",
        "extraction_method": "file_discovery",
        "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
        "scanner_version": "0.1.0"
      }
    },
    {
      "id": "edge:CONTAINS:repo:git:github.com/example/calc->dir:repo:git:github.com/example/calc:app",
      "source_id": "repo:git:github.com/example/calc",
      "target_id": "dir:repo:git:github.com/example/calc:app",
      "relation_type": "CONTAINS",
      "metadata": { "path": "app" },
      "provenance": {
        "category": "FACT",
        "source_file": "app",
        "extraction_method": "file_discovery",
        "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
        "scanner_version": "0.1.0"
      }
    },
    {
      "id": "edge:CONTAINS:repo:git:github.com/example/calc->dir:repo:git:github.com/example/calc:tests",
      "source_id": "repo:git:github.com/example/calc",
      "target_id": "dir:repo:git:github.com/example/calc:tests",
      "relation_type": "CONTAINS",
      "metadata": { "path": "tests" },
      "provenance": {
        "category": "FACT",
        "source_file": "tests",
        "extraction_method": "file_discovery",
        "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
        "scanner_version": "0.1.0"
      }
    },
    {
      "id": "edge:CONTAINS:dir:repo:git:github.com/example/calc:app->mod:repo:git:github.com/example/calc:app/calc.py",
      "source_id": "dir:repo:git:github.com/example/calc:app",
      "target_id": "mod:repo:git:github.com/example/calc:app/calc.py",
      "relation_type": "CONTAINS",
      "metadata": { "path": "app/calc.py" },
      "provenance": {
        "category": "FACT",
        "source_file": "app/calc.py",
        "extraction_method": "file_discovery",
        "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
        "scanner_version": "0.1.0"
      }
    },
    {
      "id": "edge:CONTAINS:dir:repo:git:github.com/example/calc:app->mod:repo:git:github.com/example/calc:app/service.py",
      "source_id": "dir:repo:git:github.com/example/calc:app",
      "target_id": "mod:repo:git:github.com/example/calc:app/service.py",
      "relation_type": "CONTAINS",
      "metadata": { "path": "app/service.py" },
      "provenance": {
        "category": "FACT",
        "source_file": "app/service.py",
        "extraction_method": "file_discovery",
        "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
        "scanner_version": "0.1.0"
      }
    },
    {
      "id": "edge:CONTAINS:dir:repo:git:github.com/example/calc:tests->mod:repo:git:github.com/example/calc:tests/test_calc.py",
      "source_id": "dir:repo:git:github.com/example/calc:tests",
      "target_id": "mod:repo:git:github.com/example/calc:tests/test_calc.py",
      "relation_type": "CONTAINS",
      "metadata": { "path": "tests/test_calc.py" },
      "provenance": {
        "category": "FACT",
        "source_file": "tests/test_calc.py",
        "extraction_method": "file_discovery",
        "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
        "scanner_version": "0.1.0"
      }
    },
    {
      "id": "edge:DEFINES:mod:repo:git:github.com/example/calc:app/calc.py->sym:repo:git:github.com/example/calc:app/calc.py#Calculator",
      "source_id": "mod:repo:git:github.com/example/calc:app/calc.py",
      "target_id": "sym:repo:git:github.com/example/calc:app/calc.py#Calculator",
      "relation_type": "DEFINES",
      "metadata": { "kind": "class", "start_line": 3, "end_line": 6 },
      "provenance": {
        "category": "FACT",
        "source_file": "app/calc.py",
        "start_line": 3,
        "end_line": 6,
        "extraction_method": "ast_parser",
        "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
        "scanner_version": "0.1.0"
      }
    },
    {
      "id": "edge:DEFINES:mod:repo:git:github.com/example/calc:app/calc.py->sym:repo:git:github.com/example/calc:app/calc.py#Calculator.add",
      "source_id": "mod:repo:git:github.com/example/calc:app/calc.py",
      "target_id": "sym:repo:git:github.com/example/calc:app/calc.py#Calculator.add",
      "relation_type": "DEFINES",
      "metadata": { "kind": "method", "start_line": 4, "end_line": 6 },
      "provenance": {
        "category": "FACT",
        "source_file": "app/calc.py",
        "start_line": 4,
        "end_line": 6,
        "extraction_method": "ast_parser",
        "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
        "scanner_version": "0.1.0"
      }
    },
    {
      "id": "edge:DEFINES:mod:repo:git:github.com/example/calc:tests/test_calc.py->sym:repo:git:github.com/example/calc:tests/test_calc.py#test_add",
      "source_id": "mod:repo:git:github.com/example/calc:tests/test_calc.py",
      "target_id": "sym:repo:git:github.com/example/calc:tests/test_calc.py#test_add",
      "relation_type": "DEFINES",
      "metadata": { "kind": "function", "start_line": 3, "end_line": 4 },
      "provenance": {
        "category": "FACT",
        "source_file": "tests/test_calc.py",
        "start_line": 3,
        "end_line": 4,
        "extraction_method": "ast_parser",
        "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
        "scanner_version": "0.1.0"
      }
    },
    {
      "id": "edge:DECLARES:cfg:repo:git:github.com/example/calc:pyproject.toml->dep:repo:git:github.com/example/calc:python:pydantic",
      "source_id": "cfg:repo:git:github.com/example/calc:pyproject.toml",
      "target_id": "dep:repo:git:github.com/example/calc:python:pydantic",
      "relation_type": "DECLARES",
      "metadata": { "declarations": [{ "group": "default", "specifier": "pydantic>=2.6.0" }] },
      "provenance": {
        "category": "FACT",
        "source_file": "pyproject.toml",
        "extraction_method": "tomllib",
        "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
        "scanner_version": "0.1.0"
      }
    },
    {
      "id": "edge:IMPORTS:mod:repo:git:github.com/example/calc:app/calc.py->dep:repo:git:github.com/example/calc:python:pydantic#imp:mod:repo:git:github.com/example/calc:app/calc.py:L1:0",
      "source_id": "mod:repo:git:github.com/example/calc:app/calc.py",
      "target_id": "dep:repo:git:github.com/example/calc:python:pydantic",
      "relation_type": "IMPORTS",
      "metadata": {
        "observation_id": "imp:mod:repo:git:github.com/example/calc:app/calc.py:L1:0",
        "line_number": 1,
        "bindings": [{ "binding_ordinal": 0, "imported_name": "BaseModel", "local_name": "BaseModel", "local_alias": null }],
        "is_from_import": true,
        "level": 0
      },
      "provenance": {
        "category": "INFERENCE",
        "rule": "normalized_dep_match",
        "supporting_fact_ids": [
          "imp:mod:repo:git:github.com/example/calc:app/calc.py:L1:0",
          "dep:repo:git:github.com/example/calc:python:pydantic"
        ],
        "confidence": "high",
        "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
        "scanner_version": "0.1.0"
      }
    },
    {
      "id": "edge:IMPORTS:mod:repo:git:github.com/example/calc:app/service.py->mod:repo:git:github.com/example/calc:app/calc.py#imp:mod:repo:git:github.com/example/calc:app/service.py:L1:0",
      "source_id": "mod:repo:git:github.com/example/calc:app/service.py",
      "target_id": "mod:repo:git:github.com/example/calc:app/calc.py",
      "relation_type": "IMPORTS",
      "metadata": {
        "observation_id": "imp:mod:repo:git:github.com/example/calc:app/service.py:L1:0",
        "line_number": 1,
        "bindings": [{ "binding_ordinal": 0, "imported_name": "Calculator", "local_name": "Calculator", "local_alias": null }],
        "is_from_import": true,
        "level": 1
      },
      "provenance": {
        "category": "INFERENCE",
        "rule": "relative_module_lookup",
        "supporting_fact_ids": [
          "imp:mod:repo:git:github.com/example/calc:app/service.py:L1:0",
          "mod:repo:git:github.com/example/calc:app/calc.py"
        ],
        "confidence": "high",
        "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
        "scanner_version": "0.1.0"
      }
    },
    {
      "id": "edge:IMPORTS:mod:repo:git:github.com/example/calc:app/service.py->mod:repo:git:github.com/example/calc:app/calc.py#imp:mod:repo:git:github.com/example/calc:app/service.py:L3:0",
      "source_id": "mod:repo:git:github.com/example/calc:app/service.py",
      "target_id": "mod:repo:git:github.com/example/calc:app/calc.py",
      "relation_type": "IMPORTS",
      "metadata": {
        "observation_id": "imp:mod:repo:git:github.com/example/calc:app/service.py:L3:0",
        "line_number": 3,
        "bindings": [{ "binding_ordinal": 0, "imported_name": "calc", "local_name": "calc", "local_alias": null }],
        "is_from_import": true,
        "level": 0
      },
      "provenance": {
        "category": "INFERENCE",
        "rule": "submodule_lookup",
        "supporting_fact_ids": [
          "imp:mod:repo:git:github.com/example/calc:app/service.py:L3:0",
          "mod:repo:git:github.com/example/calc:app/calc.py"
        ],
        "confidence": "high",
        "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
        "scanner_version": "0.1.0"
      }
    },
    {
      "id": "edge:IMPORTS:mod:repo:git:github.com/example/calc:tests/test_calc.py->mod:repo:git:github.com/example/calc:app/calc.py#imp:mod:repo:git:github.com/example/calc:tests/test_calc.py:L1:0",
      "source_id": "mod:repo:git:github.com/example/calc:tests/test_calc.py",
      "target_id": "mod:repo:git:github.com/example/calc:app/calc.py",
      "relation_type": "IMPORTS",
      "metadata": {
        "observation_id": "imp:mod:repo:git:github.com/example/calc:tests/test_calc.py:L1:0",
        "line_number": 1,
        "bindings": [{ "binding_ordinal": 0, "imported_name": "Calculator", "local_name": "Calculator", "local_alias": null }],
        "is_from_import": true,
        "level": 0
      },
      "provenance": {
        "category": "INFERENCE",
        "rule": "internal_module_lookup",
        "supporting_fact_ids": [
          "imp:mod:repo:git:github.com/example/calc:tests/test_calc.py:L1:0",
          "mod:repo:git:github.com/example/calc:app/calc.py"
        ],
        "confidence": "high",
        "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
        "scanner_version": "0.1.0"
      }
    },
    {
      "id": "edge:USES_FRAMEWORK:repo:git:github.com/example/calc->fw:repo:git:github.com/example/calc:pydantic",
      "source_id": "repo:git:github.com/example/calc",
      "target_id": "fw:repo:git:github.com/example/calc:pydantic",
      "relation_type": "USES_FRAMEWORK",
      "metadata": {},
      "provenance": {
        "category": "INFERENCE",
        "rule": "framework_manifest_and_import_match",
        "supporting_fact_ids": [
          "dep:repo:git:github.com/example/calc:python:pydantic",
          "imp:mod:repo:git:github.com/example/calc:app/calc.py:L1:0"
        ],
        "confidence": "high",
        "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
        "scanner_version": "0.1.0"
      }
    },
    {
      "id": "edge:TESTS:sym:repo:git:github.com/example/calc:tests/test_calc.py#test_add->sym:repo:git:github.com/example/calc:app/calc.py#Calculator",
      "source_id": "sym:repo:git:github.com/example/calc:tests/test_calc.py#test_add",
      "target_id": "sym:repo:git:github.com/example/calc:app/calc.py#Calculator",
      "relation_type": "TESTS",
      "metadata": {
        "evidence_records": [
          {
            "evidence_type": "call_and_import",
            "import_observation_id": "imp:mod:repo:git:github.com/example/calc:tests/test_calc.py:L1:0",
            "rule": "test_ast_call_match",
            "confidence": "high",
            "supporting_fact_ids": [
              "sym:repo:git:github.com/example/calc:tests/test_calc.py#test_add",
              "imp:mod:repo:git:github.com/example/calc:tests/test_calc.py:L1:0",
              "sym:repo:git:github.com/example/calc:app/calc.py#Calculator"
            ]
          }
        ]
      },
      "provenance": {
        "category": "INFERENCE",
        "rule": "test_ast_call_match",
        "supporting_fact_ids": [
          "sym:repo:git:github.com/example/calc:tests/test_calc.py#test_add",
          "imp:mod:repo:git:github.com/example/calc:tests/test_calc.py:L1:0",
          "sym:repo:git:github.com/example/calc:app/calc.py#Calculator"
        ],
        "confidence": "high",
        "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
        "scanner_version": "0.1.0"
      }
    },
    {
      "id": "edge:TESTS:sym:repo:git:github.com/example/calc:tests/test_calc.py#test_add->sym:repo:git:github.com/example/calc:app/calc.py#Calculator.add",
      "source_id": "sym:repo:git:github.com/example/calc:tests/test_calc.py#test_add",
      "target_id": "sym:repo:git:github.com/example/calc:app/calc.py#Calculator.add",
      "relation_type": "TESTS",
      "metadata": {
        "evidence_records": [
          {
            "evidence_type": "receiver_method_call",
            "import_observation_id": "imp:mod:repo:git:github.com/example/calc:tests/test_calc.py:L1:0",
            "rule": "test_ast_receiver_method_match",
            "confidence": "high",
            "supporting_fact_ids": [
              "sym:repo:git:github.com/example/calc:tests/test_calc.py#test_add",
              "imp:mod:repo:git:github.com/example/calc:tests/test_calc.py:L1:0",
              "sym:repo:git:github.com/example/calc:app/calc.py#Calculator",
              "sym:repo:git:github.com/example/calc:app/calc.py#Calculator.add"
            ]
          }
        ]
      },
      "provenance": {
        "category": "INFERENCE",
        "rule": "test_ast_receiver_method_match",
        "supporting_fact_ids": [
          "sym:repo:git:github.com/example/calc:tests/test_calc.py#test_add",
          "imp:mod:repo:git:github.com/example/calc:tests/test_calc.py:L1:0",
          "sym:repo:git:github.com/example/calc:app/calc.py#Calculator",
          "sym:repo:git:github.com/example/calc:app/calc.py#Calculator.add"
        ],
        "confidence": "high",
        "commit_sha": "a1b2c3d4e5f6789012345678901234567890abcd",
        "scanner_version": "0.1.0"
      }
    }
  ]
}
```

---

## 8. Incremental Update Strategy & Affected Closure

When moving from snapshot $S_1$ to $S_2$:

1. **Changed File Set $C$**: Compare `file_fingerprints` `(file_path, size_bytes, content_status, file_sha256)` between $S_1$ and $S_2$:
   - $C_{added}$: `file_path` present in $S_2$ and absent in $S_1$.
   - $C_{deleted}$: `file_path` present in $S_1$ and absent in $S_2$.
   - $C_{modified}$: `file_path` present in both $S_1$ and $S_2$ where any of `(size_bytes, content_status, file_sha256)` differs (a change in `content_status` such as `"skipped_oversized"` ↔ `"hashed"` counts as modified even when `file_path` and `size_bytes` are unchanged).
   - Renames are represented deterministically as $Deleted(old) + Added(new)$ (and may be paired for annotation reuse only when both have `content_status == "hashed"` and a unique matching `file_sha256`).
2. **Affected Closure Calculation**:
   - **Direct owned entities**: Any `Module`, `Symbol`, `Configuration`, and outgoing edges owned by files in $C_{modified} \cup C_{deleted}$ are marked dirty/deleted.
   - **Incoming-edge dependents**: Any module $m$ with an incoming/referencing edge to a deleted/modified/renamed module or symbol (`m IMPORTS x` or `test TESTS x` where $x \in C_{modified} \cup C_{deleted}$) is added to the **re-resolution set** $R$.
   - **Unresolved-import re-evaluation**: If $C_{added}$ introduces any new Python module or manifest dependency, all existing modules containing `ImportResolution(target_kind in ("unresolved", "ambiguous"))` records are added to $R$.
   - **Manifest-driven global recomputation**: If any `ConfigurationEntity` file is in $C$, recompute all `DependencyEntity` nodes, `DECLARES` edges, `ImportResolution` for external dependencies, and `FrameworkEntity` detections.
   - **Generated summary invalidation (Milestone 2E only — out of scope for Milestone 2B)**:
     - **Architecture & Repository summaries**: invalidated **transitively** when any supporting `FACT` in their constituent modules or dependencies changes.
     - **Module summaries**: invalidated when the module's own `content_hash` (`fact_hash`) or its **direct dependency `FACT`s** change.
3. **Transactional Commit**: Apply node/edge deletions and upserts inside one SQLite transaction, leaving zero dangling edges.

---

## 9. Graph Validation Invariants

The knowledge builder and storage layer enforce two tiers of validation:

### 9.1 Pydantic Model Validation (Per-Entity / Per-Edge)
- Required field presence, types, and non-empty string identifiers.
- Valid `category` literals (`"FACT" | "INFERENCE" | "GENERATED"`).
- Valid 40-character hexadecimal `commit_sha` format when `commit_sha` is present.
- `IMPORTS` edges must include `metadata["observation_id"]`.
- `TESTS` edges must include non-empty `metadata["evidence_records"]` (`List[TestEvidenceRecord]`) and `InferenceProvenance`.

### 9.2 Graph-Level Validation (Cross-Entity Snapshot Integrity)
1. **Referential edge endpoints**: Every edge's `source_id` and `target_id` must exist in the same snapshot.
2. **Symbol-to-Module integrity**: Every `SymbolEntity.module_id` must reference an existing `ModuleEntity` in the snapshot.
3. **Nested symbol integrity**: Every non-null `SymbolEntity.parent_symbol_id` must reference an existing `SymbolEntity` in the snapshot.
4. **Import resolution integrity**: Every `ImportResolution.observation_id` must reference an existing `ImportObservation` in the snapshot.
5. **Provenance fact integrity**: Every entry in `InferenceProvenance.supporting_fact_ids` must reference an existing `FACT` entity or `ImportObservation` in the snapshot.
6. **Unique identifiers**: All entity IDs and edge IDs must be unique within a snapshot.
7. **Same-repository boundary**: Cross-repository relationships are prohibited (`source.repo_id == target.repo_id == snapshot.repo_id`).
8. **Import edge traceability**: Every `IMPORTS` edge must reference an existing `ImportObservation` via `metadata["observation_id"]`.
9. **Test edge evidence**: Every `TESTS` edge must have non-empty, deduplicated, deterministically sorted `metadata["evidence_records"]`, where each `TestEvidenceRecord` has `supporting_fact_ids` in canonical order (`[test_symbol_id, import_observation_id, target_symbol_id]` for `call_and_import`; `[test_symbol_id, import_observation_id, class_symbol_id, method_symbol_id]` for `receiver_method_call`; `[test_symbol_id, import_observation_id, target_module_id]` for `import_only`), and `edge.provenance.confidence` equals the maximum confidence across `evidence_records`.

---

## 10. Storage Architecture (Option C — SQLite + Pydantic JSON)

**Option C**: Pydantic v2 models are the canonical application schema; entity payloads are serialized as JSON; SQLite (`SQLAlchemy + aiosqlite`) provides transactional storage and indexed queries without vector databases.

### Proposed Table Structure (Not Yet Implemented)

```sql
-- 1. Snapshot metadata
CREATE TABLE repository_snapshots (
    id TEXT PRIMARY KEY,
    repo_id TEXT NOT NULL,
    commit_sha TEXT,
    content_fingerprint TEXT NOT NULL,
    schema_version TEXT NOT NULL,
    scanner_version TEXT NOT NULL,
    created_at DATETIME NOT NULL
);
CREATE INDEX ix_snapshots_repo_commit ON repository_snapshots(repo_id, commit_sha);

-- 2. File fingerprints for incremental diffing (covers 100% of discovered files)
CREATE TABLE file_fingerprints (
    snapshot_id TEXT NOT NULL REFERENCES repository_snapshots(id) ON DELETE CASCADE,
    file_path TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    content_status TEXT NOT NULL,   -- hashed | skipped_oversized | skipped_binary | unreadable
    file_sha256 TEXT,               -- 64-char hex when content_status = 'hashed'; NULL otherwise
    PRIMARY KEY (snapshot_id, file_path)
);

-- 3. Complete DiscoveredFile inventory (distinguished from file_fingerprints; retains all discovery metadata including skipped/binary/unreadable files)
CREATE TABLE discovered_files (
    snapshot_id TEXT NOT NULL REFERENCES repository_snapshots(id) ON DELETE CASCADE,
    file_path TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    extension TEXT NOT NULL,
    language TEXT,
    is_binary BOOLEAN NOT NULL,
    is_test_file BOOLEAN NOT NULL,
    skipped_reason TEXT,            -- NULL | binary | exceeds_max_size | unreadable
    PRIMARY KEY (snapshot_id, file_path)
);
CREATE INDEX ix_discovered_files_lang ON discovered_files(snapshot_id, language);

-- 4. Knowledge nodes (Pydantic JSON payload + indexed lookup columns)
-- Note (Option B): KnowledgeDocumentEntity is an OKF serialization index record (M2D) and is intentionally excluded from knowledge_nodes.
-- Note: ArchitectureComponent is deferred to M2D/M2F and is not populated in M2C.
-- Note: ImportObservation (FACT) records are persisted inside ModuleEntity.import_observations in payload_json.
CREATE TABLE knowledge_nodes (
    snapshot_id TEXT NOT NULL REFERENCES repository_snapshots(id) ON DELETE CASCADE,
    entity_id TEXT NOT NULL,
    entity_type TEXT NOT NULL,      -- Repository | Directory | Module | Symbol | Configuration | Dependency | Framework
    file_path TEXT,
    qualified_name TEXT,
    content_hash TEXT NOT NULL,     -- fact_hash for FACT entities; inference_hash for INFERENCE entities (Framework)
    payload_json TEXT NOT NULL,
    PRIMARY KEY (snapshot_id, entity_id)
);
CREATE INDEX ix_nodes_type_path ON knowledge_nodes(snapshot_id, entity_type, file_path);

-- 5. Knowledge edges
CREATE TABLE knowledge_edges (
    snapshot_id TEXT NOT NULL REFERENCES repository_snapshots(id) ON DELETE CASCADE,
    edge_id TEXT NOT NULL,
    relation_type TEXT NOT NULL,
    source_id TEXT NOT NULL,
    target_id TEXT NOT NULL,
    origin TEXT NOT NULL,           -- FACT | INFERENCE
    payload_json TEXT NOT NULL,
    PRIMARY KEY (snapshot_id, edge_id)
);
CREATE INDEX ix_edges_source ON knowledge_edges(snapshot_id, source_id, relation_type);
CREATE INDEX ix_edges_target ON knowledge_edges(snapshot_id, target_id, relation_type);

-- 6. Import resolutions (per-binding; persists every ImportResolution including stdlib, unresolved, ambiguous, internal, external)
CREATE TABLE import_resolutions (
    snapshot_id TEXT NOT NULL REFERENCES repository_snapshots(id) ON DELETE CASCADE,
    resolution_id TEXT NOT NULL,
    observation_id TEXT NOT NULL,
    binding_ordinal INTEGER NOT NULL,
    imported_name TEXT NOT NULL,
    local_name TEXT NOT NULL,
    local_alias TEXT,
    source_module_id TEXT NOT NULL,
    target_kind TEXT NOT NULL,      -- internal_module | stdlib | external_dependency | ambiguous | unresolved
    target_id TEXT,                 -- NULL for stdlib, ambiguous, unresolved
    resolved_symbol_id TEXT,        -- SymbolEntity.id when target_kind = 'internal_module' and binding resolves to a symbol
    payload_json TEXT NOT NULL,     -- Full serialized ImportResolution + InferenceProvenance
    PRIMARY KEY (snapshot_id, observation_id, binding_ordinal),
    UNIQUE (snapshot_id, resolution_id)
);
CREATE INDEX ix_import_resolutions_kind ON import_resolutions(snapshot_id, target_kind);
CREATE INDEX ix_import_resolutions_module ON import_resolutions(snapshot_id, source_module_id);

-- 7. Separate GENERATED annotations (never overwrites FACT/INFERENCE)
CREATE TABLE generated_annotations (
    entity_id TEXT NOT NULL,
    content_hash TEXT NOT NULL,     -- Matches knowledge_nodes.content_hash (fact_hash or inference_hash)
    summary TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    generated_at DATETIME NOT NULL,
    PRIMARY KEY (entity_id, content_hash)
);
```

---

## 11. OKF Document Granularity & Mapping

OKF uses a **curated, multi-entity-per-document** mapping rather than 1:1 per symbol (avoiding thousands of tiny files):

| OKF Document Path | Entities Included | Link & Collision Strategy |
|---|---|---|
| `repository.md` | `RepositoryEntity` + `FrameworkEntity` + `ConfigurationEntity` summary | Links to `architecture/*.md` and `modules/*.md` |
| `architecture/<slug>__<hash6>.md` | `ArchitectureComponentEntity` + member module index | Relative links to `../modules/<file>.md` |
| `modules/<slug>__<hash6>.md` | `ModuleEntity` + all owned `SymbolEntity` definitions as `###` sections + `ImportObservation`s + derived unresolved/ambiguous `ImportResolution` view | Symbols addressed via Markdown anchors (`#Calculator`, `#Calculator.add`) |
| `dependencies/<ecosystem>__<pkg>__<hash6>.md` | `DependencyEntity` + declaring configs + importing modules | Links back to `../modules/...` |
| `tests/<slug>__<hash6>.md` | Test `ModuleEntity` + `SymbolEntity(roles=["test_case"])` + `TESTS` edges | Relative links to target module/symbol anchors |

- **Collision-safe paths**: Every generated filename appends `__<sha256_6(canonical_id)>` so `app/utils.py` and `app_utils.py` never collide.
- **Validation**: Verify YAML frontmatter against Pydantic schema, verify every relative Markdown link + `#anchor` resolves to an existing document/heading, and verify no `GENERATED` text mutates frontmatter `FACT`s.

---

## 12. Known Limitations & Unresolved Decisions

1. **Dynamic Python constructs**: `importlib.import_module()`, star imports (`from x import *`), and runtime monkeypatching cannot be resolved statically.
2. **Test-to-Symbol precision**: Static AST call matching can miss indirect calls via fixtures or dependency injection.
3. **Shallow clones (`depth=1`)**: Rename detection relies on `file_fingerprints` content hashes when Git commit history is absent.
4. **Package-to-import ambiguity**: Heuristic mapping cannot disambiguate shared namespace roots when multiple distributions are declared without environment inspection.

---

## 13. Suggested Implementation Milestones

- **Milestone 2B**: Implement `app/knowledge/schema.py` (Pydantic entities, `ImportObservation`, `ImportResolution`, `Provenance`) and `KnowledgeGraphBuilder` (`RepositoryEntity`, `DirectoryEntity`, `ModuleEntity` for `.py`, `SymbolEntity`, `ConfigurationEntity`, `DependencyEntity`, `FrameworkEntity`, `DiscoveredFile` inventory, `ImportObservation`, `ImportResolution`, and edges `CONTAINS`, `DEFINES`, `IMPORTS`, `DECLARES`, `USES_FRAMEWORK`, `TESTS`; `ArchitectureComponentEntity` and `BELONGS_TO` deferred).
- **Milestone 2C**: Add SQLite persistence (`repository_snapshots`, `file_fingerprints`, `discovered_files`, `knowledge_nodes`, `knowledge_edges`, `import_resolutions`, `generated_annotations`).
- **Milestone 2D**: Implement deterministic OKF Markdown + YAML frontmatter serializer (`okf_manifest.json` / `KnowledgeDocumentEntity`) and link/anchor validator; optionally introduce `ArchitectureComponentEntity` grouping.
- **Milestone 2E**: Implement incremental snapshot diffing, affected-closure updates, and `GeneratedAnnotation` invalidation.
- **Milestone 2F**: Integrate into `repository_analysis_node` and `planning_node` + add read-only OKF query tools.
