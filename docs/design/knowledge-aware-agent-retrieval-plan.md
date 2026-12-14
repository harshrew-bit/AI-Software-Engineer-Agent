# M2F.4 — Knowledge-Aware Agent Tools and Retrieval Design

> **Status**: Proposed Architecture Assessment & Implementation Plan (`HEAD` `fd1e4ab`, read-only planning phase).
> No application source files, tests, dependencies, or configurations have been modified.

---

## 1. Current Architecture Assessment

M2F.1–M2F.3 established end-to-end repository knowledge construction, SQLite persistence, OKF export, service lifecycle management, and LangGraph planning-context injection:

1. **Knowledge Schema & Storage (`M2A`–`M2F.2`)**:
   - [`app/knowledge/schema.py`](file:///Users/harshkumar/Desktop/AI-Software-Engineer-Agent/app/knowledge/schema.py) defines validated Pydantic v2 graph models (`RepositorySnapshot`, `RepositoryEntity`, `DirectoryEntity`, `ConfigurationEntity`, `DependencyEntity`, `FrameworkEntity`, `ModuleEntity`, `SymbolEntity`, `ImportObservation`, `ImportResolution`, `KnowledgeEdge`, `TestEvidenceRecord`, `FileFingerprint`).
   - [`app/knowledge/db_schema.py`](file:///Users/harshkumar/Desktop/AI-Software-Engineer-Agent/app/knowledge/db_schema.py) defines SQLite Core tables (`repository_snapshots`, `discovered_files`, `file_fingerprints`, `knowledge_nodes`, `knowledge_edges`, `import_resolutions`, `generated_annotations`) with composite snapshot-scoped primary keys and covering indexes (`ix_nodes_type_path`, `ix_nodes_type_qname`, `uq_knowledge_nodes_type_ordinal`, `ix_edges_source`, `ix_edges_target`, `ix_import_resolutions_kind`, `ix_import_resolutions_module`).
   - [`SQLiteKnowledgeStore`](file:///Users/harshkumar/Desktop/AI-Software-Engineer-Agent/app/knowledge/sqlite_store.py#L606-L2454) already provides 11 indexed, snapshot-scoped, row-validated read methods:
     - `get_snapshot_summary(snapshot_id)` ([`L1445`](file:///Users/harshkumar/Desktop/AI-Software-Engineer-Agent/app/knowledge/sqlite_store.py#L1445))
     - `get_repository_entity(snapshot_id)` ([`L1461`](file:///Users/harshkumar/Desktop/AI-Software-Engineer-Agent/app/knowledge/sqlite_store.py#L1461))
     - `count_discovered_files(snapshot_id)` ([`L1494`](file:///Users/harshkumar/Desktop/AI-Software-Engineer-Agent/app/knowledge/sqlite_store.py#L1494))
     - `get_module_by_path(snapshot_id, file_path)` ([`L1510`](file:///Users/harshkumar/Desktop/AI-Software-Engineer-Agent/app/knowledge/sqlite_store.py#L1510))
     - `list_modules(snapshot_id, *, test_only=None, limit=200, offset=0)` ([`L1553`](file:///Users/harshkumar/Desktop/AI-Software-Engineer-Agent/app/knowledge/sqlite_store.py#L1553))
     - `find_symbols(snapshot_id, *, file_path=None, qualified_name=None, qualified_name_prefix=None, limit=200, offset=0)` ([`L1599`](file:///Users/harshkumar/Desktop/AI-Software-Engineer-Agent/app/knowledge/sqlite_store.py#L1599))
     - `get_module_direct_imports(snapshot_id, file_path, *, include_external=True, limit=200)` ([`L1700`](file:///Users/harshkumar/Desktop/AI-Software-Engineer-Agent/app/knowledge/sqlite_store.py#L1700))
     - `get_module_reverse_importers(snapshot_id, file_path, *, limit=200)` ([`L1831`](file:///Users/harshkumar/Desktop/AI-Software-Engineer-Agent/app/knowledge/sqlite_store.py#L1831))
     - `get_related_tests_for_file(snapshot_id, file_path, *, limit=200)` ([`L1944`](file:///Users/harshkumar/Desktop/AI-Software-Engineer-Agent/app/knowledge/sqlite_store.py#L1944))
     - `get_frameworks_and_dependencies(snapshot_id)` ([`L2142`](file:///Users/harshkumar/Desktop/AI-Software-Engineer-Agent/app/knowledge/sqlite_store.py#L2142))
     - `get_import_resolutions(snapshot_id, *, target_kinds=None, source_file_path=None, limit=200)` ([`L2183`](file:///Users/harshkumar/Desktop/AI-Software-Engineer-Agent/app/knowledge/sqlite_store.py#L2183))
   - [`OKFSerializer`](file:///Users/harshkumar/Desktop/AI-Software-Engineer-Agent/app/knowledge/okf_serializer.py) exports validated Markdown + YAML artifacts (`okf_manifest.json`, `repository.md`, `modules/*.md`, `tests/*.md`, `dependencies/*.md`, `configurations/*.md`) into task-scoped directories under `knowledge_okf_root` (outside `workspaces_root`).

2. **KnowledgeService & Runtime Lifecycle (`M2F.2` / `M2F.3`)**:
   - [`KnowledgeService`](file:///Users/harshkumar/Desktop/AI-Software-Engineer-Agent/app/knowledge/service.py#L983-L2504) manages lazy `SQLiteKnowledgeStore` initialization (`_ensure_store_initialized`), worker-thread offloading (`_run_in_tracked_thread`), active-operation tracking (`_track_active_op`), graceful draining shutdown (`close`), snapshot freshness & graph digest validation (`verify_snapshot_freshness`), full analysis (`analyze_repository`), and static summaries (`build_repo_summary`, `build_architectural_context`).
   - [`TaskManagerService`](file:///Users/harshkumar/Desktop/AI-Software-Engineer-Agent/app/services/task_service.py) owns a single-event-loop `KnowledgeService` runtime bound to FastAPI `lifespan`, passes it into [`build_agent_graph`](file:///Users/harshkumar/Desktop/AI-Software-Engineer-Agent/app/graph/builder.py#L27-L44) with `allow_ephemeral_knowledge=False`, persists minimal `{"knowledge_snapshot_id": ...}` checkpoints for `PAUSED_FOR_APPROVAL`, and re-verifies freshness on resumption.

3. **Existing Tooling & LangGraph Execution (`app/tools/`, `app/graph/`, `app/llm/`)**:
   - Tools use a custom provider-agnostic abstraction: [`BaseTool`](file:///Users/harshkumar/Desktop/AI-Software-Engineer-Agent/app/tools/base.py#L46-L140), [`ToolExecutionContext`](file:///Users/harshkumar/Desktop/AI-Software-Engineer-Agent/app/tools/base.py#L21-L30), [`ToolResult`](file:///Users/harshkumar/Desktop/AI-Software-Engineer-Agent/app/tools/base.py#L32-L44), and [`ToolRegistry`](file:///Users/harshkumar/Desktop/AI-Software-Engineer-Agent/app/tools/registry.py#L23-L148).
   - `BaseTool.to_tool_definition()` resolves Pydantic JSON Schema `$defs`/`$ref` references for Gemini's function-calling API (`GeminiLLMClient._format_tools_for_gemini`).
   - `ToolRegistry.dispatch()` validates Pydantic inputs, enforces human-approval gating (`is_dangerous`), measures timing, and records `ToolCallModel` audit rows when `context.repository` is present.
   - Inside [`app/graph/nodes.py`](file:///Users/harshkumar/Desktop/AI-Software-Engineer-Agent/app/graph/nodes.py):
     - `repository_analysis_node` (`L175`) populates `GraphState["architectural_context"]`, `knowledge_snapshot_id`, `knowledge_content_fingerprint`, `knowledge_okf_dir`, and `knowledge_metadata`.
     - `planning_node` (`L293`) injects bounded `architectural_context` (`knowledge_context_max_chars`) into a single structured `generate_structured(..., PlanGenerationOutput)` call.
     - `coding_node` (`L372`) runs the **only** multi-turn agentic tool loop (`max_tool_rounds = 10` via `context.llm_client.generate(..., tools=tool_defs)`), passing `context.tool_registry.get_tool_definitions()`.
     - `debugging_node` (`L600`) and `review_node` (`L661`) run single-turn `generate_structured` calls (`DebugAnalysisOutput` and `ReviewSummaryOutput`) without tool access or repository knowledge beyond `test_results` / `modified_files` / `git_diff`.

---

## 2. Identified Gaps

1. **No public query/retrieval API on `KnowledgeService`**:
   - `SQLiteKnowledgeStore` has rich indexed queries, but `KnowledgeService` does not expose any fine-grained read methods wrapped with `_track_active_op()`, `_closing` checks, lazy `_ensure_store_initialized()`, and snapshot/freshness validation. Direct access to `KnowledgeService._store` from tools would bypass lifecycle safety and risk `AsyncEngine` disposal races during shutdown.
2. **`ToolExecutionContext` lacks task knowledge context**:
   - [`ToolExecutionContext`](file:///Users/harshkumar/Desktop/AI-Software-Engineer-Agent/app/tools/base.py#L22-L30) carries `task_id`, `workspace_path`, `git_manager`, `sandbox`, `settings`, and `repository`, but has no `knowledge_service` or `knowledge_snapshot_id`.
3. **No structured retrieval tools in `ToolRegistry`**:
   - The coding agent currently relies purely on raw text/filesystem tools (`list_files`, `read_file`, `search_code`, `inspect_directory`) in [`app/tools/repo_tools.py`](file:///Users/harshkumar/Desktop/AI-Software-Engineer-Agent/app/tools/repo_tools.py) and never queries module symbols, reverse importers, resolved/unresolved imports, or `TESTS` edge evidence even though those relationships are already persisted in SQLite.
4. **No role-filtered tool subsets in `ToolRegistry`**:
   - `ToolRegistry.get_tool_definitions()` returns all registered tools unconditionally (read-only + edit + execution + git + GitHub). Filtering by category/read-only capability does not exist yet.
5. **No post-edit freshness & mid-coding staleness policy**:
   - `repository_analysis_node` produces snapshot `S0` *before* `coding_node` starts. As soon as `coding_node` modifies or creates files (or if files change externally), `S0` no longer matches the live workspace. Existing `verify_snapshot_freshness()` calls `load_snapshot(validate=True)` (loading and hashing the entire graph digest), which is too expensive to run on every tool call and lacks a defined coding-loop stale policy.
6. **`debugging_node` and `review_node` receive zero structured knowledge**:
   - `debugging_node` sees only `test_results[-1]`, `modified_files`, and `user_instruction`—not reverse importers or `TESTS` edges of modified files. `review_node` sees only `modified_files` and `git_diff`—not impacted importers or associated test targets.

---

## 3. Proposed Architecture & Data Flow

### Design Choice: Native `BaseTool` + `KnowledgeService` Query Facade over SQLite

- **Use the project's existing `BaseTool` / `ToolRegistry` abstraction** instead of introducing `@langchain_core.tools` or `langgraph.prebuilt.ToolNode`. This preserves `BaseLLMClient` (`GeminiLLMClient` Interactions API + `MockLLMClient`), `$defs`/`$ref` schema resolution, safety gates, and SQLAlchemy `ToolCallModel` auditing with zero new dependencies.
- **Query SQLite via `KnowledgeService`, not OKF files**: SQLite (`SQLiteKnowledgeStore`) already indexes paths, qualified names (`_unicode_prefix_upper_bound`), import edges, `TESTS` joins, and `ImportResolution` rows. OKF remains documentation/export only.

```
TaskManagerService._execute_workflow()
  ├── builds WorkflowContext(knowledge_service=ks, allow_ephemeral_knowledge=False)
  ├── repository_analysis_node -> ks.analyze_repository() -> builds/verifies snapshot S0
  │      -> writes GraphState["knowledge_snapshot_id", "knowledge_content_fingerprint", ...]
  │
  ├── planning_node (unchanged: bounded architectural_context -> PlanGenerationOutput)
  │
  ├── coding_node (binds knowledge_service, knowledge_snapshot_id, & run budget into ToolExecutionContext)
  │      ├── ToolRegistry.dispatch("inspect_module_knowledge" | "find_symbols" |
  │      │                         "find_related_tests" | "get_repo_architecture")
  │      ├── KnowledgeTool._run() -> ks.<public_query_method>(...)
  │      │      ├── owns single outermost async with ks._track_active_op():
  │      │      │      ├── _verify_or_refresh_snapshot_unlocked() (no nested _track_active_op;
  │      │      │      │      calls _analyze_repository_unlocked() if bounded refresh permitted)
  │      │      │      └── _execute_read_query_unlocked() (indexed SQLite read w/ query timeout)
  │      │      └── formats compact, deterministic, size-capped output -> ToolResult
  │      └── records ToolCallModel audit row + updates run-cumulative budget in GraphState
  │
  ├── testing_node
  ├── debugging_node -> ks.build_targeted_retrieval_context() (separate enrichment budget) -> DebugAnalysisOutput
  └── review_node    -> ks.build_targeted_retrieval_context() (separate enrichment budget) -> ReviewSummaryOutput
```

---

## 4. Proposed Tool Interfaces & Schemas

Expose **4 narrow, read-only tools** (avoiding a sprawling 1:1 wrapper around every DB method). Add `KNOWLEDGE = "knowledge"` to [`ToolCategory`](file:///Users/harshkumar/Desktop/AI-Software-Engineer-Agent/app/models/enums.py#L30-L36), set `is_dangerous = False` on all 4 tools, and keep all Pydantic input schemas flat (no nested submodels, safe for Gemini JSON Schema).

> **Critical Isolation Rule**: Neither `snapshot_id`, `repo_id`, `workspace_path`, nor database paths appear in any tool's `args_schema`. Tools obtain `snapshot_id` and `knowledge_service` strictly from server-populated `ToolExecutionContext`.

### Tool 1: `get_repo_architecture`
- **Purpose**: Retrieve high-level repository overview, paginated module inventory, detected frameworks/dependencies/configurations, or repository-wide unresolved/ambiguous imports.
- **Backing `SQLiteKnowledgeStore` queries**: `get_snapshot_summary`, `get_repository_entity`, `count_discovered_files`, `list_modules(test_only=...)`, `get_frameworks_and_dependencies`, `get_import_resolutions(target_kinds=["unresolved", "ambiguous"])`.
- **Input schema (`GetRepoArchitectureInput`)**:
  ```python
  class GetRepoArchitectureInput(BaseModel):
      section: Literal["summary", "modules", "dependencies", "unresolved_imports"] = Field(
          default="summary",
          description="Which slice of repository knowledge to inspect.",
      )
      test_only: Optional[bool] = Field(
          default=None,
          description="When section='modules', optionally filter to only test modules (True) or production modules (False).",
      )
      limit: int = Field(default=30, ge=1, le=50, description="Maximum items to return.")
      offset: int = Field(default=0, ge=0, description="Pagination offset.")
  ```
- **Output content**: Structured concise text + normalized counts/pagination metadata in `ToolResult.metadata` (`snapshot_id`, `freshness`, `section`, `returned`, `limit`, `offset`, `truncated`).

### Tool 2: `inspect_module_knowledge`
- **Purpose**: Inspect a single Python module's metadata, defined symbols, outgoing direct imports (internal modules & external dependencies), unresolved/ambiguous imports in that file, and reverse importers (who imports this module).
- **Backing `SQLiteKnowledgeStore` queries**: `get_module_by_path`, `find_symbols(file_path=...)`, `get_module_direct_imports(include_external=...)`, `get_import_resolutions(source_file_path=..., target_kinds=["unresolved", "ambiguous"])`, `get_module_reverse_importers`.
- **Input schema (`InspectModuleKnowledgeInput`)**:
  ```python
  class InspectModuleKnowledgeInput(BaseModel):
      file_path: str = Field(..., min_length=1, description="Workspace-relative POSIX file path of the module.")
      include_symbols: bool = Field(default=True, description="Include symbols defined in the module.")
      include_imports: bool = Field(default=True, description="Include outgoing direct and unresolved imports.")
      include_reverse_importers: bool = Field(default=True, description="Include modules that import this file.")
      include_external_imports: bool = Field(default=True, description="Include external dependency imports.")
      limit: int = Field(default=25, ge=1, le=50, description="Maximum entries per subsection.")
  ```
- **Output content**: Module metadata (`module_name`, `line_count`, `is_test_file`, `parse_error`, truncated `docstring`), sorted/ordinal symbol signatures (`kind qualified_name(params) @Lstart-end`), outgoing internal paths & external packages, unresolved/ambiguous import reasons (`unresolved_reason`, `imported_name`, `candidate_target_ids`), and unique reverse importer paths.
- **Missing module behavior**: Returns `ToolResult(success=False, error="Module '<path>' not found in tracked Python modules for snapshot '<id>'. Use list_files/read_file for non-Python or newly created files.")` (no exception crash).

### Tool 3: `find_symbols`
- **Purpose**: Locate classes, functions, methods, or test fixtures across the repository by exact qualified name, qualified-name prefix, or file path via SQLite's indexed `ix_nodes_type_qname` / `ix_nodes_type_path` scans.
- **Backing `SQLiteKnowledgeStore` queries**: `find_symbols(file_path=..., qualified_name=..., qualified_name_prefix=..., limit=..., offset=...)`. Note: uses `SymbolEntity.provenance.source_file` (always populated on `SymbolEntity`) for file paths without N+1 module lookups.
- **Input schema (`FindSymbolsInput`)**:
  ```python
  class FindSymbolsInput(BaseModel):
      qualified_name: Optional[str] = Field(
          default=None,
          description="Exact symbol qualified name (mutually exclusive with qualified_name_prefix).",
      )
      qualified_name_prefix: Optional[str] = Field(
          default=None,
          description="Qualified-name prefix, e.g. 'app.services.' (mutually exclusive with qualified_name).",
      )
      file_path: Optional[str] = Field(
          default=None,
          description="Optional workspace-relative file path filter.",
      )
      limit: int = Field(default=25, ge=1, le=50, description="Maximum symbols to return.")
      offset: int = Field(default=0, ge=0, description="Pagination offset.")
  ```
- **Validation**: Requires at least one filter (`qualified_name`, `qualified_name_prefix`, or `file_path`) and rejects supplying both `qualified_name` and `qualified_name_prefix` simultaneously (returning a clear `ToolResult(success=False, ...)`).

### Tool 4: `find_related_tests`
- **Purpose**: Identify test modules, test functions/methods, confidence levels, and deterministic `TestEvidenceRecord` rationales (`call_and_import`, `receiver_method_call`, `import_only`) associated with a target source file.
- **Backing `SQLiteKnowledgeStore` queries**: `get_related_tests_for_file(file_path=..., limit=...)`.
- **Input schema (`FindRelatedTestsInput`)**:
  ```python
  class FindRelatedTestsInput(BaseModel):
      file_path: str = Field(..., min_length=1, description="Workspace-relative POSIX file path to find related tests for.")
      min_confidence: Literal["all", "high", "medium"] = Field(
          default="all",
          description="Minimum confidence threshold ('high', 'medium' includes high+medium, or 'all').",
      )
      limit: int = Field(default=25, ge=1, le=50, description="Maximum test matches to return.")
  ```
- **Output content**: Grouped/ordered test matches showing `test_file_path`, `test_symbol.qualified_name` (`@Lstart`), target entity/symbol (`target_qualified_name` or module), `confidence`, and compact evidence (`evidence_type`, `rule`). Note: post-filtering `min_confidence` on deterministic `TESTS` results is acceptable when explicitly applied before final capping, or kept bounded cleanly via the store query limit (`<= 50`) while noting applied filter in `metadata`.

---

## 5. Workflow-Node Integration Strategy

1. **`repository_analysis_node`** ([app/graph/nodes.py](file:///Users/harshkumar/Desktop/AI-Software-Engineer-Agent/app/graph/nodes.py#L175)):
   - **No breaking change**: Continues computing `snapshot_id`, `knowledge_content_fingerprint`, `architectural_context`, and `knowledge_metadata`.
2. **`planning_node`** ([app/graph/nodes.py](file:///Users/harshkumar/Desktop/AI-Software-Engineer-Agent/app/graph/nodes.py#L293)):
   - **Keep single-turn structured output (`PlanGenerationOutput`)**: Already receives bounded `architectural_context` (`knowledge_context_max_chars`) from M2F.3. No interactive tool loop needed in M2F.4, preserving planner latency and determinism. (Read-only `ToolRegistry` filtering lays the groundwork if a future multi-turn planner is ever added.)
3. **`coding_node`** ([app/graph/nodes.py](file:///Users/harshkumar/Desktop/AI-Software-Engineer-Agent/app/graph/nodes.py#L372)):
   - **Primary interactive consumer**: Read run-cumulative `knowledge_coding_refreshes_used` from `GraphState` (default `0`) and bind `knowledge_service`, `knowledge_snapshot_id`, and a per-node coordination holder (`_CodingKnowledgeState` tracking `snapshot_id`, `workspace_hint` `"clean" | "mutated" | "uncertain"`, run-cumulative `coding_refreshes_used`, `max_coding_refreshes`, and `refresh_blocked`) into `ToolExecutionContext`.
   - Pass registered tools (now including the 4 knowledge tools whenever `context.knowledge_service is not None` and `context.settings.knowledge_enabled` is `True`; **omit** knowledge tools from `tools` sent to the LLM when `knowledge_enabled=False` or `knowledge_snapshot_id is None` so the model does not waste rounds calling disabled tools!).
   - Update [`CODER_SYSTEM_PROMPT`](file:///Users/harshkumar/Desktop/AI-Software-Engineer-Agent/app/agents/prompts.py#L14-L23) concisely: instruct the coder to use knowledge tools for symbol lookup, blast-radius (`reverse_importers`), and test discovery (`find_related_tests`) before editing, to pair with `read_file` for exact line contents, and to fall back cleanly to `read_file`/`search_code`/`list_files` if knowledge tools report staleness or budget exhaustion.
   - Persist updated `knowledge_snapshot_id`, `knowledge_content_fingerprint`, `knowledge_coding_refreshes_used`, and `knowledge_metadata` back into returned `GraphState`.
4. **`debugging_node` & `review_node`** ([app/graph/nodes.py](file:///Users/harshkumar/Desktop/AI-Software-Engineer-Agent/app/graph/nodes.py#L600-L707)):
   - **Minimal non-breaking deterministic enrichment (no `BaseLLMClient.generate_structured` redesign)**:
     - Explicit return contract on `KnowledgeService.build_targeted_retrieval_context(...)` -> `TargetedRetrievalResult`:
       ```python
       @dataclass(frozen=True)
       class TargetedRetrievalResult:
           context: str
           snapshot_id: Optional[str]
           content_fingerprint: Optional[str] = None
           refreshes_consumed: int = 0
           freshness: Literal["verified_live", "refreshed", "stale_exhausted", "unavailable"] = "verified_live"
           error: Optional[str] = None
       ```
     - Read run-cumulative `used = state.get("knowledge_enrichment_refreshes_used", 0)` (never reset on node entry) and `max_budget = getattr(context.settings, "knowledge_max_enrichment_refreshes", 2)`. Compute `allow_refresh = bool(getattr(context.settings, "knowledge_refresh_on_stale", True)) and used < max_budget`.
     - If `context.knowledge_service is not None`, `context.settings.knowledge_enabled` is `True`, and `state.get("knowledge_snapshot_id")` is present, call `result = await context.knowledge_service.build_targeted_retrieval_context(workspace_path, state["knowledge_snapshot_id"], state.get("modified_files", [])[:5], max_chars=2000, task_id=task_id, refresh_on_stale=allow_refresh)`.
     - **`refreshes_consumed` accounting**:
       - `refreshes_consumed = 1` whenever `_analyze_repository_unlocked()` actually begins a repository rebuild during this call, **regardless of whether that rebuild succeeds or fails** (including builder error, `GraphValidationError`, `SnapshotConsistencyError`, `OSError`, or `fallback_used=True` / `snapshot_id is None`).
       - `refreshes_consumed = 0` whenever no rebuild is attempted—specifically for a missing snapshot, workspace identity mismatch, disabled refresh, exhausted budget (`"stale_exhausted"`), ordinary `_compute_live_workspace_identity()` freshness check, cache hit, or ordinary SQLite read.
     - **Failure return & budget-preservation contract**: `build_targeted_retrieval_context()` handles non-`CancelledError` refresh/SQLite/timeout failures internally and returns `TargetedRetrievalResult(context="", snapshot_id=..., content_fingerprint=..., refreshes_consumed=1 if rebuild_attempted else 0, freshness="unavailable", error=...)` instead of raising out of the call, ensuring failed rebuild attempts never bypass the run-cumulative `knowledge_enrichment_refreshes_used` counter (`used + result.refreshes_consumed`).
     - **State propagation**: Both `debugging_node` and `review_node` update `"knowledge_enrichment_refreshes_used": used + result.refreshes_consumed` in returned `GraphState` (and update `"knowledge_snapshot_id": result.snapshot_id` / `"knowledge_content_fingerprint": result.content_fingerprint` when `result.refreshes_consumed > 0` and `result.snapshot_id` is non-`None`), preserving the cumulative counter across retry cycles and between debugging and review.
     - Append `KNOWLEDGE IMPACT CONTEXT:\n{result.context}` only when `result.context.strip()` is non-empty; both nodes degrade cleanly (`""` with warning log, still persisting `used + result.refreshes_consumed`) on stale exhaustion, refresh failure, or SQLite/timeout errors, while external `asyncio.CancelledError` propagates uncaught.
5. **Approval Resumption (`resolve_approval` in [`app/services/task_service.py`](file:///Users/harshkumar/Desktop/AI-Software-Engineer-Agent/app/services/task_service.py))**:
   - Minimal approval checkpoint `{"knowledge_snapshot_id": ...}` remains unchanged: `resolve_approval()` passes `knowledge_snapshot_id` into `initial_graph_state` for a fresh resumed run from `START` (`repository_analysis_node` runs unconditionally with fresh run counters `knowledge_coding_refreshes_used = 0` and `knowledge_enrichment_refreshes_used = 0`).

---

## 6. Freshness, Integrity, Operation Ownership & Bounded Refresh Policy

### Single-Boundary `_track_active_op()` Ownership (No Nested Tracking)
Inspecting [`KnowledgeService`](file:///Users/harshkumar/Desktop/AI-Software-Engineer-Agent/app/knowledge/service.py#L1044-L2504) confirms that every existing public async method (`initialize`, `purge_task_okf`, `verify_snapshot_freshness`, `build_repo_summary`, `build_architectural_context`, `analyze_repository`) enters `async with self._track_active_op():` **once at the public API boundary** and delegates exclusively to unlocked internal helpers (`_verify_snapshot_freshness_unlocked`, `_build_repo_summary_impl`, `_build_architectural_context_impl`). Calling a second public method (such as `analyze_repository()`) from inside an already-tracked operation would violate this rule and fail mid-call with `RuntimeError("KnowledgeService is closing or closed")` if `close()` sets `_closing=True` between outer entry and inner re-entry.

**Required Internal Decomposition**:
1. Refactor existing `analyze_repository(...)` ([`L2161`](file:///Users/harshkumar/Desktop/AI-Software-Engineer-Agent/app/knowledge/service.py#L2161)) into a thin `async with self._track_active_op():` wrapper over a new **`_analyze_repository_unlocked(...)`** helper containing the existing body.
2. Each new public retrieval / enrichment entrypoint (`query_repo_architecture`, `inspect_module_knowledge`, `query_symbols`, `query_related_tests`, `build_targeted_retrieval_context`) owns **the sole `async with self._track_active_op():` block** covering the entire lifecycle of one retrieval request:
   - Step 1 (`_verify_or_refresh_snapshot_unlocked`): verifies live workspace identity and persisted graph integrity via `_verify_retrieval_snapshot_unlocked(...)`; if stale and refresh is permitted, calls `await self._analyze_repository_unlocked(...)` directly (**no nested `_track_active_op()`**).
   - Step 2 (`_execute_read_query_unlocked`): executes the indexed `SQLiteKnowledgeStore` read query against the verified/refreshed `snapshot_id`.
3. `_active_ops` stays continuously `>= 1` across verification, optional refresh, and final SQLite retrieval, so `KnowledgeService.close()` cannot dispose `SQLiteKnowledgeStore`'s `AsyncEngine` mid-chain and already-accepted retrieval calls finish deterministically even if shutdown begins mid-operation.

### Separating Workspace Identity, Content Freshness, and Three Tiers of Graph Integrity
Inspecting [`SnapshotSummary`](file:///Users/harshkumar/Desktop/AI-Software-Engineer-Agent/app/knowledge/sqlite_store.py#L111-L124), [`_summary_from_row()`](file:///Users/harshkumar/Desktop/AI-Software-Engineer-Agent/app/knowledge/sqlite_store.py#L572-L590), [`load_snapshot()`](file:///Users/harshkumar/Desktop/AI-Software-Engineer-Agent/app/knowledge/sqlite_store.py#L1351-L1443), and [`_compute_live_workspace_identity()`](file:///Users/harshkumar/Desktop/AI-Software-Engineer-Agent/app/knowledge/service.py#L861-L911) establishes three strictly separate verification dimensions and three distinct graph integrity levels:

1. **Workspace / Repository Identity (`repo_id`)**:
   - `SnapshotSummary.repo_id` vs. `_LiveWorkspaceIdentity.repo_id` (`make_repository_id(resolved_root, git_metadata.remote_url)`), optionally cross-checked against `RepositoryEntity.root_path` (`get_repository_entity(snapshot_id)`).
2. **Workspace Content & Git Freshness (`content_fingerprint`, `commit_sha`, `id`, versions)**:
   - `SnapshotSummary.content_fingerprint` tracks live workspace file hashes (`compute_content_fingerprint`); `_LiveWorkspaceIdentity` computes live `content_fingerprint`, `git_metadata.commit_sha`, `builder.schema_version`, `builder.scanner_version`, and `snapshot_id` (`make_snapshot_id(...)`).
   - **`content_fingerprint` is NEVER compared against `graph_sha256`.**
3. **Graph Integrity Levels (Explicitly Distinguished — Do Not Overclaim)**:
   - **Level A — Digest Presence (`SnapshotSummary`)**: `get_snapshot_summary()` + `_validate_graph_digest_columns(..., allow_none=True)` proves `graph_digest_version` and `graph_sha256` are syntactically present and paired, rejecting legacy snapshots (`None`). It does **not** verify child rows.
   - **Level B — Returned-Row Validation (`_deserialize_node_row` / `_deserialize_edge_row`)**: Every `SQLiteKnowledgeStore` read query validates the JSON schema and indexed-column invariants (`entity_id`, `entity_type`, `file_path`, `qualified_name`, `edge_id`, `relation_type`, `source_id`, `target_id`) of **the rows returned by that query**. Targeted queries **cannot** detect corruption or deletions in *unreturned* rows/tables of the same snapshot.
   - **Level C — Full Persisted Graph Verification (`load_snapshot(..., validate=True, require_graph_digest=True)`)**: Reconstructs all snapshot rows, validates ordinals and `validate_repository_snapshot()`, recomputes canonical `graph_sha256`, and compares it to `repository_snapshots.graph_sha256`. This detects corruption anywhere in the snapshot, including untouched rows.

**Exact Retrieval Verification Mechanism & Frequency**:
- Maintain `_verified_snapshot_digests: Set[Tuple[str, str, str]]` (`(snapshot_id, graph_digest_version, graph_sha256)`) on `KnowledgeService`, populated whenever `_analyze_repository_unlocked()` saves or reuses a verified snapshot and invalidated immediately if any integrity error is detected.
- Configurable setting: `knowledge_verify_full_graph_on_every_query: bool = False` (default `"once_per_snapshot"` cache mode; setting `True` enforces `"every_query"` full verification).
- On every retrieval call:
  1. Verify `SnapshotSummary` exists and has valid paired `graph_digest_version` + `graph_sha256`.
  2. Run full `store.load_snapshot(snapshot_id, validate=True, require_graph_digest=True)` whenever `(snapshot_id, digest_version, graph_sha256) not in _verified_snapshot_digests` (e.g., first query after process restart or uncached snapshot) **or** when `knowledge_verify_full_graph_on_every_query=True`.
     - *Honest Guarantee Boundary*: Under default `False` (`once_per_snapshot`), full-graph integrity across *all* rows is verified once per snapshot per `KnowledgeService` instance, and returned rows are validated on every query; out-of-band tampering of *unqueried* rows between calls in the same process is caught only if touched by a later query or when `knowledge_verify_full_graph_on_every_query=True` is enabled (explicit $O(\text{graph})$ latency trade-off).
  3. Any `SnapshotPersistenceError` or `GraphValidationError` (from Level A, B, or C) immediately evicts `snapshot_id` from `_verified_snapshot_digests`, **fails closed** (`ToolResult(success=False, reason="integrity_verification_failed", error=...)`), returns zero partial rows, and never triggers silent auto-refresh.

### Exact Failure & Verification Matrix (Never Silently Return Stale or Corrupt Data)

| Condition & Exact Signal | Verification Step | Tool / Node Outcome |
| :--- | :--- | :--- |
| **Knowledge disabled / service missing** (`knowledge_enabled=False` or `knowledge_service is None`) | Checked before registration and on entry. | Knowledge tools hidden in `coding_node`; direct calls return `ToolResult(success=False, error="Knowledge retrieval is disabled...")`. Debugger/reviewer skip enrichment. |
| **Missing snapshot** (`expected_snapshot_id` empty/None or `store.get_snapshot_summary(expected_snapshot_id) is None`) | Existence check first. **Never** fall back to `get_latest_snapshot()`. | **Fail closed**: `ToolResult(success=False, reason="snapshot_missing", error=...)`. |
| **Graph corruption / unverified legacy snapshot** (`SnapshotPersistenceError`, `GraphValidationError`, missing/unpaired digest, Level B/C failure) | Level A/B/C checks above. | **Fail closed immediately**: evicts `_verified_snapshot_digests`, returns `ToolResult(success=False, reason="integrity_verification_failed" \| "legacy_snapshot_unverified", error=...)`. Never masks DB corruption with refresh. |
| **Workspace identity mismatch** (`summary.repo_id != identity.repo_id` or `RepositoryEntity.root_path` mismatch) | Live identity vs. `SnapshotSummary.repo_id`. | **Fail closed immediately**: `ToolResult(success=False, reason="workspace_identity_mismatch", error=...)`. Never reuses or refreshes across mismatched workspaces. |
| **Workspace content / git changes** (`summary.repo_id == identity.repo_id`, but `content_fingerprint`, `commit_sha`, `id`, `schema_version`, or `scanner_version` differs) | Authoritative `_compute_live_workspace_identity()` comparison. | Routed strictly through the **Bounded Refresh Policy** below. Never silently serves stale `S0` results as current. |
| **Requested module or symbol missing** | Indexed query on verified snapshot returns empty/`None`. | `inspect_module_knowledge(file_path)` returns `ToolResult(success=False, error="Module '<path>' not found... Use list_files/read_file.")`; search queries (`find_symbols`, `find_related_tests`, `list`) return `success=True`, `"No matching ... found"`, `count=0`. |
| **Unresolved or ambiguous import** | `get_import_resolutions(target_kinds=["unresolved", "ambiguous"])`. | Exposed explicitly with `unresolved_reason` and `candidate_target_ids` in `inspect_module_knowledge` and `get_repo_architecture`. |
| **SQLite error or query timeout** (`SnapshotPersistenceError`, `SQLAlchemyError`, `OSError`, `TimeoutError`) | Query-boundary exception handling (preserving `CancelledError`). | `ToolResult(success=False, error=...)`; debugger/reviewer degrade cleanly to empty enrichment (`""`). |

### Workspace Mutation Invalidation & Run-Cumulative Refresh Budget

#### 1. Workspace Mutation Classification (`workspace_hint`, Not Sole Truth)
Do **not** mark every `run_command` invocation as a workspace mutation:
- **Known mutating tools** (`create_file`, `modify_file`, `delete_file`, `git_commit`): set `workspace_hint = "mutated"`.
- **`run_command` classification**:
  - Commands matching a conservative read-only inspection check (no shell redirection `>`/`>>`, pipes to `tee`, subshells/chaining `;`/`&&`/`||` containing mutating commands, or in-place flags; command base in a read-only allowlist such as `ls`, `cat`, `head`, `tail`, `grep`, `rg`, `wc`, `pwd`, `which`, `git status`, `git diff`, `git log`, `git show`, `find` without `-delete`/`-exec`): leave `workspace_hint` unchanged (`"clean"` if previously clean).
  - Mutating or **uncertain** commands (`python ...`, `bash ...`, `sed -i`, `rm`, `mv`, `cp`, `pytest`, pipelines/redirections): set `workspace_hint = "uncertain"`.
- **Authoritative verification without unnecessary rebuilds**:
  - **Neither `"mutated"` nor `"uncertain"` ever triggers an eager rebuild when the command completes.**
  - Instead, on the next knowledge retrieval call, `_compute_live_workspace_identity()` performs the authoritative check against `snapshot_id`. If an uncertain `run_command` (e.g., running a script or read-only Python check) did **not** actually modify tracked workspace files or Git state, `identity` matches `summary` -> `workspace_hint` clears cleanly, **zero rebuild occurs**, and `freshness="verified_live"` results return immediately! If files *did* change (via uncertain command or external edit), `_compute_live_workspace_identity()` catches it authoritatively and invokes the bounded refresh policy.

#### 2. Explicit Run-Cumulative Refresh Budgets (No Per-Retry Reset)
Because `coding -> testing -> debugging -> coding` can cycle up to `max_retries` (`1..15` in [`should_continue_testing`](file:///Users/harshkumar/Desktop/AI-Software-Engineer-Agent/app/graph/edges.py#L20-L42)), resetting a refresh counter on every `coding_node` retry entry would allow unbounded cumulative rebuilds (`(max_retries + 1) * N`). Instead, budgets are **separate and cumulative across a single graph execution run**:

1. **Separate explicit settings & `GraphState` counters**:
   - `knowledge_refresh_on_stale: bool = True`
   - `knowledge_max_coding_refreshes: int = Field(default=3, ge=0, le=20)` — tracked cumulatively in `GraphState["knowledge_coding_refreshes_used"]` across all `coding_node` rounds **and** all coding/debugging retry attempts in one graph run.
   - `knowledge_max_enrichment_refreshes: int = Field(default=2, ge=0, le=10)` — tracked cumulatively in `GraphState["knowledge_enrichment_refreshes_used"]` exclusively for `debugging_node` and `review_node` pre-prompt enrichment in that graph run.
2. **Edit-batch semantics within `coding_node`**:
   - Multiple edits in one batch before querying trigger **at most 1** `_analyze_repository_unlocked()` rebuild when a knowledge tool next detects content drift (`refreshes_used += 1`, `workspace_hint = "clean"`, updating `tool_context.knowledge_snapshot_id` from `S0 -> S1`). All subsequent knowledge queries in that batch verify against `S1` with zero extra rebuilds.
3. **Refresh failure behavior**:
   - If `_analyze_repository_unlocked()` fails (`SnapshotConsistencyError`, `GraphValidationError`, `OSError`, `fallback_used=True`, or `snapshot_id is None`), set `refresh_blocked = True` (cleared only if a subsequent mutating/uncertain edit occurs while coding budget remains), **never** serve stale `S0`, and return `ToolResult(success=False, error="Knowledge refresh failed after workspace edits; snapshot is unavailable. Continue with read_file, search_code, and list_files.")`.
4. **Behavior when either budget is exhausted**:
   - **Coding budget exhausted (`knowledge_coding_refreshes_used >= knowledge_max_coding_refreshes`)**: Refuses both stale reads and further rebuilds across remaining tool rounds and subsequent retry loops (`ToolResult(success=False, error="Knowledge refresh budget exhausted (...). Continue using read_file, search_code, list_files, modify_file, and run_tests.")`). Filesystem, edit, git, and test tools continue normally.
   - **Enrichment budget exhausted (`knowledge_enrichment_refreshes_used >= knowledge_max_enrichment_refreshes`)**: If the workspace is stale at `debugging_node` or `review_node` entry, **refuse stale enrichment** (do not inject stale `KNOWLEDGE IMPACT CONTEXT`, log skip notice, and run `generate_structured` normally from `test_results`/`modified_files`/`git_diff`).
5. **Across retry cycles & approval/resume**:
   - **Debug retries (`coding -> testing -> debugging -> coding`)**: `knowledge_coding_refreshes_used` and `knowledge_enrichment_refreshes_used` **persist across retries without resetting**, bounding total graph rebuilds per run strictly to `knowledge_max_coding_refreshes + knowledge_max_enrichment_refreshes`.
   - **Approval pause & resume (`PAUSED_FOR_APPROVAL` -> `resolve_approval`)**: On resume, `TaskManagerService.resolve_approval()` starts a new graph execution from `START` where `repository_analysis_node` runs unconditionally (independent of coding/enrichment refresh caps), captures all prior edits and approved tool effects in a fresh verified snapshot `S2`, and initializes the resumed run with fresh `knowledge_coding_refreshes_used = 0` and `knowledge_enrichment_refreshes_used = 0`.

---

## 7. Security & Task-Isolation Considerations

1. **Zero LLM-Controlled Snapshot / Repo / DB Identifiers**:
   - Tools reject any unexpected kwargs (`snapshot_id` etc. not in `args_schema`) and always query exclusively using `context.knowledge_snapshot_id` provided by the orchestrator. Cross-task or cross-repository querying via shared `knowledge.db` is structurally impossible from tool inputs.
2. **Task-Workspace Path Validation on `file_path`**:
   - Before querying SQLite for `file_path`, normalize safely (strip leading `./` segments without touching dotfiles like `.github/workflows/ci.yml`), reject null bytes, empty strings, `..` traversal, and absolute paths outside the workspace (reusing `context.git_manager.validate_safe_path(...)` semantics + POSIX normalization).
3. **Cross-Task Snapshot Binding Verification**:
   - `KnowledgeService` verifies that the `RepositoryEntity.root_path` (or `repo_id` derived from `workspace_path`) in SQLite matches the live task `workspace_path` (`_compute_live_workspace_identity`), blocking accidental reuse of another workspace's `snapshot_id` even if mispassed via caller code.
4. **No OKF Arbitrary Disk Reads**:
   - Tools never read files under `knowledge_okf_root`; all knowledge reads go through validated SQLite queries on `SQLiteKnowledgeStore`.
5. **Lifecycle & Audit Safety**:
   - All new `KnowledgeService` query methods execute inside `async with self._track_active_op():` so `TaskManagerService.shutdown_knowledge_runtime()` -> `KnowledgeService.close()` waits for in-flight tool queries to finish before disposing `SQLiteKnowledgeStore`.
   - Every tool invocation is automatically audited to `ToolCallModel` by `ToolRegistry.dispatch()` without persisting huge outputs unboundedly (capped by response size limit).

---

## 8. Context, Performance Limits, Timeout & Cancellation Semantics

1. **Settings Bounds** ([`app/config/settings.py`](file:///Users/harshkumar/Desktop/AI-Software-Engineer-Agent/app/config/settings.py)):
   - Reuse `knowledge_context_max_chars` (default `8000`) for architectural/enrichment budgets, and add bounded M2F.4 settings with safe defaults:
     - `knowledge_tool_max_chars: int = Field(default=6000, ge=500, le=32_000)`
     - `knowledge_query_timeout_seconds: float = Field(default=5.0, gt=0.1, le=60.0)`
     - `knowledge_refresh_on_stale: bool = True`
     - `knowledge_max_coding_refreshes: int = Field(default=3, ge=0, le=20)`
     - `knowledge_max_enrichment_refreshes: int = Field(default=2, ge=0, le=10)`
     - `knowledge_verify_full_graph_on_every_query: bool = False`
2. **Per-Query Result & Payload Caps**:
   - `limit` clamped `1..50` (defaults `25`–`30` per tool/subsection); `offset >= 0`.
   - Module docstrings truncated to single concise preview (`<= 200` chars); symbol parameter lists truncated gracefully (`<= 8` params + `...`); total formatted tool output bounded strictly by `knowledge_tool_max_chars` via `_bound_context_text()`.
   - Debugger/reviewer pre-retrieval (`build_targeted_retrieval_context`) limited to top `5` modified files (`<= 10` reverse importers & `<= 10` related tests per file, total `<= 2000` chars).
3. **Deterministic Ordering & Duplicate Suppression**:
   - Preserve `SQLiteKnowledgeStore` orderings (`ordinal ASC`, `(qualified_name ASC, ordinal ASC)`, `edge_id ASC`).
   - Group/deduplicate multiple `IMPORTS` edges targeting the same internal module/dependency (aggregating imported symbol names in order) and sort `unresolved_imports` deterministically by `(source_file_path, observation_id, binding_ordinal)`.
   - Inside `coding_node`, track `(tool_name, canonical_args_json, active_snapshot_id)` across rounds of a single node run; if the LLM repeats the exact same unchanged query on the same snapshot, return a concise duplicate-suppression notice instead of re-querying—protecting the `max_tool_rounds = 10` budget.
4. **Query Timeouts, Refresh Boundary, Worker-Thread Tracking & Shutdown Isolation**:
   Inspecting [`_track_active_op()`](file:///Users/harshkumar/Desktop/AI-Software-Engineer-Agent/app/knowledge/service.py#L1044-L1056), [`_run_in_tracked_thread()`](file:///Users/harshkumar/Desktop/AI-Software-Engineer-Agent/app/knowledge/service.py#L1084-L1156), and [`close()`](file:///Users/harshkumar/Desktop/AI-Software-Engineer-Agent/app/knowledge/service.py#L1360-L1432) establishes the exact timeout and cancellation boundaries across the three sequential steps inside a retrieval call's single outermost `async with self._track_active_op():`:
   - **Step A (`_verify_retrieval_snapshot_unlocked`) and Step C (`_execute_read_query_unlocked`) use `asyncio.wait_for(..., timeout=knowledge_query_timeout_seconds)` strictly *inside* `_track_active_op()`**:
     - Never wrap an inner `SQLiteKnowledgeStore` call in `asyncio.shield` that lets `_track_active_op()` exit early. Python's `asyncio.wait_for` cancels the inner coroutine and awaits `async with self._read_conn(...)` unwinding *before* raising `TimeoutError` and exiting `_track_active_op()`. Thus `_active_ops` stays `>= 1` while `AsyncEngine` is in use, preventing `KnowledgeService.close()` (Phase 1 `_ops_drained`) from disposing `AsyncEngine` mid-query.
   - **Step B (optional `_analyze_repository_unlocked()` refresh) is NOT wrapped in `knowledge_query_timeout_seconds`**:
     - The outer `async with self._track_active_op():` remains active continuously across Step A -> Step B -> Step C.
     - `knowledge_query_timeout_seconds` (`5.0s` default) bounds only Step A's bounded identity/verification check and Step C's ordinary SQLite read query—never a full repository rebuild in Step B. Because Step A completes cleanly before Step B starts and Step B runs sequentially outside Step A/C's `wait_for` scope, **a timeout on an individual check or read query cannot cancel or abandon a repository refresh that is already running**.
     - Step B (`_analyze_repository_unlocked()` refresh) has no separate overall execution timeout in M2F.4 (its constituent Git and OKF-lock operations continue using their own internal bounds) and remains outside `knowledge_query_timeout_seconds`. Note that `close_drain_timeout_seconds` (`10.0s` default on `KnowledgeService`) governs **shutdown waiting/draining policy inside `KnowledgeService.close()`** (`_ops_drained`, `_init_cleanup_task`, `_threads_drained`)—it is **not** a repository rebuild execution timeout.
     - Any separate dedicated refresh timeout introduced in the future must independently define task cancellation, `_run_in_tracked_thread()` worker-thread tracking until thread exit, SQLite transaction (`_read_conn` / `_write_tx`) unwinding before `_track_active_op()` exits, and safe `AsyncEngine` disposal guarantees.
   - **Timed-out worker threads remain tracked**:
     - When `asyncio.wait_for` cancels `_run_in_tracked_thread(_compute_live_workspace_identity, ...)`, `fut` cancellation raises `CancelledError` inside the inner coroutine while an already-started executor thread keeps running. Because `_run_in_tracked_thread` tracks `state["started"] = True` under `_thread_state_lock`, `_on_future_done` does not decrement `_active_threads`; only `_worker_wrapper`'s `finally:` decrements `_active_threads` and signals `_threads_drained` via `loop.call_soon_threadsafe` when the worker thread genuinely exits. Because worker threads never touch `SQLiteKnowledgeStore` or `AsyncEngine`, `close()` Phase 1/3 disposal stays safe (`_active_ops == 0`) while draining `_threads_drained` up to `close_drain_timeout_seconds`.
   - **External `asyncio.CancelledError` propagation**:
     - `asyncio.wait_for` timeouts raise `TimeoutError` (caught at the tool/facade boundary as `ToolResult(success=False, error=...)` or graceful skip in enrichment), whereas external task cancellation raises `asyncio.CancelledError`, which propagates out of all three steps (A, B, and C), `_track_active_op()`, and `BaseTool.execute()` (while any started worker threads remain accounted for in `_active_threads` until they exit).
5. **No Vector DB / Embeddings**:
   - Exact/prefix SQLite index scans + structural graph traversals cover all M2F.4 retrieval cases deterministically without embedding latency or external services.

---

## 9. Subtask-by-Subtask Implementation Plan

### Subtask 1 — `KnowledgeService` Retrieval & Freshness Facade (`app/knowledge/service.py`, `app/config/settings.py`)
- Add settings (`knowledge_tool_max_chars`, `knowledge_query_timeout_seconds`, `knowledge_refresh_on_stale`, `knowledge_max_coding_refreshes`, `knowledge_max_enrichment_refreshes`, `knowledge_verify_full_graph_on_every_query`) and typed retrieval result structures.
- Refactor `analyze_repository()` to wrap `_analyze_repository_unlocked(...)` with a single outermost `_track_active_op()`, and maintain `_verified_snapshot_digests` for Level C graph digest verification (`once_per_snapshot` vs. `every_query`).
- Implement `_verify_or_refresh_snapshot_unlocked(...)` and `_verify_retrieval_snapshot_unlocked(...)` distinguishing `snapshot_missing`, `integrity_verification_failed` / `legacy_snapshot_unverified`, `workspace_identity_mismatch` (`repo_id`), and workspace content staleness (`content_fingerprint` / `commit_sha` / `id` / version mismatch — never comparing `content_fingerprint` with `graph_sha256`), calling `_analyze_repository_unlocked(...)` without re-entering `_track_active_op()`.
- Add typed retrieval result structures (including `TargetedRetrievalResult` returning `context`, `snapshot_id`, `content_fingerprint`, `refreshes_consumed`, `freshness`, and `error`) and single-boundary `_track_active_op()`-guarded public async read methods scoping `asyncio.wait_for(..., timeout=knowledge_query_timeout_seconds)` strictly to `_verify_retrieval_snapshot_unlocked()` (Step A) and `_execute_read_query_unlocked()` (Step C), while leaving `_analyze_repository_unlocked()` refresh (Step B) outside the query timeout yet inside the same outer `_track_active_op()`:
  - `query_repo_architecture(workspace_path, snapshot_id, *, section, test_only, limit, offset, task_id=..., refresh_on_stale=...)`
  - `inspect_module_knowledge(workspace_path, snapshot_id, file_path, *, include_symbols, include_imports, include_reverse_importers, include_external_imports, limit, task_id=..., refresh_on_stale=...)`
  - `query_symbols(workspace_path, snapshot_id, *, file_path, qualified_name, qualified_name_prefix, limit, offset, task_id=..., refresh_on_stale=...)`
  - `query_related_tests(workspace_path, snapshot_id, file_path, *, min_confidence, limit, task_id=..., refresh_on_stale=...)`
  - `build_targeted_retrieval_context(workspace_path, snapshot_id, target_files, *, max_chars=2000, task_id=..., refresh_on_stale=...) -> TargetedRetrievalResult` (for debugging/review enrichment: sets `refreshes_consumed=1` whenever `_analyze_repository_unlocked()` begins a rebuild regardless of success/failure, `0` when no rebuild is attempted, and returns `TargetedRetrievalResult` on non-`CancelledError` failures to preserve budget accounting).
- Unit tests in `tests/unit/test_knowledge_service_retrieval.py`.

### Subtask 2 — Knowledge Retrieval Tools & Registry Filtering (`app/models/enums.py`, `app/tools/base.py`, `app/tools/knowledge_tools.py`, `app/tools/registry.py`)
- Add `ToolCategory.KNOWLEDGE = "knowledge"` to `app/models/enums.py`.
- Extend `ToolExecutionContext` with `knowledge_service: Optional[Any] = None`, `knowledge_snapshot_id: Optional[str] = None`, and `knowledge_state: Optional[Any] = None` (for bounded per-run refresh accounting without allowing LLM override of `snapshot_id`).
- Implement the 4 `BaseTool` subclasses in `app/tools/knowledge_tools.py`: `GetRepoArchitectureTool`, `InspectModuleKnowledgeTool`, `FindSymbolsTool`, `FindRelatedTestsTool`.
- Register them in `create_default_tool_registry()` and add optional category/tag exclusion filtering on `ToolRegistry.get_tool_definitions(exclude_categories=...)` so nodes can exclude knowledge tools cleanly when `knowledge_enabled=False` or `knowledge_snapshot_id is None`.
- Unit tests in `tests/unit/test_knowledge_tools.py` (schemas + Gemini `$ref` validation, path traversal rejection, missing/stale/corrupt snapshots, bounded outputs, determinism, DB audit logging).

### Subtask 3 — LangGraph State, Node & Prompt Integration (`app/graph/state.py`, `app/graph/nodes.py`, `app/agents/prompts.py`)
- Add optional JSON-serializable run-cumulative counters `knowledge_coding_refreshes_used: int` and `knowledge_enrichment_refreshes_used: int` to `GraphState` (defaulting to `0`, untouched by minimal approval checkpoint `{"knowledge_snapshot_id": ...}`).
- Update `coding_node` to inject `knowledge_service`, `knowledge_snapshot_id`, and run-cumulative budget state into `ToolExecutionContext`, track `workspace_hint` using read-only vs. uncertain vs. mutating `run_command` classification, hide knowledge tools when knowledge is disabled/unavailable, suppress duplicate identical knowledge queries per turn, and persist updated `knowledge_snapshot_id` / `knowledge_content_fingerprint` / `knowledge_coding_refreshes_used` into returned `GraphState`.
- Update `CODER_SYSTEM_PROMPT` with concise guidance on using knowledge tools responsibly.
- Update `debugging_node` and `review_node` to consume `TargetedRetrievalResult` from `build_targeted_retrieval_context(...)`, pass `refresh_on_stale` from `knowledge_enrichment_refreshes_used < knowledge_max_enrichment_refreshes`, increment `knowledge_enrichment_refreshes_used` in `GraphState` strictly by `result.refreshes_consumed` (and propagate updated `knowledge_snapshot_id` / `knowledge_content_fingerprint` on rebuild) without resetting across retries, and propagate `CancelledError`.
- Integration tests in `tests/unit/test_m2f4_graph_retrieval.py` covering coding tool invocation, debugging/review enrichment (`refreshes_consumed == 0` when no rebuild is attempted vs. `1` when rebuild starts—even if that rebuild fails—and cumulative across `debugging -> coding -> testing -> debugging -> review`), read-only vs. uncertain `run_command` handling, run-cumulative budget non-reset across retries, and approval-pause/resume compatibility.

### Subtask 4 — Quantitative Retrieval Evaluation & Full Regression Verification
- Add an offline deterministic evaluation benchmark suite/script (`tests/unit/test_knowledge_retrieval_eval.py` or `scripts/eval_knowledge_retrieval.py`) measuring baseline (`knowledge_enabled=False`) vs. M2F.3 vs. M2F.4 on curated multi-file repositories (impact analysis, test selection, import debugging).
- Run full `pytest` suite (`389+` existing tests + new M2F.4 tests) and `git diff --check`.

---

## 10. Acceptance Criteria, Test Strategy & Evaluation Plan

### Test Strategy
1. **Correct retrieval results & schema compatibility**: Verify all 4 tools return accurate results matching `SQLiteKnowledgeStore`, validate `$defs`-free `to_tool_definition()` outputs for `GeminiLLMClient`, and produce identical byte-for-byte outputs across repeated runs.
2. **Missing entities & unresolved imports**: Verify `inspect_module_knowledge` on non-existent or non-Python files returns clear guidance; verify unresolved & ambiguous imports surface exact `unresolved_reason` and `candidate_target_ids`.
3. **Snapshot freshness, graph integrity levels, single `_track_active_op()`, & run-cumulative refresh budget**:
   - Clean workspace -> `freshness="verified_live"` (`repo_id`, `content_fingerprint`, `commit_sha`, `id`, and `graph_sha256` validated without comparing `content_fingerprint` to `graph_sha256`).
   - Workspace identity mismatch (`repo_id`) vs. content drift (`content_fingerprint`) vs. missing snapshot vs. Level A/B/C graph corruption (tampered returned row vs. tampered unreturned row checked on first-access `load_snapshot()` and in `knowledge_verify_full_graph_on_every_query=True` mode) all produce distinct deterministic fail-closed or refresh outcomes.
   - Retrieval call accepted before `close()` initiates (`_closing=True` arrives between verification and `_analyze_repository_unlocked()` refresh) completes cleanly inside its single outermost `_track_active_op()` boundary without failing on nested entry.
   - Read-only `run_command` (e.g., `git status`) triggers zero rebuilds; non-mutating uncertain `run_command` (e.g., `python -c 'print(1)'`) triggers zero rebuilds after live fingerprint verification; mutating edits coalesce to 1 refresh per batch.
   - Coding refresh counter (`knowledge_coding_refreshes_used`) persists without resetting across `coding -> testing -> debugging -> coding` retry loops, rejects stale queries cleanly once `knowledge_max_coding_refreshes` is reached while allowing filesystem tools to finish the task, keeps `debugging_node`/`review_node` governed by run-cumulative `knowledge_enrichment_refreshes_used` (`TargetedRetrievalResult.refreshes_consumed == 0` for missing snapshots, disabled refresh, exhausted budget, ordinary checks, cache hits, or SQLite reads; `1` whenever a rebuild begins whether it succeeds or fails, ensuring failed rebuilds cannot bypass the budget and never resetting on node entry), and resets only across a resumed post-approval run starting from `repository_analysis_node`.
4. **Cross-task & path-traversal isolation**: Verify snapshot ID belonging to Workspace B (`repo_id` mismatch) is rejected against Workspace A without triggering refresh; verify `../`, absolute paths, and null bytes in `file_path` fail validation while `.github/workflows/ci.yml` normalizes cleanly.
5. **Bounded outputs, timeouts, refresh separation, worker tracking & cancellation**:
   - Verify `limit`/`offset` bounds and truncation below `knowledge_tool_max_chars`.
   - Verify `knowledge_query_timeout_seconds` applies to Step A (`_verify_retrieval_snapshot_unlocked`) and Step C (`_execute_read_query_unlocked`), while a running Step B (`_analyze_repository_unlocked` taking longer than `knowledge_query_timeout_seconds`) is **not** cancelled by the query timeout; verify outer `_track_active_op()` stays active across A -> B -> C; verify slow worker thread timed out by `knowledge_query_timeout_seconds` keeps `_active_threads >= 1` (`_threads_drained` unset) until worker exit; verify `KnowledgeService.close()` drains that worker via `_threads_drained` without disposing `AsyncEngine` while `_active_ops > 0`; verify `ToolResult(success=False)` on `TimeoutError`; and verify external `asyncio.CancelledError` propagates across all steps while worker accounting remains intact.
6. **Workflow & lifecycle safety**: Verify `coding_node` invokes knowledge tools, propagates refreshed `snapshot_id` into `GraphState`, preserves `PAUSED_FOR_APPROVAL` snapshot persistence/resumption, enriches `debugging_node`/`review_node`, and drains active tool queries cleanly during `KnowledgeService.close()`.

### Controlled Evaluation: Measuring Task Execution Impact
Construct a deterministic evaluation set of 4–6 synthetic multi-file Python repositories (with `MockLLMClient` scripted policies + optional live-LLM benchmark harness) covering:
1. **Signature refactor with hidden callers** (3–5 files importing target function across packages).
2. **Targeted bug fix + related test selection** (10+ test files where only 1–2 exercise the modified symbol via `call_and_import` / `receiver_method_call`).
3. **Broken/ambiguous import repair**.
4. **Multi-step debugging after test failure**.

Measure and compare across **Baseline (no knowledge)** vs. **M2F.3 (planner context only)** vs. **M2F.4 (retrieval tools + debugger/reviewer enrichment)**:
- Task success rate & debug retry count.
- Tool calls consumed (`read_file`, `search_code`, `list_files` vs. `inspect_module_knowledge` / `find_related_tests`).
- Blast-radius recall (percentage of true reverse importers and true related test files identified before editing).
- Total wall-clock rounds and response character footprint.

---

## 11. Risks, Trade-Offs & Explicitly Deferred Features

| Risk / Trade-Off | Mitigation |
| :--- | :--- |
| **Rebuild cost if `coding_node` triggers `refresh_on_stale` after every edit** | Edit-batch coalescing + run-cumulative `knowledge_max_coding_refreshes` cap + fallback to `read_file`/`search_code` once exhausted or disabled. |
| **Untouched SQLite row tampering between queries in same process** | Full-graph `load_snapshot(validate=True)` verifies all rows on first snapshot use per `KnowledgeService` instance (`_verified_snapshot_digests`), returned rows are validated per query, and `knowledge_verify_full_graph_on_every_query=True` is available for strict full-graph checks on every read. |
| **Coding tool-round budget (`max_tool_rounds = 10`) spent on exploration** | Coarse-grained `inspect_module_knowledge` bundles symbols + imports + reverse importers in 1 call; suppress duplicate queries; cap tool output chars. |
| **Workspace freshness drift between `coding_node` and `debugging_node`** | `debugging_node` / `review_node` run fresh-checked `build_targeted_retrieval_context(...)` once at node entry under the separate `knowledge_max_enrichment_refreshes` run cap, skipping enrichment cleanly if exhausted. |
| **Shared `knowledge.db` cross-task leakage risk** | `snapshot_id` never exposed in tool `args_schema`; always verify live `workspace_path` identity against SQLite `RepositoryEntity`. |

### Explicitly Deferred Beyond M2F.4
- Vector databases, embeddings, ChromaDB, semantic similarity search, or LLM-generated summaries (`generated_annotations` population).
- Full multi-language AST analyzers (JS/TS/Go/Rust symbol graphs).
- Multi-turn agentic tool loops inside `planning_node`, `debugging_node`, or `review_node` (revisit only if evaluation shows single-turn enrichment is insufficient).
- HTTP API endpoints exposing raw OKF/SQLite graph queries to frontend clients.
- Background/post-commit incremental graph daemon outside task execution.
