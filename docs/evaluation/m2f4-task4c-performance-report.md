# M2F.4 Task 4C — Retrieval Performance, Scaling & Query-Plan Evaluation Report

**Status**: Evaluation-only (`app/` production code unmodified)
**Benchmark Suite**: [`tests/unit/test_knowledge_retrieval_eval.py`](../../tests/unit/test_knowledge_retrieval_eval.py) (`test_task4c_scaling_latency_verification_and_storage_eval`, `test_task4c_sqlite_query_plans_across_scales`)

---

## 1. Environment & Platform

| Component | Measured Value |
|---|---|
| Python | `3.12.10` |
| SQLite | `3.49.1` |
| OS / Architecture | `macOS-13.7.8-x86_64-i386-64bit` |
| Persistence Driver | SQLAlchemy Core + `aiosqlite` |

---

## 2. Deterministic Repository Fixtures & Graph Counts

Generated via `_build_variable_scaled_benchmark_repo()` with non-uniform package sizes (`mods_base + (p % 4)`), varying symbol density (`syms_base + ((p + m) % 6)`), classes/methods (`HubService`), high fan-in callers (`pkg_00/mod_00.py`), isolated leaf modules, declared dependencies (`pydantic`, `fastapi`, `pytest`), unresolved imports, and multi-confidence test cases (`high` and `low`).

| Scale | Packages | Modules/Pkg Base | Total Files | Python Files | Modules | Symbols | Persisted Nodes | Persisted Edges | Import Resolutions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Small** | 4 | 6–9 | 43 | 41 | 41 | 211 | 265 | 335 | 65 |
| **Medium** | 16 | 10–13 | 223 | 221 | 221 | 1,420 | 1,666 | 2,055 | 368 |
| **Large** | 42 | 11–14 | 613 | 611 | 611 | 4,519 | 5,181 | 6,253 | 1,025 |

---

## 3. Benchmark Methodology

1. **Setup vs Query Isolation**: `KnowledgeGraphBuilder.build_with_report()`, `SQLiteKnowledgeStore.save_snapshot()`, and `KnowledgeService.analyze_repository()` (including OKF serialization) were executed and timed outside all query loops.
2. **Direct SQLite Store Latencies (`N = 20`)**: Measured directly on `SQLiteKnowledgeStore.*` across `20` timed iterations after 1 warmup query per operation (database page cache warm, `_verified_snapshot_digests` bypassed). `p50` uses `statistics.median`; descriptive `p95` uses linear interpolation at `0.95 * (N - 1)`. Aggregate multi-query helpers (`arch_summary_queries`, `module_inspect_queries`) report explicit component `result_details` instead of collapsing scalars into `1`.
3. **End-to-End Service & Verification Latencies (`N = 5`)**: Measured on `KnowledgeService.*` across `5` iterations per state. Because `N = 5` is too small for a meaningful 95th percentile, these tables report **`p50` (median)** and **`min`–`max`**, with `p95` reported as **`N/A`** (`None` in JSON):
   - **Uncached-digest verification**: Application digest cache (`_verified_snapshot_digests`) cleared before each call, forcing full `load_snapshot(validate=True, require_graph_digest=True)` + `graph_sha256` verification + live workspace identity check (note: OS filesystem and SQLite page caches may remain warm).
   - **Warm cached verification & warm service queries**: `_verified_snapshot_digests` populated (Step A checks `get_repository_entity()` + live workspace fingerprint before executing Step C).
   - **Stale detection, refresh trigger, and post-refresh retrieval**: Single measured event chain after editing `pkg_00/mod_00.py`.
4. **Storage & Memory**:
   - SQLite database file sizes recorded via `Path.stat().st_size` after `SQLiteKnowledgeStore` / `KnowledgeService.close()` (ensuring WAL checkpoint into the primary `.db` file). Note: `save_only_db_kib` holds **1** snapshot, whereas `service_closed_db_kib` holds **2** snapshots (initial + post-refresh).
   - Peak Python heap allocations measured using `tracemalloc.get_traced_memory()` around isolated operations. `resource.getrusage(resource.RUSAGE_SELF).ru_maxrss` is reported only as a process-wide OS high-water mark.

---

## 4. Direct `SQLiteKnowledgeStore` Retrieval Latency (ms, `N = 20`)

| Operation (Query Parameters) | Small `p50` / `p95` (`min`–`max`) | Small Result | Medium `p50` / `p95` (`min`–`max`) | Medium Result | Large `p50` / `p95` (`min`–`max`) | Large Result |
|---|---:|---|---:|---|---:|---|
| `arch_summary_queries` (summary + repo + frameworks/deps + file count) | `11.85` / `15.85` (`10.94`–`16.03`) | `files=43, fw=3, deps=3, cfgs=1` | `9.84` / `11.17` (`8.96`–`12.42`) | `files=223, fw=3, deps=3, cfgs=1` | `9.41` / `10.56` (`8.39`–`10.73`) | `files=613, fw=3, deps=3, cfgs=1` |
| `module_inspect_queries` (`pkg_00/mod_00.py`, limit=25) | `25.10` / `27.47` (`23.65`–`28.65`) | `syms=7, imp=2, rev=25` | `29.65` / `40.95` (`27.12`–`153.37`) | `syms=8, imp=2, rev=25` | `47.15` / `55.81` (`43.09`–`62.32`) | `syms=9, imp=2, rev=25` |
| `symbol_exact` (`qualified_name="HubService.dispatch"`) | `3.85` / `4.62` (`3.35`–`4.66`) | `1` row | `3.69` / `4.28` (`3.11`–`4.33`) | `1` row | `3.79` / `4.67` (`3.32`–`4.68`) | `1` row |
| `symbol_prefix` (`qualified_name_prefix="HubService."`) | `3.91` / `4.50` (`3.24`–`4.64`) | `2` rows | `2.91` / `3.63` (`2.28`–`3.94`) | `2` rows | `3.31` / `3.98` (`2.85`–`4.00`) | `2` rows |
| `symbol_prefix_broad` (`qualified_name_prefix="fn_00_"`, limit=25) | `4.13` / `4.78` (`3.47`–`5.37`) | `25` rows | `4.02` / `4.73` (`3.25`–`4.78`) | `25` rows | `3.98` / `4.73` (`3.54`–`5.00`) | `25` rows |
| `direct_imports` (`pkg_00/mod_00.py`, limit=50) | `6.95` / `8.77` (`6.14`–`9.21`) | `2` rows | `7.12` / `10.03` (`6.34`–`12.62`) | `2` rows | `7.21` / `8.52` (`6.40`–`9.31`) | `2` rows |
| `reverse_importers` (`pkg_00/mod_00.py`, limit=50) | `9.45` / `15.38` (`8.90`–`85.26`) | `29` rows | `28.66` / `36.15` (`19.76`–`63.93`) | `50` rows | `30.72` / `34.19` (`28.21`–`36.58`) | `50` rows |
| `related_tests_high` (`pkg_00/mod_00.py`, min_confidence=`"high"`, limit=25) | `6.67` / `7.59` (`5.80`–`9.01`) | `3` rows | `8.66` / `12.83` (`7.49`–`13.47`) | `8` rows | `8.44` / `10.19` (`8.00`–`10.84`) | `15` rows |
| `related_tests_medium` (`pkg_00/mod_00.py`, min_confidence=`"medium"`, limit=25) | `8.05` / `9.74` (`5.87`–`14.05`) | `3` rows | `8.21` / `11.21` (`7.40`–`11.28`) | `8` rows | `11.09` / `12.08` (`8.20`–`12.91`) | `15` rows |
| `related_tests_all` (`pkg_00/mod_00.py`, min_confidence=`"all"`, limit=25) | `8.86` / `9.83` (`7.53`–`12.72`) | `5` rows | `8.96` / `11.01` (`8.58`–`12.41`) | `15` rows | `13.31` / `16.11` (`10.92`–`16.28`) | `25` rows |
| `unresolved_imports_page` (`offset=0, limit=25, order_by="source_file_path"`) | `5.63` / `7.20` (`4.90`–`7.77`) | `2` rows | `6.92` / `8.60` (`6.04`–`10.13`) | `5` rows | `6.76` / `8.01` (`6.02`–`9.13`) | `12` rows |

**Key observation**: Indexed SQLite queries (`symbol_exact`, `symbol_prefix`, `direct_imports`, `arch_summary_queries`, `unresolved_imports_page`) stay roughly flat (`~2.9–11.9 ms` median) from 41 to 611 Python files. `reverse_importers` (and therefore `module_inspect_queries`) grows with total matched incoming edges (`29` -> `~190` -> `~550` callers on `pkg_00/mod_00.py`) because SQLite joins all matching `IMPORTS` edges and materializes/sorts by `(s.ordinal ASC, edge_id ASC)` before applying `LIMIT`.

---

## 5. Snapshot Verification Overhead & End-to-End `KnowledgeService` Latencies (ms)

`N = 5` timed runs for verification and service operations (`p95 = N/A`); single measurement for the stale-refresh event chain:

| Phase / Service Operation | Small `p50` (`min`–`max`) or single | Medium `p50` (`min`–`max`) or single | Large `p50` (`min`–`max`) or single |
|---|---:|---:|---:|
| **Uncached-digest verification** (`_verify_retrieval_snapshot_unlocked`, `N=5`, `p95=N/A`) | `187.85` (`178.50`–`192.26`) ms | `858.67` (`681.80`–`952.45`) ms | `2,231.31` (`2,112.46`–`2,285.58`) ms |
| **Warm cached verification** (`_verify_retrieval_snapshot_unlocked`, `N=5`, `p95=N/A`) | `143.37` (`119.59`–`153.55`) ms | `364.46` (`307.80`–`399.96`) ms | `907.30` (`813.24`–`935.14`) ms |
| **Stale detection** (`_verify_retrieval_snapshot_unlocked` post-edit) | `120.61` ms | `346.57` ms | `915.99` ms |
| **Stale refresh trigger** (`query_symbols(..., refresh_on_stale=True)`) | `755.76` ms | `2,495.11` ms | `6,508.49` ms |
| **Post-refresh retrieval** (`query_related_tests` immediately after refresh) | `149.89` ms | `400.27` ms | `1,074.64` ms |
| `service.query_repo_architecture(..., "summary")` (warm, `N=5`, `p95=N/A`) | `164.34` (`159.16`–`248.11`) ms | `470.90` (`402.28`–`536.21`) ms | `1,280.70` (`1,039.81`–`1,413.56`) ms |
| `service.inspect_module_knowledge("pkg_00/mod_00.py")` (warm, `N=5`, `p95=N/A`) | `137.76` (`136.98`–`178.70`) ms | `419.87` (`385.43`–`484.27`) ms | `945.47` (`900.26`–`961.82`) ms |
| `service.query_symbols(qualified_name="HubService.dispatch")` (warm, `N=5`, `p95=N/A`) | `137.91` (`137.34`–`178.67`) ms | `383.67` (`310.67`–`443.42`) ms | `910.92` (`797.88`–`933.17`) ms |
| `service.query_symbols(qualified_name_prefix="HubService.")` (warm, `N=5`, `p95=N/A`) | `135.68` (`123.61`–`142.31`) ms | `375.54` (`320.34`–`461.12`) ms | `866.73` (`821.14`–`934.57`) ms |
| `service.query_related_tests("pkg_00/mod_00.py", "high")` (warm, `N=5`, `p95=N/A`) | `143.12` (`119.75`–`151.18`) ms | `398.82` (`357.22`–`508.35`) ms | `923.20` (`876.05`–`932.78`) ms |
| `service.query_related_tests("pkg_00/mod_00.py", "medium")` (warm, `N=5`, `p95=N/A`) | `139.76` (`137.44`–`142.47`) ms | `387.51` (`314.93`–`407.95`) ms | `893.78` (`844.99`–`940.65`) ms |
| `service.query_related_tests("pkg_00/mod_00.py", "all")` (warm, `N=5`, `p95=N/A`) | `133.57` (`126.99`–`140.29`) ms | `380.80` (`331.43`–`403.19`) ms | `893.52` (`820.97`–`951.53`) ms |

**Key comparison**: Warm end-to-end `KnowledgeService` retrieval (`866.73–1,280.70 ms` median on Large) is dominated by Step A's live filesystem discovery and per-file SHA-256 hashing (`~907 ms` at 613 files), accounting for ~`90–99%` of query time compared to SQLite retrieval (`3.31–47.15 ms`). Uncached-digest verification adds `load_snapshot()` + canonical `graph_sha256` verification (`~1.32 s` overhead over warm verification on Large).

---

## 6. SQLite Query Plans (`EXPLAIN QUERY PLAN`)

Captured via SQLAlchemy `before_cursor_execute` + `EXPLAIN QUERY PLAN` on populated Small, Medium, and Large databases. Plans remained **identical across all three scales**, and alias-aware validation confirmed **zero full base-table or alias scans** (only declared `MATERIALIZE` CTEs are scanned):

| Query | Indexes Used | CTE / Temp Sort Behavior | Base-Table / Alias Scan? |
|---|---|---|---:|
| `get_module_by_path` | `ix_nodes_type_path` | Direct index seek | No |
| `find_symbols(qualified_name=...)` | `ix_nodes_type_qname` | `MATERIALIZE matched_symbols_qname`, `SCAN matched_symbols_qname`, `USE TEMP B-TREE FOR ORDER BY` | No |
| `find_symbols(qualified_name_prefix=...)` | `ix_nodes_type_qname` (range `>? AND <?`) | `USE TEMP B-TREE FOR LAST TERM OF ORDER BY` (`ordinal ASC`) | No |
| `find_symbols(file_path=...)` | `ix_nodes_type_path` | `MATERIALIZE matched_symbols_path`, `SCAN matched_symbols_path`, `USE TEMP B-TREE FOR ORDER BY` | No |
| `get_module_direct_imports` | `ix_nodes_type_path`, `ix_edges_source`, PK `sqlite_autoindex_knowledge_nodes_1` (`t`) | `MATERIALIZE direct_import_edges`, `SCAN direct_import_edges`, `USE TEMP B-TREE FOR ORDER BY` | No |
| `get_module_reverse_importers` | `ix_nodes_type_path`, `ix_edges_target`, PK `sqlite_autoindex_knowledge_nodes_1` (`s`) | `MATERIALIZE rev_import_edges`, `SCAN rev_import_edges`, `USE TEMP B-TREE FOR ORDER BY` (`s.ordinal, e.edge_id`) | No |
| `get_related_tests_for_file` (`all`, `high`, `medium`) | `ix_nodes_type_path`, `ix_edges_target` (`e`), PK `sqlite_autoindex_knowledge_nodes_1` (`src`, `src_mod`) | `MATERIALIZE target_nodes`, `SCAN target_nodes`, `USE TEMP B-TREE FOR ORDER BY` (`e.edge_id`) | No |
| `get_import_resolutions` (`order_by="source_file_path"`) | `ix_import_resolutions_kind`, PK `sqlite_autoindex_knowledge_nodes_1` (`s`) | `MATERIALIZE filtered_import_resolutions`, `SCAN filtered_import_resolutions`, `USE TEMP B-TREE FOR ORDER BY` | No |

**Note on `related_tests_high` / `related_tests_medium`**: Confidence is evaluated in SQL via `json_extract(e.payload_json, '$.provenance.confidence')` after joining `target_nodes` to `e` via `ix_edges_target`, so filtering work scales with total `TESTS` edges attached to the target file rather than total snapshot rows.

---

## 7. Indexing Time, Database Size & Peak Memory

| Metric | Small (`41` py) | Medium (`221` py) | Large (`611` py) |
|---|---:|---:|---:|
| `KnowledgeGraphBuilder.build_with_report()` time | `659.79 ms` | `2,988.12 ms` | `8,822.94 ms` |
| `SQLiteKnowledgeStore.save_snapshot()` time | `422.92 ms` | `1,572.90 ms` | `5,309.41 ms` |
| `KnowledgeService.analyze_repository()` total (incl. full OKF export) | `9,585.95 ms` | `39,280.39 ms` | `113,353.19 ms` |
| Single-snapshot SQLite DB size (`save_only_db_kib`) | `1,332.0 KiB` | `7,512.0 KiB` | `22,524.0 KiB` |
| Service closed SQLite DB size (`2` snapshots: init + refresh) | `2,620.0 KiB` | `14,912.0 KiB` | `45,016.0 KiB` |
| `build_with_report()` `tracemalloc` peak Python heap | `2.99 MiB` | `16.14 MiB` | `48.21 MiB` |
| `save_snapshot()` `tracemalloc` peak Python heap | `2.17 MiB` | `13.20 MiB` | `39.77 MiB` |
| `load_snapshot(validate=True)` `tracemalloc` peak Python heap | `4.41 MiB` | `26.63 MiB` | `80.15 MiB` |
| `get_module_reverse_importers(limit=50)` `tracemalloc` peak Python heap | `0.39 MiB` | `1.01 MiB` | `1.97 MiB` |

- Process OS high-water mark (`ru_maxrss`) across the benchmark run: `331.69 MiB`.

---

## 8. Bottlenecks & Scaling Trends

1. **Primary Per-Query Bottleneck — Live Workspace Freshness Check (Step A)**: Every `KnowledgeService` query re-walks the workspace tree and computes SHA-256 file hashes (`~907 ms` at `613` files). For interactive agent queries, this is **~20–275x larger** than SQLite query execution itself.
2. **Primary Initial-Setup Bottleneck — Cold Full OKF Serialization**: Initial `analyze_repository()` took `113.35 s` at `611` Python files vs `8.82 s` AST build + `5.31 s` SQLite write (`~88%` is cold OKF Markdown export & validation). By contrast, `stale_refresh_trigger_ms` after a single-file edit took `6.51 s` because incremental OKF export updates only affected files.
3. **Uncached-Digest Verification (`load_snapshot`)**: Reconstructing and hashing the full `5,181`-node / `6,253`-edge graph on Large adds `~1.32 s` above cached verification and `80.15 MiB` peak Python heap, amortized once `_verified_snapshot_digests` is populated.
4. **High Fan-In Reverse Importers**: `get_module_reverse_importers` scales linearly (`9.45 -> 28.66 -> 30.72 ms`) with incoming callers because SQLite sorts all matching callers by `(s.ordinal ASC, edge_id ASC)` before `LIMIT`.

---

## 9. Limitations & Threats to Benchmark Validity

- **Synthetic uniformity & non-git repositories**: Fixtures ran without `.git` history (`nogit`) and used synthetic generated code. Real repositories with git dirty trees incur additional `git status` overhead during Step A.
- **No `"medium"` confidence edges emitted by pure builder**: Unmodified `build_tests_edges()` emits `"high"` and `"low"` confidence edges, so `min_confidence="medium"` exercises the SQL `json_extract(...) IN ('high', 'medium')` filter while matching the `"high"` count (`3`, `8`, `15`).
- **Sample size for service/verification latency (`N = 5`)**: `N = 5` captures median (`p50`) and `min`–`max` range reliably without excessive suite runtime, but does not support a 95th percentile (`p95 = N/A`).
- **Warm OS/SQLite caches during uncached-digest verification**: Evicting `_verified_snapshot_digests` resets application-level digest caching, while OS APFS and SQLite caches may still hold database and source pages.
- **`tracemalloc` vs native memory**: `tracemalloc` measures Python heap allocations only and excludes native C allocations inside SQLite's page cache and `libsqlite3`. `ru_maxrss` is cumulative across the test process lifetime.
