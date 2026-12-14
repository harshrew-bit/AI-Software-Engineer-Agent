# AI Software Engineer Agent

An autonomous software engineering backend and orchestration platform built with **FastAPI**, **LangGraph**, **Google Gemini** (with OpenAI and Mock providers), **Docker** sandboxing, **SQLite/SQLAlchemy**, and a repository knowledge graph. Given a repository URL and engineering instruction, the agent analyzes the codebase, generates a structured implementation plan, executes bounded tool calls, runs automated tests in an isolated sandbox, reviews its own git diff, commits changes, and gates destructive operations and remote GitHub Push/PR actions behind human-in-the-loop approvals.

> **Status Note:** This repository contains a hardened FastAPI backend and a React + Vite + Tailwind CSS frontend scaffold (`frontend/`). The backend has been verified against its automated unit and integration test suites; live end-to-end authentication flow wiring in the frontend UI (`POST /api/v1/auth/token` credential prompt) is not yet connected (see [Current Limitations and Future Improvements](#22-current-limitations-and-future-improvements)).

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Key Features and Capabilities](#2-key-features-and-capabilities)
3. [Architecture Overview](#3-architecture-overview)
4. [Technology Stack](#4-technology-stack)
5. [End-to-End Execution Pipeline](#5-end-to-end-execution-pipeline)
6. [LangGraph Workflow and Agent Orchestration](#6-langgraph-workflow-and-agent-orchestration)
7. [LLM Integration with Google Gemini](#7-llm-integration-with-google-gemini)
8. [Knowledge Retrieval and SQLite Knowledge Graph](#8-knowledge-retrieval-and-sqlite-knowledge-graph)
9. [Sandbox Execution Architecture](#9-sandbox-execution-architecture)
10. [Human-in-the-Loop Approval and Pause/Resume Mechanism](#10-human-in-the-loop-approval-and-pauseresume-mechanism)
11. [Authentication, Authorization, and API Security](#11-authentication-authorization-and-api-security)
12. [FastAPI REST API Documentation](#12-fastapi-rest-api-documentation)
13. [SSE-Based Real-Time Task Updates](#13-sse-based-real-time-task-updates)
14. [Git and GitHub Integration](#14-git-and-github-integration)
15. [Error Handling, Lifecycle Management, and Concurrency Safeguards](#15-error-handling-lifecycle-management-and-concurrency-safeguards)
16. [Project Directory Structure](#16-project-directory-structure)
17. [Installation and Local Setup](#17-installation-and-local-setup)
18. [Environment Variables and Configuration](#18-environment-variables-and-configuration)
19. [Running the Application](#19-running-the-application)
20. [Running Tests](#20-running-tests)
21. [API Usage Examples](#21-api-usage-examples)
22. [Current Limitations and Future Improvements](#22-current-limitations-and-future-improvements)

---

## 1. Project Overview

The **AI Software Engineer Agent** automates multi-step repository modifications under explicit security, sandboxing, and human-approval constraints:

- **Input**: A validated Git/GitHub repository URL, engineering prompt (`user_instruction`), target `base_branch`, optional `working_branch`, and retry budget (`max_retries`).
- **Execution**: Runs asynchronously in a background `TaskManagerService` workflow managed by LangGraph, persisting tasks, workflow step snapshots, resumable state, tool audit logs, and approval requests in SQLite.
- **Control Plane vs. Execution Plane**: All repository/Git state mutations on the host pass through validated `WorkspaceService` and `GitWorkspaceManager` boundaries, while shell commands and test runners execute inside an ephemeral, capability-dropped `DockerSandbox` (with a strictly development-only local fallback).

---

## 2. Key Features and Capabilities

- **Multi-Stage LangGraph State Machine**: Deterministic nodes for repository analysis, planning, iterative tool-calling (`coding`), automated test verification (`testing`), retry diagnostics (`debugging`), diff review (`review`), local commit (`commit`), and remote push/PR (`pull_request`), with conditional entry routing for paused task resumptions.
- **Google Gemini Interactions API (`GeminiLLMClient`)**: Native async SDK calls (`client.aio.interactions.create`), total deadline enforcement across retries, configurable semaphore concurrency (`gemini_max_concurrency`), request draining, and single-close shutdown (`aclose()`).
- **SQLite Knowledge Graph & OKF Export (`KnowledgeService`)**: Builds and validates repository snapshots (files, Python AST symbols, imports, frameworks, config artifacts, and test edges) persisted in an independent SQLite store (`knowledge.db`) and exported as `.okf` artifacts (`data/knowledge_okf/`) outside task workspaces.
- **Scoped Tool Registry (`ToolRegistry`)**: 19 registered tools across 6 categories (`repository`, `editing`, `execution`, `git`, `github`, `knowledge`). Enforces phase-specific `allowed_categories` before schema validation, approval checks, or execution.
- **Fail-Closed Docker Sandbox (`DockerSandbox`)**: Ephemeral containers with `cap_drop=["ALL"]`, `no-new-privileges:true`, `pids_limit=256`, CPU/memory caps, read-only `/workspace/.git` mount, generation-guarded startup/cleanup, and automatic container removal.
- **Human-in-the-Loop (HITL) Approvals**: Server-verified, single-use, SHA-256 payload-bound approvals (`ApprovalRequestModel`) for dangerous file/command/GitHub tools and for remote branch push & PR creation.
- **Security Hardening & Ownership Isolation**: PBKDF2-SHA256 credential exchange (`POST /api/v1/auth/token`) with rate limiting and bounded admission control, short-lived HS256 Bearer JWTs, strict `owner_id` task/SSE scoping, and URL/SSRF/ref validation at both HTTP and service boundaries.

---

## 3. Architecture Overview

```mermaid
flowchart LR
    Client["Client / React Frontend"] -->|Bearer JWT + REST| API["FastAPI Routes (app/api/routes.py)"]
    Client -->|API Key| Auth["Auth Router & JWT Guard (app/api/auth.py)"]
    Client -->|Bearer JWT + GET /events| SSE["SSE Endpoint (app/api/sse.py)"]

    API -->|owner_id & validation| TM["TaskManagerService (app/services/task_service.py)"]
    Auth -->|PBKDF2 + HS256| Settings["Settings & Credentials (app/config/settings.py)"]
    SSE -->|Owner Check + Subscribe| Bus["EventBus (app/services/event_bus.py)"]
    Bus -->|Bounded Queue Frames| SSE

    TM -->|Persist & Atomic Locks| DB[("SQLite WAL DB: agent_tasks.db")]
    TM -->|Launch & Resume| Graph["LangGraph Workflow (app/graph/builder.py)"]

    Graph -->|Generate / Structured| LLM["GeminiLLMClient (app/llm/gemini.py)"]
    Graph -->|Analyze & Query| KS["KnowledgeService (app/knowledge/service.py)"]
    KS --> KDB[("Knowledge DB & OKF Exports")]

    Graph -->|Dispatch w/ allowed_categories| Reg["ToolRegistry & BaseTool"]
    Reg -->|Pending / Consumed Approval| DB
    Reg -->|Run Commands / Tests| SB["DockerSandbox / LocalSubprocessSandbox"]
    TM -->|HITL Approve / Reject| DB

    Graph -->|Validate, Commit, Push| Git["GitWorkspaceManager (app/repository/git_manager.py)"]
    Graph -->|Create PR| GH["GitHubManager (app/github/client.py)"]
    Graph -->|Publish TaskEvent| Bus
    TM -->|Publish TaskEvent| Bus
```

### Engineering Safeguards Implemented

- **Approval pause/resume state preservation**: `TaskModel.resumable_state_json` (with `StepModel` fallback) preserves coding loop state (`coding_last_interaction_id`, `coding_pending_messages`, `coding_unprocessed_tool_calls`, `coding_round_offset`, `paused_tool_call_id`), knowledge refresh counters, debug guidance, and PR metadata (`review_summary`, `commit_message`, `commit_sha`), routing resumptions directly to `coding` or `pull_request` via `_route_entry()`.
- **Task-scoped atomic approval resolution**: `TaskRepository.resolve_approval_request()` requires a non-empty `task_id` and executes a single conditional SQL `UPDATE ... WHERE id = :approval_id AND task_id = :task_id AND status = 'pending'`. `consume_approved_request()` verifies a stored `payload_hash` via `hmac.compare_digest` and atomically transitions `approved` -> `consumed`.
- **Sandbox cleanup and process-tree termination**: `DockerSandbox` enforces single-loop ownership, generation counters against startup/cleanup races, and `finally` cleanup across graph nodes and `resolve_approval()`. `LocalSubprocessSandbox` sends `SIGTERM` followed by `SIGKILL` to the owned POSIX process group so `SIGTERM`-ignoring descendants are reaped.
- **Workspace containment protections**: `WorkspaceService` enforces strict `task_id` formatting and canonical `is_relative_to(root)` checks. `DockerSandbox` validates `.git` with `os.lstat` and bind-mounts `/workspace/.git` read-only (`mode="ro"`). File editing tools block `.git` metadata paths, symlinks, and overwrite races (`O_EXCL` when unapproved).
- **Async offloading of blocking operations**: `GitWorkspaceManager` (`ainitialize_workspace`, `aget_status`, `aget_diff`, `acommit`, `apush`), `GitHubManager` (per-call `PyGithub` clients with HTTP timeouts via `asyncio.to_thread`), and `aget_sandbox()` / Docker cleanup run off the asyncio event loop with process-group termination on timeout or cancellation.
- **SQLite WAL and lifecycle management**: `app/database/session.py` configures file-backed SQLite with `PRAGMA journal_mode = WAL`, `PRAGMA synchronous = NORMAL`, `PRAGMA foreign_keys = ON`, and `PRAGMA busy_timeout = 5000`, plus thread-safe engine creation and serialized `dispose_db()`.
- **Service shutdown and request draining**: FastAPI `lifespan()` shields `TaskManagerService.shutdown(drain_workflows=True)` before `dispose_db()`. `TaskManagerService` guards workflow registration with `_runtime_guard`, rejects new launches with HTTP 503 (`ServiceShuttingDownError`), drains/cancels active workflow tasks, closes `GeminiLLMClient` once (`aclose()`), and closes `KnowledgeService`.
- **ToolRegistry category enforcement**: `ToolRegistry.dispatch()` accepts `allowed_categories` and blocks unpermitted tool categories before schema validation, approval row creation, or execution across `repository_analysis`, `coding`, `testing`, and resumed approval dispatch in `resolve_approval()`.
- **Human approval before remote push/PR operations**: `pull_request_node()` pauses for human approval (`action_type="pull_request"`) when targeting a live remote repository with `require_human_approval_for_destructive_actions=True`, deduplicates pending rows with `get_pending_approval_request()`, fails closed if `context.repository is None`, skips push/PR if rejected, and verifies the canonical payload hash `{repository_url, working_branch, base_branch, commit_sha}` on approval.
- **API request validation limits & error mapping**: `CreateTaskRequest` forbids unknown fields, validates repository URL syntax and Git refs, and caps `user_instruction` at `10,000` chars (`min_length=5`). `ApprovalDecisionRequest` forbids extra fields and caps `feedback` at `4,000` chars. `approve_task_action()` maps `ServiceShuttingDownError` and `SandboxUnavailableError` to HTTP `503` (`Retry-After: 5`) and approval-state `ValueError`s to HTTP `409` without exposing internal tracebacks.
- **Runtime data exclusion**: `.gitignore` excludes `.env`, `*.db`, `*.sqlite3`, `temp_workspaces/`, `agent_workspaces/`, and `/data/knowledge_okf/`.

---

## 4. Technology Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Web Framework** | FastAPI + Uvicorn | Async REST API, dependency-injected auth, lifespan management |
| **Validation & Settings** | Pydantic v2 + `pydantic-settings` | Strict DTO validation (`ConfigDict(extra="forbid")`), environment policy checks |
| **Orchestration** | LangGraph + `langchain-core` | Stateful graph compilation (`build_agent_graph`) and conditional routing |
| **LLM Providers** | `google-genai` (Gemini), `openai`, `MockLLMClient` | Async tool calling and structured Pydantic output generation |
| **Persistence** | SQLAlchemy 2 Async + `aiosqlite` (SQLite) | Task/step/tool/approval ORM tables + Core SQLite knowledge graph store |
| **Sandboxing** | Docker SDK for Python (`docker`) + POSIX subprocess | Isolated code/test execution containers and local fallback |
| **Git & GitHub** | `GitPython` + subprocess `git` CLI + `PyGithub` | Validated clone/branch/diff/commit/push and Pull Request automation |
| **Real-Time Events** | `EventBus` + `StreamingResponse` (`text/event-stream`) | Bounded pub/sub queue streaming to SSE clients |
| **Frontend (Scaffold)** | React 18, TypeScript, Vite 6, Tailwind CSS | Dashboard & task detail UI with `fetch`-based SSE parser (`frontend/`) |
| **Testing** | `pytest`, `pytest-asyncio`, `pytest-mock`, `httpx` | Unit and ASGI integration tests |

---

## 5. End-to-End Execution Pipeline

1. **Task Submission (`POST /api/v1/tasks`)**:
   - `require_auth` verifies the caller's Bearer JWT (`AuthenticatedPrincipal`).
   - `CreateTaskRequest` validates URL syntax, branch ref names (`validate_git_ref_name`), instruction length (`5..10,000`), and retry limit (`1..15`).
   - `validate_repository_target()` runs off the event loop (`asyncio.to_thread`) to enforce host allowlists, scheme rules, and SSRF IP checks before task creation.
   - `TaskManagerService.create_and_start_task()` re-validates inputs at the service boundary, allocates a contained workspace via `WorkspaceService`, persists the `TaskModel` (`status=pending`, `owner_id=principal.principal_id`), and registers the background `_execute_workflow()` task under `_runtime_guard`.
2. **Workspace Initialization**:
   - `GitWorkspaceManager.ainitialize_workspace()` clones the validated repository with hardened Git config/protocol/proxy settings and checks out `working_branch` (default `agent-fix/{task_id}`). On failure or cancellation, partial workspaces owned by that initialization attempt are cleaned up.
3. **Graph Execution (`build_agent_graph`)**:
   - `_route_entry()` starts fresh runs at `repository_analysis` (or resumes paused tasks at `coding` / `pull_request`).
   - Progress events (`TaskEvent`) publish to `global_event_bus` for SSE consumers.
4. **Completion or Pause**:
   - If `pending_approval` is emitted in `coding` or `pull_request`, `_execute_workflow()` persists `resumable_state` (and a `StepModel` knowledge snapshot when `knowledge_enabled=True`) and sets `status=paused_for_approval`.
   - On completion or terminal failure/cancellation, `TaskModel` is updated using `expected_statuses` guards and `WorkspaceService` / sandbox resources are cleaned up as configured.

---

## 6. LangGraph Workflow and Agent Orchestration

```mermaid
flowchart TD
    Start((START)) -->|_route_entry: fresh| RepoAnalysis["1. repository_analysis"]
    Start -->|_route_entry: resume w/ plan| Coding["3. coding"]
    Start -->|_route_entry: resume w/ PR decision| PullRequest["8. pull_request"]

    RepoAnalysis --> Planning["2. planning"]
    Planning --> Coding

    Coding -->|should_continue_coding: pending_approval| EndPause((END: PAUSED_FOR_APPROVAL))
    Coding -->|should_continue_coding: complete| Testing["4. testing"]

    Testing -->|should_continue_testing: passed| Review["6. review"]
    Testing -->|"should_continue_testing: failed & retry < max"| Debugging["5. debugging"]
    Testing -->|"should_continue_testing: max retries reached"| EndFail((END: FAILED))

    Debugging --> Coding
    Review --> Commit["7. commit"]
    Commit --> PullRequest
    PullRequest --> EndDone((END))
```

### Node Summary (`app/graph/nodes.py`)

| Node | Permitted Tool Categories (`allowed_categories`) | Primary Responsibility |
| :--- | :--- | :--- |
| `repository_analysis_node` | `ToolCategory.REPOSITORY` (legacy fallback) | Initializes/reuses `KnowledgeService` snapshot (`knowledge_enabled=True`) or discovers files/test command (`pytest`, `npm test`, `cargo test`, `go test`) |
| `planning_node` | None (LLM structured output) | Generates `AgentPlan` JSON via `llm_client.generate_structured()` using bounded architectural context |
| `coding_node` | All categories if snapshot active; excludes `ToolCategory.KNOWLEDGE` otherwise | Multi-round LLM tool loop (up to 10 rounds) executing tool batches and pausing cleanly on the first `requires_approval` gate |
| `testing_node` | `ToolCategory.EXECUTION` | Dispatches `run_tests` inside the sandbox and records `latest_test_passed` and `test_results` |
| `debugging_node` | None (LLM generation) | Analyzes failed test output and produces `debug_guidance`, incrementing `retry_count` |
| `review_node` | None (LLM generation) | Reviews `await git_manager.aget_diff()` (with optional targeted knowledge enrichment) and produces `review_summary` |
| `commit_node` | None (`GitWorkspaceManager`) | Commits workspace modifications via `await git_manager.acommit()` and records `commit_sha` |
| `pull_request_node` | None (`GitWorkspaceManager` + `GitHubManager`) | Gates live remote push/PR behind HITL approval (`action_type="pull_request"`), pushes via `apush()`, and creates PR (or dry-run) |

---

## 7. LLM Integration with Google Gemini

- **Factory (`app/llm/factory.py`)**: `get_llm_client()` instantiates `GeminiLLMClient` (default), `OpenAILLMClient`, or `MockLLMClient` based on `LLM_PROVIDER`.
- **Native Async SDK (`app/llm/gemini.py`)**:
  - Uses `google.genai.Client(api_key=..., http_options=types.HttpOptions(timeout=timeout_ms))` lazily initialized under `_client_init_lock`.
  - Both `generate()` and `generate_structured()` call `await client.aio.interactions.create(...)` with an overall request `deadline` (`loop.time() + self.timeout_seconds`) enforced across semaphore acquisition, SDK execution, and retry backoff.
- **Concurrency & Rate-Limit Handling**:
  - `_ensure_async_primitives()` binds an `asyncio.Semaphore(self.max_concurrency)` (default `8`) and `asyncio.Event` (`_drained_event`) to the active event loop.
  - Rate-limit errors (`429`, `RESOURCE_EXHAUSTED`, quota errors) trigger bounded retries (`gemini_max_retries=2`, `gemini_retry_delay_seconds=5.0`).
- **Lifecycle Integration**:
  - `TaskManagerService` holds a single `llm_client` instance for the application lifespan.
  - `GeminiLLMClient.aclose()` marks `_closing=True`, waits on `_drained_event` until `_active_requests == 0`, clears `self._client`, and awaits `aio.aclose()`. New calls after closing raise `RuntimeError("GeminiLLMClient is closing or closed")`.

---

## 8. Knowledge Retrieval and SQLite Knowledge Graph

Implemented in `app/knowledge/` and `app/repository_scanner/`:

- **Scanner & Builder**: Discovers files safely (`discover_files`, symlink/size/binary guards), extracts Python AST symbols/imports, detects frameworks and configurations, links related tests, and validates graph invariants before persistence.
- **Independent Storage (`app/knowledge/db_schema.py`, `sqlite_store.py`, `okf_serializer.py`)**:
  - Separate SQLite schema (`knowledge.db`) containing `repository_snapshots`, `discovered_files`, `file_fingerprints`, `knowledge_nodes`, `knowledge_edges`, `import_resolutions`, and `generated_annotations`.
  - Exports snapshots to `.okf` files under `knowledge_okf_root` (`./data/knowledge_okf`, validated never to sit inside `workspaces_root`).
- **Freshness & Snapshot Reuse**:
  - `TaskManagerService` manages the `KnowledgeService` runtime on a single event loop (`startup_knowledge_runtime()` / `shutdown_knowledge_runtime()`).
  - Snapshots are content-fingerprinted (`SHA-256`) and checked before reuse or approval resumption (`verify_snapshot_freshness`).
- **Budgeted Knowledge Tools (`app/tools/knowledge_tools.py`)**:
  - `get_repo_architecture`, `inspect_module_knowledge`, `find_symbols`, and `find_related_tests` are hidden unless an active verified snapshot exists, and queries are capped by `knowledge_query_timeout_seconds` and `knowledge_tool_max_chars`.

---

## 9. Sandbox Execution Architecture

- **Selection & Fail-Closed Policy (`app/sandbox/factory.py`)**:
  - `get_sandbox()` / `aget_sandbox()` probes the Docker daemon (`is_docker_available()`, 5s timeout) when `require_docker_sandbox=True`.
  - Outside `app_env="development"`, Docker is mandatory (`Settings._validate_sandbox_settings()`); if Docker is unavailable, `SandboxUnavailableError` is raised rather than falling back to local execution.
  - Local fallback (`LocalSubprocessSandbox`) can only be enabled when `app_env="development"` and `allow_local_sandbox_fallback=True`.
- **Docker Hardening (`app/sandbox/docker.py`)**:
  - Runs ephemeral containers from `docker_sandbox_image` (`python:3.12-slim`) with `cap_drop=["ALL"]`, `security_opt=["no-new-privileges:true"]`, `pids_limit=256`, `mem_limit`, and `nano_cpus`.
  - Mounts the task workspace at `/workspace` (`rw`) and, when `.git` is verified as a real directory (not a symlink), bind-mounts `/workspace/.git` read-only (`mode="ro"`).
  - Enforces single-loop ownership, generation counters to prevent startup/cleanup races, and `finally` cleanup (`container.remove(force=True)`).
- **Local Fallback (`app/sandbox/local.py`) & Command Policies (`app/sandbox/policies.py`)**:
  - `validate_command_safety()` blocks dangerous patterns; `sanitize_environment()` strips sensitive host secrets.
  - POSIX runs execute inside an isolated process group (`start_new_session=True`), terminated with `SIGTERM` + grace period + `SIGKILL` on the process group on timeout or cancellation.
  - `RunTestsTool` parses known safe test runners (`pytest`, `npm test`, `cargo test`, `go test`, `unittest`) into argument arrays without shell execution, requiring human approval for custom commands.

---

## 10. Human-in-the-Loop Approval and Pause/Resume Mechanism

```mermaid
sequenceDiagram
    participant Client
    participant API as FastAPI (/approve)
    participant Svc as TaskManagerService
    participant Repo as TaskRepository (SQLite)
    participant Graph as LangGraph / ToolRegistry

    Graph->>Repo: Create PENDING approval w/ canonical payload_hash
    Graph-->>Svc: Return pending_approval + pause state
    Svc->>Repo: Persist PAUSED_FOR_APPROVAL + resumable_state_json (+ StepModel snapshot)
    Client->>API: POST /tasks/{id}/approve?approval_id=...
    API->>Svc: resolve_approval(task_id, approval_id, approved, owner_id)
    Svc->>Svc: Validate paused_tool_call_id & pre-acquire sandbox (if tool needed)
    Svc->>Repo: Atomic resolve_approval_request(approval_id, task_id, PENDING -> APPROVED/REJECTED)
    alt Tool Execution (approved=True)
        Svc->>Graph: tool_registry.dispatch(..., approved_approval_id, allowed_categories)
        Graph->>Repo: Atomic consume_approved_request(id, task_id, tool_name, payload_hash)
    else Pull Request (approved=True)
        Svc->>Repo: Atomic consume_approved_request(id, task_id, "pull_request", pr_payload_hash)
    end
    Svc->>Graph: Resume at coding or pull_request via _route_entry()
```

1. **Tool & PR Approval Gates**:
   - `ToolRegistry.dispatch()` checks `tool.requires_approval(validated_args, context)` (when `require_human_approval_for_destructive_actions=True`), persists an `ApprovalRequestModel` with `canonical_payload_hash(canonical_payload)`, and pauses execution.
   - `BaseTool.execute()` independently fails closed unless `approved_approval_id` passes `repo.consume_approved_request(...)` inside the tool execution boundary.
   - `pull_request_node()` creates/reuses a `PENDING` `pull_request` approval bound to `canonical_payload_hash({repository_url, working_branch, base_branch, commit_sha})` before any remote `apush()` or PR creation.
2. **State Persistence & Resumption**:
   - `_execute_workflow()` persists `_build_pause_resumable_state(final_state)` in `TaskModel.resumable_state_json` (and creates a `StepModel` snapshot when `knowledge_enabled=True`).
   - `resolve_approval()` validates `paused_tool_call_id` for non-PR approvals before mutating DB state or acquiring a sandbox, executes/rejects the gated tool using `allowed_categories` matching `coding_node`, and launches `_execute_workflow(..., is_resumption=True)`.
   - On rejection (`approved=False`), tool approvals record a tool rejection message for the LLM to adapt; `pull_request` rejections skip remote push/PR and complete locally (`pull_request_url=None`).

---

## 11. Authentication, Authorization, and API Security

Implemented in `app/api/auth.py` and `app/config/settings.py`:

- **Credential Exchange (`POST /api/v1/auth/token`)**:
  - Verifies provisioned API keys (`SecretStr`, max 1024 chars) against PBKDF2-SHA256 hashes (`600,000` default iterations, 16-byte+ salt, constant-time `hmac.compare_digest`, checking all credentials without early exit).
  - Offloaded to a 4-worker `ThreadPoolExecutor` guarded by `AuthAdmissionController` (`max_inflight=4`, returns HTTP `503` when saturated) and IP-keyed `CredentialRateLimiter` (returns HTTP `429` with `Retry-After`).
- **HS256 Access Tokens**:
  - `issue_access_token()` / `verify_access_token()` enforce `alg == "HS256"`, exact header keys (`alg`, `typ`), required claims (`sub`, `adm`, `typ`, `iat`, `exp`, `jti`), `sub != "legacy"`, `exp - iat <= min(auth_token_ttl_seconds, 3600)`, and key length >= 32 bytes.
- **Ownership Enforcement & Legacy Isolation**:
  - All `/api/v1/tasks*` REST and SSE routes inject `AuthenticatedPrincipal = Depends(require_auth)`.
  - Tasks are bound to `owner_id = principal.principal_id` (client overrides rejected). Queries and mutations require `owner_id` match unless `principal.is_admin=True`. Pre-migration legacy rows (`owner_id='legacy'`) are inaccessible to normal principals (`"legacy"` is rejected as a `principal_id`), and nonexistent/unowned tasks return `404` consistently.
- **Development Bypass Guard**: `auth_enabled=False` is rejected outside `app_env="development"`; when enabled in development, requests authenticate as non-admin `dev-local`.

---

## 12. FastAPI REST API Documentation

All endpoints under `/api/v1/tasks*` require `Authorization: Bearer <access_token>` (unless `AUTH_ENABLED=false` in `APP_ENV=development`).

| Method | Path | Summary | Auth | Success Status | Error Statuses |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `GET` | `/` | Root welcome payload and docs/health URLs | Public | `200` | — |
| `GET` | `/health` | Basic service liveness status (`status`, `app_name`, `env`, `version`) | Public | `200` | — |
| `POST` | `/api/v1/auth/token` | Exchange provisioned `api_key` for short-lived Bearer JWT | API Key | `200` | `401`, `422`, `429`, `503` |
| `POST` | `/api/v1/tasks` | Validate repo/refs, create task, launch background workflow | Bearer JWT | `201` | `400`, `401`, `422`, `500`, `503` |
| `GET` | `/api/v1/tasks` | List owned tasks (`limit` 1..100, `offset` >= 0; all tasks if admin) | Bearer JWT | `200` | `401`, `422` |
| `GET` | `/api/v1/tasks/{task_id}` | Get high-level `TaskResponse` summary | Bearer JWT | `200` | `401`, `404` |
| `GET` | `/api/v1/tasks/{task_id}/detail` | Get `TaskDetailResponse` (tools, modified files, tests, pending approval) | Bearer JWT | `200` | `401`, `404` |
| `GET` | `/api/v1/tasks/{task_id}/diff` | Get unified git diff against `base_branch` | Bearer JWT | `200` | `401`, `404` |
| `POST` | `/api/v1/tasks/{task_id}/approve` | Approve/reject paused action (`?approval_id=...`) | Bearer JWT | `200` | `401`, `404`, `409`, `422`, `503` |
| `POST` | `/api/v1/tasks/{task_id}/cancel` | Cancel pending/running/paused task | Bearer JWT | `200` | `401`, `404` |
| `GET` | `/api/v1/tasks/{task_id}/events` | Stream `TaskEvent` JSON frames via SSE | Bearer JWT | `200` | `401`, `404`, `503` |

---

## 13. SSE-Based Real-Time Task Updates

- **Endpoint (`GET /api/v1/tasks/{task_id}/events`, `app/api/sse.py`)**:
  - Authenticates the caller via `require_auth` and verifies ownership (`repo.get_task_for_owner(...)`) **before** registering an `EventBus` subscription, returning `404` on unowned or missing tasks.
- **Bounded Pub/Sub (`app/services/event_bus.py`)**:
  - Enforces `DEFAULT_MAX_SUBSCRIBERS_PER_TASK = 16`, `DEFAULT_MAX_TOTAL_SUBSCRIBERS = 256` (returning HTTP `503` with `Retry-After: 1` when exceeded), and per-subscriber queue depth `DEFAULT_MAX_QUEUE_SIZE = 256`.
  - Non-blocking `publish()` drops the oldest queued event on full slow-consumer queues without stalling background workflows, emits keepalive comments (`: keepalive\n\n`) every 15 seconds, and unsubscribes deterministically in `stream_from_queue()`'s `finally` block.
- **Client Streaming**: Uses `fetch()` with `Authorization: Bearer <token>` in headers (`frontend/src/api/tasks.ts`), never placing JWTs in URLs or query parameters.

---

## 14. Git and GitHub Integration

Implemented in `app/repository/git_manager.py` and `app/github/client.py`:

- **Repository Target & SSRF Validation**:
  - Rejects implicit `os.path.exists` local-path detection and `file://` / SCP-style URLs.
  - Local repositories require `allow_local_git_repositories=True` (forbidden in `production`) and strict canonical containment under `allowed_local_git_roots` with `lstat` symlink checks.
  - Remote URLs must use `https://` (or `http://` if `allow_http_git_urls=True`, forbidden in `production`), disallow embedded credentials/queries/fragments, enforce `allowed_git_hosts` (unless `allow_arbitrary_git_hosts=True`, which requires `git_egress_proxy_url` in `production`), and resolve DNS against prohibited loopback/private/link-local/reserved IP ranges before clone.
- **Hardened Git Execution**:
  - Uses isolated `GIT_*` environment variables, empty `init.templateDir`, `--no-ext-diff`, `--no-textconv`, `protocol.allow=never` (allowing only `https`), `http.followRedirects=false`, `submodule.recurse=false`, `core.hooksPath=/dev/null`, and `core.fsmonitor=false`.
  - Parses and validates `.git/config` via `O_NOFOLLOW` + `os.fstat` (rejecting includes, hooks, proxies, and symlinks) before running host Git operations.
  - Scrubs Basic auth credentials from logs and error messages.
- **GitHub Pull Requests (`GitHubManager`)**:
  - Offloads `PyGithub` calls via `asyncio.to_thread()` with per-call client instances (`timeout_seconds=30`). Supports dry-run mode when `github_token` is unset or the repo is not a remote URL.

---

## 15. Error Handling, Lifecycle Management, and Concurrency Safeguards

- **FastAPI Lifespan (`app/main.py`)**:
  - Startup binds `KnowledgeService` runtime to the running loop, initializes SQLite tables/WAL/migrations (`init_db()`), and recovers any orphaned `pending`/`running` tasks left from prior crashes as `failed`.
  - Shutdown shields `svc.shutdown(drain_workflows=True)` until completion even if the lifespan task is cancelled, then shields `dispose_db()`.
- **TaskManagerService Coordination (`app/services/task_service.py`)**:
  - Uses `self._runtime_guard` (`threading.RLock`) to synchronize `_shutting_down`, `_active_tasks` registration, and shared `_shutdown_task` creation, raising `ServiceShuttingDownError` (HTTP `503`) if task creation or approval resumption races with shutdown.
  - Serializes per-task approval resolution via `_approval_in_progress` and atomic DB transitions; recovers stranded `PAUSED_FOR_APPROVAL` tasks to `CANCELLED`/`FAILED` if sandbox/scheduling fails after committing an approval decision.
- **SQLite Concurrency (`app/database/session.py`, `repository.py`)**:
  - Configures file-backed SQLite with `WAL`, `busy_timeout = 5000`, `foreign_keys = ON`, and `synchronous = NORMAL`.
  - Uses conditional `UPDATE` statements (`expected_statuses`) on `update_task_phase()` and `pause_task_for_approval()` to prevent stale background state overwrites.

---

## 16. Project Directory Structure

```text
AI-Software-Engineer-Agent/
├── app/
│   ├── main.py                         # FastAPI factory, lifespan, CORS, /health
│   ├── config/settings.py              # Pydantic Settings & environment policy validators
│   ├── api/
│   │   ├── auth.py                     # PBKDF2 /token endpoint & HS256 JWT require_auth
│   │   ├── routes.py                   # /api/v1/tasks* REST endpoints
│   │   └── sse.py                      # /api/v1/tasks/{task_id}/events SSE handler
│   ├── agents/
│   │   ├── prompts.py                  # System prompts (coder, debugger, reviewer)
│   │   └── schemas.py                  # Structured output schemas
│   ├── database/
│   │   ├── session.py                  # AsyncEngine, WAL/pragmas, migrations, dispose_db
│   │   └── repository.py               # TaskRepository CRUD & atomic approval/phase guards
│   ├── github/client.py                # GitHubManager (async-offloaded PyGithub wrapper)
│   ├── graph/
│   │   ├── state.py                    # GraphState TypedDict
│   │   ├── builder.py                  # StateGraph compilation & _route_entry
│   │   ├── edges.py                    # should_continue_coding & should_continue_testing
│   │   └── nodes.py                    # 8 workflow nodes + tool batching & PR gate
│   ├── knowledge/                      # M2C/M2F SQLite knowledge graph, builder, OKF, service
│   ├── llm/                            # BaseLLMClient, factory, Gemini, OpenAI, Mock clients
│   ├── models/                         # SQLAlchemy ORM models, enums, Pydantic DTOs & state
│   ├── repository/git_manager.py       # Hardened GitWorkspaceManager & URL/ref validators
│   ├── repository_scanner/             # Safe file discovery, Python AST & config analyzers
│   ├── sandbox/                        # BaseSandbox, factory, DockerSandbox, Local, policies
│   ├── services/
│   │   ├── task_service.py             # TaskManagerService orchestration & lifecycle
│   │   ├── event_bus.py                # Bounded EventBus for SSE
│   │   └── workspace_service.py        # Contained workspace path allocation & cleanup
│   └── tools/                          # BaseTool, ToolRegistry & 19 categorized tools
├── frontend/                           # React + Vite + Tailwind CSS dashboard UI & typed API client
├── tests/
│   ├── conftest.py                     # Shared fixtures & DB isolation
│   ├── unit/                           # Unit suites (auth, config, db, llm, sandbox, tools, git, knowledge, lifecycle, sse)
│   └── integration/test_api.py         # ASGI REST API & ownership/validation tests
├── .env.example
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## 17. Installation and Local Setup

**Prerequisites**: Python `>= 3.11` (project developed/tested on Python 3.12), `git`, Docker (required outside `development` fallback mode), and Node.js/npm (optional, for `frontend/`).

```bash
# 1. Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install Python dependencies
pip install -r requirements.txt
# Note: app/api/auth.py also imports PyJWT (`jwt`), pydantic, fastapi, etc.
# Ensure PyJWT is present if installing strictly from requirements.txt:
pip install "PyJWT>=2.8.0"
```

---

## 18. Environment Variables and Configuration

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

Key settings defined in `app/config/settings.py`:

| Variable | Default | Notes |
| :--- | :--- | :--- |
| `APP_ENV` | `"development"` | `"development"`, `"testing"`, or `"production"` |
| `DEBUG` | `true` | Must be `false` when `APP_ENV=production` |
| `HOST` / `PORT` | `"0.0.0.0"` / `8000` | Server bind host and port |
| `LLM_PROVIDER` | `"gemini"` | `"gemini"`, `"openai"`, `"mock"` (`get_llm_client`) |
| `GEMINI_API_KEY` | `None` | Google Gemini API key |
| `GEMINI_MODEL` | `"gemini-2.5-pro"` | Default Gemini model (`GeminiLLMClient` also falls back to `gemini-3.6-flash` if unset) |
| `LLM_TIMEOUT_SECONDS` | `60` | Positive total deadline (seconds) per LLM request including retries |
| `GEMINI_MAX_CONCURRENCY` | `8` | Max concurrent async Gemini calls (`> 0`) |
| `GEMINI_MAX_RETRIES` / `GEMINI_RETRY_DELAY_SECONDS` | `2` / `5.0` | Rate-limit retry settings |
| `DATABASE_URL` | `"sqlite+aiosqlite:///./data/agent_tasks.db"` | Main task/approval async SQLite database |
| `WORKSPACES_ROOT` | `"./temp_workspaces"` | Isolated parent directory for task clones |
| `REQUIRE_DOCKER_SANDBOX` | `true` | Cannot be `false` outside `APP_ENV=development` |
| `ALLOW_LOCAL_SANDBOX_FALLBACK` | `false` | Local fallback allowed only when `APP_ENV=development` |
| `REQUIRE_HUMAN_APPROVAL_FOR_DESTRUCTIVE_ACTIONS` | `true` | Gates destructive tools and live remote PR push/creation |
| `DOCKER_SANDBOX_IMAGE` / `SANDBOX_EXECUTION_TIMEOUT_SECONDS` | `"python:3.12-slim"` / `120` | Sandbox container image and command timeout |
| `SANDBOX_MEMORY_LIMIT` / `SANDBOX_CPU_LIMIT` | `"2g"` / `2.0` | Container resource caps (`pids_limit=256`) |
| `KNOWLEDGE_ENABLED` | `true` | Enables SQLite knowledge graph & OKF export |
| `KNOWLEDGE_DATABASE_URL` / `KNOWLEDGE_OKF_ROOT` | `"sqlite+aiosqlite:///./data/knowledge.db"` / `"./data/knowledge_okf"` | Knowledge store paths (must not sit inside `WORKSPACES_ROOT`) |
| `AUTH_ENABLED` | `true` | Can only be `false` when `APP_ENV=development` (`dev-local` principal) |
| `AUTH_SECRET_KEY` | `None` | HS256 signing secret (`>= 32` UTF-8 bytes required for issuing tokens & `production`) |
| `API_CREDENTIALS` | `[]` | JSON list of `ProvisionedCredential` objects (`principal_id`, `secret_hash` in `pbkdf2_sha256$<iter>$<salt>$<digest>`, `is_admin`) |
| `AUTH_TOKEN_TTL_SECONDS` | `1800` | JWT TTL in seconds (`60..3600`) |
| `CORS_ALLOWED_ORIGINS` / `CORS_ALLOW_CREDENTIALS` | localhost ports `5173`/`3000`, `false` | Wildcard `"*"` forbidden with credentials or in `production` |
| `GITHUB_TOKEN` | `None` | Enables authenticated `git push` and GitHub PR creation (dry-run when unset) |
| `ALLOWED_GIT_HOSTS` | `["github.com"]` | Validated multi-label DNS hostnames (`*` and IP literals forbidden) |
| `ALLOW_LOCAL_GIT_REPOSITORIES` / `ALLOWED_LOCAL_GIT_ROOTS` | `false` / `[]` | Local clones disabled by default and forbidden in `production` |
| `ALLOW_HTTP_GIT_URLS` / `GIT_FOLLOW_REDIRECTS` | `false` / `false` | `http://` forbidden in `production`; Git HTTP redirects always forbidden |
| `ALLOW_ARBITRARY_GIT_HOSTS` / `GIT_EGRESS_PROXY_URL` | `false` / `None` | Arbitrary hosts in `production` require `GIT_EGRESS_PROXY_URL` |

---

## 19. Running the Application

### Backend Server

```bash
./.venv/bin/uvicorn app.main:app \
  --host 0.0.0.0 \
  --port 8000 \
  --reload \
  --reload-dir app \
  --reload-exclude "temp_workspaces*"
```

- Health check: `http://localhost:8000/health`
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

> For local UI exploration without generating `API_CREDENTIALS` / `AUTH_SECRET_KEY`, set `APP_ENV=development` and `AUTH_ENABLED=false` (never use in production). For local Docker-less development, also set `ALLOW_LOCAL_SANDBOX_FALLBACK=true` explicitly.

### Frontend Development Server (Optional)

```bash
cd frontend
npm install
npm run dev
```

Serves the Vite dev server on `http://localhost:5173` (pointing at `VITE_API_BASE_URL` or `http://localhost:8000`).

---

## 20. Running Tests

Run the unit and integration test suite:

```bash
./.venv/bin/python -m pytest tests/unit tests/integration -v --tb=short
```

On macOS with Docker/Colima, container bind-mounts must sit under a shared path under `$HOME` rather than `/private/var/folders/...`; pass `--basetemp`:

```bash
mkdir -p "$HOME/.cache/pytest-docker"
./.venv/bin/python -m pytest tests/unit tests/integration -v --tb=short --basetemp="$HOME/.cache/pytest-docker"
```

Run focused subsets:

```bash
./.venv/bin/python -m pytest tests/integration/test_api.py tests/unit/test_models.py -v --tb=short
./.venv/bin/python -m pytest tests/unit/test_tools.py tests/unit/test_github.py tests/unit/test_task_service_knowledge_lifecycle.py -k "test_h6_" -v --tb=short
```

---

## 21. API Usage Examples

### 1. Exchange Provisioned API Key for a Bearer JWT

```bash
curl -X POST http://localhost:8000/api/v1/auth/token \
  -H "Content-Type: application/json" \
  -d '{"api_key": "<PROVISIONED_API_KEY>"}'
```

Response (`200 OK`):

```json
{
  "access_token": "<HS256_JWT>",
  "token_type": "bearer",
  "expires_in": 1800,
  "principal_id": "alice"
}
```

### 2. Create a Task

```bash
curl -X POST http://localhost:8000/api/v1/tasks \
  -H "Authorization: Bearer <HS256_JWT>" \
  -H "Content-Type: application/json" \
  -d '{
    "repository_url": "https://github.com/octocat/Hello-World.git",
    "user_instruction": "Add input validation to the health endpoint and write unit tests.",
    "base_branch": "main",
    "max_retries": 5
  }'
```

Response (`201 Created`):

```json
{
  "id": "a1b2c3d4",
  "owner_id": "alice",
  "repository_url": "https://github.com/octocat/Hello-World.git",
  "user_instruction": "Add input validation to the health endpoint and write unit tests.",
  "status": "pending",
  "current_phase": "initialized",
  "base_branch": "main",
  "working_branch": "agent-fix/a1b2c3d4",
  "commit_sha": null,
  "pull_request_url": null,
  "plan": null,
  "retry_count": 0,
  "created_at": "2026-12-14T18:30:00Z",
  "updated_at": "2026-12-14T18:30:00Z",
  "error_message": null
}
```

### 3. Stream Live Events (SSE)

```bash
curl -N -H "Authorization: Bearer <HS256_JWT>" \
  -H "Accept: text/event-stream" \
  http://localhost:8000/api/v1/tasks/a1b2c3d4/events
```

### 4. Inspect Task Diff and Detail

```bash
curl -H "Authorization: Bearer <HS256_JWT>" \
  http://localhost:8000/api/v1/tasks/a1b2c3d4/detail

curl -H "Authorization: Bearer <HS256_JWT>" \
  http://localhost:8000/api/v1/tasks/a1b2c3d4/diff
```

### 5. Approve or Reject a Paused Action

```bash
curl -X POST "http://localhost:8000/api/v1/tasks/a1b2c3d4/approve?approval_id=appr_a1b2c3d4_pull_request_12ab34cd" \
  -H "Authorization: Bearer <HS256_JWT>" \
  -H "Content-Type: application/json" \
  -d '{
    "approved": true,
    "feedback": "Verified diff and ready to push."
  }'
```

Response (`200 OK`):

```json
{
  "task_id": "a1b2c3d4",
  "approval_id": "appr_a1b2c3d4_pull_request_12ab34cd",
  "status": "approved"
}
```

---

## 22. Current Limitations and Future Improvements

- **Frontend Auth UI Integration**: `frontend/src/api/client.ts` provides `setAccessToken()` for in-memory Bearer auth, but the React dashboard UI does not yet provide a credential input / login modal calling `POST /api/v1/auth/token`. Live browser testing against an auth-enabled backend requires adding that UI flow (or running locally with `APP_ENV=development` and `AUTH_ENABLED=false`).
- **Deployment Artifacts**: No `Dockerfile` or `docker-compose.yml` is included in the repository root yet for containerized backend + reverse-proxy deployment.
- **HTTP Security Headers & OpenAPI Toggle**: Security response headers (`X-Content-Type-Options`, `X-Frame-Options`, `Cache-Control: no-store` on `/auth/token`) and disabling `/docs` / `/redoc` in `APP_ENV=production` are recommended before public internet exposure.
- **Multi-Worker Scaling**: SQLite storage (`aiosqlite`) and the in-memory `EventBus` / `CredentialRateLimiter` assume a single backend worker process (`uvicorn` without `--workers > 1`). Scaling to multiple replicas would require PostgreSQL, a shared pub/sub broker (e.g., Redis), and distributed rate limiting.
- **Third-Party Key Wrapping**: `auth_secret_key` uses Pydantic `SecretStr`, whereas `gemini_api_key`, `openai_api_key`, and `github_token` in `Settings` are currently plain strings.
- **Health Endpoint**: `GET /health` currently returns static process liveness metadata without probing SQLite or Docker daemon readiness.
