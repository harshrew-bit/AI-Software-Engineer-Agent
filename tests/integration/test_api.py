"""Integration tests for FastAPI REST API endpoints."""

import asyncio
from typing import Dict, List
from pydantic import SecretStr
import pytest
from httpx import ASGITransport, AsyncClient

from app.api.auth import hash_api_credential, issue_access_token, AuthenticatedPrincipal
from app.api.routes import task_service
from app.config.settings import ProvisionedCredential
from app.database.session import init_db
from app.llm.mock import MockLLMClient
from app.main import app
from app.agents.schemas import PlanGenerationOutput, ReviewSummaryOutput
from app.models.state import PlanStep
from app.services.workspace_service import WorkspaceService
import app.database.session as db_session


@pytest.fixture(autouse=True)
async def setup_test_app(tmp_path):
    """Ensure database schema is created and isolate task_service per test."""
    db_session._engine = None
    db_session._session_factory = None
    await init_db()

    mock_llm = MockLLMClient(default_response="Mocked API LLM Response")
    mock_llm.set_structured_response(
        "PlanGenerationOutput",
        PlanGenerationOutput(
            objective="Add health check endpoint",
            architecture_overview="Create endpoint in main.py",
            steps=[PlanStep(step_id=1, title="Create health", description="Add endpoint")],
        ),
    )
    mock_llm.set_structured_response(
        "ReviewSummaryOutput",
        ReviewSummaryOutput(
            summary="Added health check endpoint",
            commit_message="feat: add health check endpoint",
            is_ready_for_commit=True,
        ),
    )

    orig_llm = task_service.llm_client
    orig_settings = task_service.settings
    orig_app_settings = getattr(app.state, "settings", None)
    orig_workspace_service = task_service.workspace_service
    orig_execute_workflow = task_service._execute_workflow
    pre_existing_tasks: Dict[str, asyncio.Task] = dict(task_service._active_tasks)
    pre_existing_ids = {id(t) for t in pre_existing_tasks.values()}
    tracked_tasks: List[asyncio.Task] = []

    async def _tracked_execute_workflow(*args, **kwargs):
        cur = asyncio.current_task()
        if cur is not None and id(cur) not in pre_existing_ids:
            tracked_tasks.append(cur)
        return await orig_execute_workflow(*args, **kwargs)

    isolated_workspaces = tmp_path / "workspaces"
    test_auth_settings = orig_settings.model_copy(
        update={
            "app_env": "testing",
            "debug": False,
            "workspaces_root": isolated_workspaces,
            "knowledge_database_url": f"sqlite+aiosqlite:///{tmp_path / 'knowledge.db'}",
            "knowledge_okf_root": tmp_path / "knowledge_okf",
            "auth_enabled": True,
            "auth_secret_key": SecretStr("api-test-secret-0123456789abcdef0123456789abcdef"),
            "api_credentials": [
                ProvisionedCredential(
                    principal_id="alice",
                    secret_hash=hash_api_credential("alice-api-key", iterations=100_000),
                    is_admin=False,
                ),
                ProvisionedCredential(
                    principal_id="bob",
                    secret_hash=hash_api_credential("bob-api-key", iterations=100_000),
                    is_admin=False,
                ),
            ],
        }
    )
    task_service.llm_client = mock_llm
    task_service.settings = test_auth_settings
    app.state.settings = test_auth_settings
    task_service.workspace_service = WorkspaceService(root_dir=isolated_workspaces)
    task_service._execute_workflow = _tracked_execute_workflow  # type: ignore[method-assign]

    try:
        yield
    finally:
        task_errors: List[BaseException] = []
        try:
            for tid, bg_task in list(task_service._active_tasks.items()):
                if pre_existing_tasks.get(tid) is not bg_task and id(bg_task) not in pre_existing_ids:
                    tracked_tasks.append(bg_task)

            unique_tasks: List[asyncio.Task] = []
            seen_task_ids = set(pre_existing_ids)
            for bg_task in tracked_tasks:
                obj_id = id(bg_task)
                if obj_id not in seen_task_ids:
                    seen_task_ids.add(obj_id)
                    unique_tasks.append(bg_task)

            for bg_task in unique_tasks:
                if not bg_task.done():
                    bg_task.cancel()

            if unique_tasks:
                results = await asyncio.gather(*unique_tasks, return_exceptions=True)
                for res in results:
                    if isinstance(res, BaseException) and not isinstance(res, asyncio.CancelledError):
                        task_errors.append(res)
        finally:
            task_service._execute_workflow = orig_execute_workflow  # type: ignore[method-assign]
            task_service.workspace_service = orig_workspace_service
            task_service.settings = orig_settings
            app.state.settings = orig_app_settings
            task_service.llm_client = orig_llm

        try:
            await task_service.shutdown_knowledge_runtime()
        except BaseException as shutdown_exc:
            for err in task_errors:
                try:
                    shutdown_exc.add_note(f"Test background task error: {err!r}")
                except Exception:
                    pass
            raise

        if task_errors:
            raise task_errors[0]


def _auth_headers(principal_id: str = "alice", is_admin: bool = False) -> Dict[str, str]:
    token, _ = issue_access_token(
        AuthenticatedPrincipal(principal_id=principal_id, is_admin=is_admin),
        app.state.settings,
    )
    return {"Authorization": f"Bearer {token}"}


@pytest.mark.asyncio
async def test_health_and_root_endpoints():
    """Verify system health check and root endpoints."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Health check
        resp = await client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "healthy"

        # 2. Root index
        root_resp = await client.get("/")
        assert root_resp.status_code == 200
        assert "Welcome to" in root_resp.json()["message"]


@pytest.mark.asyncio
async def test_task_creation_and_retrieval(tmp_path):
    """Verify task creation, list, and detail API endpoints."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Create Task
        payload = {
            "repository_url": "https://github.com/example/api-demo",
            "user_instruction": "Add health check endpoint to FastAPI app",
            "base_branch": "main",
            "max_retries": 3,
        }
        create_resp = await client.post("/api/v1/tasks", json=payload, headers=_auth_headers())
        assert create_resp.status_code == 201
        task_data = create_resp.json()
        task_id = task_data["id"]
        assert task_data["owner_id"] == "alice"
        assert task_data["user_instruction"] == payload["user_instruction"]
        assert task_data["status"] in ("pending", "running", "completed")

        # 2. List Tasks
        list_resp = await client.get("/api/v1/tasks", headers=_auth_headers())
        assert list_resp.status_code == 200
        tasks = list_resp.json()
        assert len(tasks) >= 1
        assert any(t["id"] == task_id for t in tasks)

        # 3. Get Task Status
        get_resp = await client.get(f"/api/v1/tasks/{task_id}", headers=_auth_headers())
        assert get_resp.status_code == 200
        assert get_resp.json()["id"] == task_id

        # 4. Get Task Detail
        detail_resp = await client.get(f"/api/v1/tasks/{task_id}/detail", headers=_auth_headers())
        assert detail_resp.status_code == 200
        assert detail_resp.json()["id"] == task_id

        # 5. Get Task Diff
        diff_resp = await client.get(f"/api/v1/tasks/{task_id}/diff", headers=_auth_headers())
        assert diff_resp.status_code == 200
        assert "diff" in diff_resp.json()

        # 6. Cancel Task
        cancel_resp = await client.post(f"/api/v1/tasks/{task_id}/cancel", headers=_auth_headers())
        assert cancel_resp.status_code == 200
        assert cancel_resp.json()["cancelled"] is True


@pytest.mark.asyncio
async def test_non_existent_task_returns_404():
    """Verify 404 behavior for non-existent tasks."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/api/v1/tasks/task_does_not_exist", headers=_auth_headers())
        assert resp.status_code == 404
        diff_resp = await client.get("/api/v1/tasks/task_does_not_exist/diff", headers=_auth_headers())
        assert diff_resp.status_code == 404
        cancel_resp = await client.post("/api/v1/tasks/task_does_not_exist/cancel", headers=_auth_headers())
        assert cancel_resp.status_code == 404


@pytest.mark.asyncio
async def test_get_task_detail_with_stored_test_results():
    """Verify GET /tasks/{task_id}/detail parses stored test_results_json without 500 ValidationError."""
    import uuid
    from app.database.session import get_session_factory
    from app.database.repository import TaskRepository
    from app.models.enums import TaskStatus, WorkflowPhase

    test_task_id = f"task_detail_{uuid.uuid4().hex[:8]}"

    session_factory = get_session_factory()
    async with session_factory() as session:
        repo = TaskRepository(session)
        await repo.create_task(
            task_id=test_task_id,
            owner_id="alice",
            repository_url="https://github.com/example/test-detail",
            user_instruction="Test detail serialization",
            workspace_path="/tmp/test_detail",
        )
        # Store test results containing both successful and failed records in legacy structure
        stored_results = [
            {
                "command": "pytest -v",
                "is_success": True,
                "output": "1 passed in 0.05s",
                "exit_code": 0,
                "metadata": {
                    "passed": 1,
                    "failed": 0,
                    "errors": 0,
                    "total": 1,
                    "is_success": True,
                },
            },
            {
                "command": "pytest -v tests/test_extra.py",
                "result": {
                    "is_success": False,
                    "stdout": "1 failed in 0.02s",
                    "exit_code": 1,
                    "total_tests": 1,
                    "failures": 1,
                },
            },
        ]
        await repo.update_task_phase(
            task_id=test_task_id,
            phase=WorkflowPhase.FINISHED,
            status=TaskStatus.COMPLETED,
            test_results=stored_results,
        )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get(f"/api/v1/tasks/{test_task_id}/detail", headers=_auth_headers())
        assert resp.status_code == 200, f"Expected 200, got {resp.status_code}: {resp.text}"
        data = resp.json()
        assert data["id"] == test_task_id
        assert len(data["test_results"]) == 2

        # Verify successful test record
        test_1 = data["test_results"][0]
        assert test_1["command"] == "pytest -v"
        assert test_1["passed"] is True
        assert test_1["total_tests"] == 1
        assert test_1["failures"] == 0

        # Verify failed test record
        test_2 = data["test_results"][1]
        assert test_2["command"] == "pytest -v tests/test_extra.py"
        assert test_2["passed"] is False
        assert test_2["failures"] == 1


@pytest.mark.asyncio
async def test_get_task_detail_with_pending_approval():
    """Verify GET /tasks/{task_id}/detail returns HTTP 200 and serializes pending_approval cleanly."""
    import uuid
    from app.database.session import get_session_factory
    from app.database.repository import TaskRepository
    from app.models.enums import TaskStatus, WorkflowPhase

    test_task_id = f"task_appr_detail_{uuid.uuid4().hex[:8]}"

    session_factory = get_session_factory()
    async with session_factory() as session:
        repo = TaskRepository(session)
        await repo.create_task(
            task_id=test_task_id,
            owner_id="alice",
            repository_url="https://github.com/example/test-appr",
            user_instruction="Delete sensitive file",
            workspace_path="/tmp/test_appr",
        )
        await repo.update_task_phase(
            task_id=test_task_id,
            phase=WorkflowPhase.CODING,
            status=TaskStatus.PAUSED_FOR_APPROVAL,
        )
        await repo.create_approval_request(
            approval_id=f"appr_{test_task_id}_delete_file",
            task_id=test_task_id,
            action_type="tool_execution",
            tool_name="delete_file",
            action_payload={"file_path": "sensitive.env"},
        )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get(f"/api/v1/tasks/{test_task_id}/detail", headers=_auth_headers())
        assert resp.status_code == 200, f"Expected 200, got {resp.status_code}: {resp.text}"
        data = resp.json()
        assert data["id"] == test_task_id
        assert data["status"] == "paused_for_approval"

        # Verify pending_approval structure
        pending_appr = data["pending_approval"]
        assert pending_appr is not None
        assert pending_appr["approval_id"] == f"appr_{test_task_id}_delete_file"
        assert pending_appr["tool_name"] == "delete_file"
        assert pending_appr["action_type"] == "tool_execution"
        assert pending_appr["status"] == "pending"
        # Verify both payload and action_payload are present and matched
        assert pending_appr["action_payload"] == {"file_path": "sensitive.env"}
        assert pending_appr["payload"] == {"file_path": "sensitive.env"}
        # Verify reason is present
        assert "delete_file" in pending_appr["reason"]


@pytest.mark.asyncio
async def test_create_task_rejects_owner_id_override_and_enforces_cross_owner_isolation():
    """CreateTaskRequest rejects owner_id injection and cross-owner reads/mutations are denied."""
    transport = ASGITransport(app=app)
    alice_headers = _auth_headers("alice")
    bob_headers = _auth_headers("bob")

    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # Attempt to override owner_id via request body must be rejected (422)
        forged_resp = await client.post(
            "/api/v1/tasks",
            json={
                "repository_url": "https://github.com/example/api-demo",
                "user_instruction": "Attempt owner injection",
                "owner_id": "bob",
            },
            headers=alice_headers,
        )
        assert forged_resp.status_code == 422

        # Alice creates a task
        created = await client.post(
            "/api/v1/tasks",
            json={
                "repository_url": "https://github.com/example/api-demo",
                "user_instruction": "Alice owned task",
            },
            headers=alice_headers,
        )
        assert created.status_code == 201
        task_id = created.json()["id"]
        assert created.json()["owner_id"] == "alice"

        # Bob cannot list, read, detail, or cancel Alice's task
        bob_list = await client.get("/api/v1/tasks", headers=bob_headers)
        assert bob_list.status_code == 200
        assert all(t["id"] != task_id for t in bob_list.json())

        assert (await client.get(f"/api/v1/tasks/{task_id}", headers=bob_headers)).status_code == 404
        assert (await client.get(f"/api/v1/tasks/{task_id}/detail", headers=bob_headers)).status_code == 404
        assert (await client.get(f"/api/v1/tasks/{task_id}/diff", headers=bob_headers)).status_code == 404
        cancel_bob = await client.post(f"/api/v1/tasks/{task_id}/cancel", headers=bob_headers)
        assert cancel_bob.status_code == 404

        # Owner retains diff and cancel access
        assert (await client.get(f"/api/v1/tasks/{task_id}/diff", headers=alice_headers)).status_code == 200
        cancel_alice = await client.post(f"/api/v1/tasks/{task_id}/cancel", headers=alice_headers)
        assert cancel_alice.status_code == 200
        assert cancel_alice.json()["cancelled"] is True


@pytest.mark.asyncio
async def test_cross_owner_approval_denied_and_legacy_tasks_isolated():
    """User B cannot approve User A's pending action, and 'legacy' tasks are isolated from normal principals."""
    import uuid
    from sqlalchemy import text
    from app.database.repository import TaskRepository
    from app.database.session import get_session_factory
    from app.models.enums import TaskStatus, WorkflowPhase

    alice_task_id = f"task_alice_appr_{uuid.uuid4().hex[:8]}"
    legacy_task_id = f"task_legacy_api_{uuid.uuid4().hex[:8]}"
    approval_id = f"appr_{alice_task_id}_1"

    session_factory = get_session_factory()
    async with session_factory() as session:
        repo = TaskRepository(session)
        await repo.create_task(
            task_id=alice_task_id,
            owner_id="alice",
            repository_url="https://github.com/example/alice-appr",
            user_instruction="Delete temp file",
            workspace_path="/tmp/alice_appr",
        )
        await repo.update_task_phase(
            task_id=alice_task_id,
            phase=WorkflowPhase.CODING,
            status=TaskStatus.PAUSED_FOR_APPROVAL,
        )
        await repo.create_approval_request(
            approval_id=approval_id,
            task_id=alice_task_id,
            action_type="tool_execution",
            tool_name="delete_file",
            action_payload={"file_path": "temp.py"},
        )
        await session.execute(
            text(
                """
                INSERT INTO tasks (
                    id, owner_id, repository_url, user_instruction, status, current_phase,
                    base_branch, working_branch, workspace_path, retry_count, max_retries,
                    created_at, updated_at
                ) VALUES (
                    :tid, 'legacy', 'https://github.com/example/legacy', 'Legacy task',
                    'completed', 'finished', 'main', 'agent/leg', '/tmp/leg', 0, 5,
                    '2026-01-01 00:00:00', '2026-01-01 00:00:00'
                )
                """
            ),
            {"tid": legacy_task_id},
        )
        await session.commit()

    transport = ASGITransport(app=app)
    alice_headers = _auth_headers("alice")
    bob_headers = _auth_headers("bob")

    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # Bob cannot approve Alice's pending approval
        bob_appr = await client.post(
            f"/api/v1/tasks/{alice_task_id}/approve",
            params={"approval_id": approval_id},
            json={"approved": True},
            headers=bob_headers,
        )
        assert bob_appr.status_code == 404

        # Alice retains access to her pending approval details
        alice_detail = await client.get(f"/api/v1/tasks/{alice_task_id}/detail", headers=alice_headers)
        assert alice_detail.status_code == 200
        assert alice_detail.json()["pending_approval"]["status"] == "pending"

        # Normal principals cannot list or access legacy tasks
        for hdrs in (alice_headers, bob_headers):
            list_resp = await client.get("/api/v1/tasks", headers=hdrs)
            assert list_resp.status_code == 200
            assert all(t["id"] != legacy_task_id for t in list_resp.json())
            assert (await client.get(f"/api/v1/tasks/{legacy_task_id}", headers=hdrs)).status_code == 404
            assert (await client.get(f"/api/v1/tasks/{legacy_task_id}/detail", headers=hdrs)).status_code == 404
            assert (await client.get(f"/api/v1/tasks/{legacy_task_id}/diff", headers=hdrs)).status_code == 404
            assert (await client.post(f"/api/v1/tasks/{legacy_task_id}/cancel", headers=hdrs)).status_code == 404


@pytest.mark.asyncio
async def test_api_rejects_invalid_repo_and_refs_without_persisting_or_allocating(tmp_path, monkeypatch):
    """Invalid repository URLs/refs fail with 4xx, do not persist tasks, allocate workspaces, or spawn bg tasks."""
    import socket
    from sqlalchemy import select
    from app.models.db_models import TaskModel
    from app.services.workspace_service import WorkspaceService
    from app.api import routes

    ws_calls = []
    wf_calls = []
    svc_calls = []
    orig_allocate = WorkspaceService.allocate_workspace
    orig_create_and_start = task_service.create_and_start_task

    def spy_allocate(self, task_id: str):
        ws_calls.append(task_id)
        return orig_allocate(self, task_id)

    async def spy_workflow(*args, **kwargs):
        wf_calls.append((args, kwargs))

    async def spy_create_and_start(*args, **kwargs):
        svc_calls.append((args, kwargs))
        return await orig_create_and_start(*args, **kwargs)

    monkeypatch.setattr(WorkspaceService, "allocate_workspace", spy_allocate)
    monkeypatch.setattr(task_service, "_execute_workflow", spy_workflow)
    monkeypatch.setattr(task_service, "create_and_start_task", spy_create_and_start)

    session_factory = db_session.get_session_factory()
    async with session_factory() as session:
        before_ids = set((await session.execute(select(TaskModel.id))).scalars().all())

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Request-schema (422) rejections
        for bad_payload in (
            {
                "repository_url": "file:///etc/passwd",
                "user_instruction": "Inspect local passwd file",
            },
            {
                "repository_url": "git@github.com:org/repo.git",
                "user_instruction": "Use SSH SCP syntax",
            },
            {
                "repository_url": "-u/tmp/evil",
                "user_instruction": "Option injection attempt",
            },
            {
                "repository_url": "https://github.com/org/repo.git",
                "user_instruction": "Bad base branch",
                "base_branch": "main..dev",
            },
            {
                "repository_url": "https://github.com/org/repo.git",
                "user_instruction": "Bad working branch",
                "working_branch": ".hidden",
            },
        ):
            resp = await client.post("/api/v1/tasks", json=bad_payload, headers=_auth_headers())
            assert resp.status_code == 422

        # 2. Policy/service (400) rejections: disallowed host, IP literal, local path when disabled, prohibited DNS IP
        for bad_url in (
            "https://evil.example.com/org/repo.git",
            "https://127.0.0.1/org/repo.git",
            "/etc/passwd",
            str(tmp_path),
        ):
            resp = await client.post(
                "/api/v1/tasks",
                json={
                    "repository_url": bad_url,
                    "user_instruction": "Test policy rejection at API boundary",
                },
                headers=_auth_headers(),
            )
            assert resp.status_code == 400
            detail = resp.json()["detail"]
            assert "/etc/passwd" not in detail
            assert str(tmp_path) not in detail

        monkeypatch.setattr(
            socket,
            "getaddrinfo",
            lambda *args, **kwargs: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 443))],
        )
        ssrf_resp = await client.post(
            "/api/v1/tasks",
            json={
                "repository_url": "https://github.com/org/repo.git",
                "user_instruction": "Test DNS SSRF rejection at API boundary",
            },
            headers=_auth_headers(),
        )
        assert ssrf_resp.status_code == 400
        assert "169.254.169.254" not in ssrf_resp.json()["detail"]

    assert ws_calls == []
    assert wf_calls == []
    assert svc_calls == []

    async with session_factory() as session:
        after_ids = set((await session.execute(select(TaskModel.id))).scalars().all())
    assert after_ids == before_ids


@pytest.mark.asyncio
async def test_service_boundary_validates_independently_and_supports_allowed_local_root(tmp_path, monkeypatch):
    """TaskManagerService.create_and_start_task enforces target/ref validation even when bypassing HTTP API."""
    from unittest.mock import AsyncMock
    import git
    from sqlalchemy import select
    from app.config.settings import Settings
    from app.models.db_models import TaskModel
    from app.models.task import CreateTaskRequest
    from app.repository.git_manager import GitWorkspaceError
    from app.services.task_service import TaskManagerService
    from app.services.workspace_service import WorkspaceService

    remotes_root = tmp_path / "remotes"
    remotes_root.mkdir()
    ws_root = tmp_path / "workspaces"
    ws_root.mkdir()

    local_repo = remotes_root / "demo.git"
    git.Repo.init(str(local_repo), bare=True)

    # 1. Default settings reject local repository at service boundary before DB/workspace allocation
    default_svc = TaskManagerService(
        workspace_service=WorkspaceService(root_dir=ws_root),
        settings=Settings(
            app_env="testing",
            workspaces_root=ws_root,
            database_url=f"sqlite+aiosqlite:///{tmp_path}/svc.db",
            allow_local_git_repositories=False,
        ),
    )
    session_factory = db_session.get_session_factory()
    async with session_factory() as session:
        before_ids = set((await session.execute(select(TaskModel.id))).scalars().all())
        req = CreateTaskRequest(
            repository_url=str(local_repo),
            user_instruction="Direct service call with disallowed local repo",
        )
        with pytest.raises(GitWorkspaceError, match="disabled"):
            await default_svc.create_and_start_task(req, session, owner_id="alice")
        after_ids = set((await session.execute(select(TaskModel.id))).scalars().all())
        assert after_ids == before_ids
        assert list(ws_root.iterdir()) == []

    # 2. Explicitly allowed local root succeeds at service boundary while preserving ownership
    allowed_svc = TaskManagerService(
        workspace_service=WorkspaceService(root_dir=ws_root),
        settings=Settings(
            app_env="testing",
            workspaces_root=ws_root,
            database_url=f"sqlite+aiosqlite:///{tmp_path}/svc.db",
            allow_local_git_repositories=True,
            allowed_local_git_roots=[remotes_root],
        ),
    )
    monkeypatch.setattr(allowed_svc, "_execute_workflow", AsyncMock())
    async with session_factory() as session:
        created = await allowed_svc.create_and_start_task(
            CreateTaskRequest(
                repository_url=str(local_repo),
                user_instruction="Direct service call with allowed local repo",
            ),
            session,
            owner_id="alice",
        )
        assert created.owner_id == "alice"
        assert created.repository_url == str(local_repo.resolve())


@pytest.mark.asyncio
async def test_service_boundary_rejects_disallowed_host_ssrf_and_invalid_refs(tmp_path, monkeypatch):
    """Service boundary independently rejects disallowed hosts, SSRF IPs, and invalid branches without side effects."""
    import socket
    from unittest.mock import AsyncMock
    from sqlalchemy import select
    from app.config.settings import Settings
    from app.models.db_models import TaskModel
    from app.models.task import CreateTaskRequest
    from app.repository.git_manager import GitWorkspaceError
    from app.services.task_service import TaskManagerService
    from app.services.workspace_service import WorkspaceService

    ws_root = tmp_path / "workspaces_svc"
    ws_root.mkdir()
    ws_calls = []
    wf_calls = []
    orig_allocate = WorkspaceService.allocate_workspace

    def spy_allocate(self, task_id: str):
        ws_calls.append(task_id)
        return orig_allocate(self, task_id)

    async def spy_workflow(*args, **kwargs):
        wf_calls.append((args, kwargs))

    monkeypatch.setattr(WorkspaceService, "allocate_workspace", spy_allocate)
    monkeypatch.setattr(task_service, "_execute_workflow", spy_workflow)

    svc = TaskManagerService(
        workspace_service=WorkspaceService(root_dir=ws_root),
        settings=Settings(
            app_env="testing",
            workspaces_root=ws_root,
            database_url=f"sqlite+aiosqlite:///{tmp_path}/svc_sec.db",
            allowed_git_hosts=["github.com"],
        ),
    )
    monkeypatch.setattr(svc, "_execute_workflow", spy_workflow)

    session_factory = db_session.get_session_factory()
    async with session_factory() as session:
        before_ids = set((await session.execute(select(TaskModel.id))).scalars().all())

        # 1. Host outside allowed_git_hosts (deterministic public DNS mock)
        monkeypatch.setattr(
            socket,
            "getaddrinfo",
            lambda *args, **kwargs: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))],
        )
        with pytest.raises(GitWorkspaceError, match="allowed_git_hosts"):
            await svc.create_and_start_task(
                CreateTaskRequest(
                    repository_url="https://evil.example.com/org/repo.git",
                    user_instruction="Reject disallowed host at service boundary",
                ),
                session,
                owner_id="alice",
            )

        # 2. Remote URL resolving to prohibited IP address
        monkeypatch.setattr(
            socket,
            "getaddrinfo",
            lambda *args, **kwargs: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 443))],
        )
        with pytest.raises(GitWorkspaceError, match="prohibited IP"):
            await svc.create_and_start_task(
                CreateTaskRequest(
                    repository_url="https://github.com/org/repo.git",
                    user_instruction="Reject SSRF IP at service boundary",
                ),
                session,
                owner_id="alice",
            )

        # 3 & 4. Invalid base_branch and working_branch (bypassing Pydantic via model_construct)
        monkeypatch.setattr(
            socket,
            "getaddrinfo",
            lambda *args, **kwargs: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))],
        )
        bad_base_req = CreateTaskRequest.model_construct(
            repository_url="https://github.com/org/repo.git",
            user_instruction="Reject invalid base_branch at service boundary",
            base_branch="-evil",
            working_branch=None,
            max_retries=3,
        )
        with pytest.raises(GitWorkspaceError, match="base_branch"):
            await svc.create_and_start_task(bad_base_req, session, owner_id="alice")

        bad_working_req = CreateTaskRequest.model_construct(
            repository_url="https://github.com/org/repo.git",
            user_instruction="Reject invalid working_branch at service boundary",
            base_branch="main",
            working_branch="bad..branch",
            max_retries=3,
        )
        with pytest.raises(GitWorkspaceError, match="working_branch"):
            await svc.create_and_start_task(bad_working_req, session, owner_id="alice")

        after_ids = set((await session.execute(select(TaskModel.id))).scalars().all())
        assert after_ids == before_ids
        assert ws_calls == []
        assert wf_calls == []
        assert list(ws_root.iterdir()) == []


@pytest.mark.asyncio
async def test_approve_error_mapping_and_request_schema_bounds(monkeypatch):
    """API maps ValueError/SandboxUnavailableError safely and enforces schema extra/max_length bounds."""
    from unittest.mock import AsyncMock
    from httpx import ASGITransport, AsyncClient
    from app.api.routes import task_service
    from app.main import app
    from app.sandbox.factory import SandboxUnavailableError

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Oversized CreateTaskRequest.user_instruction -> 422
        oversized_task_resp = await client.post(
            "/api/v1/tasks",
            json={
                "repository_url": "https://github.com/org/repo.git",
                "user_instruction": "x" * 10_001,
            },
            headers=_auth_headers(),
        )
        assert oversized_task_resp.status_code == 422

        # 2. ApprovalDecisionRequest extra field -> 422
        extra_field_resp = await client.post(
            "/api/v1/tasks/task-1/approve?approval_id=appr-1",
            json={"approved": True, "unexpected": "field"},
            headers=_auth_headers(),
        )
        assert extra_field_resp.status_code == 422

        # 3. ApprovalDecisionRequest oversized feedback -> 422
        oversized_fb_resp = await client.post(
            "/api/v1/tasks/task-1/approve?approval_id=appr-1",
            json={"approved": False, "feedback": "f" * 4_001},
            headers=_auth_headers(),
        )
        assert oversized_fb_resp.status_code == 422

        # 4. ValueError -> 409 Conflict without leaking internal message
        monkeypatch.setattr(
            task_service,
            "resolve_approval",
            AsyncMock(side_effect=ValueError("internal conflict: /secret/path")),
        )
        conflict_resp = await client.post(
            "/api/v1/tasks/task-1/approve?approval_id=appr-1",
            json={"approved": True},
            headers=_auth_headers(),
        )
        assert conflict_resp.status_code == 409
        assert "/secret/path" not in conflict_resp.json()["detail"]

        # 5. SandboxUnavailableError -> 503 with Retry-After and no internal leakage
        monkeypatch.setattr(
            task_service,
            "resolve_approval",
            AsyncMock(side_effect=SandboxUnavailableError("docker socket /var/run/docker.sock failed")),
        )
        sb_resp = await client.post(
            "/api/v1/tasks/task-1/approve?approval_id=appr-1",
            json={"approved": True},
            headers=_auth_headers(),
        )
        assert sb_resp.status_code == 503
        assert sb_resp.headers.get("retry-after") == "5"
        assert "/var/run/docker.sock" not in sb_resp.json()["detail"]
