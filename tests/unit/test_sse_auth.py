"""Focused security tests for SSE authentication, ownership enforcement, and EventBus bounds."""

import asyncio
import time
import uuid

from httpx import ASGITransport, AsyncClient
from pydantic import SecretStr
import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.api.auth import AuthenticatedPrincipal, hash_api_credential, issue_access_token
from app.config.settings import ProvisionedCredential, Settings
from app.database.repository import TaskRepository
from app.database.session import get_db_session, init_db
from app.main import create_app
from app.models.enums import WorkflowPhase
from app.models.task import TaskEvent
from app.services.event_bus import EventBus, EventBusCapacityError, global_event_bus


TEST_SECRET = "sse-test-secret-0123456789abcdef0123456789abcdef"


def _make_sse_settings(tmp_path) -> Settings:
    return Settings(
        app_env="testing",
        debug=False,
        workspaces_root=tmp_path / "workspaces",
        database_url=f"sqlite+aiosqlite:///{tmp_path}/sse_test.db",
        auth_enabled=True,
        auth_secret_key=SecretStr(TEST_SECRET),
        api_credentials=[
            ProvisionedCredential(
                principal_id="alice",
                secret_hash=hash_api_credential("alice-key", iterations=100_000),
                is_admin=False,
            ),
            ProvisionedCredential(
                principal_id="bob",
                secret_hash=hash_api_credential("bob-key", iterations=100_000),
                is_admin=False,
            ),
            ProvisionedCredential(
                principal_id="admin-user",
                secret_hash=hash_api_credential("admin-key", iterations=100_000),
                is_admin=True,
            ),
        ],
    )


async def _setup_sse_app(tmp_path):
    settings = _make_sse_settings(tmp_path)
    engine = create_async_engine(settings.database_url, echo=False)
    sf = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False, autoflush=False)
    await init_db(engine)

    alice_task_id = f"task_sse_alice_{uuid.uuid4().hex[:8]}"
    legacy_task_id = f"task_sse_legacy_{uuid.uuid4().hex[:8]}"
    async with sf() as session:
        repo = TaskRepository(session)
        await repo.create_task(
            task_id=alice_task_id,
            owner_id="alice",
            repository_url="https://github.com/example/sse",
            user_instruction="Stream events",
            workspace_path=str(tmp_path / "ws_alice"),
        )
        await session.execute(
            text(
                """
                INSERT INTO tasks (
                    id, owner_id, repository_url, user_instruction, status, current_phase,
                    base_branch, working_branch, workspace_path, retry_count, max_retries,
                    created_at, updated_at
                ) VALUES (
                    :tid, 'legacy', 'https://github.com/example/leg', 'Legacy',
                    'completed', 'finished', 'main', 'agent/leg', '/tmp/leg', 0, 5,
                    '2026-01-01 00:00:00', '2026-01-01 00:00:00'
                )
                """
            ),
            {"tid": legacy_task_id},
        )
        await session.commit()

    app = create_app(settings=settings)

    async def _override_db():
        async with sf() as s:
            yield s

    app.dependency_overrides[get_db_session] = _override_db
    return app, settings, engine, alice_task_id, legacy_task_id


@pytest.mark.asyncio
async def test_sse_rejects_missing_invalid_expired_and_unauthorized_without_subscribing(tmp_path):
    """Unauthenticated, invalid, expired, cross-owner, nonexistent, and legacy SSE calls fail closed."""
    app, settings, engine, alice_task_id, legacy_task_id = await _setup_sse_app(tmp_path)
    assert global_event_bus.subscriber_count() == 0

    try:
        alice_tok, _ = issue_access_token(AuthenticatedPrincipal(principal_id="alice"), settings)
        bob_tok, _ = issue_access_token(AuthenticatedPrincipal(principal_id="bob"), settings)
        expired_tok, _ = issue_access_token(
            AuthenticatedPrincipal(principal_id="alice"),
            settings,
            now=int(time.time()) - settings.auth_token_ttl_seconds - 60,
        )

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            # 1. Missing bearer token -> 401
            r_missing = await client.get(f"/api/v1/tasks/{alice_task_id}/events")
            assert r_missing.status_code == 401
            assert global_event_bus.subscriber_count() == 0

            # 2. Invalid & expired tokens -> 401
            r_invalid = await client.get(
                f"/api/v1/tasks/{alice_task_id}/events",
                headers={"Authorization": "Bearer not-a-valid-jwt"},
            )
            assert r_invalid.status_code == 401
            r_expired = await client.get(
                f"/api/v1/tasks/{alice_task_id}/events",
                headers={"Authorization": f"Bearer {expired_tok}"},
            )
            assert r_expired.status_code == 401
            assert global_event_bus.subscriber_count() == 0

            # 3. Different authenticated user -> 404
            r_bob = await client.get(
                f"/api/v1/tasks/{alice_task_id}/events",
                headers={"Authorization": f"Bearer {bob_tok}"},
            )
            assert r_bob.status_code == 404
            assert global_event_bus.subscriber_count() == 0

            # 4. Nonexistent task -> 404
            r_none = await client.get(
                "/api/v1/tasks/task_nonexistent/events",
                headers={"Authorization": f"Bearer {alice_tok}"},
            )
            assert r_none.status_code == 404
            assert global_event_bus.subscriber_count() == 0

            # 5. Legacy task -> 404 for normal user
            r_legacy = await client.get(
                f"/api/v1/tasks/{legacy_task_id}/events",
                headers={"Authorization": f"Bearer {alice_tok}"},
            )
            assert r_legacy.status_code == 404
            assert global_event_bus.subscriber_count() == 0
    finally:
        await engine.dispose()


async def _stream_sse_via_asgi(
    app,
    path: str,
    token: str,
    task_id: str,
    expected_message: str,
) -> tuple[int, dict[bytes, bytes], list[str]]:
    """Open a real ASGI StreamingResponse, publish one event, disconnect, and verify task cleanup."""
    request_sent = False
    disconnect_event = asyncio.Event()
    response_started = asyncio.Event()
    event_received = asyncio.Event()

    status_code: int = 0
    headers: dict[bytes, bytes] = {}
    body_chunks: list[str] = []

    async def _receive():
        nonlocal request_sent
        if not request_sent:
            request_sent = True
            return {"type": "http.request", "body": b"", "more_body": False}
        await disconnect_event.wait()
        return {"type": "http.disconnect"}

    async def _send(message):
        nonlocal status_code, headers
        if message["type"] == "http.response.start":
            status_code = int(message["status"])
            headers = dict(message.get("headers", []))
            response_started.set()
        elif message["type"] == "http.response.body":
            chunk = message.get("body", b"").decode("utf-8", errors="replace")
            if chunk:
                body_chunks.append(chunk)
                if expected_message in chunk:
                    event_received.set()

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": [(b"authorization", f"Bearer {token}".encode("ascii"))],
        "client": ("127.0.0.1", 12345),
        "server": ("test", 80),
        "root_path": "",
    }

    asgi_task = asyncio.create_task(app(scope, _receive, _send))
    try:
        await asyncio.wait_for(response_started.wait(), timeout=5.0)
        for _ in range(100):
            if global_event_bus.subscriber_count(task_id) > 0:
                break
            await asyncio.sleep(0.01)
        assert global_event_bus.subscriber_count(task_id) == 1

        await global_event_bus.publish(
            task_id,
            TaskEvent(
                task_id=task_id,
                event_type="coding",
                phase=WorkflowPhase.CODING,
                message=expected_message,
            ),
        )
        await asyncio.wait_for(event_received.wait(), timeout=5.0)

        disconnect_event.set()
        await asyncio.wait_for(asgi_task, timeout=5.0)
    finally:
        if not asgi_task.done():
            asgi_task.cancel()
            try:
                await asgi_task
            except BaseException:
                pass

    return status_code, headers, body_chunks


@pytest.mark.asyncio
async def test_sse_owner_and_admin_stream_events_and_cleanup_on_disconnect(tmp_path):
    """Owner and admin can stream SSE events; disconnecting cleans up subscriber queues."""
    app, settings, engine, alice_task_id, _ = await _setup_sse_app(tmp_path)

    try:
        alice_tok, _ = issue_access_token(AuthenticatedPrincipal(principal_id="alice"), settings)
        admin_tok, _ = issue_access_token(
            AuthenticatedPrincipal(principal_id="admin-user", is_admin=True),
            settings,
        )

        # Owner stream
        status_code, headers, chunks = await _stream_sse_via_asgi(
            app,
            f"/api/v1/tasks/{alice_task_id}/events",
            alice_tok,
            alice_task_id,
            "Owner event",
        )
        assert status_code == 200
        assert headers.get(b"content-type", b"").startswith(b"text/event-stream")
        assert any("Owner event" in c for c in chunks)
        assert global_event_bus.subscriber_count(alice_task_id) == 0

        # Admin stream
        admin_status, admin_headers, admin_chunks = await _stream_sse_via_asgi(
            app,
            f"/api/v1/tasks/{alice_task_id}/events",
            admin_tok,
            alice_task_id,
            "Admin event",
        )
        assert admin_status == 200
        assert admin_headers.get(b"content-type", b"").startswith(b"text/event-stream")
        assert any("Admin event" in c for c in admin_chunks)
        assert global_event_bus.subscriber_count(alice_task_id) == 0
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_sse_returns_503_when_subscriber_capacity_exhausted(tmp_path, monkeypatch):
    """SSE endpoint fails with 503 + Retry-After before streaming if EventBus capacity is full."""
    app, settings, engine, alice_task_id, _ = await _setup_sse_app(tmp_path)
    bounded_bus = EventBus(max_subscribers_per_task=1, max_total_subscribers=2, max_queue_size=4)
    monkeypatch.setattr("app.api.sse.global_event_bus", bounded_bus)

    try:
        alice_tok, _ = issue_access_token(AuthenticatedPrincipal(principal_id="alice"), settings)
        q1 = bounded_bus.subscribe(alice_task_id)
        try:
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                resp = await client.get(
                    f"/api/v1/tasks/{alice_task_id}/events",
                    headers={"Authorization": f"Bearer {alice_tok}"},
                )
                assert resp.status_code == 503
                assert "Retry-After" in resp.headers
        finally:
            bounded_bus.unsubscribe(alice_task_id, q1)
        assert bounded_bus.subscriber_count() == 0
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_event_bus_bounds_queues_and_cleans_up_abandoned_generators():
    """EventBus bounds per-task/global subscribers, drops oldest on slow consumers, and cleans up on aclose()."""
    bus = EventBus(max_subscribers_per_task=2, max_total_subscribers=3, max_queue_size=2)

    q1 = bus.subscribe("t1")
    q2 = bus.subscribe("t1")
    with pytest.raises(EventBusCapacityError):
        bus.subscribe("t1")

    q3 = bus.subscribe("t2")
    with pytest.raises(EventBusCapacityError):
        bus.subscribe("t3")

    # Slow consumer: publishing 3 events into maxsize=2 drops oldest without blocking
    for idx in range(3):
        await bus.publish(
            "t1",
            TaskEvent(
                task_id="t1",
                event_type="coding",
                phase=WorkflowPhase.CODING,
                message=f"msg-{idx}",
            ),
        )
    assert q1.qsize() == 2
    assert q1.get_nowait().message == "msg-1"
    assert q1.get_nowait().message == "msg-2"

    bus.unsubscribe("t1", q1)
    bus.unsubscribe("t1", q2)
    bus.unsubscribe("t2", q3)
    assert bus.subscriber_count() == 0

    # Abandoned async generator cleanup
    gen = bus.event_generator("t-abandon")
    waiter = asyncio.create_task(gen.__anext__())
    await asyncio.sleep(0)
    assert bus.subscriber_count("t-abandon") == 1
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    await gen.aclose()
    assert bus.subscriber_count("t-abandon") == 0
