"""Unit tests for Database repositories and models."""

import asyncio
import json
import sqlite3
import pytest
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.database.repository import TaskRepository
from app.database.session import TaskDatabaseMigrationError, init_db
from app.models.db_models import StepModel
from app.models.enums import ApprovalStatus, TaskStatus, WorkflowPhase
from app.models.state import AgentPlan, PlanStep


@pytest.mark.asyncio
async def test_task_repository_crud(async_db_session):
    """Test task creation, retrieval, and status updates."""
    repo = TaskRepository(async_db_session)

    # 1. Create task
    task = await repo.create_task(
        task_id="task-test-01",
        owner_id="test-owner",
        repository_url="https://github.com/example/demo",
        user_instruction="Add login endpoint",
        workspace_path="/tmp/test_workspace",
        base_branch="main",
        working_branch="agent/login",
    )
    assert task.id == "task-test-01"
    assert task.status == TaskStatus.PENDING.value

    # 2. Get task
    fetched = await repo.get_task("task-test-01")
    assert fetched is not None
    assert fetched.user_instruction == "Add login endpoint"

    # 3. Update task phase & plan
    plan = AgentPlan(
        objective="Add login endpoint",
        architecture_overview="JWT + FastAPI router",
        steps=[PlanStep(step_id=1, title="Draft model", description="Create user model")],
    )
    updated = await repo.update_task_phase(
        task_id="task-test-01",
        phase=WorkflowPhase.CODING,
        status=TaskStatus.RUNNING,
        plan=plan,
        retry_count=1,
    )
    assert updated.current_phase == WorkflowPhase.CODING.value
    assert updated.status == TaskStatus.RUNNING.value
    assert updated.retry_count == 1
    assert "Draft model" in updated.plan_json


@pytest.mark.asyncio
async def test_tool_call_and_approval_records(async_db_session):
    """Test auditing of tool execution and approval workflow records."""
    repo = TaskRepository(async_db_session)
    await repo.create_task(
        task_id="task-test-02",
        owner_id="test-owner",
        repository_url="https://github.com/example/demo",
        user_instruction="Refactor database",
        workspace_path="/tmp/test",
    )

    # Record tool call
    tool_call = await repo.record_tool_call(
        task_id="task-test-02",
        call_id="call-01",
        tool_name="modify_file",
        input_args={"path": "db.py", "lines": "10-20"},
        output="Successfully modified",
        execution_time_ms=45.2,
    )
    assert tool_call.tool_name == "modify_file"
    assert tool_call.execution_time_ms == 45.2

    # Create & Resolve Approval Request
    approval = await repo.create_approval_request(
        approval_id="appr-01",
        task_id="task-test-02",
        action_type="delete_file",
        tool_name="delete_file",
        action_payload={"path": "legacy.py"},
    )
    assert approval.status == ApprovalStatus.PENDING.value

    resolved = await repo.resolve_approval_request(
        approval_id="appr-01",
        approved=True,
        reviewer_feedback="Approved for removal",
        task_id="task-test-02",
    )
    assert resolved.status == ApprovalStatus.APPROVED.value
    assert resolved.reviewer_feedback == "Approved for removal"


@pytest.mark.asyncio
async def test_step_snapshot_json_serialization_and_dict_retrieval(async_db_session):
    """Verify StepModel.state_snapshot is single-encoded JSON text and decodes cleanly to a Python dict."""
    repo = TaskRepository(async_db_session)
    await repo.create_task(
        task_id="task-step-json",
        owner_id="test-owner",
        repository_url="https://github.com/example/demo",
        user_instruction="Persist snapshot step",
        workspace_path="/tmp/test_json",
    )

    step = await repo.record_next_step(
        step_id="step-json-1",
        task_id="task-step-json",
        node_name="coding",
        phase=WorkflowPhase.CODING,
        state_snapshot={"knowledge_snapshot_id": "snap_abc123"},
    )

    assert step.step_index == 0
    assert isinstance(step.state_snapshot, str)
    raw_parsed = json.loads(step.state_snapshot)
    assert isinstance(raw_parsed, dict)
    assert raw_parsed == {"knowledge_snapshot_id": "snap_abc123"}

    decoded = TaskRepository.decode_step_snapshot(step.state_snapshot)
    assert isinstance(decoded, dict)
    assert decoded == {"knowledge_snapshot_id": "snap_abc123"}

    latest = await repo.get_latest_step_snapshot("task-step-json")
    assert isinstance(latest, dict)
    assert latest == {"knowledge_snapshot_id": "snap_abc123"}

    # Non-dict inputs must be rejected before double-encoding can happen
    with pytest.raises(TypeError, match="must be a dict"):
        await repo.record_next_step(
            step_id="step-json-bad",
            task_id="task-step-json",
            node_name="coding",
            phase=WorkflowPhase.CODING,
            state_snapshot='{"knowledge_snapshot_id": "raw_str"}',  # type: ignore[arg-type]
        )


def _create_pre_change_sqlite_schema(db_path, *, with_duplicates: bool) -> None:
    """Create legacy tasks/task_steps schema without uq_task_steps_task_step_index."""
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE tasks (
                id VARCHAR(64) NOT NULL PRIMARY KEY,
                repository_url VARCHAR(512) NOT NULL,
                user_instruction TEXT NOT NULL,
                status VARCHAR(32) NOT NULL,
                current_phase VARCHAR(32) NOT NULL,
                base_branch VARCHAR(128) NOT NULL,
                working_branch VARCHAR(128) NOT NULL,
                workspace_path VARCHAR(512) NOT NULL,
                commit_sha VARCHAR(64),
                pull_request_url VARCHAR(512),
                review_summary TEXT,
                error_message TEXT,
                plan_json TEXT,
                modified_files_json TEXT,
                test_results_json TEXT,
                retry_count INTEGER NOT NULL,
                max_retries INTEGER NOT NULL,
                created_at DATETIME NOT NULL,
                updated_at DATETIME NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE task_steps (
                id VARCHAR(64) NOT NULL PRIMARY KEY,
                task_id VARCHAR(64) NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
                node_name VARCHAR(64) NOT NULL,
                phase VARCHAR(32) NOT NULL,
                step_index INTEGER NOT NULL,
                state_snapshot TEXT,
                started_at DATETIME NOT NULL,
                completed_at DATETIME
            )
            """
        )
        conn.execute(
            """
            INSERT INTO tasks (
                id, repository_url, user_instruction, status, current_phase,
                base_branch, working_branch, workspace_path, retry_count, max_retries,
                created_at, updated_at
            ) VALUES (
                'task-legacy-1', 'https://github.com/example/legacy', 'Legacy run',
                'running', 'coding', 'main', 'agent-fix/1', '/tmp/legacy',
                0, 3, '2026-01-01T00:00:00', '2026-01-01T00:00:00'
            )
            """
        )
        conn.execute(
            """
            INSERT INTO task_steps (
                id, task_id, node_name, phase, step_index, state_snapshot, started_at
            ) VALUES (
                'step-legacy-1', 'task-legacy-1', 'coding', 'coding', 0,
                '{"knowledge_snapshot_id": "snap_legacy"}', '2026-01-01T00:00:01'
            )
            """
        )
        if with_duplicates:
            conn.execute(
                """
                INSERT INTO task_steps (
                    id, task_id, node_name, phase, step_index, state_snapshot, started_at
                ) VALUES (
                    'step-legacy-dup', 'task-legacy-1', 'coding', 'coding', 0,
                    '{"knowledge_snapshot_id": "snap_dup"}', '2026-01-01T00:00:02'
                )
                """
            )


@pytest.mark.asyncio
async def test_pre_change_sqlite_migration_adds_unique_index_and_is_idempotent(tmp_path):
    """init_db migrates clean legacy task_steps schema to enforce UNIQUE(task_id, step_index)."""
    db_path = tmp_path / "legacy_clean.db"
    _create_pre_change_sqlite_schema(db_path, with_duplicates=False)

    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}", echo=False)
    try:
        await init_db(engine)
        # Re-running init_db must stay idempotent
        await init_db(engine)

        async with engine.begin() as conn:
            indexes = (
                await conn.execute(text("PRAGMA index_list('task_steps')"))
            ).mappings().all()
            assert any(row["name"] == "uq_task_steps_task_step_index" and row["unique"] == 1 for row in indexes)

            with pytest.raises(IntegrityError):
                await conn.execute(
                    text(
                        "INSERT INTO task_steps (id, task_id, node_name, phase, step_index, started_at) "
                        "VALUES ('step-dup-fail', 'task-legacy-1', 'coding', 'coding', 0, '2026-01-01T00:00:05')"
                    )
                )
    finally:
        await engine.dispose()

    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT id, step_index FROM task_steps").fetchall()
        assert rows == [("step-legacy-1", 0)]


@pytest.mark.asyncio
async def test_pre_change_sqlite_migration_rejects_duplicates_without_deleting_history(tmp_path):
    """init_db aborts safely without deleting rows if legacy task_steps has duplicate (task_id, step_index)."""
    db_path = tmp_path / "legacy_dups.db"
    _create_pre_change_sqlite_schema(db_path, with_duplicates=True)

    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}", echo=False)
    try:
        with pytest.raises(TaskDatabaseMigrationError, match="task-legacy-1"):
            await init_db(engine)
    finally:
        await engine.dispose()

    with sqlite3.connect(db_path) as conn:
        indexes = conn.execute("PRAGMA index_list('task_steps')").fetchall()
        assert not any(row[1] == "uq_task_steps_task_step_index" for row in indexes)
        rows = conn.execute("SELECT id, step_index FROM task_steps ORDER BY id").fetchall()
        assert rows == [("step-legacy-1", 0), ("step-legacy-dup", 0)]


@pytest.mark.asyncio
async def test_atomic_pause_task_for_approval_commits_together_and_rolls_back_on_failures(
    tmp_path, monkeypatch
):
    """Step insertion and PAUSED_FOR_APPROVAL status update commit or roll back atomically."""
    db_path = tmp_path / "atomic_pause.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}", echo=False)
    session_factory = async_sessionmaker(
        bind=engine, class_=AsyncSession, expire_on_commit=False, autoflush=False
    )

    try:
        await init_db(engine)
        async with session_factory() as setup_sess:
            setup_repo = TaskRepository(setup_sess)
            await setup_repo.create_task(
                task_id="task-atomic",
                owner_id="test-owner",
                repository_url="https://github.com/example/atomic",
                user_instruction="Atomic pause",
                workspace_path="/tmp/atomic",
            )
            await setup_repo.update_task_phase(
                task_id="task-atomic",
                phase=WorkflowPhase.CODING,
                status=TaskStatus.RUNNING,
            )

        # 1. Simulated failure in step insertion after TaskModel PAUSED_FOR_APPROVAL update flush
        async with session_factory() as fail_step_sess:
            fail_repo = TaskRepository(fail_step_sess)

            async def boom_step(*args, **kwargs):
                raise RuntimeError("step insert failed")

            monkeypatch.setattr(fail_repo, "record_next_step", boom_step)
            with pytest.raises(RuntimeError, match="step insert failed"):
                await fail_repo.pause_task_for_approval(
                    "task-atomic",
                    step_id="step-fail-1",
                    state_snapshot={"knowledge_snapshot_id": "snap_uncommitted"},
                )

        async with session_factory() as reader_sess:
            reader_repo = TaskRepository(reader_sess)
            observed = await reader_repo.get_task("task-atomic", include_relations=True)
            assert observed is not None
            assert observed.status == TaskStatus.RUNNING.value
            assert observed.steps == []

        # 2. Simulated commit failure after both TaskModel update and StepModel flush
        async with session_factory() as fail_commit_sess:
            fail_commit_repo = TaskRepository(fail_commit_sess)

            async def failing_commit():
                raise OSError("commit failed")

            monkeypatch.setattr(fail_commit_sess, "commit", failing_commit)
            with pytest.raises(OSError, match="commit failed"):
                await fail_commit_repo.pause_task_for_approval(
                    "task-atomic",
                    step_id="step-fail-commit",
                    state_snapshot={"knowledge_snapshot_id": "snap_commit_fail"},
                )

        async with session_factory() as reader_sess2:
            reader_repo2 = TaskRepository(reader_sess2)
            observed2 = await reader_repo2.get_task("task-atomic", include_relations=True)
            assert observed2 is not None
            assert observed2.status == TaskStatus.RUNNING.value
            assert observed2.steps == []

        # 3. Successful atomic pause commits both together
        async with session_factory() as ok_sess:
            ok_repo = TaskRepository(ok_sess)
            updated_task, created_step = await ok_repo.pause_task_for_approval(
                "task-atomic",
                step_id="step-ok-1",
                state_snapshot={"knowledge_snapshot_id": "snap_ok_1"},
            )
            assert updated_task is not None
            assert updated_task.status == TaskStatus.PAUSED_FOR_APPROVAL.value
            assert created_step is not None
            assert created_step.step_index == 0

        async with session_factory() as reader_sess3:
            reader_repo3 = TaskRepository(reader_sess3)
            final_task = await reader_repo3.get_task("task-atomic", include_relations=True)
            assert final_task is not None
            assert final_task.status == TaskStatus.PAUSED_FOR_APPROVAL.value
            assert len(final_task.steps) == 1
            snap = TaskRepository.extract_latest_step_snapshot(final_task.steps)
            assert snap == {"knowledge_snapshot_id": "snap_ok_1"}
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_concurrent_step_index_allocation_and_deterministic_sorting(tmp_path):
    """Concurrent record_next_step calls allocate unique sequential step_index values without collisions."""
    db_path = tmp_path / "concurrent_steps.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}", echo=False)
    session_factory = async_sessionmaker(
        bind=engine, class_=AsyncSession, expire_on_commit=False, autoflush=False
    )

    try:
        await init_db(engine)
        async with session_factory() as setup_sess:
            await TaskRepository(setup_sess).create_task(
                task_id="task-conc",
                owner_id="test-owner",
                repository_url="https://github.com/example/conc",
                user_instruction="Concurrent step inserts",
                workspace_path="/tmp/conc",
            )

        async def _write_step(i: int) -> int:
            async with session_factory() as s:
                step = await TaskRepository(s).record_next_step(
                    step_id=f"step-conc-{i}",
                    task_id="task-conc",
                    node_name="coding",
                    phase=WorkflowPhase.CODING,
                    state_snapshot={"knowledge_snapshot_id": f"snap_{i}"},
                )
                return step.step_index

        allocated = await asyncio.gather(*(_write_step(i) for i in range(6)))
        assert sorted(allocated) == [0, 1, 2, 3, 4, 5]

        async with session_factory() as verify_sess:
            rows = list(
                (
                    await verify_sess.execute(
                        select(StepModel).where(StepModel.task_id == "task-conc")
                    )
                )
                .scalars()
                .all()
            )
            assert sorted(r.step_index for r in rows) == [0, 1, 2, 3, 4, 5]

            # Shuffled step order still selects step_index == 5 deterministically
            shuffled = [rows[2], rows[0], rows[5], rows[1], rows[4], rows[3]]
            latest = TaskRepository.extract_latest_step_snapshot(shuffled)
            assert isinstance(latest, dict)
            max_row = max(rows, key=lambda r: r.step_index)
            assert latest == TaskRepository.decode_step_snapshot(max_row.state_snapshot)
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_pause_task_for_approval_rejects_invalid_snapshots_without_db_mutation(tmp_path):
    """Invalid state_snapshot values fail before any DB update and leave task/steps untouched."""
    db_path = tmp_path / "invalid_pause_snap.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}", echo=False)
    session_factory = async_sessionmaker(
        bind=engine, class_=AsyncSession, expire_on_commit=False, autoflush=False
    )

    try:
        await init_db(engine)
        async with session_factory() as setup_sess:
            repo = TaskRepository(setup_sess)
            await repo.create_task(
                task_id="task-invalid-snap",
                owner_id="test-owner",
                repository_url="https://github.com/example/invalid",
                user_instruction="Reject invalid snapshots",
                workspace_path="/tmp/invalid_snap",
            )
            running_task = await repo.update_task_phase(
                task_id="task-invalid-snap",
                phase=WorkflowPhase.CODING,
                status=TaskStatus.RUNNING,
            )
            assert running_task is not None
            initial_updated_at = running_task.updated_at

        invalid_cases = [
            (None, TypeError),
            ("not-a-dict", TypeError),
            (["snap_1"], TypeError),
            ({}, ValueError),
            ({"other_key": "val"}, ValueError),
            ({"knowledge_snapshot_id": None}, ValueError),
            ({"knowledge_snapshot_id": ""}, ValueError),
            ({"knowledge_snapshot_id": "   "}, ValueError),
            ({"knowledge_snapshot_id": 123}, ValueError),
        ]

        async with session_factory() as test_sess:
            test_repo = TaskRepository(test_sess)
            for idx, (bad_snapshot, exc_cls) in enumerate(invalid_cases):
                with pytest.raises(exc_cls):
                    await test_repo.pause_task_for_approval(
                        "task-invalid-snap",
                        step_id=f"step-invalid-{idx}",
                        state_snapshot=bad_snapshot,  # type: ignore[arg-type]
                    )

        async with session_factory() as verify_sess:
            observed = await TaskRepository(verify_sess).get_task(
                "task-invalid-snap", include_relations=True
            )
            assert observed is not None
            assert observed.status == TaskStatus.RUNNING.value
            assert observed.current_phase == WorkflowPhase.CODING.value
            assert observed.updated_at == initial_updated_at
            assert observed.steps == []
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_pre_change_sqlite_migration_ignores_partial_unique_index(tmp_path):
    """A pre-existing partial unique index on (task_id, step_index) does not satisfy migration."""
    db_path = tmp_path / "legacy_partial_idx.db"
    _create_pre_change_sqlite_schema(db_path, with_duplicates=False)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "CREATE UNIQUE INDEX ix_partial_task_steps_idx "
            "ON task_steps (task_id, step_index) WHERE state_snapshot IS NOT NULL"
        )

    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}", echo=False)
    try:
        await init_db(engine)

        async with engine.begin() as conn:
            indexes = (
                await conn.execute(text("PRAGMA index_list('task_steps')"))
            ).mappings().all()
            non_partial_full = [
                row
                for row in indexes
                if row["name"] == "uq_task_steps_task_step_index"
                and int(row["unique"]) == 1
                and int(row["partial"]) == 0
            ]
            assert len(non_partial_full) == 1

            # Null-snapshot duplicate would have bypassed the partial index; non-partial index blocks it
            await conn.execute(
                text(
                    "INSERT INTO task_steps (id, task_id, node_name, phase, step_index, state_snapshot, started_at) "
                    "VALUES ('step-null-1', 'task-legacy-1', 'coding', 'coding', 1, NULL, '2026-01-01T00:00:05')"
                )
            )
            with pytest.raises(IntegrityError):
                await conn.execute(
                    text(
                        "INSERT INTO task_steps (id, task_id, node_name, phase, step_index, state_snapshot, started_at) "
                        "VALUES ('step-null-2', 'task-legacy-1', 'coding', 'coding', 1, NULL, '2026-01-01T00:00:06')"
                    )
                )
    finally:
        await engine.dispose()

    # Partial index allowing NULL duplicates must still trigger duplicate detection instead of skipping
    dup_db_path = tmp_path / "legacy_partial_with_null_dups.db"
    _create_pre_change_sqlite_schema(dup_db_path, with_duplicates=False)
    with sqlite3.connect(dup_db_path) as conn:
        conn.execute(
            "CREATE UNIQUE INDEX ix_partial_task_steps_idx "
            "ON task_steps (task_id, step_index) WHERE state_snapshot IS NOT NULL"
        )
        conn.execute(
            "INSERT INTO task_steps (id, task_id, node_name, phase, step_index, state_snapshot, started_at) "
            "VALUES ('step-null-a', 'task-legacy-1', 'coding', 'coding', 1, NULL, '2026-01-01T00:00:05')"
        )
        conn.execute(
            "INSERT INTO task_steps (id, task_id, node_name, phase, step_index, state_snapshot, started_at) "
            "VALUES ('step-null-b', 'task-legacy-1', 'coding', 'coding', 1, NULL, '2026-01-01T00:00:06')"
        )

    dup_engine = create_async_engine(f"sqlite+aiosqlite:///{dup_db_path}", echo=False)
    try:
        with pytest.raises(TaskDatabaseMigrationError, match="task-legacy-1"):
            await init_db(dup_engine)
    finally:
        await dup_engine.dispose()

    with sqlite3.connect(dup_db_path) as conn:
        rows = conn.execute("SELECT id, step_index FROM task_steps ORDER BY id").fetchall()
        assert rows == [("step-legacy-1", 0), ("step-null-a", 1), ("step-null-b", 1)]


@pytest.mark.asyncio
async def test_tasks_owner_id_migration_fresh_and_legacy_db(tmp_path):
    """Verify owner_id schema on fresh DB and idempotent legacy backfill migration on pre-existing DB."""
    from app.database.session import LEGACY_TASK_OWNER_ID

    # 1. Fresh DB
    fresh_db = tmp_path / "fresh.db"
    fresh_engine = create_async_engine(f"sqlite+aiosqlite:///{fresh_db}", echo=False)
    try:
        await init_db(fresh_engine)
    finally:
        await fresh_engine.dispose()

    with sqlite3.connect(fresh_db) as conn:
        cols = {row[1]: row for row in conn.execute("PRAGMA table_info('tasks')").fetchall()}
        assert "owner_id" in cols
        assert cols["owner_id"][3] == 1  # NOT NULL

    # 2. Pre-existing DB without owner_id column
    legacy_db = tmp_path / "legacy_no_owner.db"
    with sqlite3.connect(legacy_db) as conn:
        conn.execute(
            """
            CREATE TABLE tasks (
                id VARCHAR(64) NOT NULL PRIMARY KEY,
                repository_url VARCHAR(512) NOT NULL,
                user_instruction TEXT NOT NULL,
                status VARCHAR(32) NOT NULL,
                current_phase VARCHAR(32) NOT NULL,
                base_branch VARCHAR(128) NOT NULL,
                working_branch VARCHAR(128) NOT NULL,
                workspace_path VARCHAR(512) NOT NULL,
                retry_count INTEGER NOT NULL DEFAULT 0,
                max_retries INTEGER NOT NULL DEFAULT 5,
                created_at DATETIME NOT NULL,
                updated_at DATETIME NOT NULL
            )
            """
        )
        conn.execute(
            """
            INSERT INTO tasks (
                id, repository_url, user_instruction, status, current_phase,
                base_branch, working_branch, workspace_path, retry_count, max_retries,
                created_at, updated_at
            ) VALUES (
                'task-legacy-old', 'https://github.com/example/legacy', 'Legacy task',
                'completed', 'finished', 'main', 'agent-fix/old', '/tmp/old', 0, 5,
                '2026-01-01T00:00:00', '2026-01-01T00:00:00'
            )
            """
        )

    legacy_engine = create_async_engine(f"sqlite+aiosqlite:///{legacy_db}", echo=False)
    try:
        await init_db(legacy_engine)
        await init_db(legacy_engine)  # Idempotent re-run
    finally:
        await legacy_engine.dispose()

    with sqlite3.connect(legacy_db) as conn:
        owner_row = conn.execute(
            "SELECT owner_id FROM tasks WHERE id = 'task-legacy-old'"
        ).fetchone()
        assert owner_row == (LEGACY_TASK_OWNER_ID,)
        indexes = [row[1] for row in conn.execute("PRAGMA index_list('tasks')").fetchall()]
        assert "ix_tasks_owner_id" in indexes


@pytest.mark.asyncio
async def test_task_repository_owner_scoping_and_validation(tmp_path):
    """Verify owner_id validation, owner-scoped get/list, legacy isolation, and admin access."""
    db_path = tmp_path / "owner_scope.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}", echo=False)
    session_factory = async_sessionmaker(
        bind=engine, class_=AsyncSession, expire_on_commit=False, autoflush=False
    )

    try:
        await init_db(engine)
        # Insert a legacy row directly to simulate pre-migration data
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                """
                INSERT INTO tasks (
                    id, owner_id, repository_url, user_instruction, status, current_phase,
                    base_branch, working_branch, workspace_path, retry_count, max_retries,
                    created_at, updated_at
                ) VALUES (
                    'task-legacy-row', 'legacy', 'https://github.com/example/leg', 'Legacy',
                    'completed', 'finished', 'main', 'agent/leg', '/tmp/leg', 0, 5,
                    '2026-01-01T00:00:00', '2026-01-01T00:00:00'
                )
                """
            )

        async with session_factory() as session:
            repo = TaskRepository(session)
            for bad_owner in ("", "   ", "legacy", "x" * 129, None):
                with pytest.raises(ValueError):
                    await repo.create_task(
                        task_id="task-bad-owner",
                        owner_id=bad_owner,  # type: ignore[arg-type]
                        repository_url="https://github.com/example/a",
                        user_instruction="Invalid owner",
                        workspace_path="/tmp/a",
                    )

            await repo.create_task(
                task_id="task-alice-1",
                owner_id="alice",
                repository_url="https://github.com/example/a",
                user_instruction="Alice task",
                workspace_path="/tmp/a1",
            )
            await repo.create_task(
                task_id="task-bob-1",
                owner_id="bob",
                repository_url="https://github.com/example/b",
                user_instruction="Bob task",
                workspace_path="/tmp/b1",
            )

            alice_list = await repo.list_tasks(owner_id="alice")
            assert [t.id for t in alice_list] == ["task-alice-1"]

            bob_list = await repo.list_tasks(owner_id="bob")
            assert [t.id for t in bob_list] == ["task-bob-1"]

            # Cross-owner and legacy isolation
            assert await repo.get_task_for_owner("task-alice-1", "alice") is not None
            assert await repo.get_task_for_owner("task-alice-1", "bob") is None
            assert await repo.get_task_for_owner("task-legacy-row", "alice") is None

            # Admin can inspect across owners
            admin_all = await repo.list_tasks(is_admin=True)
            assert {t.id for t in admin_all} == {"task-alice-1", "task-bob-1", "task-legacy-row"}
            assert await repo.get_task_for_owner("task-alice-1", "admin-user", is_admin=True) is not None
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_task_manager_service_requires_explicit_owner_or_admin(tmp_path, test_settings):
    """TaskManagerService.resolve_approval and cancel_task reject missing/invalid owner_id unless is_admin=True."""
    from app.llm.mock import MockLLMClient
    from app.services.task_service import TaskManagerService
    from app.services.workspace_service import WorkspaceService

    db_path = tmp_path / "svc_owner.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}", echo=False)
    session_factory = async_sessionmaker(
        bind=engine, class_=AsyncSession, expire_on_commit=False, autoflush=False
    )
    svc = TaskManagerService(
        llm_client=MockLLMClient(),
        workspace_service=WorkspaceService(root_dir=tmp_path / "ws"),
        settings=test_settings,
    )

    try:
        await init_db(engine)
        async with session_factory() as session:
            repo = TaskRepository(session)
            await repo.create_task(
                task_id="task-svc-alice",
                owner_id="alice",
                repository_url="https://github.com/example/a",
                user_instruction="Service ownership test",
                workspace_path=str(tmp_path / "ws" / "task-svc-alice"),
            )

            for bad_owner in (None, "", "   ", "legacy"):
                with pytest.raises(ValueError):
                    await svc.resolve_approval(
                        "task-svc-alice", "appr-1", True, None, session, owner_id=bad_owner  # type: ignore[arg-type]
                    )
                with pytest.raises(ValueError):
                    await svc.cancel_task("task-svc-alice", session, owner_id=bad_owner)  # type: ignore[arg-type]

            # Cross-owner denied
            assert await svc.cancel_task("task-svc-alice", session, owner_id="bob") is False
            assert await svc.resolve_approval(
                "task-svc-alice", "appr-1", True, None, session, owner_id="bob"
            ) is False

            # Explicit admin can cancel
            assert await svc.cancel_task("task-svc-alice", session, is_admin=True) is True
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_legacy_approval_without_payload_hash_fails_closed_and_migration_is_idempotent(tmp_path):
    """Legacy approval_requests rows without payload_hash fail closed, and payload_hash migration is idempotent."""
    from sqlalchemy import text
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
    from app.database.repository import TaskRepository, canonical_payload_hash
    from app.database.session import init_db

    db_path = tmp_path / "legacy_approval.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}", echo=False)
    try:
        async with engine.begin() as conn:
            await conn.execute(
                text(
                    """
                    CREATE TABLE tasks (
                        id VARCHAR(64) PRIMARY KEY,
                        owner_id VARCHAR(128) NOT NULL DEFAULT 'legacy',
                        repository_url VARCHAR(512) NOT NULL,
                        user_instruction TEXT NOT NULL,
                        status VARCHAR(32) NOT NULL,
                        current_phase VARCHAR(32) NOT NULL,
                        base_branch VARCHAR(128) NOT NULL,
                        working_branch VARCHAR(128) NOT NULL,
                        workspace_path VARCHAR(512) NOT NULL,
                        commit_sha VARCHAR(64),
                        pull_request_url VARCHAR(512),
                        plan_json TEXT,
                        tool_history_json TEXT,
                        modified_files_json TEXT,
                        test_results_json TEXT,
                        review_summary TEXT,
                        retry_count INTEGER NOT NULL DEFAULT 0,
                        max_retries INTEGER NOT NULL DEFAULT 5,
                        error_message TEXT,
                        created_at DATETIME NOT NULL,
                        updated_at DATETIME NOT NULL
                    )
                    """
                )
            )
            await conn.execute(
                text(
                    """
                    CREATE TABLE approval_requests (
                        id VARCHAR(64) PRIMARY KEY,
                        task_id VARCHAR(64) NOT NULL,
                        action_type VARCHAR(64) NOT NULL,
                        tool_name VARCHAR(64) NOT NULL,
                        action_payload TEXT NOT NULL,
                        status VARCHAR(32) NOT NULL,
                        reviewer_feedback TEXT,
                        requested_at DATETIME NOT NULL,
                        resolved_at DATETIME
                    )
                    """
                )
            )
            await conn.execute(
                text(
                    """
                    INSERT INTO tasks (
                        id, owner_id, repository_url, user_instruction, status, current_phase,
                        base_branch, working_branch, workspace_path, retry_count, max_retries,
                        created_at, updated_at
                    ) VALUES (
                        'task-legacy-appr', 'alice', 'https://github.com/example/a', 'test',
                        'paused_for_approval', 'coding', 'main', 'agent/a', '/tmp/a', 0, 5,
                        '2026-01-01 00:00:00', '2026-01-01 00:00:00'
                    )
                    """
                )
            )
            await conn.execute(
                text(
                    """
                    INSERT INTO approval_requests (
                        id, task_id, action_type, tool_name, action_payload, status, requested_at
                    ) VALUES (
                        'appr-legacy-null', 'task-legacy-appr', 'tool_execution', 'delete_file',
                        '{"file_path":"a.py"}', 'approved', '2026-01-01 00:00:00'
                    )
                    """
                )
            )

        # Idempotent migration adds payload_hash column without breaking existing rows
        await init_db(engine)
        await init_db(engine)

        async with engine.begin() as conn:
            cols = {
                str(r["name"])
                for r in (await conn.execute(text("PRAGMA table_info('approval_requests')"))).mappings().all()
            }
        assert "payload_hash" in cols

        sf = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)
        async with sf() as session:
            repo = TaskRepository(session)
            ok = await repo.consume_approved_request(
                approval_id="appr-legacy-null",
                task_id="task-legacy-appr",
                tool_name="delete_file",
                payload_hash=canonical_payload_hash({"file_path": "a.py"}),
            )
            assert ok is False
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_h2_resolve_approval_request_task_scoping_pending_guard_and_concurrency(tmp_path):
    """H2: resolve_approval_request rejects cross-task targeting, re-resolution, and concurrent double-resolution."""
    import asyncio
    from app.models.db_models import ApprovalRequestModel

    db_path = tmp_path / "h2_approval_scope.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")
    sf = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)

    try:
        await init_db(engine)

        async with sf() as s:
            repo = TaskRepository(s)
            await repo.create_task(
                task_id="task-h2-a",
                owner_id="alice",
                repository_url="https://github.com/example/a",
                user_instruction="Task A",
                workspace_path="/tmp/ws_h2_a",
            )
            await repo.create_task(
                task_id="task-h2-b",
                owner_id="bob",
                repository_url="https://github.com/example/b",
                user_instruction="Task B",
                workspace_path="/tmp/ws_h2_b",
            )
            await repo.create_approval_request(
                approval_id="appr-h2-b",
                task_id="task-h2-b",
                action_type="tool_execution",
                tool_name="delete_file",
                action_payload={"file_path": "secret.py"},
            )
            await repo.create_approval_request(
                approval_id="appr-h2-conc",
                task_id="task-h2-a",
                action_type="tool_execution",
                tool_name="delete_file",
                action_payload={"file_path": "conc.py"},
            )

        # 1. Task A cannot resolve Task B's approval, and Task B's approval stays PENDING
        async with sf() as s_cross:
            cross_res = await TaskRepository(s_cross).resolve_approval_request(
                approval_id="appr-h2-b",
                approved=True,
                reviewer_feedback="cross-task attempt",
                task_id="task-h2-a",
            )
            assert cross_res is None

        async with sf() as s_check:
            row_b = (
                await s_check.execute(
                    select(ApprovalRequestModel).where(ApprovalRequestModel.id == "appr-h2-b")
                )
            ).scalar_one()
            assert row_b.status == ApprovalStatus.PENDING.value
            assert row_b.resolved_at is None
            assert row_b.reviewer_feedback is None

        # 2. Valid resolution succeeds once, and a second resolution attempt returns None
        async with sf() as s_valid:
            first_res = await TaskRepository(s_valid).resolve_approval_request(
                approval_id="appr-h2-b",
                approved=True,
                reviewer_feedback="legitimate",
                task_id="task-h2-b",
            )
            assert first_res is not None
            assert first_res.status == ApprovalStatus.APPROVED.value

            second_res = await TaskRepository(s_valid).resolve_approval_request(
                approval_id="appr-h2-b",
                approved=False,
                reviewer_feedback="cannot flip decision",
                task_id="task-h2-b",
            )
            assert second_res is None

        async with sf() as s_verify:
            row_b2 = (
                await s_verify.execute(
                    select(ApprovalRequestModel).where(ApprovalRequestModel.id == "appr-h2-b")
                )
            ).scalar_one()
            assert row_b2.status == ApprovalStatus.APPROVED.value
            assert row_b2.reviewer_feedback == "legitimate"

        # 3. Concurrent resolution attempts across two sessions allow at most one winner
        async def _try_resolve(approved: bool, fb: str):
            async with sf() as s_c:
                return await TaskRepository(s_c).resolve_approval_request(
                    approval_id="appr-h2-conc",
                    approved=approved,
                    reviewer_feedback=fb,
                    task_id="task-h2-a",
                )

        c1, c2 = await asyncio.gather(
            _try_resolve(True, "winner-1"),
            _try_resolve(False, "winner-2"),
        )
        winners = [r for r in (c1, c2) if r is not None]
        assert len(winners) == 1
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_h5_sqlite_pragmas_and_concurrent_writes(tmp_path, monkeypatch):
    """H5: File-backed SQLite enables WAL, busy_timeout, foreign_keys, and handles concurrent writes."""
    import asyncio
    from sqlalchemy import text
    from app.config.settings import Settings
    import app.database.session as db_session

    db_file = tmp_path / "h5_pragmas.db"
    settings = Settings(app_env="testing", database_url=f"sqlite+aiosqlite:///{db_file}")
    await db_session.dispose_db()
    monkeypatch.setattr(db_session, "get_settings", lambda: settings)

    try:
        engine = db_session.get_engine()
        await db_session.init_db(engine)
        sf = db_session.get_session_factory()

        async with sf() as s:
            jm = (await s.execute(text("PRAGMA journal_mode"))).scalar_one()
            bt = (await s.execute(text("PRAGMA busy_timeout"))).scalar_one()
            fk = (await s.execute(text("PRAGMA foreign_keys"))).scalar_one()
            sync_mode = (await s.execute(text("PRAGMA synchronous"))).scalar_one()
            assert str(jm).lower() == "wal"
            assert int(bt) == db_session.DEFAULT_SQLITE_BUSY_TIMEOUT_MS
            assert int(fk) == 1
            assert int(sync_mode) == 1  # NORMAL

        async def _write_task(idx: int):
            async with sf() as ws_sess:
                repo = TaskRepository(ws_sess)
                tid = f"task-h5-conc-{idx}"
                await repo.create_task(
                    task_id=tid,
                    owner_id="owner-h5",
                    repository_url="https://github.com/org/repo.git",
                    user_instruction=f"Task {idx}",
                    workspace_path=str(tmp_path / tid),
                )
                await repo.record_tool_call(
                    task_id=tid,
                    call_id=f"call-h5-{idx}",
                    tool_name="read_file",
                    input_args={"file_path": "a.py"},
                )

        await asyncio.gather(*[_write_task(i) for i in range(10)])
    finally:
        await db_session.dispose_db()


@pytest.mark.asyncio
async def test_h5_dispose_db_reinitialization_and_rollback_on_cancel(tmp_path, monkeypatch):
    """H5: dispose_db() blocks new sessions during disposal, allows reinit, and get_db_session rolls back on cancel."""
    import asyncio
    from app.config.settings import Settings
    from app.models.db_models import TaskModel
    import app.database.session as db_session

    db_file = tmp_path / "h5_lifecycle.db"
    settings = Settings(app_env="testing", database_url=f"sqlite+aiosqlite:///{db_file}")
    await db_session.dispose_db()
    monkeypatch.setattr(db_session, "get_settings", lambda: settings)

    try:
        await db_session.init_db()
        engine1 = db_session.get_engine()
        orig_dispose = engine1.dispose
        dispose_entered = asyncio.Event()
        release_dispose = asyncio.Event()

        async def gated_dispose(self_eng):
            dispose_entered.set()
            await release_dispose.wait()
            await orig_dispose()

        monkeypatch.setattr(type(engine1), "dispose", gated_dispose)

        dispose_task = asyncio.create_task(db_session.dispose_db())
        await dispose_entered.wait()

        with pytest.raises(RuntimeError, match="disposal is in progress"):
            db_session.get_engine()
        with pytest.raises(RuntimeError, match="disposal is in progress"):
            db_session.get_session_factory()

        release_dispose.set()
        await dispose_task

        # Reinitialize cleanly after disposal
        engine2 = db_session.get_engine()
        assert engine2 is not engine1

        # get_db_session rolls back on asyncio.CancelledError
        gen = db_session.get_db_session()
        sess = await gen.__anext__()
        sess.add(
            TaskModel(
                id="task-h5-cancel-rb",
                owner_id="owner-h5",
                repository_url="https://github.com/org/repo.git",
                user_instruction="Should rollback",
                working_branch="agent-fix/rb",
                workspace_path=str(tmp_path / "rb"),
            )
        )
        await sess.flush()
        with pytest.raises(asyncio.CancelledError):
            await gen.athrow(asyncio.CancelledError())

        sf = db_session.get_session_factory()
        async with sf() as check_s:
            row = await TaskRepository(check_s).get_task("task-h5-cancel-rb")
            assert row is None
    finally:
        await db_session.dispose_db()


@pytest.mark.asyncio
async def test_h5_concurrent_dispose_db_calls_block_recreation_until_all_complete(tmp_path, monkeypatch):
    """H5: Two concurrent dispose_db() calls serialize disposal and block engine recreation until finished."""
    import asyncio
    from app.config.settings import Settings
    import app.database.session as db_session

    db_file = tmp_path / "h5_conc_dispose.db"
    settings = Settings(app_env="testing", database_url=f"sqlite+aiosqlite:///{db_file}")
    await db_session.dispose_db()
    monkeypatch.setattr(db_session, "get_settings", lambda: settings)

    try:
        await db_session.init_db()
        engine1 = db_session.get_engine()
        orig_dispose = engine1.dispose
        dispose_entered = asyncio.Event()
        release_dispose = asyncio.Event()
        dispose_calls = 0

        async def gated_dispose(self_eng):
            nonlocal dispose_calls
            dispose_calls += 1
            dispose_entered.set()
            await release_dispose.wait()
            await orig_dispose()

        monkeypatch.setattr(type(engine1), "dispose", gated_dispose)

        d1 = asyncio.create_task(db_session.dispose_db())
        await dispose_entered.wait()
        d2 = asyncio.create_task(db_session.dispose_db())
        await asyncio.sleep(0)  # Let d2 join _dispose_task

        # Neither d1 nor d2 has completed, so engine recreation must still be blocked
        with pytest.raises(RuntimeError, match="disposal is in progress"):
            db_session.get_engine()
        with pytest.raises(RuntimeError, match="disposal is in progress"):
            db_session.get_session_factory()

        release_dispose.set()
        await asyncio.gather(d1, d2)
        assert dispose_calls == 1

        engine2 = db_session.get_engine()
        assert engine2 is not engine1
    finally:
        await db_session.dispose_db()
