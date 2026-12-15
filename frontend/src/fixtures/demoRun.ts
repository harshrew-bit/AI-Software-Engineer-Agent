import type {
  AgentPlan,
  PendingApproval,
  TaskDetailResponse,
  TaskEvent,
  TaskStatus,
  TestExecutionSummary,
  ToolExecutionRecord,
  WorkflowPhase,
} from '../types/task';

export const DEMO_TASK_ID = 'demo-hello-endpoint';
export const DEMO_TOTAL_MS = 40_000;
export const DEMO_APPROVAL_AT_MS = 34_000;

export type DemoApprovalDecision = 'pending' | 'approved' | 'rejected';

export interface DemoResolvedState {
  task: TaskDetailResponse;
  diff: string;
  events: TaskEvent[];
  waitingForApproval: boolean;
}

const BASE_TIME_MS = Date.parse('2026-12-15T10:00:00.000Z');
const atOffsetIso = (ms: number): string => new Date(BASE_TIME_MS + ms).toISOString();

const DIFF_ROUTES_ONLY = `diff --git a/app/api/routes.py b/app/api/routes.py
index 4d81a2c..9b73e11 100644
--- a/app/api/routes.py
+++ b/app/api/routes.py
@@ -14,6 +14,12 @@ router = APIRouter(prefix="/api/v1", tags=["tasks"])
 @router.get("/health")
 async def health_check():
     return {"status": "ok"}
+
+
+@router.get("/hello")
+async def hello_endpoint() -> dict[str, str]:
+    """Return a JSON greeting for callers checking the /hello route."""
+    return {"message": "Hello, world!"}
`;

const DIFF_WITH_FAILING_TEST = `${DIFF_ROUTES_ONLY}diff --git a/tests/unit/test_hello.py b/tests/unit/test_hello.py
new file mode 100644
index 0000000..c2e8a10
--- /dev/null
+++ b/tests/unit/test_hello.py
@@ -0,0 +1,11 @@
+from fastapi.testclient import TestClient
+
+from app.main import app
+
+client = TestClient(app)
+
+
+def test_hello_endpoint() -> None:
+    response = client.get("/api/v1/hello")
+    assert response.status_code == 200
+    assert response.json() == {"greeting": "Hello, world!"}
`;

const DIFF_FINAL = `${DIFF_ROUTES_ONLY}diff --git a/tests/unit/test_hello.py b/tests/unit/test_hello.py
new file mode 100644
index 0000000..f81d309
--- /dev/null
+++ b/tests/unit/test_hello.py
@@ -0,0 +1,11 @@
+from fastapi.testclient import TestClient
+
+from app.main import app
+
+client = TestClient(app)
+
+
+def test_hello_endpoint() -> None:
+    response = client.get("/api/v1/hello")
+    assert response.status_code == 200
+    assert response.json() == {"message": "Hello, world!"}
`;

const FAILED_TEST_RUN: TestExecutionSummary = {
  command: 'pytest tests/unit/test_hello.py -v',
  passed: false,
  total_tests: 1,
  failures: 1,
  errors: 0,
  exit_code: 1,
  duration_seconds: 0.18,
  stdout: `============================= test session starts ==============================
collected 1 item

tests/unit/test_hello.py::test_hello_endpoint FAILED                     [100%]

=================================== FAILURES ===================================
_____________________________ test_hello_endpoint ______________________________

    def test_hello_endpoint() -> None:
        response = client.get("/api/v1/hello")
        assert response.status_code == 200
>       assert response.json() == {"greeting": "Hello, world!"}
E       AssertionError: assert {'message': 'Hello, world!'} == {'greeting': 'Hello, world!'}
E         Diff:
E         - {'greeting': 'Hello, world!'}
E         + {'message': 'Hello, world!'}

tests/unit/test_hello.py:11: AssertionError
=========================== 1 failed in 0.18s ============================`,
  stderr: '',
};

const PASSED_TEST_RUN: TestExecutionSummary = {
  command: 'pytest tests/unit/test_hello.py -v',
  passed: true,
  total_tests: 1,
  failures: 0,
  errors: 0,
  exit_code: 0,
  duration_seconds: 0.14,
  stdout: `============================= test session starts ==============================
collected 1 item

tests/unit/test_hello.py::test_hello_endpoint PASSED                     [100%]

============================== 1 passed in 0.14s ===============================`,
  stderr: '',
};

const DEMO_PENDING_APPROVAL: PendingApproval = {
  approval_id: 'appr_demo_hello_pr',
  id: 'appr_demo_hello_pr',
  action_type: 'pull_request',
  tool_name: 'publish_pull_request',
  action_payload: {
    repository: 'harshrew-bit/AI-Software-Engineer-Agent',
    base_branch: 'main',
    working_branch: 'agent/add-hello-endpoint',
    commit_sha: 'a4f9c2e',
    title: 'feat: add /hello endpoint with unit test',
  },
  payload: {
    repository: 'harshrew-bit/AI-Software-Engineer-Agent',
    base_branch: 'main',
    working_branch: 'agent/add-hello-endpoint',
    commit_sha: 'a4f9c2e',
    title: 'feat: add /hello endpoint with unit test',
  },
  reason:
    'Publishing branch agent/add-hello-endpoint (commit a4f9c2e) and finalizing pull request step requires human sign-off. In this demo, no remote push or external PR is created.',
  status: 'pending',
  created_at: atOffsetIso(DEMO_APPROVAL_AT_MS),
};

function buildPlan(elapsedMs: number): AgentPlan | null {
  if (elapsedMs < 11_000) return null;

  const step1Done = elapsedMs >= 16_500;
  const step2Done = elapsedMs >= 19_500;
  const step3Done = elapsedMs >= 29_500;

  return {
    objective: 'Add a GET /hello endpoint with a unit test and verify the suite passes.',
    architecture_overview:
      'Add a lightweight FastAPI /hello route in app/api/routes.py returning {"message": "Hello, world!"} and verify status code 200 and JSON payload with TestClient.',
    current_step_index: step3Done ? 2 : step2Done ? 2 : step1Done ? 1 : 0,
    steps: [
      {
        step_id: 1,
        title: 'Add /hello route handler',
        description: 'Define GET /api/v1/hello in app/api/routes.py returning a JSON greeting.',
        target_files: ['app/api/routes.py'],
        status: step1Done ? 'completed' : elapsedMs >= 13_500 ? 'in_progress' : 'pending',
        completed: step1Done,
      },
      {
        step_id: 2,
        title: 'Write unit test for /hello',
        description: 'Create tests/unit/test_hello.py exercising GET /api/v1/hello via TestClient.',
        target_files: ['tests/unit/test_hello.py'],
        status: step2Done ? 'completed' : elapsedMs >= 16_500 ? 'in_progress' : 'pending',
        completed: step2Done,
      },
      {
        step_id: 3,
        title: 'Run tests and fix failures',
        description: 'Execute pytest in the isolated sandbox and resolve any failing assertions.',
        target_files: ['tests/unit/test_hello.py'],
        status: step3Done ? 'completed' : elapsedMs >= 19_500 ? 'in_progress' : 'pending',
        completed: step3Done,
      },
    ],
  };
}

interface TimelineToolMilestone {
  atMs: number;
  record: ToolExecutionRecord;
}

const TOOL_MILESTONES: TimelineToolMilestone[] = [
  {
    atMs: 3_000,
    record: {
      call_id: 'call_demo_01',
      tool_name: 'list_files',
      input_args: { path: '.', max_depth: 2 },
      output: 'app/api/routes.py\napp/main.py\ntests/unit/\npyproject.toml',
      exit_code: 0,
      execution_time_ms: 42,
      requires_approval: false,
      approval_status: 'not_required',
      timestamp: atOffsetIso(3_000),
    },
  },
  {
    atMs: 6_000,
    record: {
      call_id: 'call_demo_02',
      tool_name: 'read_file',
      input_args: { path: 'app/api/routes.py', start_line: 1, end_line: 25 },
      output:
        'router = APIRouter(prefix="/api/v1", tags=["tasks"])\n\n@router.get("/health")\nasync def health_check():\n    return {"status": "ok"}',
      exit_code: 0,
      execution_time_ms: 28,
      requires_approval: false,
      approval_status: 'not_required',
      timestamp: atOffsetIso(6_000),
    },
  },
  {
    atMs: 14_000,
    record: {
      call_id: 'call_demo_03',
      tool_name: 'modify_file',
      input_args: {
        path: 'app/api/routes.py',
        summary: 'Add GET /hello route returning {"message": "Hello, world!"}',
      },
      output: 'Updated app/api/routes.py (+6 lines)',
      exit_code: 0,
      execution_time_ms: 115,
      requires_approval: false,
      approval_status: 'not_required',
      timestamp: atOffsetIso(14_000),
    },
  },
  {
    atMs: 17_000,
    record: {
      call_id: 'call_demo_04',
      tool_name: 'create_file',
      input_args: {
        path: 'tests/unit/test_hello.py',
        summary: 'Add initial test_hello_endpoint test case',
      },
      output: 'Created tests/unit/test_hello.py (11 lines)',
      exit_code: 0,
      execution_time_ms: 94,
      requires_approval: false,
      approval_status: 'not_required',
      timestamp: atOffsetIso(17_000),
    },
  },
  {
    atMs: 20_000,
    record: {
      call_id: 'call_demo_05',
      tool_name: 'run_tests',
      input_args: { argv: ['pytest', 'tests/unit/test_hello.py', '-v'] },
      output: FAILED_TEST_RUN.stdout,
      error: '1 failed in 0.18s',
      exit_code: 1,
      execution_time_ms: 180,
      requires_approval: false,
      approval_status: 'not_required',
      timestamp: atOffsetIso(20_000),
    },
  },
  {
    atMs: 26_500,
    record: {
      call_id: 'call_demo_06',
      tool_name: 'modify_file',
      input_args: {
        path: 'tests/unit/test_hello.py',
        summary: 'Align expected response key with {"message": "Hello, world!"}',
      },
      output: 'Updated tests/unit/test_hello.py (1 line changed)',
      exit_code: 0,
      execution_time_ms: 88,
      requires_approval: false,
      approval_status: 'not_required',
      timestamp: atOffsetIso(26_500),
    },
  },
  {
    atMs: 29_500,
    record: {
      call_id: 'call_demo_07',
      tool_name: 'run_tests',
      input_args: { argv: ['pytest', 'tests/unit/test_hello.py', '-v'] },
      output: PASSED_TEST_RUN.stdout,
      exit_code: 0,
      execution_time_ms: 140,
      requires_approval: false,
      approval_status: 'not_required',
      timestamp: atOffsetIso(29_500),
    },
  },
  {
    atMs: 32_500,
    record: {
      call_id: 'call_demo_08',
      tool_name: 'git_commit',
      input_args: { message: 'feat: add /hello endpoint with unit test' },
      output: '[agent/add-hello-endpoint a4f9c2e] feat: add /hello endpoint with unit test',
      exit_code: 0,
      execution_time_ms: 63,
      requires_approval: false,
      approval_status: 'not_required',
      timestamp: atOffsetIso(32_500),
    },
  },
];

interface TimelineEventMilestone {
  atMs: number;
  event: TaskEvent;
}

const EVENT_MILESTONES: TimelineEventMilestone[] = [
  {
    atMs: 0,
    event: {
      task_id: DEMO_TASK_ID,
      event_type: 'workspace_init',
      phase: 'initialized',
      message: 'Sandbox workspace prepared on branch agent/add-hello-endpoint',
      data: { base_branch: 'main', working_branch: 'agent/add-hello-endpoint' },
      timestamp: atOffsetIso(0),
    },
  },
  {
    atMs: 2_000,
    event: {
      task_id: DEMO_TASK_ID,
      event_type: 'repository_analysis',
      phase: 'repository_analysis',
      message: 'Inspecting FastAPI routers and existing test structure',
      data: { files_scanned: 14 },
      timestamp: atOffsetIso(2_000),
    },
  },
  {
    atMs: 8_500,
    event: {
      task_id: DEMO_TASK_ID,
      event_type: 'planning',
      phase: 'planning',
      message: 'Drafting implementation plan for GET /hello and unit tests',
      data: {},
      timestamp: atOffsetIso(8_500),
    },
  },
  {
    atMs: 11_000,
    event: {
      task_id: DEMO_TASK_ID,
      event_type: 'planning_completed',
      phase: 'planning',
      message: 'Implementation plan ready with 3 steps',
      data: { steps: 3 },
      timestamp: atOffsetIso(11_000),
    },
  },
  {
    atMs: 13_500,
    event: {
      task_id: DEMO_TASK_ID,
      event_type: 'coding',
      phase: 'coding',
      message: 'Implementing /hello route handler and unit test',
      data: { target_files: ['app/api/routes.py', 'tests/unit/test_hello.py'] },
      timestamp: atOffsetIso(13_500),
    },
  },
  {
    atMs: 19_500,
    event: {
      task_id: DEMO_TASK_ID,
      event_type: 'testing',
      phase: 'testing',
      message: 'Running pytest on tests/unit/test_hello.py inside sandbox',
      data: { command: 'pytest tests/unit/test_hello.py -v' },
      timestamp: atOffsetIso(19_500),
    },
  },
  {
    atMs: 21_000,
    event: {
      task_id: DEMO_TASK_ID,
      event_type: 'testing_completed',
      phase: 'testing',
      message: 'Initial test run failed: JSON key mismatch (greeting vs message)',
      data: { passed: false, failures: 1 },
      timestamp: atOffsetIso(21_000),
    },
  },
  {
    atMs: 23_000,
    event: {
      task_id: DEMO_TASK_ID,
      event_type: 'debugging',
      phase: 'debugging',
      message: 'Analyzing failing assertion traceback in tests/unit/test_hello.py',
      data: { retry_count: 1 },
      timestamp: atOffsetIso(23_000),
    },
  },
  {
    atMs: 25_000,
    event: {
      task_id: DEMO_TASK_ID,
      event_type: 'debugging_completed',
      phase: 'debugging',
      message: 'Identified mismatch: route emits "message", test asserted "greeting"',
      data: { retry_count: 1 },
      timestamp: atOffsetIso(25_000),
    },
  },
  {
    atMs: 28_500,
    event: {
      task_id: DEMO_TASK_ID,
      event_type: 'testing',
      phase: 'testing',
      message: 'Re-running pytest after self-healing edit',
      data: { command: 'pytest tests/unit/test_hello.py -v' },
      timestamp: atOffsetIso(28_500),
    },
  },
  {
    atMs: 30_000,
    event: {
      task_id: DEMO_TASK_ID,
      event_type: 'testing_completed',
      phase: 'testing',
      message: 'All tests passed (1/1)',
      data: { passed: true, total_tests: 1 },
      timestamp: atOffsetIso(30_000),
    },
  },
  {
    atMs: 31_000,
    event: {
      task_id: DEMO_TASK_ID,
      event_type: 'review_completed',
      phase: 'review',
      message: 'Unified diff reviewed with 2 changed files and zero issues',
      data: { modified_files: ['app/api/routes.py', 'tests/unit/test_hello.py'] },
      timestamp: atOffsetIso(31_000),
    },
  },
  {
    atMs: 32_500,
    event: {
      task_id: DEMO_TASK_ID,
      event_type: 'commit_completed',
      phase: 'commit',
      message: 'Committed changes locally at a4f9c2e',
      data: { commit_sha: 'a4f9c2e1b8d034e7f129ab45c67890de12345678' },
      timestamp: atOffsetIso(32_500),
    },
  },
  {
    atMs: 34_000,
    event: {
      task_id: DEMO_TASK_ID,
      event_type: 'approval_required',
      phase: 'pull_request',
      message: 'Human approval requested before pull request publication step',
      data: {
        approval_id: 'appr_demo_hello_pr',
        action_type: 'pull_request',
      },
      timestamp: atOffsetIso(34_000),
    },
  },
];

export function resolveDemoState(
  elapsedMs: number,
  decision: DemoApprovalDecision,
  feedback: string | null,
  cancelled: boolean
): DemoResolvedState {
  const clamped = Math.max(0, Math.min(elapsedMs, DEMO_TOTAL_MS));

  let currentPhase: WorkflowPhase = 'initialized';
  if (clamped >= 39_500 && decision === 'approved') currentPhase = 'finished';
  else if (clamped >= 33_500) currentPhase = 'pull_request';
  else if (clamped >= 32_000) currentPhase = 'commit';
  else if (clamped >= 30_500) currentPhase = 'review';
  else if (clamped >= 28_500) currentPhase = 'testing';
  else if (clamped >= 25_500) currentPhase = 'coding';
  else if (clamped >= 23_000) currentPhase = 'debugging';
  else if (clamped >= 19_500) currentPhase = 'testing';
  else if (clamped >= 13_500) currentPhase = 'coding';
  else if (clamped >= 8_500) currentPhase = 'planning';
  else if (clamped >= 2_000) currentPhase = 'repository_analysis';

  const waitingForApproval =
    !cancelled && clamped >= DEMO_APPROVAL_AT_MS && decision === 'pending';

  let status: TaskStatus = 'running';
  if (cancelled || decision === 'rejected') {
    status = 'cancelled';
  } else if (waitingForApproval) {
    status = 'paused_for_approval';
  } else if (clamped >= DEMO_TOTAL_MS && decision === 'approved') {
    status = 'completed';
  }

  const modifiedFiles: string[] = [];
  if (clamped >= 14_000) modifiedFiles.push('app/api/routes.py');
  if (clamped >= 17_000) modifiedFiles.push('tests/unit/test_hello.py');

  let diff = '';
  if (clamped >= 26_500) diff = DIFF_FINAL;
  else if (clamped >= 17_000) diff = DIFF_WITH_FAILING_TEST;
  else if (clamped >= 14_000) diff = DIFF_ROUTES_ONLY;

  const testResults: TestExecutionSummary[] = [];
  if (clamped >= 20_500) testResults.push(FAILED_TEST_RUN);
  if (clamped >= 29_500) testResults.push(PASSED_TEST_RUN);

  const toolHistory: ToolExecutionRecord[] = TOOL_MILESTONES.filter(
    (m) => m.atMs <= clamped
  ).map((m) => m.record);

  const events: TaskEvent[] = EVENT_MILESTONES.filter(
    (m) => m.atMs <= clamped
  ).map((m) => m.event);

  if (decision === 'approved' && clamped >= DEMO_APPROVAL_AT_MS) {
    events.push({
      task_id: DEMO_TASK_ID,
      event_type: 'approval_resolved',
      phase: 'pull_request',
      message: feedback
        ? `Approval granted with feedback: "${feedback}"`
        : 'Pull request approval granted by reviewer',
      data: {
        approval_id: 'appr_demo_hello_pr',
        approved: true,
        ...(feedback ? { feedback } : {}),
      },
      timestamp: atOffsetIso(DEMO_APPROVAL_AT_MS + 500),
    });

    if (clamped >= 37_500) {
      toolHistory.push({
        call_id: 'call_demo_09',
        tool_name: 'publish_pull_request',
        input_args: {
          base_branch: 'main',
          working_branch: 'agent/add-hello-endpoint',
          commit_sha: 'a4f9c2e',
          simulated: true,
        },
        output: 'Simulated completion: no external branch push or PR created in demo mode.',
        exit_code: 0,
        execution_time_ms: 95,
        requires_approval: true,
        approval_status: 'approved',
        timestamp: atOffsetIso(37_500),
      });

      events.push({
        task_id: DEMO_TASK_ID,
        event_type: 'pull_request_completed',
        phase: 'pull_request',
        message: 'Pull request stage simulated cleanly (no external PR created)',
        data: { simulated: true, branch: 'agent/add-hello-endpoint' },
        timestamp: atOffsetIso(37_500),
      });
    }

    if (clamped >= DEMO_TOTAL_MS) {
      events.push({
        task_id: DEMO_TASK_ID,
        event_type: 'task_completed',
        phase: 'finished',
        message: 'Simulated run completed successfully',
        data: { simulated: true },
        timestamp: atOffsetIso(DEMO_TOTAL_MS),
      });
    }
  } else if (decision === 'rejected' && clamped >= DEMO_APPROVAL_AT_MS) {
    events.push({
      task_id: DEMO_TASK_ID,
      event_type: 'approval_resolved',
      phase: 'pull_request',
      message: feedback
        ? `Approval rejected with feedback: "${feedback}"`
        : 'Pull request action rejected by reviewer',
      data: {
        approval_id: 'appr_demo_hello_pr',
        approved: false,
        ...(feedback ? { feedback } : {}),
      },
      timestamp: atOffsetIso(DEMO_APPROVAL_AT_MS + 500),
    });
  }

  const retryCount = clamped >= 23_000 ? 1 : 0;
  const commitSha =
    clamped >= 32_500 ? 'a4f9c2e1b8d034e7f129ab45c67890de12345678' : null;

  const task: TaskDetailResponse = {
    id: DEMO_TASK_ID,
    repository_url: 'https://github.com/harshrew-bit/AI-Software-Engineer-Agent',
    user_instruction: 'Add a /hello endpoint with a unit test.',
    status,
    current_phase: currentPhase,
    base_branch: 'main',
    working_branch: 'agent/add-hello-endpoint',
    commit_sha: commitSha,
    // Never link to a pull request that does not exist
    pull_request_url: null,
    plan: buildPlan(clamped),
    retry_count: retryCount,
    created_at: atOffsetIso(0),
    updated_at: atOffsetIso(clamped),
    error_message: null,
    tool_history: toolHistory,
    modified_files: modifiedFiles,
    test_results: testResults,
    pending_approval: waitingForApproval ? DEMO_PENDING_APPROVAL : null,
  };

  return {
    task,
    diff,
    events,
    waitingForApproval,
  };
}
