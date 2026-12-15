import * as fs from "fs";

import { describe, it, expect, mock, spyOn } from "bun:test";
import { nodeClock } from "@/node/utils/hostClock";
import type { ToolExecutionOptions } from "ai";

import type { ToolConfiguration } from "@/common/utils/tools/tools";
import {
  RUN_TASK_SNAPSHOT_LOOKUP_MS,
  TOOL_TEXT_PAGE_MAX_CHARS,
} from "@/common/constants/toolLimits";
import {
  COMPLETED_REPORT_REFETCH_NOTE,
  TaskAwaitToolResultSchema,
  TOOL_DEFINITIONS,
} from "@/common/utils/tools/toolDefinitions";
import type { WorkflowRunRecord, WorkflowRunStatus } from "@/common/types/workflow";
import { createTaskAwaitTool } from "./task_await";
import { TestTempDir, createFakeWorkspaceTurnManager, createTestToolConfig } from "./testHelpers";
import type { BackgroundProcessManager } from "@/node/services/backgroundProcessManager";
import * as patchArtifacts from "@/node/services/subagentGitPatchArtifacts";
import {
  ForegroundWaitBackgroundedError,
  InterruptedAgentTaskSnapshotError,
  type AgentTaskReport,
  type TaskService,
} from "@/node/services/taskService";
import type { WorkspaceTurnTaskHandleRecord } from "@/node/services/taskHandleStore";
import type {
  WorkspaceTurnManager,
  WorkspaceTurnWaitResult,
} from "@/node/services/workspaceTurnManager";
import {
  WORKFLOW_CHECKPOINT_RETRY_ERROR_MESSAGE,
  describeFailedWorkflowRunRecovery,
} from "@/common/utils/workflowRetryEligibility";

const mockToolCallOptions: ToolExecutionOptions<unknown> = {
  toolCallId: "test-call-id",
  messages: [],
  context: undefined,
};

describe("timed task_await", () => {
  it.each([
    { input: undefined, parse: false, limit: 1_025, expectedSecs: 600 },
    { input: undefined, parse: true, limit: 1_025, expectedSecs: 600 },
    { input: null, parse: true, limit: 1_025, expectedSecs: 600 },
    { input: 600, parse: true, limit: 1_025, expectedSecs: 600 },
    { input: 0, parse: true, limit: 1_000, expectedSecs: 0 },
    { input: undefined, parse: false, limit: undefined, expectedSecs: 600 },
  ])(
    "passes the original absolute limit to a Bash read ($input, parse=$parse, limit=$limit)",
    async ({ input, parse, limit, expectedSecs }) => {
      using tempDir = new TestTempDir("test-task-await-observation");
      let nowMs = 1_000;
      const getOutput = mock<BackgroundProcessManager["getOutput"]>(() =>
        Promise.resolve({ success: true, status: "running", output: "prefix", elapsed_ms: 0 })
      );
      const manager = {
        getProcess: () => {
          nowMs = 1_030;
          return Promise.resolve({ workspaceId: "parent-workspace", id: "p1" });
        },
        getOutput,
      } as unknown as BackgroundProcessManager;
      const tool = createTaskAwaitTool({
        ...createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" }),
        ...createFakeTaskServices(),
        clock: { ...nodeClock, nowMs: () => nowMs },
        runDeadline:
          limit === undefined ? undefined : { workDeadlineAtMs: 1_025, hardDeadlineAtMs: 2_000 },
        backgroundProcessManager: manager,
      });
      const args = { task_ids: ["bash:p1"], timeout_secs: input };
      expect(
        await tool.execute!(
          parse ? TOOL_DEFINITIONS.task_await.schema.parse(args) : args,
          mockToolCallOptions
        )
      ).toEqual({
        results: [{ status: "running", taskId: "bash:p1", output: "prefix", elapsed_ms: 0 }],
      });
      expect(getOutput.mock.calls[0]?.[3]).toBe(expectedSecs);
      expect(getOutput.mock.calls[0]?.[8]).toBe(limit);
    }
  );

  it.each([
    { waitMs: 0, includeBash: true },
    { waitMs: 25, includeBash: true },
    { waitMs: 25, includeBash: false },
  ])(
    "bounds agent waits with $waitMs ms left (Bash task included: $includeBash)",
    async ({ waitMs, includeBash }) => {
      using tempDir = new TestTempDir("test-task-await-mixed-reserve");
      let nowMs = 1_025 - waitMs;
      const timer = Promise.withResolvers<() => void>();
      const childWaiting = Promise.withResolvers<void>();
      const reportLookup = Promise.withResolvers<AgentTaskReport>();
      const waitForAgentReport = mock<TaskService["waitForAgentReport"]>(() => {
        childWaiting.resolve();
        return reportLookup.promise;
      });
      const tool = createTaskAwaitTool({
        ...createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" }),
        ...createFakeTaskServices({
          listActiveDescendantAgentTaskIds: () => ["t1"],
          isDescendantAgentTask: () => Promise.resolve(true),
          getAgentTaskStatus: () => "running",
          waitForAgentReport,
        }),
        clock: {
          nowMs: () => nowMs,
          setTimer: (fire, delay) => {
            expect(delay).toBe(waitMs || RUN_TASK_SNAPSHOT_LOOKUP_MS);
            timer.resolve(fire);
            return () => undefined;
          },
        },
        runDeadline: { workDeadlineAtMs: 1_025, hardDeadlineAtMs: 2_000 },
        backgroundProcessManager: {
          getProcess: () => Promise.resolve({ workspaceId: "parent-workspace", id: "p1" }),
          getOutput: () =>
            Promise.resolve({ success: true, status: "running", output: "", elapsed_ms: 0 }),
        } as unknown as BackgroundProcessManager,
      });
      const results: unknown = tool.execute!(
        { task_ids: includeBash ? ["bash:p1", "t1"] : ["t1"], min_completed: 2 },
        mockToolCallOptions
      );
      if (waitMs > 0) {
        const [fire] = await Promise.all([timer.promise, childWaiting.promise]);
        nowMs = 1_025;
        fire();
      }
      expect(await results).toMatchObject({
        results: [
          ...(includeBash ? [{ taskId: "bash:p1", status: "running" }] : []),
          { taskId: "t1", status: "running" },
        ],
      });
      expect(waitForAgentReport).toHaveBeenCalledTimes(waitMs === 0 ? 0 : 1);
      if (waitMs > 0) {
        expect(waitForAgentReport.mock.calls[0]?.[1]?.abortSignal?.aborted).toBe(true);
        reportLookup.reject(new Error("Interrupted"));
      }
    }
  );

  it.each([
    { failure: new Error("Timed out waiting for report"), expectedNote: undefined },
    {
      failure: new ForegroundWaitBackgroundedError(),
      expectedNote: "Task sent to background",
    },
  ])(
    "preserves service outcomes in a timed agent wait ($failure)",
    async ({ failure, expectedNote }) => {
      using tempDir = new TestTempDir("test-task-await-timed-report-error");
      const tool = createTaskAwaitTool({
        ...createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" }),
        ...createFakeTaskServices({
          isDescendantAgentTask: () => Promise.resolve(true),
          getAgentTaskStatus: () => "running",
          waitForAgentReport: () => Promise.reject(failure),
        }),
        clock: { ...nodeClock, nowMs: () => 1_000 },
        runDeadline: { workDeadlineAtMs: 2_000, hardDeadlineAtMs: 3_000 },
      });
      const result = TaskAwaitToolResultSchema.parse(
        await tool.execute!({ task_ids: ["t1"] }, mockToolCallOptions)
      ).results[0];
      expect(result).toMatchObject({ taskId: "t1", status: "running" });
      if (expectedNote) {
        expect(result?.status === "running" && result.note).toContain(expectedNote);
      }
    }
  );

  it.each([
    { id: "wfr_demo", start: 1_000 },
    { id: "wst_demo", start: 1_000 },
    { id: "wfr_demo", start: 1_025 },
    { id: "wst_demo", start: 1_025 },
    { id: "t1", start: 1_025 },
  ])("bounds an initial $id lookup in a mixed batch starting at $start", async ({ id, start }) => {
    using tempDir = new TestTempDir("test-task-await-timed-lookup");
    let nowMs: number = start;
    const timer = Promise.withResolvers<() => void>();
    const lookupStarted = Promise.withResolvers<void>();
    const lookup = Promise.withResolvers<null>();
    const getSnapshot = () => {
      lookupStarted.resolve();
      return lookup.promise;
    };
    const getWorkspaceTurnSnapshot =
      mock<WorkspaceTurnManager["getWorkspaceTurnSnapshot"]>(getSnapshot);
    const readAgentTaskReportSnapshot = mock(() => {
      lookupStarted.resolve();
      return new Promise<AgentTaskReport>(() => undefined);
    });
    const tool = createTaskAwaitTool({
      ...createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" }),
      ...createFakeTaskServices({
        getWorkspaceTurnSnapshot,
        isDescendantAgentTask: () => Promise.resolve(true),
        getAgentTaskStatus: () => "reported",
        readAgentTaskReportSnapshot,
      }),
      workflowService: { getRun: getSnapshot },
      clock: {
        nowMs: () => nowMs,
        setTimer: (fire, delay) => {
          expect(delay).toBe(1_025 - start || RUN_TASK_SNAPSHOT_LOOKUP_MS);
          timer.resolve(fire);
          return () => undefined;
        },
      },
      runDeadline: { workDeadlineAtMs: 1_025, hardDeadlineAtMs: 2_000 },
      backgroundProcessManager: {
        getProcess: () => Promise.resolve({ workspaceId: "parent-workspace", id: "p1" }),
        getOutput: () =>
          Promise.resolve({ success: true, status: "running", output: "", elapsed_ms: 0 }),
      } as unknown as BackgroundProcessManager,
    });
    const pending: unknown = tool.execute!({ task_ids: ["bash:p1", id] }, mockToolCallOptions);
    const [fire] = await Promise.all([timer.promise, lookupStarted.promise]);
    nowMs = start === 1_025 ? 1_025 + RUN_TASK_SNAPSHOT_LOOKUP_MS : 1_025;
    fire();
    const [bash, delayed] = TaskAwaitToolResultSchema.parse(await pending).results;
    expect(bash).toMatchObject({ taskId: "bash:p1", status: "running" });
    expect(delayed).toMatchObject({ taskId: id, status: "error" });
    expect(delayed?.status === "error" && delayed.error).toContain("Observation limit reached");
    if (id === "wst_demo") {
      const [owner, handle, options] = getWorkspaceTurnSnapshot.mock.calls[0] ?? [];
      expect([owner, handle]).toEqual(["parent-workspace", id]);
      expect(options?.consumingWorkspaceId).toBe("parent-workspace");
      expect(options?.claimForConsumer?.()).toBe(false);
    }
    lookup.resolve(null);
  });

  it("returns a disk-backed workflow snapshot in the reserve without waiting for completion", async () => {
    using tempDir = new TestTempDir("test-task-await-reserve-snapshot");
    const now = nodeClock.nowMs();
    const getRun = mock(
      () =>
        new Promise<WorkflowRunRecord>((resolve) => {
          // Stand in for an asynchronous storage read that cannot settle on this tick.
          nodeClock.setTimer(() => resolve(createWorkflowRun("running")), 10);
        })
    );
    const tool = createTaskAwaitTool({
      ...createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" }),
      ...createFakeTaskServices(),
      runDeadline: { workDeadlineAtMs: now, hardDeadlineAtMs: now + 2_000 },
      workflowService: { getRun },
    });
    expect(await tool.execute!({ task_ids: ["wfr_demo"] }, mockToolCallOptions)).toMatchObject({
      results: [{ taskId: "wfr_demo", status: "running" }],
    });
    expect(getRun).toHaveBeenCalledTimes(1);
  });

  it("returns the workspace-turn snapshot if expiry races its delivery claim", async () => {
    using tempDir = new TestTempDir("test-task-await-claimed-snapshot");
    let nowMs = 1_000;
    const timer = Promise.withResolvers<() => void>();
    const claimed = Promise.withResolvers<void>();
    const persisted = Promise.withResolvers<WorkspaceTurnTaskHandleRecord>();
    const tool = createTaskAwaitTool({
      ...createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" }),
      ...createFakeTaskServices({
        getWorkspaceTurnSnapshot: (_owner, _handle, options) => {
          expect(options?.claimForConsumer?.()).toBe(true);
          claimed.resolve();
          return persisted.promise;
        },
      }),
      clock: {
        nowMs: () => nowMs,
        setTimer: (fire) => {
          timer.resolve(fire);
          return () => undefined;
        },
      },
      runDeadline: { workDeadlineAtMs: 1_025, hardDeadlineAtMs: 2_000 },
    });
    const pending: unknown = tool.execute!({ task_ids: ["wst_demo"] }, mockToolCallOptions);
    const [fire] = await Promise.all([timer.promise, claimed.promise]);
    nowMs = 1_025;
    fire();
    persisted.resolve({
      kind: "workspace_turn",
      handleId: "wst_demo",
      ownerWorkspaceId: "parent-workspace",
      workspaceId: "child",
      turnId: "turn-1",
      status: "completed",
      createdAt: "2026-06-19T00:00:00.000Z",
      updatedAt: "2026-06-19T00:00:10.000Z",
      createdWorkspace: true,
      disposableWorkspace: false,
      reportMarkdown: "The completed report",
    });
    expect(await pending).toMatchObject({
      results: [
        { taskId: "wst_demo", status: "completed", reportMarkdown: "The completed report" },
      ],
    });
  });
  it("discovers cached Bash jobs and returns ready reports without waiting for acknowledgement", async () => {
    using tempDir = new TestTempDir("test-task-await-timed-discovery");
    const timer = Promise.withResolvers<() => void>();
    const acknowledging = Promise.withResolvers<AbortSignal | undefined>();
    const acknowledgement = Promise.withResolvers<void>();
    let nowMs = 1_000;
    const refreshAllProcesses = mock(() => new Promise<never>(() => undefined));
    const tool = createTaskAwaitTool({
      ...createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" }),
      ...createFakeTaskServices({
        markWorkflowRunTerminalAttentionSettled: (options) => {
          acknowledging.resolve(options.signal);
          return acknowledgement.promise;
        },
      }),
      clock: {
        nowMs: () => nowMs,
        setTimer: (fire) => {
          timer.resolve(fire);
          return () => undefined;
        },
      },
      runDeadline: { workDeadlineAtMs: 1_025, hardDeadlineAtMs: 2_000 },
      backgroundProcessManager: {
        list: refreshAllProcesses,
        listCached: () => [{ workspaceId: "parent-workspace", id: "p1", status: "running" }],
        getProcess: () => Promise.resolve({ workspaceId: "parent-workspace", id: "p1" }),
        getOutput: () =>
          Promise.resolve({ success: true, status: "running", output: "prefix", elapsed_ms: 0 }),
      } as unknown as BackgroundProcessManager,
      workflowService: {
        listRuns: () => Promise.resolve([createWorkflowRun("running")]),
        getRun: () => Promise.resolve(createWorkflowRun("completed")),
      },
    });
    const pending: unknown = tool.execute!({}, mockToolCallOptions);
    const [fire, signal] = await Promise.all([timer.promise, acknowledging.promise]);
    nowMs = 1_025;
    fire();
    expect(await pending).toMatchObject({
      results: [
        { taskId: "bash:p1", status: "running", output: "prefix" },
        { taskId: "wfr_demo", status: "completed" },
      ],
    });
    expect(refreshAllProcesses).not.toHaveBeenCalled();
    expect(signal?.aborted).toBe(true);
    acknowledgement.resolve();
  });

  it("keeps the interrupted status when the saved reason contains 'not found'", async () => {
    using tempDir = new TestTempDir("test-task-await-interrupted");
    const reason = "Task interrupted: resume session not found";
    const tool = createTaskAwaitTool({
      ...createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" }),
      ...createFakeTaskServices({
        isDescendantAgentTask: () => Promise.resolve(true),
        getAgentTaskStatus: () => "interrupted",
        readAgentTaskReportSnapshot: () =>
          Promise.reject(new InterruptedAgentTaskSnapshotError(reason)),
      }),
      clock: { ...nodeClock, nowMs: () => 1_025 },
      runDeadline: { workDeadlineAtMs: 1_025, hardDeadlineAtMs: 2_000 },
    });
    expect(await tool.execute!({ task_ids: ["t1"] }, mockToolCallOptions)).toMatchObject({
      results: [{ taskId: "t1", status: "interrupted", note: reason }],
    });
  });

  it("returns both paging and patch guidance when the patch lookup reaches the limit", async () => {
    using tempDir = new TestTempDir("test-task-await-paged-patch");
    const timer = Promise.withResolvers<() => void>();
    const patchStarted = Promise.withResolvers<void>();
    const patchRead = Promise.withResolvers<null>();
    const read = spyOn(patchArtifacts, "readSubagentGitPatchArtifact").mockImplementationOnce(
      () => {
        patchStarted.resolve();
        return patchRead.promise;
      }
    );
    let nowMs = 1_000;
    const tool = createTaskAwaitTool({
      ...createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" }),
      ...createFakeTaskServices({
        isDescendantAgentTask: () => Promise.resolve(true),
        waitForAgentReport: () =>
          Promise.resolve({ reportMarkdown: "a".repeat(TOOL_TEXT_PAGE_MAX_CHARS + 20) }),
      }),
      clock: {
        nowMs: () => nowMs,
        setTimer: (fire) => {
          timer.resolve(fire);
          return () => undefined;
        },
      },
      runDeadline: { workDeadlineAtMs: 1_025, hardDeadlineAtMs: 2_000 },
    });
    try {
      const pending: unknown = tool.execute!({ task_ids: ["t1"] }, mockToolCallOptions);
      const [fire] = await Promise.all([timer.promise, patchStarted.promise]);
      nowMs = 1_025;
      fire();
      const page = TaskAwaitToolResultSchema.parse(await pending).results[0];
      expect(page).toMatchObject({ status: "completed", nextCharOffset: TOOL_TEXT_PAGE_MAX_CHARS });
      expect(page?.status === "completed" && page.note).toContain("offset_chars");
      expect(page?.status === "completed" && page.note).toContain("task_apply_git_patch");
      expect(page?.status === "completed" && page.artifacts).toBeUndefined();
    } finally {
      patchRead.resolve(null);
      read.mockRestore();
    }
  });

  it("reports incomplete discovery instead of implying there is no work", async () => {
    using tempDir = new TestTempDir("test-task-await-partial-discovery");
    const timer = Promise.withResolvers<() => void>();
    let nowMs = 1_000;
    const tool = createTaskAwaitTool({
      ...createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" }),
      ...createFakeTaskServices({
        listWorkspaceTurnTasks: () => new Promise<never>(() => undefined),
      }),
      clock: {
        nowMs: () => nowMs,
        setTimer: (fire) => {
          timer.resolve(fire);
          return () => undefined;
        },
      },
      runDeadline: { workDeadlineAtMs: 1_025, hardDeadlineAtMs: 2_000 },
    });
    const pending: unknown = tool.execute!({}, mockToolCallOptions);
    const fire = await timer.promise;
    nowMs = 1_025;
    fire();
    const result = TaskAwaitToolResultSchema.parse(await pending);
    expect(result.results).toEqual([]);
    expect(result.note).toContain("task_list");
  });
});

type TestWorkflowService = NonNullable<ToolConfiguration["workflowService"]>;

function createWorkflowRun(
  status: WorkflowRunStatus,
  events: WorkflowRunRecord["events"] = []
): WorkflowRunRecord {
  return {
    id: "wfr_demo",
    workspaceId: "parent-workspace",
    workflow: { name: "demo", description: "Demo workflow", scope: "built-in", executable: true },
    source: "export default function workflow() { return null; }\n",
    sourceHash: "sha256:demo",
    args: {},
    status,
    createdAt: "2026-01-01T00:00:00.000Z",
    updatedAt: "2026-01-01T00:00:05.000Z",
    events,
    steps: [],
  };
}

// The exact TaskService / WorkspaceTurnManager surfaces task_await calls. Typing the fakes
// against them keeps per-test mocks from drifting away from the real signatures.
type FakeTaskServiceApi = Pick<
  TaskService,
  | "listActiveDescendantAgentTaskIds"
  | "isDescendantAgentTask"
  | "isWorkflowOwnedDescendantAgentTask"
  | "filterDescendantAgentTaskIds"
  | "getAgentTaskStatuses"
  | "getAgentTaskStatus"
  | "getAgentTaskTimestamps"
  | "getAgentTaskExecutionId"
  | "getDescendantAgentTaskExecutionSnapshot"
  | "readAgentTaskReportSnapshot"
  | "markWorkflowRunTerminalAttentionSettled"
  | "waitForAgentReport"
>;
type FakeWorkspaceTurnManagerApi = Pick<
  WorkspaceTurnManager,
  | "listWorkspaceTurnTasks"
  | "getWorkspaceTurnSnapshot"
  | "markWorkspaceTurnTerminalAttentionConsumed"
  | "waitForWorkspaceTurn"
>;

/**
 * Builds the task_await service dependencies. Defaults describe a parent with no descendant
 * agent tasks; any agent-report wait is unexpected unless a test overrides it. Methods the tool
 * probes with `?.` stay absent unless overridden, so their fallback paths remain exercised.
 */
function createFakeTaskServices(
  overrides: Partial<FakeTaskServiceApi & FakeWorkspaceTurnManagerApi> = {}
): { taskService: TaskService; workspaceTurnManager: WorkspaceTurnManager } {
  const {
    listWorkspaceTurnTasks,
    getWorkspaceTurnSnapshot,
    markWorkspaceTurnTerminalAttentionConsumed,
    waitForWorkspaceTurn,
    ...taskServiceOverrides
  } = overrides;
  const taskService: Partial<FakeTaskServiceApi> = {
    listActiveDescendantAgentTaskIds: () => [],
    isDescendantAgentTask: () => Promise.resolve(false),
    getAgentTaskStatuses: () => new Map(),
    waitForAgentReport: (taskId) => {
      throw new Error(`unexpected waitForAgentReport(${taskId})`);
    },
    ...taskServiceOverrides,
  };
  // Partial fakes: the tool only reaches the methods picked above.
  return {
    taskService: taskService as TaskService,
    workspaceTurnManager: createFakeWorkspaceTurnManager({
      listWorkspaceTurnTasks,
      getWorkspaceTurnSnapshot,
      markWorkspaceTurnTerminalAttentionConsumed,
      waitForWorkspaceTurn,
    }),
  };
}

interface ReportPage {
  reportMarkdown: string;
  nextCharOffset?: number;
  note?: string;
}

describe("task_await tool", () => {
  it("returns completed workspace-turn results without raw part duplication", async () => {
    using tempDir = new TestTempDir("test-task-await-workspace-turn");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });

    const markWorkspaceTurnTerminalAttentionConsumed = mock(() => Promise.resolve());
    const taskServices = createFakeTaskServices({
      listWorkspaceTurnTasks: mock(() => Promise.resolve([])),
      markWorkspaceTurnTerminalAttentionConsumed,
      getWorkspaceTurnSnapshot: mock(() =>
        Promise.resolve<WorkspaceTurnTaskHandleRecord>({
          kind: "workspace_turn",
          handleId: "wst_done",
          ownerWorkspaceId: "parent-workspace",
          workspaceId: "child-workspace",
          turnId: "turn-1",
          status: "completed",
          createdAt: "2026-06-19T00:00:00.000Z",
          updatedAt: "2026-06-19T00:00:10.000Z",
          createdWorkspace: true,
          disposableWorkspace: false,
          title: "Summary",
          reportMarkdown: "Done",
          messageId: "msg_1",
          finalMessageRef: { messageId: "msg_1", partCount: 1, textCharCount: 4 },
          finalMessage: {
            messageId: "msg_1",
            parts: [{ type: "text", text: "Done" }],
            metadata: { model: "test-model" },
          },
        })
      ),
    });

    const tool = createTaskAwaitTool({ ...baseConfig, ...taskServices });
    const result = (await Promise.resolve(
      tool.execute!({ task_ids: ["wst_done"], timeout_secs: 0 }, mockToolCallOptions)
    )) as { results: Array<Record<string, unknown>> };

    expect(result.results).toEqual([
      {
        status: "completed",
        taskId: "wst_done",
        handleKind: "workspace_turn",
        workspaceId: "child-workspace",
        reportMarkdown: "Done",
        title: "Summary",
        messageId: "msg_1",
        finalMessageRef: { messageId: "msg_1", partCount: 1, textCharCount: 4 },
        note: COMPLETED_REPORT_REFETCH_NOTE,
      },
    ]);
    expect(result.results[0]?.finalMessage).toBeUndefined();
    expect(markWorkspaceTurnTerminalAttentionConsumed).toHaveBeenCalledWith({
      ownerWorkspaceId: "parent-workspace",
      consumingWorkspaceId: "parent-workspace",
      handleId: "wst_done",
      status: "completed",
      updatedAt: "2026-06-19T00:00:10.000Z",
    });
  });

  it("surfaces the persisted interrupt reason for interrupted workspace turns", async () => {
    // Queue-cut supersedes settle interrupted with a persisted reason; the owner
    // must be able to distinguish that from an explicit cancellation.
    using tempDir = new TestTempDir("test-task-await-workspace-turn-interrupted");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });

    const taskServices = createFakeTaskServices({
      listWorkspaceTurnTasks: mock(() => Promise.resolve([])),
      markWorkspaceTurnTerminalAttentionConsumed: mock(() => Promise.resolve()),
      getWorkspaceTurnSnapshot: mock(() =>
        Promise.resolve<WorkspaceTurnTaskHandleRecord>({
          kind: "workspace_turn",
          handleId: "wst_superseded",
          ownerWorkspaceId: "parent-workspace",
          workspaceId: "child-workspace",
          turnId: "turn-1",
          status: "interrupted",
          error: "Workspace turn superseded by new input in the target workspace",
          createdAt: "2026-06-19T00:00:00.000Z",
          updatedAt: "2026-06-19T00:00:10.000Z",
          createdWorkspace: true,
          disposableWorkspace: false,
        })
      ),
    });

    const tool = createTaskAwaitTool({ ...baseConfig, ...taskServices });
    const result = (await Promise.resolve(
      tool.execute!({ task_ids: ["wst_superseded"], timeout_secs: 0 }, mockToolCallOptions)
    )) as { results: Array<Record<string, unknown>> };

    expect(result.results).toEqual([
      {
        status: "interrupted",
        taskId: "wst_superseded",
        handleKind: "workspace_turn",
        workspaceId: "child-workspace",
        note: "Workspace turn was interrupted: Workspace turn superseded by new input in the target workspace. The full workspace is preserved.",
      },
    ]);
  });

  it("awaits a nested child continuation through its recorded owner", async () => {
    using tempDir = new TestTempDir("test-task-await-nested-continuation-owner");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "root-workspace" });
    const continuation = {
      kind: "workspace_turn",
      handleId: "wst_nested",
      ownerWorkspaceId: "parent-task",
      workspaceId: "child-task",
      turnId: "turn-nested",
      status: "running",
      createdAt: "2026-08-10T00:00:00.000Z",
      updatedAt: "2026-08-10T00:00:01.000Z",
      createdWorkspace: false,
      disposableWorkspace: false,
    } as const;
    const waitForWorkspaceTurn = mock(
      (_handleId: string, _options: Parameters<WorkspaceTurnManager["waitForWorkspaceTurn"]>[1]) =>
        Promise.resolve({
          taskId: "wst_nested",
          workspaceId: "child-task",
          updatedAt: "2026-08-10T00:00:01.000Z",
          reportMarkdown: "Nested work completed",
        })
    );
    const markWorkspaceTurnTerminalAttentionConsumed = mock(() => Promise.resolve());
    const taskServices = createFakeTaskServices({
      isDescendantAgentTask: mock(() => Promise.resolve(true)),
      getAgentTaskExecutionId: mock(() => "wst_nested"),
      getDescendantAgentTaskExecutionSnapshot: mock(() =>
        Promise.resolve({ ownerWorkspaceId: "parent-task", record: continuation })
      ),
      getWorkspaceTurnSnapshot: mock(() => {
        throw new Error("requester-owned snapshot lookup should not be used");
      }),
      waitForWorkspaceTurn,
      markWorkspaceTurnTerminalAttentionConsumed,
    });

    const tool = createTaskAwaitTool({ ...baseConfig, ...taskServices });
    const result: unknown = await Promise.resolve(
      tool.execute!({ task_ids: ["child-task"] }, mockToolCallOptions)
    );

    expect(result).toEqual({
      results: [
        {
          status: "completed",
          taskId: "child-task",
          reportMarkdown: "Nested work completed",
          title: undefined,
          messageId: undefined,
          finalMessageRef: undefined,
          note: COMPLETED_REPORT_REFETCH_NOTE,
        },
      ],
    });
    expect(waitForWorkspaceTurn).toHaveBeenCalledTimes(1);
    const [observedHandleId, observedOptions] = waitForWorkspaceTurn.mock.calls[0];
    expect(observedHandleId).toBe("wst_nested");
    expect(observedOptions).toMatchObject({
      timeoutMs: 600_000,
      requestingWorkspaceId: "root-workspace",
      ownerWorkspaceId: "parent-task",
      backgroundOnMessageQueued: true,
    });
    expect(observedOptions.abortSignal).toBeInstanceOf(AbortSignal);
    expect(markWorkspaceTurnTerminalAttentionConsumed).toHaveBeenCalledWith({
      ownerWorkspaceId: "parent-task",
      consumingWorkspaceId: "root-workspace",
      handleId: "wst_nested",
      status: "completed",
      updatedAt: "2026-08-10T00:00:01.000Z",
    });
  });

  it("does not mark active workspace-turn awaits consumed", async () => {
    using tempDir = new TestTempDir("test-task-await-active-workspace-turn-consumption");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });
    const markWorkspaceTurnTerminalAttentionConsumed = mock(() => Promise.resolve());
    const runningSnapshot = {
      kind: "workspace_turn",
      handleId: "wst_running",
      ownerWorkspaceId: "parent-workspace",
      workspaceId: "child-running",
      turnId: "turn-running",
      status: "running",
      createdAt: "2026-06-19T00:00:00.000Z",
      updatedAt: "2026-06-19T00:00:00.000Z",
      createdWorkspace: true,
      disposableWorkspace: false,
    } as const;
    const taskServices = createFakeTaskServices({
      listWorkspaceTurnTasks: mock(() => Promise.resolve([runningSnapshot])),
      markWorkspaceTurnTerminalAttentionConsumed,
      getWorkspaceTurnSnapshot: mock(() => Promise.resolve(runningSnapshot)),
    });

    const tool = createTaskAwaitTool({ ...baseConfig, ...taskServices });
    const result = (await Promise.resolve(
      tool.execute!({ task_ids: ["wst_running"], timeout_secs: 0 }, mockToolCallOptions)
    )) as { results: Array<Record<string, unknown>> };

    expect(result.results).toEqual([
      {
        status: "running",
        taskId: "wst_running",
        handleKind: "workspace_turn",
        workspaceId: "child-running",
        note: "Workspace turn is still running.",
      },
    ]);
    expect(markWorkspaceTurnTerminalAttentionConsumed).not.toHaveBeenCalled();
  });

  it("returns live workspace-turn status when min_completed detaches an unfinished await", async () => {
    using tempDir = new TestTempDir("test-task-await-workspace-turn-detached");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });
    const completedSnapshot = {
      kind: "workspace_turn",
      handleId: "wst_done",
      ownerWorkspaceId: "parent-workspace",
      workspaceId: "child-done",
      turnId: "turn-done",
      status: "completed",
      createdAt: "2026-06-19T00:00:00.000Z",
      updatedAt: "2026-06-19T00:00:10.000Z",
      createdWorkspace: true,
      disposableWorkspace: false,
      reportMarkdown: "Done",
      messageId: "msg_done",
    } as const;
    const runningSnapshot = {
      kind: "workspace_turn",
      handleId: "wst_running",
      ownerWorkspaceId: "parent-workspace",
      workspaceId: "child-running",
      turnId: "turn-running",
      status: "running",
      createdAt: "2026-06-19T00:00:00.000Z",
      updatedAt: "2026-06-19T00:00:00.000Z",
      createdWorkspace: true,
      disposableWorkspace: false,
    } as const;

    const taskServices = createFakeTaskServices({
      listWorkspaceTurnTasks: mock(() => Promise.resolve([runningSnapshot])),
      getWorkspaceTurnSnapshot: mock((_ownerWorkspaceId: string, taskId: string) =>
        Promise.resolve(taskId === "wst_done" ? completedSnapshot : runningSnapshot)
      ),
      waitForWorkspaceTurn: mock(
        (_taskId: string, options: { abortSignal?: AbortSignal }) =>
          new Promise<WorkspaceTurnWaitResult>((_resolve, reject) => {
            if (options.abortSignal?.aborted) {
              reject(new Error("Interrupted"));
              return;
            }
            options.abortSignal?.addEventListener("abort", () => reject(new Error("Interrupted")), {
              once: true,
            });
          })
      ),
    });

    const tool = createTaskAwaitTool({ ...baseConfig, ...taskServices });
    const result = (await Promise.resolve(
      tool.execute!(
        { task_ids: ["wst_done", "wst_running"], min_completed: 1, timeout_secs: 60 },
        mockToolCallOptions
      )
    )) as { results: Array<Record<string, unknown>> };

    expect(result.results).toEqual([
      {
        status: "completed",
        taskId: "wst_done",
        handleKind: "workspace_turn",
        workspaceId: "child-done",
        reportMarkdown: "Done",
        messageId: "msg_done",
        note: COMPLETED_REPORT_REFETCH_NOTE,
      },
      {
        status: "running",
        taskId: "wst_running",
        handleKind: "workspace_turn",
        workspaceId: "child-running",
        note: "Workspace turn await detached; task continues in background.",
      },
    ]);
  });

  it("uses the documented default timeout for workspace-turn awaits when timeout is null", async () => {
    using tempDir = new TestTempDir("test-task-await-workspace-turn-default-timeout");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });
    const runningSnapshot = {
      kind: "workspace_turn",
      handleId: "wst_running",
      ownerWorkspaceId: "parent-workspace",
      workspaceId: "child-running",
      turnId: "turn-running",
      status: "running",
      createdAt: "2026-06-19T00:00:00.000Z",
      updatedAt: "2026-06-19T00:00:00.000Z",
      createdWorkspace: true,
      disposableWorkspace: false,
    } as const;
    let observedTimeoutMs: number | undefined;

    const markWorkspaceTurnTerminalAttentionConsumed = mock(() => Promise.resolve());
    const taskServices = createFakeTaskServices({
      listWorkspaceTurnTasks: mock(() => Promise.resolve([runningSnapshot])),
      getWorkspaceTurnSnapshot: mock(() => Promise.resolve(runningSnapshot)),
      markWorkspaceTurnTerminalAttentionConsumed,
      waitForWorkspaceTurn: mock((_taskId: string, options: { timeoutMs?: number }) => {
        observedTimeoutMs = options.timeoutMs;
        return Promise.resolve({
          taskId: "wst_running",
          workspaceId: "child-running",
          updatedAt: "2026-06-19T00:00:01.000Z",
          reportMarkdown: "Done",
        });
      }),
    });

    const tool = createTaskAwaitTool({ ...baseConfig, ...taskServices });
    await Promise.resolve(
      tool.execute!({ task_ids: ["wst_running"], timeout_secs: null }, mockToolCallOptions)
    );

    expect(markWorkspaceTurnTerminalAttentionConsumed).toHaveBeenCalledWith({
      ownerWorkspaceId: "parent-workspace",
      consumingWorkspaceId: "parent-workspace",
      handleId: "wst_running",
      status: "completed",
      updatedAt: "2026-06-19T00:00:01.000Z",
    });
    expect(observedTimeoutMs).toBe(600_000);
  });

  it("returns terminal workspace-turn result when timeout races with completion", async () => {
    using tempDir = new TestTempDir("test-task-await-workspace-turn-timeout-terminal");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });
    const runningSnapshot = {
      kind: "workspace_turn",
      handleId: "wst_race",
      ownerWorkspaceId: "parent-workspace",
      workspaceId: "child-race",
      turnId: "turn-race",
      status: "running",
      createdAt: "2026-06-19T00:00:00.000Z",
      updatedAt: "2026-06-19T00:00:00.000Z",
      createdWorkspace: true,
      disposableWorkspace: false,
    } as const;
    const completedSnapshot = {
      ...runningSnapshot,
      status: "completed",
      updatedAt: "2026-06-19T00:00:01.000Z",
      reportMarkdown: "Finished during timeout",
      messageId: "msg_race",
      finalMessageRef: { messageId: "msg_race", textCharCount: 23 },
    } as const;
    const snapshots = [runningSnapshot, completedSnapshot];

    const markWorkspaceTurnTerminalAttentionConsumed = mock(() => Promise.resolve());
    const taskServices = createFakeTaskServices({
      listWorkspaceTurnTasks: mock(() => Promise.resolve([runningSnapshot])),
      getWorkspaceTurnSnapshot: mock(() => Promise.resolve(snapshots.shift() ?? completedSnapshot)),
      markWorkspaceTurnTerminalAttentionConsumed,
      waitForWorkspaceTurn: mock(() => Promise.reject(new Error("timed out"))),
    });

    const tool = createTaskAwaitTool({ ...baseConfig, ...taskServices });
    const result = (await Promise.resolve(
      tool.execute!({ task_ids: ["wst_race"], timeout_secs: 1 }, mockToolCallOptions)
    )) as { results: Array<Record<string, unknown>> };

    expect(result.results).toEqual([
      {
        status: "completed",
        taskId: "wst_race",
        handleKind: "workspace_turn",
        workspaceId: "child-race",
        reportMarkdown: "Finished during timeout",
        messageId: "msg_race",
        finalMessageRef: { messageId: "msg_race", textCharCount: 23 },
        note: COMPLETED_REPORT_REFETCH_NOTE,
      },
    ]);
    expect(markWorkspaceTurnTerminalAttentionConsumed).toHaveBeenCalledWith({
      ownerWorkspaceId: "parent-workspace",
      consumingWorkspaceId: "parent-workspace",
      handleId: "wst_race",
      status: "completed",
      updatedAt: "2026-06-19T00:00:01.000Z",
    });
  });

  it("returns terminal workspace-turn result when wait rejects after the turn fails", async () => {
    using tempDir = new TestTempDir("test-task-await-workspace-turn-generic-terminal");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });
    const runningSnapshot = {
      kind: "workspace_turn",
      handleId: "wst_failed",
      ownerWorkspaceId: "parent-workspace",
      workspaceId: "child-failed",
      turnId: "turn-failed",
      status: "running",
      createdAt: "2026-06-19T00:00:00.000Z",
      updatedAt: "2026-06-19T00:00:00.000Z",
      createdWorkspace: true,
      disposableWorkspace: false,
    } as const;
    const errorSnapshot = {
      ...runningSnapshot,
      status: "error",
      updatedAt: "2026-06-19T00:00:01.000Z",
      error: "Child turn failed",
    } as const;
    const snapshots = [runningSnapshot, errorSnapshot];
    const markWorkspaceTurnTerminalAttentionConsumed = mock(() => Promise.resolve());
    const taskServices = createFakeTaskServices({
      listWorkspaceTurnTasks: mock(() => Promise.resolve([runningSnapshot])),
      getWorkspaceTurnSnapshot: mock(() => Promise.resolve(snapshots.shift() ?? errorSnapshot)),
      markWorkspaceTurnTerminalAttentionConsumed,
      waitForWorkspaceTurn: mock(() => Promise.reject(new Error("workspace turn settled"))),
    });

    const tool = createTaskAwaitTool({ ...baseConfig, ...taskServices });
    const result = (await Promise.resolve(
      tool.execute!({ task_ids: ["wst_failed"], timeout_secs: 1 }, mockToolCallOptions)
    )) as { results: Array<Record<string, unknown>> };

    expect(result.results).toEqual([
      {
        status: "error",
        taskId: "wst_failed",
        error: "Child turn failed",
      },
    ]);
    expect(markWorkspaceTurnTerminalAttentionConsumed).toHaveBeenCalledWith({
      ownerWorkspaceId: "parent-workspace",
      consumingWorkspaceId: "parent-workspace",
      handleId: "wst_failed",
      status: "error",
      updatedAt: "2026-06-19T00:00:01.000Z",
    });
  });

  it("includes gitFormatPatch artifacts written during waitForAgentReport", async () => {
    using tempDir = new TestTempDir("test-task-await-tool-artifacts");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });

    const workspaceSessionDir = baseConfig.workspaceSessionDir;
    if (!workspaceSessionDir) {
      throw new Error("Expected workspaceSessionDir to be set in test tool config");
    }
    const artifactsPath = patchArtifacts.getSubagentGitPatchArtifactsFilePath(workspaceSessionDir);

    const gitFormatPatch = {
      childTaskId: "t1",
      parentWorkspaceId: "parent-workspace",
      createdAtMs: 123,
      status: "ready",
      projectArtifacts: [
        {
          projectPath: "/tmp/project-a",
          projectName: "project-a",
          storageKey: "project-a",
          status: "ready",
          commitCount: 1,
          mboxPath: "/tmp/project-a/series.mbox",
        },
      ],
      readyProjectCount: 1,
      failedProjectCount: 0,
      skippedProjectCount: 0,
      totalCommitCount: 1,
    } as const;

    const taskServices = createFakeTaskServices({
      isDescendantAgentTask: mock(() => Promise.resolve(true)),
      waitForAgentReport: mock(async (taskId: string) => {
        await fs.promises.writeFile(
          artifactsPath,
          JSON.stringify(
            {
              version: 2,
              artifactsByChildTaskId: { [taskId]: gitFormatPatch },
            },
            null,
            2
          ),
          "utf-8"
        );

        return { reportMarkdown: "ok" };
      }),
    });

    const tool = createTaskAwaitTool({ ...baseConfig, ...taskServices });

    const result: unknown = await Promise.resolve(
      tool.execute!({ task_ids: ["t1"] }, mockToolCallOptions)
    );

    expect(result).toEqual({
      results: [
        {
          status: "completed",
          taskId: "t1",
          reportMarkdown: "ok",
          title: undefined,
          artifacts: { gitFormatPatch },
          note: COMPLETED_REPORT_REFETCH_NOTE,
        },
      ],
    });
  });

  it("normalizes version 1 gitFormatPatch artifacts into a one-project patch set", async () => {
    using tempDir = new TestTempDir("test-task-await-tool-v1-artifacts");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });

    const workspaceSessionDir = baseConfig.workspaceSessionDir;
    if (!workspaceSessionDir) {
      throw new Error("Expected workspaceSessionDir to be set in test tool config");
    }
    const artifactsPath = patchArtifacts.getSubagentGitPatchArtifactsFilePath(workspaceSessionDir);

    const taskServices = createFakeTaskServices({
      isDescendantAgentTask: mock(() => Promise.resolve(true)),
      waitForAgentReport: mock(async (taskId: string) => {
        await fs.promises.writeFile(
          artifactsPath,
          JSON.stringify(
            {
              version: 1,
              artifactsByChildTaskId: {
                [taskId]: {
                  childTaskId: taskId,
                  parentWorkspaceId: "parent-workspace",
                  createdAtMs: 123,
                  status: "ready",
                  commitCount: 1,
                  mboxPath: "/tmp/legacy-series.mbox",
                },
              },
            },
            null,
            2
          ),
          "utf-8"
        );

        return { reportMarkdown: "ok" };
      }),
    });

    const tool = createTaskAwaitTool({ ...baseConfig, ...taskServices });
    const result = (await Promise.resolve(
      tool.execute!({ task_ids: ["t1"] }, mockToolCallOptions)
    )) as {
      results: Array<{
        status: string;
        artifacts?: { gitFormatPatch?: { projectArtifacts?: unknown[] } };
      }>;
    };

    expect(result.results).toHaveLength(1);
    expect(result.results[0]?.status).toBe("completed");
    expect(result.results[0]?.artifacts?.gitFormatPatch?.projectArtifacts).toEqual([
      expect.objectContaining({
        projectName: "project",
        storageKey: "legacy-single-project",
        status: "ready",
        commitCount: 1,
      }),
    ]);
  });
  it("returns completed results for all awaited tasks", async () => {
    using tempDir = new TestTempDir("test-task-await-tool");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });

    const waitForAgentReport = mock((taskId: string) =>
      Promise.resolve({ reportMarkdown: `report:${taskId}`, title: `title:${taskId}` })
    );
    const taskServices = createFakeTaskServices({
      listActiveDescendantAgentTaskIds: mock(() => ["t1", "t2"]),
      isDescendantAgentTask: mock(() => Promise.resolve(true)),
      waitForAgentReport,
    });

    const tool = createTaskAwaitTool({ ...baseConfig, ...taskServices });

    const result: unknown = await Promise.resolve(
      tool.execute!({ task_ids: ["t1", "t2"] }, mockToolCallOptions)
    );

    expect(result).toEqual({
      results: [
        {
          status: "completed",
          taskId: "t1",
          reportMarkdown: "report:t1",
          title: "title:t1",
          note: COMPLETED_REPORT_REFETCH_NOTE,
        },
        {
          status: "completed",
          taskId: "t2",
          reportMarkdown: "report:t2",
          title: "title:t2",
          note: COMPLETED_REPORT_REFETCH_NOTE,
        },
      ],
    });
    expect(waitForAgentReport).toHaveBeenCalledWith(
      "t1",
      expect.objectContaining({
        backgroundOnMessageQueued: true,
      })
    );
    expect(waitForAgentReport).toHaveBeenCalledWith(
      "t2",
      expect.objectContaining({
        backgroundOnMessageQueued: true,
      })
    );
  });

  it("pages a long report and re-fetches the next page with offset_chars", async () => {
    using tempDir = new TestTempDir("test-task-await-tool-report-pages");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });
    // An emoji (surrogate pair) straddles the page boundary: pages must not split it.
    const report = `${"a".repeat(TOOL_TEXT_PAGE_MAX_CHARS - 1)}😀${"b".repeat(70_000)}`;
    const taskServices = createFakeTaskServices({
      listActiveDescendantAgentTaskIds: mock(() => ["t1"]),
      isDescendantAgentTask: mock(() => Promise.resolve(true)),
      getAgentTaskStatus: mock(() => "reported" as const),
      waitForAgentReport: mock(() => Promise.resolve({ reportMarkdown: report })),
    });
    const tool = createTaskAwaitTool({ ...baseConfig, ...taskServices });

    const pages: ReportPage[] = [];
    let offset: number | null = null;
    for (let call = 0; call < 5; call++) {
      const result = (await Promise.resolve(
        tool.execute!(
          offset == null
            ? { task_ids: ["t1"] }
            : { task_ids: ["t1"], timeout_secs: 0, offset_chars: offset },
          mockToolCallOptions
        )
      )) as { results: ReportPage[] };
      const page = result.results[0];
      expect(page.reportMarkdown.length).toBeLessThanOrEqual(TOOL_TEXT_PAGE_MAX_CHARS);
      pages.push(page);
      if (page.nextCharOffset == null) break;
      expect(page.note).toContain(`offset_chars: ${page.nextCharOffset})`);
      // The continuation names one ID, so it passes the single-report rule.
      expect(page.note).toContain('task_await(task_ids: ["t1"], timeout_secs: 0');
      offset = page.nextCharOffset;
    }

    expect(pages).toHaveLength(3);
    expect(pages[0].reportMarkdown.endsWith("a")).toBe(true);
    expect(pages.map((page) => page.reportMarkdown).join("")).toBe(report);
    expect(pages[2].note).toBe(COMPLETED_REPORT_REFETCH_NOTE);
  });

  it("refuses offset_chars unless exactly one task ID is given", () => {
    const schema = TOOL_DEFINITIONS.task_await.schema;
    const issue = (args: Record<string, unknown>) => {
      const parsed = schema.safeParse(args);
      return parsed.success ? null : parsed.error.issues[0]?.message;
    };
    // Several IDs: the error names the exact single-ID call for each.
    expect(issue({ task_ids: ["t1", "t2"], offset_chars: 50_000 })).toContain(
      'task_await(task_ids: ["t1"], timeout_secs: 0, offset_chars: 50000) or task_await(task_ids: ["t2"]'
    );
    // No IDs awaits every task.
    expect(issue({ offset_chars: 50_000 })).toContain("exactly one task ID");
    // One ID (also when repeated), or offset 0, is fine.
    expect(issue({ task_ids: ["t1"], offset_chars: 50_000 })).toBeNull();
    expect(issue({ task_ids: ["t1", "t1"], offset_chars: 50_000 })).toBeNull();
    expect(issue({ task_ids: ["t1", "t2"], offset_chars: 0 })).toBeNull();
  });

  it("refuses offset_chars for bash output and names the call that reads it", () => {
    const schema = TOOL_DEFINITIONS.task_await.schema;
    const issue = (args: Record<string, unknown>) => {
      const parsed = schema.safeParse(args);
      return parsed.success ? null : parsed.error.issues[0]?.message;
    };
    const readAgain = 'task_await(task_ids: ["bash:p1"], timeout_secs: 0) without offset_chars';
    expect(issue({ task_ids: ["bash:p1"], offset_chars: 1000 })).toContain(readAgain);
    // With other IDs too, the bash rule wins: the single-ID hint would name a refused call.
    expect(issue({ task_ids: ["t1", "bash:p1"], offset_chars: 1000 })).toContain(readAgain);
    expect(issue({ task_ids: ["bash:p1"], offset_chars: 0 })).toBeNull();
    expect(issue({ task_ids: ["bash:p1"] })).toBeNull();
  });

  it("propagates report-time AI settings into completed results", async () => {
    using tempDir = new TestTempDir("test-task-await-tool-report-settings");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });

    const waitForAgentReport = mock(() =>
      Promise.resolve({
        reportMarkdown: "final report",
        model: "anthropic:claude-opus-5",
        thinkingLevel: "high" as const,
      })
    );
    const taskServices = createFakeTaskServices({
      listActiveDescendantAgentTaskIds: mock(() => ["t1"]),
      isDescendantAgentTask: mock(() => Promise.resolve(true)),
      waitForAgentReport,
    });

    const tool = createTaskAwaitTool({ ...baseConfig, ...taskServices });

    const result: unknown = await Promise.resolve(
      tool.execute!({ task_ids: ["t1"] }, mockToolCallOptions)
    );

    expect(result).toEqual({
      results: [
        {
          status: "completed",
          taskId: "t1",
          reportMarkdown: "final report",
          modelString: "anthropic:claude-opus-5",
          thinkingLevel: "high",
          note: COMPLETED_REPORT_REFETCH_NOTE,
        },
      ],
    });
  });

  it("includes elapsed_ms for completed agent task results when timestamps are available", async () => {
    using tempDir = new TestTempDir("test-task-await-tool-agent-elapsed-completed");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });

    const taskServices = createFakeTaskServices({
      listActiveDescendantAgentTaskIds: mock(() => ["t1"]),
      isDescendantAgentTask: mock(() => Promise.resolve(true)),
      waitForAgentReport: mock(() => Promise.resolve({ reportMarkdown: "ok" })),
      getAgentTaskTimestamps: mock(() => ({
        createdAt: "2026-01-01T00:00:00.000Z",
        reportedAt: "2026-01-01T00:00:02.500Z",
      })),
    });

    const tool = createTaskAwaitTool({ ...baseConfig, ...taskServices });

    const result: unknown = await Promise.resolve(
      tool.execute!({ task_ids: ["t1"] }, mockToolCallOptions)
    );

    expect(result).toEqual({
      results: [
        {
          status: "completed",
          taskId: "t1",
          reportMarkdown: "ok",
          title: undefined,
          elapsed_ms: 2500,
          note: COMPLETED_REPORT_REFETCH_NOTE,
        },
      ],
    });
  });

  it("includes elapsed_ms for active agent task results when timestamps are available", async () => {
    using tempDir = new TestTempDir("test-task-await-tool-agent-elapsed-active");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });
    const nowMs = Date.parse("2026-01-01T00:00:05.000Z");
    const dateNowSpy = spyOn(Date, "now").mockReturnValue(nowMs);

    try {
      const waitForAgentReport = mock(() => {
        throw new Error("waitForAgentReport should not be called for timeout_secs=0");
      });
      const taskServices = createFakeTaskServices({
        listActiveDescendantAgentTaskIds: mock(() => ["t1"]),
        isDescendantAgentTask: mock(() => Promise.resolve(true)),
        getAgentTaskStatus: mock(() => "running" as const),
        getAgentTaskTimestamps: mock(() => ({
          createdAt: "2026-01-01T00:00:02.000Z",
        })),
        waitForAgentReport,
      });

      const tool = createTaskAwaitTool({ ...baseConfig, ...taskServices });

      const result: unknown = await Promise.resolve(
        tool.execute!({ timeout_secs: 0 }, mockToolCallOptions)
      );

      expect(result).toEqual({
        results: [{ status: "running", taskId: "t1", elapsed_ms: 3000 }],
      });
      expect(waitForAgentReport).toHaveBeenCalledTimes(0);
    } finally {
      dateNowSpy.mockRestore();
    }
  });

  it("measures active agent task elapsed time on the wall clock when the session clock trails it", async () => {
    // TaskService stamps createdAt with Date.now(), so elapsed time reads the wall clock too
    // (#7282). On a session clock months behind it, elapsed_ms would clamp to 0.
    using tempDir = new TestTempDir("test-task-await-tool-agent-elapsed-wall-clock");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });
    const nowMs = Date.parse("2026-10-01T00:00:05.000Z");
    const dateNowSpy = spyOn(Date, "now").mockReturnValue(nowMs);
    try {
      const taskServices = createFakeTaskServices({
        listActiveDescendantAgentTaskIds: mock(() => ["t1"]),
        isDescendantAgentTask: mock(() => Promise.resolve(true)),
        getAgentTaskStatus: mock(() => "running" as const),
        getAgentTaskTimestamps: mock(() => ({ createdAt: "2026-10-01T00:00:02.000Z" })),
      });
      const tool = createTaskAwaitTool({
        ...baseConfig,
        ...taskServices,
        clock: { ...nodeClock, nowMs: () => Date.parse("2026-01-01T00:00:00.000Z") },
      });

      const result: unknown = await Promise.resolve(
        tool.execute!({ timeout_secs: 0 }, mockToolCallOptions)
      );

      expect(result).toEqual({
        results: [{ status: "running", taskId: "t1", elapsed_ms: 3000 }],
      });
    } finally {
      dateNowSpy.mockRestore();
    }
  });

  it("does not list background bash tasks when explicit agent task IDs are valid", async () => {
    using tempDir = new TestTempDir("test-task-await-tool-explicit-valid-agent-with-bash-manager");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });

    const waitForAgentReport = mock(() => Promise.resolve({ reportMarkdown: "ok" }));
    const listBackgroundProcesses = mock(() => {
      throw new Error(
        "background task discovery should be skipped for valid explicit agent awaits"
      );
    });
    const backgroundProcessManager = {
      list: listBackgroundProcesses,
    } as unknown as BackgroundProcessManager;
    const taskServices = createFakeTaskServices({
      listActiveDescendantAgentTaskIds: mock(() => ["t1"]),
      isDescendantAgentTask: mock(() => Promise.resolve(true)),
      waitForAgentReport,
    });

    const tool = createTaskAwaitTool({
      ...baseConfig,
      backgroundProcessManager,
      ...taskServices,
    });

    const result: unknown = await Promise.resolve(
      tool.execute!({ task_ids: ["t1"] }, mockToolCallOptions)
    );

    expect(result).toEqual({
      results: [
        {
          status: "completed",
          taskId: "t1",
          reportMarkdown: "ok",
          title: undefined,
          note: COMPLETED_REPORT_REFETCH_NOTE,
        },
      ],
    });
    expect(waitForAgentReport).toHaveBeenCalledTimes(1);
    expect(listBackgroundProcesses).toHaveBeenCalledTimes(0);
  });

  it("rejects explicit workflow-owned agent task IDs", async () => {
    using tempDir = new TestTempDir("test-task-await-tool-explicit-workflow-owned-agent");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });

    const waitForAgentReport = mock(() => Promise.resolve({ reportMarkdown: "leaked" }));
    const getAgentTaskStatuses = mock((taskIds: string[]) => {
      expect(taskIds).toEqual(["workflow-task"]);
      return new Map([["workflow-task", { exists: true, taskStatus: "reported" as const }]]);
    });
    const isWorkflowOwnedDescendantAgentTask = mock(
      (_ancestorWorkspaceId: string, taskId: string) => Promise.resolve(taskId === "workflow-task")
    );
    const taskServices = createFakeTaskServices({
      isDescendantAgentTask: mock(() => Promise.resolve(true)),
      isWorkflowOwnedDescendantAgentTask,
      getAgentTaskStatuses,
      waitForAgentReport,
    });

    const tool = createTaskAwaitTool({ ...baseConfig, ...taskServices });

    const result = (await Promise.resolve(
      tool.execute!({ task_ids: ["workflow-task"] }, mockToolCallOptions)
    )) as { results: Array<{ status: string; taskId: string }> };

    expect(result.results).toHaveLength(1);
    const firstResult = result.results[0];
    if (!firstResult) {
      throw new Error("Expected one task_await result");
    }
    expect(firstResult.status).toBe("invalid_scope");
    expect(firstResult.taskId).toBe("workflow-task");
    expect(isWorkflowOwnedDescendantAgentTask).toHaveBeenCalledWith(
      "parent-workspace",
      "workflow-task"
    );
    expect(waitForAgentReport).toHaveBeenCalledTimes(0);
  });

  it("falls back to not_found when bash suggestion discovery fails", async () => {
    using tempDir = new TestTempDir("test-task-await-tool-suggestion-fallback-on-list-error");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });

    const waitForAgentReport = mock(() => {
      throw new Error("waitForAgentReport should not be called for hallucinated task IDs");
    });
    const getAgentTaskStatuses = mock((taskIds: string[]) => {
      expect(taskIds).toEqual(["hallucinated"]);
      return new Map([["hallucinated", { exists: false, taskStatus: null }]]);
    });
    const listBackgroundProcesses = mock(() =>
      Promise.reject(new Error("background refresh failed"))
    );
    const backgroundProcessManager = {
      list: listBackgroundProcesses,
    } as unknown as BackgroundProcessManager;
    const taskServices = createFakeTaskServices({
      getAgentTaskStatuses,
      waitForAgentReport,
    });

    const tool = createTaskAwaitTool({
      ...baseConfig,
      backgroundProcessManager,
      ...taskServices,
    });

    const result: unknown = await Promise.resolve(
      tool.execute!({ task_ids: ["hallucinated"] }, mockToolCallOptions)
    );

    expect(result).toEqual({
      results: [{ status: "not_found", taskId: "hallucinated" }],
    });
    expect(getAgentTaskStatuses).toHaveBeenCalledTimes(1);
    expect(waitForAgentReport).toHaveBeenCalledTimes(0);
    expect(listBackgroundProcesses).toHaveBeenCalledTimes(1);
  });

  it("supports filterDescendantAgentTaskIds without losing this binding", async () => {
    using tempDir = new TestTempDir("test-task-await-tool-this-binding");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });

    const waitForAgentReport = mock(() => Promise.resolve({ reportMarkdown: "ok" }));
    const isDescendantAgentTask = mock(() => Promise.resolve(true));

    const taskServices = createFakeTaskServices({
      filterDescendantAgentTaskIds: function (ancestorWorkspaceId: string, taskIds: string[]) {
        expect(this).toBe(taskServices.taskService);
        expect(ancestorWorkspaceId).toBe("parent-workspace");
        expect(taskIds).toEqual(["t1"]);
        return Promise.resolve(taskIds);
      },
      isDescendantAgentTask,
      waitForAgentReport,
    });

    const tool = createTaskAwaitTool({ ...baseConfig, ...taskServices });

    const result: unknown = await Promise.resolve(
      tool.execute!({ task_ids: ["t1"] }, mockToolCallOptions)
    );

    expect(result).toEqual({
      results: [
        {
          status: "completed",
          taskId: "t1",
          reportMarkdown: "ok",
          title: undefined,
          note: COMPLETED_REPORT_REFETCH_NOTE,
        },
      ],
    });
    expect(isDescendantAgentTask).toHaveBeenCalledTimes(0);
    expect(waitForAgentReport).toHaveBeenCalledTimes(1);
  });

  it("returns an error with descendant task suggestions for hallucinated IDs", async () => {
    using tempDir = new TestTempDir("test-task-await-tool-hallucinated-descendant-suggestions");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });

    const waitForAgentReport = mock(() => {
      throw new Error("waitForAgentReport should not be called for hallucinated task IDs");
    });
    const getAgentTaskStatuses = mock((taskIds: string[]) => {
      expect(taskIds).toEqual(["hallucinated"]);
      return new Map([["hallucinated", { exists: false, taskStatus: null }]]);
    });

    const taskServices = createFakeTaskServices({
      listActiveDescendantAgentTaskIds: mock(() => ["real-child"]),
      getAgentTaskStatuses,
      waitForAgentReport,
    });

    const tool = createTaskAwaitTool({ ...baseConfig, ...taskServices });

    const result = (await Promise.resolve(
      tool.execute!({ task_ids: ["hallucinated"] }, mockToolCallOptions)
    )) as { results: Array<{ status: string; taskId: string; error?: string }> };

    expect(result.results).toHaveLength(1);
    expect(result.results[0]).toMatchObject({
      status: "error",
      taskId: "hallucinated",
    });
    const descendantSuggestionError = result.results[0]?.error;
    expect(typeof descendantSuggestionError).toBe("string");
    if (typeof descendantSuggestionError !== "string") {
      throw new Error("Expected hallucinated descendant result to include an error message");
    }
    expect(descendantSuggestionError).toContain("same parallel tool-call batch");
    expect(descendantSuggestionError).toContain("real-child");
    expect(getAgentTaskStatuses).toHaveBeenCalledTimes(1);
    expect(waitForAgentReport).toHaveBeenCalledTimes(0);
  });

  it("returns an error with bash task suggestions for out-of-scope IDs", async () => {
    using tempDir = new TestTempDir("test-task-await-tool-hallucinated-bash-suggestions");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });

    const waitForAgentReport = mock(() => {
      throw new Error("waitForAgentReport should not be called for out-of-scope task IDs");
    });
    const getAgentTaskStatuses = mock((taskIds: string[]) => {
      expect(taskIds).toEqual(["other-workspace"]);
      return new Map([["other-workspace", { exists: true, taskStatus: "running" as const }]]);
    });

    const backgroundProcessManager = {
      list: mock(() => [
        {
          id: "proc-1",
          workspaceId: "parent-workspace",
          status: "running" as const,
          displayName: "Build",
        },
      ]),
    } as unknown as BackgroundProcessManager;

    const taskServices = createFakeTaskServices({
      getAgentTaskStatuses,
      waitForAgentReport,
    });

    const tool = createTaskAwaitTool({
      ...baseConfig,
      backgroundProcessManager,
      ...taskServices,
    });

    const result = (await Promise.resolve(
      tool.execute!({ task_ids: ["other-workspace"] }, mockToolCallOptions)
    )) as { results: Array<{ status: string; taskId: string; error?: string }> };

    expect(result.results).toHaveLength(1);
    expect(result.results[0]).toMatchObject({
      status: "error",
      taskId: "other-workspace",
    });
    const bashSuggestionError = result.results[0]?.error;
    expect(typeof bashSuggestionError).toBe("string");
    if (typeof bashSuggestionError !== "string") {
      throw new Error("Expected out-of-scope bash suggestion result to include an error message");
    }
    expect(bashSuggestionError).toContain("same parallel tool-call batch");
    expect(bashSuggestionError).toContain("bash:proc-1");
    expect(getAgentTaskStatuses).toHaveBeenCalledTimes(1);
    expect(waitForAgentReport).toHaveBeenCalledTimes(0);
  });

  it("preserves mixed results when one requested ID is real and one is hallucinated", async () => {
    using tempDir = new TestTempDir("test-task-await-tool-mixed-results");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });

    const waitForAgentReport = mock(() => Promise.resolve({ reportMarkdown: "ok" }));
    const getAgentTaskStatuses = mock((taskIds: string[]) => {
      expect(taskIds).toEqual(["hallucinated"]);
      return new Map([["hallucinated", { exists: false, taskStatus: null }]]);
    });

    const taskServices = createFakeTaskServices({
      listActiveDescendantAgentTaskIds: mock(() => ["real-child"]),
      isDescendantAgentTask: mock((ancestorWorkspaceId: string, taskId: string) => {
        expect(ancestorWorkspaceId).toBe("parent-workspace");
        return Promise.resolve(taskId === "real-child");
      }),
      getAgentTaskStatuses,
      waitForAgentReport,
    });

    const tool = createTaskAwaitTool({ ...baseConfig, ...taskServices });

    const result = (await Promise.resolve(
      tool.execute!({ task_ids: ["real-child", "hallucinated"] }, mockToolCallOptions)
    )) as {
      results: Array<{
        status: string;
        taskId: string;
        error?: string;
        reportMarkdown?: string;
        title?: string;
        note?: string;
      }>;
    };

    expect(result.results).toHaveLength(2);
    expect(result.results[0]).toEqual({
      status: "completed",
      taskId: "real-child",
      reportMarkdown: "ok",
      title: undefined,
      note: COMPLETED_REPORT_REFETCH_NOTE,
    });
    expect(result.results[1]).toMatchObject({
      status: "error",
      taskId: "hallucinated",
    });
    const mixedResultError = result.results[1]?.error;
    expect(typeof mixedResultError).toBe("string");
    if (typeof mixedResultError !== "string") {
      throw new Error("Expected mixed-result hallucinated task to include an error message");
    }
    expect(mixedResultError).toContain("real-child");
    expect(waitForAgentReport).toHaveBeenCalledTimes(1);
    expect(waitForAgentReport).toHaveBeenCalledWith("real-child", expect.any(Object));
    expect(getAgentTaskStatuses).toHaveBeenCalledTimes(1);
  });

  it("keeps not_found when no replacement task IDs are available", async () => {
    using tempDir = new TestTempDir("test-task-await-tool-hallucinated-not-found-no-suggestions");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });

    const waitForAgentReport = mock(() => {
      throw new Error("waitForAgentReport should not be called for hallucinated task IDs");
    });
    const getAgentTaskStatuses = mock((taskIds: string[]) => {
      expect(taskIds).toEqual(["hallucinated"]);
      return new Map([["hallucinated", { exists: false, taskStatus: null }]]);
    });

    const taskServices = createFakeTaskServices({
      getAgentTaskStatuses,
      waitForAgentReport,
    });

    const tool = createTaskAwaitTool({ ...baseConfig, ...taskServices });

    const result: unknown = await Promise.resolve(
      tool.execute!({ task_ids: ["hallucinated"] }, mockToolCallOptions)
    );

    expect(result).toEqual({
      results: [
        {
          status: "not_found",
          taskId: "hallucinated",
        },
      ],
    });
    expect(getAgentTaskStatuses).toHaveBeenCalledTimes(1);
    expect(waitForAgentReport).toHaveBeenCalledTimes(0);
  });

  it("awaits workflow run ids and returns the consolidated workflow result", async () => {
    using tempDir = new TestTempDir("test-task-await-tool-workflow-completed");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });
    const completedRun = createWorkflowRun("completed", [
      {
        sequence: 1,
        type: "status",
        at: "2026-01-01T00:00:01.000Z",
        status: "running",
      },
      {
        sequence: 2,
        type: "result",
        at: "2026-01-01T00:00:04.000Z",
        result: { reportMarkdown: "workflow done", structuredOutput: { ok: true } },
      },
      {
        sequence: 3,
        type: "status",
        at: "2026-01-01T00:00:05.000Z",
        status: "completed",
      },
    ]);

    const markWorkflowRunTerminalAttentionSettled = mock(() => Promise.resolve());
    const taskServices = createFakeTaskServices({
      markWorkflowRunTerminalAttentionSettled,
    });
    const workflowService = {
      getRun: mock(() => Promise.resolve(completedRun)),
    };
    const tool = createTaskAwaitTool({
      ...baseConfig,
      ...taskServices,
      workflowService: workflowService as unknown as TestWorkflowService,
    });

    const result: unknown = await Promise.resolve(
      tool.execute!({ task_ids: ["wfr_demo"] }, mockToolCallOptions)
    );

    expect(result).toEqual({
      results: [
        {
          status: "completed",
          taskId: "wfr_demo",
          reportMarkdown: "workflow done",
          structuredOutput: { ok: true },
          title: "demo",
          elapsed_ms: 5000,
          note: COMPLETED_REPORT_REFETCH_NOTE,
        },
      ],
    });
    expect(workflowService.getRun).toHaveBeenCalledWith({
      workspaceId: "parent-workspace",
      runId: "wfr_demo",
    });
    expect(markWorkflowRunTerminalAttentionSettled).toHaveBeenCalledWith({
      ownerWorkspaceId: "parent-workspace",
      status: "completed",
      runId: "wfr_demo",
      runUpdatedAt: "2026-01-01T00:00:05.000Z",
      settledAs: "delivered",
    });
  });

  it("returns a workflow's structuredOutput on the first report page only", async () => {
    using tempDir = new TestTempDir("test-task-await-tool-workflow-pages");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });
    const report = "r".repeat(TOOL_TEXT_PAGE_MAX_CHARS + 10);
    const structuredOutput = { findings: "x".repeat(1_000) };
    const completedRun = createWorkflowRun("completed", [
      {
        sequence: 1,
        type: "result",
        at: "2026-01-01T00:00:04.000Z",
        result: { reportMarkdown: report, structuredOutput },
      },
    ]);
    const tool = createTaskAwaitTool({
      ...baseConfig,
      ...createFakeTaskServices({}),
      workflowService: {
        getRun: mock(() => Promise.resolve(completedRun)),
      } as unknown as TestWorkflowService,
    });
    const read = async (args: Record<string, unknown>) => {
      const result = (await Promise.resolve(
        tool.execute!({ task_ids: ["wfr_demo"], timeout_secs: 0, ...args }, mockToolCallOptions)
      )) as { results: Array<ReportPage & { structuredOutput?: unknown }> };
      return result.results[0];
    };

    const first = await read({});
    expect(first.structuredOutput).toEqual(structuredOutput);
    expect(first.nextCharOffset).toBe(TOOL_TEXT_PAGE_MAX_CHARS);
    const second = await read({ offset_chars: first.nextCharOffset });
    expect(second.reportMarkdown).toBe("r".repeat(10));
    expect(second).not.toHaveProperty("structuredOutput");
    // Rereading the first page with an explicit 0 still returns it.
    expect((await read({ offset_chars: 0 })).structuredOutput).toEqual(structuredOutput);
  });

  it("drops structuredOutput from a later-page read of an empty report", async () => {
    using tempDir = new TestTempDir("test-task-await-tool-empty-report-pages");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });
    const structuredOutput = { findings: "x".repeat(60_000) };
    const tool = createTaskAwaitTool({
      ...baseConfig,
      ...createFakeTaskServices({
        listActiveDescendantAgentTaskIds: mock(() => ["t1"]),
        isDescendantAgentTask: mock(() => Promise.resolve(true)),
        getAgentTaskStatus: mock(() => "reported" as const),
        waitForAgentReport: mock(() => Promise.resolve({ reportMarkdown: "", structuredOutput })),
      }),
    });
    const read = async (offset: number) => {
      const result = (await Promise.resolve(
        tool.execute!(
          { task_ids: ["t1"], timeout_secs: 0, offset_chars: offset },
          mockToolCallOptions
        )
      )) as { results: Array<ReportPage & { structuredOutput?: unknown }> };
      return result.results[0];
    };

    // An empty report reads back the same empty text at any offset: the requested offset,
    // not the text, decides which read is the first page.
    expect((await read(0)).structuredOutput).toEqual(structuredOutput);
    const later = await read(TOOL_TEXT_PAGE_MAX_CHARS);
    expect(later.reportMarkdown).toBe("");
    expect(later).not.toHaveProperty("structuredOutput");
  });

  it("returns retry_from_checkpoint guidance for checkpoint-retryable failed workflow runs", async () => {
    using tempDir = new TestTempDir("test-task-await-tool-workflow-retryable-failed");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });
    const failedRun = createWorkflowRun("failed", [
      {
        sequence: 1,
        type: "status",
        at: "2026-01-01T00:00:01.000Z",
        status: "running",
      },
      {
        sequence: 2,
        type: "error",
        at: "2026-01-01T00:00:04.000Z",
        message: WORKFLOW_CHECKPOINT_RETRY_ERROR_MESSAGE,
      },
      {
        sequence: 3,
        type: "status",
        at: "2026-01-01T00:00:05.000Z",
        status: "failed",
      },
    ]);

    const taskServices = createFakeTaskServices({});
    const workflowService = {
      getRun: mock(() => Promise.resolve(failedRun)),
    };
    const tool = createTaskAwaitTool({
      ...baseConfig,
      ...taskServices,
      workflowService: workflowService as unknown as TestWorkflowService,
    });

    const result: unknown = await Promise.resolve(
      tool.execute!({ task_ids: ["wfr_demo"] }, mockToolCallOptions)
    );

    const workflowResult = result as { results: Array<{ error?: string }> };
    expect(workflowResult.results).toHaveLength(1);
    expect(workflowResult.results[0]).toMatchObject({
      status: "error",
      taskId: "wfr_demo",
      elapsed_ms: 5000,
      workflow: { name: "demo", steps: [] },
    });
    expect(workflowResult.results[0]?.error).toContain(WORKFLOW_CHECKPOINT_RETRY_ERROR_MESSAGE);
    expect(workflowResult.results[0]?.error).toContain("workflow_resume");
    expect(workflowResult.results[0]?.error).toContain("retry_from_checkpoint");
  });

  it("reports an ordinary failed workflow run with its steps and how to continue it", async () => {
    using tempDir = new TestTempDir("test-task-await-tool-workflow-ordinary-failed");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });
    const failedRun = {
      ...createWorkflowRun("failed", [
        {
          sequence: 1,
          type: "status" as const,
          at: "2026-01-01T00:00:01.000Z",
          status: "running" as const,
        },
        {
          sequence: 2,
          type: "error" as const,
          at: "2026-01-01T00:00:04.000Z",
          message: "boom",
        },
        {
          sequence: 3,
          type: "status" as const,
          at: "2026-01-01T00:00:05.000Z",
          status: "failed" as const,
        },
      ]),
      steps: [
        {
          stepId: "step-one",
          inputHash: "sha256:one",
          status: "completed" as const,
          taskId: "child-task-1",
          startedAt: "2026-01-01T00:00:01.000Z",
          completedAt: "2026-01-01T00:00:02.000Z",
        },
        {
          stepId: "step-two",
          inputHash: "sha256:two",
          status: "failed" as const,
          startedAt: "2026-01-01T00:00:03.000Z",
          error: "boom",
        },
      ],
    };

    const taskServices = createFakeTaskServices({});
    const workflowService = {
      getRun: mock(() => Promise.resolve(failedRun)),
    };
    const tool = createTaskAwaitTool({
      ...baseConfig,
      ...taskServices,
      workflowService: workflowService as unknown as TestWorkflowService,
    });

    const result: unknown = await Promise.resolve(
      tool.execute!({ task_ids: ["wfr_demo"] }, mockToolCallOptions)
    );

    // The compact failure state replaces the full run record: per-step outcomes (with
    // completed steps' taskIds for report re-fetching) instead of the event log/source.
    expect(result).toEqual({
      results: [
        {
          status: "error",
          taskId: "wfr_demo",
          error: `boom ${describeFailedWorkflowRunRecovery(failedRun)}`,
          elapsed_ms: 5000,
          workflow: {
            name: "demo",
            steps: [
              { stepId: "step-one", status: "completed", taskId: "child-task-1" },
              { stepId: "step-two", status: "failed", error: "boom" },
            ],
          },
        },
      ],
    });
  });

  it("surfaces compact workflow progress for active workflow awaits", async () => {
    using tempDir = new TestTempDir("test-task-await-tool-workflow-progress");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });
    const runningRun = {
      ...createWorkflowRun("running", [
        {
          sequence: 1,
          type: "status" as const,
          at: "2026-01-01T00:00:01.000Z",
          status: "running" as const,
        },
        {
          sequence: 2,
          type: "phase" as const,
          at: "2026-01-01T00:00:02.000Z",
          name: "verify",
          details: { claimCount: 2 },
        },
        {
          sequence: 3,
          type: "task" as const,
          at: "2026-01-01T00:00:03.000Z",
          stepId: "verify-1",
          taskId: "child-task-id",
          title: "Verify claim 1",
          status: "started",
        },
        {
          sequence: 4,
          type: "log" as const,
          at: "2026-01-01T00:00:04.000Z",
          message: "Verification half done",
          data: { verified: 1 },
        },
      ]),
      steps: [
        {
          stepId: "scope",
          inputHash: "sha256:scope",
          status: "completed" as const,
          taskId: "scope-task",
          startedAt: "2026-01-01T00:00:01.000Z",
          completedAt: "2026-01-01T00:00:02.000Z",
        },
        {
          stepId: "verify-1",
          inputHash: "sha256:verify-1",
          status: "started" as const,
          taskId: "child-task-id",
          startedAt: "2026-01-01T00:00:03.000Z",
        },
      ],
    };

    const taskServices = createFakeTaskServices({});
    const workflowService = {
      getRun: mock(() => Promise.resolve(runningRun)),
    };
    const tool = createTaskAwaitTool({
      ...baseConfig,
      ...taskServices,
      workflowService: workflowService as unknown as TestWorkflowService,
    });

    const result: unknown = await Promise.resolve(
      tool.execute!({ task_ids: ["wfr_demo"], timeout_secs: 0 }, mockToolCallOptions)
    );

    const workflowResult = result as { results: Array<Record<string, unknown>> };
    expect(workflowResult.results).toHaveLength(1);
    expect(workflowResult.results[0]).toMatchObject({
      status: "running",
      taskId: "wfr_demo",
      workflowProgress: {
        name: "demo",
        latestPhase: {
          name: "verify",
          at: "2026-01-01T00:00:02.000Z",
        },
        lastProgressAt: "2026-01-01T00:00:04.000Z",
        stepCounts: { started: 1, completed: 1, failed: 0, interrupted: 0 },
      },
    });
    expect(String(workflowResult.results[0]?.note)).toContain("Latest phase: verify");
    expect(JSON.stringify(workflowResult.results[0])).not.toContain("claimCount");
    expect(JSON.stringify(workflowResult.results[0])).not.toContain("recentEvents");
    expect(JSON.stringify(workflowResult.results[0])).not.toContain("child-task-id");
  });

  it("surfaces reservation-only workflow progress while awaiting a run", async () => {
    using tempDir = new TestTempDir("test-task-await-workflow-agent-reservation-progress");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "root-workspace" });
    const reservingRun = {
      ...createWorkflowRun("running", [
        {
          sequence: 1,
          type: "phase" as const,
          at: "2026-01-01T00:00:01.000Z",
          name: "before-agent",
        },
        {
          sequence: 2,
          type: "agent-step" as const,
          at: "2026-01-01T00:00:02.000Z",
          stepId: "slow-agent",
          inputHash: "sha256:slow-agent",
          status: "reserving" as const,
          title: "Slow agent",
        },
      ]),
      id: "wfr_reserving",
    };
    const taskServices = createFakeTaskServices({});
    const workflowService = { getRun: mock(() => Promise.resolve(reservingRun)) };
    const tool = createTaskAwaitTool({
      ...baseConfig,
      ...taskServices,
      workflowService: workflowService as unknown as TestWorkflowService,
    });

    const result: unknown = await Promise.resolve(
      tool.execute!({ task_ids: ["wfr_reserving"], timeout_secs: 0 }, mockToolCallOptions)
    );

    expect(result).toEqual({
      results: [
        expect.objectContaining({
          taskId: "wfr_reserving",
          status: "running",
          workflowProgress: {
            name: "demo",
            latestPhase: { name: "before-agent", at: "2026-01-01T00:00:01.000Z" },
            lastProgressAt: "2026-01-01T00:00:02.000Z",
            stepCounts: { started: 0, completed: 0, failed: 0, interrupted: 0 },
          },
        }),
      ],
    });
  });

  it("discovers active workflow runs when task_ids is omitted", async () => {
    using tempDir = new TestTempDir("test-task-await-tool-workflow-discovery");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });
    const backgroundedRun = {
      ...createWorkflowRun("backgrounded", [
        {
          sequence: 1,
          type: "status" as const,
          at: "2026-01-01T00:00:01.000Z",
          status: "running" as const,
        },
        {
          sequence: 2,
          type: "status" as const,
          at: "2026-01-01T00:00:02.000Z",
          status: "backgrounded" as const,
        },
      ]),
      id: "wfr_backgrounded",
      status: "backgrounded" as const,
    };

    const taskServices = createFakeTaskServices({});
    const workflowService = {
      listRuns: mock(() => Promise.resolve([backgroundedRun])),
      getRun: mock(() => Promise.resolve(backgroundedRun)),
    };
    const tool = createTaskAwaitTool({
      ...baseConfig,
      ...taskServices,
      workflowService: workflowService as unknown as TestWorkflowService,
    });

    const result: unknown = await Promise.resolve(
      tool.execute!({ timeout_secs: 0 }, mockToolCallOptions)
    );

    const workflowResult = result as {
      results: Array<{ elapsed_ms?: unknown }>;
    };
    expect(typeof workflowResult.results[0]?.elapsed_ms).toBe("number");
    expect(result).toEqual({
      results: [
        {
          status: "backgrounded",
          taskId: "wfr_backgrounded",
          elapsed_ms: workflowResult.results[0]?.elapsed_ms,
          note: "Workflow demo is backgrounded. Use task_await to monitor progress.",
        },
      ],
    });
  });

  it("polls a backgrounded workflow run until the final result is available", async () => {
    using tempDir = new TestTempDir("test-task-await-tool-workflow-poll");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });
    const backgroundedRun = {
      ...createWorkflowRun("backgrounded"),
      id: "wfr_poll",
      status: "backgrounded" as const,
    };
    const completedRun = {
      ...createWorkflowRun("completed", [
        {
          sequence: 1,
          type: "result" as const,
          at: "2026-01-01T00:00:05.000Z",
          result: { reportMarkdown: "poll complete" },
        },
        {
          sequence: 2,
          type: "status" as const,
          at: "2026-01-01T00:00:05.000Z",
          status: "completed" as const,
        },
      ]),
      id: "wfr_poll",
      status: "completed" as const,
    };
    let getRunCalls = 0;

    const taskServices = createFakeTaskServices({});
    const workflowService = {
      getRun: mock(() => Promise.resolve(getRunCalls++ === 0 ? backgroundedRun : completedRun)),
    };
    const tool = createTaskAwaitTool({
      ...baseConfig,
      ...taskServices,
      workflowService: workflowService as unknown as TestWorkflowService,
    });

    const result: unknown = await Promise.resolve(
      tool.execute!({ task_ids: ["wfr_poll"], timeout_secs: 1 }, mockToolCallOptions)
    );

    expect(result).toEqual({
      results: [
        {
          status: "completed",
          taskId: "wfr_poll",
          reportMarkdown: "poll complete",
          title: "demo",
          elapsed_ms: 5000,
          note: COMPLETED_REPORT_REFETCH_NOTE,
        },
      ],
    });
    expect(workflowService.getRun).toHaveBeenCalledTimes(2);
  });

  it("returns interrupted status with workflow_resume guidance for interrupted workflow runs", async () => {
    using tempDir = new TestTempDir("test-task-await-tool-workflow-interrupted");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });
    const interruptedRun = createWorkflowRun("interrupted", [
      {
        sequence: 1,
        type: "status",
        at: "2026-01-01T00:00:01.000Z",
        status: "running",
      },
      {
        sequence: 2,
        type: "status",
        at: "2026-01-01T00:00:05.000Z",
        status: "interrupted",
      },
    ]);

    const taskServices = createFakeTaskServices({});
    const workflowService = {
      getRun: mock(() => Promise.resolve(interruptedRun)),
    };
    const tool = createTaskAwaitTool({
      ...baseConfig,
      ...taskServices,
      workflowService: workflowService as unknown as TestWorkflowService,
    });

    const result: unknown = await Promise.resolve(
      tool.execute!({ task_ids: ["wfr_demo"] }, mockToolCallOptions)
    );

    // Interrupted is terminal for awaiting (durable state is kept), so the await resolves
    // immediately instead of polling, and the note points the agent at workflow_resume.
    const interruptedResult = result as { results: Array<{ note?: string }> };
    expect(interruptedResult.results).toHaveLength(1);
    expect(interruptedResult.results[0]).toMatchObject({
      status: "interrupted",
      taskId: "wfr_demo",
    });
    expect(interruptedResult.results[0]?.note).toContain("workflow_resume");
  });

  it("defaults to waiting on all active descendant tasks when task_ids is omitted", async () => {
    using tempDir = new TestTempDir("test-task-await-tool-descendants");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });

    const listActiveDescendantAgentTaskIds = mock(() => ["t1"]);
    const isDescendantAgentTask = mock(() => Promise.resolve(true));
    const waitForAgentReport = mock(() => Promise.resolve({ reportMarkdown: "ok" }));

    const taskServices = createFakeTaskServices({
      listActiveDescendantAgentTaskIds,
      isDescendantAgentTask,
      waitForAgentReport,
    });

    const tool = createTaskAwaitTool({ ...baseConfig, ...taskServices });

    const result: unknown = await Promise.resolve(tool.execute!({}, mockToolCallOptions));

    expect(listActiveDescendantAgentTaskIds).toHaveBeenCalledWith("parent-workspace", {
      excludeWorkflowTasks: true,
    });
    expect(result).toEqual({
      results: [
        {
          status: "completed",
          taskId: "t1",
          reportMarkdown: "ok",
          title: undefined,
          note: COMPLETED_REPORT_REFETCH_NOTE,
        },
      ],
    });
  });

  it("omitted task_ids await a reactivated child only through its stable task ID", async () => {
    using tempDir = new TestTempDir("test-task-await-tool-reactivated-descendant");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });
    const continuation = {
      kind: "workspace_turn",
      handleId: "wst_continuation",
      ownerWorkspaceId: "parent-workspace",
      workspaceId: "child-task",
      turnId: "turn-continuation",
      status: "running",
      createdAt: "2026-08-10T00:00:00.000Z",
      updatedAt: "2026-08-10T00:00:00.000Z",
      createdWorkspace: false,
      disposableWorkspace: false,
    } as const;
    const getWorkspaceTurnSnapshot = mock(() => Promise.resolve(continuation));
    const taskServices = createFakeTaskServices({
      listActiveDescendantAgentTaskIds: mock(() => ["child-task"]),
      listWorkspaceTurnTasks: mock(() => Promise.resolve([continuation])),
      isDescendantAgentTask: mock((_ancestorWorkspaceId: string, taskId: string) =>
        Promise.resolve(taskId === "child-task")
      ),
      getAgentTaskExecutionId: mock((taskId: string) =>
        taskId === "child-task" ? "wst_continuation" : null
      ),
      getWorkspaceTurnSnapshot,
    });

    const tool = createTaskAwaitTool({ ...baseConfig, ...taskServices });
    const result: unknown = await Promise.resolve(
      tool.execute!({ timeout_secs: 0, min_completed: 2 }, mockToolCallOptions)
    );

    expect(result).toEqual({
      results: [
        {
          status: "running",
          taskId: "child-task",
          note: "Workspace turn is still running.",
        },
      ],
    });
    expect(getWorkspaceTurnSnapshot).toHaveBeenCalledTimes(1);
    expect(getWorkspaceTurnSnapshot).toHaveBeenCalledWith("parent-workspace", "wst_continuation", {
      consumingWorkspaceId: "parent-workspace",
    });
  });

  it("returns running status when foreground wait is backgrounded", async () => {
    using tempDir = new TestTempDir("test-task-await-tool-backgrounded");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });

    const waitForAgentReport = mock(() => Promise.reject(new ForegroundWaitBackgroundedError()));
    const getAgentTaskStatus = mock(() => "running" as const);

    const taskServices = createFakeTaskServices({
      isDescendantAgentTask: mock(() => Promise.resolve(true)),
      waitForAgentReport,
      getAgentTaskStatus,
    });

    const tool = createTaskAwaitTool({ ...baseConfig, ...taskServices });

    const result: unknown = await Promise.resolve(
      tool.execute!({ task_ids: ["t1"] }, mockToolCallOptions)
    );

    expect(result).toEqual({
      results: [
        {
          status: "running",
          taskId: "t1",
          note: "Task sent to background because a new message was queued. Use task_await to monitor progress.",
        },
      ],
    });
  });

  it("maps wait errors to running/not_found/error statuses", async () => {
    using tempDir = new TestTempDir("test-task-await-tool-errors");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });

    const waitForAgentReport = mock((taskId: string) => {
      if (taskId === "timeout") {
        return Promise.reject(new Error("Timed out waiting for agent_report"));
      }
      if (taskId === "missing") {
        return Promise.reject(new Error("Task not found"));
      }
      return Promise.reject(new Error("Boom"));
    });

    const taskServices = createFakeTaskServices({
      isDescendantAgentTask: mock(() => Promise.resolve(true)),
      getAgentTaskStatus: mock((taskId: string) => (taskId === "timeout" ? "running" : null)),
      waitForAgentReport,
    });

    const tool = createTaskAwaitTool({ ...baseConfig, ...taskServices });

    const result: unknown = await Promise.resolve(
      tool.execute!({ task_ids: ["timeout", "missing", "boom"] }, mockToolCallOptions)
    );

    expect(result).toEqual({
      results: [
        { status: "running", taskId: "timeout" },
        { status: "not_found", taskId: "missing" },
        { status: "error", taskId: "boom", error: "Boom" },
      ],
    });
  });

  it("treats timeout_secs=0 as non-blocking for agent tasks", async () => {
    using tempDir = new TestTempDir("test-task-await-tool-timeout-zero");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });

    const waitForAgentReport = mock(() => {
      throw new Error("waitForAgentReport should not be called for timeout_secs=0");
    });
    const getAgentTaskStatus = mock(() => "running" as const);

    const taskServices = createFakeTaskServices({
      listActiveDescendantAgentTaskIds: mock(() => ["t1"]),
      isDescendantAgentTask: mock(() => Promise.resolve(true)),
      getAgentTaskStatus,
      waitForAgentReport,
    });

    const tool = createTaskAwaitTool({ ...baseConfig, ...taskServices });

    const result: unknown = await Promise.resolve(
      tool.execute!({ timeout_secs: 0 }, mockToolCallOptions)
    );

    expect(result).toEqual({ results: [{ status: "running", taskId: "t1" }] });
    expect(waitForAgentReport).toHaveBeenCalledTimes(0);
    expect(getAgentTaskStatus).toHaveBeenCalledWith("t1");
  });

  it("awaits a reawakened child through its stable task ID", async () => {
    using tempDir = new TestTempDir("test-task-await-reactivated-child");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });
    const taskServices = createFakeTaskServices({
      listActiveDescendantAgentTaskIds: mock(() => ["child-agent"]),
      isDescendantAgentTask: mock(() => Promise.resolve(true)),
      getAgentTaskExecutionId: mock(() => "wst_internal"),
      getWorkspaceTurnSnapshot: mock(() =>
        Promise.resolve({
          kind: "workspace_turn" as const,
          handleId: "wst_internal",
          ownerWorkspaceId: "parent-workspace",
          workspaceId: "child-agent",
          turnId: "turn",
          status: "running" as const,
          createdAt: "2026-08-10T00:00:00.000Z",
          updatedAt: "2026-08-10T00:00:00.000Z",
          createdWorkspace: false,
          disposableWorkspace: false,
        })
      ),
    });
    const tool = createTaskAwaitTool({ ...baseConfig, ...taskServices });

    expect(
      await Promise.resolve(
        tool.execute!({ task_ids: ["child-agent"], timeout_secs: 0 }, mockToolCallOptions)
      )
    ).toEqual({
      results: [
        {
          status: "running",
          taskId: "child-agent",
          note: "Workspace turn is still running.",
        },
      ],
    });
  });

  it("returns completed result when timeout_secs=0 and a cached report is available", async () => {
    using tempDir = new TestTempDir("test-task-await-tool-timeout-zero-cached");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });

    const getAgentTaskStatus = mock(() => null);
    const waitForAgentReport = mock(() =>
      Promise.resolve({ reportMarkdown: "ok", title: "cached-title" })
    );

    const taskServices = createFakeTaskServices({
      listActiveDescendantAgentTaskIds: mock(() => ["t1"]),
      isDescendantAgentTask: mock(() => Promise.resolve(true)),
      getAgentTaskStatus,
      waitForAgentReport,
    });

    const tool = createTaskAwaitTool({ ...baseConfig, ...taskServices });

    const result: unknown = await Promise.resolve(
      tool.execute!({ timeout_secs: 0 }, mockToolCallOptions)
    );

    expect(result).toEqual({
      results: [
        {
          status: "completed",
          taskId: "t1",
          reportMarkdown: "ok",
          title: "cached-title",
          note: COMPLETED_REPORT_REFETCH_NOTE,
        },
      ],
    });
    expect(getAgentTaskStatus).toHaveBeenCalledWith("t1");
    expect(waitForAgentReport).toHaveBeenCalledTimes(1);
    expect(waitForAgentReport).toHaveBeenCalledWith(
      "t1",
      expect.objectContaining({
        backgroundOnMessageQueued: true,
      })
    );
  });

  it("returns after the first completion by default, leaving the rest running", async () => {
    using tempDir = new TestTempDir("test-task-await-tool-min-completed-default");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });

    let t1Signal: AbortSignal | undefined;
    let t2Signal: AbortSignal | undefined;
    const waitForAgentReport = mock((taskId: string, opts?: { abortSignal?: AbortSignal }) => {
      if (taskId === "t1") {
        t1Signal = opts?.abortSignal;
        return Promise.resolve({ reportMarkdown: "report:t1", title: "title:t1" });
      }
      // t2 stays pending until its per-task signal is aborted (the early-stop detach), mirroring
      // how the real waitForAgentReport rejects with "Interrupted" when its waiter is removed.
      t2Signal = opts?.abortSignal;
      return new Promise<AgentTaskReport>((_resolve, reject) => {
        opts?.abortSignal?.addEventListener("abort", () => reject(new Error("Interrupted")), {
          once: true,
        });
      });
    });

    const taskServices = createFakeTaskServices({
      listActiveDescendantAgentTaskIds: mock(() => ["t1", "t2"]),
      isDescendantAgentTask: mock(() => Promise.resolve(true)),
      getAgentTaskStatus: mock(() => "running" as const),
      waitForAgentReport,
    });

    const tool = createTaskAwaitTool({ ...baseConfig, ...taskServices });

    const result: unknown = await Promise.resolve(
      tool.execute!({ task_ids: ["t1", "t2"] }, mockToolCallOptions)
    );

    expect(result).toEqual({
      results: [
        {
          status: "completed",
          taskId: "t1",
          reportMarkdown: "report:t1",
          title: "title:t1",
          note: COMPLETED_REPORT_REFETCH_NOTE,
        },
        { status: "running", taskId: "t2" },
      ],
    });
    // The loser's wait is detached (so TaskService can drop its waiter) without terminating it,
    // while the winner's wait is left untouched.
    expect(t2Signal?.aborted).toBe(true);
    expect(t1Signal?.aborted).toBe(false);
  });

  it("waits for every task when min_completed equals the batch size", async () => {
    using tempDir = new TestTempDir("test-task-await-tool-min-completed-total");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });

    const waitForAgentReport = mock((taskId: string) => {
      if (taskId === "t1") {
        return Promise.resolve({ reportMarkdown: "report:t1", title: "title:t1" });
      }
      // t2 finishes on a later macrotask; min_completed=2 must keep waiting for it rather than
      // returning early after t1.
      return new Promise<AgentTaskReport>((resolve) =>
        setTimeout(() => resolve({ reportMarkdown: "report:t2", title: "title:t2" }), 5)
      );
    });

    const taskServices = createFakeTaskServices({
      listActiveDescendantAgentTaskIds: mock(() => ["t1", "t2"]),
      isDescendantAgentTask: mock(() => Promise.resolve(true)),
      waitForAgentReport,
    });

    const tool = createTaskAwaitTool({ ...baseConfig, ...taskServices });

    const result: unknown = await Promise.resolve(
      tool.execute!({ task_ids: ["t1", "t2"], min_completed: 2 }, mockToolCallOptions)
    );

    expect(result).toEqual({
      results: [
        {
          status: "completed",
          taskId: "t1",
          reportMarkdown: "report:t1",
          title: "title:t1",
          note: COMPLETED_REPORT_REFETCH_NOTE,
        },
        {
          status: "completed",
          taskId: "t2",
          reportMarkdown: "report:t2",
          title: "title:t2",
          note: COMPLETED_REPORT_REFETCH_NOTE,
        },
      ],
    });
  });

  it("returns after the k-th completion when min_completed=k", async () => {
    using tempDir = new TestTempDir("test-task-await-tool-min-completed-k");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });

    const waitForAgentReport = mock((taskId: string, opts?: { abortSignal?: AbortSignal }) => {
      if (taskId === "t1" || taskId === "t2") {
        return Promise.resolve({ reportMarkdown: `report:${taskId}`, title: `title:${taskId}` });
      }
      return new Promise<AgentTaskReport>((_resolve, reject) => {
        opts?.abortSignal?.addEventListener("abort", () => reject(new Error("Interrupted")), {
          once: true,
        });
      });
    });

    const taskServices = createFakeTaskServices({
      listActiveDescendantAgentTaskIds: mock(() => ["t1", "t2", "t3"]),
      isDescendantAgentTask: mock(() => Promise.resolve(true)),
      getAgentTaskStatus: mock(() => "running" as const),
      waitForAgentReport,
    });

    const tool = createTaskAwaitTool({ ...baseConfig, ...taskServices });

    const result: unknown = await Promise.resolve(
      tool.execute!({ task_ids: ["t1", "t2", "t3"], min_completed: 2 }, mockToolCallOptions)
    );

    expect(result).toEqual({
      results: [
        {
          status: "completed",
          taskId: "t1",
          reportMarkdown: "report:t1",
          title: "title:t1",
          note: COMPLETED_REPORT_REFETCH_NOTE,
        },
        {
          status: "completed",
          taskId: "t2",
          reportMarkdown: "report:t2",
          title: "title:t2",
          note: COMPLETED_REPORT_REFETCH_NOTE,
        },
        { status: "running", taskId: "t3" },
      ],
    });
  });

  it("clamps min_completed above the awaited count to wait for all", async () => {
    using tempDir = new TestTempDir("test-task-await-tool-min-completed-clamp");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });

    const waitForAgentReport = mock((taskId: string) =>
      Promise.resolve({ reportMarkdown: `report:${taskId}`, title: `title:${taskId}` })
    );

    const taskServices = createFakeTaskServices({
      listActiveDescendantAgentTaskIds: mock(() => ["t1", "t2"]),
      isDescendantAgentTask: mock(() => Promise.resolve(true)),
      waitForAgentReport,
    });

    const tool = createTaskAwaitTool({ ...baseConfig, ...taskServices });

    const result: unknown = await Promise.resolve(
      tool.execute!({ task_ids: ["t1", "t2"], min_completed: 50 }, mockToolCallOptions)
    );

    expect(result).toEqual({
      results: [
        {
          status: "completed",
          taskId: "t1",
          reportMarkdown: "report:t1",
          title: "title:t1",
          note: COMPLETED_REPORT_REFETCH_NOTE,
        },
        {
          status: "completed",
          taskId: "t2",
          reportMarkdown: "report:t2",
          title: "title:t2",
          note: COMPLETED_REPORT_REFETCH_NOTE,
        },
      ],
    });
  });

  it("returns promptly when min_completed can no longer be reached", async () => {
    using tempDir = new TestTempDir("test-task-await-tool-min-completed-unreachable");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });

    const waitForAgentReport = mock((taskId: string) => {
      if (taskId === "t1") {
        return Promise.resolve({ reportMarkdown: "report:t1", title: "title:t1" });
      }
      // t2 fails outright, so two completions are impossible — the call must still return once
      // every task has settled rather than blocking forever.
      return Promise.reject(new Error("Boom"));
    });

    const taskServices = createFakeTaskServices({
      listActiveDescendantAgentTaskIds: mock(() => ["t1", "t2"]),
      isDescendantAgentTask: mock(() => Promise.resolve(true)),
      getAgentTaskStatus: mock(() => null),
      waitForAgentReport,
    });

    const tool = createTaskAwaitTool({ ...baseConfig, ...taskServices });

    const result: unknown = await Promise.resolve(
      tool.execute!({ task_ids: ["t1", "t2"], min_completed: 2 }, mockToolCallOptions)
    );

    expect(result).toEqual({
      results: [
        {
          status: "completed",
          taskId: "t1",
          reportMarkdown: "report:t1",
          title: "title:t1",
          note: COMPLETED_REPORT_REFETCH_NOTE,
        },
        { status: "error", taskId: "t2", error: "Boom" },
      ],
    });
  });

  it("keeps a previously-running task awaitable on a later call", async () => {
    using tempDir = new TestTempDir("test-task-await-tool-min-completed-reawait");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });

    let t2Ready = false;
    const waitForAgentReport = mock((taskId: string, opts?: { abortSignal?: AbortSignal }) => {
      if (taskId === "t1") {
        return Promise.resolve({ reportMarkdown: "report:t1", title: "title:t1" });
      }
      if (t2Ready) {
        // Simulates the cached report becoming available after the child finishes.
        return Promise.resolve({ reportMarkdown: "report:t2", title: "title:t2" });
      }
      return new Promise<AgentTaskReport>((_resolve, reject) => {
        opts?.abortSignal?.addEventListener("abort", () => reject(new Error("Interrupted")), {
          once: true,
        });
      });
    });

    const taskServices = createFakeTaskServices({
      listActiveDescendantAgentTaskIds: mock(() => ["t1", "t2"]),
      isDescendantAgentTask: mock(() => Promise.resolve(true)),
      getAgentTaskStatus: mock(() => "running" as const),
      waitForAgentReport,
    });

    const tool = createTaskAwaitTool({ ...baseConfig, ...taskServices });

    const firstResult: unknown = await Promise.resolve(
      tool.execute!({ task_ids: ["t1", "t2"] }, mockToolCallOptions)
    );
    expect(firstResult).toEqual({
      results: [
        {
          status: "completed",
          taskId: "t1",
          reportMarkdown: "report:t1",
          title: "title:t1",
          note: COMPLETED_REPORT_REFETCH_NOTE,
        },
        { status: "running", taskId: "t2" },
      ],
    });

    t2Ready = true;
    const secondResult: unknown = await Promise.resolve(
      tool.execute!({ task_ids: ["t2"] }, mockToolCallOptions)
    );
    expect(secondResult).toEqual({
      results: [
        {
          status: "completed",
          taskId: "t2",
          reportMarkdown: "report:t2",
          title: "title:t2",
          note: COMPLETED_REPORT_REFETCH_NOTE,
        },
      ],
    });
  });

  it("treats timeout_secs=0 as non-blocking regardless of min_completed", async () => {
    using tempDir = new TestTempDir("test-task-await-tool-min-completed-timeout-zero");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });

    const waitForAgentReport = mock(() => {
      throw new Error("waitForAgentReport should not be called for timeout_secs=0");
    });
    const getAgentTaskStatus = mock(() => "running" as const);

    const taskServices = createFakeTaskServices({
      listActiveDescendantAgentTaskIds: mock(() => ["t1", "t2"]),
      isDescendantAgentTask: mock(() => Promise.resolve(true)),
      getAgentTaskStatus,
      waitForAgentReport,
    });

    const tool = createTaskAwaitTool({ ...baseConfig, ...taskServices });

    const result: unknown = await Promise.resolve(
      tool.execute!(
        { task_ids: ["t1", "t2"], timeout_secs: 0, min_completed: 5 },
        mockToolCallOptions
      )
    );

    expect(result).toEqual({
      results: [
        { status: "running", taskId: "t1" },
        { status: "running", taskId: "t2" },
      ],
    });
    expect(waitForAgentReport).toHaveBeenCalledTimes(0);
  });

  it("surfaces a waiter that rejects outside its internal catches without stalling", async () => {
    using tempDir = new TestTempDir("test-task-await-tool-min-completed-reject");
    const baseConfig = createTestToolConfig(tempDir.path, { workspaceId: "parent-workspace" });

    const waitForAgentReport = mock(() =>
      Promise.resolve({ reportMarkdown: "report:t1", title: "title:t1" })
    );
    // A bash read whose getProcess rejects escapes awaitOne's per-path catches; the call must
    // still settle that task as an error so min_completed=2 can fall back to "all settled".
    const backgroundProcessManager = {
      list: mock(() => Promise.resolve([])),
      getProcess: mock(() => Promise.reject(new Error("proc boom"))),
    } as unknown as BackgroundProcessManager;

    const taskServices = createFakeTaskServices({
      listActiveDescendantAgentTaskIds: mock(() => ["t1"]),
      isDescendantAgentTask: mock(() => Promise.resolve(true)),
      waitForAgentReport,
    });

    const tool = createTaskAwaitTool({ ...baseConfig, backgroundProcessManager, ...taskServices });

    const result: unknown = await Promise.resolve(
      tool.execute!({ task_ids: ["t1", "bash:p1"], min_completed: 2 }, mockToolCallOptions)
    );

    expect(result).toEqual({
      results: [
        {
          status: "completed",
          taskId: "t1",
          reportMarkdown: "report:t1",
          title: "title:t1",
          note: COMPLETED_REPORT_REFETCH_NOTE,
        },
        { status: "error", taskId: "bash:p1", error: "proc boom" },
      ],
    });
  });
});
