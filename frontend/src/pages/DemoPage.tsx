import React, { Suspense, lazy, useEffect, useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { ArrowRight, Pause, Play, RotateCcw, SkipForward } from 'lucide-react';

import {
  DEMO_APPROVAL_AT_MS,
  DEMO_TOTAL_MS,
  resolveDemoState,
  type DemoApprovalDecision,
} from '../fixtures/demoRun';
import { TaskHeader } from '../components/task/TaskHeader';
import { PipelineTracker } from '../components/task/PipelineTracker';
import { ActivityFeed } from '../components/task/ActivityFeed';
import { TestResultsView } from '../components/task/TestResultsView';
import { PlanView } from '../components/task/PlanView';
import { ApprovalCard } from '../components/task/ApprovalCard';
import {
  Badge,
  Button,
  buttonClasses,
  GlassPanel,
  Skeleton,
  Tabs,
  useToast,
  type TabItem,
} from '../components/ui';

const ModifiedFilesView = lazy(() => import('../components/task/ModifiedFilesView'));

type DetailTab = 'activity' | 'changes' | 'tests' | 'plan';

function formatSeconds(ms: number): string {
  const totalSeconds = Math.floor(Math.max(0, ms) / 1000);
  const mins = Math.floor(totalSeconds / 60);
  const secs = totalSeconds % 60;
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

export const DemoPage: React.FC = () => {
  const { toast } = useToast();

  const [elapsedMs, setElapsedMs] = useState<number>(0);
  const [isPlaying, setIsPlaying] = useState<boolean>(true);
  const [decision, setDecision] = useState<DemoApprovalDecision>('pending');
  const [approvalFeedback, setApprovalFeedback] = useState<string | null>(null);
  const [cancelled, setCancelled] = useState<boolean>(false);
  const [activeTab, setActiveTab] = useState<DetailTab>('activity');

  const demoState = useMemo(
    () => resolveDemoState(elapsedMs, decision, approvalFeedback, cancelled),
    [elapsedMs, decision, approvalFeedback, cancelled]
  );

  const { task, diff, events, waitingForApproval } = demoState;
  const isFinished =
    task.status === 'completed' || task.status === 'cancelled';

  useEffect(() => {
    if (!isPlaying || waitingForApproval || isFinished) {
      return;
    }

    const timer = setInterval(() => {
      setElapsedMs((prev) => {
        const next = prev + 250;
        if (decision === 'pending' && next >= DEMO_APPROVAL_AT_MS) {
          return DEMO_APPROVAL_AT_MS;
        }
        if (next >= DEMO_TOTAL_MS) {
          setIsPlaying(false);
          return DEMO_TOTAL_MS;
        }
        return next;
      });
    }, 250);

    return () => clearInterval(timer);
  }, [isPlaying, waitingForApproval, isFinished, decision]);

  const handleTogglePlay = () => {
    if (waitingForApproval || isFinished) return;
    setIsPlaying((prev) => !prev);
  };

  const handleRestart = () => {
    setElapsedMs(0);
    setDecision('pending');
    setApprovalFeedback(null);
    setCancelled(false);
    setIsPlaying(true);
    setActiveTab('activity');
  };

  const handleSkipToEnd = () => {
    setCancelled(false);
    setDecision('approved');
    setElapsedMs(DEMO_TOTAL_MS);
    setIsPlaying(false);
  };

  const handleApprovalDecision = async (
    _approvalId: string,
    approved: boolean,
    feedback?: string
  ) => {
    setApprovalFeedback(feedback?.trim() || null);
    if (approved) {
      setDecision('approved');
      setIsPlaying(true);
    } else {
      setDecision('rejected');
      setIsPlaying(false);
    }
  };

  const handleCancelDemo = async () => {
    setCancelled(true);
    setIsPlaying(false);
  };

  const handleRefreshDemo = () => {
    toast({
      variant: 'neutral',
      title: 'Demo run, simulated data',
      description: 'Replay state is driven locally with no API calls.',
    });
  };

  const activityCount = (task.tool_history?.length || 0) + events.length;
  const changesCount = task.modified_files?.length || 0;
  const testsCount = task.test_results?.length || 0;
  const planCount = task.plan?.steps?.length || 0;

  const tabItems = useMemo<TabItem[]>(
    () => [
      {
        id: 'activity',
        label: 'Activity',
        badge: activityCount,
      },
      {
        id: 'changes',
        label: 'Changes',
        badge: changesCount,
      },
      {
        id: 'tests',
        label: 'Tests',
        badge: testsCount,
      },
      {
        id: 'plan',
        label: 'Plan',
        badge: planCount,
      },
    ],
    [activityCount, changesCount, testsCount, planCount]
  );

  const progressPct = Math.min(100, Math.round((elapsedMs / DEMO_TOTAL_MS) * 100));

  const playbackLabel = waitingForApproval
    ? 'Waiting for your approval click'
    : cancelled
    ? 'Stopped'
    : decision === 'rejected'
    ? 'Approval rejected'
    : task.status === 'completed'
    ? 'Completed'
    : isPlaying
    ? 'Playing'
    : 'Paused';

  return (
    <div className="space-y-6 pb-16">
      <GlassPanel className="p-5 sm:p-6">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div className="space-y-1.5">
            <div className="flex flex-wrap items-center gap-3">
              <Badge variant="accent" size="md">
                Demo run, simulated data
              </Badge>
              <span className="text-[13px] font-mono text-muted">
                {playbackLabel}
              </span>
              <span className="text-[13px] font-mono text-ink">
                {formatSeconds(elapsedMs)} / {formatSeconds(DEMO_TOTAL_MS)}
              </span>
            </div>
            <p className="text-[15px] text-muted leading-relaxed">
              Local replay of adding a /hello FastAPI endpoint with a unit test. No network requests are made.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2 shrink-0">
            <Button
              variant="secondary"
              size="sm"
              onClick={handleTogglePlay}
              disabled={waitingForApproval || isFinished}
              title={
                waitingForApproval
                  ? 'Click Approve or Reject in the approval card below'
                  : isPlaying
                  ? 'Pause replay'
                  : 'Resume replay'
              }
            >
              {isPlaying && !waitingForApproval && !isFinished ? (
                <>
                  <Pause className="w-3.5 h-3.5" />
                  <span>Pause</span>
                </>
              ) : (
                <>
                  <Play className="w-3.5 h-3.5" />
                  <span>Resume</span>
                </>
              )}
            </Button>

            <Button variant="secondary" size="sm" onClick={handleRestart}>
              <RotateCcw className="w-3.5 h-3.5" />
              <span>Restart</span>
            </Button>

            <Button
              variant="primary"
              size="sm"
              onClick={handleSkipToEnd}
              disabled={elapsedMs >= DEMO_TOTAL_MS && decision === 'approved'}
            >
              <SkipForward className="w-3.5 h-3.5" />
              <span>Skip to end</span>
            </Button>
          </div>
        </div>

        <div className="mt-4 h-1.5 w-full rounded-full bg-white/[0.08] overflow-hidden">
          <div
            className="h-full bg-accent transition-[width] duration-200 ease-out"
            style={{ width: `${progressPct}%` }}
          />
        </div>
      </GlassPanel>

      <TaskHeader
        task={task}
        streamStatus="disconnected"
        onRefresh={handleRefreshDemo}
        onCancel={handleCancelDemo}
      />

      {waitingForApproval && task.pending_approval && (
        <ApprovalCard
          approval={task.pending_approval}
          onSubmitDecision={handleApprovalDecision}
        />
      )}

      {task.status === 'cancelled' && (
        <GlassPanel className="p-5 border-hairline-strong">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
            <div className="space-y-1">
              <p className="text-[15px] font-semibold text-ink tracking-tight">
                {decision === 'rejected'
                  ? 'Approval rejected in simulation'
                  : 'Simulation stopped'}
              </p>
              <p className="text-[14px] text-muted leading-relaxed">
                Restart to replay from the beginning, or skip to end to inspect the completed run.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2.5 shrink-0">
              <Button variant="secondary" size="sm" onClick={handleRestart}>
                <RotateCcw className="w-3.5 h-3.5" />
                <span>Restart</span>
              </Button>
              <Button variant="primary" size="sm" onClick={handleSkipToEnd}>
                <SkipForward className="w-3.5 h-3.5" />
                <span>Skip to end</span>
              </Button>
            </div>
          </div>
        </GlassPanel>
      )}

      {task.status === 'completed' && (
        <GlassPanel className="p-5 border-success/35">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
            <div className="space-y-1">
              <p className="text-[15px] font-semibold text-ink tracking-tight">
                Simulated run finished
              </p>
              <p className="text-[14px] text-muted leading-relaxed">
                Demo run, simulated data — no real branch was pushed and no pull request was opened.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2.5 shrink-0">
              <Button variant="secondary" size="sm" onClick={handleRestart}>
                <RotateCcw className="w-3.5 h-3.5" />
                <span>Replay</span>
              </Button>
              <Link to="/app" className={buttonClasses({ variant: 'primary', size: 'sm' })}>
                <span>Open workspace</span>
                <ArrowRight className="w-3.5 h-3.5" />
              </Link>
            </div>
          </div>
        </GlassPanel>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-[310px_minmax(0,1fr)] gap-6 items-start">
        <div className="lg:sticky lg:top-24 min-w-0">
          <PipelineTracker
            currentPhase={task.current_phase}
            status={task.status}
            retryCount={task.retry_count}
          />
        </div>

        <div className="min-w-0 space-y-4">
          <Tabs
            items={tabItems}
            value={activeTab}
            onChange={(id) => setActiveTab(id as DetailTab)}
          />

          <div role="tabpanel" aria-label={activeTab}>
            {activeTab === 'activity' && (
              <ActivityFeed
                toolHistory={task.tool_history || []}
                events={events}
                streamStatus="disconnected"
              />
            )}

            {activeTab === 'changes' && (
              <Suspense
                fallback={
                  <GlassPanel className="p-6 space-y-3">
                    <Skeleton className="h-6 w-40" />
                    <Skeleton className="h-48 w-full rounded-xl" />
                  </GlassPanel>
                }
              >
                <ModifiedFilesView
                  modifiedFiles={task.modified_files || []}
                  diff={diff}
                  diffLoading={false}
                />
              </Suspense>
            )}

            {activeTab === 'tests' && (
              <TestResultsView testResults={task.test_results || []} />
            )}

            {activeTab === 'plan' && <PlanView plan={task.plan} />}
          </div>
        </div>
      </div>
    </div>
  );
};

export default DemoPage;
