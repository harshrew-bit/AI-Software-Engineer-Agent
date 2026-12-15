import React, { Suspense, lazy, useMemo, useState } from 'react';
import { ArrowLeft } from 'lucide-react';

import { useTaskDetail } from '../hooks/useTaskDetail';
import { TaskHeader } from '../components/task/TaskHeader';
import { PipelineTracker } from '../components/task/PipelineTracker';
import { ActivityFeed } from '../components/task/ActivityFeed';
import { TestResultsView } from '../components/task/TestResultsView';
import { PlanView } from '../components/task/PlanView';
import { ApprovalCard } from '../components/task/ApprovalCard';
import { ErrorCard } from '../components/task/ErrorCard';
import { Button, GlassPanel, Skeleton, Tabs, type TabItem } from '../components/ui';

const ModifiedFilesView = lazy(() => import('../components/task/ModifiedFilesView'));

interface TaskDetailPageProps {
  taskId: string;
  onBack: () => void;
}

type DetailTab = 'activity' | 'changes' | 'tests' | 'plan';

export const TaskDetailPage: React.FC<TaskDetailPageProps> = ({ taskId, onBack }) => {
  const {
    task,
    diff,
    loading,
    diffLoading,
    error,
    events,
    actionLoading,
    streamStatus,
    refresh,
    submitApproval,
    submitCancel,
  } = useTaskDetail(taskId);

  const [activeTab, setActiveTab] = useState<DetailTab>('activity');

  const activityCount = (task?.tool_history?.length || 0) + events.length;
  const changesCount = task?.modified_files?.length || 0;
  const testsCount = task?.test_results?.length || 0;
  const planCount = task?.plan?.steps?.length || 0;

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

  if (loading && !task) {
    return (
      <div className="space-y-6 pb-16">
        <GlassPanel className="p-6 space-y-4">
          <div className="flex items-center justify-between gap-4">
            <div className="flex items-center gap-3">
              <Skeleton className="h-7 w-24 rounded-full" />
              <Skeleton className="h-7 w-40 rounded-full" />
            </div>
            <Skeleton className="h-9 w-24 rounded-lg" />
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5">
            <Skeleton className="h-16 w-full rounded-xl" />
            <Skeleton className="h-16 w-full rounded-xl" />
          </div>
          <Skeleton className="h-20 w-full rounded-xl" />
        </GlassPanel>

        <div className="grid grid-cols-1 lg:grid-cols-[310px_minmax(0,1fr)] gap-6 items-start">
          <GlassPanel className="p-5 space-y-4">
            <Skeleton className="h-5 w-24" />
            <Skeleton className="h-12 w-full rounded-xl" />
            <Skeleton className="h-12 w-full rounded-xl" />
            <Skeleton className="h-12 w-full rounded-xl" />
            <Skeleton className="h-12 w-full rounded-xl" />
          </GlassPanel>
          <GlassPanel className="p-6 space-y-4">
            <Skeleton className="h-10 w-80 max-w-full rounded-xl" />
            <Skeleton className="h-24 w-full rounded-xl" />
            <Skeleton className="h-24 w-full rounded-xl" />
          </GlassPanel>
        </div>
      </div>
    );
  }

  if (error && !task) {
    return (
      <div className="py-12 max-w-xl mx-auto">
        <GlassPanel className="p-6 border-error/40 text-center space-y-4">
          <h2 className="text-lg font-semibold text-ink tracking-tight">
            Unable to load run
          </h2>
          <p className="text-[15px] text-muted leading-relaxed">{error}</p>
          <div className="flex flex-wrap items-center justify-center gap-3 pt-2">
            <Button variant="secondary" size="sm" onClick={onBack}>
              <ArrowLeft className="w-3.5 h-3.5" />
              <span>Back to workspace</span>
            </Button>
            <Button variant="primary" size="sm" onClick={refresh}>
              Retry
            </Button>
          </div>
        </GlassPanel>
      </div>
    );
  }

  if (!task) return null;

  const isPausedForApproval =
    task.status === 'paused_for_approval' || !!task.pending_approval;
  const isFailed = task.status === 'failed';

  return (
    <div className="space-y-6 pb-16">
      <TaskHeader
        task={task}
        streamStatus={streamStatus}
        onRefresh={refresh}
        onCancel={submitCancel}
        actionLoading={actionLoading}
      />

      {isPausedForApproval && task.pending_approval && (
        <ApprovalCard
          approval={task.pending_approval}
          onSubmitDecision={submitApproval}
          actionLoading={actionLoading}
        />
      )}

      {isFailed && (
        <ErrorCard
          errorMessage={task.error_message}
          lastPhase={task.current_phase}
          onRetry={onBack}
        />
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
                streamStatus={streamStatus}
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
                  diffLoading={diffLoading}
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
