import React, { useMemo, useState } from 'react';
import { ExternalLink, RefreshCw } from 'lucide-react';
import { StatusBadge } from '../common/StatusBadge';
import { Button, GlassPanel, Skeleton } from '../ui';
import type { TaskResponse } from '../../types/task';

interface TaskListTableProps {
  tasks: TaskResponse[];
  loading: boolean;
  error?: string | null;
  onSelectTask: (taskId: string) => void;
  onRefresh: () => void;
}

export const TaskListTable: React.FC<TaskListTableProps> = ({
  tasks,
  loading,
  error = null,
  onSelectTask,
  onRefresh,
}) => {
  const [searchQuery, setSearchQuery] = useState<string>('');
  const [statusFilter, setStatusFilter] = useState<string>('all');

  const formatDate = (dateStr: string) => {
    try {
      return new Date(dateStr).toLocaleDateString(undefined, {
        month: 'short',
        day: 'numeric',
        hour: '2-digit',
        minute: '2-digit',
      });
    } catch {
      return dateStr;
    }
  };

  const getRepoName = (url: string) => {
    try {
      const cleaned = url.replace(/\/+$/, '').replace(/\.git$/, '');
      const parts = cleaned.split('/');
      if (parts.length >= 2) {
        return `${parts[parts.length - 2]}/${parts[parts.length - 1]}`;
      }
      return url;
    } catch {
      return url;
    }
  };

  const filteredTasks = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return tasks.filter((task) => {
      const matchesSearch =
        q === '' ||
        task.id.toLowerCase().includes(q) ||
        task.repository_url.toLowerCase().includes(q) ||
        task.user_instruction.toLowerCase().includes(q);

      const matchesStatus =
        statusFilter === 'all' || task.status === statusFilter;

      return matchesSearch && matchesStatus;
    });
  }, [tasks, searchQuery, statusFilter]);

  const hasFilters = searchQuery.trim() !== '' || statusFilter !== 'all';

  return (
    <GlassPanel className="overflow-hidden">
      <div className="p-5 md:p-6 border-b border-hairline flex flex-col gap-4">
        <div className="min-w-0">
          <h2 className="text-lg font-semibold tracking-tight text-ink">
            Recent runs
          </h2>
          <p className="text-[15px] text-muted mt-0.5">
            Select a run to inspect tool traces, diffs, test results, and approval state.
          </p>
        </div>

        <div className="flex flex-col sm:flex-row sm:items-center gap-2.5 w-full">
          <input
            type="text"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Search repo or prompt..."
            aria-label="Search recent runs"
            className="px-3.5 h-10 bg-surface-input border border-input-border hover:border-white/40 rounded-xl text-[14px] text-ink placeholder:text-placeholder focus-visible:outline-none focus-visible:border-accent focus-visible:ring-2 focus-visible:ring-accent/45 w-full sm:flex-1 sm:max-w-xs font-mono"
          />

          <div className="flex items-center gap-2.5 w-full sm:w-auto sm:ml-auto">
            <select
              value={statusFilter}
              onChange={(e) => setStatusFilter(e.target.value)}
              aria-label="Filter by status"
              className="flex-1 sm:flex-none px-3 py-2 h-10 leading-normal bg-surface-input border border-input-border hover:border-white/40 rounded-xl text-[14px] text-ink focus-visible:outline-none focus-visible:border-accent focus-visible:ring-2 focus-visible:ring-accent/45 font-mono"
            >
              <option value="all">All statuses</option>
              <option value="pending">Queued</option>
              <option value="running">Running</option>
              <option value="paused_for_approval">Awaiting Approval</option>
              <option value="completed">Completed</option>
              <option value="failed">Failed</option>
              <option value="cancelled">Cancelled</option>
            </select>

            <button
              type="button"
              onClick={onRefresh}
              disabled={loading}
              className="h-10 w-10 shrink-0 inline-flex items-center justify-center rounded-xl bg-white/[0.07] border border-hairline text-muted hover:text-ink hover:bg-white/[0.12] transition-colors duration-200 disabled:opacity-45 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
              title="Refresh runs"
              aria-label="Refresh runs"
            >
              <RefreshCw className={`w-4 h-4 ${loading ? 'animate-spin text-accent' : ''}`} />
            </button>
          </div>
        </div>
      </div>

      {error && (
        <div
          role="alert"
          className="px-5 py-3.5 bg-error/10 border-b border-error/30 flex items-center justify-between gap-3 text-[14px] text-error"
        >
          <span className="min-w-0 truncate">{error}</span>
          <Button variant="secondary" size="sm" onClick={onRefresh}>
            Retry
          </Button>
        </div>
      )}

      {loading && tasks.length === 0 ? (
        <div className="p-5 md:p-6 space-y-3" aria-label="Loading recent runs">
          {[0, 1, 2, 3].map((row) => (
            <div
              key={row}
              className="p-4 rounded-xl bg-white/[0.04] border border-hairline flex items-center justify-between gap-4"
            >
              <div className="space-y-2 flex-1">
                <Skeleton className="h-4 w-40" />
                <Skeleton className="h-3.5 w-3/4" />
              </div>
              <div className="flex items-center gap-3 shrink-0">
                <Skeleton rounded="full" className="h-7 w-20" />
                <Skeleton className="h-4 w-16" />
              </div>
            </div>
          ))}
        </div>
      ) : error && tasks.length === 0 ? (
        <div className="p-10 sm:p-12 text-center space-y-3">
          <p className="text-[15px] font-medium text-ink">Unable to load runs</p>
          <p className="text-[14px] text-muted max-w-sm mx-auto leading-relaxed">
            Ensure the backend API server is running and reachable, then try again.
          </p>
          <div className="pt-1">
            <Button variant="secondary" size="sm" onClick={onRefresh}>
              Retry connection
            </Button>
          </div>
        </div>
      ) : tasks.length === 0 ? (
        <div className="p-10 sm:p-12 text-center space-y-1.5">
          <p className="text-[15px] font-medium text-ink">No runs yet</p>
          <p className="text-[14px] text-muted max-w-sm mx-auto leading-relaxed">
            Enter a repository URL and instruction above to start your first run.
          </p>
        </div>
      ) : filteredTasks.length === 0 ? (
        <div className="p-10 text-center space-y-3">
          <p className="text-[14px] text-muted">
            No runs match the current search or status filter.
          </p>
          {hasFilters && (
            <Button
              variant="ghost"
              size="sm"
              onClick={() => {
                setSearchQuery('');
                setStatusFilter('all');
              }}
            >
              Clear filters
            </Button>
          )}
        </div>
      ) : (
        <div className="divide-y divide-white/[0.08]">
          {filteredTasks.map((task) => (
            <div
              key={task.id}
              role="button"
              tabIndex={0}
              onClick={() => onSelectTask(task.id)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault();
                  onSelectTask(task.id);
                }
              }}
              className="px-5 md:px-6 py-4 hover:bg-white/[0.04] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-accent focus-visible:bg-white/[0.05] cursor-pointer transition-colors duration-200 flex flex-col lg:flex-row lg:items-center justify-between gap-3"
            >
              <div className="min-w-0 flex-1 space-y-1">
                <div className="flex items-center gap-2.5 flex-wrap">
                  <span className="font-mono text-[14px] font-medium text-ink truncate max-w-full">
                    {getRepoName(task.repository_url)}
                  </span>
                  <span className="font-mono text-[13px] text-muted truncate max-w-full">
                    {task.id}
                  </span>
                </div>
                <p className="text-[15px] text-muted truncate max-w-2xl">
                  {task.user_instruction}
                </p>
              </div>

              <div className="flex items-center gap-2.5 flex-wrap shrink-0">
                <StatusBadge status={task.status} size="sm" />
                <StatusBadge phase={task.current_phase} size="sm" />

                {task.pull_request_url ? (
                  <a
                    href={task.pull_request_url}
                    target="_blank"
                    rel="noopener noreferrer"
                    onClick={(e) => e.stopPropagation()}
                    className="inline-flex items-center gap-1.5 text-[13px] px-2.5 py-1 rounded-full bg-success/15 text-success border border-success/35 hover:bg-success/25 transition-colors font-mono focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
                  >
                    <span>PR</span>
                    <ExternalLink className="w-3.5 h-3.5" />
                  </a>
                ) : task.commit_sha ? (
                  <span className="inline-flex items-center text-[13px] px-2.5 py-1 rounded-full bg-white/[0.07] text-muted border border-hairline font-mono">
                    {task.commit_sha.substring(0, 7)}
                  </span>
                ) : null}

                <span className="text-[13px] font-mono text-muted">
                  {formatDate(task.created_at)}
                </span>
              </div>
            </div>
          ))}
        </div>
      )}
    </GlassPanel>
  );
};
