import React, { useState } from 'react';
import { Check, Copy, ExternalLink, RotateCw } from 'lucide-react';
import { StatusBadge } from '../common/StatusBadge';
import { Button, GlassPanel, Modal, useToast } from '../ui';
import type { TaskDetailResponse } from '../../types/task';
import type { StreamStatus } from '../../hooks/useTaskDetail';

interface TaskHeaderProps {
  task: TaskDetailResponse;
  streamStatus?: StreamStatus;
  onRefresh: () => void;
  onCancel: () => Promise<void> | void;
  actionLoading?: boolean;
}

function formatRepoLabel(repoUrl: string): string {
  try {
    const parsed = new URL(repoUrl);
    return parsed.pathname.replace(/^\/+|\/+$/g, '').replace(/\.git$/, '') || repoUrl;
  } catch {
    return repoUrl;
  }
}

export const TaskHeader: React.FC<TaskHeaderProps> = ({
  task,
  streamStatus = 'disconnected',
  onRefresh,
  onCancel,
  actionLoading = false,
}) => {
  const [copiedId, setCopiedId] = useState<boolean>(false);
  const [confirmOpen, setConfirmOpen] = useState<boolean>(false);
  const { toast } = useToast();

  const isCancellable = ['pending', 'running', 'paused_for_approval'].includes(task.status);
  const isFinished = ['completed', 'failed', 'cancelled'].includes(task.status);
  const repoLabel = formatRepoLabel(task.repository_url);

  const copyTaskId = async () => {
    try {
      await navigator.clipboard.writeText(task.id);
      setCopiedId(true);
      setTimeout(() => setCopiedId(false), 2000);
    } catch (err) {
      console.error('Failed to copy task ID:', err);
    }
  };

  const handleConfirmCancel = async () => {
    try {
      await onCancel();
      setConfirmOpen(false);
      toast({
        variant: 'neutral',
        title: 'Cancellation requested',
        description: 'The agent run is stopping cleanly.',
      });
    } catch (err: any) {
      toast({
        variant: 'error',
        title: 'Unable to cancel run',
        description: err?.message || 'An unexpected error occurred.',
      });
    }
  };

  return (
    <>
      <GlassPanel className="p-5 sm:p-6">
        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4 pb-5 border-b border-hairline">
          <div className="flex flex-wrap items-center gap-2.5 min-w-0">
            <StatusBadge status={task.status} size="md" />

            <div className="flex items-center gap-2 bg-surface-code px-3 py-1.5 rounded-full border border-hairline max-w-full min-w-0">
              <span className="font-mono text-[13px] text-ink truncate" title={task.id}>
                {task.id}
              </span>
              <button
                type="button"
                onClick={copyTaskId}
                className="p-1 text-muted hover:text-ink transition-colors rounded shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
                title="Copy Task ID"
                aria-label="Copy Task ID"
              >
                {copiedId ? (
                  <Check className="w-3.5 h-3.5 text-success" />
                ) : (
                  <Copy className="w-3.5 h-3.5" />
                )}
              </button>
            </div>

            {!isFinished && streamStatus === 'reconnecting' && (
              <span className="text-[13px] font-mono text-muted">
                Reconnecting...
              </span>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2 shrink-0">
            {task.pull_request_url && (
              <a
                href={task.pull_request_url}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1.5 h-9 px-3.5 rounded-lg bg-success/15 hover:bg-success/25 text-success text-[13px] font-medium border border-success/35 transition-colors duration-200 ease-titanium focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
              >
                <span>View Pull Request</span>
                <ExternalLink className="w-3.5 h-3.5" />
              </a>
            )}

            {isCancellable && (
              <Button
                variant="danger"
                size="sm"
                onClick={() => setConfirmOpen(true)}
                disabled={actionLoading}
              >
                Cancel
              </Button>
            )}

            <Button
              variant="secondary"
              size="sm"
              onClick={onRefresh}
              title="Refresh task state"
              aria-label="Refresh task state"
            >
              <RotateCw className="w-3.5 h-3.5" />
              <span>Refresh</span>
            </Button>
          </div>
        </div>

        <div className="mt-5 grid grid-cols-1 md:grid-cols-2 gap-3.5">
          <div className="p-3.5 rounded-xl bg-white/[0.04] border border-hairline min-w-0">
            <span className="text-[13px] font-mono text-muted uppercase tracking-wider block mb-1">
              Repository
            </span>
            <a
              href={task.repository_url}
              target="_blank"
              rel="noopener noreferrer"
              className="text-[14px] font-mono text-accent hover:underline inline-flex items-center gap-1.5 max-w-full group rounded focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
              title={task.repository_url}
            >
              <span className="truncate">{repoLabel}</span>
              <ExternalLink className="w-3.5 h-3.5 shrink-0" />
            </a>
          </div>

          <div className="p-3.5 rounded-xl bg-white/[0.04] border border-hairline min-w-0">
            <span className="text-[13px] font-mono text-muted uppercase tracking-wider block mb-1">
              Branches
            </span>
            <div className="flex items-center gap-2.5 text-[14px] font-mono text-muted flex-wrap min-w-0">
              <span className="inline-flex items-center gap-1.5 min-w-0 max-w-full">
                <span className="truncate">{task.base_branch}</span>
                <span aria-hidden="true">-&gt;</span>
                <span className="text-ink truncate">{task.working_branch}</span>
              </span>
              {task.commit_sha && (
                <span className="px-2 py-0.5 rounded bg-surface-code border border-hairline text-[13px] text-success">
                  {task.commit_sha.substring(0, 7)}
                </span>
              )}
            </div>
          </div>
        </div>

        <div className="mt-4">
          <span className="text-[13px] font-mono text-muted uppercase tracking-wider block mb-1.5">
            Instruction
          </span>
          <div className="glass-surface-code p-4 text-[15px] text-ink leading-relaxed whitespace-pre-wrap select-text break-words">
            {task.user_instruction}
          </div>
        </div>

        <div className="mt-4 pt-3 border-t border-hairline flex flex-wrap items-center justify-between gap-2 text-[13px] text-muted font-mono">
          <span>Started {new Date(task.created_at).toLocaleString()}</span>
          <span>Updated {new Date(task.updated_at).toLocaleTimeString()}</span>
        </div>
      </GlassPanel>

      <Modal
        open={confirmOpen}
        onClose={() => !actionLoading && setConfirmOpen(false)}
        title="Cancel this run?"
        description="This stops agent execution and discards any unfinished work in the sandbox."
        footer={
          <>
            <Button
              variant="secondary"
              size="sm"
              onClick={() => setConfirmOpen(false)}
              disabled={actionLoading}
            >
              Keep running
            </Button>
            <Button
              variant="danger"
              size="sm"
              loading={actionLoading}
              onClick={handleConfirmCancel}
            >
              Cancel run
            </Button>
          </>
        }
      >
        <div className="glass-surface-code p-3.5 text-[13px] font-mono text-muted space-y-1">
          <div className="text-ink truncate">{repoLabel}</div>
          <div className="truncate">
            {task.base_branch} -&gt; {task.working_branch}
          </div>
        </div>
      </Modal>
    </>
  );
};
