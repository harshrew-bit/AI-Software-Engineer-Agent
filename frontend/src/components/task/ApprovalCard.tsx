import React, { useState } from 'react';
import { CodeBlock } from '../common/CodeBlock';
import { Badge, Button, GlassPanel, Input, useToast } from '../ui';
import type { PendingApproval } from '../../types/task';

interface ApprovalCardProps {
  approval: PendingApproval;
  onSubmitDecision: (approvalId: string, approved: boolean, feedback?: string) => Promise<void>;
  actionLoading?: boolean;
}

export const ApprovalCard: React.FC<ApprovalCardProps> = ({
  approval,
  onSubmitDecision,
  actionLoading = false,
}) => {
  const [feedback, setFeedback] = useState<string>('');
  const [pendingDecision, setPendingDecision] = useState<'approve' | 'reject' | null>(null);
  const { toast } = useToast();

  const approvalId = approval.approval_id || approval.id || `appr_${approval.tool_name}`;
  const payloadData =
    approval.payload && Object.keys(approval.payload).length > 0
      ? approval.payload
      : approval.action_payload;

  const isBusy = actionLoading || pendingDecision !== null;

  const handleDecision = async (approved: boolean) => {
    setPendingDecision(approved ? 'approve' : 'reject');
    try {
      await onSubmitDecision(approvalId, approved, feedback.trim() || undefined);
      setFeedback('');
      toast({
        variant: approved ? 'success' : 'neutral',
        title: approved ? 'Action approved' : 'Action rejected',
        description: approved
          ? 'The agent is resuming execution.'
          : 'Feedback was sent back to the agent.',
      });
    } catch (err: any) {
      toast({
        variant: 'error',
        title: 'Approval request failed',
        description: err?.message || 'Could not submit your decision.',
      });
    } finally {
      setPendingDecision(null);
    }
  };

  return (
    <GlassPanel className="p-5 sm:p-6 border-accent/50">
      <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-3 pb-4 border-b border-hairline">
        <div>
          <div className="flex items-center gap-2.5 flex-wrap">
            <h2 className="text-lg font-semibold text-ink tracking-tight">
              Approval required
            </h2>
            <Badge variant="accent" size="sm" mono>
              {approval.tool_name || approval.action_type}
            </Badge>
            {approval.action_type &&
              approval.tool_name &&
              approval.action_type !== approval.tool_name && (
                <Badge variant="neutral" size="sm" mono>
                  {approval.action_type}
                </Badge>
              )}
          </div>
          <p className="text-[15px] text-muted mt-1 leading-relaxed">
            Execution is paused until you approve or reject this action.
          </p>
        </div>

        <span className="text-[13px] font-mono text-muted bg-surface-code px-3 py-1 rounded-lg border border-hairline self-start">
          {approvalId}
        </span>
      </div>

      <div className="mt-4 space-y-4">
        <div>
          <span className="text-[13px] font-mono text-muted uppercase tracking-wider block mb-1.5">
            Reason
          </span>
          <div className="glass-surface-code p-3.5 text-[15px] text-ink leading-relaxed">
            {approval.reason ||
              `Action '${approval.tool_name || approval.action_type}' requires confirmation before running.`}
          </div>
        </div>

        {payloadData && Object.keys(payloadData).length > 0 && (
          <div>
            <span className="text-[13px] font-mono text-muted uppercase tracking-wider block mb-1.5">
              Payload
            </span>
            <CodeBlock
              code={payloadData}
              language="json"
              maxHeight="max-h-52"
            />
          </div>
        )}

        <Input
          label="Feedback (optional)"
          value={feedback}
          onChange={(e) => setFeedback(e.target.value)}
          placeholder="Add instructions or reason for rejection..."
          disabled={isBusy}
          maxLength={2000}
        />

        <div className="pt-1 flex flex-wrap items-center justify-end gap-3">
          <Button
            variant="danger"
            size="md"
            loading={pendingDecision === 'reject'}
            disabled={isBusy}
            onClick={() => handleDecision(false)}
          >
            Reject
          </Button>

          <Button
            variant="primary"
            size="md"
            loading={pendingDecision === 'approve'}
            disabled={isBusy}
            onClick={() => handleDecision(true)}
          >
            Approve
          </Button>
        </div>
      </div>
    </GlassPanel>
  );
};
