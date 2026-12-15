import React from 'react';
import { Badge, Button, GlassPanel } from '../ui';
import type { WorkflowPhase } from '../../types/task';

interface ErrorCardProps {
  errorMessage: string | null | undefined;
  lastPhase?: WorkflowPhase;
  onRetry?: () => void;
}

export const ErrorCard: React.FC<ErrorCardProps> = ({
  errorMessage,
  lastPhase,
  onRetry,
}) => {
  return (
    <GlassPanel className="p-5 sm:p-6 border-error/45">
      <div className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-lg font-semibold text-ink tracking-tight">
            Run failed
          </h2>
          {lastPhase && (
            <Badge variant="error" size="sm" mono>
              Phase: {lastPhase.replace(/_/g, ' ')}
            </Badge>
          )}
        </div>

        <div className="p-4 rounded-xl bg-surface-code border border-error/30 text-[13px] font-mono text-error whitespace-pre-wrap leading-relaxed select-text max-h-60 overflow-y-auto">
          {errorMessage || 'An unexpected error interrupted this run.'}
        </div>

        {onRetry && (
          <div className="pt-1 flex justify-end">
            <Button variant="secondary" size="sm" onClick={onRetry}>
              Start a new run
            </Button>
          </div>
        )}
      </div>
    </GlassPanel>
  );
};
