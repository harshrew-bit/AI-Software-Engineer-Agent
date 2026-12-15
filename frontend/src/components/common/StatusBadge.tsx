import React from 'react';
import type { TaskStatus, WorkflowPhase } from '../../types/task';

interface StatusBadgeProps {
  status?: TaskStatus;
  phase?: WorkflowPhase;
  size?: 'sm' | 'md' | 'lg';
}

export const StatusBadge: React.FC<StatusBadgeProps> = ({
  status,
  phase,
  size = 'md',
}) => {
  const sizeClasses = {
    sm: 'text-[13px] px-2.5 py-1',
    md: 'text-[13px] px-3 py-1 font-medium',
    lg: 'text-[14px] px-3.5 py-1.5 font-medium',
  }[size];

  if (status) {
    switch (status) {
      case 'completed':
        return (
          <span
            className={`inline-flex items-center rounded-full bg-success/15 text-success border border-success/35 whitespace-nowrap ${sizeClasses}`}
          >
            Completed
          </span>
        );
      case 'running':
        return (
          <span
            className={`inline-flex items-center rounded-full bg-accent/15 text-accent border border-accent/35 whitespace-nowrap ${sizeClasses}`}
          >
            Running
          </span>
        );
      case 'paused_for_approval':
        return (
          <span
            className={`inline-flex items-center rounded-full bg-accent/15 text-accent border border-accent/45 whitespace-nowrap ${sizeClasses}`}
          >
            Awaiting Approval
          </span>
        );
      case 'failed':
        return (
          <span
            className={`inline-flex items-center rounded-full bg-error/15 text-error border border-error/35 whitespace-nowrap ${sizeClasses}`}
          >
            Failed
          </span>
        );
      case 'cancelled':
        return (
          <span
            className={`inline-flex items-center rounded-full bg-white/[0.08] text-muted border border-hairline whitespace-nowrap ${sizeClasses}`}
          >
            Cancelled
          </span>
        );
      case 'pending':
      default:
        return (
          <span
            className={`inline-flex items-center rounded-full bg-white/[0.08] text-muted border border-hairline whitespace-nowrap ${sizeClasses}`}
          >
            Queued
          </span>
        );
    }
  }

  if (phase) {
    const formattedPhase = phase
      .split('_')
      .map((word) => word.charAt(0).toUpperCase() + word.slice(1))
      .join(' ');

    return (
      <span
        className={`inline-flex items-center rounded-md bg-white/[0.07] text-ink border border-hairline font-mono whitespace-nowrap ${sizeClasses}`}
      >
        {formattedPhase}
      </span>
    );
  }

  return null;
};
