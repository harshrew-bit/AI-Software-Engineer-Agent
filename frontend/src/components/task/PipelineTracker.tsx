import React from 'react';
import { Check, Circle, Minus, Pause, X } from 'lucide-react';
import { GlassPanel, Badge } from '../ui';
import { cn } from '../ui/utils';
import type { TaskStatus, WorkflowPhase } from '../../types/task';

interface PipelineTrackerProps {
  currentPhase: WorkflowPhase;
  status: TaskStatus;
  retryCount?: number;
}

type StepState =
  | 'completed'
  | 'active'
  | 'waiting_for_approval'
  | 'debugging'
  | 'failed'
  | 'cancelled'
  | 'pending';

interface PhaseDefinition {
  key: string;
  label: string;
  description: string;
}

const PHASES: PhaseDefinition[] = [
  {
    key: 'repository_analysis',
    label: 'Analyse',
    description: 'Repository structure and context',
  },
  {
    key: 'planning',
    label: 'Plan',
    description: 'Implementation strategy and target files',
  },
  {
    key: 'coding',
    label: 'Code',
    description: 'Edits and tool calls in sandbox',
  },
  {
    key: 'testing',
    label: 'Test',
    description: 'Automated suite verification',
  },
  {
    key: 'debugging',
    label: 'Debug',
    description: 'Self-healing fix loop',
  },
  {
    key: 'review',
    label: 'Review & Commit',
    description: 'Diff inspection and local commit',
  },
  {
    key: 'pull_request',
    label: 'Pull request',
    description: 'Remote branch push and PR',
  },
];

function resolvePhaseIndex(phase: WorkflowPhase): number {
  switch (phase) {
    case 'initialized':
      return -1;
    case 'repository_analysis':
      return 0;
    case 'planning':
      return 1;
    case 'coding':
      return 2;
    case 'testing':
      return 3;
    case 'debugging':
      return 4;
    case 'review':
    case 'commit':
      return 5;
    case 'pull_request':
    case 'finished':
      return 6;
    default:
      return 0;
  }
}

export const PipelineTracker: React.FC<PipelineTrackerProps> = ({
  currentPhase,
  status,
  retryCount = 0,
}) => {
  const currentIdx = resolvePhaseIndex(currentPhase);

  const getPhaseState = (phaseIndex: number): StepState => {
    if (status === 'completed') {
      return 'completed';
    }

    if (status === 'cancelled') {
      if (phaseIndex < currentIdx) return 'completed';
      if (phaseIndex === currentIdx) return 'cancelled';
      return 'pending';
    }

    if (status === 'paused_for_approval') {
      if (phaseIndex === currentIdx) return 'waiting_for_approval';
      return phaseIndex < currentIdx ? 'completed' : 'pending';
    }

    if (status === 'failed') {
      if (phaseIndex === currentIdx) return 'failed';
      if (currentPhase === 'finished' && phaseIndex === 6) return 'failed';
      return phaseIndex < currentIdx ? 'completed' : 'pending';
    }

    if (phaseIndex < currentIdx) {
      return 'completed';
    }

    if (phaseIndex === currentIdx) {
      return currentPhase === 'debugging' ? 'debugging' : 'active';
    }

    return 'pending';
  };

  return (
    <GlassPanel className="p-5">
      <div className="flex items-center justify-between gap-2 pb-4 mb-5 border-b border-hairline">
        <div>
          <h2 className="text-[15px] font-semibold text-ink tracking-tight">Timeline</h2>
          <p className="text-[13px] text-muted mt-0.5 font-mono">
            {currentPhase.replace(/_/g, ' ')}
          </p>
        </div>

        {retryCount > 0 && (
          <Badge variant="accent" size="sm" mono>
            {retryCount} {retryCount === 1 ? 'retry' : 'retries'}
          </Badge>
        )}
      </div>

      <ol className="relative space-y-1">
        {PHASES.map((phase, idx) => {
          const state = getPhaseState(idx);
          const isLast = idx === PHASES.length - 1;
          const isHighlighted =
            state === 'active' || state === 'debugging' || state === 'waiting_for_approval';
          const isDebugRow = phase.key === 'debugging';

          return (
            <li key={phase.key} className="relative flex items-start gap-3.5 pb-4 last:pb-0">
              {!isLast && (
                <span
                  aria-hidden="true"
                  className={cn(
                    'absolute left-[15px] top-8 bottom-0 w-px transition-colors duration-300',
                    state === 'completed' ? 'bg-success/45' : 'bg-hairline'
                  )}
                />
              )}

              <div
                aria-label={state.replace(/_/g, ' ')}
                className={cn(
                  'relative shrink-0 mt-0.5 w-8 h-8 rounded-full border flex items-center justify-center transition-colors duration-200',
                  state === 'completed' &&
                    'bg-success/15 border-success/50 text-success',
                  (state === 'active' || state === 'debugging') &&
                    'bg-accent/15 border-accent text-accent',
                  state === 'waiting_for_approval' &&
                    'bg-accent/15 border-accent text-accent',
                  state === 'failed' && 'bg-error/15 border-error text-error',
                  state === 'cancelled' && 'bg-white/[0.08] border-hairline-strong text-muted',
                  state === 'pending' && 'bg-white/[0.04] border-hairline text-muted'
                )}
              >
                {state === 'completed' ? (
                  <Check className="w-4 h-4" />
                ) : state === 'failed' ? (
                  <X className="w-4 h-4" />
                ) : state === 'waiting_for_approval' ? (
                  <Pause className="w-3.5 h-3.5" />
                ) : state === 'cancelled' ? (
                  <Minus className="w-3.5 h-3.5" />
                ) : state === 'active' || state === 'debugging' ? (
                  <span className="w-2.5 h-2.5 rounded-full bg-accent" />
                ) : (
                  <Circle className="w-3.5 h-3.5" />
                )}
              </div>

              <div
                className={cn(
                  'flex-1 min-w-0 rounded-xl px-3 py-2 transition-colors duration-200',
                  isHighlighted && 'bg-accent/[0.08] border border-accent/35',
                  state === 'failed' && 'bg-error/[0.08] border border-error/35',
                  !isHighlighted && state !== 'failed' && 'border border-transparent'
                )}
              >
                <div className="flex items-center justify-between gap-2">
                  <span
                    className={cn(
                      'text-[15px] font-medium tracking-tight',
                      isHighlighted || state === 'completed'
                        ? 'text-ink'
                        : state === 'failed'
                        ? 'text-error'
                        : 'text-muted'
                    )}
                  >
                    {phase.label}
                  </span>

                  {isDebugRow && (retryCount > 0 || state === 'debugging') && (
                    <span className="text-[13px] font-mono px-2 py-0.5 rounded bg-accent/15 text-accent border border-accent/30">
                      {retryCount > 0 ? `Retry #${retryCount}` : 'Active'}
                    </span>
                  )}

                  {!isDebugRow && state === 'waiting_for_approval' && (
                    <span className="text-[13px] font-mono text-accent">
                      Approval
                    </span>
                  )}

                  {state === 'failed' && (
                    <span className="text-[13px] font-mono text-error">
                      Failed
                    </span>
                  )}

                  {state === 'cancelled' && (
                    <span className="text-[13px] font-mono text-muted">
                      Stopped
                    </span>
                  )}
                </div>

                <p className="text-[13px] text-muted mt-0.5 leading-snug">
                  {phase.description}
                </p>
              </div>
            </li>
          );
        })}
      </ol>
    </GlassPanel>
  );
};
