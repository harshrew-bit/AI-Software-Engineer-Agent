import React from 'react';
import { CheckCircle2, Clock, XCircle } from 'lucide-react';
import { Badge, GlassPanel } from '../ui';
import type { AgentPlan } from '../../types/task';

interface PlanViewProps {
  plan: AgentPlan | null | undefined;
}

export const PlanView: React.FC<PlanViewProps> = ({ plan }) => {
  return (
    <GlassPanel className="p-5 sm:p-6">
      {!plan ? (
        <div className="py-10 text-center space-y-2">
          <p className="text-[15px] font-medium text-ink">No plan generated yet</p>
          <p className="text-[14px] text-muted max-w-sm mx-auto leading-relaxed">
            Once repository analysis finishes, the architectural plan and step breakdown will appear here.
          </p>
        </div>
      ) : (
        <div className="space-y-6">
          <div className="pb-4 border-b border-hairline">
            <span className="text-[13px] font-mono text-muted uppercase tracking-wider">
              Objective
            </span>
            <h3 className="text-lg font-semibold text-ink tracking-tight mt-1">
              {plan.objective}
            </h3>
            {plan.architecture_overview && (
              <p className="text-[15px] text-muted mt-2 leading-relaxed">
                {plan.architecture_overview}
              </p>
            )}
          </div>

          <div className="space-y-3">
            {plan.steps.map((step, idx) => {
              const isDone = step.completed || step.status === 'completed';
              const isFailedStep = step.status === 'failed';
              const isInProgress = step.status === 'in_progress';

              return (
                <div
                  key={step.step_id || idx}
                  className="glass-surface-code p-4 flex items-start gap-3.5"
                >
                  <div className="w-6 h-6 rounded-md bg-white/[0.06] border border-hairline flex items-center justify-center shrink-0 mt-0.5">
                    {isDone ? (
                      <CheckCircle2 className="w-4 h-4 text-success" />
                    ) : isFailedStep ? (
                      <XCircle className="w-4 h-4 text-error" />
                    ) : isInProgress ? (
                      <span className="w-2.5 h-2.5 rounded-full bg-accent" />
                    ) : (
                      <Clock className="w-3.5 h-3.5 text-muted" />
                    )}
                  </div>

                  <div className="flex-1 min-w-0">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <h4 className="text-[15px] font-medium text-ink">
                        {idx + 1}. {step.title}
                      </h4>
                      <Badge
                        variant={
                          isDone
                            ? 'success'
                            : isFailedStep
                            ? 'error'
                            : isInProgress
                            ? 'accent'
                            : 'neutral'
                        }
                        size="sm"
                        mono
                      >
                        {step.status}
                      </Badge>
                    </div>

                    <p className="text-[15px] text-muted mt-1.5 leading-relaxed">
                      {step.description}
                    </p>

                    {step.target_files && step.target_files.length > 0 && (
                      <div className="mt-2.5 flex flex-wrap gap-1.5">
                        {step.target_files.map((file, fIdx) => (
                          <span
                            key={fIdx}
                            className="text-[13px] font-mono px-2.5 py-0.5 rounded bg-white/[0.06] text-accent border border-hairline"
                          >
                            {file}
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </GlassPanel>
  );
};
