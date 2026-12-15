import React from 'react';
import { CheckCircle2, XCircle } from 'lucide-react';
import { CodeBlock } from '../common/CodeBlock';
import { Badge, GlassPanel } from '../ui';
import type { TestExecutionSummary } from '../../types/task';

interface TestResultsViewProps {
  testResults: TestExecutionSummary[];
}

export const TestResultsView: React.FC<TestResultsViewProps> = ({ testResults }) => {
  if (!testResults || testResults.length === 0) {
    return (
      <GlassPanel className="p-8 text-center space-y-1.5">
        <h4 className="text-[15px] font-semibold text-ink">No test runs recorded</h4>
        <p className="text-[14px] text-muted max-w-sm mx-auto leading-relaxed">
          Test discovery and sandbox verification output will appear here once tests run.
        </p>
      </GlassPanel>
    );
  }

  return (
    <GlassPanel className="p-5 sm:p-6">
      <div className="mb-5 pb-4 border-b border-hairline flex items-center gap-2.5 flex-wrap">
        <h3 className="text-[15px] font-semibold text-ink tracking-tight">
          Tests
        </h3>
        <Badge variant="neutral" size="sm" mono>
          {testResults.length} {testResults.length === 1 ? 'run' : 'runs'}
        </Badge>
      </div>

      <div className="space-y-4">
        {testResults.map((run, idx) => {
          const isSuccess = run.passed;

          return (
            <div
              key={idx}
              className={`rounded-2xl border p-4 md:p-5 ${
                isSuccess
                  ? 'border-success/35 bg-success/[0.05]'
                  : 'border-error/40 bg-error/[0.06]'
              }`}
            >
              <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 pb-3.5 border-b border-hairline">
                <div className="flex items-center gap-2.5 min-w-0">
                  {isSuccess ? (
                    <CheckCircle2 className="w-4 h-4 text-success shrink-0" />
                  ) : (
                    <XCircle className="w-4 h-4 text-error shrink-0" />
                  )}
                  <span className="font-mono text-[14px] font-semibold text-ink truncate">
                    {run.command || 'Test runner'}
                  </span>
                  <Badge variant={isSuccess ? 'success' : 'error'} size="sm" mono>
                    {isSuccess ? 'PASSED' : 'FAILED'}
                  </Badge>
                </div>

                <div className="flex items-center gap-2.5 text-[13px] font-mono text-muted flex-wrap">
                  <span className="bg-surface-code px-2.5 py-1 rounded border border-hairline">
                    Total: <strong className="text-ink">{run.total_tests}</strong>
                  </span>
                  <span className="bg-surface-code px-2.5 py-1 rounded border border-hairline">
                    Failures:{' '}
                    <strong className={run.failures > 0 ? 'text-error' : 'text-ink'}>
                      {run.failures}
                    </strong>
                  </span>
                  <span className="bg-surface-code px-2.5 py-1 rounded border border-hairline">
                    Errors:{' '}
                    <strong className={run.errors > 0 ? 'text-error' : 'text-ink'}>
                      {run.errors}
                    </strong>
                  </span>
                  {run.duration_seconds > 0 && (
                    <span>{run.duration_seconds.toFixed(2)}s</span>
                  )}
                </div>
              </div>

              {run.stdout && (
                <div className="mt-4">
                  <div className="text-[13px] font-mono font-medium text-muted uppercase tracking-wider mb-1.5">
                    Standard Output
                  </div>
                  <CodeBlock
                    code={run.stdout}
                    language="text"
                    maxHeight="max-h-60"
                    title="stdout"
                  />
                </div>
              )}

              {run.stderr && (
                <div className="mt-4">
                  <div className="text-[13px] font-mono font-medium text-error uppercase tracking-wider mb-1.5">
                    Error Output
                  </div>
                  <CodeBlock
                    code={run.stderr}
                    language="text"
                    maxHeight="max-h-48"
                    title="stderr"
                  />
                </div>
              )}
            </div>
          );
        })}
      </div>
    </GlassPanel>
  );
};
