import React, { useMemo, useState } from 'react';
import { CheckCircle2, ChevronDown, ChevronRight, XCircle } from 'lucide-react';
import { Badge, Button, GlassPanel } from '../ui';
import { cn } from '../ui/utils';
import { CodeBlock } from '../common/CodeBlock';
import type { ToolExecutionRecord, TaskEvent } from '../../types/task';
import type { StreamStatus } from '../../hooks/useTaskDetail';

interface ActivityFeedProps {
  toolHistory: ToolExecutionRecord[];
  events: TaskEvent[];
  streamStatus?: StreamStatus;
}

type MergedActivityItem =
  | {
      kind: 'tool';
      id: string;
      timestamp: string;
      timestampMs: number;
      seq: number;
      tool: ToolExecutionRecord;
    }
  | {
      kind: 'event';
      id: string;
      timestamp: string;
      timestampMs: number;
      seq: number;
      event: TaskEvent;
    };

function parseTimestampMs(ts: string | undefined): number {
  if (!ts) return 0;
  const ms = Date.parse(ts);
  return Number.isNaN(ms) ? 0 : ms;
}

function summarizeToolArgs(args: Record<string, any> | undefined): string | null {
  if (!args) return null;
  if (typeof args.path === 'string') return args.path;
  if (typeof args.file_path === 'string') return args.file_path;
  if (typeof args.command === 'string') return args.command;
  if (Array.isArray(args.argv)) return args.argv.join(' ');
  if (typeof args.query === 'string') return args.query;
  const keys = Object.keys(args);
  if (keys.length === 0) return null;
  const firstVal = args[keys[0]];
  if (typeof firstVal === 'string' && firstVal.length > 0) {
    return `${keys[0]}: ${firstVal}`;
  }
  return `${keys.length} ${keys.length === 1 ? 'arg' : 'args'}`;
}

export const ActivityFeed: React.FC<ActivityFeedProps> = ({
  toolHistory,
  events,
  streamStatus = 'disconnected',
}) => {
  const [expanded, setExpanded] = useState<Record<string, boolean>>({});
  const [filter, setFilter] = useState<'all' | 'tools' | 'events'>('all');

  const mergedItems = useMemo<MergedActivityItem[]>(() => {
    const items: MergedActivityItem[] = [];

    toolHistory.forEach((tool, idx) => {
      items.push({
        kind: 'tool',
        id: `tool:${tool.call_id || idx}`,
        timestamp: tool.timestamp,
        timestampMs: parseTimestampMs(tool.timestamp),
        seq: idx,
        tool,
      });
    });

    events.forEach((event, idx) => {
      items.push({
        kind: 'event',
        id: `event:${idx}:${event.event_type}:${event.timestamp}`,
        timestamp: event.timestamp,
        timestampMs: parseTimestampMs(event.timestamp),
        seq: toolHistory.length + idx,
        event,
      });
    });

    items.sort((a, b) => {
      if (a.timestampMs !== b.timestampMs) {
        return a.timestampMs - b.timestampMs;
      }
      return a.seq - b.seq;
    });

    return items;
  }, [toolHistory, events]);

  const filteredItems = useMemo(() => {
    if (filter === 'tools') return mergedItems.filter((item) => item.kind === 'tool');
    if (filter === 'events') return mergedItems.filter((item) => item.kind === 'event');
    return mergedItems;
  }, [mergedItems, filter]);

  const toggleItem = (id: string) => {
    setExpanded((prev) => ({
      ...prev,
      [id]: !prev[id],
    }));
  };

  const expandAll = () => {
    const next: Record<string, boolean> = {};
    filteredItems.forEach((item) => {
      next[item.id] = true;
    });
    setExpanded(next);
  };

  const collapseAll = () => {
    setExpanded({});
  };

  return (
    <GlassPanel className="p-5 sm:p-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-4 mb-5 border-b border-hairline">
        <div className="flex items-center gap-3 flex-wrap">
          <h3 className="text-[15px] font-semibold text-ink tracking-tight">Activity</h3>
          <span className="text-[13px] font-mono text-muted">
            {toolHistory.length} tools · {events.length} events
          </span>
          {streamStatus === 'reconnecting' && (
            <span className="text-[13px] font-mono text-muted">
              Reconnecting...
            </span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex items-center p-1 rounded-lg bg-white/[0.04] border border-hairline text-[13px] font-mono">
            {(['all', 'tools', 'events'] as const).map((option) => (
              <button
                key={option}
                type="button"
                onClick={() => setFilter(option)}
                className={cn(
                  'px-2.5 py-1 rounded-md transition-colors capitalize focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent',
                  filter === option
                    ? 'bg-white/[0.12] text-ink'
                    : 'text-muted hover:text-ink'
                )}
              >
                {option}
              </button>
            ))}
          </div>

          {filteredItems.length > 0 && (
            <div className="flex items-center gap-1.5">
              <Button variant="ghost" size="sm" onClick={expandAll} className="font-mono">
                Expand all
              </Button>
              <Button variant="ghost" size="sm" onClick={collapseAll} className="font-mono">
                Collapse all
              </Button>
            </div>
          )}
        </div>
      </div>

      {filteredItems.length === 0 ? (
        <div className="py-10 text-center space-y-2">
          <p className="text-[15px] font-medium text-ink">No activity recorded yet</p>
          <p className="text-[14px] text-muted max-w-sm mx-auto leading-relaxed">
            Tool invocations and live execution events will appear here in chronological order as the run progresses.
          </p>
        </div>
      ) : (
        <div className="space-y-2.5">
          {filteredItems.map((item) => {
            const isOpen = !!expanded[item.id];
            const formattedTime = item.timestamp
              ? new Date(item.timestamp).toLocaleTimeString()
              : '';

            if (item.kind === 'tool') {
              const { tool } = item;
              const hasError =
                !!tool.error ||
                (tool.exit_code !== null && tool.exit_code !== undefined && tool.exit_code !== 0);
              const argPreview = summarizeToolArgs(tool.input_args);

              return (
                <div
                  key={item.id}
                  className={cn(
                    'rounded-xl border transition-colors duration-200 overflow-hidden',
                    hasError
                      ? 'bg-error/[0.05] border-error/30'
                      : 'bg-surface-code border-hairline hover:border-hairline-strong'
                  )}
                >
                  <button
                    type="button"
                    onClick={() => toggleItem(item.id)}
                    aria-expanded={isOpen}
                    className="w-full px-4 py-3 flex items-center justify-between gap-3 text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-accent"
                  >
                    <div className="flex items-center gap-3 min-w-0 flex-1">
                      {hasError ? (
                        <XCircle className="w-4 h-4 text-error shrink-0" />
                      ) : (
                        <CheckCircle2 className="w-4 h-4 text-success shrink-0" />
                      )}

                      <div className="min-w-0 flex-1">
                        <div className="flex items-center gap-2 flex-wrap">
                          <span className="font-mono text-[14px] font-medium text-ink">
                            {tool.tool_name}
                          </span>
                          {tool.requires_approval && (
                            <Badge
                              variant={tool.approval_status === 'rejected' ? 'error' : 'accent'}
                              size="sm"
                              mono
                            >
                              {tool.approval_status}
                            </Badge>
                          )}
                          {hasError && (
                            <span className="text-[13px] font-mono text-error">
                              {tool.exit_code !== null && tool.exit_code !== undefined
                                ? `exit ${tool.exit_code}`
                                : 'error'}
                            </span>
                          )}
                        </div>
                        {argPreview && (
                          <p className="text-[13px] font-mono text-muted truncate mt-0.5">
                            {argPreview}
                          </p>
                        )}
                      </div>
                    </div>

                    <div className="flex items-center gap-3 shrink-0 text-[13px] font-mono text-muted">
                      <span className="hidden sm:inline">
                        {Math.round(tool.execution_time_ms)}ms
                      </span>
                      {formattedTime && <span className="hidden md:inline">{formattedTime}</span>}
                      {isOpen ? (
                        <ChevronDown className="w-4 h-4" />
                      ) : (
                        <ChevronRight className="w-4 h-4" />
                      )}
                    </div>
                  </button>

                  {isOpen && (
                    <div className="px-4 pb-4 pt-3 border-t border-hairline space-y-3 bg-[#090B0F]">
                      <div className="flex flex-wrap items-center gap-4 text-[13px] font-mono text-muted">
                        <span>call_id: {tool.call_id}</span>
                        <span>duration: {Math.round(tool.execution_time_ms)}ms</span>
                        {tool.exit_code !== null && tool.exit_code !== undefined && (
                          <span>exit_code: {tool.exit_code}</span>
                        )}
                      </div>

                      {tool.input_args && Object.keys(tool.input_args).length > 0 && (
                        <div>
                          <span className="text-[13px] font-mono text-muted uppercase tracking-wider block mb-1.5">
                            Arguments
                          </span>
                          <CodeBlock
                            code={tool.input_args}
                            language="json"
                            maxHeight="max-h-48"
                          />
                        </div>
                      )}

                      {tool.output && (
                        <div>
                          <span className="text-[13px] font-mono text-muted uppercase tracking-wider block mb-1.5">
                            Output
                          </span>
                          <CodeBlock
                            code={tool.output}
                            language="text"
                            maxHeight="max-h-60"
                          />
                        </div>
                      )}

                      {tool.error && (
                        <div>
                          <span className="text-[13px] font-mono text-error uppercase tracking-wider block mb-1.5">
                            Error
                          </span>
                          <div className="glass-surface-code p-3.5 text-[13px] font-mono text-error border border-error/30 whitespace-pre-wrap select-text max-h-56 overflow-y-auto">
                            {tool.error}
                          </div>
                        </div>
                      )}
                    </div>
                  )}
                </div>
              );
            }

            const { event } = item;
            const hasEventData = event.data && Object.keys(event.data).length > 0;
            const isEventError = event.event_type === 'task_failed';
            const isEventApproval =
              event.event_type === 'approval_required' ||
              event.event_type === 'approval_resolved';

            return (
              <div
                key={item.id}
                className={cn(
                  'rounded-xl border transition-colors duration-200 overflow-hidden',
                  isEventError
                    ? 'bg-error/[0.05] border-error/30'
                    : isEventApproval
                    ? 'bg-accent/[0.05] border-accent/30'
                    : 'bg-surface-code border-hairline hover:border-hairline-strong'
                )}
              >
                <button
                  type="button"
                  onClick={() => toggleItem(item.id)}
                  aria-expanded={isOpen}
                  className="w-full px-4 py-3 flex items-center justify-between gap-3 text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-accent"
                >
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2 flex-wrap">
                      <span
                        className={cn(
                          'text-[13px] font-mono px-2 py-0.5 rounded border',
                          isEventError
                            ? 'bg-error/15 text-error border-error/35'
                            : isEventApproval
                            ? 'bg-accent/15 text-accent border-accent/35'
                            : 'bg-white/[0.07] text-ink border-hairline'
                        )}
                      >
                        {event.event_type}
                      </span>
                      <span className="text-[13px] font-mono text-muted">
                        {event.phase}
                      </span>
                    </div>
                    <p className="text-[15px] text-ink truncate mt-1">{event.message}</p>
                  </div>

                  <div className="flex items-center gap-2.5 shrink-0 text-[13px] font-mono text-muted">
                    {formattedTime && <span className="hidden sm:inline">{formattedTime}</span>}
                    {isOpen ? (
                      <ChevronDown className="w-4 h-4" />
                    ) : (
                      <ChevronRight className="w-4 h-4" />
                    )}
                  </div>
                </button>

                {isOpen && (
                  <div className="px-4 pb-3.5 pt-2.5 border-t border-hairline space-y-2.5 bg-[#090B0F]">
                    <div className="text-[15px] text-ink leading-relaxed">{event.message}</div>
                    {hasEventData ? (
                      <CodeBlock
                        code={event.data}
                        language="json"
                        maxHeight="max-h-48"
                      />
                    ) : (
                      <div className="text-[13px] font-mono text-muted">
                        phase: {event.phase} · timestamp: {event.timestamp}
                      </div>
                    )}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}
    </GlassPanel>
  );
};
