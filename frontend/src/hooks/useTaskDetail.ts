/**
 * Hook to manage real-time task detail with SSE and polling fallback
 */

import { useState, useEffect, useCallback, useRef } from 'react';
import { IS_DEMO_ONLY } from '../api/client';
import {
  getTaskDetail,
  getTaskDiff,
  subscribeToTaskEvents,
  approveTaskAction,
  cancelTask,
} from '../api/tasks';
import type { TaskDetailResponse, TaskEvent } from '../types/task';

export type StreamStatus =
  | 'disconnected'
  | 'connecting'
  | 'connected'
  | 'reconnecting';

const MILESTONE_REFRESH_EVENTS = new Set([
  'workspace_init',
  'workflow_resumed',
  'repository_analysis',
  'planning_completed',
  'tool_execution',
  'approval_required',
  'approval_resolved',
  'testing_completed',
  'debugging',
  'debugging_completed',
  'review_completed',
  'commit_completed',
  'pull_request_completed',
  'task_completed',
  'task_failed',
]);

const DIFF_REFRESH_EVENTS = new Set([
  'tool_execution',
  'approval_resolved',
  'commit_completed',
  'pull_request_completed',
  'task_completed',
  'task_failed',
]);

export function useTaskDetail(taskId: string | null) {
  const [task, setTask] = useState<TaskDetailResponse | null>(null);
  const [diff, setDiff] = useState<string | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [diffLoading, setDiffLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [events, setEvents] = useState<TaskEvent[]>([]);
  const [actionLoading, setActionLoading] = useState<boolean>(false);
  const [streamStatus, setStreamStatus] = useState<StreamStatus>('disconnected');

  const isMountedRef = useRef<boolean>(true);
  const isTerminalRef = useRef<boolean>(false);
  const activeTaskIdRef = useRef<string | null>(taskId);

  activeTaskIdRef.current = taskId;

  // Determine if task is finished
  const isFinished = task
    ? ['completed', 'failed', 'cancelled'].includes(task.status)
    : false;

  isTerminalRef.current = isFinished;

  const fetchDetail = useCallback(async (silent: boolean = false) => {
    if (!taskId || IS_DEMO_ONLY) return;
    if (!silent) setLoading(true);

    try {
      const data = await getTaskDetail(taskId);
      if (isMountedRef.current && activeTaskIdRef.current === taskId) {
        setTask(data);
        setError(null);
      }
    } catch (err: any) {
      if (isMountedRef.current && activeTaskIdRef.current === taskId) {
        console.error('Failed to fetch task detail:', err);
        setError(err.message || 'Failed to load task details');
      }
    } finally {
      if (isMountedRef.current && activeTaskIdRef.current === taskId && !silent) {
        setLoading(false);
      }
    }
  }, [taskId]);

  const fetchDiff = useCallback(async () => {
    if (!taskId || IS_DEMO_ONLY) return;
    setDiffLoading(true);
    try {
      const data = await getTaskDiff(taskId);
      if (isMountedRef.current && activeTaskIdRef.current === taskId) {
        setDiff(data.diff);
      }
    } catch (err) {
      console.warn('Failed to fetch diff:', err);
    } finally {
      if (isMountedRef.current && activeTaskIdRef.current === taskId) {
        setDiffLoading(false);
      }
    }
  }, [taskId]);

  // Initial load & Polling fallback for active tasks
  useEffect(() => {
    setTask(null);
    setDiff(null);
    setError(null);
    setEvents([]);
    setStreamStatus('disconnected');

    if (!taskId || IS_DEMO_ONLY) {
      setLoading(false);
      return;
    }
    isMountedRef.current = true;

    fetchDetail(false);
    fetchDiff();

    // Polling interval (2.5s for active tasks, disabled once finished)
    const pollInterval = setInterval(() => {
      if (!isTerminalRef.current && isMountedRef.current) {
        fetchDetail(true);
        fetchDiff();
      }
    }, 2500);

    return () => {
      isMountedRef.current = false;
      clearInterval(pollInterval);
    };
  }, [taskId, fetchDetail, fetchDiff]);

  const hasTask = task !== null;

  // SSE Real-Time Stream Subscription with automatic reconnect
  useEffect(() => {
    if (!taskId || !hasTask || isFinished || IS_DEMO_ONLY) {
      setStreamStatus('disconnected');
      return;
    }

    let disposed = false;
    let unsubscribe: (() => void) | null = null;
    let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
    let attempt = 0;

    const connect = (isReconnect: boolean) => {
      if (disposed || isTerminalRef.current) return;
      let connectionSettled = false;
      setStreamStatus(isReconnect ? 'reconnecting' : 'connecting');

      const handleDisconnect = () => {
        if (connectionSettled || disposed || isTerminalRef.current) return;
        connectionSettled = true;
        setStreamStatus('reconnecting');
        const delayMs = Math.min(1000 * Math.pow(2, attempt), 10000);
        attempt += 1;
        reconnectTimer = setTimeout(() => {
          reconnectTimer = null;
          connect(true);
        }, delayMs);
      };

      unsubscribe = subscribeToTaskEvents(
        taskId,
        (event: TaskEvent) => {
          if (disposed || !isMountedRef.current || activeTaskIdRef.current !== taskId) {
            return;
          }
          setEvents((prev) => [...prev, event]);

          // Immediate lightweight state update from backend event types
          setTask((prev) => {
            if (!prev) return prev;
            const updated = { ...prev, current_phase: event.phase };
            if (event.event_type === 'task_completed') {
              updated.status = 'completed';
              updated.pending_approval = null;
            } else if (event.event_type === 'task_failed') {
              updated.status = 'failed';
              updated.pending_approval = null;
              if (typeof event.data?.error === 'string' && event.data.error) {
                updated.error_message = event.data.error;
              }
            } else if (event.event_type === 'approval_required') {
              updated.status = 'paused_for_approval';
            } else if (
              event.event_type === 'approval_resolved' ||
              event.event_type === 'workflow_resumed'
            ) {
              updated.pending_approval = null;
              if (updated.status === 'paused_for_approval') {
                updated.status = 'running';
              }
            }
            if (
              event.event_type === 'debugging' &&
              typeof event.data?.retry_count === 'number'
            ) {
              updated.retry_count = event.data.retry_count;
            }
            return updated;
          });

          if (MILESTONE_REFRESH_EVENTS.has(event.event_type)) {
            fetchDetail(true);
          }
          if (DIFF_REFRESH_EVENTS.has(event.event_type)) {
            fetchDiff();
          }
        },
        (err) => {
          console.debug('SSE connection closed or errored:', err);
          handleDisconnect();
        },
        {
          onOpen: () => {
            if (disposed) return;
            attempt = 0;
            setStreamStatus('connected');
          },
          onClose: () => {
            handleDisconnect();
          },
        }
      );
    };

    connect(false);

    return () => {
      disposed = true;
      if (reconnectTimer) {
        clearTimeout(reconnectTimer);
      }
      if (unsubscribe) {
        unsubscribe();
      }
      setStreamStatus('disconnected');
    };
  }, [taskId, hasTask, isFinished, fetchDetail, fetchDiff]);

  // Human Approval Action
  const submitApproval = async (approvalId: string, approved: boolean, feedback?: string) => {
    if (!taskId || IS_DEMO_ONLY) return;
    setActionLoading(true);
    try {
      await approveTaskAction(taskId, approvalId, { approved, feedback });
      await fetchDetail(true);
    } catch (err: any) {
      console.error('Failed to submit approval:', err);
      throw err;
    } finally {
      setActionLoading(false);
    }
  };

  // Cancel Task Action
  const submitCancel = async () => {
    if (!taskId || IS_DEMO_ONLY) return;
    setActionLoading(true);
    try {
      await cancelTask(taskId);
      await fetchDetail(true);
    } catch (err: any) {
      console.error('Failed to cancel task:', err);
      throw err;
    } finally {
      setActionLoading(false);
    }
  };

  return {
    task,
    diff,
    loading,
    diffLoading,
    error,
    events,
    actionLoading,
    isFinished,
    streamStatus,
    refresh: () => {
      fetchDetail(false);
      fetchDiff();
    },
    submitApproval,
    submitCancel,
  };
}
