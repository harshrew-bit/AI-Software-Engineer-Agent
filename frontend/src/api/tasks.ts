/**
 * Task API Service Functions
 */

import { request, API_BASE_URL, getAccessToken } from './client';
import type {
  CreateTaskRequest,
  TaskResponse,
  TaskDetailResponse,
  TaskDiffResponse,
  ApprovalDecisionRequest,
  TaskEvent,
} from '../types/task';

export async function createTask(payload: CreateTaskRequest): Promise<TaskResponse> {
  return request<TaskResponse>('/api/v1/tasks', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

export async function listTasks(limit: number = 50, offset: number = 0): Promise<TaskResponse[]> {
  return request<TaskResponse[]>(`/api/v1/tasks?limit=${limit}&offset=${offset}`, {
    method: 'GET',
  });
}

export async function getTask(taskId: string): Promise<TaskResponse> {
  return request<TaskResponse>(`/api/v1/tasks/${taskId}`, {
    method: 'GET',
  });
}

export async function getTaskDetail(taskId: string): Promise<TaskDetailResponse> {
  return request<TaskDetailResponse>(`/api/v1/tasks/${taskId}/detail`, {
    method: 'GET',
  });
}

export async function getTaskDiff(taskId: string): Promise<TaskDiffResponse> {
  return request<TaskDiffResponse>(`/api/v1/tasks/${taskId}/diff`, {
    method: 'GET',
  });
}

export async function approveTaskAction(
  taskId: string,
  approvalId: string,
  decision: ApprovalDecisionRequest
): Promise<{ task_id: string; approval_id: string; status: string }> {
  return request<{ task_id: string; approval_id: string; status: string }>(
    `/api/v1/tasks/${taskId}/approve?approval_id=${encodeURIComponent(approvalId)}`,
    {
      method: 'POST',
      body: JSON.stringify(decision),
    }
  );
}

export async function cancelTask(taskId: string): Promise<{ task_id: string; cancelled: boolean }> {
  return request<{ task_id: string; cancelled: boolean }>(`/api/v1/tasks/${taskId}/cancel`, {
    method: 'POST',
  });
}

/**
 * Connect to SSE stream for live task updates via fetch() with Bearer Authorization header.
 * Never places JWTs in URLs or query parameters.
 * Returns cleanup function to abort the stream.
 */
export function subscribeToTaskEvents(
  taskId: string,
  onEvent: (event: TaskEvent) => void,
  onError?: (err: unknown) => void
): () => void {
  const url = `${API_BASE_URL}/api/v1/tasks/${encodeURIComponent(taskId)}/events`;
  const controller = new AbortController();

  const dispatchFrame = (rawFrame: string) => {
    const dataLines: string[] = [];
    for (const line of rawFrame.split(/\r?\n/)) {
      if (line.startsWith('data:')) {
        dataLines.push(line.slice(5).trimStart());
      }
    }
    if (dataLines.length === 0) return;
    try {
      const parsed: TaskEvent = JSON.parse(dataLines.join('\n'));
      onEvent(parsed);
    } catch (err) {
      console.error('Error parsing SSE event:', err);
    }
  };

  (async () => {
    try {
      const token = getAccessToken();
      const headers: Record<string, string> = {
        Accept: 'text/event-stream',
        ...(token ? { Authorization: `Bearer ${token}` } : {}),
      };
      const response = await fetch(url, {
        method: 'GET',
        headers,
        signal: controller.signal,
      });

      if (!response.ok || !response.body) {
        if (onError) {
          onError(new Error(`SSE stream failed with status ${response.status}`));
        }
        return;
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder('utf-8');
      let buffer = '';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const frames = buffer.split(/\r?\n\r?\n/);
        buffer = frames.pop() ?? '';
        for (const frame of frames) {
          if (frame.trim()) {
            dispatchFrame(frame);
          }
        }
      }
      if (buffer.trim()) {
        dispatchFrame(buffer);
      }
    } catch (err) {
      if ((err as { name?: string })?.name === 'AbortError') {
        return;
      }
      if (onError) {
        onError(err);
      }
    }
  })();

  return () => {
    controller.abort();
  };
}
