"""Asynchronous Event Bus for real-time task event streaming."""

import asyncio
import logging
from typing import AsyncGenerator, Dict, Optional, Set
from app.models.task import TaskEvent

logger = logging.getLogger(__name__)


DEFAULT_MAX_SUBSCRIBERS_PER_TASK = 16
DEFAULT_MAX_TOTAL_SUBSCRIBERS = 256
DEFAULT_MAX_QUEUE_SIZE = 256


class EventBusCapacityError(RuntimeError):
    """Raised when EventBus subscriber limits are exceeded."""


class EventBus:
    """Pub/Sub Event Bus for broadcasting task events to bounded SSE subscribers."""

    def __init__(
        self,
        *,
        max_subscribers_per_task: int = DEFAULT_MAX_SUBSCRIBERS_PER_TASK,
        max_total_subscribers: int = DEFAULT_MAX_TOTAL_SUBSCRIBERS,
        max_queue_size: int = DEFAULT_MAX_QUEUE_SIZE,
    ) -> None:
        self._subscribers: Dict[str, Set[asyncio.Queue]] = {}
        self._max_subscribers_per_task = max_subscribers_per_task
        self._max_total_subscribers = max_total_subscribers
        self._max_queue_size = max_queue_size

    def subscriber_count(self, task_id: Optional[str] = None) -> int:
        """Return active subscriber count globally or for a specific task."""
        if task_id is not None:
            return len(self._subscribers.get(task_id, ()))
        return sum(len(qset) for qset in self._subscribers.values())

    def subscribe(self, task_id: str) -> asyncio.Queue:
        """Subscribe to events for a specific task, enforcing per-task and global limits."""
        if self.subscriber_count() >= self._max_total_subscribers:
            raise EventBusCapacityError("Global SSE subscriber limit reached")
        if self.subscriber_count(task_id) >= self._max_subscribers_per_task:
            raise EventBusCapacityError(f"Subscriber limit reached for task '{task_id}'")
        if task_id not in self._subscribers:
            self._subscribers[task_id] = set()
        queue: asyncio.Queue = asyncio.Queue(maxsize=self._max_queue_size)
        self._subscribers[task_id].add(queue)
        logger.debug(f"Subscriber added for task {task_id}. Total: {len(self._subscribers[task_id])}")
        return queue

    def unsubscribe(self, task_id: str, queue: asyncio.Queue) -> None:
        """Unsubscribe from a task event stream."""
        if task_id in self._subscribers:
            self._subscribers[task_id].discard(queue)
            if not self._subscribers[task_id]:
                del self._subscribers[task_id]
        logger.debug(f"Subscriber removed for task {task_id}")

    async def publish(self, task_id: str, event: TaskEvent) -> None:
        """Broadcast an event to active task subscribers without blocking on slow consumers."""
        if task_id in self._subscribers:
            for queue in list(self._subscribers[task_id]):
                if queue.full():
                    try:
                        queue.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                try:
                    queue.put_nowait(event)
                except asyncio.QueueFull:
                    logger.warning(f"Dropping SSE event for slow subscriber on task {task_id}")

    async def stream_from_queue(
        self, task_id: str, queue: asyncio.Queue
    ) -> AsyncGenerator[str, None]:
        """Async generator yielding SSE formatted strings from an already-registered queue."""
        try:
            while True:
                event: TaskEvent = await queue.get()
                yield f"event: {event.event_type}\ndata: {event.model_dump_json()}\n\n"
        finally:
            self.unsubscribe(task_id, queue)

    async def event_generator(self, task_id: str) -> AsyncGenerator[str, None]:
        """Async generator yielding SSE formatted strings for FastAPI streaming."""
        queue = self.subscribe(task_id)
        async for chunk in self.stream_from_queue(task_id, queue):
            yield chunk


# Global Singleton Event Bus
global_event_bus = EventBus()
