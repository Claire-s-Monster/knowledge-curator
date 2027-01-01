"""Task queue management for Knowledge Curator.

Provides a high-level interface for task queue operations with:
- Priority-based task scheduling
- Retry handling with exponential backoff
- Dead letter queue for failed tasks
- Queue statistics and monitoring
"""

import asyncio
import contextlib
import time
import uuid
from collections.abc import Callable, Coroutine
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from loguru import logger

from knowledge_curator.config import Settings
from knowledge_curator.core.models import (
    QueuedTask,
    TaskPriority,
    TaskStatus,
    TaskType,
)
from knowledge_curator.database.repository import Claim, Repository
from knowledge_curator.logging import clear_task_context, set_task_context

# Type alias for task handlers
TaskHandler = Callable[[QueuedTask], Coroutine[Any, Any, None]]

DEFAULT_LEASE_TTL = 60.0
DEFAULT_RECOVERY_BACKOFF = 1.0
MAX_RECOVERY_BACKOFF = 30.0


class WorkerState(StrEnum):
    """Lifecycle of the queue worker."""

    STOPPED = "stopped"
    WAITING_FOR_LEASE = "waiting_for_lease"
    RECOVERING = "recovering"
    RUNNING = "running"


class TaskQueue:
    """High-level task queue manager.

    Wraps the repository with business logic for:
    - Task creation and enqueueing
    - Task processing with handlers
    - Retry and failure handling
    - Statistics and monitoring
    - Graceful shutdown with task completion
    """

    def __init__(
        self,
        repository: Repository,
        settings: Settings,
        *,
        lease_ttl: float = DEFAULT_LEASE_TTL,
        recovery_backoff: float = DEFAULT_RECOVERY_BACKOFF,
    ) -> None:
        """Initialize task queue.

        Args:
            repository: Database repository instance.
            settings: Application settings.
            lease_ttl: Seconds the worker lease lives without a heartbeat.
            recovery_backoff: First delay before retrying failed recovery.
        """
        self.repo = repository
        self.settings = settings
        self.worker_id = uuid.uuid4().hex
        self.lease_ttl = lease_ttl
        self.recovery_backoff = recovery_backoff
        self._handlers: dict[TaskType, TaskHandler] = {}
        self._running = False
        self._state = WorkerState.STOPPED
        self._current_task: QueuedTask | None = None
        self._task_completed_event = asyncio.Event()
        self._task_completed_event.set()  # Initially no task running

    def register_handler(self, task_type: TaskType, handler: TaskHandler) -> None:
        """Register a handler for a task type.

        Args:
            task_type: Type of task to handle.
            handler: Async function to process tasks of this type.
        """
        self._handlers[task_type] = handler
        logger.debug(f"Registered handler for {task_type.value}")

    async def enqueue(
        self,
        task_type: TaskType,
        payload: dict[str, Any],
        priority: TaskPriority = TaskPriority.NORMAL,
        task_id: str | None = None,
    ) -> str:
        """Create and enqueue a new task.

        Args:
            task_type: Type of task.
            payload: Task-specific data.
            priority: Task priority level.
            task_id: Explicit task ID (generated when omitted).

        Returns:
            Task ID.
        """
        task_id = task_id or str(uuid.uuid4())

        task = QueuedTask(
            id=task_id,
            task_type=task_type,
            priority=priority,
            payload=payload,
            status=TaskStatus.PENDING,
            created_at=datetime.now(UTC),
        )

        await self.repo.enqueue_task(task)
        logger.info(
            f"Enqueued task {task_id[:8]}... type={task_type.value} priority={priority.name}"
        )

        return task_id

    async def enqueue_if_unclaimed(
        self,
        task_type: TaskType,
        dedupe_key: str,
        payload: dict[str, Any],
        priority: TaskPriority = TaskPriority.HIGH,
    ) -> tuple[str, Claim | None]:
        """Atomically claim a dedupe key and enqueue the task.

        Args:
            task_type: Type of task.
            dedupe_key: Key identifying the job (enqueued at most once).
            payload: Task payload (its entry_id becomes the claim's entry).
            priority: Task priority level.

        Returns:
            (task_id, claim). claim is None when the task was enqueued; for
            a duplicate it is the existing claim, task_id is the task holding
            it and nothing is written.
        """
        task = QueuedTask(
            id=str(uuid.uuid4()),
            task_type=task_type,
            priority=priority,
            payload=payload,
            status=TaskStatus.PENDING,
            created_at=datetime.now(UTC),
        )
        existing = await self.repo.enqueue_if_unclaimed(dedupe_key, task)
        if existing is not None:
            return existing.task_id, existing
        logger.info(
            f"Enqueued task {task.id[:8]}... type={task.task_type.value} "
            f"priority={priority.name}"
        )
        return task.id, None

    async def acquire_lease(self) -> bool:
        """Try to take the single-worker lease for this database."""
        return await self.repo.acquire_worker_lease(self.worker_id, self.lease_ttl)

    async def recover_abandoned_tasks(self) -> int:
        """Return tasks stranded in 'processing' to the retry path.

        Requires the worker lease, so only tasks of an expired owner are
        reclaimed. Each counts as a failed attempt (a task that keeps
        crashing the daemon ends in the DLQ); dedupe claims are untouched.

        Returns:
            Number of tasks recovered.

        Raises:
            LeaseLostError: This worker does not hold the lease.
        """
        recovered = await self.repo.recover_abandoned_tasks(
            self.worker_id, self.settings.retry.max_attempts
        )
        if recovered:
            logger.warning(f"Recovered {recovered} abandoned task(s)")
        return recovered

    async def process_next(self) -> bool:
        """Process the next task in the queue.

        Returns:
            True if a task was processed, False if queue was empty.
        """
        task = await self.repo.get_next_task()

        if task is None:
            return False

        # Signal that a task is being processed
        self._task_completed_event.clear()
        self._current_task = task

        # Set task context for structured logging
        set_task_context(task_id=task.id, task_type=task.task_type.value)

        handler = self._handlers.get(task.task_type)
        if handler is None:
            logger.error(f"No handler for task type: {task.task_type.value}")
            await self._handle_failure(task, f"No handler for {task.task_type.value}")
            self._current_task = None
            clear_task_context()
            self._task_completed_event.set()
            return True

        # Mark as processing
        await self.repo.update_task_status(task.id, TaskStatus.PROCESSING)
        logger.info(f"Processing task {task.id[:8]}... type={task.task_type.value}")

        try:
            await handler(task)
            await self.repo.update_task_status(task.id, TaskStatus.COMPLETED)
            logger.info(f"Completed task {task.id[:8]}...")

        except Exception as e:
            logger.exception(f"Task {task.id[:8]}... failed: {e}")
            await self._handle_failure(task, str(e))

        self._current_task = None
        clear_task_context()
        self._task_completed_event.set()
        return True

    async def _handle_failure(self, task: QueuedTask, error: str) -> None:
        """Handle a failed task with retry or DLQ.

        Args:
            task: Failed task.
            error: Error message.
        """
        new_retry_count, dead = await self.repo.fail_task(
            task, error, self.settings.retry.max_attempts
        )

        if dead:
            logger.warning(f"Task {task.id[:8]}... exceeded retries, moved to DLQ")
        else:
            # Calculate backoff delay
            delay = self.settings.retry.backoff_base_seconds * (
                self.settings.retry.backoff_multiplier ** (new_retry_count - 1)
            )
            logger.info(
                f"Task {task.id[:8]}... retry {new_retry_count}/{self.settings.retry.max_attempts} "
                f"in {delay}s"
            )
            # Task is already set back to pending by fail_task

    async def run(self, poll_interval: float = 1.0) -> None:
        """Run the queue processor loop.

        Waits for the single-worker lease, keeps it alive with a heartbeat,
        recovers abandoned tasks (retrying with backoff) and then processes
        tasks. Losing the lease cancels this worker so it never runs
        alongside the new owner.

        Args:
            poll_interval: Seconds to wait when queue is empty.
        """
        self._running = True
        worker = asyncio.current_task()
        try:
            if not await self._wait_for_lease():
                return
            heartbeat = asyncio.create_task(self._heartbeat(worker))
            try:
                if await self._recover_with_retry():
                    self._state = WorkerState.RUNNING
                    await self._process_loop(poll_interval)
            finally:
                heartbeat.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await heartbeat
                await self._release_lease()
        finally:
            self._state = WorkerState.STOPPED
            logger.info("Task queue processor stopped")

    async def _wait_for_lease(self) -> bool:
        """Block until this worker holds the lease (False if stopped)."""
        self._state = WorkerState.WAITING_FOR_LEASE
        while self._running:
            try:
                if await self.acquire_lease():
                    logger.info(f"Worker {self.worker_id[:8]} holds the queue lease")
                    return True
                logger.warning(
                    "Another worker holds the queue lease for this database; waiting"
                )
            except Exception as e:
                logger.warning(f"Acquiring the queue lease failed: {e}")
            await asyncio.sleep(self.lease_ttl / 3)
        return False

    async def _recover_with_retry(self) -> bool:
        """Recover abandoned tasks, retrying failures with backoff."""
        self._state = WorkerState.RECOVERING
        delay = self.recovery_backoff
        while self._running:
            try:
                recovered = await self.recover_abandoned_tasks()
            except Exception as e:
                logger.warning(f"Task recovery failed ({e}); retrying in {delay}s")
                await asyncio.sleep(delay)
                delay = min(delay * 2, MAX_RECOVERY_BACKOFF)
                continue
            logger.info(f"Task queue processor started (recovered {recovered} tasks)")
            return True
        return False

    async def _heartbeat(self, worker: asyncio.Task[Any] | None) -> None:
        """Renew the lease; cancel the worker once it can no longer be held."""
        renewed_at = time.monotonic()
        while True:
            await asyncio.sleep(self.lease_ttl / 3)
            try:
                held = await self.repo.renew_worker_lease(
                    self.worker_id, self.lease_ttl
                )
            except Exception as e:
                logger.warning(f"Lease renewal failed: {e}")
                held = time.monotonic() - renewed_at < self.lease_ttl
            else:
                renewed_at = time.monotonic() if held else renewed_at
            if not held:
                logger.error("Queue lease lost; stopping this worker")
                self._running = False
                if worker is not None:
                    worker.cancel()
                return

    async def _release_lease(self) -> None:
        try:
            await self.repo.release_worker_lease(self.worker_id)
        except Exception as e:
            logger.warning(f"Releasing the queue lease failed: {e}")

    async def _process_loop(self, poll_interval: float) -> None:
        while self._running:
            try:
                processed = await self.process_next()
                if not processed:
                    # Queue is empty, wait before checking again
                    await asyncio.sleep(poll_interval)
            except Exception as e:
                logger.exception(f"Queue processor error: {e}")
                await asyncio.sleep(poll_interval)

    def stop(self) -> None:
        """Signal the queue processor to stop."""
        self._running = False
        logger.info("Task queue processor stopping...")

    @property
    def worker_state(self) -> str:
        """Lifecycle state of the worker (see WorkerState)."""
        return self._state.value

    @property
    def is_ready(self) -> bool:
        """True once the worker holds the lease, has recovered and runs."""
        return self._state == WorkerState.RUNNING

    @property
    def is_processing(self) -> bool:
        """Check if a task is currently being processed.

        Returns:
            True if a task is in progress.
        """
        return self._current_task is not None

    @property
    def current_task_id(self) -> str | None:
        """Get the ID of the currently processing task.

        Returns:
            Task ID or None if no task is processing.
        """
        return self._current_task.id if self._current_task else None

    async def wait_for_current_task(self, timeout: float | None = None) -> bool:
        """Wait for the current task to complete.

        Args:
            timeout: Maximum seconds to wait, None for infinite.

        Returns:
            True if task completed, False if timeout occurred.
        """
        if not self.is_processing:
            return True

        task_id = self._current_task.id if self._current_task else "unknown"
        logger.info(f"Waiting for current task {task_id[:8]}... to complete")

        try:
            await asyncio.wait_for(
                self._task_completed_event.wait(),
                timeout=timeout,
            )
            logger.info(f"Task {task_id[:8]}... completed")
            return True
        except TimeoutError:
            logger.warning(
                f"Timeout waiting for task {task_id[:8]}... after {timeout}s"
            )
            return False

    async def get_stats(self) -> dict[str, Any]:
        """Get queue statistics.

        Returns:
            Dictionary with queue stats.
        """
        queue_stats = await self.repo.get_queue_stats()
        dlq_count = await self.repo.get_dlq_count()

        return {
            "queue": queue_stats,
            "dead_letter_queue": dlq_count,
            "handlers_registered": list(self._handlers.keys()),
            "running": self._running,
            "worker_state": self._state.value,
            "current_task": self._current_task.id if self._current_task else None,
        }

    async def get_pending_count(self) -> int:
        """Get count of pending tasks.

        Returns:
            Number of pending tasks.
        """
        return await self.repo.get_pending_count()
