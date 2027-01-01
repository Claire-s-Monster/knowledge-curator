"""Task queue management for Knowledge Curator.

Provides a high-level interface for task queue operations with:
- Priority-based task scheduling
- Retry handling with exponential backoff
- Dead letter queue for failed tasks
- Queue statistics and monitoring
"""

import asyncio
import socket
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
from knowledge_curator.core.process_lock import ProcessLock
from knowledge_curator.database.repository import (
    Claim,
    Fence,
    LeaseLostError,
    Repository,
)
from knowledge_curator.logging import clear_task_context, set_task_context

# Type alias for task handlers
TaskHandler = Callable[[QueuedTask], Coroutine[Any, Any, None]]

DEFAULT_LEASE_TTL = 60.0
DEFAULT_RECOVERY_BACKOFF = 1.0
MAX_RECOVERY_BACKOFF = 30.0
# Renewal is overdue once this many heartbeat intervals pass without one.
OVERDUE_INTERVALS = 2


class WorkerState(StrEnum):
    """Lifecycle of the queue worker."""

    STOPPED = "stopped"
    WAITING_FOR_LEASE = "waiting_for_lease"
    RECOVERING = "recovering"
    RUNNING = "running"
    RESTARTING = "restarting"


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
        self.host = socket.gethostname()
        self._process_lock = ProcessLock.for_database(repository.db_path)
        self._fence: Fence | None = None
        self._renewed_at = 0.0
        self._reached_running = False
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
        """Try to take the single-worker lease for this database.

        The process-held OS lock is the primary same-host guard: without it
        nothing else is tried. Holding it proves any lease recorded for this
        host belongs to a dead worker, so that lease is taken over without
        waiting for its expiry. The database lease (with its generation)
        then fences every worker write.
        """
        if not self._process_lock.acquire():
            return False
        generation = await self.repo.acquire_worker_lease(
            self.worker_id,
            self.lease_ttl,
            host=self.host,
            local_takeover=self._process_lock.enforced,
        )
        if generation is None:
            return False
        self._fence = Fence(self.worker_id, generation)
        self._renewed_at = time.monotonic()
        return True

    @property
    def fence(self) -> Fence | None:
        """The lease this worker holds (None when it holds none)."""
        return self._fence

    def _require_fence(self) -> Fence:
        if self._fence is None:
            raise LeaseLostError(f"worker {self.worker_id} holds no queue lease")
        return self._fence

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
            self._require_fence(), self.settings.retry.max_attempts
        )
        if recovered:
            logger.warning(f"Recovered {recovered} abandoned task(s)")
        return recovered

    async def process_next(self) -> bool:
        """Process the next task in the queue.

        The claim and every state write are fenced by this worker's lease
        generation (taken on demand if no lease is held yet), so a stale
        worker can neither claim tasks nor overwrite their state.

        Returns:
            True if a task was processed, False if queue was empty.

        Raises:
            LeaseLostError: This worker does not hold the current lease.
        """
        if self._fence is None and not await self.acquire_lease():
            raise LeaseLostError(f"worker {self.worker_id} cannot take the lease")
        fence = self._require_fence()
        task = await self.repo.claim_next_task(fence)

        if task is None:
            return False

        # Signal that a task is being processed
        self._task_completed_event.clear()
        self._current_task = task

        # Set task context for structured logging
        set_task_context(task_id=task.id, task_type=task.task_type.value)
        try:
            await self._run_handler(task, fence)
        finally:
            self._current_task = None
            clear_task_context()
            self._task_completed_event.set()
        return True

    async def _run_handler(self, task: QueuedTask, fence: Fence) -> None:
        handler = self._handlers.get(task.task_type)
        if handler is None:
            logger.error(f"No handler for task type: {task.task_type.value}")
            await self._handle_failure(
                task, f"No handler for {task.task_type.value}", fence
            )
            return

        logger.info(f"Processing task {task.id[:8]}... type={task.task_type.value}")
        try:
            await handler(task)
            await self.repo.complete_task(task.id, fence)
            logger.info(f"Finished task {task.id[:8]}...")
        except LeaseLostError:
            raise
        except Exception as e:
            logger.exception(f"Task {task.id[:8]}... failed: {e}")
            await self._handle_failure(task, str(e), fence)

    async def _handle_failure(
        self, task: QueuedTask, error: str, fence: Fence | None = None
    ) -> None:
        """Handle a failed task with retry or DLQ.

        Args:
            task: Failed task.
            error: Error message.
            fence: Lease fencing the write.
        """
        new_retry_count, dead = await self.repo.fail_task(
            task, error, self.settings.retry.max_attempts, fence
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
        """Run the supervised queue processor until stopped.

        Each session waits for the single-worker lease, keeps it alive with a
        heartbeat, recovers abandoned tasks (retrying with backoff) and then
        processes tasks. When the lease is lost or renewal stays overdue past
        the TTL (e.g. SQLite unavailable), the session's worker is cancelled
        so it never runs alongside a new owner, and the supervisor starts a
        new session with backoff: reacquire, recover, resume draining.

        Args:
            poll_interval: Seconds to wait when queue is empty.
        """
        self._running = True
        delay = self.recovery_backoff
        try:
            while self._running:
                reached_running = await self._run_session(poll_interval)
                if not self._running:
                    break
                if reached_running:
                    delay = self.recovery_backoff
                self._state = WorkerState.RESTARTING
                logger.warning(f"Queue worker session ended; restarting in {delay}s")
                await asyncio.sleep(delay)
                delay = min(delay * 2, MAX_RECOVERY_BACKOFF)
        finally:
            # Owner-checked cleanup also covers an acquisition that committed
            # but was cancelled before it returned.
            await self._release_lease()
            self._process_lock.release()
            self._state = WorkerState.STOPPED
            logger.info("Task queue processor stopped")

    async def _run_session(self, poll_interval: float) -> bool:
        """One lease session; True if it reached the running state."""
        self._reached_running = False
        try:
            if not await self._wait_for_lease():
                return False
            heartbeat = asyncio.create_task(self._heartbeat())
            worker = asyncio.create_task(self._recover_and_process(poll_interval))
            try:
                await asyncio.wait(
                    {heartbeat, worker}, return_when=asyncio.FIRST_COMPLETED
                )
            finally:
                heartbeat.cancel()
                worker.cancel()
                results = await asyncio.gather(
                    heartbeat, worker, return_exceptions=True
                )
            for result in results:
                if isinstance(result, Exception):
                    logger.warning(f"Queue worker session failed: {result!r}")
        except Exception as e:
            logger.exception(f"Queue worker session error: {e}")
        finally:
            await self._release_lease()
        return self._reached_running

    async def _recover_and_process(self, poll_interval: float) -> None:
        """Recover abandoned tasks, then drain the queue until stopped."""
        if not await self._recover_with_retry():
            return
        self._state = WorkerState.RUNNING
        self._reached_running = True
        await self._process_loop(poll_interval)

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
            except LeaseLostError:
                raise
            except Exception as e:
                logger.warning(f"Task recovery failed ({e}); retrying in {delay}s")
                await asyncio.sleep(delay)
                delay = min(delay * 2, MAX_RECOVERY_BACKOFF)
                continue
            logger.info(f"Task queue processor started (recovered {recovered} tasks)")
            return True
        return False

    @property
    def _heartbeat_interval(self) -> float:
        return self.lease_ttl / 3

    async def _heartbeat(self) -> None:
        """Renew the lease; return once it is lost or cannot be renewed.

        Returning ends the session (the supervisor cancels its worker). A
        renewal that keeps failing (SQLite errors) ends it once the TTL has
        passed since the last successful renewal, because by then another
        worker may legitimately hold the lease.
        """
        fence = self._require_fence()
        while True:
            await asyncio.sleep(self._heartbeat_interval)
            try:
                held = await self.repo.renew_worker_lease(fence, self.lease_ttl)
            except Exception as e:
                logger.warning(f"Lease renewal failed: {e}")
                if time.monotonic() - self._renewed_at >= self.lease_ttl:
                    logger.error("Lease renewal overdue past the TTL; restarting")
                    return
                continue
            if not held:
                logger.error("Queue lease lost; stopping this worker session")
                return
            self._renewed_at = time.monotonic()

    async def _release_lease(self) -> None:
        """Expire this owner's lease (owner-checked) and drop the fence."""
        self._fence = None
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
            except LeaseLostError:
                raise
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
    def renewal_overdue(self) -> bool:
        """True while a held lease has missed its renewal deadline."""
        if self._fence is None:
            return False
        elapsed = time.monotonic() - self._renewed_at
        return elapsed > OVERDUE_INTERVALS * self._heartbeat_interval

    @property
    def is_ready(self) -> bool:
        """True while the worker runs under a lease renewed on schedule."""
        return (
            self._state == WorkerState.RUNNING
            and self._fence is not None
            and not self.renewal_overdue
        )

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
