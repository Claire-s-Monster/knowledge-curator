"""Tests for the single-worker lease, startup recovery and worker health."""

import asyncio
import sqlite3
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from knowledge_curator.config import Settings
from knowledge_curator.core.models import (
    QueuedTask,
    TaskPriority,
    TaskStatus,
    TaskType,
)
from knowledge_curator.core.queue import TaskQueue
from knowledge_curator.daemon import CuratorDaemon
from knowledge_curator.database.repository import LeaseLostError, Repository
from knowledge_curator.webhooks.server import WebhookServer


@pytest.fixture
async def repo(tmp_path: Path) -> Repository:
    """Repository backed by a temp database."""
    repository = Repository(tmp_path / "worker.db")
    await repository.connect()
    yield repository
    await repository.close()


def _settings(tmp_path: Path) -> Settings:
    return Settings(db_path=tmp_path / "worker.db", log_level="DEBUG")


def _queue(repo: Repository, tmp_path: Path, ttl: float = 0.3) -> TaskQueue:
    return TaskQueue(repo, _settings(tmp_path), lease_ttl=ttl, recovery_backoff=0.01)


def _task(task_id: str) -> QueuedTask:
    return QueuedTask(
        id=task_id,
        task_type=TaskType.REVIEW_STAGED,
        priority=TaskPriority.HIGH,
        payload={"entry_id": "e-1", "content": {}},
        status=TaskStatus.PENDING,
        created_at=datetime.now(UTC),
    )


async def _wait_for(
    predicate: Callable[[], Awaitable[bool]], timeout: float = 3.0
) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not await predicate():
        assert asyncio.get_running_loop().time() < deadline, "condition not met"
        await asyncio.sleep(0.01)


async def _stop(queue: TaskQueue, runner: "asyncio.Task[None]") -> None:
    queue.stop()
    await asyncio.wait_for(runner, timeout=3.0)


class TestStartupRecovery:
    """N1: transient recovery failures are retried, not fatal."""

    @pytest.mark.asyncio
    async def test_recovery_retries_transient_lock(
        self, repo: Repository, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        await repo.enqueue_task(_task("t-1"))
        await repo.update_task_status("t-1", TaskStatus.PROCESSING)
        queue = _queue(repo, tmp_path)
        real = repo.recover_abandoned_tasks
        failures = iter([sqlite3.OperationalError("database is locked")] * 2)

        async def flaky(owner: str, max_attempts: int) -> int:
            error = next(failures, None)
            if error is not None:
                raise error
            return await real(owner, max_attempts)

        monkeypatch.setattr(repo, "recover_abandoned_tasks", flaky)
        handler = AsyncMock()
        queue.register_handler(TaskType.REVIEW_STAGED, handler)
        runner = asyncio.create_task(queue.run(poll_interval=0.01))

        async def completed() -> bool:
            task = await repo.get_task("t-1")
            return task is not None and task.status == TaskStatus.COMPLETED

        await _wait_for(completed)
        assert queue.is_ready
        await _stop(queue, runner)
        handler.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_recovery_refused_without_lease(
        self, repo: Repository, tmp_path: Path
    ) -> None:
        with pytest.raises(LeaseLostError):
            await _queue(repo, tmp_path).recover_abandoned_tasks()


class TestWorkerLease:
    """N2: one worker per database; reclaim only from an expired owner."""

    @pytest.mark.asyncio
    async def test_second_worker_is_refused_while_first_is_alive(
        self, repo: Repository, tmp_path: Path
    ) -> None:
        first = _queue(repo, tmp_path)
        second = _queue(repo, tmp_path)
        first_handler, second_handler = AsyncMock(), AsyncMock()
        first.register_handler(TaskType.REVIEW_STAGED, first_handler)
        second.register_handler(TaskType.REVIEW_STAGED, second_handler)

        first_runner = asyncio.create_task(first.run(poll_interval=0.01))

        async def first_ready() -> bool:
            return first.is_ready

        await _wait_for(first_ready)
        second_runner = asyncio.create_task(second.run(poll_interval=0.01))
        await asyncio.sleep(0.6)  # two lease TTLs: first keeps renewing

        assert second.worker_state == "waiting_for_lease"
        assert not second.is_ready
        await repo.enqueue_task(_task("t-1"))

        async def done() -> bool:
            task = await repo.get_task("t-1")
            return task is not None and task.status == TaskStatus.COMPLETED

        await _wait_for(done)
        first_handler.assert_awaited_once()
        second_handler.assert_not_awaited()
        await _stop(first, first_runner)

        # Once the first worker releases the lease the standby takes over.
        async def second_ready() -> bool:
            return second.is_ready

        await _wait_for(second_ready)
        await _stop(second, second_runner)

    @pytest.mark.asyncio
    async def test_live_owner_task_is_not_reclaimed(
        self, repo: Repository, tmp_path: Path
    ) -> None:
        owner = _queue(repo, tmp_path, ttl=60)
        assert await owner.acquire_lease()
        await repo.enqueue_task(_task("t-1"))
        await repo.update_task_status("t-1", TaskStatus.PROCESSING)

        other = _queue(repo, tmp_path)
        assert not await other.acquire_lease()
        with pytest.raises(LeaseLostError):
            await other.recover_abandoned_tasks()

        task = await repo.get_task("t-1")
        assert task is not None
        assert task.status == TaskStatus.PROCESSING

    @pytest.mark.asyncio
    async def test_expired_owner_task_is_reclaimed(
        self, repo: Repository, tmp_path: Path
    ) -> None:
        dead = _queue(repo, tmp_path, ttl=60)
        assert await dead.acquire_lease()
        dead_fence = dead.fence
        assert dead_fence is not None
        await repo.enqueue_task(_task("t-1"))
        await repo.update_task_status("t-1", TaskStatus.PROCESSING)
        await repo.conn.execute("UPDATE worker_lease SET expires_at = 0")
        await repo.conn.commit()
        dead._process_lock.release()  # the process died

        heir = _queue(repo, tmp_path)
        assert await heir.acquire_lease()
        assert await heir.recover_abandoned_tasks() == 1

        task = await repo.get_task("t-1")
        assert task is not None
        assert task.status == TaskStatus.PENDING
        assert task.retry_count == 1
        assert not await dead.repo.renew_worker_lease(dead_fence, 60)

    @pytest.mark.asyncio
    async def test_lost_lease_ends_session_and_supervisor_reacquires(
        self, repo: Repository, tmp_path: Path
    ) -> None:
        queue = _queue(repo, tmp_path)
        runner = asyncio.create_task(queue.run(poll_interval=0.01))

        async def ready() -> bool:
            return queue.is_ready

        await _wait_for(ready)
        first = queue.fence
        assert first is not None
        await repo.conn.execute("UPDATE worker_lease SET owner = 'usurper'")
        await repo.conn.commit()

        # The session ends; holding this host's process lock proves the
        # same-host 'usurper' is dead, so the supervisor takes over again.
        async def reacquired() -> bool:
            fence = queue.fence
            return queue.is_ready and fence is not None and fence != first

        await _wait_for(reacquired)
        fence = queue.fence
        assert fence is not None
        assert fence.generation > first.generation
        await _stop(queue, runner)
        assert queue.worker_state == "stopped"


class TestAtomicExhaustion:
    """N5: the attempt count and the pending/DLQ choice commit together."""

    @pytest.mark.asyncio
    async def test_exhausted_task_never_commits_as_pending(
        self, repo: Repository, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        await repo.enqueue_task(_task("t-1"))
        await repo.conn.execute("UPDATE task_queue SET retry_count = 2")
        await repo.conn.commit()
        task = await repo.get_task("t-1")
        assert task is not None

        async def crash(*args: object) -> None:
            raise RuntimeError("crash during DLQ insert")

        monkeypatch.setattr(repo, "_move_to_dlq", crash)
        with pytest.raises(RuntimeError):
            await repo.fail_task(task, "boom", max_attempts=3)
        monkeypatch.undo()

        # Rolled back: not runnable past the limit, count unchanged.
        after = await repo.get_task("t-1")
        assert after is not None
        assert after.retry_count == 2

        assert await repo.fail_task(task, "boom", max_attempts=3) == (3, True)
        assert await repo.get_task("t-1") is None
        assert await repo.get_dlq_count() == 1

    @pytest.mark.asyncio
    async def test_recovery_moves_exhausted_task_to_dlq_atomically(
        self, repo: Repository, tmp_path: Path
    ) -> None:
        queue = _queue(repo, tmp_path, ttl=60)
        assert await queue.acquire_lease()
        await repo.enqueue_task(_task("t-1"))
        max_attempts = queue.settings.retry.max_attempts
        await repo.conn.execute(
            "UPDATE task_queue SET retry_count = ?, status = 'processing'",
            (max_attempts - 1,),
        )
        await repo.conn.commit()

        assert await queue.recover_abandoned_tasks() == 1

        assert await repo.get_task("t-1") is None
        [entry] = await repo.get_dlq_entries()
        assert entry.error_message == "abandoned while processing"


class TestWorkerHealth:
    """N1: health reports unhealthy when the worker is not running."""

    @staticmethod
    def _daemon(tmp_path: Path, queue: TaskQueue) -> CuratorDaemon:
        daemon = CuratorDaemon(_settings(tmp_path))
        daemon.repository = queue.repo
        daemon.task_queue = queue
        return daemon

    @pytest.mark.asyncio
    async def test_dead_worker_reports_unhealthy(
        self, repo: Repository, tmp_path: Path
    ) -> None:
        queue = _queue(repo, tmp_path)
        daemon = self._daemon(tmp_path, queue)

        async def crashed() -> None:
            raise RuntimeError("worker died")

        daemon._queue_task = asyncio.create_task(crashed())
        await asyncio.gather(daemon._queue_task, return_exceptions=True)

        health = await daemon.health_check()

        assert health["status"] == "unhealthy"
        assert health["worker"] == {
            "alive": False,
            "ready": False,
            "state": "stopped",
            "lease_renewal_overdue": False,
        }

    @pytest.mark.asyncio
    async def test_running_worker_reports_healthy(
        self, repo: Repository, tmp_path: Path
    ) -> None:
        queue = _queue(repo, tmp_path)
        daemon = self._daemon(tmp_path, queue)
        daemon._queue_task = asyncio.create_task(queue.run(poll_interval=0.01))

        async def ready() -> bool:
            return queue.is_ready

        await _wait_for(ready)
        health = await daemon.health_check()
        await _stop(queue, daemon._queue_task)

        assert health["status"] == "healthy"
        assert health["worker"] == {
            "alive": True,
            "ready": True,
            "state": "running",
            "lease_renewal_overdue": False,
        }

    def test_health_endpoint_returns_503_when_unhealthy(self) -> None:
        daemon = MagicMock()
        daemon.task_queue = None
        daemon.health_check = AsyncMock(
            return_value={
                "status": "unhealthy",
                "database": "connected",
                "queue": {},
                "worker": {"alive": False, "ready": False, "state": "stopped"},
            }
        )
        with TestClient(WebhookServer(daemon).app) as client:
            response = client.get("/health")

        assert response.status_code == 503
        assert response.json()["worker"]["alive"] is False
