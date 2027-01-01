"""Lease generation fencing, the process lock and worker supervision."""

import asyncio
import sqlite3
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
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
from knowledge_curator.core.process_lock import ProcessLock
from knowledge_curator.core.queue import TaskQueue
from knowledge_curator.daemon import CuratorDaemon
from knowledge_curator.database.repository import Fence, LeaseLostError, Repository
from knowledge_curator.webhooks.server import WebhookServer


@pytest.fixture
async def repo(tmp_path: Path) -> Repository:
    """Repository backed by a temp database."""
    repository = Repository(tmp_path / "lease.db")
    await repository.connect()
    yield repository
    await repository.close()


def _queue(repo: Repository, tmp_path: Path, ttl: float = 0.3) -> TaskQueue:
    settings = Settings(db_path=tmp_path / "lease.db", log_level="DEBUG")
    return TaskQueue(repo, settings, lease_ttl=ttl, recovery_backoff=0.01)


def _task(task_id: str) -> QueuedTask:
    return QueuedTask(
        id=task_id,
        task_type=TaskType.PROCESS_FEEDBACK,
        priority=TaskPriority.NORMAL,
        payload={},
        status=TaskStatus.PENDING,
        created_at=datetime.now(UTC),
    )


async def _wait_for(
    predicate: Callable[[], Awaitable[bool]], timeout: float = 5.0
) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not await predicate():
        assert asyncio.get_running_loop().time() < deadline, "condition not met"
        await asyncio.sleep(0.01)


async def _lease_row(repo: Repository) -> Any:
    cursor = await repo.conn.execute("SELECT * FROM worker_lease")
    return await cursor.fetchone()


async def _expire(repo: Repository, expires_at: float = 0) -> None:
    await repo.conn.execute("UPDATE worker_lease SET expires_at = ?", (expires_at,))
    await repo.conn.commit()


class TestGenerationFencing:
    """Renewal rejects expired owners; stale generations cannot write."""

    @pytest.mark.asyncio
    async def test_every_acquisition_bumps_generation(self, repo: Repository) -> None:
        first = await repo.acquire_worker_lease("a", 60)
        second = await repo.acquire_worker_lease("a", 60)
        assert first is not None
        assert second == first + 1
        assert await repo.acquire_worker_lease("b", 60) is None

    @pytest.mark.asyncio
    async def test_renewal_rejects_expired_owner(self, repo: Repository) -> None:
        generation = await repo.acquire_worker_lease("a", 60)
        assert generation is not None
        fence = Fence("a", generation)
        assert await repo.renew_worker_lease(fence, 60)

        await _expire(repo)

        assert not await repo.renew_worker_lease(fence, 60)

    @pytest.mark.asyncio
    async def test_stale_generation_cannot_claim_or_write(
        self, repo: Repository
    ) -> None:
        old = await repo.acquire_worker_lease("a", 60)
        assert old is not None
        stale = Fence("a", old)
        await _expire(repo)
        new = await repo.acquire_worker_lease("b", 60)
        assert new is not None
        current = Fence("b", new)
        await repo.enqueue_task(_task("t-1"))

        with pytest.raises(LeaseLostError):
            await repo.claim_next_task(stale)
        task = await repo.claim_next_task(current)
        assert task is not None
        with pytest.raises(LeaseLostError):
            await repo.complete_task(task.id, stale)
        with pytest.raises(LeaseLostError):
            await repo.fail_task(task, "boom", 3, stale)
        review = {"entry_id": "e-1", "decision": "reject", "reason": "r"}
        with pytest.raises(LeaseLostError):
            await repo.record_review_decision("t-1", review, {}, fence=stale)
        recorded = await repo.record_review_decision("t-1", review, {}, fence=current)
        with pytest.raises(LeaseLostError):
            await repo.finalize_review_decision(recorded.decision_id, "t-1", None, stale)

        after = await repo.get_task("t-1")
        assert after is not None
        assert after.status == TaskStatus.PROCESSING
        assert after.retry_count == 0

    @pytest.mark.asyncio
    async def test_reacquisition_fences_the_earlier_session(
        self, repo: Repository
    ) -> None:
        first = await repo.acquire_worker_lease("a", 60)
        assert first is not None
        await repo.acquire_worker_lease("a", 60)
        await repo.enqueue_task(_task("t-1"))

        with pytest.raises(LeaseLostError):
            await repo.claim_next_task(Fence("a", first))


class TestProcessLock:
    """The OS lock is the primary same-host guard (no clock involved)."""

    @pytest.mark.asyncio
    async def test_live_holder_blocks_even_an_expired_database_lease(
        self, repo: Repository, tmp_path: Path
    ) -> None:
        first = _queue(repo, tmp_path, ttl=60)
        assert await first.acquire_lease()
        await _expire(repo)

        assert not await _queue(repo, tmp_path).acquire_lease()

    @pytest.mark.asyncio
    async def test_dead_same_host_owner_taken_over_despite_clock_step(
        self, repo: Repository, tmp_path: Path
    ) -> None:
        dead = _queue(repo, tmp_path, ttl=60)
        assert await dead.acquire_lease()
        # A backward clock step leaves the dead owner's expiry far ahead.
        await _expire(repo, time.time() + 3600)
        dead._process_lock.release()  # the process died

        heir = _queue(repo, tmp_path)
        assert await heir.acquire_lease()
        row = await _lease_row(repo)
        assert row["owner"] == heir.worker_id

    @pytest.mark.asyncio
    async def test_live_lease_of_another_host_is_respected(
        self, repo: Repository, tmp_path: Path
    ) -> None:
        await repo.conn.execute(
            "INSERT INTO worker_lease (name, owner, expires_at, generation, host) "
            "VALUES ('task_queue', 'remote', ?, 4, 'other-host')",
            (time.time() + 3600,),
        )
        await repo.conn.commit()

        assert not await _queue(repo, tmp_path).acquire_lease()

    def test_memory_database_lock_is_a_noop(self) -> None:
        lock = ProcessLock.for_database(Path(":memory:"))
        assert not lock.enforced
        assert lock.acquire()
        lock.release()

    @pytest.mark.asyncio
    async def test_stop_releases_process_lock(
        self, repo: Repository, tmp_path: Path
    ) -> None:
        queue = _queue(repo, tmp_path)
        runner = asyncio.create_task(queue.run(poll_interval=0.01))

        async def ready() -> bool:
            return queue.is_ready

        await _wait_for(ready)
        queue.stop()
        await asyncio.wait_for(runner, timeout=3.0)

        other = ProcessLock.for_database(tmp_path / "lease.db")
        assert other.acquire()
        other.release()


class TestSupervision:
    """HIGH daemon.py:279: renewal loss restarts the worker, not kills it."""

    @pytest.mark.asyncio
    async def test_renewal_failure_restarts_worker_after_sqlite_recovers(
        self, repo: Repository, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        queue = _queue(repo, tmp_path)
        daemon = CuratorDaemon(Settings(db_path=tmp_path / "lease.db"))
        daemon.repository = repo
        daemon.task_queue = queue
        handler = AsyncMock()
        queue.register_handler(TaskType.PROCESS_FEEDBACK, handler)
        runner = asyncio.create_task(queue.run(poll_interval=0.01))
        daemon._queue_task = runner

        async def ready() -> bool:
            return queue.is_ready

        await _wait_for(ready)
        first = queue.fence
        assert first is not None

        async def locked(*args: object, **kwargs: object) -> object:
            raise sqlite3.OperationalError("database is locked")

        monkeypatch.setattr(repo, "renew_worker_lease", locked)
        monkeypatch.setattr(repo, "acquire_worker_lease", locked)
        saw_overdue = False

        async def session_ended() -> bool:
            nonlocal saw_overdue
            status = daemon._worker_status()
            if status["lease_renewal_overdue"]:
                saw_overdue = True
                assert status["ready"] is False
            return queue.fence is None

        await _wait_for(session_ended)
        assert saw_overdue
        assert not queue.is_ready
        assert not runner.done()  # supervised, not cancelled
        health = await daemon.health_check()
        assert health["status"] == "unhealthy"

        monkeypatch.undo()  # SQLite recovers
        await _wait_for(ready)
        fence = queue.fence
        assert fence is not None
        assert fence.generation > first.generation
        await repo.enqueue_task(_task("t-1"))

        async def processed() -> bool:
            task = await repo.get_task("t-1")
            return task is not None and task.status == TaskStatus.COMPLETED

        await _wait_for(processed)
        queue.stop()
        await asyncio.wait_for(runner, timeout=3.0)
        handler.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_daemon_restarts_a_queue_processor_that_exits(
        self, tmp_path: Path
    ) -> None:
        daemon = CuratorDaemon(Settings(db_path=tmp_path / "lease.db"))
        daemon.worker_restart_backoff = 0.01
        calls: list[int] = []

        async def run(poll_interval: float) -> None:
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("worker crashed")
            daemon._is_shutting_down = True

        queue = MagicMock()
        queue.run = run
        daemon.task_queue = queue

        await asyncio.wait_for(daemon._run_queue_processor(), timeout=3.0)

        assert len(calls) == 2

    @pytest.mark.asyncio
    async def test_cancel_after_acquisition_commit_releases_lease(
        self, repo: Repository, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        queue = _queue(repo, tmp_path, ttl=60)
        real = repo.acquire_worker_lease
        committed = asyncio.Event()

        async def acquire_then_hang(*args: Any, **kwargs: Any) -> int | None:
            generation = await real(*args, **kwargs)
            committed.set()
            await asyncio.sleep(30)  # cancelled before returning
            return generation

        monkeypatch.setattr(repo, "acquire_worker_lease", acquire_then_hang)
        runner = asyncio.create_task(queue.run(poll_interval=0.01))
        await asyncio.wait_for(committed.wait(), timeout=3.0)
        row = await _lease_row(repo)
        assert row["owner"] == queue.worker_id
        assert row["expires_at"] > time.time()

        runner.cancel()
        with pytest.raises(asyncio.CancelledError):
            await runner

        row = await _lease_row(repo)
        assert row["expires_at"] == 0
        other = ProcessLock.for_database(tmp_path / "lease.db")
        assert other.acquire()
        other.release()


class TestHealthEndpoint:
    """LOW server.py:263: shutdown is not a ready state."""

    def test_health_returns_503_while_shutting_down(self) -> None:
        daemon = MagicMock()
        daemon.task_queue = None
        daemon.health_check = AsyncMock(
            return_value={"status": "shutting_down", "message": "bye"}
        )
        with TestClient(WebhookServer(daemon).app) as client:
            response = client.get("/health")

        assert response.status_code == 503
        assert response.json()["status"] == "shutting_down"
