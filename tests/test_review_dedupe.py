"""Tests for learning.staged review deduplication."""

import asyncio
import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest

from knowledge_curator.clients import StagedEntry
from knowledge_curator.config import Settings
from knowledge_curator.core.models import (
    DecisionType,
    QueuedTask,
    ReviewDecision,
    TaskPriority,
    TaskStatus,
    TaskType,
)
from knowledge_curator.core.queue import TaskQueue
from knowledge_curator.core.store_actions import promote_action
from knowledge_curator.database.repository import (
    Claim,
    ClaimConflictError,
    Repository,
    decision_delivery_key,
    reject_notice_key,
)
from knowledge_curator.llm.client import LLMUsage
from knowledge_curator.tasks.notify import deliver_decision
from knowledge_curator.tasks.review import (
    ReviewContext,
    ReviewPayload,
    _notify_decision,
    review_staged_entry,
)
from knowledge_curator.webhooks.handlers import (
    HandleResult,
    WebhookHandlers,
    review_dedupe_key,
)
from knowledge_curator.webhooks.models import (
    StagedLearningPayload,
    WebhookEvent,
    WebhookEventType,
)

LEARN_1_KEY = json.dumps(["src", "learning", "learn_1"])
SI_LEARN_1_KEY = json.dumps(["session-intelligence", "learning", "learn_1"])


@pytest.fixture
async def repo(tmp_path: Path) -> Repository:
    """Repository backed by a temp database."""
    repository = Repository(tmp_path / "dedupe.db")
    await repository.connect()
    yield repository
    await repository.close()


@pytest.fixture
def queue(repo: Repository, tmp_path: Path) -> TaskQueue:
    """Task queue over the temp repository."""
    return TaskQueue(repo, Settings(db_path=tmp_path / "dedupe.db", log_level="DEBUG"))


@pytest.fixture
def handlers(queue: TaskQueue) -> WebhookHandlers:
    """Webhook handlers wired to a real queue."""
    return WebhookHandlers(queue)


def _event(
    entry_id: str,
    content: dict[str, Any],
    source: str = "session-intelligence",
) -> WebhookEvent:
    return WebhookEvent(
        event_type=WebhookEventType.LEARNING_STAGED,
        payload={"entry_id": entry_id, "content": content, "source": source},
        timestamp=datetime.now(UTC),
        webhook_id="wh-dedupe",
    )


async def _tasks_of(repo: Repository, task_type: TaskType) -> list[QueuedTask]:
    cursor = await repo.conn.execute(
        "SELECT * FROM task_queue WHERE task_type = ? ORDER BY rowid",
        (task_type.value,),
    )
    return [repo._row_to_task(row) for row in await cursor.fetchall()]


async def _task_count(repo: Repository) -> int:
    return len(await _tasks_of(repo, TaskType.REVIEW_STAGED))


async def _rejects(repo: Repository) -> list[QueuedTask]:
    return await _tasks_of(repo, TaskType.NOTIFY_DECISION)


def _task(
    task_id: str,
    entry_id: str = "e-1",
    source: str = "src",
    offset: int = 0,
) -> QueuedTask:
    return QueuedTask(
        id=task_id,
        task_type=TaskType.REVIEW_STAGED,
        priority=TaskPriority.HIGH,
        payload={"entry_id": entry_id, "content": {"id": "learn_1"}, "source": source},
        status=TaskStatus.PENDING,
        created_at=datetime.now(UTC) + timedelta(seconds=offset),
    )


async def _claim_rows(repo: Repository) -> dict[str, str]:
    cursor = await repo.conn.execute("SELECT dedupe_key, task_id FROM review_dedupe")
    return {row[0]: row[1] for row in await cursor.fetchall()}


async def _claim_entry(repo: Repository, key: str) -> str | None:
    cursor = await repo.conn.execute(
        "SELECT entry_id FROM review_dedupe WHERE dedupe_key = ?", (key,)
    )
    row = await cursor.fetchone()
    return row[0] if row else None


class TestReviewDedupeKey:
    """Tests for the pure key helper."""

    def test_uses_content_id(self) -> None:
        payload = StagedLearningPayload(
            entry_id="e-1", content={"id": "learn_abc"}, source="src"
        )
        assert review_dedupe_key(payload) == json.dumps(
            ["src", "learning", "learn_abc"]
        )

    @pytest.mark.parametrize(
        "content", [{}, {"id": ""}, {"id": "  "}, {"id": None}, {"id": [1]}]
    )
    def test_falls_back_to_entry_id(self, content: dict[str, Any]) -> None:
        payload = StagedLearningPayload(entry_id="e-1", content=content, source="src")
        assert review_dedupe_key(payload) == json.dumps(["src", "entry", "e-1"])


class TestReviewDedupe:
    """Tests for duplicate handling in the handlers."""

    @pytest.mark.asyncio
    async def test_same_content_id_different_entry_ids_is_duplicate(
        self, handlers: WebhookHandlers, repo: Repository
    ) -> None:
        first = await handlers.handle_event(_event("e-1", {"id": "learn_1"}))
        second = await handlers.handle_event(_event("e-2", {"id": "learn_1"}))

        assert first.duplicate is False
        assert second == HandleResult(task_id=first.task_id, duplicate=True)
        assert await _task_count(repo) == 1

    @pytest.mark.asyncio
    async def test_different_content_ids_create_two_tasks(
        self, handlers: WebhookHandlers, repo: Repository
    ) -> None:
        first = await handlers.handle_event(_event("e-1", {"id": "learn_1"}))
        second = await handlers.handle_event(_event("e-2", {"id": "learn_2"}))

        assert not first.duplicate
        assert not second.duplicate
        assert first.task_id != second.task_id
        assert await _task_count(repo) == 2

    @pytest.mark.asyncio
    async def test_no_content_id_same_entry_id_is_duplicate(
        self, handlers: WebhookHandlers, repo: Repository
    ) -> None:
        first = await handlers.handle_event(_event("e-1", {"pattern": "a"}))
        second = await handlers.handle_event(_event("e-1", {"pattern": "a"}))

        assert second.duplicate is True
        assert second.task_id == first.task_id
        assert await _task_count(repo) == 1

    @pytest.mark.asyncio
    async def test_no_content_id_different_entry_ids_create_two_tasks(
        self, handlers: WebhookHandlers, repo: Repository
    ) -> None:
        await handlers.handle_event(_event("e-1", {"pattern": "a"}))
        second = await handlers.handle_event(_event("e-2", {"pattern": "a"}))

        assert second.duplicate is False
        assert await _task_count(repo) == 2

    @pytest.mark.asyncio
    async def test_same_content_id_different_source_create_two_tasks(
        self, handlers: WebhookHandlers, repo: Repository
    ) -> None:
        await handlers.handle_event(_event("e-1", {"id": "learn_1"}, source="a"))
        second = await handlers.handle_event(
            _event("e-2", {"id": "learn_1"}, source="b")
        )

        assert second.duplicate is False
        assert await _task_count(repo) == 2

    @pytest.mark.asyncio
    async def test_concurrent_same_content_id_enqueues_once(
        self, handlers: WebhookHandlers, repo: Repository
    ) -> None:
        results = await asyncio.gather(
            handlers.handle_event(_event("e-1", {"id": "learn_1"})),
            handlers.handle_event(_event("e-2", {"id": "learn_1"})),
        )

        assert sorted(r.duplicate for r in results) == [False, True]
        assert results[0].task_id == results[1].task_id
        assert await _task_count(repo) == 1
        assert len(await _rejects(repo)) == 1


class TestEnqueueIfUnclaimed:
    """Tests for Repository.enqueue_if_unclaimed and its transaction."""

    @pytest.mark.asyncio
    async def test_first_none_second_returns_claim(self, repo: Repository) -> None:
        assert await repo.enqueue_if_unclaimed("k", _task("task-1")) is None
        assert await repo.enqueue_if_unclaimed("k", _task("task-2", "e-2")) == Claim(
            "task-1", "e-1"
        )
        assert await _task_count(repo) == 1

    @pytest.mark.asyncio
    async def test_key_persists_across_reconnect(self, tmp_path: Path) -> None:
        db_path = tmp_path / "persist.db"
        first = Repository(db_path)
        await first.connect()
        assert await first.enqueue_if_unclaimed("k", _task("task-1")) is None
        await first.close()

        second = Repository(db_path)
        await second.connect()
        try:
            claim = await second.enqueue_if_unclaimed("k", _task("task-2"))
            assert claim == Claim("task-1", "e-1")
        finally:
            await second.close()

    @pytest.mark.asyncio
    async def test_failed_task_insert_leaves_no_claim(
        self,
        handlers: WebhookHandlers,
        repo: Repository,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        async def boom(*args: object) -> None:
            raise RuntimeError("insert failed")

        with monkeypatch.context() as patch:
            patch.setattr(repo, "_insert_task", boom)
            with pytest.raises(RuntimeError):
                await handlers.handle_event(_event("e-1", {"id": "learn_1"}))

        assert await _claim_rows(repo) == {}
        assert await _task_count(repo) == 0

        result = await handlers.handle_event(_event("e-1", {"id": "learn_1"}))
        assert result.duplicate is False
        assert await _task_count(repo) == 1
        assert len(await _claim_rows(repo)) == 1

    @pytest.mark.asyncio
    async def test_failure_rolls_back_only_its_own_transaction(
        self, repo: Repository
    ) -> None:
        await repo.record_cost("2026-01-01", "m", 1, 1, 0.1)
        await repo.enqueue_task(_task("clash"))

        # Primary-key clash fails the claim transaction.
        with pytest.raises(sqlite3.IntegrityError):
            await repo.enqueue_if_unclaimed("k", _task("clash"))

        assert repo.conn.in_transaction is False
        assert await repo.get_daily_cost("2026-01-01") == pytest.approx(0.1)
        assert await _claim_rows(repo) == {}

    @pytest.mark.asyncio
    async def test_cancel_before_commit_never_answers_duplicate(
        self, repo: Repository, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real_commit = repo.conn.commit
        reached = asyncio.Event()
        release = asyncio.Event()

        async def slow_commit() -> None:
            reached.set()
            await release.wait()
            await real_commit()

        monkeypatch.setattr(repo.conn, "commit", slow_commit)
        first = asyncio.create_task(repo.enqueue_if_unclaimed("k", _task("task-1")))
        await reached.wait()

        # A redelivery while the claim is uncommitted waits on the write lock.
        redelivery = asyncio.create_task(
            repo.enqueue_if_unclaimed("k", _task("task-2"))
        )
        await asyncio.sleep(0.05)
        assert not redelivery.done()

        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        release.set()

        assert await redelivery is None
        monkeypatch.undo()
        assert await _claim_rows(repo) == {"k": "task-2"}
        assert await repo.get_task("task-1") is None
        assert repo.conn.in_transaction is False


class TestDuplicateRejectJob:
    """Re-staged duplicates get one persisted, retryable reject job."""

    @pytest.mark.asyncio
    async def test_different_entry_enqueues_exactly_one_reject_job(
        self, handlers: WebhookHandlers, repo: Repository
    ) -> None:
        await handlers.handle_event(_event("e-1", {"id": "learn_1"}))
        for _ in range(3):
            second = await handlers.handle_event(_event("e-2", {"id": "learn_1"}))
            assert second.duplicate is True

        rejects = await _rejects(repo)
        assert len(rejects) == 1
        assert rejects[0].payload == {
            "entry_id": "e-2",
            "decision": "reject",
            "reason": "duplicate of staged entry e-1 (learning learn_1)",
            "confidence": 1.0,
            "revision": 1,
            "delivery_key": decision_delivery_key("e-2", 1, "reject"),
        }
        assert reject_notice_key("e-2") in await _claim_rows(repo)

    @pytest.mark.asyncio
    async def test_same_entry_redelivery_enqueues_no_reject(
        self, handlers: WebhookHandlers, repo: Repository
    ) -> None:
        await handlers.handle_event(_event("e-1", {"id": "learn_1"}))
        second = await handlers.handle_event(_event(" e-1 ", {"id": "learn_1"}))

        assert second.duplicate is True
        assert await _rejects(repo) == []

    @pytest.mark.asyncio
    async def test_dlq_original_redelivery_not_rejected(
        self, handlers: WebhookHandlers, repo: Repository
    ) -> None:
        first = await handlers.handle_event(_event("e-1", {"id": "learn_1"}))
        task = await repo.get_task(first.task_id)
        assert task is not None
        await repo.move_to_dlq(task, "boom")

        same = await handlers.handle_event(_event("e-1", {"id": "learn_1"}))
        assert same.duplicate is True
        assert await _rejects(repo) == []

        other = await handlers.handle_event(_event("e-2", {"id": "learn_1"}))
        assert other.duplicate is True
        [reject] = await _rejects(repo)
        assert "duplicate of staged entry e-1" in reject.payload["reason"]

    @pytest.mark.asyncio
    async def test_canonical_redelivery_after_dlq_retry_not_rejected(
        self, handlers: WebhookHandlers, repo: Repository
    ) -> None:
        first = await handlers.handle_event(_event("e-1", {"id": "learn_1"}))
        task = await repo.get_task(first.task_id)
        assert task is not None
        await repo.move_to_dlq(task, "boom")
        [entry] = await repo.get_dlq_entries()
        await repo.retry_from_dlq(entry.id)

        # Claim re-pointed and DLQ row gone: entry_id on the claim decides.
        same = await handlers.handle_event(_event("e-1", {"id": "learn_1"}))
        assert same.duplicate is True
        assert await _rejects(repo) == []

    @pytest.mark.asyncio
    async def test_unknown_canonical_entry_is_not_rejected(
        self, handlers: WebhookHandlers, repo: Repository
    ) -> None:
        await handlers.handle_event(_event("e-1", {"id": "learn_1"}))
        await repo.conn.execute("UPDATE review_dedupe SET entry_id = NULL")
        await repo.conn.commit()

        second = await handlers.handle_event(_event("e-2", {"id": "learn_1"}))

        assert second.duplicate is True
        assert await _rejects(repo) == []

    @pytest.mark.asyncio
    async def test_reject_job_delivered_with_retry(
        self, handlers: WebhookHandlers, queue: TaskQueue, repo: Repository
    ) -> None:
        bridge = AsyncMock()
        bridge.notify_decision = AsyncMock(side_effect=[False, True])

        async def deliver(task: QueuedTask) -> None:
            await deliver_decision(task.payload, bridge)

        queue.register_handler(TaskType.NOTIFY_DECISION, deliver)
        queue.register_handler(TaskType.REVIEW_STAGED, AsyncMock())
        await handlers.handle_event(_event("e-1", {"id": "learn_1"}))
        await handlers.handle_event(_event("e-2", {"id": "learn_1"}))
        [reject] = await _rejects(repo)

        while await queue.process_next():
            pass

        assert bridge.notify_decision.await_count == 2
        decision = bridge.notify_decision.await_args.args[0]
        assert decision.entry_id == "e-2"
        done = await repo.get_task(reject.id)
        assert done is not None
        assert done.status == TaskStatus.COMPLETED
        assert done.retry_count == 1


class TestDlqRetry:
    """DLQ retry transfers the claim atomically with the insert."""

    @pytest.mark.asyncio
    async def test_claim_points_at_retried_task(
        self, handlers: WebhookHandlers, repo: Repository
    ) -> None:
        first = await handlers.handle_event(_event("e-1", {"id": "learn_1"}))
        task = await repo.get_task(first.task_id)
        assert task is not None
        await repo.move_to_dlq(task, "boom")
        entries = await repo.get_dlq_entries()

        new_id = await repo.retry_from_dlq(entries[0].id)

        assert new_id is not None
        assert new_id != first.task_id
        assert list((await _claim_rows(repo)).values()) == [new_id]
        again = await handlers.handle_event(_event("e-2", {"id": "learn_1"}))
        assert again == HandleResult(task_id=new_id, duplicate=True)

    @pytest.mark.asyncio
    async def test_retry_of_unclaimed_preupgrade_review_creates_claim(
        self, repo: Repository
    ) -> None:
        old = _task("old-1", entry_id="e-1", source="Src")
        await repo.enqueue_task(old)
        assert await _claim_rows(repo) == {}
        await repo.move_to_dlq(old, "boom")
        entries = await repo.get_dlq_entries()

        new_id = await repo.retry_from_dlq(entries[0].id)

        assert list((await _claim_rows(repo)).values()) == [new_id]
        assert await _claim_entry(repo, LEARN_1_KEY) == "e-1"
        claim = await repo.enqueue_if_unclaimed(LEARN_1_KEY, _task("task-x"))
        assert claim is not None
        assert claim.task_id == new_id

    @pytest.mark.asyncio
    async def test_concurrent_retries_create_one_task(self, repo: Repository) -> None:
        old = _task("old-1")
        await repo.enqueue_task(old)
        await repo.move_to_dlq(old, "boom")
        [entry] = await repo.get_dlq_entries()

        results = await asyncio.gather(
            repo.retry_from_dlq(entry.id), repo.retry_from_dlq(entry.id)
        )

        assert sorted(r is None for r in results) == [False, True]
        assert await _task_count(repo) == 1
        assert await repo.get_dlq_count() == 0
        assert len(await _claim_rows(repo)) == 1

    @pytest.mark.asyncio
    async def test_legacy_entry_with_claimed_key_is_refused(
        self, repo: Repository
    ) -> None:
        legacy = _task("legacy-1", entry_id="e-9")
        await repo.enqueue_task(legacy)
        await repo.move_to_dlq(legacy, "boom")
        assert await repo.enqueue_if_unclaimed(LEARN_1_KEY, _task("live-1")) is None
        [entry] = await repo.get_dlq_entries()

        with pytest.raises(ClaimConflictError) as exc:
            await repo.retry_from_dlq(entry.id)

        assert exc.value.task_id == "live-1"
        assert await _task_count(repo) == 1
        assert await repo.get_dlq_count() == 1
        assert await _claim_rows(repo) == {LEARN_1_KEY: "live-1"}


class TestIsolatedDlqMove:
    """A DLQ move is one transaction nobody else can commit halfway."""

    @pytest.mark.asyncio
    async def test_cancelled_move_is_not_persisted_by_webhook_commit(
        self, repo: Repository, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        task = _task("t-1")
        await repo.enqueue_task(task)
        real_commit = repo.conn.commit
        reached = asyncio.Event()
        release = asyncio.Event()

        async def slow_commit() -> None:
            reached.set()
            await release.wait()
            await real_commit()

        monkeypatch.setattr(repo.conn, "commit", slow_commit)
        move = asyncio.create_task(repo.move_to_dlq(task, "boom"))
        await reached.wait()
        webhook = asyncio.create_task(
            repo.enqueue_if_unclaimed("other", _task("t-2", entry_id="e-2"))
        )
        move.cancel()
        with pytest.raises(asyncio.CancelledError):
            await move
        release.set()
        assert await webhook is None
        monkeypatch.undo()

        assert await repo.get_task("t-1") is not None
        assert await repo.get_dlq_count() == 0


class TestProcessingRecovery:
    """Reviews abandoned in 'processing' are recovered with claims intact."""

    @pytest.mark.asyncio
    async def test_abandoned_review_is_retried_and_keeps_claim(
        self, handlers: WebhookHandlers, queue: TaskQueue, repo: Repository
    ) -> None:
        first = await handlers.handle_event(_event("e-1", {"id": "learn_1"}))
        assert first.task_id is not None
        await repo.update_task_status(first.task_id, TaskStatus.PROCESSING)

        assert await queue.acquire_lease()
        assert await queue.recover_abandoned_tasks() == 1

        task = await repo.get_task(first.task_id)
        assert task is not None
        assert task.status == TaskStatus.PENDING
        assert task.retry_count == 1
        assert await _claim_rows(repo) == {SI_LEARN_1_KEY: first.task_id}

    @pytest.mark.asyncio
    async def test_run_recovers_then_processes(
        self, queue: TaskQueue, repo: Repository
    ) -> None:
        assert await repo.enqueue_if_unclaimed("k", _task("t-1")) is None
        await repo.update_task_status("t-1", TaskStatus.PROCESSING)
        handler = AsyncMock()
        queue.register_handler(TaskType.REVIEW_STAGED, handler)

        runner = asyncio.create_task(queue.run(poll_interval=0.01))
        for _ in range(100):
            task = await repo.get_task("t-1")
            if task is not None and task.status == TaskStatus.COMPLETED:
                break
            await asyncio.sleep(0.01)
        queue.stop()
        await runner

        handler.assert_awaited_once()
        assert await _claim_rows(repo) == {"k": "t-1"}

    @pytest.mark.asyncio
    async def test_repeatedly_abandoned_task_ends_in_dlq(
        self, queue: TaskQueue, repo: Repository
    ) -> None:
        await repo.enqueue_task(_task("t-1"))
        assert await queue.acquire_lease()
        for _ in range(queue.settings.retry.max_attempts):
            await repo.update_task_status("t-1", TaskStatus.PROCESSING)
            await queue.recover_abandoned_tasks()

        assert await repo.get_task("t-1") is None
        assert await repo.get_dlq_count() == 1


async def _as_legacy(repo: Repository) -> None:
    """Mark the database as pre-migration (schema version 1)."""
    await repo.conn.execute("DELETE FROM schema_version")
    await repo.conn.execute("INSERT INTO schema_version (version) VALUES (1)")
    await repo.conn.commit()


class TestSchemaUpgrade:
    """Schema init claims, reconciles and migrates legacy databases."""

    @pytest.mark.asyncio
    async def test_pending_review_task_gets_claim_and_init_is_idempotent(
        self, repo: Repository
    ) -> None:
        await repo.enqueue_task(_task("old-1", entry_id="e-1", source="Src"))
        done = _task("old-2", entry_id="e-2")
        done.status = TaskStatus.COMPLETED
        await repo.enqueue_task(done)
        assert await _claim_rows(repo) == {}

        await _as_legacy(repo)
        await repo._init_schema()
        await repo._init_schema()

        assert await _claim_rows(repo) == {LEARN_1_KEY: "old-1"}
        assert await _claim_entry(repo, LEARN_1_KEY) == "e-1"

    @pytest.mark.asyncio
    async def test_processing_review_task_is_claimed(self, repo: Repository) -> None:
        stranded = _task("old-3", entry_id="e-3")
        stranded.status = TaskStatus.PROCESSING
        await repo.enqueue_task(stranded)

        await _as_legacy(repo)
        await repo._init_schema()

        assert await _claim_rows(repo) == {LEARN_1_KEY: "old-3"}

    @pytest.mark.asyncio
    async def test_queued_duplicates_are_reconciled(self, repo: Repository) -> None:
        await repo.enqueue_task(_task("old-1", entry_id="e-1", offset=0))
        await repo.enqueue_task(_task("old-2", entry_id="e-2", offset=1))
        await repo.enqueue_task(_task("old-3", entry_id="e-1", offset=2))

        await _as_legacy(repo)
        await repo._init_schema()
        await repo._init_schema()

        runnable = [
            t.id
            for t in await _tasks_of(repo, TaskType.REVIEW_STAGED)
            if t.status == TaskStatus.PENDING
        ]
        assert runnable == ["old-1"]
        for task_id in ("old-2", "old-3"):
            task = await repo.get_task(task_id)
            assert task is not None
            assert task.status == TaskStatus.FAILED
            assert task.error_message == "superseded: duplicate review of task old-1"
        [reject] = await _rejects(repo)
        assert reject.payload["entry_id"] == "e-2"
        assert "duplicate of staged entry e-1" in reject.payload["reason"]

    @pytest.mark.asyncio
    async def test_concurrent_legacy_upgrades_both_succeed(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "legacy.db"
        con = sqlite3.connect(db_path)
        con.executescript(
            """
            CREATE TABLE task_queue (
                id TEXT PRIMARY KEY, task_type TEXT NOT NULL,
                priority INTEGER DEFAULT 2, payload JSON NOT NULL,
                status TEXT DEFAULT 'pending',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                started_at TIMESTAMP, completed_at TIMESTAMP,
                retry_count INTEGER DEFAULT 0, error_message TEXT
            );
            CREATE TABLE review_dedupe (
                dedupe_key TEXT PRIMARY KEY, task_id TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """
        )
        con.execute(
            "INSERT INTO task_queue (id, task_type, payload, created_at) "
            "VALUES ('old-1', 'review_staged_entry', ?, ?)",
            (
                json.dumps(
                    {"entry_id": "e-1", "content": {"id": "learn_1"}, "source": "src"}
                ),
                datetime.now(UTC).isoformat(),
            ),
        )
        con.execute(
            "INSERT INTO review_dedupe (dedupe_key, task_id) VALUES (?, 'old-1')",
            (LEARN_1_KEY,),
        )
        con.commit()
        con.close()

        first, second = Repository(db_path), Repository(db_path)
        try:
            await asyncio.gather(first.connect(), second.connect())
            assert await _claim_entry(first, LEARN_1_KEY) == "e-1"
            task = await second.get_task("old-1")
            assert task is not None
        finally:
            await first.close()
            await second.close()

    @pytest.mark.asyncio
    async def test_reconciliation_migration_runs_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[int] = []
        real = Repository._reconcile_reviews

        async def counting(self: Repository, conn: Any) -> None:
            calls.append(1)
            await real(self, conn)

        monkeypatch.setattr(Repository, "_reconcile_reviews", counting)
        db_path = tmp_path / "once.db"
        for _ in range(3):
            repository = Repository(db_path)
            await repository.connect()
            await repository.close()

        assert len(calls) == 1
        check = Repository(db_path)
        await check.connect()
        try:
            cursor = await check.conn.execute("SELECT MAX(version) FROM schema_version")
            row = await cursor.fetchone()
            assert row is not None
            assert row[0] == 3
        finally:
            await check.close()
        assert len(calls) == 1


class TestReviewNotifyFailure:
    """A failed decision notify never completes silently."""

    @staticmethod
    def _context(bridge: AsyncMock, repository: Repository | None) -> ReviewContext:
        return ReviewContext(
            settings=Settings(log_level="DEBUG"),
            llm_client=AsyncMock(),
            knowledge_store_client=AsyncMock(),
            bridge_client=bridge,
            repository=repository,
        )

    @staticmethod
    def _decision() -> ReviewDecision:
        return ReviewDecision(
            entry_id="e-1",
            decision=DecisionType.PROMOTE,
            confidence=0.9,
            reason="useful",
            model_used="m",
            tokens_input=1,
            tokens_output=1,
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("failure", [False, RuntimeError("down")])
    async def test_failed_direct_notify_fails_review(self, failure: object) -> None:
        bridge = AsyncMock()
        if isinstance(failure, Exception):
            bridge.notify_decision = AsyncMock(side_effect=failure)
        else:
            bridge.notify_decision = AsyncMock(return_value=failure)

        with pytest.raises(RuntimeError, match="Failed to notify"):
            await _notify_decision("e-1", self._decision(), self._context(bridge, None))

    @pytest.mark.asyncio
    async def test_direct_notify_sends_delivery_key(self) -> None:
        bridge = AsyncMock()
        bridge.notify_decision = AsyncMock(return_value=True)

        await _notify_decision("e-1", self._decision(), self._context(bridge, None))

        assert bridge.notify_decision.await_args.kwargs == {
            "idempotency_key": decision_delivery_key("e-1", 1, "promote")
        }

    @pytest.mark.asyncio
    async def test_review_task_not_completed_when_notify_fails(
        self, queue: TaskQueue, repo: Repository
    ) -> None:
        bridge = AsyncMock()
        bridge.notify_decision = AsyncMock(return_value=False)
        context = self._context(bridge, None)

        async def review(task: QueuedTask) -> None:
            await _notify_decision("e-1", self._decision(), context)

        queue.register_handler(TaskType.REVIEW_STAGED, review)
        await repo.enqueue_task(_task("t-1"))

        await queue.process_next()

        task = await repo.get_task("t-1")
        assert task is not None
        assert task.status == TaskStatus.PENDING
        assert task.retry_count == 1

    @pytest.mark.asyncio
    async def test_notify_task_failure_is_retried_not_completed(
        self, queue: TaskQueue, repo: Repository
    ) -> None:
        bridge = AsyncMock()
        bridge.notify_decision = AsyncMock(return_value=False)

        async def deliver(task: QueuedTask) -> None:
            await deliver_decision(task.payload, bridge)

        queue.register_handler(TaskType.NOTIFY_DECISION, deliver)
        recorded = await repo.record_review_decision(
            "t-1",
            self._decision().model_dump(mode="json"),
            {"entry_id": "e-1", "decision": "promote", "reason": "r", "confidence": 1},
        )
        stored = await repo.finalize_review_decision(recorded.decision_id, "t-1")
        assert stored.notify_task_id is not None

        await queue.process_next()

        task = await repo.get_task(stored.notify_task_id)
        assert task is not None
        assert task.status == TaskStatus.PENDING
        assert task.retry_count == 1


def _staged_entry() -> StagedEntry:
    return StagedEntry(
        id="e-1", source="session-intelligence", content={"pattern": "p"}
    )


class TestDurableReviewDecision:
    """R9/N3: decision and notify task commit together, once per entry."""

    @staticmethod
    def _context(repository: Repository, llm_decision: str) -> ReviewContext:
        llm = AsyncMock()
        usage = LLMUsage(input_tokens=3, output_tokens=2, total_tokens=5, cost_usd=0)
        llm.complete_json = AsyncMock(
            return_value=(
                {"decision": llm_decision, "confidence": 0.9, "reason": "r"},
                usage,
            )
        )
        store = AsyncMock()
        store.search_similar = AsyncMock(return_value=[])
        store.contribute_pattern = AsyncMock(return_value="ks-1")
        store.find_entry_by_source_session = AsyncMock(return_value=None)
        bridge = AsyncMock()
        bridge.get_staged_entry = AsyncMock(return_value=_staged_entry())
        bridge.notify_decision = AsyncMock(return_value=True)
        return ReviewContext(
            settings=Settings(log_level="DEBUG"),
            llm_client=llm,
            knowledge_store_client=store,
            bridge_client=bridge,
            repository=repository,
        )

    @staticmethod
    async def _decision_rows(repo: Repository) -> int:
        cursor = await repo.conn.execute("SELECT COUNT(*) FROM review_decisions")
        row = await cursor.fetchone()
        return int(row[0]) if row else 0

    @pytest.mark.asyncio
    async def test_review_persists_decision_with_notify_task(
        self, repo: Repository, queue: TaskQueue
    ) -> None:
        context = self._context(repo, "promote")
        await repo.enqueue_task(_task("t-1"))

        async def review(task: QueuedTask) -> None:
            await review_staged_entry(
                ReviewPayload(entry_id="e-1"), context, task_id=task.id
            )

        queue.register_handler(TaskType.REVIEW_STAGED, review)
        queue.register_handler(
            TaskType.NOTIFY_DECISION,
            lambda task: deliver_decision(task.payload, context.bridge_client),
        )
        await queue.process_next()

        # R9: the review awaits its delivery; the bridge is not called from
        # inside the review, and the notify exists only after the action.
        review_task = await repo.get_task("t-1")
        assert review_task is not None
        assert review_task.status == TaskStatus.AWAITING_DELIVERY
        context.bridge_client.notify_decision.assert_not_awaited()
        context.knowledge_store_client.contribute_pattern.assert_awaited_once()
        [notify] = await _rejects(repo)
        assert notify.status == TaskStatus.PENDING
        assert notify.payload["delivery_key"] == decision_delivery_key(
            "e-1", 1, "promote"
        )
        stored = await repo.get_review_decision("e-1")
        assert stored is not None
        assert stored.notify_task_id == notify.id
        assert stored.applied is True
        assert stored.store_ref == "ks-1"

        # Delivering the notification completes the review.
        await queue.process_next()
        review_task = await repo.get_task("t-1")
        assert review_task is not None
        assert review_task.status == TaskStatus.COMPLETED

    @pytest.mark.asyncio
    async def test_failed_decision_write_leaves_nothing(
        self, repo: Repository, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def boom(*args: object) -> None:
            raise RuntimeError("audit insert failed")

        monkeypatch.setattr(repo, "_insert_decision_log", boom)
        with pytest.raises(RuntimeError):
            await review_staged_entry(
                ReviewPayload(entry_id="e-1"),
                self._context(repo, "promote"),
                task_id="t-1",
            )

        assert await _rejects(repo) == []
        assert await self._decision_rows(repo) == 0

    @pytest.mark.asyncio
    async def test_recovered_review_resumes_without_llm_rerun(
        self, repo: Repository
    ) -> None:
        first = self._context(repo, "reject")
        await review_staged_entry(ReviewPayload(entry_id="e-1"), first, task_id="t-1")

        # Crash after commit; the recovered run would have decided otherwise.
        second = self._context(repo, "promote")
        decision = await review_staged_entry(
            ReviewPayload(entry_id="e-1"), second, task_id="t-1"
        )

        assert decision.decision == DecisionType.REJECT
        second.llm_client.complete_json.assert_not_awaited()
        second.knowledge_store_client.contribute_pattern.assert_not_awaited()
        assert len(await _rejects(repo)) == 1
        assert await self._decision_rows(repo) == 1

    @pytest.mark.asyncio
    async def test_resume_applies_unapplied_promote_once(
        self, repo: Repository
    ) -> None:
        await repo.record_review_decision(
            "t-1",
            TestReviewNotifyFailure._decision().model_dump(mode="json"),
            {"entry_id": "e-1", "decision": "promote", "reason": "r", "confidence": 1},
            action=promote_action("e-1", 1, {"pattern": "p"}, "si", None),
        )
        context = self._context(repo, "reject")

        decision = await review_staged_entry(
            ReviewPayload(entry_id="e-1"), context, task_id="t-1"
        )
        await review_staged_entry(
            ReviewPayload(entry_id="e-1"), context, task_id="t-1"
        )

        assert decision.decision == DecisionType.PROMOTE
        context.llm_client.complete_json.assert_not_awaited()
        context.knowledge_store_client.contribute_pattern.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_second_decision_for_entry_is_refused(
        self, repo: Repository
    ) -> None:
        base = TestReviewNotifyFailure._decision().model_dump(mode="json")
        payload = {"entry_id": "e-1", "decision": "promote", "reason": "r"}
        first = await repo.record_review_decision("t-1", base, payload)
        second = await repo.record_review_decision(
            "t-2", {**base, "decision": "reject"}, {**payload, "decision": "reject"}
        )

        assert second == first
        assert await self._decision_rows(repo) == 1
        # Recording never makes delivery eligible on its own.
        assert await _rejects(repo) == []

    @pytest.mark.asyncio
    async def test_dlq_retry_of_notify_repoints_decision(
        self, repo: Repository
    ) -> None:
        recorded = await repo.record_review_decision(
            "t-1",
            TestReviewNotifyFailure._decision().model_dump(mode="json"),
            {"entry_id": "e-1", "decision": "promote", "reason": "r", "confidence": 1},
        )
        stored = await repo.finalize_review_decision(recorded.decision_id, "t-1")
        assert stored.notify_task_id is not None
        notify = await repo.get_task(stored.notify_task_id)
        assert notify is not None
        await repo.move_to_dlq(notify, "bridge down")
        [entry] = await repo.get_dlq_entries()

        new_id = await repo.retry_from_dlq(entry.id)

        refreshed = await repo.get_review_decision("e-1")
        assert refreshed is not None
        assert refreshed.notify_task_id == new_id

    @pytest.mark.asyncio
    async def test_notify_task_sends_stored_delivery_key(self) -> None:
        bridge = AsyncMock()
        bridge.notify_decision = AsyncMock(return_value=True)
        payload = {
            "entry_id": "e-1",
            "decision": "reject",
            "reason": "r",
            "confidence": 1.0,
            "delivery_key": "k-1",
        }

        await deliver_decision(payload, bridge)

        assert bridge.notify_decision.await_args.kwargs == {"idempotency_key": "k-1"}


class TestKeyNormalisation:
    """Normalisation and collision resistance of the key."""

    @staticmethod
    def _key(entry_id: str, content: dict[str, Any], source: str) -> str:
        return review_dedupe_key(
            StagedLearningPayload(entry_id=entry_id, content=content, source=source)
        )

    def test_int_and_padded_str_ids_match(self) -> None:
        assert self._key("e", {"id": 42}, "s") == self._key("e", {"id": " 42 "}, "s")

    def test_bool_id_falls_back(self) -> None:
        assert self._key("e-1", {"id": True}, "s") == json.dumps(["s", "entry", "e-1"])

    def test_source_normalised(self) -> None:
        assert self._key("e", {"id": "x"}, " Session-Intelligence ") == self._key(
            "e", {"id": "x"}, "session-intelligence"
        )

    def test_blank_source_defaults(self) -> None:
        assert self._key("e", {"id": "x"}, "  ") == self._key(
            "e", {"id": "x"}, "session-intelligence"
        )

    def test_entry_id_stripped(self) -> None:
        assert self._key(" e-1 ", {}, "s") == self._key("e-1", {}, "s")

    def test_delimiter_collision_is_impossible(self) -> None:
        first = self._key("ignored", {"id": "x:entry:y"}, "s")
        second = self._key("y", {"pattern": "a"}, "s:learning:x")
        assert first != second
