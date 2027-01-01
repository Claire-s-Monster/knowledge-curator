"""Tests for learning.staged review deduplication."""

import asyncio
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from loguru import logger

from knowledge_curator.config import Settings
from knowledge_curator.core.models import (
    QueuedTask,
    TaskPriority,
    TaskStatus,
    TaskType,
)
from knowledge_curator.core.queue import TaskQueue
from knowledge_curator.database.repository import Repository
from knowledge_curator.webhooks.handlers import (
    DUPLICATE_REJECT_FAILED_EVENT,
    REJECT_NOTIFY_ATTEMPTS,
    HandleResult,
    WebhookHandlers,
    review_dedupe_key,
)
from knowledge_curator.webhooks.models import (
    StagedLearningPayload,
    WebhookEvent,
    WebhookEventType,
)


@pytest.fixture
async def repo(tmp_path: Path) -> Repository:
    """Repository backed by a temp database."""
    repository = Repository(tmp_path / "dedupe.db")
    await repository.connect()
    yield repository
    await repository.close()


@pytest.fixture
def handlers(repo: Repository, tmp_path: Path) -> WebhookHandlers:
    """Webhook handlers wired to a real queue."""
    settings = Settings(db_path=tmp_path / "dedupe.db", log_level="DEBUG")
    return WebhookHandlers(TaskQueue(repo, settings))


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


async def _task_count(repo: Repository) -> int:
    cursor = await repo.conn.execute("SELECT COUNT(*) FROM task_queue")
    row = await cursor.fetchone()
    return row[0]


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


def _task(task_id: str, entry_id: str = "e-1", source: str = "src") -> QueuedTask:
    return QueuedTask(
        id=task_id,
        task_type=TaskType.REVIEW_STAGED,
        priority=TaskPriority.HIGH,
        payload={"entry_id": entry_id, "content": {"id": "learn_1"}, "source": source},
        status=TaskStatus.PENDING,
        created_at=datetime.now(UTC),
    )


async def _claim_rows(repo: Repository) -> dict[str, str]:
    cursor = await repo.conn.execute("SELECT dedupe_key, task_id FROM review_dedupe")
    return {row[0]: row[1] for row in await cursor.fetchall()}


class TestEnqueueReviewIfNew:
    """Tests for Repository.enqueue_review_if_new."""

    @pytest.mark.asyncio
    async def test_first_none_second_returns_first_id(self, repo: Repository) -> None:
        assert await repo.enqueue_review_if_new("k", _task("task-1")) is None
        assert await repo.enqueue_review_if_new("k", _task("task-2")) == "task-1"
        assert await _task_count(repo) == 1

    @pytest.mark.asyncio
    async def test_key_persists_across_reconnect(self, tmp_path: Path) -> None:
        db_path = tmp_path / "persist.db"
        first = Repository(db_path)
        await first.connect()
        assert await first.enqueue_review_if_new("k", _task("task-1")) is None
        await first.close()

        second = Repository(db_path)
        await second.connect()
        try:
            assert await second.enqueue_review_if_new("k", _task("task-2")) == "task-1"
        finally:
            await second.close()

    @pytest.mark.asyncio
    async def test_failed_task_insert_leaves_no_claim(
        self,
        handlers: WebhookHandlers,
        repo: Repository,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        async def boom(task: QueuedTask, dedupe_key: str | None = None) -> int:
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
    async def test_dedupe_failure_keeps_other_callers_pending_write(
        self, repo: Repository
    ) -> None:
        # Another caller has an uncommitted write on the shared connection.
        await repo.conn.execute(
            "INSERT INTO cost_log "
            "(date, model, tokens_input, tokens_output, estimated_cost_usd, "
            "task_count) VALUES ('2026-01-01', 'm', 1, 1, 0.1, 1)"
        )
        await repo.enqueue_task(_task("clash"))  # commits the write above

        await repo.conn.execute(
            "INSERT INTO cost_log "
            "(date, model, tokens_input, tokens_output, estimated_cost_usd, "
            "task_count) VALUES ('2026-01-02', 'm', 1, 1, 0.1, 1)"
        )
        # Primary-key clash makes the claim+task statement fail.
        with pytest.raises(sqlite3.IntegrityError):
            await repo.enqueue_review_if_new("k", _task("clash"))
        await repo.conn.commit()

        cursor = await repo.conn.execute("SELECT COUNT(*) FROM cost_log")
        row = await cursor.fetchone()
        assert row[0] == 2
        assert await _claim_rows(repo) == {}

    @pytest.mark.asyncio
    async def test_cancel_mid_claim_leaves_no_orphan_claim(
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
        caller = asyncio.create_task(repo.enqueue_review_if_new("k", _task("task-1")))
        await reached.wait()
        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller
        monkeypatch.undo()

        # A later commit by another caller persists claim and task together.
        await repo.enqueue_task(_task("other", entry_id="e-9"))
        claims = await _claim_rows(repo)
        for task_id in claims.values():
            assert await repo.get_task(task_id) is not None
        assert await repo.enqueue_review_if_new("k", _task("task-2")) in (
            "task-1",
            None,
        )
        assert len(await _claim_rows(repo)) == 1


class TestDuplicateNotification:
    """Re-staged duplicates get a rejection at the bridge."""

    @pytest.fixture(autouse=True)
    def no_backoff(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "knowledge_curator.webhooks.handlers.REJECT_NOTIFY_BACKOFF_SECONDS", 0
        )

    @pytest.fixture
    def bridge(self) -> AsyncMock:
        client = AsyncMock()
        client.notify_decision = AsyncMock(return_value=True)
        return client

    @pytest.fixture
    def notifying(
        self, repo: Repository, tmp_path: Path, bridge: AsyncMock
    ) -> WebhookHandlers:
        settings = Settings(db_path=tmp_path / "dedupe.db", log_level="DEBUG")
        return WebhookHandlers(TaskQueue(repo, settings), bridge_client=bridge)

    @pytest.mark.asyncio
    async def test_different_entry_id_notifies_rejection(
        self, notifying: WebhookHandlers, bridge: AsyncMock
    ) -> None:
        await notifying.handle_event(_event("e-1", {"id": "learn_1"}))
        second = await notifying.handle_event(_event("e-2", {"id": "learn_1"}))

        assert second.duplicate is True
        bridge.notify_decision.assert_awaited_once()
        decision = bridge.notify_decision.await_args.args[0]
        assert decision.entry_id == "e-2"
        assert decision.decision == "reject"
        assert decision.reason == "duplicate of staged entry e-1 (learning learn_1)"

    @pytest.mark.asyncio
    async def test_same_entry_id_does_not_notify(
        self, notifying: WebhookHandlers, bridge: AsyncMock
    ) -> None:
        await notifying.handle_event(_event("e-1", {"id": "learn_1"}))
        second = await notifying.handle_event(_event("e-1", {"id": "learn_1"}))

        assert second.duplicate is True
        bridge.notify_decision.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_notify_exception_still_duplicate(
        self, notifying: WebhookHandlers, bridge: AsyncMock
    ) -> None:
        bridge.notify_decision.side_effect = RuntimeError("bridge down")
        await notifying.handle_event(_event("e-1", {"id": "learn_1"}))
        second = await notifying.handle_event(_event("e-2", {"id": "learn_1"}))

        assert second.duplicate is True
        assert bridge.notify_decision.await_count == REJECT_NOTIFY_ATTEMPTS

    @pytest.mark.asyncio
    async def test_reject_retried_until_success(
        self, notifying: WebhookHandlers, bridge: AsyncMock
    ) -> None:
        bridge.notify_decision.side_effect = [False, RuntimeError("x"), True]
        await notifying.handle_event(_event("e-1", {"id": "learn_1"}))
        second = await notifying.handle_event(_event("e-2", {"id": "learn_1"}))

        assert second.duplicate is True
        assert bridge.notify_decision.await_count == 3

    @pytest.mark.asyncio
    async def test_reject_exhausted_logs_stable_event(
        self, notifying: WebhookHandlers, bridge: AsyncMock
    ) -> None:
        bridge.notify_decision.return_value = False
        messages: list[str] = []
        sink_id = logger.add(lambda m: messages.append(str(m)), level="WARNING")
        try:
            await notifying.handle_event(_event("e-1", {"id": "learn_1"}))
            second = await notifying.handle_event(_event("e-2", {"id": "learn_1"}))
        finally:
            logger.remove(sink_id)

        assert second.duplicate is True
        assert bridge.notify_decision.await_count == REJECT_NOTIFY_ATTEMPTS
        assert any(DUPLICATE_REJECT_FAILED_EVENT in m for m in messages)

    @pytest.mark.asyncio
    async def test_dlq_original_redelivery_not_rejected(
        self,
        notifying: WebhookHandlers,
        repo: Repository,
        bridge: AsyncMock,
    ) -> None:
        first = await notifying.handle_event(_event("e-1", {"id": "learn_1"}))
        task = await repo.get_task(first.task_id)
        assert task is not None
        await repo.move_to_dlq(task, "boom")

        same = await notifying.handle_event(_event("e-1", {"id": "learn_1"}))
        assert same.duplicate is True
        bridge.notify_decision.assert_not_awaited()

        other = await notifying.handle_event(_event("e-2", {"id": "learn_1"}))
        assert other.duplicate is True
        decision = bridge.notify_decision.await_args.args[0]
        assert "duplicate of staged entry e-1" in decision.reason

    @pytest.mark.asyncio
    async def test_missing_original_task_reports_unknown(
        self, notifying: WebhookHandlers, repo: Repository, bridge: AsyncMock
    ) -> None:
        first = await notifying.handle_event(_event("e-1", {"id": "learn_1"}))
        await repo.conn.execute("DELETE FROM task_queue WHERE id = ?", (first.task_id,))
        await repo.conn.commit()

        await notifying.handle_event(_event("e-2", {"id": "learn_1"}))

        decision = bridge.notify_decision.await_args.args[0]
        assert "duplicate of staged entry unknown" in decision.reason

    @pytest.mark.asyncio
    async def test_without_bridge_client_duplicate_still_returned(
        self, handlers: WebhookHandlers
    ) -> None:
        await handlers.handle_event(_event("e-1", {"id": "learn_1"}))
        second = await handlers.handle_event(_event("e-2", {"id": "learn_1"}))

        assert second.duplicate is True


class TestDlqRetryKeepsClaim:
    """DLQ retry re-points the dedupe claim at the new task."""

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
        assert await repo.enqueue_review_if_new(
            json.dumps(["src", "learning", "learn_1"]), _task("task-x")
        ) == new_id


class TestBackfill:
    """Schema init claims keys for pre-existing live review tasks."""

    @pytest.mark.asyncio
    async def test_pending_review_task_gets_claim_and_init_is_idempotent(
        self, repo: Repository
    ) -> None:
        await repo.enqueue_task(_task("old-1", entry_id="e-1", source="Src"))
        done = _task("old-2", entry_id="e-2")
        done.status = TaskStatus.COMPLETED
        await repo.enqueue_task(done)
        assert await _claim_rows(repo) == {}

        await repo._init_schema()
        await repo._init_schema()

        assert await _claim_rows(repo) == {
            json.dumps(["src", "learning", "learn_1"]): "old-1"
        }

    @pytest.mark.asyncio
    async def test_processing_review_task_is_not_claimed(
        self, repo: Repository
    ) -> None:
        stranded = _task("old-3", entry_id="e-3")
        stranded.status = TaskStatus.PROCESSING
        await repo.enqueue_task(stranded)

        await repo._init_schema()

        assert await _claim_rows(repo) == {}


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
