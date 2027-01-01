"""Tests for learning.staged review deduplication."""

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from knowledge_curator.config import Settings
from knowledge_curator.core.queue import TaskQueue
from knowledge_curator.database.repository import Repository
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
        assert review_dedupe_key(payload) == "src:learning:learn_abc"

    @pytest.mark.parametrize("content", [{}, {"id": ""}, {"id": 5}, {"id": None}])
    def test_falls_back_to_entry_id(self, content: dict[str, Any]) -> None:
        payload = StagedLearningPayload(entry_id="e-1", content=content, source="src")
        assert review_dedupe_key(payload) == "src:entry:e-1"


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


class TestClaimReviewKey:
    """Tests for Repository.claim_review_key."""

    @pytest.mark.asyncio
    async def test_first_claim_none_second_returns_first_id(
        self, repo: Repository
    ) -> None:
        assert await repo.claim_review_key("k", "task-1") is None
        assert await repo.claim_review_key("k", "task-2") == "task-1"

    @pytest.mark.asyncio
    async def test_key_persists_across_reconnect(self, tmp_path: Path) -> None:
        db_path = tmp_path / "persist.db"
        first = Repository(db_path)
        await first.connect()
        assert await first.claim_review_key("k", "task-1") is None
        await first.close()

        second = Repository(db_path)
        await second.connect()
        try:
            assert await second.claim_review_key("k", "task-2") == "task-1"
        finally:
            await second.close()
