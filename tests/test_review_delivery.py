"""Review state model: action before delivery, snapshots, idempotent store
writes and per-revision decisions (PR #14 round 5)."""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest

from knowledge_curator.clients import KnowledgeStoreClient, StagedEntry
from knowledge_curator.config import Settings
from knowledge_curator.core.models import QueuedTask, TaskPriority, TaskStatus, TaskType
from knowledge_curator.core.queue import TaskQueue
from knowledge_curator.database.repository import (
    Repository,
    decision_delivery_key,
    reject_notice_key,
)
from knowledge_curator.llm.client import LLMUsage
from knowledge_curator.tasks.notify import deliver_decision
from knowledge_curator.tasks.review import (
    ReviewContext,
    ReviewPayload,
    review_staged_entry,
)
from knowledge_curator.webhooks.handlers import WebhookHandlers
from knowledge_curator.webhooks.models import WebhookEvent, WebhookEventType

CONTENT = {"pattern": "original pattern", "solution": "original solution"}


class FakeStore:
    """Knowledge store double that records entries by source_session."""

    def __init__(self, fail_creates: int = 0) -> None:
        self.fail_creates = fail_creates
        self.creates: list[dict[str, Any]] = []
        self.entries: dict[str, str | None] = {}
        self.patterns: dict[str, dict[str, Any]] = {}
        self.update_ok = True
        self.updates: list[tuple[str, dict[str, Any]]] = []

    async def search_similar(self, **kwargs: Any) -> list[Any]:
        return []

    async def find_entry_by_source_session(self, marker: str) -> str | None:
        return next((k for k, v in self.entries.items() if v == marker), None)

    async def contribute_pattern(
        self, document: str, metadata: dict[str, Any], project_id: Any = None
    ) -> str | None:
        self.creates.append({"document": document, "metadata": metadata})
        if len(self.creates) <= self.fail_creates:
            return None
        pattern_id = f"ks-{len(self.entries) + 1}"
        self.entries[pattern_id] = metadata.get("source_session")
        return pattern_id

    async def get_pattern(self, pattern_id: str) -> dict[str, Any] | None:
        return self.patterns.get(pattern_id)

    async def update_pattern(self, pattern_id: str, updates: dict[str, Any]) -> bool:
        self.updates.append((pattern_id, updates))
        return self.update_ok


@pytest.fixture
async def repo(tmp_path: Path) -> Repository:
    """Repository backed by a temp database."""
    repository = Repository(tmp_path / "delivery.db")
    await repository.connect()
    yield repository
    await repository.close()


@pytest.fixture
def queue(repo: Repository, tmp_path: Path) -> TaskQueue:
    """Task queue over the temp repository."""
    return TaskQueue(
        repo, Settings(db_path=tmp_path / "delivery.db", log_level="DEBUG")
    )


def _context(
    repo: Repository,
    store: FakeStore,
    llm_result: dict[str, Any],
    content: dict[str, Any] | None = None,
) -> ReviewContext:
    llm = AsyncMock()
    usage = LLMUsage(input_tokens=1, output_tokens=1, total_tokens=2, cost_usd=0)
    llm.complete_json = AsyncMock(return_value=(llm_result, usage))
    bridge = AsyncMock()
    bridge.get_staged_entry = AsyncMock(
        return_value=StagedEntry(
            id="e-1", source="session-intelligence", content=content or CONTENT
        )
    )
    bridge.notify_decision = AsyncMock(return_value=True)
    return ReviewContext(
        settings=Settings(log_level="DEBUG"),
        llm_client=llm,
        knowledge_store_client=store,  # type: ignore[arg-type]
        bridge_client=bridge,
        repository=repo,
    )


PROMOTE = {"decision": "promote", "confidence": 0.9, "reason": "useful"}


def _wire(queue: TaskQueue, context: ReviewContext) -> None:
    async def review(task: QueuedTask) -> None:
        await review_staged_entry(
            ReviewPayload(**task.payload), context, task.id, queue.fence
        )

    async def notify(task: QueuedTask) -> None:
        await deliver_decision(task.payload, context.bridge_client)

    queue.register_handler(TaskType.REVIEW_STAGED, review)
    queue.register_handler(TaskType.NOTIFY_DECISION, notify)


async def _enqueue_review(repo: Repository, task_id: str, revision: int = 1) -> None:
    await repo.enqueue_task(
        QueuedTask(
            id=task_id,
            task_type=TaskType.REVIEW_STAGED,
            priority=TaskPriority.HIGH,
            payload={"entry_id": "e-1", "revision": revision},
            status=TaskStatus.PENDING,
            created_at=datetime.now(UTC),
        )
    )


async def _notifies(repo: Repository) -> list[dict[str, Any]]:
    cursor = await repo.conn.execute(
        "SELECT payload FROM task_queue WHERE task_type = ? UNION ALL "
        "SELECT payload FROM dead_letter_queue WHERE task_type = ?",
        (TaskType.NOTIFY_DECISION.value, TaskType.NOTIFY_DECISION.value),
    )
    return [json.loads(row[0]) for row in await cursor.fetchall()]


class TestActionBeforeDelivery:
    """R9 + HIGH review.py:121/191: delivery only after a successful action."""

    @pytest.mark.asyncio
    async def test_failed_promotion_is_retried_not_applied(
        self, repo: Repository, queue: TaskQueue
    ) -> None:
        store = FakeStore(fail_creates=1)
        _wire(queue, _context(repo, store, PROMOTE))
        await _enqueue_review(repo, "r-1")

        await queue.process_next()

        task = await repo.get_task("r-1")
        assert task is not None
        assert task.status == TaskStatus.PENDING
        assert task.retry_count == 1
        stored = await repo.get_review_decision("e-1")
        assert stored is not None
        assert stored.applied is False
        assert await _notifies(repo) == []

        await queue.process_next()

        task = await repo.get_task("r-1")
        assert task is not None
        assert task.status == TaskStatus.AWAITING_DELIVERY
        [notify] = await _notifies(repo)
        assert notify["decision"] == "promote"

    @pytest.mark.asyncio
    async def test_failed_merge_is_not_recorded_as_applied(
        self, repo: Repository, queue: TaskQueue
    ) -> None:
        store = FakeStore()
        store.patterns["ks-t"] = {"metadata": {"title": "t"}}
        store.update_ok = False
        merge = {
            "decision": "merge",
            "confidence": 0.8,
            "reason": "overlap",
            "merge_with": "ks-t",
            "merged_content": {"pattern": "merged"},
        }
        _wire(queue, _context(repo, store, merge))
        await _enqueue_review(repo, "r-1")

        await queue.process_next()

        stored = await repo.get_review_decision("e-1")
        assert stored is not None
        assert stored.applied is False
        assert stored.action is not None
        assert stored.action["target_id"] == "ks-t"
        assert await _notifies(repo) == []
        task = await repo.get_task("r-1")
        assert task is not None
        assert task.status == TaskStatus.PENDING

    @pytest.mark.asyncio
    async def test_exhausted_review_leaves_no_deliverable_notification(
        self, repo: Repository, queue: TaskQueue
    ) -> None:
        store = FakeStore(fail_creates=99)
        _wire(queue, _context(repo, store, PROMOTE))
        await _enqueue_review(repo, "r-1")

        while await queue.process_next():
            pass

        assert await repo.get_task("r-1") is None
        [dead] = await repo.get_dlq_entries()
        assert dead.task_type == TaskType.REVIEW_STAGED
        assert await _notifies(repo) == []

    @pytest.mark.asyncio
    async def test_reject_is_delivered_and_completes_review(
        self, repo: Repository, queue: TaskQueue
    ) -> None:
        context = _context(
            repo, FakeStore(), {"decision": "reject", "confidence": 1, "reason": "x"}
        )
        _wire(queue, context)
        await _enqueue_review(repo, "r-1")

        while await queue.process_next():
            pass

        task = await repo.get_task("r-1")
        assert task is not None
        assert task.status == TaskStatus.COMPLETED
        context.bridge_client.notify_decision.assert_awaited_once()


class TestDeadLetteredDelivery:
    """A review stays unresolved while its notification is dead-lettered."""

    @pytest.mark.asyncio
    async def test_review_completes_only_when_retried_notify_delivers(
        self, repo: Repository, queue: TaskQueue
    ) -> None:
        context = _context(repo, FakeStore(), PROMOTE)
        context.bridge_client.notify_decision = AsyncMock(return_value=False)
        _wire(queue, context)
        await _enqueue_review(repo, "r-1")

        while await queue.process_next():
            pass

        task = await repo.get_task("r-1")
        assert task is not None
        assert task.status == TaskStatus.AWAITING_DELIVERY
        [dead] = await repo.get_dlq_entries()
        assert dead.task_type == TaskType.NOTIFY_DECISION

        context.bridge_client.notify_decision = AsyncMock(return_value=True)
        assert await repo.retry_from_dlq(dead.id) is not None
        while await queue.process_next():
            pass

        task = await repo.get_task("r-1")
        assert task is not None
        assert task.status == TaskStatus.COMPLETED


class TestStoreLookup:
    """KnowledgeStoreClient.find_entry_by_source_session semantics."""

    @pytest.mark.asyncio
    async def test_lookup_rechecks_filter_client_side(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = KnowledgeStoreClient()
        page = {
            "entries": [
                {"id": "other", "source_session": "session-x"},
                {"id": "ks-7", "source_session": "curator-op:abc"},
            ]
        }
        execute = AsyncMock(side_effect=[page, page, {"entries": []}])
        monkeypatch.setattr(client, "_execute_tool", execute)

        assert await client.find_entry_by_source_session("curator-op:abc") == "ks-7"
        assert await client.find_entry_by_source_session("curator-op:zzz") is None
        params = execute.await_args.args[1]
        assert params["filters"] == {"source_session": "curator-op:zzz"}
        assert params["offset"] == 2  # paged to an empty page

    @pytest.mark.asyncio
    async def test_lookup_errors_propagate(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = KnowledgeStoreClient()
        monkeypatch.setattr(
            client, "_execute_tool", AsyncMock(side_effect=httpx.ConnectError("down"))
        )

        with pytest.raises(httpx.ConnectError):
            await client.find_entry_by_source_session("curator-op:abc")


class TestIdempotentStoreWrite:
    """MEDIUM review.py:169/166: no second create; apply from the snapshot."""

    @pytest.mark.asyncio
    async def test_crash_after_store_write_does_not_create_twice(
        self, repo: Repository, queue: TaskQueue, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = FakeStore()
        _wire(queue, _context(repo, store, PROMOTE))
        await _enqueue_review(repo, "r-1")
        real = repo.finalize_review_decision
        crashes = [RuntimeError("crash before applied_at commit")]

        async def crash_once(*args: Any, **kwargs: Any) -> Any:
            if crashes:
                raise crashes.pop()
            return await real(*args, **kwargs)

        monkeypatch.setattr(repo, "finalize_review_decision", crash_once)

        await queue.process_next()  # store accepted, finalize crashed
        await queue.process_next()  # retry finds the earlier entry

        assert len(store.creates) == 1
        stored = await repo.get_review_decision("e-1")
        assert stored is not None
        assert stored.applied is True
        assert stored.store_ref == "ks-1"
        assert len(await _notifies(repo)) == 1

    @pytest.mark.asyncio
    async def test_resume_applies_the_persisted_snapshot(
        self, repo: Repository, queue: TaskQueue
    ) -> None:
        store = FakeStore(fail_creates=1)
        context = _context(repo, store, PROMOTE)
        _wire(queue, context)
        await _enqueue_review(repo, "r-1")
        await queue.process_next()  # decided, store refused

        # The bridge entry changes (or vanishes from its listing) meanwhile.
        context.bridge_client.get_staged_entry.return_value = None
        await queue.process_next()

        context.bridge_client.get_staged_entry.assert_awaited_once()
        context.llm_client.complete_json.assert_awaited_once()
        first, second = store.creates
        assert second == first
        assert "original pattern" in second["document"]
        assert second["metadata"]["source_session"].startswith("curator-op:")


def _staged(entry_id: str, revision: int) -> WebhookEvent:
    return WebhookEvent(
        event_type=WebhookEventType.LEARNING_STAGED,
        payload={
            "entry_id": entry_id,
            "content": {"id": "learn_1"},
            "revision": revision,
        },
        timestamp=datetime.now(UTC),
        webhook_id="wh-rev",
    )


class TestDecisionRevisions:
    """MEDIUM repository.py:213: a reopened entry can be reviewed again."""

    @pytest.mark.asyncio
    async def test_new_revision_is_reviewed_again(
        self, repo: Repository, queue: TaskQueue
    ) -> None:
        handlers = WebhookHandlers(queue)
        first = await handlers.handle_event(_staged("e-1", 1))
        second = await handlers.handle_event(_staged("e-1", 2))
        again = await handlers.handle_event(_staged("e-1", 2))

        assert not first.duplicate
        assert not second.duplicate
        assert second.task_id != first.task_id
        assert again.duplicate
        assert again.task_id == second.task_id
        assert second.task_id is not None
        task = await repo.get_task(second.task_id)
        assert task is not None
        assert task.payload["revision"] == 2

    def test_reject_notice_key_is_per_revision(self) -> None:
        assert reject_notice_key("e-1") == json.dumps(["reject", "e-1"])
        assert reject_notice_key("e-1", 2) != reject_notice_key("e-1")

    @pytest.mark.asyncio
    async def test_revisions_keep_separate_decisions_and_keys(
        self, repo: Repository, queue: TaskQueue
    ) -> None:
        reject = {"decision": "reject", "confidence": 1, "reason": "weak"}
        _wire(queue, _context(repo, FakeStore(), reject))
        await _enqueue_review(repo, "r-1", revision=1)
        while await queue.process_next():
            pass
        _wire(queue, _context(repo, FakeStore(), PROMOTE))
        await _enqueue_review(repo, "r-2", revision=2)
        while await queue.process_next():
            pass

        first = await repo.get_review_decision("e-1", 1)
        second = await repo.get_review_decision("e-1", 2)
        assert first is not None
        assert second is not None
        assert first.review["decision"] == "reject"
        assert second.review["decision"] == "promote"
        keys = sorted(n["delivery_key"] for n in await _notifies(repo))
        assert keys == sorted(
            [
                decision_delivery_key("e-1", 1, "reject"),
                decision_delivery_key("e-1", 2, "promote"),
            ]
        )

    @pytest.mark.asyncio
    async def test_key_is_stable_across_dlq_retry_of_the_revision(
        self, repo: Repository, queue: TaskQueue
    ) -> None:
        store = FakeStore(fail_creates=99)
        context = _context(repo, store, PROMOTE)
        _wire(queue, context)
        await _enqueue_review(repo, "r-2", revision=2)
        while await queue.process_next():
            pass
        [dead] = await repo.get_dlq_entries()

        store.fail_creates = 0
        new_id = await repo.retry_from_dlq(dead.id)
        assert new_id is not None
        await queue.process_next()

        context.llm_client.complete_json.assert_awaited_once()
        [notify] = await _notifies(repo)
        assert notify["delivery_key"] == decision_delivery_key("e-1", 2, "promote")
        task = await repo.get_task(new_id)
        assert task is not None
        assert task.status == TaskStatus.AWAITING_DELIVERY
