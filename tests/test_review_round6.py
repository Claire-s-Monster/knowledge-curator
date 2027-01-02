"""PR #14 round 6: shared decisions, superseded revisions, lease timing,
v2 lease takeover, fencing across external calls, legacy store lookup."""

import asyncio
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest

from knowledge_curator.clients import KnowledgeStoreClient, StagedEntry
from knowledge_curator.clients.knowledge_store import (
    IncompleteLookupError,
    KnowledgeStoreToolError,
)
from knowledge_curator.config import Settings
from knowledge_curator.core.models import QueuedTask, TaskPriority, TaskStatus, TaskType
from knowledge_curator.core.queue import TaskQueue
from knowledge_curator.core.store_actions import content_fingerprint
from knowledge_curator.database.repository import Fence, LeaseLostError, Repository
from knowledge_curator.llm.client import LLMUsage
from knowledge_curator.tasks.notify import deliver_decision
from knowledge_curator.tasks.review import (
    ReviewContext,
    ReviewPayload,
    ReviewSupersededError,
    review_staged_entry,
)
from knowledge_curator.webhooks.handlers import WebhookHandlers
from knowledge_curator.webhooks.models import WebhookEvent, WebhookEventType

CONTENT = {"pattern": "p", "solution": "s"}
PROMOTE = {"decision": "promote", "confidence": 0.9, "reason": "useful"}
REJECT = {"decision": "reject", "confidence": 1.0, "reason": "weak"}


class FakeStore:
    """Knowledge store double recording creates by source_session."""

    def __init__(self) -> None:
        self.creates: list[dict[str, Any]] = []
        self.entries: dict[str, str | None] = {}
        self.on_create: Any = None

    async def search_similar(self, **kwargs: Any) -> list[Any]:
        return []

    async def find_entry_by_source_session(self, marker: str) -> str | None:
        return next((k for k, v in self.entries.items() if v == marker), None)

    async def contribute_pattern(
        self, document: str, metadata: dict[str, Any], project_id: Any = None
    ) -> str | None:
        self.creates.append({"document": document, "metadata": metadata})
        pattern_id = f"ks-{len(self.entries) + 1}"
        self.entries[pattern_id] = metadata.get("source_session")
        if self.on_create is not None:
            await self.on_create()
        return pattern_id


@pytest.fixture
async def repo(tmp_path: Path) -> Repository:
    """Repository backed by a temp database."""
    repository = Repository(tmp_path / "r6.db")
    await repository.connect()
    yield repository
    await repository.close()


@pytest.fixture
def queue(repo: Repository, tmp_path: Path) -> TaskQueue:
    """Task queue over the temp repository."""
    return TaskQueue(repo, Settings(db_path=tmp_path / "r6.db", log_level="DEBUG"))


def _context(
    repo: Repository,
    store: FakeStore,
    llm_result: dict[str, Any],
    entry: StagedEntry | None = None,
) -> ReviewContext:
    llm = AsyncMock()
    usage = LLMUsage(input_tokens=1, output_tokens=1, total_tokens=2, cost_usd=0)
    llm.complete_json = AsyncMock(return_value=(llm_result, usage))
    bridge = AsyncMock()
    bridge.get_staged_entry = AsyncMock(
        return_value=entry
        or StagedEntry(id="e-1", source="session-intelligence", content=CONTENT)
    )
    bridge.notify_decision = AsyncMock(return_value=True)
    return ReviewContext(
        settings=Settings(log_level="DEBUG"),
        llm_client=llm,
        knowledge_store_client=store,  # type: ignore[arg-type]
        bridge_client=bridge,
        repository=repo,
    )


def _wire(queue: TaskQueue, context: ReviewContext) -> None:
    async def review(task: QueuedTask) -> None:
        await review_staged_entry(
            ReviewPayload(**task.payload), context, task.id, queue.fence
        )

    async def notify(task: QueuedTask) -> None:
        await deliver_decision(task.payload, context.bridge_client)

    queue.register_handler(TaskType.REVIEW_STAGED, review)
    queue.register_handler(TaskType.NOTIFY_DECISION, notify)


async def _enqueue_review(
    repo: Repository, task_id: str, payload: dict[str, Any]
) -> None:
    await repo.enqueue_task(
        QueuedTask(
            id=task_id,
            task_type=TaskType.REVIEW_STAGED,
            priority=TaskPriority.HIGH,
            payload=payload,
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


def _staged(content: dict[str, Any]) -> WebhookEvent:
    return WebhookEvent(
        event_type=WebhookEventType.LEARNING_STAGED,
        payload={"entry_id": "e-1", "content": content, "revision": 1},
        timestamp=datetime.now(UTC),
        webhook_id="wh-r6",
    )


class TestSharedDecision:
    """MEDIUM repository.py:1433: a second review never strands the first."""

    @pytest.mark.asyncio
    async def test_both_reviews_complete_with_the_single_notify(
        self, repo: Repository, queue: TaskQueue
    ) -> None:
        handlers = WebhookHandlers(queue)
        # Without and with content.id: different claim keys, same revision.
        first = await handlers.handle_event(_staged(dict(CONTENT)))
        second = await handlers.handle_event(_staged({"id": "learn_1", **CONTENT}))
        assert not second.duplicate
        assert first.task_id is not None
        assert second.task_id is not None
        context = _context(repo, FakeStore(), REJECT)
        _wire(queue, context)

        await queue.process_next()  # first review: decides, queues the notify
        await queue.process_next()  # second review: resumes the same decision
        for task_id in (first.task_id, second.task_id):
            task = await repo.get_task(task_id)
            assert task is not None
            assert task.status == TaskStatus.AWAITING_DELIVERY

        while await queue.process_next():
            pass

        for task_id in (first.task_id, second.task_id):
            task = await repo.get_task(task_id)
            assert task is not None
            assert task.status == TaskStatus.COMPLETED
        assert len(await _notifies(repo)) == 1
        context.bridge_client.notify_decision.assert_awaited_once()
        context.llm_client.complete_json.assert_awaited_once()


class TestSupersededRevision:
    """MEDIUM review.py:120: a delayed task never applies another revision."""

    async def _run(
        self, repo: Repository, queue: TaskQueue, entry: StagedEntry, content: Any
    ) -> tuple[ReviewContext, FakeStore]:
        store = FakeStore()
        context = _context(repo, store, PROMOTE, entry)
        _wire(queue, context)
        payload: dict[str, Any] = {"entry_id": "e-1", "revision": 1}
        if content is not None:
            payload["content"] = content
        await _enqueue_review(repo, "r-1", payload)
        while await queue.process_next():
            pass
        return context, store

    async def _assert_superseded(
        self, repo: Repository, context: ReviewContext, store: FakeStore
    ) -> None:
        task = await repo.get_task("r-1")
        assert task is not None
        assert task.status == TaskStatus.FAILED
        assert task.error_message is not None
        assert task.error_message.startswith("superseded:")
        assert task.retry_count == 0
        assert await repo.get_dlq_count() == 0
        assert store.creates == []
        assert await _notifies(repo) == []
        assert await repo.get_review_decision("e-1") is None
        context.llm_client.complete_json.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_reported_revision_mismatch_aborts(
        self, repo: Repository, queue: TaskQueue
    ) -> None:
        entry = StagedEntry(
            id="e-1", source="session-intelligence", content=CONTENT, revision=2
        )
        context, store = await self._run(repo, queue, entry, CONTENT)
        await self._assert_superseded(repo, context, store)

    @pytest.mark.asyncio
    async def test_changed_content_aborts_without_bridge_revision(
        self, repo: Repository, queue: TaskQueue
    ) -> None:
        entry = StagedEntry(
            id="e-1",
            source="session-intelligence",
            content={"pattern": "p", "solution": "rewritten for revision 2"},
        )
        context, store = await self._run(repo, queue, entry, CONTENT)
        await self._assert_superseded(repo, context, store)

    @pytest.mark.asyncio
    async def test_usage_counters_do_not_count_as_a_new_revision(
        self, repo: Repository, queue: TaskQueue
    ) -> None:
        entry = StagedEntry(
            id="e-1",
            source="session-intelligence",
            content={**CONTENT, "id": "learn_1", "success_count": 7},
        )
        _, store = await self._run(
            repo, queue, entry, {**CONTENT, "id": "learn_1", "success_count": 1}
        )
        assert len(store.creates) == 1
        task = await repo.get_task("r-1")
        assert task is not None
        assert task.status == TaskStatus.COMPLETED

    @pytest.mark.asyncio
    async def test_direct_review_raises_superseded(self, repo: Repository) -> None:
        entry = StagedEntry(
            id="e-1", source="session-intelligence", content=CONTENT, revision=3
        )
        context = _context(repo, FakeStore(), PROMOTE, entry)
        context.repository = None
        with pytest.raises(ReviewSupersededError):
            await review_staged_entry(ReviewPayload(entry_id="e-1"), context)
        context.bridge_client.notify_decision.assert_not_awaited()


class TestRenewalClock:
    """M1: renewal samples the clock inside the write transaction."""

    @pytest.mark.asyncio
    async def test_lease_expiring_during_the_wait_is_not_revived(
        self, repo: Repository
    ) -> None:
        generation = await repo.acquire_worker_lease("a", 0.2)
        assert generation is not None
        fence = Fence("a", generation)
        release = asyncio.Event()

        async def hold_connection() -> None:
            async with repo._lock:
                await release.wait()

        holder = asyncio.create_task(hold_connection())
        await asyncio.sleep(0)
        renewal = asyncio.create_task(repo.renew_worker_lease(fence, 60))
        await asyncio.sleep(0.4)  # the lease expires while renewal waits
        release.set()
        await holder

        assert await renewal is False
        assert await repo.acquire_worker_lease("b", 60) is not None


class TestV2LeaseTakeover:
    """F8: a migrated (empty-host) lease counts as local under the flock."""

    async def _insert_v2_lease(self, repo: Repository) -> None:
        await repo.conn.execute(
            "INSERT INTO worker_lease (name, owner, expires_at, generation, host) "
            "VALUES ('task_queue', 'pre-upgrade', ?, 3, '')",
            (time.time() + 3600,),
        )
        await repo.conn.commit()

    @pytest.mark.asyncio
    async def test_empty_host_lease_taken_over_with_the_lock(
        self, repo: Repository
    ) -> None:
        await self._insert_v2_lease(repo)
        generation = await repo.acquire_worker_lease(
            "new", 60, host="this-host", local_takeover=True
        )
        assert generation == 4

    @pytest.mark.asyncio
    async def test_empty_host_lease_respected_without_the_lock(
        self, repo: Repository
    ) -> None:
        await self._insert_v2_lease(repo)
        assert (
            await repo.acquire_worker_lease("new", 60, host="this-host") is None
        )


class TestFencingAcrossExternalCalls:
    """N2: a stale generation writes nothing after an external call."""

    @pytest.mark.asyncio
    async def test_stale_fence_never_starts_the_store_action(
        self, repo: Repository
    ) -> None:
        store = FakeStore()
        context = _context(repo, store, PROMOTE)
        await repo.record_review_decision(
            "r-1",
            {
                "entry_id": "e-1",
                **PROMOTE,
                "model_used": "m",
                "tokens_input": 0,
                "tokens_output": 0,
            },
            {"entry_id": "e-1", "decision": "promote"},
            action={
                "kind": "promote",
                "entry_id": "e-1",
                "operation_id": "op",
                "document": "d",
                "metadata": {"source_session": "curator-op:op"},
            },
        )
        with pytest.raises(LeaseLostError):
            await review_staged_entry(
                ReviewPayload(entry_id="e-1"), context, "r-1", Fence("ghost", 9)
            )
        assert store.creates == []

    @pytest.mark.asyncio
    async def test_lease_lost_during_store_call_writes_nothing(
        self, repo: Repository, queue: TaskQueue
    ) -> None:
        store = FakeStore()
        context = _context(repo, store, PROMOTE)
        _wire(queue, context)
        await _enqueue_review(repo, "r-1", {"entry_id": "e-1"})
        assert await queue.acquire_lease()
        fence = queue.fence
        assert fence is not None

        async def steal_lease() -> None:
            store.on_create = None
            await repo.release_worker_lease(fence.owner)
            assert await repo.acquire_worker_lease("other", 60) is not None

        store.on_create = steal_lease
        with pytest.raises(LeaseLostError):
            await queue.process_next()

        stored = await repo.get_review_decision("e-1")
        assert stored is not None
        assert stored.applied is False
        assert await _notifies(repo) == []
        # The new owner's retry finds the marked entry: still one create.
        other = Fence("other", fence.generation + 1)
        await review_staged_entry(ReviewPayload(entry_id="e-1"), context, "r-1", other)
        assert len(store.creates) == 1


def _listed(*rows: dict[str, Any]) -> dict[str, Any]:
    return {"entries": list(rows)}


def _fillers(count: int, start: int = 0) -> list[dict[str, Any]]:
    """Same-title rows with a different solution (never an exact match)."""
    return [
        {"id": f"f-{i}", "problem_pattern": "t", "solution": "other"}
        for i in range(start, start + count)
    ]


class TestLegacyStoreLookup:
    """KnowledgeStoreClient.find_entries_by_content exhaustive semantics."""

    @pytest.mark.asyncio
    async def test_only_exact_title_and_solution_match(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = KnowledgeStoreClient()
        near = _listed({"id": "near", "problem_pattern": "t", "solution": "x"})
        searched = {
            "results": [
                {"entry": {"id": "ks-3", "problem_pattern": "t", "solution": "s"}}
            ]
        }
        execute = AsyncMock(
            side_effect=[near, _listed(), searched, near, _listed(), searched]
        )
        monkeypatch.setattr(client, "_execute_tool", execute)

        assert await client.find_entries_by_content("t", "s") == {"ks-3": "active"}
        assert await client.find_entries_by_content("t", "other") == {}

    @pytest.mark.asyncio
    async def test_entries_in_any_status_match(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """r8 MEDIUM review.py:633: an archived original is still a promotion."""
        client = KnowledgeStoreClient()
        statuses = ("archived", "deleted", "obsolete", "superseded")
        listed = _listed(
            *(
                {"id": f"ks-{s}", "problem_pattern": "t", "solution": "s", "status": s}
                for s in statuses
            )
        )
        execute = AsyncMock(side_effect=[listed, _listed(), {"results": []}])
        monkeypatch.setattr(client, "_execute_tool", execute)

        assert await client.find_entries_by_content("t", "s") == {
            f"ks-{s}": s for s in statuses
        }

    @pytest.mark.asyncio
    async def test_match_behind_a_full_page_is_found(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """r8 MEDIUM knowledge_store.py:489: paging runs to an empty page."""
        client = KnowledgeStoreClient()
        target = {"id": "ks-t", "problem_pattern": "t", "solution": "s"}
        execute = AsyncMock(
            side_effect=[
                _listed(*_fillers(50)),
                _listed(target),
                _listed(),
                {"results": []},
            ]
        )
        monkeypatch.setattr(client, "_execute_tool", execute)

        assert await client.find_entries_by_content("t", "s") == {"ks-t": "active"}
        offsets = [c.args[1]["offset"] for c in execute.await_args_list[:3]]
        assert offsets == [0, 50, 51]

    @pytest.mark.asyncio
    async def test_search_failure_propagates(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = KnowledgeStoreClient()
        execute = AsyncMock(side_effect=[_listed(), RuntimeError("down")])
        monkeypatch.setattr(client, "_execute_tool", execute)

        with pytest.raises(RuntimeError, match="down"):
            await client.find_entries_by_content("t", "s")

    @pytest.mark.asyncio
    async def test_ignored_offset_is_incomplete(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = KnowledgeStoreClient()
        page = _listed(*_fillers(3))
        monkeypatch.setattr(client, "_execute_tool", AsyncMock(return_value=page))

        with pytest.raises(IncompleteLookupError, match="repeated"):
            await client.find_entries_by_content("t", "s")

    @pytest.mark.asyncio
    async def test_page_cap_is_incomplete(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = KnowledgeStoreClient()
        pages = [_listed(*_fillers(50, start=50 * n)) for n in range(25)]
        monkeypatch.setattr(client, "_execute_tool", AsyncMock(side_effect=pages))

        with pytest.raises(IncompleteLookupError, match="pages"):
            await client.find_entries_by_content("t", "s")

    @pytest.mark.asyncio
    async def test_missing_entries_list_is_an_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = KnowledgeStoreClient()
        monkeypatch.setattr(client, "_execute_tool", AsyncMock(return_value={}))

        with pytest.raises(KnowledgeStoreToolError, match="entries"):
            await client.find_entries_by_content("t", "s")


def _mcp(body: Any, *, is_error: bool = False) -> dict[str, Any]:
    text = body if isinstance(body, str) else json.dumps(body)
    return {"content": [{"type": "text", "text": text}], "isError": is_error}


class TestToolErrors:
    """r8 LOW knowledge_store.py:195: a tool error is never an empty result."""

    @pytest.mark.parametrize(
        "result",
        [
            _mcp({"entries": []}, is_error=True),
            _mcp("Tool execution failed: boom", is_error=True),
            _mcp({"error": {"code": -1, "message": "boom"}}),
            _mcp({"status": "error", "message": "boom"}),
            _mcp(["not", "an", "object"]),
        ],
    )
    @pytest.mark.asyncio
    async def test_structured_errors_raise(
        self, monkeypatch: pytest.MonkeyPatch, result: dict[str, Any]
    ) -> None:
        client = KnowledgeStoreClient()
        monkeypatch.setattr(client, "_call_mcp", AsyncMock(return_value=result))

        with pytest.raises(KnowledgeStoreToolError):
            await client.find_entry_by_source_session("curator-op:abc")
        with pytest.raises(KnowledgeStoreToolError):
            await client.find_entries_by_content("t", "s")
        with pytest.raises(KnowledgeStoreToolError):
            await client.search("t")

    @pytest.mark.asyncio
    async def test_clean_body_parses(self, monkeypatch: pytest.MonkeyPatch) -> None:
        client = KnowledgeStoreClient()
        monkeypatch.setattr(
            client,
            "_call_mcp",
            AsyncMock(return_value=_mcp({"entry_id": "ks-1", "error": None})),
        )

        assert await client.add_entry("t", "s") == "ks-1"


class TestFingerprintStability:
    """r7 MEDIUM store_actions.py:107: only semantic changes supersede."""

    SNAPSHOT = {
        **CONTENT,
        "type": "debugging",
        "tags": ["a", "b"],
        "context": {"tool": "pixi", "os": "linux"},
    }

    def test_reordered_or_volatile_context_keeps_the_fingerprint(self) -> None:
        fetched = {
            "tags": ["b", "a", "a"],
            "context": {"os": "linux", "tool": "pixi", "last_used": "2027-01-01"},
            "type": "debugging",
            "solution": "s",
            "pattern": "p",
            "success_count": 4,
        }
        assert content_fingerprint(fetched) == content_fingerprint(self.SNAPSHOT)

    def test_changed_title_or_content_changes_the_fingerprint(self) -> None:
        base = content_fingerprint(self.SNAPSHOT)
        assert content_fingerprint({**self.SNAPSHOT, "pattern": "p2"}) != base
        assert content_fingerprint({**self.SNAPSHOT, "solution": "s2"}) != base
        assert content_fingerprint({**self.SNAPSHOT, "tags": ["a", "c"]}) != base

    @pytest.mark.asyncio
    async def test_reordered_context_review_is_not_superseded(
        self, repo: Repository, queue: TaskQueue
    ) -> None:
        entry = StagedEntry(
            id="e-1",
            source="session-intelligence",
            content={**self.SNAPSHOT, "context": {"os": "linux", "tool": "pixi"}},
        )
        _, store = await TestSupersededRevision()._run(
            repo, queue, entry, self.SNAPSHOT
        )
        assert len(store.creates) == 1
        task = await repo.get_task("r-1")
        assert task is not None
        assert task.status == TaskStatus.COMPLETED

    @pytest.mark.asyncio
    async def test_changed_title_review_is_superseded(
        self, repo: Repository, queue: TaskQueue
    ) -> None:
        entry = StagedEntry(
            id="e-1",
            source="session-intelligence",
            content={**self.SNAPSHOT, "pattern": "retitled"},
        )
        suite = TestSupersededRevision()
        context, store = await suite._run(repo, queue, entry, self.SNAPSHOT)
        await suite._assert_superseded(repo, context, store)


class TestReopenWithoutSnapshot:
    """Residual (knowledge-bridge#21): no snapshot and no bridge revision."""

    @pytest.mark.asyncio
    async def test_current_content_is_reviewed_under_the_queued_revision(
        self, repo: Repository, queue: TaskQueue
    ) -> None:
        entry = StagedEntry(
            id="e-1",
            source="session-intelligence",
            content={"pattern": "p", "solution": "rewritten"},
        )
        _, store = await TestSupersededRevision()._run(repo, queue, entry, None)
        # Pinned current behaviour: not detectable without `revision`.
        assert len(store.creates) == 1
        assert "rewritten" in store.creates[0]["document"]
        stored = await repo.get_review_decision("e-1")
        assert stored is not None
        assert stored.revision == 1
