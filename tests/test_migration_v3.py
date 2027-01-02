"""Schema v3: legacy notify reconciliation, v2 rebuild, N6 already_decided."""

import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest

from knowledge_curator.clients import (
    KnowledgeBridgeClient,
    KnowledgeStoreClient,
    StagedEntry,
)
from knowledge_curator.clients.knowledge_store import KnowledgeStoreToolError
from knowledge_curator.config import Settings
from knowledge_curator.core.models import (
    QueuedTask,
    TaskPriority,
    TaskStatus,
    TaskType,
)
from knowledge_curator.core.queue import TaskQueue
from knowledge_curator.core.store_actions import operation_marker
from knowledge_curator.database.repository import Repository, decision_delivery_key
from knowledge_curator.llm.client import LLMUsage
from knowledge_curator.tasks.notify import deliver_decision
from knowledge_curator.tasks.review import (
    ReviewContext,
    ReviewPayload,
    review_staged_entry,
)

REVIEW_PAYLOAD = {
    "entry_id": "e-1",
    "content": {"id": "learn_1", "pattern": "legacy pattern"},
    "source": "session-intelligence",
}


@pytest.fixture
async def repo(tmp_path: Path) -> Repository:
    """Repository backed by a temp database."""
    repository = Repository(tmp_path / "v3.db")
    await repository.connect()
    yield repository
    await repository.close()


def _task(
    task_id: str,
    task_type: TaskType,
    payload: dict[str, Any],
    status: TaskStatus = TaskStatus.PENDING,
    offset: int = 0,
) -> QueuedTask:
    return QueuedTask(
        id=task_id,
        task_type=task_type,
        priority=TaskPriority.HIGH,
        payload=payload,
        status=status,
        created_at=datetime.now(UTC) + timedelta(seconds=offset),
    )


def _legacy_notify(task_id: str, decision: str, offset: int = 1) -> QueuedTask:
    return _task(
        task_id,
        TaskType.NOTIFY_DECISION,
        {"entry_id": "e-1", "decision": decision, "reason": "why", "confidence": 0.9},
        offset=offset,
    )


async def _upgrade_from_v1(repo: Repository) -> None:
    await repo.conn.execute("DELETE FROM schema_version")
    await repo.conn.execute("INSERT INTO schema_version (version) VALUES (1)")
    await repo.conn.commit()
    await repo._init_schema()


async def _notify_tasks(repo: Repository) -> list[QueuedTask]:
    cursor = await repo.conn.execute(
        "SELECT * FROM task_queue WHERE task_type = ? ORDER BY rowid",
        (TaskType.NOTIFY_DECISION.value,),
    )
    return [repo._row_to_task(row) for row in await cursor.fetchall()]


def _context(repo: Repository) -> ReviewContext:
    llm = AsyncMock()
    llm.complete_json = AsyncMock(
        return_value=(
            {"decision": "reject", "confidence": 0.5, "reason": "rerun"},
            LLMUsage(input_tokens=1, output_tokens=1, total_tokens=2, cost_usd=0),
        )
    )
    store = AsyncMock()
    store.search_similar = AsyncMock(return_value=[])
    store.find_entry_by_source_session = AsyncMock(return_value=None)
    store.find_entries_by_content = AsyncMock(return_value={})
    store.contribute_pattern = AsyncMock(return_value="ks-9")
    bridge = AsyncMock()
    bridge.get_staged_entry = AsyncMock(
        return_value=StagedEntry(id="e-1", source="session-intelligence")
    )
    return ReviewContext(
        settings=Settings(log_level="DEBUG"),
        llm_client=llm,
        knowledge_store_client=store,
        bridge_client=bridge,
        repository=repo,
    )


def _mcp(body: Any, *, is_error: bool = False) -> dict[str, Any]:
    return {
        "content": [{"type": "text", "text": json.dumps(body)}],
        "isError": is_error,
    }


class _FakeStoreServer:
    """MCP-level store double for one decision-table case."""

    def __init__(self, case: str, action: dict[str, Any]) -> None:
        self.case = case
        self.marker = operation_marker(action["operation_id"])
        title = str(action["metadata"]["title"])
        self.desc = str(action["metadata"]["description"])
        self.creates: list[dict[str, Any]] = []
        self.marker_rows: list[dict[str, Any]] = []
        self.search_rows: list[dict[str, Any]] = []
        fillers = [
            {"id": f"f-{i}", "problem_pattern": title, "solution": f"other-{i}"}
            for i in range(1100 if case == "page_cap_reached" else 50)
        ]
        self.title_rows = fillers

        def hit(entry_id: str, status: str = "active") -> dict[str, Any]:
            return {
                "id": entry_id,
                "problem_pattern": title,
                "solution": self.desc,
                "status": status,
            }

        if case == "marker_archived":
            marked = {**hit("ks-m", "archived"), "source_session": self.marker}
            self.marker_rows = [marked]
        elif case == "content_archived":
            self.title_rows = [hit("ks-a", "archived"), *fillers]
        elif case == "content_behind_full_page":
            self.title_rows = [*fillers, hit("ks-late")]
        elif case == "content_via_search_only":
            self.search_rows = [hit("ks-s")]
        elif case == "two_content_matches":
            self.title_rows = [hit("ks-1"), *fillers, hit("ks-2", "deleted")]

    def _list(self, params: dict[str, Any]) -> dict[str, Any]:
        if self.case == "list_is_error":
            return _mcp({"entries": []}, is_error=True)
        if self.case == "list_error_body":
            return _mcp({"error": {"code": 500, "message": "index offline"}})
        by_marker = "source_session" in params["filters"]
        rows = self.marker_rows if by_marker else self.title_rows
        start = 0 if self.case == "offset_ignored" else params["offset"]
        return _mcp({"entries": rows[start : start + params["limit"]]})

    async def call(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        tool = params["arguments"]["tool_name"]
        tool_params = params["arguments"]["parameters"]
        if tool == "list_entries":
            return self._list(tool_params)
        if tool == "search":
            if self.case == "search_is_error":
                return _mcp("search backend down", is_error=True)
            return _mcp({"results": [{"entry": r} for r in self.search_rows]})
        assert tool == "add_entry"
        self.creates.append(tool_params)
        return _mcp({"entry_id": "ks-new"})


class TestLegacyFallbackNotifies:
    """MEDIUM repository.py:358: legacy notifies become resumable decisions."""

    @pytest.mark.asyncio
    async def test_legacy_promote_resumes_without_llm_or_competing_notify(
        self, repo: Repository
    ) -> None:
        await repo.enqueue_task(
            _task("r-1", TaskType.REVIEW_STAGED, REVIEW_PAYLOAD, TaskStatus.PROCESSING)
        )
        await repo.enqueue_task(_legacy_notify("n-1", "promote"))

        await _upgrade_from_v1(repo)

        stored = await repo.get_review_decision("e-1")
        assert stored is not None
        assert stored.review["decision"] == "promote"
        assert stored.review["model_used"] == "legacy"
        assert stored.action is not None
        assert stored.action["kind"] == "legacy_promote"
        # Withdrawn until the store action has run.
        assert stored.notify_task_id is None
        assert await repo.get_task("n-1") is None

        context = _context(repo)
        store = context.knowledge_store_client
        store.find_entries_by_content = AsyncMock(
            return_value={"ks-legacy": "active"}
        )
        await review_staged_entry(ReviewPayload(entry_id="e-1"), context, "r-1")

        context.llm_client.complete_json.assert_not_awaited()
        context.bridge_client.get_staged_entry.assert_not_awaited()
        store.contribute_pattern.assert_not_awaited()
        assert store.find_entries_by_content.await_args.args[0] == "legacy pattern"
        resumed = await repo.get_review_decision("e-1")
        assert resumed is not None
        assert resumed.store_ref == "ks-legacy"
        [notify] = await _notify_tasks(repo)
        assert notify.payload["decision"] == "promote"
        assert notify.payload["reason"] == "why"
        assert notify.payload["delivery_key"] == decision_delivery_key(
            "e-1", 1, "promote"
        )

    @pytest.mark.asyncio
    async def test_legacy_reject_keeps_its_single_notification(
        self, repo: Repository
    ) -> None:
        await repo.enqueue_task(_task("r-1", TaskType.REVIEW_STAGED, REVIEW_PAYLOAD))
        await repo.enqueue_task(_legacy_notify("n-1", "reject"))
        await repo.enqueue_task(_legacy_notify("n-2", "reject", offset=2))

        await _upgrade_from_v1(repo)

        stored = await repo.get_review_decision("e-1")
        assert stored is not None
        assert stored.applied is True
        assert stored.notify_task_id == "n-1"
        assert await repo.get_task("n-2") is None  # duplicate dropped

        context = _context(repo)
        await review_staged_entry(ReviewPayload(entry_id="e-1"), context, "r-1")

        context.llm_client.complete_json.assert_not_awaited()
        assert [t.id for t in await _notify_tasks(repo)] == ["n-1"]

    @pytest.mark.asyncio
    async def test_conflicting_legacy_decisions_flag_review_for_repair(
        self, repo: Repository
    ) -> None:
        await repo.enqueue_task(_task("r-1", TaskType.REVIEW_STAGED, REVIEW_PAYLOAD))
        await repo.enqueue_task(_legacy_notify("n-1", "promote"))
        await repo.enqueue_task(_legacy_notify("n-2", "reject", offset=2))

        await _upgrade_from_v1(repo)

        task = await repo.get_task("r-1")
        assert task is not None
        assert task.status == TaskStatus.FAILED
        assert task.error_message is not None
        assert task.error_message.startswith("needs repair:")
        assert await repo.get_review_decision("e-1") is None
        # MEDIUM migrations.py:272: no conflicting notice may still run.
        assert await _notify_tasks(repo) == []
        parked = await repo.get_dlq_entries(task_type=TaskType.NOTIFY_DECISION)
        assert sorted(d.original_task_id for d in parked) == ["n-1", "n-2"]
        assert all(
            d.error_message is not None and d.error_message.startswith("needs repair:")
            for d in parked
        )

    @pytest.mark.asyncio
    async def test_conflicting_dead_lettered_notice_is_relabelled(
        self, repo: Repository
    ) -> None:
        await repo.enqueue_task(_task("r-1", TaskType.REVIEW_STAGED, REVIEW_PAYLOAD))
        await repo.enqueue_task(_legacy_notify("n-1", "promote"))
        dead = _legacy_notify("n-2", "reject", offset=2)
        await repo.enqueue_task(dead)
        await repo.move_to_dlq(dead, "bridge down")

        await _upgrade_from_v1(repo)

        parked = await repo.get_dlq_entries(task_type=TaskType.NOTIFY_DECISION)
        assert len(parked) == 2
        assert all(
            d.error_message is not None and "conflicting" in d.error_message
            for d in parked
        )
        assert await _notify_tasks(repo) == []

    async def _legacy_promote(self, repo: Repository) -> None:
        await repo.enqueue_task(
            _task("r-1", TaskType.REVIEW_STAGED, REVIEW_PAYLOAD, TaskStatus.PROCESSING)
        )
        await repo.enqueue_task(_legacy_notify("n-1", "promote"))
        await _upgrade_from_v1(repo)

    @pytest.mark.asyncio
    async def test_confirmed_absent_legacy_promote_is_created_once_with_marker(
        self, repo: Repository
    ) -> None:
        """r7 MEDIUM migrations.py:175: a promotion that never landed."""
        await self._legacy_promote(repo)

        context = _context(repo)
        await review_staged_entry(ReviewPayload(entry_id="e-1"), context, "r-1")

        store = context.knowledge_store_client
        store.contribute_pattern.assert_awaited_once()
        metadata = store.contribute_pattern.await_args.kwargs["metadata"]
        assert metadata["source_session"].startswith("curator-op:")
        stored = await repo.get_review_decision("e-1")
        assert stored is not None
        assert stored.applied is True
        assert stored.store_ref == "ks-9"
        [notify] = await _notify_tasks(repo)
        assert notify.payload["decision"] == "promote"

    @pytest.mark.asyncio
    async def test_ambiguous_legacy_match_needs_repair(self, repo: Repository) -> None:
        await self._legacy_promote(repo)

        context = _context(repo)
        store = context.knowledge_store_client
        store.find_entries_by_content = AsyncMock(
            return_value={"ks-1": "active", "ks-2": "archived"}
        )
        with pytest.raises(ValueError, match="needs repair"):
            await review_staged_entry(ReviewPayload(entry_id="e-1"), context, "r-1")

        store.contribute_pattern.assert_not_awaited()
        stored = await repo.get_review_decision("e-1")
        assert stored is not None
        assert stored.applied is False
        assert await _notify_tasks(repo) == []

    @pytest.mark.asyncio
    async def test_legacy_lookup_error_never_creates(self, repo: Repository) -> None:
        await self._legacy_promote(repo)

        context = _context(repo)
        store = context.knowledge_store_client
        store.find_entries_by_content = AsyncMock(
            side_effect=httpx.ConnectError("down")
        )
        with pytest.raises(httpx.ConnectError):
            await review_staged_entry(ReviewPayload(entry_id="e-1"), context, "r-1")

        store.contribute_pattern.assert_not_awaited()
        stored = await repo.get_review_decision("e-1")
        assert stored is not None
        assert stored.applied is False

    @pytest.mark.parametrize(
        ("case", "expected"),
        [
            ("marker_archived", "applied:ks-m"),
            ("content_archived", "applied:ks-a"),
            ("content_behind_full_page", "applied:ks-late"),
            ("content_via_search_only", "applied:ks-s"),
            ("two_content_matches", "repair"),
            ("zero_matches_exhaustive", "create"),
            ("list_is_error", "error"),
            ("list_error_body", "error"),
            ("search_is_error", "error"),
            ("offset_ignored", "repair"),
            ("page_cap_reached", "repair"),
        ],
    )
    @pytest.mark.asyncio
    async def test_legacy_promote_decision_table(
        self, repo: Repository, case: str, expected: str
    ) -> None:
        """r8: every row of the _match_legacy_promotion decision table."""
        await self._legacy_promote(repo)
        stored = await repo.get_review_decision("e-1")
        assert stored is not None
        assert stored.action is not None
        server = _FakeStoreServer(case, stored.action)
        context = _context(repo)
        client = KnowledgeStoreClient()
        client._call_mcp = server.call  # type: ignore[method-assign]
        context.knowledge_store_client = client

        run = review_staged_entry(ReviewPayload(entry_id="e-1"), context, "r-1")
        if expected == "repair":
            with pytest.raises(ValueError, match="needs repair"):
                await run
        elif expected == "error":
            with pytest.raises(KnowledgeStoreToolError):
                await run
        else:
            await run

        resumed = await repo.get_review_decision("e-1")
        assert resumed is not None
        if expected.startswith("applied:"):
            assert server.creates == []
            assert resumed.applied is True
            assert resumed.store_ref == expected.removeprefix("applied:")
        elif expected == "create":
            assert len(server.creates) == 1
            assert server.creates[0]["source_session"] == server.marker
            assert resumed.store_ref == "ks-new"
        else:
            assert server.creates == []
            assert resumed.applied is False
            assert await _notify_tasks(repo) == []

    @pytest.mark.asyncio
    async def test_finished_review_is_left_alone(self, repo: Repository) -> None:
        await repo.enqueue_task(
            _task("r-1", TaskType.REVIEW_STAGED, REVIEW_PAYLOAD, TaskStatus.COMPLETED)
        )
        await repo.enqueue_task(_legacy_notify("n-1", "promote"))

        await _upgrade_from_v1(repo)

        assert await repo.get_review_decision("e-1") is None
        assert await repo.get_task("n-1") is not None


def _make_v2_database(db_path: Path) -> None:
    con = sqlite3.connect(db_path)
    con.executescript(
        """
        CREATE TABLE schema_version (version INTEGER PRIMARY KEY);
        INSERT INTO schema_version VALUES (2);
        CREATE TABLE task_queue (
            id TEXT PRIMARY KEY, task_type TEXT NOT NULL,
            priority INTEGER DEFAULT 2, payload JSON NOT NULL,
            status TEXT DEFAULT 'pending',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            started_at TIMESTAMP, completed_at TIMESTAMP,
            retry_count INTEGER DEFAULT 0, error_message TEXT, dedupe_key TEXT
        );
        CREATE TABLE review_decisions (
            entry_id TEXT PRIMARY KEY, task_id TEXT NOT NULL,
            review JSON NOT NULL, merge_with TEXT,
            notify_task_id TEXT NOT NULL, applied_at TIMESTAMP,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE worker_lease (
            name TEXT PRIMARY KEY, owner TEXT NOT NULL, expires_at REAL NOT NULL
        );
        INSERT INTO worker_lease VALUES ('task_queue', 'old-owner', 0);
        """
    )
    now = datetime.now(UTC).isoformat()
    rows = [
        ("r-1", "review_staged_entry", REVIEW_PAYLOAD, "processing"),
        ("r-2", "review_staged_entry", {**REVIEW_PAYLOAD, "entry_id": "e-2"}, "pending"),
        (
            "n-1",
            "notify_decision",
            {"entry_id": "e-1", "decision": "promote", "delivery_key": "v2-key-1"},
            "pending",
        ),
        (
            "n-2",
            "notify_decision",
            {"entry_id": "e-2", "decision": "promote", "delivery_key": "v2-key-2"},
            "pending",
        ),
    ]
    for task_id, task_type, payload, status in rows:
        con.execute(
            "INSERT INTO task_queue (id, task_type, payload, status, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (task_id, task_type, json.dumps(payload), status, now),
        )
    review = {
        "decision": "promote",
        "confidence": 0.9,
        "reason": "r",
        "model_used": "m",
        "tokens_input": 1,
        "tokens_output": 1,
    }
    con.execute(
        "INSERT INTO review_decisions (entry_id, task_id, review, notify_task_id) "
        "VALUES ('e-1', 'r-1', ?, 'n-1')",
        (json.dumps({**review, "entry_id": "e-1"}),),
    )
    con.execute(
        "INSERT INTO review_decisions "
        "(entry_id, task_id, review, notify_task_id, applied_at) "
        "VALUES ('e-2', 'r-2', ?, 'n-2', ?)",
        (json.dumps({**review, "entry_id": "e-2"}), now),
    )
    con.commit()
    con.close()


class TestV2Rebuild:
    """Existing v2 databases get the revision layout and lease columns."""

    @pytest.mark.asyncio
    async def test_v2_decisions_rebuilt_and_early_notify_withdrawn(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "v2.db"
        _make_v2_database(db_path)
        repo = Repository(db_path)
        await repo.connect()
        try:
            cursor = await repo.conn.execute("SELECT MAX(version) FROM schema_version")
            row = await cursor.fetchone()
            assert row is not None
            assert row[0] == 3

            unapplied = await repo.get_review_decision("e-1")
            assert unapplied is not None
            assert unapplied.revision == 1
            assert unapplied.action is not None
            assert unapplied.action["kind"] == "legacy_promote"
            assert unapplied.notify_task_id is None
            assert unapplied.notify_payload["delivery_key"] == "v2-key-1"
            assert await repo.get_task("n-1") is None

            applied = await repo.get_review_decision("e-2")
            assert applied is not None
            assert applied.applied is True
            assert applied.notify_task_id == "n-2"
            assert await repo.get_task("n-2") is not None

            generation = await repo.acquire_worker_lease("new-owner", 60)
            assert generation == 1
        finally:
            await repo.close()


class TestReconcileRejectAlreadyDecided:
    """N6: a reconcile reject answered with already_decided completes."""

    @pytest.mark.asyncio
    async def test_reconcile_reject_already_decided_completes_cleanly(
        self, repo: Repository, tmp_path: Path
    ) -> None:
        payload = {"content": {"id": "learn_1"}, "source": "src"}
        await repo.enqueue_task(
            _task("old-1", TaskType.REVIEW_STAGED, {**payload, "entry_id": "e-1"})
        )
        await repo.enqueue_task(
            _task(
                "old-2",
                TaskType.REVIEW_STAGED,
                {**payload, "entry_id": "e-2"},
                TaskStatus.PROCESSING,
                offset=1,
            )
        )
        await _upgrade_from_v1(repo)
        [reject] = await _notify_tasks(repo)
        assert reject.payload["entry_id"] == "e-2"

        bridge = KnowledgeBridgeClient()
        http = AsyncMock()
        http.is_closed = False
        http.post.return_value = httpx.Response(
            409,
            json={"error": "already_decided", "entry_id": "e-2", "status": "promoted"},
            request=httpx.Request("POST", "http://bridge/curator/decision"),
        )
        bridge._client = http
        queue = TaskQueue(repo, Settings(db_path=tmp_path / "v3.db"))

        async def deliver(task: QueuedTask) -> None:
            await deliver_decision(task.payload, bridge)

        queue.register_handler(TaskType.NOTIFY_DECISION, deliver)
        queue.register_handler(TaskType.REVIEW_STAGED, AsyncMock())
        while await queue.process_next():
            pass

        done = await repo.get_task(reject.id)
        assert done is not None
        assert done.status == TaskStatus.COMPLETED
        assert done.retry_count == 0
        assert await repo.get_dlq_count() == 0
        http.post.assert_awaited_once()
