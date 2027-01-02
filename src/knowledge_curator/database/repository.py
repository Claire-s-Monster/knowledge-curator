"""SQLite repository for task queue and decision logging.

Provides persistent storage for:
- Task queue (survives daemon restarts)
- Dead letter queue (failed tasks)
- Decision log (audit trail)
- Cost tracking

Concurrency discipline: every operation on the shared connection holds one
asyncio lock. Writes run as a single BEGIN IMMEDIATE transaction that commits
or rolls back before the lock is released, so no coroutine ever observes or
commits another coroutine's partial work (including on cancellation).
"""

import asyncio
import contextlib
import hashlib
import json
import sqlite3
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import aiosqlite
from loguru import logger

from knowledge_curator.core.models import (
    DeadLetterEntry,
    QueuedTask,
    TaskPriority,
    TaskStatus,
    TaskType,
)

# Schema version for migrations. 2: claim columns, legacy trigger drop,
# claim entry_id backfill and review reconciliation (run once). 3: decisions
# keyed by revision with action snapshots, lease generation and host, and
# reconciliation of legacy fallback notify tasks (see database.migrations).
SCHEMA_VERSION = 3

# One persisted curation decision per staged entry revision. The store
# action inputs are frozen in `action`; the notify_decision task is created
# only once that action has succeeded (same transaction as applied_at), so
# notify_task_id stays NULL until then.
REVIEW_DECISIONS_DDL = """
CREATE TABLE IF NOT EXISTS review_decisions (
    decision_id TEXT PRIMARY KEY,
    entry_id TEXT NOT NULL,
    revision INTEGER NOT NULL DEFAULT 1,
    task_id TEXT NOT NULL,
    review JSON NOT NULL,
    merge_with TEXT,
    action JSON,
    notify_payload JSON NOT NULL,
    notify_task_id TEXT,
    store_ref TEXT,
    applied_at TIMESTAMP,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (entry_id, revision)
);
"""

REVIEW_DECISIONS_NOTIFY_INDEX = (
    "CREATE INDEX IF NOT EXISTS idx_review_decisions_notify "
    "ON review_decisions(notify_task_id)"
)

# Every review task that resolved through a decision. Two reviews of one
# entry revision (e.g. webhooks with and without content.id, so different
# claim keys) share the decision; both wait for, and complete with, its
# single notification.
REVIEW_DECISION_TASKS_DDL = """
CREATE TABLE IF NOT EXISTS review_decision_tasks (
    decision_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    PRIMARY KEY (decision_id, task_id)
);
"""

SCHEMA_SQL = """
-- Schema version tracking
CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER PRIMARY KEY
);

-- Task queue for persistence
CREATE TABLE IF NOT EXISTS task_queue (
    id TEXT PRIMARY KEY,
    task_type TEXT NOT NULL,
    priority INTEGER DEFAULT 2,
    payload JSON NOT NULL,
    status TEXT DEFAULT 'pending',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    started_at TIMESTAMP,
    completed_at TIMESTAMP,
    retry_count INTEGER DEFAULT 0,
    error_message TEXT,
    dedupe_key TEXT
);

-- Dead letter queue for failed tasks
CREATE TABLE IF NOT EXISTS dead_letter_queue (
    id TEXT PRIMARY KEY,
    original_task_id TEXT NOT NULL,
    task_type TEXT NOT NULL,
    payload JSON NOT NULL,
    error_message TEXT,
    failed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Decision log for auditing
CREATE TABLE IF NOT EXISTS decision_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT NOT NULL,
    entry_id TEXT,
    decision TEXT NOT NULL,
    confidence REAL,
    reason TEXT,
    model_used TEXT,
    tokens_input INTEGER,
    tokens_output INTEGER,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Cost tracking
CREATE TABLE IF NOT EXISTS cost_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date DATE NOT NULL,
    model TEXT NOT NULL,
    tokens_input INTEGER NOT NULL,
    tokens_output INTEGER NOT NULL,
    estimated_cost_usd REAL NOT NULL,
    task_count INTEGER NOT NULL,
    UNIQUE(date, model)
);

-- Permanent enqueue-once claims (staged-learning reviews, reject notices).
-- entry_id is the canonical staged entry that made the claim.
CREATE TABLE IF NOT EXISTS review_dedupe (
    dedupe_key TEXT PRIMARY KEY,
    task_id TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    entry_id TEXT
);

-- Single-worker lease per database (owner id plus expiry, renewed by a
-- heartbeat). generation grows on every acquisition and fences writes;
-- host records where the owner runs. Only the holder may run tasks.
CREATE TABLE IF NOT EXISTS worker_lease (
    name TEXT PRIMARY KEY,
    owner TEXT NOT NULL,
    expires_at REAL NOT NULL,
    generation INTEGER NOT NULL DEFAULT 0,
    host TEXT NOT NULL DEFAULT ''
);

-- Indexes for efficient queries
CREATE INDEX IF NOT EXISTS idx_task_status ON task_queue(status);
CREATE INDEX IF NOT EXISTS idx_task_priority ON task_queue(priority, created_at);
CREATE INDEX IF NOT EXISTS idx_task_type ON task_queue(task_type);
CREATE INDEX IF NOT EXISTS idx_decision_entry ON decision_log(entry_id);
CREATE INDEX IF NOT EXISTS idx_decision_task ON decision_log(task_id);
CREATE INDEX IF NOT EXISTS idx_cost_date ON cost_log(date);
"""
SCHEMA_SQL += (
    REVIEW_DECISIONS_DDL
    + REVIEW_DECISIONS_NOTIFY_INDEX
    + ";\n"
    + REVIEW_DECISION_TASKS_DDL
)

# Columns added after the first release: (table, column, DDL).
COLUMN_MIGRATIONS = (
    ("task_queue", "dedupe_key", "ALTER TABLE task_queue ADD COLUMN dedupe_key TEXT"),
    ("review_dedupe", "entry_id", "ALTER TABLE review_dedupe ADD COLUMN entry_id TEXT"),
)

# Claims are now written explicitly inside the claiming transaction.
DROP_LEGACY_TRIGGER_SQL = "DROP TRIGGER IF EXISTS trg_task_claims_review_dedupe"

DEFAULT_REVIEW_SOURCE = "session-intelligence"
SUPERSEDED_PREFIX = "superseded: duplicate review of task"
WORKER_LEASE = "task_queue"
ABANDONED_ERROR = "abandoned while processing"


@dataclass(frozen=True)
class Claim:
    """An enqueue-once claim: the task holding the key and its entry."""

    task_id: str
    entry_id: str | None


@dataclass(frozen=True)
class StoredDecision:
    """The persisted curation decision of one staged entry revision."""

    decision_id: str
    entry_id: str
    revision: int
    task_id: str
    review: dict[str, Any]
    merge_with: str | None
    action: dict[str, Any] | None
    notify_payload: dict[str, Any]
    notify_task_id: str | None
    store_ref: str | None
    applied: bool


@dataclass(frozen=True)
class Fence:
    """A lease holder and the generation it acquired (fences its writes)."""

    owner: str
    generation: int


class LeaseLostError(Exception):
    """This worker does not hold the queue lease (or holds a stale one)."""


class ClaimConflictError(Exception):
    """A DLQ retry would duplicate a job whose key another task holds."""

    def __init__(self, dedupe_key: str, task_id: str) -> None:
        """Record the conflicting key and the task holding it."""
        super().__init__(f"key {dedupe_key} is already held by task {task_id}")
        self.dedupe_key = dedupe_key
        self.task_id = task_id


def normalise_revision(raw: object) -> int:
    """A staging revision: a positive non-bool int, else 1."""
    if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 1:
        return raw
    return 1


def _with_revision(parts: list[object], revision: int) -> str:
    # Revision 1 keeps the pre-revision key format, so existing claims match.
    return json.dumps(parts if revision <= 1 else [*parts, revision])


def build_review_key(
    source: object, content: dict[str, Any], entry_id: object, revision: int = 1
) -> str:
    """Build the review dedupe key for a staged learning revision.

    Source is stripped, lowercased and defaults to session-intelligence. The
    stable original learning id (content["id"], str or non-bool int, stripped)
    is preferred; otherwise the stripped staged entry_id is used. A revision
    above 1 (the bridge reopened and re-staged the entry) is appended, so it
    claims a new key and is reviewed again. The key is a JSON array, so
    delimiter characters in any part cannot cause collisions.
    """
    src = (source.strip().lower() if isinstance(source, str) else "") or (
        DEFAULT_REVIEW_SOURCE
    )
    raw_id = content.get("id")
    if isinstance(raw_id, (str, int)) and not isinstance(raw_id, bool):
        learning_id = str(raw_id).strip()
        if learning_id:
            return _with_revision([src, "learning", learning_id], revision)
    entry = str(entry_id).strip() if entry_id is not None else ""
    return _with_revision([src, "entry", entry], revision)


def reject_notice_key(entry_id: str, revision: int = 1) -> str:
    """Key for the one-time duplicate rejection notice of an entry revision."""
    return _with_revision(["reject", entry_id.strip()], revision)


def decision_delivery_key(entry_id: str, revision: int, decision: str) -> str:
    """Idempotency key of one decision delivery: sha256([entry, rev, decision]).

    Stable across every retry of that revision (DLQ retries included, since
    the key travels in the persisted notify payload); a new revision gets a
    new key.
    """
    raw = json.dumps([entry_id, revision, decision]).encode()
    return hashlib.sha256(raw).hexdigest()


def duplicate_reject_payload(
    entry_id: str, original_entry_id: str, content_id: object, revision: int = 1
) -> dict[str, Any]:
    """Build the notify_decision payload rejecting a re-staged duplicate."""
    return {
        "entry_id": entry_id,
        "decision": "reject",
        "reason": (
            f"duplicate of staged entry {original_entry_id} (learning {content_id})"
        ),
        "confidence": 1.0,
        "revision": revision,
        "delivery_key": decision_delivery_key(entry_id, revision, "reject"),
    }


def parse_payload(raw_payload: object) -> dict[str, Any] | None:
    """Return a stored task payload (JSON text or dict) as a dict."""
    payload = raw_payload
    if isinstance(raw_payload, str):
        try:
            payload = json.loads(raw_payload)
        except ValueError:
            return None
    return payload if isinstance(payload, dict) else None


def review_key_from_payload(raw_payload: object) -> str | None:
    """Build the review key from a stored payload (None if unidentifiable)."""
    payload = parse_payload(raw_payload)
    if payload is None:
        return None
    content = payload.get("content")
    key = build_review_key(
        payload.get("source"),
        content if isinstance(content, dict) else {},
        payload.get("entry_id"),
        normalise_revision(payload.get("revision")),
    )
    # No learning id and no entry id: nothing identifies the learning.
    parts = json.loads(key)
    return None if parts[1] == "entry" and parts[2] == "" else key


def payload_revision(raw_payload: object) -> int:
    """Return the staging revision of a stored payload (default 1)."""
    payload = parse_payload(raw_payload) or {}
    return normalise_revision(payload.get("revision"))


def payload_entry_id(raw_payload: object) -> str | None:
    """Return the stripped staged entry_id of a stored payload, if any."""
    payload = parse_payload(raw_payload)
    raw = payload.get("entry_id") if payload is not None else None
    entry = str(raw).strip() if raw is not None else ""
    return entry or None


def _content_id(raw_payload: object) -> object:
    payload = parse_payload(raw_payload) or {}
    content = payload.get("content")
    return content.get("id") if isinstance(content, dict) else None


class Repository:
    """Async SQLite repository for curator data."""

    def __init__(self, db_path: Path) -> None:
        """Initialize repository with database path.

        Args:
            db_path: Path to SQLite database file.
        """
        self.db_path = db_path
        self._connection: aiosqlite.Connection | None = None
        self._lock = asyncio.Lock()

    async def connect(self) -> None:
        """Open database connection and initialize schema."""
        self._connection = await aiosqlite.connect(self.db_path)
        self._connection.row_factory = aiosqlite.Row
        await self._init_schema()

    async def close(self) -> None:
        """Close database connection."""
        if self._connection:
            await self._connection.close()
            self._connection = None

    @property
    def conn(self) -> aiosqlite.Connection:
        """Get active database connection."""
        if not self._connection:
            raise RuntimeError("Database not connected")
        return self._connection

    @asynccontextmanager
    async def _read(self) -> AsyncIterator[aiosqlite.Connection]:
        """Serialize a read with all other operations on the connection."""
        async with self._lock:
            yield self.conn

    @asynccontextmanager
    async def _write(self) -> AsyncIterator[aiosqlite.Connection]:
        """Run the body as one isolated BEGIN IMMEDIATE transaction.

        Commit or rollback completes before the lock is released. aiosqlite
        runs operations in submission order, so even a cancelled commit or
        rollback finishes before any later statement on the connection.
        """
        async with self._lock:
            conn = self.conn
            try:
                await conn.execute("BEGIN IMMEDIATE")
                yield conn
                await conn.commit()
            except BaseException:
                with contextlib.suppress(sqlite3.Error):
                    await conn.rollback()
                raise

    # -------------------------------------------------------------------------
    # Schema and migrations
    # -------------------------------------------------------------------------

    async def _init_schema(self) -> None:
        """Create the schema, then run pending versioned migrations once.

        The version check, migrations and version bump are one BEGIN
        IMMEDIATE transaction, so concurrent connections serialize and only
        the first runs a migration; later starts skip it entirely.
        """
        await self.conn.executescript(SCHEMA_SQL)
        async with self._write() as conn:
            cursor = await conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS version FROM schema_version"
            )
            row = await cursor.fetchone()
            current = int(row["version"]) if row else 0
            if current >= SCHEMA_VERSION:
                return
            if current < 2:
                await self._migrate_v2(conn)
            # Deferred import: migrations imports this module's helpers.
            from knowledge_curator.database.migrations import migrate_v3

            await migrate_v3(conn)
            await conn.execute(
                "INSERT OR IGNORE INTO schema_version (version) VALUES (?)",
                (SCHEMA_VERSION,),
            )

    async def _migrate_v2(self, conn: aiosqlite.Connection) -> None:
        """Add claim columns, drop the legacy trigger, backfill, reconcile."""
        for table, column, ddl in COLUMN_MIGRATIONS:
            await self._add_column(conn, table, column, ddl)
        await conn.execute(DROP_LEGACY_TRIGGER_SQL)
        await self._backfill_claim_entry_ids(conn)
        await self._reconcile_reviews(conn)

    @staticmethod
    async def _add_column(
        conn: aiosqlite.Connection, table: str, column: str, ddl: str
    ) -> None:
        cursor = await conn.execute(
            "SELECT 1 FROM pragma_table_info(?) WHERE name = ?", (table, column)
        )
        if await cursor.fetchone() is not None:
            return
        try:
            await conn.execute(ddl)
        except sqlite3.OperationalError as e:
            if "duplicate column" not in str(e).lower():
                raise

    @staticmethod
    async def _backfill_claim_entry_ids(conn: aiosqlite.Connection) -> None:
        """Record the canonical entry_id on claims made before the column."""
        cursor = await conn.execute(
            "SELECT c.dedupe_key, COALESCE(t.payload, d.payload) AS payload "
            "FROM review_dedupe c "
            "LEFT JOIN task_queue t ON t.id = c.task_id "
            "LEFT JOIN dead_letter_queue d ON d.original_task_id = c.task_id "
            "WHERE c.entry_id IS NULL"
        )
        for row in await cursor.fetchall():
            entry_id = payload_entry_id(row["payload"])
            if entry_id is not None:
                await conn.execute(
                    "UPDATE review_dedupe SET entry_id = ? WHERE dedupe_key = ?",
                    (entry_id, row["dedupe_key"]),
                )

    async def _reconcile_reviews(self, conn: aiosqlite.Connection) -> None:
        """Leave at most one runnable review per key (idempotent upgrade step).

        Live reviews are visited oldest first: an unclaimed key is claimed by
        its oldest review, and every other live review of a claimed key is
        marked failed as superseded. A superseded review of a different entry
        gets a one-time reject notice so the bridge entry does not stay
        pending. 'processing' rows count as live because they are recovered on
        worker startup.
        """
        cursor = await conn.execute(
            "SELECT id, payload FROM task_queue "
            "WHERE task_type = ? AND status IN ('pending', 'processing') "
            "ORDER BY created_at ASC, rowid ASC",
            (TaskType.REVIEW_STAGED.value,),
        )
        for row in await cursor.fetchall():
            key = review_key_from_payload(row["payload"])
            if key is None:
                continue
            claim = await self._get_claim(conn, key)
            if claim is None:
                await self._insert_claim(
                    conn, key, row["id"], payload_entry_id(row["payload"])
                )
            elif claim.task_id != row["id"]:
                await self._supersede_review(conn, row, claim)

    async def _supersede_review(
        self, conn: aiosqlite.Connection, row: aiosqlite.Row, claim: Claim
    ) -> None:
        await conn.execute(
            "UPDATE task_queue SET status = ?, completed_at = ?, error_message = ? "
            "WHERE id = ?",
            (
                TaskStatus.FAILED.value,
                datetime.now(UTC).isoformat(),
                f"{SUPERSEDED_PREFIX} {claim.task_id}",
                row["id"],
            ),
        )
        entry_id = payload_entry_id(row["payload"])
        if entry_id is None or claim.entry_id in (None, entry_id):
            return
        # No bridge status lookup: if the bridge already decided this entry
        # (e.g. a legacy processing duplicate whose promotion was sent), it
        # answers 409 already_decided, which notify_decision counts as a
        # successful delivery, so the notice completes without overriding it.
        revision = payload_revision(row["payload"])
        notice = QueuedTask(
            id=str(uuid.uuid4()),
            task_type=TaskType.NOTIFY_DECISION,
            priority=TaskPriority.HIGH,
            payload=duplicate_reject_payload(
                entry_id, str(claim.entry_id), _content_id(row["payload"]), revision
            ),
        )
        await self._enqueue_claimed(conn, reject_notice_key(entry_id, revision), notice)

    # -------------------------------------------------------------------------
    # Claim helpers (call inside _write)
    # -------------------------------------------------------------------------

    @staticmethod
    async def _get_claim(conn: aiosqlite.Connection, key: str) -> Claim | None:
        cursor = await conn.execute(
            "SELECT task_id, entry_id FROM review_dedupe WHERE dedupe_key = ?",
            (key,),
        )
        row = await cursor.fetchone()
        return Claim(row["task_id"], row["entry_id"]) if row else None

    @staticmethod
    async def _insert_claim(
        conn: aiosqlite.Connection, key: str, task_id: str, entry_id: str | None
    ) -> None:
        await conn.execute(
            "INSERT INTO review_dedupe (dedupe_key, task_id, entry_id) "
            "VALUES (?, ?, ?)",
            (key, task_id, entry_id),
        )

    @staticmethod
    async def _insert_task(
        conn: aiosqlite.Connection, task: QueuedTask, dedupe_key: str | None = None
    ) -> None:
        await conn.execute(
            """
            INSERT INTO task_queue
                (id, task_type, priority, payload, status, created_at,
                 retry_count, dedupe_key)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                task.id,
                task.task_type.value,
                task.priority.value,
                json.dumps(task.payload),
                task.status.value,
                task.created_at.isoformat(),
                task.retry_count,
                dedupe_key,
            ),
        )

    async def _enqueue_claimed(
        self, conn: aiosqlite.Connection, key: str, task: QueuedTask
    ) -> Claim | None:
        existing = await self._get_claim(conn, key)
        if existing is not None:
            return existing
        await self._insert_task(conn, task, key)
        await self._insert_claim(conn, key, task.id, payload_entry_id(task.payload))
        return None

    # -------------------------------------------------------------------------
    # Task Queue Operations
    # -------------------------------------------------------------------------

    async def enqueue_task(self, task: QueuedTask) -> None:
        """Add a task to the queue.

        Args:
            task: Task to enqueue.
        """
        async with self._write() as conn:
            await self._insert_task(conn, task)

    async def enqueue_if_unclaimed(
        self, dedupe_key: str, task: QueuedTask
    ) -> Claim | None:
        """Atomically claim a dedupe key and enqueue its task.

        The claim check, task insert and claim insert are one isolated
        transaction, committed before any other caller can observe them; a
        cancel or failure rolls back both rows.

        Args:
            dedupe_key: Key identifying the job (e.g. the learning reviewed).
            task: Task to enqueue when the key is new; its payload entry_id
                is recorded as the claim's canonical entry.

        Returns:
            None if the key was new (task enqueued and committed), else the
            existing claim (nothing written).
        """
        async with self._write() as conn:
            return await self._enqueue_claimed(conn, dedupe_key, task)

    async def get_next_task(self) -> QueuedTask | None:
        """Get the next pending task by priority and creation time.

        Returns:
            Next task to process, or None if queue is empty.
        """
        async with self._read() as conn:
            cursor = await conn.execute(
                """
                SELECT * FROM task_queue
                WHERE status = 'pending'
                ORDER BY priority ASC, created_at ASC
                LIMIT 1
                """
            )
            row = await cursor.fetchone()
        return self._row_to_task(row) if row else None

    # -------------------------------------------------------------------------
    # Worker lease (one worker per database)
    # -------------------------------------------------------------------------

    async def acquire_worker_lease(
        self,
        owner: str,
        ttl: float,
        *,
        host: str = "",
        local_takeover: bool = False,
    ) -> int | None:
        """Take the worker lease if it is free, expired or already ours.

        Every acquisition bumps the lease generation, which fences writes of
        any earlier holder (including an earlier session of this owner).

        Args:
            owner: Unique id of the acquiring worker.
            ttl: Seconds until the lease expires unless renewed.
            host: Host the acquiring worker runs on.
            local_takeover: The caller holds this host's process lock, which
                proves any lease recorded for the same host is dead; such a
                lease is taken over without waiting for its (wall-clock)
                expiry, so a backward clock step cannot stall a restart. A
                lease with an empty host (migrated from v2, which recorded
                none) counts as local: the first restart after the upgrade
                never waits behind the dead pre-upgrade owner.

        Multi-host deployments are unsupported: the process lock (flock) is
        host-local, so the empty-host takeover above cannot see a live
        worker on another host. A lease recorded for a foreign host is only
        logged as a warning; it is still respected until it expires.

        Returns:
            The new lease generation, or None if another worker holds it.
        """
        async with self._write() as conn:
            cursor = await conn.execute(
                "SELECT host FROM worker_lease WHERE name = ?", (WORKER_LEASE,)
            )
            current = await cursor.fetchone()
            if current is not None and current["host"] not in ("", host):
                logger.warning(
                    f"Queue lease is recorded for host {current['host']!r}, not "
                    f"{host!r}; multi-host deployments are unsupported"
                )
            now = time.time()
            cursor = await conn.execute(
                "INSERT INTO worker_lease (name, owner, expires_at, generation, host) "
                "VALUES (?, ?, ?, 1, ?) "
                "ON CONFLICT(name) DO UPDATE SET owner = excluded.owner, "
                "expires_at = excluded.expires_at, host = excluded.host, "
                "generation = worker_lease.generation + 1 "
                "WHERE worker_lease.owner = excluded.owner "
                "OR worker_lease.expires_at < ? "
                "OR (? AND worker_lease.host IN (excluded.host, '')) "
                "RETURNING generation",
                (WORKER_LEASE, owner, now + ttl, host, now, local_takeover),
            )
            rows = list(await cursor.fetchall())
        return int(rows[0]["generation"]) if rows else None

    async def renew_worker_lease(self, fence: Fence, ttl: float) -> bool:
        """Extend a live lease; False if it expired or another worker has it.

        The clock is read after BEGIN IMMEDIATE (and the connection lock)
        were obtained, so a lease that expired while this call waited for
        them is rejected instead of revived.
        """
        async with self._write() as conn:
            now = time.time()
            cursor = await conn.execute(
                "UPDATE worker_lease SET expires_at = ? WHERE name = ? AND owner = ? "
                "AND generation = ? AND expires_at >= ? RETURNING owner",
                (now + ttl, WORKER_LEASE, fence.owner, fence.generation, now),
            )
            rows = list(await cursor.fetchall())
        return bool(rows)

    async def release_worker_lease(self, owner: str) -> None:
        """Expire owner's lease (no-op if another worker holds it).

        Checked by owner only, so it also cleans up an acquisition whose
        generation the caller never learned (cancelled after the commit).
        The row is kept so generations keep growing.
        """
        async with self._write() as conn:
            await conn.execute(
                "UPDATE worker_lease SET expires_at = 0 WHERE name = ? AND owner = ?",
                (WORKER_LEASE, owner),
            )

    @staticmethod
    async def _holds_lease(conn: aiosqlite.Connection, fence: Fence) -> bool:
        cursor = await conn.execute(
            "SELECT 1 FROM worker_lease WHERE name = ? AND owner = ? "
            "AND generation = ? AND expires_at >= ?",
            (WORKER_LEASE, fence.owner, fence.generation, time.time()),
        )
        return await cursor.fetchone() is not None

    async def _check_fence(
        self, conn: aiosqlite.Connection, fence: Fence | None
    ) -> None:
        """Refuse a worker write unless fence is the current live lease.

        None skips the check (direct, non-worker callers).
        """
        if fence is not None and not await self._holds_lease(conn, fence):
            raise LeaseLostError(
                f"worker {fence.owner} generation {fence.generation} "
                "no longer holds the queue lease"
            )

    async def check_fence(self, fence: Fence | None) -> None:
        """Raise LeaseLostError unless fence is the current live lease.

        A read-only gate before starting an external side effect, so a
        fenced-out worker does not begin new store writes. It narrows, but
        cannot close, the window: the lease can still be lost while the
        external call is in flight. Every state write after such a call is
        itself fenced, so a stale generation writes nothing.
        """
        async with self._read() as conn:
            await self._check_fence(conn, fence)

    async def supersede_review_task(
        self, task_id: str, message: str, fence: Fence | None = None
    ) -> None:
        """End a running review as superseded (failed, not retried, no DLQ).

        Raises:
            LeaseLostError: fence is given and is not the current live lease.
        """
        async with self._write() as conn:
            await self._check_fence(conn, fence)
            await conn.execute(
                "UPDATE task_queue SET status = ?, completed_at = ?, error_message = ? "
                "WHERE id = ? AND status IN ('pending', 'processing')",
                (
                    TaskStatus.FAILED.value,
                    datetime.now(UTC).isoformat(),
                    message,
                    task_id,
                ),
            )

    async def claim_next_task(self, fence: Fence) -> QueuedTask | None:
        """Atomically pick the next pending task and mark it processing.

        Raises:
            LeaseLostError: fence is not the current live lease.
        """
        now = datetime.now(UTC)
        async with self._write() as conn:
            if not await self._holds_lease(conn, fence):
                raise LeaseLostError(f"worker {fence.owner} lost the queue lease")
            cursor = await conn.execute(
                "SELECT * FROM task_queue WHERE status = 'pending' "
                "ORDER BY priority ASC, created_at ASC LIMIT 1"
            )
            row = await cursor.fetchone()
            if row is None:
                return None
            await conn.execute(
                "UPDATE task_queue SET status = ?, started_at = ? WHERE id = ?",
                (TaskStatus.PROCESSING.value, now.isoformat(), row["id"]),
            )
        task = self._row_to_task(row)
        return task.model_copy(
            update={"status": TaskStatus.PROCESSING, "started_at": now}
        )

    async def complete_task(self, task_id: str, fence: Fence | None = None) -> None:
        """Mark a processing task completed (fenced by the lease).

        A review awaiting delivery is left alone; completing a notify task
        also completes every review waiting on it (the decision's current
        task and every task linked in review_decision_tasks), in the same
        transaction.
        """
        now = datetime.now(UTC).isoformat()
        async with self._write() as conn:
            await self._check_fence(conn, fence)
            await conn.execute(
                "UPDATE task_queue SET status = ?, completed_at = ? "
                "WHERE id = ? AND status = 'processing'",
                (TaskStatus.COMPLETED.value, now, task_id),
            )
            await conn.execute(
                "UPDATE task_queue SET status = ?, completed_at = ? "
                "WHERE status = ? AND ("
                "id IN (SELECT task_id FROM review_decisions "
                "WHERE notify_task_id = ?) "
                "OR id IN (SELECT l.task_id FROM review_decision_tasks l "
                "JOIN review_decisions d ON d.decision_id = l.decision_id "
                "WHERE d.notify_task_id = ?))",
                (
                    TaskStatus.COMPLETED.value,
                    now,
                    TaskStatus.AWAITING_DELIVERY.value,
                    task_id,
                    task_id,
                ),
            )

    async def recover_abandoned_tasks(self, fence: Fence, max_attempts: int) -> int:
        """Return tasks stranded in 'processing' to the retry path.

        Runs only for the live lease holder: a task can be processing only
        under a lease, and fence could take the lease only once the previous
        holder's expired or died, so every processing task belongs to a dead
        worker. Each counts as a failed attempt (pending or DLQ, decided
        atomically per task); dedupe claims are untouched.

        Raises:
            LeaseLostError: fence is not the current live lease.
        """
        async with self._write() as conn:
            if not await self._holds_lease(conn, fence):
                raise LeaseLostError(
                    f"worker {fence.owner} does not hold the queue lease"
                )
            cursor = await conn.execute(
                "SELECT * FROM task_queue WHERE status = 'processing' "
                "ORDER BY created_at ASC"
            )
            abandoned = [self._row_to_task(row) for row in await cursor.fetchall()]
            for task in abandoned:
                await self._fail_task(conn, task, ABANDONED_ERROR, max_attempts)
        return len(abandoned)

    async def get_task(self, task_id: str) -> QueuedTask | None:
        """Get a specific task by ID.

        Args:
            task_id: Task identifier.

        Returns:
            Task if found, None otherwise.
        """
        async with self._read() as conn:
            cursor = await conn.execute(
                "SELECT * FROM task_queue WHERE id = ?",
                (task_id,),
            )
            row = await cursor.fetchone()
        return self._row_to_task(row) if row else None

    async def update_task_status(
        self,
        task_id: str,
        status: TaskStatus,
        error_message: str | None = None,
    ) -> None:
        """Update task status.

        Args:
            task_id: Task identifier.
            status: New status.
            error_message: Error message if failed.
        """
        now = datetime.now(UTC).isoformat()

        async with self._write() as conn:
            if status == TaskStatus.PROCESSING:
                await conn.execute(
                    "UPDATE task_queue SET status = ?, started_at = ? WHERE id = ?",
                    (status.value, now, task_id),
                )
            elif status in (TaskStatus.COMPLETED, TaskStatus.FAILED):
                await conn.execute(
                    """
                    UPDATE task_queue
                    SET status = ?, completed_at = ?, error_message = ?
                    WHERE id = ?
                    """,
                    (status.value, now, error_message, task_id),
                )
            else:
                await conn.execute(
                    "UPDATE task_queue SET status = ? WHERE id = ?",
                    (status.value, task_id),
                )

    async def increment_retry(self, task_id: str) -> int:
        """Increment retry count for a task and set it back to pending.

        Args:
            task_id: Task identifier.

        Returns:
            New retry count.
        """
        async with self._write() as conn:
            cursor = await conn.execute(
                """
                UPDATE task_queue
                SET retry_count = retry_count + 1, status = 'pending'
                WHERE id = ?
                RETURNING retry_count
                """,
                (task_id,),
            )
            rows = list(await cursor.fetchall())
        return int(rows[0]["retry_count"]) if rows else 0

    async def fail_task(
        self,
        task: QueuedTask,
        error: str,
        max_attempts: int,
        fence: Fence | None = None,
    ) -> tuple[int, bool]:
        """Record a failed attempt and choose pending or DLQ atomically.

        Returns:
            (new retry count, True if the task moved to the DLQ).

        Raises:
            LeaseLostError: fence is given and is not the current live lease.
        """
        async with self._write() as conn:
            await self._check_fence(conn, fence)
            return await self._fail_task(conn, task, error, max_attempts)

    async def _fail_task(
        self,
        conn: aiosqlite.Connection,
        task: QueuedTask,
        error: str,
        max_attempts: int,
    ) -> tuple[int, bool]:
        # Only a runnable attempt can fail: a review already awaiting
        # delivery (its action succeeded and its notify is queued) stays so.
        cursor = await conn.execute(
            "UPDATE task_queue SET retry_count = retry_count + 1, "
            "status = 'pending', error_message = ? "
            "WHERE id = ? AND status IN ('pending', 'processing') "
            "RETURNING retry_count",
            (error, task.id),
        )
        rows = list(await cursor.fetchall())
        if not rows:
            return 0, False
        count = int(rows[0]["retry_count"])
        if count < max_attempts:
            return count, False
        await self._move_to_dlq(conn, task, error)
        return count, True

    async def get_pending_count(self) -> int:
        """Get count of pending tasks.

        Returns:
            Number of pending tasks.
        """
        async with self._read() as conn:
            cursor = await conn.execute(
                "SELECT COUNT(*) as count FROM task_queue WHERE status = 'pending'"
            )
            row = await cursor.fetchone()
        return row["count"] if row else 0

    async def get_queue_stats(self) -> dict[str, int]:
        """Get queue statistics by status.

        Returns:
            Dictionary of status -> count.
        """
        async with self._read() as conn:
            cursor = await conn.execute(
                """
                SELECT status, COUNT(*) as count
                FROM task_queue
                GROUP BY status
                """
            )
            rows = await cursor.fetchall()
        return {row["status"]: row["count"] for row in rows}

    # -------------------------------------------------------------------------
    # Dead Letter Queue Operations
    # -------------------------------------------------------------------------

    async def move_to_dlq(self, task: QueuedTask, error_message: str) -> None:
        """Move a failed task to the dead letter queue (one transaction).

        Args:
            task: Failed task.
            error_message: Final error message.
        """
        async with self._write() as conn:
            await self._move_to_dlq(conn, task, error_message)

    @staticmethod
    async def _move_to_dlq(
        conn: aiosqlite.Connection, task: QueuedTask, error_message: str
    ) -> None:
        await conn.execute(
            """
            INSERT INTO dead_letter_queue
                (id, original_task_id, task_type, payload, error_message)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                str(uuid.uuid4()),
                task.id,
                task.task_type.value,
                json.dumps(task.payload),
                error_message,
            ),
        )
        await conn.execute("DELETE FROM task_queue WHERE id = ?", (task.id,))

    async def get_dlq_count(self) -> int:
        """Get count of tasks in dead letter queue.

        Returns:
            Number of DLQ entries.
        """
        async with self._read() as conn:
            cursor = await conn.execute(
                "SELECT COUNT(*) as count FROM dead_letter_queue"
            )
            row = await cursor.fetchone()
        return row["count"] if row else 0

    async def get_dlq_entries(
        self,
        limit: int = 100,
        offset: int = 0,
        task_type: TaskType | None = None,
    ) -> list[DeadLetterEntry]:
        """Get entries from the dead letter queue.

        Args:
            limit: Maximum entries to return.
            offset: Number of entries to skip.
            task_type: Filter by task type (optional).

        Returns:
            List of DLQ entries.
        """
        async with self._read() as conn:
            if task_type:
                cursor = await conn.execute(
                    """
                    SELECT * FROM dead_letter_queue
                    WHERE task_type = ?
                    ORDER BY failed_at DESC
                    LIMIT ? OFFSET ?
                    """,
                    (task_type.value, limit, offset),
                )
            else:
                cursor = await conn.execute(
                    """
                    SELECT * FROM dead_letter_queue
                    ORDER BY failed_at DESC
                    LIMIT ? OFFSET ?
                    """,
                    (limit, offset),
                )
            rows = await cursor.fetchall()
        return [self._row_to_dlq_entry(row) for row in rows]

    async def get_dlq_entry(self, dlq_id: str) -> DeadLetterEntry | None:
        """Get a specific DLQ entry by ID.

        Args:
            dlq_id: DLQ entry identifier.

        Returns:
            DLQ entry if found, None otherwise.
        """
        async with self._read() as conn:
            return await self._fetch_dlq_entry(conn, dlq_id)

    async def _fetch_dlq_entry(
        self, conn: aiosqlite.Connection, dlq_id: str
    ) -> DeadLetterEntry | None:
        cursor = await conn.execute(
            "SELECT * FROM dead_letter_queue WHERE id = ?",
            (dlq_id,),
        )
        row = await cursor.fetchone()
        return self._row_to_dlq_entry(row) if row else None

    async def retry_from_dlq(
        self,
        dlq_id: str,
        priority: TaskPriority = TaskPriority.HIGH,
    ) -> str | None:
        """Move a DLQ entry back to the task queue for retry.

        One isolated transaction reads and consumes the DLQ entry, transfers
        (or creates) its claim and inserts the new task, so a concurrent
        second retry of the same entry is a no-op.

        Args:
            dlq_id: DLQ entry identifier.
            priority: Priority for the retried task.

        Returns:
            New task ID if successful, None if entry not found.

        Raises:
            ClaimConflictError: The entry's review key is held by another
                task, so retrying would duplicate that review.
        """
        async with self._write() as conn:
            entry = await self._fetch_dlq_entry(conn, dlq_id)
            if entry is None:
                return None
            task = QueuedTask(
                id=str(uuid.uuid4()),
                task_type=entry.task_type,
                priority=priority,
                payload=entry.payload,
                status=TaskStatus.PENDING,
                created_at=datetime.now(UTC),
            )
            key = await self._transfer_claim(conn, entry, task.id)
            await self._insert_task(conn, task, key)
            await conn.execute(
                "UPDATE review_decisions SET notify_task_id = ? "
                "WHERE notify_task_id = ?",
                (task.id, entry.original_task_id),
            )
            await conn.execute("DELETE FROM dead_letter_queue WHERE id = ?", (dlq_id,))
        return task.id

    async def _transfer_claim(
        self, conn: aiosqlite.Connection, entry: DeadLetterEntry, new_task_id: str
    ) -> str | None:
        """Point the entry's claim at new_task_id; return the claimed key."""
        cursor = await conn.execute(
            "UPDATE review_dedupe SET task_id = ? WHERE task_id = ? "
            "RETURNING dedupe_key",
            (new_task_id, entry.original_task_id),
        )
        rows = list(await cursor.fetchall())
        if rows:
            return str(rows[0]["dedupe_key"])
        if entry.task_type != TaskType.REVIEW_STAGED:
            return None
        key = review_key_from_payload(entry.payload)
        if key is None:
            return None
        holder = await self._get_claim(conn, key)
        if holder is not None:
            raise ClaimConflictError(key, holder.task_id)
        await self._insert_claim(
            conn, key, new_task_id, payload_entry_id(entry.payload)
        )
        return key

    async def delete_from_dlq(self, dlq_id: str) -> bool:
        """Permanently delete an entry from the DLQ.

        Args:
            dlq_id: DLQ entry identifier.

        Returns:
            True if deleted, False if not found.
        """
        async with self._write() as conn:
            cursor = await conn.execute(
                "DELETE FROM dead_letter_queue WHERE id = ? RETURNING id",
                (dlq_id,),
            )
            rows = list(await cursor.fetchall())
        return bool(rows)

    async def clear_dlq(self, task_type: TaskType | None = None) -> int:
        """Clear all entries from the DLQ.

        Args:
            task_type: Only clear entries of this type (optional).

        Returns:
            Number of entries deleted.
        """
        async with self._write() as conn:
            if task_type:
                cursor = await conn.execute(
                    "DELETE FROM dead_letter_queue WHERE task_type = ?",
                    (task_type.value,),
                )
            else:
                cursor = await conn.execute("DELETE FROM dead_letter_queue")
            deleted = cursor.rowcount
        return deleted

    async def get_dlq_stats(self) -> dict[str, int]:
        """Get DLQ statistics by task type.

        Returns:
            Dictionary of task_type -> count.
        """
        async with self._read() as conn:
            cursor = await conn.execute(
                """
                SELECT task_type, COUNT(*) as count
                FROM dead_letter_queue
                GROUP BY task_type
                """
            )
            rows = await cursor.fetchall()
        return {row["task_type"]: row["count"] for row in rows}

    def _row_to_dlq_entry(self, row: aiosqlite.Row) -> DeadLetterEntry:
        """Convert database row to DeadLetterEntry model."""
        return DeadLetterEntry(
            id=row["id"],
            original_task_id=row["original_task_id"],
            task_type=TaskType(row["task_type"]),
            payload=json.loads(row["payload"]),
            error_message=row["error_message"],
            failed_at=datetime.fromisoformat(row["failed_at"]),
        )

    # -------------------------------------------------------------------------
    # Decision Log Operations
    # -------------------------------------------------------------------------

    async def log_decision(
        self,
        task_id: str,
        entry_id: str | None,
        decision: str,
        confidence: float | None = None,
        reason: str | None = None,
        model_used: str | None = None,
        tokens_input: int | None = None,
        tokens_output: int | None = None,
    ) -> None:
        """Log a curation decision for auditing.

        Args:
            task_id: Associated task ID.
            entry_id: Entry being evaluated.
            decision: Decision made.
            confidence: Confidence score.
            reason: Decision reason.
            model_used: LLM model used.
            tokens_input: Input tokens consumed.
            tokens_output: Output tokens generated.
        """
        async with self._write() as conn:
            await self._insert_decision_log(
                conn,
                (
                    task_id,
                    entry_id,
                    decision,
                    confidence,
                    reason,
                    model_used,
                    tokens_input,
                    tokens_output,
                ),
            )

    @staticmethod
    async def _insert_decision_log(
        conn: aiosqlite.Connection, values: tuple[object, ...]
    ) -> None:
        await conn.execute(
            """
            INSERT INTO decision_log
                (task_id, entry_id, decision, confidence, reason,
                 model_used, tokens_input, tokens_output)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            values,
        )

    # -------------------------------------------------------------------------
    # Review decisions (one per entry revision)
    #
    # State model: record (decision + frozen action inputs, no notify) ->
    # store action succeeds -> finalize (applied_at + notify task + review
    # task to awaiting_delivery, one transaction) -> notify completes, which
    # completes the review. A review that fails before finalize retries or
    # goes to the DLQ without any deliverable notification.
    # -------------------------------------------------------------------------

    async def get_review_decision(
        self, entry_id: str, revision: int = 1
    ) -> StoredDecision | None:
        """Return the persisted decision for an entry revision, if any."""
        async with self._read() as conn:
            return await self._fetch_decision(conn, entry_id, revision)

    @staticmethod
    def _row_to_decision(row: aiosqlite.Row) -> StoredDecision:
        action = row["action"]
        return StoredDecision(
            decision_id=row["decision_id"],
            entry_id=row["entry_id"],
            revision=int(row["revision"]),
            task_id=row["task_id"],
            review=json.loads(row["review"]),
            merge_with=row["merge_with"],
            action=json.loads(action) if action is not None else None,
            notify_payload=json.loads(row["notify_payload"]),
            notify_task_id=row["notify_task_id"],
            store_ref=row["store_ref"],
            applied=row["applied_at"] is not None,
        )

    async def _fetch_decision(
        self, conn: aiosqlite.Connection, entry_id: str, revision: int
    ) -> StoredDecision | None:
        cursor = await conn.execute(
            "SELECT * FROM review_decisions WHERE entry_id = ? AND revision = ?",
            (entry_id, revision),
        )
        row = await cursor.fetchone()
        return self._row_to_decision(row) if row is not None else None

    async def _fetch_decision_by_id(
        self, conn: aiosqlite.Connection, decision_id: str
    ) -> StoredDecision | None:
        cursor = await conn.execute(
            "SELECT * FROM review_decisions WHERE decision_id = ?", (decision_id,)
        )
        row = await cursor.fetchone()
        return self._row_to_decision(row) if row is not None else None

    @staticmethod
    async def insert_decision_row(
        conn: aiosqlite.Connection, stored: StoredDecision, applied_at: str | None
    ) -> None:
        """Insert a review_decisions row (call inside a write transaction)."""
        await conn.execute(
            "INSERT INTO review_decisions "
            "(decision_id, entry_id, revision, task_id, review, merge_with, "
            "action, notify_payload, notify_task_id, store_ref, applied_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                stored.decision_id,
                stored.entry_id,
                stored.revision,
                stored.task_id,
                json.dumps(stored.review),
                stored.merge_with,
                json.dumps(stored.action) if stored.action is not None else None,
                json.dumps(stored.notify_payload),
                stored.notify_task_id,
                stored.store_ref,
                applied_at,
            ),
        )

    async def record_review_decision(
        self,
        task_id: str,
        review: dict[str, Any],
        notify_payload: dict[str, Any],
        merge_with: str | None = None,
        *,
        revision: int = 1,
        action: dict[str, Any] | None = None,
        fence: Fence | None = None,
    ) -> StoredDecision:
        """Persist an entry revision's decision, action inputs and audit row.

        One transaction. No notify task is created here: delivery becomes
        eligible only in finalize_review_decision, after the store action
        succeeded. An entry revision has at most one decision; when one
        already exists it is returned unchanged and nothing is written, so a
        re-run review can never record a second or conflicting decision.

        Args:
            task_id: Review task that made the decision.
            review: ReviewDecision as JSON-compatible dict (has entry_id).
            notify_payload: notify_decision task payload for the bridge.
            merge_with: Knowledge-store entry a merge decision targets.
            revision: Staging revision the decision belongs to.
            action: Frozen knowledge-store action inputs (None: no action).
            fence: Lease of the worker writing (None: unfenced caller).

        Returns:
            The entry revision's persisted decision.
        """
        entry_id = str(review["entry_id"])
        stored = StoredDecision(
            decision_id=str(uuid.uuid4()),
            entry_id=entry_id,
            revision=revision,
            task_id=task_id,
            review=review,
            merge_with=merge_with,
            action=action,
            notify_payload=notify_payload,
            notify_task_id=None,
            store_ref=None,
            applied=False,
        )
        async with self._write() as conn:
            await self._check_fence(conn, fence)
            existing = await self._fetch_decision(conn, entry_id, revision)
            if existing is not None:
                return existing
            await self.insert_decision_row(conn, stored, None)
            await self._link_task(conn, stored.decision_id, task_id)
            await self._insert_decision_log(
                conn,
                (
                    task_id,
                    entry_id,
                    review.get("decision"),
                    review.get("confidence"),
                    review.get("reason"),
                    review.get("model_used"),
                    review.get("tokens_input"),
                    review.get("tokens_output"),
                ),
            )
        return stored

    async def finalize_review_decision(
        self,
        decision_id: str,
        task_id: str,
        store_ref: str | None = None,
        fence: Fence | None = None,
    ) -> StoredDecision:
        """Mark the store action applied and make delivery eligible.

        One transaction: sets applied_at (and the store reference), creates
        the notify_decision task unless one exists, points the decision at
        the current review task and moves that task to awaiting_delivery
        until its notification completes. The previous and the current
        review task are both linked to the decision, so a second review of
        the same entry revision never strands the first: notify completion
        completes every linked review. Call only after the action succeeded
        (or when the decision has none).

        Raises:
            LeaseLostError: fence is given and is not the current live lease.
            ValueError: No such decision.
        """
        async with self._write() as conn:
            await self._check_fence(conn, fence)
            stored = await self._fetch_decision_by_id(conn, decision_id)
            if stored is None:
                raise ValueError(f"unknown review decision {decision_id}")
            notify_id = stored.notify_task_id
            if notify_id is None:
                notify = QueuedTask(
                    id=str(uuid.uuid4()),
                    task_type=TaskType.NOTIFY_DECISION,
                    priority=TaskPriority.HIGH,
                    payload=stored.notify_payload,
                )
                await self._insert_task(conn, notify)
                notify_id = notify.id
            await self._link_task(conn, decision_id, stored.task_id)
            await self._link_task(conn, decision_id, task_id)
            await conn.execute(
                "UPDATE review_decisions SET "
                "applied_at = COALESCE(applied_at, ?), "
                "store_ref = COALESCE(?, store_ref), "
                "notify_task_id = ?, task_id = ? WHERE decision_id = ?",
                (
                    datetime.now(UTC).isoformat(),
                    store_ref,
                    notify_id,
                    task_id,
                    decision_id,
                ),
            )
            if not await self._is_completed(conn, notify_id):
                await conn.execute(
                    "UPDATE task_queue SET status = ? "
                    "WHERE id = ? AND status = 'processing'",
                    (TaskStatus.AWAITING_DELIVERY.value, task_id),
                )
            final = await self._fetch_decision_by_id(conn, decision_id)
        return final if final is not None else stored

    @staticmethod
    async def _link_task(
        conn: aiosqlite.Connection, decision_id: str, task_id: str
    ) -> None:
        await conn.execute(
            "INSERT OR IGNORE INTO review_decision_tasks (decision_id, task_id) "
            "VALUES (?, ?)",
            (decision_id, task_id),
        )

    @staticmethod
    async def _is_completed(conn: aiosqlite.Connection, task_id: str) -> bool:
        cursor = await conn.execute(
            "SELECT 1 FROM task_queue WHERE id = ? AND status = ?",
            (task_id, TaskStatus.COMPLETED.value),
        )
        return await cursor.fetchone() is not None

    # -------------------------------------------------------------------------
    # Cost Tracking Operations
    # -------------------------------------------------------------------------

    async def record_cost(
        self,
        date: str,
        model: str,
        tokens_input: int,
        tokens_output: int,
        estimated_cost_usd: float,
    ) -> None:
        """Record or update cost for a model on a date.

        Args:
            date: Date string (YYYY-MM-DD).
            model: Model name.
            tokens_input: Input tokens used.
            tokens_output: Output tokens generated.
            estimated_cost_usd: Estimated cost in USD.
        """
        async with self._write() as conn:
            await conn.execute(
                """
                INSERT INTO cost_log
                    (date, model, tokens_input, tokens_output,
                     estimated_cost_usd, task_count)
                VALUES (?, ?, ?, ?, ?, 1)
                ON CONFLICT(date, model) DO UPDATE SET
                    tokens_input = tokens_input + excluded.tokens_input,
                    tokens_output = tokens_output + excluded.tokens_output,
                    estimated_cost_usd =
                        estimated_cost_usd + excluded.estimated_cost_usd,
                    task_count = task_count + 1
                """,
                (date, model, tokens_input, tokens_output, estimated_cost_usd),
            )

    async def get_daily_cost(self, date: str) -> float:
        """Get total cost for a specific date.

        Args:
            date: Date string (YYYY-MM-DD).

        Returns:
            Total cost in USD.
        """
        async with self._read() as conn:
            cursor = await conn.execute(
                "SELECT SUM(estimated_cost_usd) as total FROM cost_log WHERE date = ?",
                (date,),
            )
            row = await cursor.fetchone()
        if row is None:
            return 0.0
        return row["total"] or 0.0

    # -------------------------------------------------------------------------
    # Helper Methods
    # -------------------------------------------------------------------------

    def _row_to_task(self, row: aiosqlite.Row) -> QueuedTask:
        """Convert database row to QueuedTask model."""
        return QueuedTask(
            id=row["id"],
            task_type=TaskType(row["task_type"]),
            priority=TaskPriority(row["priority"]),
            payload=json.loads(row["payload"]),
            status=TaskStatus(row["status"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            started_at=(
                datetime.fromisoformat(row["started_at"]) if row["started_at"] else None
            ),
            completed_at=(
                datetime.fromisoformat(row["completed_at"])
                if row["completed_at"]
                else None
            ),
            retry_count=row["retry_count"],
            error_message=row["error_message"],
        )


async def init_db(db_path: Path | None = None) -> Repository:
    """Initialize database and return repository instance.

    Args:
        db_path: Path to database file. Defaults to ./curator.db.

    Returns:
        Connected repository instance.
    """
    if db_path is None:
        db_path = Path("./curator.db")

    repo = Repository(db_path)
    await repo.connect()
    return repo
