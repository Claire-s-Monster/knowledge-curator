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

from knowledge_curator.core.models import (
    DeadLetterEntry,
    QueuedTask,
    TaskPriority,
    TaskStatus,
    TaskType,
)

# Schema version for migrations. 2: claim columns, legacy trigger drop,
# claim entry_id backfill and review reconciliation (run once).
SCHEMA_VERSION = 2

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

-- One persisted curation decision per staged entry. It is written in the
-- same transaction as its notify_decision task, so a recovered review
-- resumes from it instead of re-running the LLM.
CREATE TABLE IF NOT EXISTS review_decisions (
    entry_id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL,
    review JSON NOT NULL,
    merge_with TEXT,
    notify_task_id TEXT NOT NULL,
    applied_at TIMESTAMP,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Single-worker lease per database (owner id plus expiry, renewed by a
-- heartbeat). Only the holder may run or recover tasks.
CREATE TABLE IF NOT EXISTS worker_lease (
    name TEXT PRIMARY KEY,
    owner TEXT NOT NULL,
    expires_at REAL NOT NULL
);

-- Indexes for efficient queries
CREATE INDEX IF NOT EXISTS idx_task_status ON task_queue(status);
CREATE INDEX IF NOT EXISTS idx_task_priority ON task_queue(priority, created_at);
CREATE INDEX IF NOT EXISTS idx_task_type ON task_queue(task_type);
CREATE INDEX IF NOT EXISTS idx_decision_entry ON decision_log(entry_id);
CREATE INDEX IF NOT EXISTS idx_decision_task ON decision_log(task_id);
CREATE INDEX IF NOT EXISTS idx_cost_date ON cost_log(date);
"""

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
    """The persisted curation decision of a staged entry."""

    entry_id: str
    task_id: str
    review: dict[str, Any]
    merge_with: str | None
    notify_task_id: str
    applied: bool


class LeaseLostError(Exception):
    """This worker does not hold the queue lease."""


class ClaimConflictError(Exception):
    """A DLQ retry would duplicate a job whose key another task holds."""

    def __init__(self, dedupe_key: str, task_id: str) -> None:
        """Record the conflicting key and the task holding it."""
        super().__init__(f"key {dedupe_key} is already held by task {task_id}")
        self.dedupe_key = dedupe_key
        self.task_id = task_id


def build_review_key(source: object, content: dict[str, Any], entry_id: object) -> str:
    """Build the review dedupe key for a staged learning.

    Source is stripped, lowercased and defaults to session-intelligence. The
    stable original learning id (content["id"], str or non-bool int, stripped)
    is preferred; otherwise the stripped staged entry_id is used. The key is a
    JSON array, so delimiter characters in any part cannot cause collisions.
    """
    src = (source.strip().lower() if isinstance(source, str) else "") or (
        DEFAULT_REVIEW_SOURCE
    )
    raw_id = content.get("id")
    if isinstance(raw_id, (str, int)) and not isinstance(raw_id, bool):
        learning_id = str(raw_id).strip()
        if learning_id:
            return json.dumps([src, "learning", learning_id])
    entry = str(entry_id).strip() if entry_id is not None else ""
    return json.dumps([src, "entry", entry])


def reject_notice_key(entry_id: str) -> str:
    """Key for the one-time duplicate rejection notice of a staged entry."""
    return json.dumps(["reject", entry_id.strip()])


def decision_delivery_key(entry_id: str, decision: str) -> str:
    """Stable idempotency key of one decision delivery for an entry."""
    raw = json.dumps([entry_id, decision]).encode()
    return hashlib.sha256(raw).hexdigest()


def duplicate_reject_payload(
    entry_id: str, original_entry_id: str, content_id: object
) -> dict[str, Any]:
    """Build the notify_decision payload rejecting a re-staged duplicate."""
    return {
        "entry_id": entry_id,
        "decision": "reject",
        "reason": (
            f"duplicate of staged entry {original_entry_id} (learning {content_id})"
        ),
        "confidence": 1.0,
        "delivery_key": decision_delivery_key(entry_id, "reject"),
    }


def _parse_payload(raw_payload: object) -> dict[str, Any] | None:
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
    payload = _parse_payload(raw_payload)
    if payload is None:
        return None
    content = payload.get("content")
    key = build_review_key(
        payload.get("source"),
        content if isinstance(content, dict) else {},
        payload.get("entry_id"),
    )
    # No learning id and no entry id: nothing identifies the learning.
    return None if key.endswith('"entry", ""]') else key


def payload_entry_id(raw_payload: object) -> str | None:
    """Return the stripped staged entry_id of a stored payload, if any."""
    payload = _parse_payload(raw_payload)
    raw = payload.get("entry_id") if payload is not None else None
    entry = str(raw).strip() if raw is not None else ""
    return entry or None


def _content_id(raw_payload: object) -> object:
    payload = _parse_payload(raw_payload) or {}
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
        notice = QueuedTask(
            id=str(uuid.uuid4()),
            task_type=TaskType.NOTIFY_DECISION,
            priority=TaskPriority.HIGH,
            payload=duplicate_reject_payload(
                entry_id, str(claim.entry_id), _content_id(row["payload"])
            ),
        )
        await self._enqueue_claimed(conn, reject_notice_key(entry_id), notice)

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

    async def acquire_worker_lease(self, owner: str, ttl: float) -> bool:
        """Take the worker lease if it is free, expired or already ours.

        Args:
            owner: Unique id of the acquiring worker.
            ttl: Seconds until the lease expires unless renewed.

        Returns:
            True if owner now holds the lease.
        """
        now = time.time()
        async with self._write() as conn:
            cursor = await conn.execute(
                "INSERT INTO worker_lease (name, owner, expires_at) VALUES (?, ?, ?) "
                "ON CONFLICT(name) DO UPDATE SET owner = excluded.owner, "
                "expires_at = excluded.expires_at "
                "WHERE worker_lease.owner = excluded.owner "
                "OR worker_lease.expires_at < ? "
                "RETURNING owner",
                (WORKER_LEASE, owner, now + ttl, now),
            )
            rows = list(await cursor.fetchall())
        return bool(rows)

    async def renew_worker_lease(self, owner: str, ttl: float) -> bool:
        """Extend owner's lease; False if another worker has taken it."""
        async with self._write() as conn:
            cursor = await conn.execute(
                "UPDATE worker_lease SET expires_at = ? WHERE name = ? AND owner = ? "
                "RETURNING owner",
                (time.time() + ttl, WORKER_LEASE, owner),
            )
            rows = list(await cursor.fetchall())
        return bool(rows)

    async def release_worker_lease(self, owner: str) -> None:
        """Give up owner's lease (no-op if another worker holds it)."""
        async with self._write() as conn:
            await conn.execute(
                "DELETE FROM worker_lease WHERE name = ? AND owner = ?",
                (WORKER_LEASE, owner),
            )

    @staticmethod
    async def _holds_lease(conn: aiosqlite.Connection, owner: str) -> bool:
        cursor = await conn.execute(
            "SELECT 1 FROM worker_lease WHERE name = ? AND owner = ? "
            "AND expires_at >= ?",
            (WORKER_LEASE, owner, time.time()),
        )
        return await cursor.fetchone() is not None

    async def recover_abandoned_tasks(self, owner: str, max_attempts: int) -> int:
        """Return tasks stranded in 'processing' to the retry path.

        Runs only for the live lease holder: a task can be processing only
        under a lease, and owner could take the lease only once the previous
        holder's expired, so every processing task belongs to a dead worker.
        Each counts as a failed attempt (pending or DLQ, decided atomically
        per task); dedupe claims are untouched.

        Raises:
            LeaseLostError: owner does not hold a live lease.
        """
        async with self._write() as conn:
            if not await self._holds_lease(conn, owner):
                raise LeaseLostError(f"worker {owner} does not hold the queue lease")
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
        self, task: QueuedTask, error: str, max_attempts: int
    ) -> tuple[int, bool]:
        """Record a failed attempt and choose pending or DLQ atomically.

        Returns:
            (new retry count, True if the task moved to the DLQ).
        """
        async with self._write() as conn:
            return await self._fail_task(conn, task, error, max_attempts)

    async def _fail_task(
        self,
        conn: aiosqlite.Connection,
        task: QueuedTask,
        error: str,
        max_attempts: int,
    ) -> tuple[int, bool]:
        cursor = await conn.execute(
            "UPDATE task_queue SET retry_count = retry_count + 1, "
            "status = 'pending', error_message = ? WHERE id = ? "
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
    # Review decisions (one per entry, written with its notify task)
    # -------------------------------------------------------------------------

    async def get_review_decision(self, entry_id: str) -> StoredDecision | None:
        """Return the persisted decision for a staged entry, if any."""
        async with self._read() as conn:
            return await self._fetch_decision(conn, entry_id)

    @staticmethod
    async def _fetch_decision(
        conn: aiosqlite.Connection, entry_id: str
    ) -> StoredDecision | None:
        cursor = await conn.execute(
            "SELECT * FROM review_decisions WHERE entry_id = ?", (entry_id,)
        )
        row = await cursor.fetchone()
        if row is None:
            return None
        return StoredDecision(
            entry_id=row["entry_id"],
            task_id=row["task_id"],
            review=json.loads(row["review"]),
            merge_with=row["merge_with"],
            notify_task_id=row["notify_task_id"],
            applied=row["applied_at"] is not None,
        )

    async def record_review_decision(
        self,
        task_id: str,
        review: dict[str, Any],
        notify_payload: dict[str, Any],
        merge_with: str | None = None,
    ) -> StoredDecision:
        """Persist an entry's decision, its audit row and its notify task.

        One transaction: either all three rows commit or none do. An entry
        has at most one decision (primary key); when one already exists it
        is returned unchanged and nothing is written, so a re-run review can
        never enqueue a second or conflicting decision.

        Args:
            task_id: Review task that made the decision.
            review: ReviewDecision as JSON-compatible dict (has entry_id).
            notify_payload: notify_decision task payload for the bridge.
            merge_with: Knowledge-store entry a merge decision targets.

        Returns:
            The entry's persisted decision.
        """
        entry_id = str(review["entry_id"])
        async with self._write() as conn:
            existing = await self._fetch_decision(conn, entry_id)
            if existing is not None:
                return existing
            notify = QueuedTask(
                id=str(uuid.uuid4()),
                task_type=TaskType.NOTIFY_DECISION,
                priority=TaskPriority.HIGH,
                payload=notify_payload,
            )
            await self._insert_task(conn, notify)
            await conn.execute(
                "INSERT INTO review_decisions "
                "(entry_id, task_id, review, merge_with, notify_task_id) "
                "VALUES (?, ?, ?, ?, ?)",
                (entry_id, task_id, json.dumps(review), merge_with, notify.id),
            )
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
        return StoredDecision(entry_id, task_id, review, merge_with, notify.id, False)

    async def mark_decision_applied(self, entry_id: str) -> None:
        """Record that the decision's knowledge-store action has run."""
        async with self._write() as conn:
            await conn.execute(
                "UPDATE review_decisions SET applied_at = ? "
                "WHERE entry_id = ? AND applied_at IS NULL",
                (datetime.now(UTC).isoformat(), entry_id),
            )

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
