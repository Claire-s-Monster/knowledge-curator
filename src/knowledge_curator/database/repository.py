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
import json
import sqlite3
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

# Schema version for migrations
SCHEMA_VERSION = 1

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


@dataclass(frozen=True)
class Claim:
    """An enqueue-once claim: the task holding the key and its entry."""

    task_id: str
    entry_id: str | None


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
        """Create the schema, then migrate and reconcile in one write txn.

        BEGIN IMMEDIATE serializes the column checks and ALTERs across
        connections; a concurrent "duplicate column" is tolerated too.
        """
        await self.conn.executescript(SCHEMA_SQL)
        async with self._write() as conn:
            cursor = await conn.execute(
                "SELECT version FROM schema_version ORDER BY version DESC LIMIT 1"
            )
            if await cursor.fetchone() is None:
                await conn.execute(
                    "INSERT INTO schema_version (version) VALUES (?)",
                    (SCHEMA_VERSION,),
                )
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

    async def get_tasks_by_status(self, status: TaskStatus) -> list[QueuedTask]:
        """Get all tasks in a status, oldest first."""
        async with self._read() as conn:
            cursor = await conn.execute(
                "SELECT * FROM task_queue WHERE status = ? ORDER BY created_at ASC",
                (status.value,),
            )
            rows = await cursor.fetchall()
        return [self._row_to_task(row) for row in rows]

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
            await conn.execute(
                """
                INSERT INTO decision_log
                    (task_id, entry_id, decision, confidence, reason,
                     model_used, tokens_input, tokens_output)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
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
