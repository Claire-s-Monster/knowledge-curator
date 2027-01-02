"""Schema migration v3 (runs once, inside the schema init transaction).

1. worker_lease gains generation (write fencing) and host (same-host takeover).
2. review_decisions is rebuilt keyed by (entry_id, revision) with frozen
   action inputs; notify_task_id becomes nullable (NULL until the action ran).
3. Legacy fallback notify_decision tasks (queued by pre-v2 reviews when the
   bridge call failed) are adopted as the resumable decision of their still
   live review, so recovery never re-runs the LLM or queues a competing
   notification. Conflicting legacy decisions flag the review for repair.
4. A notification queued before its decision's store action ran (the old
   R9 ordering) is withdrawn while its review is still live; finalize
   re-creates it, with the same payload and delivery key, after the action.
"""

import json
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import aiosqlite
from loguru import logger

from knowledge_curator.core.models import TaskStatus, TaskType
from knowledge_curator.core.store_actions import (
    legacy_promote_action,
    merge_action,
    needs_repair_action,
)
from knowledge_curator.database.repository import (
    REVIEW_DECISIONS_DDL,
    REVIEW_DECISIONS_NOTIFY_INDEX,
    Repository,
    StoredDecision,
    decision_delivery_key,
    parse_payload,
    payload_entry_id,
)

V3_COLUMNS = (
    (
        "worker_lease",
        "generation",
        "ALTER TABLE worker_lease ADD COLUMN generation INTEGER NOT NULL DEFAULT 0",
    ),
    (
        "worker_lease",
        "host",
        "ALTER TABLE worker_lease ADD COLUMN host TEXT NOT NULL DEFAULT ''",
    ),
)

LEGACY_MODEL = "legacy"
REPAIR_PREFIX = "needs repair:"


@dataclass(frozen=True)
class LiveReview:
    """A review task that will still run (queued, processing or in the DLQ)."""

    task_id: str
    payload: dict[str, Any]
    dlq_id: str | None = None


@dataclass(frozen=True)
class LegacyNotify:
    """A notify_decision task no decision row accounts for."""

    task_id: str
    payload: dict[str, Any]
    status: str
    in_dlq: bool


async def migrate_v3(conn: aiosqlite.Connection) -> None:
    """Run every v3 step (idempotent; see module docstring)."""
    for table, column, ddl in V3_COLUMNS:
        await Repository._add_column(conn, table, column, ddl)
    await _rebuild_review_decisions(conn)
    live = await _live_reviews(conn)
    await _reconcile_legacy_notifies(conn, live)
    await _withdraw_early_notifies(conn, live)


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _str_or_none(value: object) -> str | None:
    return value if isinstance(value, str) else None


async def _task_payload(
    conn: aiosqlite.Connection, task_id: str | None
) -> dict[str, Any] | None:
    if task_id is None:
        return None
    cursor = await conn.execute(
        "SELECT payload FROM task_queue WHERE id = ? UNION ALL "
        "SELECT payload FROM dead_letter_queue WHERE original_task_id = ? LIMIT 1",
        (task_id, task_id),
    )
    row = await cursor.fetchone()
    return parse_payload(row["payload"]) if row is not None else None


def legacy_action(
    entry_id: str,
    review: dict[str, Any],
    merge_with: str | None,
    review_payload: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Rebuild a legacy decision's action inputs from its review payload.

    A legacy promote becomes a legacy_promote action: the old code may
    already have created the store entry without an operation marker, so it
    is matched by content first and created (with the marker) only when
    confirmed absent (see core.store_actions.LEGACY_PROMOTE).
    """
    decision = review.get("decision")
    if decision == "promote":
        content = review_payload.get("content") if review_payload else None
        if not isinstance(content, dict) or not content:
            return needs_repair_action(entry_id, "promote has no content snapshot")
        try:
            return legacy_promote_action(
                entry_id,
                content,
                _str_or_none(review_payload.get("source")) if review_payload else None,
                _str_or_none(review_payload.get("session_id"))
                if review_payload
                else None,
            )
        except (TypeError, AttributeError) as e:
            return needs_repair_action(entry_id, f"unusable content snapshot: {e}")
    merged = review.get("merged_content")
    if decision == "merge" and merge_with and isinstance(merged, dict) and merged:
        return merge_action(entry_id, merge_with, merged)
    return None


def _notify_payload(entry_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    """A legacy notify payload with its revision and delivery key filled in."""
    filled = {**payload, "entry_id": entry_id}
    filled.setdefault("revision", 1)
    if not filled.get("delivery_key"):
        filled["delivery_key"] = decision_delivery_key(
            entry_id, 1, str(payload.get("decision"))
        )
    return filled


async def _rebuild_review_decisions(conn: aiosqlite.Connection) -> None:
    """Convert a v2 (entry_id primary key) table to the revision layout."""
    cursor = await conn.execute(
        "SELECT 1 FROM pragma_table_info('review_decisions') WHERE name = 'decision_id'"
    )
    if await cursor.fetchone() is not None:
        return
    await conn.execute("ALTER TABLE review_decisions RENAME TO review_decisions_v2")
    await conn.execute(REVIEW_DECISIONS_DDL)
    cursor = await conn.execute("SELECT * FROM review_decisions_v2")
    for row in await cursor.fetchall():
        entry_id = str(row["entry_id"])
        review = json.loads(row["review"])
        notify = await _task_payload(conn, row["notify_task_id"]) or {
            "entry_id": entry_id,
            "decision": review.get("decision"),
            "reason": review.get("reason", ""),
            "confidence": review.get("confidence", 0.0),
            "merged_content": review.get("merged_content"),
            "similar_entries": review.get("similar_entries", []),
        }
        action = legacy_action(
            entry_id,
            review,
            row["merge_with"],
            await _task_payload(conn, row["task_id"]),
        )
        stored = StoredDecision(
            decision_id=str(uuid.uuid4()),
            entry_id=entry_id,
            revision=1,
            task_id=row["task_id"],
            review=review,
            merge_with=row["merge_with"],
            action=action,
            notify_payload=_notify_payload(entry_id, notify),
            notify_task_id=row["notify_task_id"],
            store_ref=None,
            applied=row["applied_at"] is not None,
        )
        await Repository.insert_decision_row(conn, stored, row["applied_at"])
    await conn.execute("DROP TABLE review_decisions_v2")
    await conn.execute(REVIEW_DECISIONS_NOTIFY_INDEX)


async def _live_reviews(conn: aiosqlite.Connection) -> dict[str, LiveReview]:
    """Map each entry to its oldest review that will still run."""
    live: dict[str, LiveReview] = {}
    cursor = await conn.execute(
        "SELECT id, payload FROM task_queue WHERE task_type = ? "
        "AND status IN ('pending', 'processing') ORDER BY created_at, rowid",
        (TaskType.REVIEW_STAGED.value,),
    )
    for row in await cursor.fetchall():
        entry_id = payload_entry_id(row["payload"])
        if entry_id is not None and entry_id not in live:
            live[entry_id] = LiveReview(row["id"], parse_payload(row["payload"]) or {})
    cursor = await conn.execute(
        "SELECT id, original_task_id, payload FROM dead_letter_queue "
        "WHERE task_type = ? ORDER BY failed_at, rowid",
        (TaskType.REVIEW_STAGED.value,),
    )
    for row in await cursor.fetchall():
        entry_id = payload_entry_id(row["payload"])
        if entry_id is not None and entry_id not in live:
            live[entry_id] = LiveReview(
                row["original_task_id"], parse_payload(row["payload"]) or {}, row["id"]
            )
    return live


async def _legacy_notifies(
    conn: aiosqlite.Connection,
) -> dict[str, list[LegacyNotify]]:
    """Unclaimed notify tasks no decision row references, oldest first."""
    found: dict[str, list[LegacyNotify]] = {}
    queued = await conn.execute(
        "SELECT id, payload, status FROM task_queue WHERE task_type = ? "
        "AND dedupe_key IS NULL AND NOT EXISTS ("
        "SELECT 1 FROM review_decisions d WHERE d.notify_task_id = task_queue.id) "
        "ORDER BY created_at, rowid",
        (TaskType.NOTIFY_DECISION.value,),
    )
    rows = [
        (r["id"], r["payload"], r["status"], False) for r in await queued.fetchall()
    ]
    dead = await conn.execute(
        "SELECT original_task_id, payload FROM dead_letter_queue WHERE task_type = ? "
        "AND original_task_id NOT IN (SELECT task_id FROM review_dedupe) "
        "AND NOT EXISTS (SELECT 1 FROM review_decisions d "
        "WHERE d.notify_task_id = dead_letter_queue.original_task_id) "
        "ORDER BY failed_at, rowid",
        (TaskType.NOTIFY_DECISION.value,),
    )
    rows += [(r[0], r[1], "dead", True) for r in await dead.fetchall()]
    for task_id, raw, status, in_dlq in rows:
        payload = parse_payload(raw)
        entry_id = payload_entry_id(raw)
        if payload is None or entry_id is None:
            continue
        found.setdefault(entry_id, []).append(
            LegacyNotify(task_id, payload, status, in_dlq)
        )
    return found


async def _has_decision(conn: aiosqlite.Connection, entry_id: str) -> bool:
    cursor = await conn.execute(
        "SELECT 1 FROM review_decisions WHERE entry_id = ?", (entry_id,)
    )
    return await cursor.fetchone() is not None


async def _reconcile_legacy_notifies(
    conn: aiosqlite.Connection, live: dict[str, LiveReview]
) -> None:
    """Adopt each live review's legacy notification as its decision."""
    legacy = await _legacy_notifies(conn)
    for entry_id, notifies in legacy.items():
        review = live.get(entry_id)
        if review is None or await _has_decision(conn, entry_id):
            continue
        decisions = sorted({str(n.payload.get("decision")) for n in notifies})
        if len(decisions) > 1:
            message = (
                f"{REPAIR_PREFIX} conflicting legacy decisions {decisions} "
                f"for entry {entry_id}"
            )
            await _flag_for_repair(conn, review, message)
            await _park_notifies(conn, notifies, message)
            continue
        await _adopt(conn, entry_id, review, notifies)


async def _park_notifies(
    conn: aiosqlite.Connection, notifies: list[LegacyNotify], message: str
) -> None:
    """Move every undelivered notice of a repair-flagged review to the DLQ.

    None of them may decide the entry until an operator resolves the
    conflict; only an explicit DLQ retry releases one. Already delivered
    notices cannot be withdrawn and are left as they are.
    """
    for notify in notifies:
        if notify.in_dlq:
            await conn.execute(
                "UPDATE dead_letter_queue SET error_message = ? "
                "WHERE original_task_id = ?",
                (message, notify.task_id),
            )
            continue
        if notify.status == TaskStatus.COMPLETED.value:
            continue
        await conn.execute(
            "INSERT INTO dead_letter_queue "
            "(id, original_task_id, task_type, payload, error_message) "
            "SELECT ?, id, task_type, payload, ? FROM task_queue WHERE id = ?",
            (str(uuid.uuid4()), message, notify.task_id),
        )
        await conn.execute("DELETE FROM task_queue WHERE id = ?", (notify.task_id,))


async def _flag_for_repair(
    conn: aiosqlite.Connection, review: LiveReview, message: str
) -> None:
    """Stop an ambiguous review and surface it (failed task or DLQ note)."""
    if review.dlq_id is not None:
        await conn.execute(
            "UPDATE dead_letter_queue SET error_message = ? WHERE id = ?",
            (message, review.dlq_id),
        )
    else:
        await conn.execute(
            "UPDATE task_queue SET status = ?, completed_at = ?, error_message = ? "
            "WHERE id = ?",
            (TaskStatus.FAILED.value, _now(), message, review.task_id),
        )
    logger.warning(f"Review {review.task_id} {message}")


async def _adopt(
    conn: aiosqlite.Connection,
    entry_id: str,
    review: LiveReview,
    notifies: list[LegacyNotify],
) -> None:
    """Record the legacy decision; keep one notification, drop duplicates."""
    canonical = next((n for n in notifies if n.status == "completed"), notifies[0])
    payload = canonical.payload
    confidence = payload.get("confidence")
    decision = {
        "entry_id": entry_id,
        "decision": str(payload.get("decision")),
        "confidence": float(confidence)
        if isinstance(confidence, (int, float))
        else 0.0,
        "reason": str(payload.get("reason", "")),
        "similar_entries": payload.get("similar_entries") or [],
        "merged_content": payload.get("merged_content"),
        "model_used": LEGACY_MODEL,
        "tokens_input": 0,
        "tokens_output": 0,
    }
    action = legacy_action(entry_id, decision, None, review.payload)
    for other in notifies:
        if other is not canonical and other.status != TaskStatus.COMPLETED.value:
            await _drop_notify(conn, other.task_id)
    stored = StoredDecision(
        decision_id=str(uuid.uuid4()),
        entry_id=entry_id,
        revision=1,
        task_id=review.task_id,
        review=decision,
        merge_with=None,
        action=action,
        notify_payload=_notify_payload(entry_id, payload),
        notify_task_id=canonical.task_id,
        store_ref=None,
        applied=action is None,
    )
    await Repository.insert_decision_row(
        conn, stored, _now() if action is None else None
    )


async def _drop_notify(conn: aiosqlite.Connection, task_id: str) -> None:
    """Delete an undelivered notification (queued or dead-lettered)."""
    await conn.execute(
        "DELETE FROM task_queue WHERE id = ? AND status != ?",
        (task_id, TaskStatus.COMPLETED.value),
    )
    await conn.execute(
        "DELETE FROM dead_letter_queue WHERE original_task_id = ?", (task_id,)
    )


async def _withdraw_early_notifies(
    conn: aiosqlite.Connection, live: dict[str, LiveReview]
) -> None:
    """Withdraw undelivered notifications of decisions whose action is pending.

    Only while the entry's review is still live, so finalize re-creates the
    notification after the action succeeds.
    """
    cursor = await conn.execute(
        "SELECT d.decision_id, d.entry_id, d.notify_task_id FROM review_decisions d "
        "LEFT JOIN task_queue t ON t.id = d.notify_task_id "
        "WHERE d.applied_at IS NULL AND d.action IS NOT NULL "
        "AND d.notify_task_id IS NOT NULL "
        "AND (t.status IS NULL OR t.status != ?)",
        (TaskStatus.COMPLETED.value,),
    )
    for row in await cursor.fetchall():
        if row["entry_id"] not in live:
            continue
        await _drop_notify(conn, row["notify_task_id"])
        await conn.execute(
            "UPDATE review_decisions SET notify_task_id = NULL WHERE decision_id = ?",
            (row["decision_id"],),
        )
