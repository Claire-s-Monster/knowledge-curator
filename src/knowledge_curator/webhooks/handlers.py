"""Webhook event handlers for Knowledge Curator.

Maps webhook events to task queue operations.
"""

from dataclasses import dataclass

from loguru import logger

from knowledge_curator.core.models import TaskPriority, TaskType
from knowledge_curator.core.queue import TaskQueue
from knowledge_curator.database.repository import (
    Claim,
    build_review_key,
    duplicate_reject_payload,
    reject_notice_key,
)
from knowledge_curator.webhooks.models import (
    CurationRequestPayload,
    OutcomePayload,
    StagedLearningPayload,
    WebhookEvent,
    WebhookEventType,
)


@dataclass(frozen=True)
class HandleResult:
    """Outcome of handling a webhook event."""

    task_id: str | None
    duplicate: bool = False


def review_dedupe_key(payload: StagedLearningPayload) -> str:
    """Build the dedupe key for a staged learning.

    Uses the stable original learning id (content["id"], str or non-bool int,
    stripped) when present, else falls back to the stripped staged entry_id.
    Namespaced by normalised source (stripped, lowercased, default
    session-intelligence). The key is a JSON array, so delimiters inside any
    part cannot collide with another key.
    """
    return build_review_key(
        payload.source, payload.content, payload.entry_id, payload.revision
    )


class WebhookHandlers:
    """Handles webhook events by creating appropriate tasks."""

    def __init__(self, task_queue: TaskQueue) -> None:
        """Initialize handlers with task queue.

        Args:
            task_queue: Task queue for creating tasks.
        """
        self.task_queue = task_queue

    async def handle_event(self, event: WebhookEvent) -> HandleResult:
        """Route event to appropriate handler.

        Args:
            event: Webhook event to handle.

        Returns:
            HandleResult with the task ID (existing task for duplicates).

        Raises:
            ValueError: If event type is unknown.
        """
        handlers = {
            WebhookEventType.LEARNING_STAGED: self._handle_learning_staged,
            WebhookEventType.OUTCOME_REPORTED: self._handle_outcome_reported,
            WebhookEventType.CURATION_REQUESTED: self._handle_curation_requested,
        }

        handler = handlers.get(event.event_type)
        if handler is None:
            raise ValueError(f"Unknown event type: {event.event_type}")

        return await handler(event)

    async def _handle_learning_staged(self, event: WebhookEvent) -> HandleResult:
        """Handle learning.staged events.

        Creates a review_staged_entry task with HIGH priority, unless the same
        learning was already claimed (see review_dedupe_key), in which case no
        task is created and the existing task ID is returned as a duplicate.

        The claim and the task insert are one isolated transaction. A
        duplicate whose entry_id differs from the claim's recorded canonical
        entry gets a persisted, enqueue-once reject notice (delivered by the
        worker with normal retry/DLQ) before the webhook is acknowledged.

        Claims are permanent per revision: a corrected learning under the same
        id is not re-reviewed, because session-intelligence learning dicts
        change on every use (success_count, last_used), so content-hash keys
        would recreate the flood. A legitimate re-review starts only when the
        bridge reopens the entry and stages it with a higher revision, which
        claims a new key and gets its own decision and delivery key.

        Args:
            event: Webhook event.

        Returns:
            HandleResult with task ID and duplicate flag.
        """
        payload = StagedLearningPayload.model_validate(event.payload)

        logger.info(
            f"Handling learning.staged: entry_id={payload.entry_id}, "
            f"source={payload.source}"
        )

        key = review_dedupe_key(payload)
        task_id, claim = await self.task_queue.enqueue_if_unclaimed(
            TaskType.REVIEW_STAGED,
            key,
            {
                "entry_id": payload.entry_id,
                "content": payload.content,
                "source": payload.source,
                "session_id": payload.session_id,
                "metadata": payload.metadata,
                "revision": payload.revision,
                "webhook_id": event.webhook_id,
            },
            priority=TaskPriority.HIGH,
        )
        if claim is not None:
            logger.info(f"Duplicate learning.staged for {key}; existing task {task_id}")
            await self._queue_duplicate_reject(payload, claim)

        return HandleResult(task_id=task_id, duplicate=claim is not None)

    async def _queue_duplicate_reject(
        self, payload: StagedLearningPayload, claim: Claim
    ) -> None:
        """Persist a one-time bridge rejection for a re-staged duplicate.

        Rejects only when the claim's canonical entry is known and differs
        from this entry (a plain redelivery of the canonical entry, or an
        unknown canonical entry, is never rejected).
        """
        entry_id = payload.entry_id.strip()
        if claim.entry_id is None:
            logger.warning(
                f"Duplicate entry {entry_id} left undecided: canonical entry "
                f"of task {claim.task_id} is unknown"
            )
            return
        if claim.entry_id == entry_id:
            return

        _, existing = await self.task_queue.enqueue_if_unclaimed(
            TaskType.NOTIFY_DECISION,
            reject_notice_key(entry_id, payload.revision),
            duplicate_reject_payload(
                entry_id, claim.entry_id, payload.content.get("id"), payload.revision
            ),
            priority=TaskPriority.HIGH,
        )
        if existing is None:
            logger.info(f"Queued duplicate rejection for entry {entry_id}")

    async def _handle_outcome_reported(self, event: WebhookEvent) -> HandleResult:
        """Handle outcome.reported events.

        Creates a process_feedback task with NORMAL priority.

        Args:
            event: Webhook event.

        Returns:
            Task ID.
        """
        payload = OutcomePayload.model_validate(event.payload)

        logger.info(
            f"Handling outcome.reported: knowledge_id={payload.knowledge_id}, "
            f"outcome={payload.outcome}"
        )

        task_id = await self.task_queue.enqueue(
            task_type=TaskType.PROCESS_FEEDBACK,
            payload={
                "session_id": payload.session_id,
                "knowledge_id": payload.knowledge_id,
                "outcome": payload.outcome,
                "notes": payload.notes,
                "context": payload.context,
                "webhook_id": event.webhook_id,
            },
            priority=TaskPriority.NORMAL,
        )

        return HandleResult(task_id=task_id)

    async def _handle_curation_requested(self, event: WebhookEvent) -> HandleResult:
        """Handle curation.requested events (manual review).

        Creates a manual_review task with priority based on request.

        Args:
            event: Webhook event.

        Returns:
            Task ID.
        """
        payload = CurationRequestPayload.model_validate(event.payload)

        # Map priority string to TaskPriority
        priority_map = {
            "low": TaskPriority.LOW,
            "normal": TaskPriority.NORMAL,
            "high": TaskPriority.HIGH,
            "critical": TaskPriority.CRITICAL,
        }
        priority = priority_map.get(payload.priority, TaskPriority.NORMAL)

        logger.info(
            f"Handling curation.requested: entry_id={payload.entry_id}, "
            f"priority={payload.priority}, requester={payload.requester}"
        )

        task_id = await self.task_queue.enqueue(
            task_type=TaskType.MANUAL_REVIEW,
            payload={
                "entry_id": payload.entry_id,
                "reason": payload.reason,
                "requester": payload.requester,
                "webhook_id": event.webhook_id,
            },
            priority=priority,
        )

        return HandleResult(task_id=task_id)
