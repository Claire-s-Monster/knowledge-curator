"""Webhook event handlers for Knowledge Curator.

Maps webhook events to task queue operations.
"""

from dataclasses import dataclass

from loguru import logger

from knowledge_curator.clients import KnowledgeBridgeClient
from knowledge_curator.clients.bridge import CurationDecision
from knowledge_curator.core.models import TaskPriority, TaskType
from knowledge_curator.core.queue import TaskQueue
from knowledge_curator.database.repository import build_review_key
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
    return build_review_key(payload.source, payload.content, payload.entry_id)


class WebhookHandlers:
    """Handles webhook events by creating appropriate tasks."""

    def __init__(
        self,
        task_queue: TaskQueue,
        bridge_client: KnowledgeBridgeClient | None = None,
    ) -> None:
        """Initialize handlers with task queue.

        Args:
            task_queue: Task queue for creating tasks.
            bridge_client: Bridge client for duplicate-rejection notices
                (None skips the notice and logs a warning).
        """
        self.task_queue = task_queue
        self.bridge_client = bridge_client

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

        The claim and the task insert are one transaction, so a crash never
        leaves a claim without a task. A duplicate carrying a different
        entry_id is rejected at the bridge so it does not stay pending.

        Claims are permanent by design: a corrected learning under the same id
        is not re-reviewed, because session-intelligence learning dicts change
        on every use (success_count, last_used), so content-hash keys would
        recreate the flood.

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
        task_id, duplicate = await self.task_queue.enqueue_review_if_new(
            key,
            {
                "entry_id": payload.entry_id,
                "content": payload.content,
                "source": payload.source,
                "session_id": payload.session_id,
                "metadata": payload.metadata,
                "webhook_id": event.webhook_id,
            },
            priority=TaskPriority.HIGH,
        )
        if duplicate:
            logger.info(f"Duplicate learning.staged for {key}; existing task {task_id}")
            await self._reject_restaged_duplicate(payload, task_id)

        return HandleResult(task_id=task_id, duplicate=duplicate)

    async def _reject_restaged_duplicate(
        self, payload: StagedLearningPayload, existing_task_id: str
    ) -> None:
        """Tell the bridge a re-staged duplicate entry was rejected.

        Skipped when the entry_id matches the original task's (plain
        redelivery). Never raises: notification failure must not fail the
        webhook.
        """
        try:
            original = await self.task_queue.repo.get_task(existing_task_id)
            original_entry_id = (
                str(original.payload.get("entry_id", "unknown"))
                if original is not None
                else "unknown"
            )
            if original_entry_id.strip() == payload.entry_id.strip():
                return

            if self.bridge_client is None:
                logger.warning(
                    f"No bridge client; entry {payload.entry_id} left undecided "
                    f"(duplicate of {original_entry_id})"
                )
                return

            content_id = payload.content.get("id")
            ok = await self.bridge_client.notify_decision(
                CurationDecision(
                    entry_id=payload.entry_id,
                    decision="reject",
                    reason=(
                        f"duplicate of staged entry {original_entry_id} "
                        f"(learning {content_id})"
                    ),
                    confidence=1.0,
                )
            )
            if not ok:
                logger.warning(
                    f"Bridge rejected/failed duplicate notice for {payload.entry_id}"
                )
        except Exception as e:
            logger.warning(
                f"Failed to notify duplicate for entry {payload.entry_id}: {e}"
            )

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
