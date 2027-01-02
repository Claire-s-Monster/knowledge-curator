"""Retryable delivery of curation decisions to knowledge-bridge.

A notify_decision task carries a CurationDecision payload plus a stable
delivery_key, sent as the Idempotency-Key header. Failing to deliver raises,
so the queue's normal retry and DLQ path applies.
"""

from typing import Any

from knowledge_curator.clients import CurationDecision, KnowledgeBridgeClient
from knowledge_curator.database.repository import (
    decision_delivery_key,
    normalise_revision,
)


def notify_payload(decision: CurationDecision, revision: int = 1) -> dict[str, Any]:
    """Build a notify_decision task payload carrying its per-revision key."""
    payload = decision.model_dump()
    payload["revision"] = revision
    payload["delivery_key"] = decision_delivery_key(
        decision.entry_id, revision, decision.decision
    )
    return payload


async def deliver_decision(
    payload: dict[str, Any], bridge_client: KnowledgeBridgeClient | None
) -> None:
    """Send a persisted decision to the bridge.

    Raises:
        RuntimeError: No bridge client, or the bridge did not accept it.
    """
    decision = CurationDecision.model_validate(payload)
    if bridge_client is None:
        raise RuntimeError("bridge client unavailable")
    raw_key = payload.get("delivery_key")
    key = (
        raw_key
        if isinstance(raw_key, str) and raw_key
        else decision_delivery_key(
            decision.entry_id,
            normalise_revision(payload.get("revision")),
            decision.decision,
        )
    )
    if not await bridge_client.notify_decision(decision, idempotency_key=key):
        raise RuntimeError(f"bridge did not accept decision for {decision.entry_id}")
