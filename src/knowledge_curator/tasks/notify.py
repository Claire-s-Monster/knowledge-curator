"""Retryable delivery of curation decisions to knowledge-bridge.

A notify_decision task carries a CurationDecision payload. Failing to
deliver raises, so the queue's normal retry and DLQ path applies.
"""

from typing import Any

from knowledge_curator.clients import CurationDecision, KnowledgeBridgeClient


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
    if not await bridge_client.notify_decision(decision):
        raise RuntimeError(f"bridge did not accept decision for {decision.entry_id}")
