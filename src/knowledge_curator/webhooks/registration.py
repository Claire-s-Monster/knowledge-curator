"""Idempotent webhook subscription registration with knowledge-bridge."""

from __future__ import annotations

from typing import TYPE_CHECKING

from loguru import logger

if TYPE_CHECKING:
    from knowledge_curator.clients import KnowledgeBridgeClient


async def ensure_webhook_registration(
    bridge: KnowledgeBridgeClient,
    *,
    subscriber: str,
    endpoint: str,
    events: list[str],
) -> str | None:
    """Ensure exactly one correct subscription exists for subscriber+endpoint.

    Returns:
        The id of the healthy subscription, or None if the caller should retry.
    """
    rows = await bridge.list_webhooks()
    if rows is None:
        logger.warning("Could not list webhooks from knowledge-bridge; will retry")
        return None

    matches = [
        r
        for r in rows
        if r.get("subscriber") == subscriber and r.get("endpoint") == endpoint
    ]
    wanted = set(events)

    if len(matches) == 1:
        row = matches[0]
        row_events = set(row.get("events") or [])
        if row.get("active", True) and row_events == wanted:
            logger.info(f"webhook subscription OK: {row.get('id')}")
            return str(row.get("id"))

    old_events: set[str] = set()
    for row in matches:
        reasons: list[str] = []
        if not row.get("active", True):
            reasons.append("inactive")
        if set(row.get("events") or []) != wanted:
            reasons.append("events differ")
        if len(matches) > 1:
            reasons.append("duplicates")
        old_events |= set(row.get("events") or [])
        webhook_id = str(row.get("id"))
        if not await bridge.unregister_webhook(webhook_id):
            logger.warning(
                f"Failed to unregister webhook {webhook_id}; not registering a new one"
            )
            return None
        logger.info(f"Unregistered webhook {webhook_id} ({', '.join(reasons)})")

    new_id = await bridge.register_webhook(
        subscriber=subscriber, events=events, endpoint=endpoint
    )
    if new_id is None:
        logger.warning("Webhook registration failed; will retry")
        return None

    logger.info(
        f"Registered webhook {new_id}: events {sorted(old_events)} -> {sorted(wanted)}"
    )
    return new_id
