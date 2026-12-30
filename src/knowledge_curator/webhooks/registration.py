"""Idempotent webhook subscription registration with knowledge-bridge."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from loguru import logger

if TYPE_CHECKING:
    from knowledge_curator.clients import KnowledgeBridgeClient

_DEFAULT_PORTS = {"http": 80, "https": 443}


def normalize_endpoint(url: Any) -> str:
    """Normalise a URL for comparison.

    Lowercases scheme and host, drops the default port and strips a trailing
    slash from the path. Unparseable values are returned stripped as-is.
    """
    if not isinstance(url, str):
        return ""
    raw = url.strip()
    try:
        parts = urlsplit(raw)
        scheme = parts.scheme.lower()
        host = (parts.hostname or "").lower()
        port = parts.port
    except ValueError:
        return raw
    if not scheme or not host:
        return raw
    if ":" in host:
        host = f"[{host}]"
    netloc = host
    if port is not None and port != _DEFAULT_PORTS.get(scheme):
        netloc = f"{host}:{port}"
    path = parts.path.rstrip("/")
    query = f"?{parts.query}" if parts.query else ""
    return f"{scheme}://{netloc}{path}{query}"


async def _delete_rows(
    bridge: KnowledgeBridgeClient, rows: list[dict[str, Any]], wanted: set[str]
) -> list[dict[str, Any]]:
    """Delete rows; return the rows that could not be deleted."""
    failed: list[dict[str, Any]] = []
    for row in rows:
        reasons: list[str] = []
        if not row.get("active", True):
            reasons.append("inactive")
        if set(row.get("events") or []) != wanted:
            reasons.append("events differ")
        webhook_id = str(row.get("id"))
        if await bridge.unregister_webhook(webhook_id):
            logger.info(
                f"Unregistered webhook {webhook_id} "
                f"({', '.join(reasons) or 'duplicate'})"
            )
        else:
            failed.append(row)
            logger.warning(
                f"Failed to unregister webhook {webhook_id}; will be retried"
            )
    return failed


def _active_failures(failed: list[dict[str, Any]]) -> bool:
    """True if any undeleted row is still active (would double-deliver)."""
    return any(r.get("active", True) for r in failed)


async def ensure_webhook_registration(
    bridge: KnowledgeBridgeClient,
    *,
    subscriber: str,
    endpoint: str,
    events: list[str],
) -> str | None:
    """Ensure exactly one correct subscription exists for subscriber+endpoint.

    Never leaves zero active rows: a healthy row is kept and only the others
    deleted; otherwise the successor is registered before old rows are deleted.

    Returns:
        The id of the healthy subscription, or None if the caller should retry.
    """
    rows = await bridge.list_webhooks()
    if rows is None:
        logger.warning("Could not list webhooks from knowledge-bridge; will retry")
        return None

    wanted_endpoint = normalize_endpoint(endpoint)
    matches = [
        r
        for r in rows
        if r.get("subscriber") == subscriber
        and normalize_endpoint(r.get("endpoint")) == wanted_endpoint
    ]
    if any(not r.get("id") for r in matches):
        logger.warning("Matching webhook row has no id; cannot reconcile, will retry")
        return None

    wanted = set(events)

    healthy = next(
        (
            r
            for r in matches
            if r.get("active", True) and set(r.get("events") or []) == wanted
        ),
        None,
    )
    if healthy is not None:
        kept_id = str(healthy["id"])
        others = [r for r in matches if r is not healthy]
        failed = await _delete_rows(bridge, others, wanted)
        if _active_failures(failed):
            logger.warning(
                "Active duplicate webhook(s) could not be deleted; will retry"
            )
            return None
        logger.info(f"webhook subscription OK: {kept_id}")
        return kept_id

    new_id = await bridge.register_webhook(
        subscriber=subscriber, events=events, endpoint=endpoint
    )
    if new_id is None:
        logger.warning("Webhook registration failed; will retry")
        return None

    old_events: set[str] = set()
    for r in matches:
        old_events |= set(r.get("events") or [])
    failed = await _delete_rows(bridge, matches, wanted)
    if _active_failures(failed):
        logger.warning(
            f"Registered webhook {new_id} but an active stale row could not be "
            "deleted; will retry to avoid duplicate deliveries"
        )
        return None

    logger.info(
        f"Registered webhook {new_id}: events {sorted(old_events)} -> {sorted(wanted)}"
    )
    return new_id
