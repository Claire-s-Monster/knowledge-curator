"""Knowledge-store action inputs persisted with a review decision.

A promote or merge decision is applied from a frozen snapshot of its inputs
(document, metadata, target id), so a resumed review never re-fetches the
staged entry and never applies an old decision to content changed later.

The knowledge store has no idempotency key, so a promotion is tagged with a
stable operation marker (sent as source_session) that is looked up before
any create; see KnowledgeStoreClient.find_entry_by_source_session.
"""

import hashlib
import json
from typing import Any

PROMOTE = "promote"
MERGE = "merge"
# A legacy decision whose inputs could not be recovered; applying it fails so
# the review ends in the DLQ for manual repair instead of notifying the bridge.
NEEDS_REPAIR = "needs_repair"
# A promotion adopted from a pre-v3 database. Its store entry (if the old
# code created one) carries no operation marker, so it is matched against
# active store content first; only a confirmed miss (both lookups
# succeeded) creates it once, with the marker. An ambiguous match ends in
# the DLQ for manual repair.
LEGACY_PROMOTE = "legacy_promote"
OPERATION_MARKER_PREFIX = "curator-op:"


def operation_id(entry_id: str, revision: int) -> str:
    """Stable id of the store write of one decision revision."""
    raw = json.dumps([entry_id, revision, "store-action"]).encode()
    return hashlib.sha256(raw).hexdigest()


def operation_marker(op_id: str) -> str:
    """The source_session value that tags a promotion with its operation."""
    return f"{OPERATION_MARKER_PREFIX}{op_id}"


def build_document(content: dict[str, Any]) -> str:
    """Build a document string from a content dict."""
    parts = []
    if "pattern" in content:
        parts.append(f"# Pattern\n{content['pattern']}")
    if "problem" in content:
        parts.append(f"# Problem\n{content['problem']}")
    if "solution" in content:
        parts.append(f"# Solution\n{content['solution']}")
    if "context" in content:
        ctx = content["context"]
        if isinstance(ctx, dict):
            ctx_str = "\n".join(f"- {k}: {v}" for k, v in ctx.items())
            parts.append(f"# Context\n{ctx_str}")
        else:
            parts.append(f"# Context\n{ctx}")
    if "tags" in content and content["tags"]:
        parts.append(f"# Tags\n{', '.join(content['tags'])}")
    return "\n\n".join(parts) if parts else str(content)


def promote_action(
    entry_id: str,
    revision: int,
    content: dict[str, Any],
    source: str | None,
    source_id: str | None,
) -> dict[str, Any]:
    """Snapshot the inputs of promoting a staged entry's content."""
    op_id = operation_id(entry_id, revision)
    metadata = {
        "title": content.get("pattern", content.get("problem", "Unknown pattern")),
        "description": content.get("solution", "")[:500],
        "pattern_type": content.get("type", "debugging"),
        "tags": content.get("tags", []),
        "source": source,
        "source_id": source_id,
        "technology_stack": content.get("context", {}),
        "source_session": operation_marker(op_id),
    }
    return {
        "kind": PROMOTE,
        "entry_id": entry_id,
        "operation_id": op_id,
        "document": build_document(content),
        "metadata": metadata,
        "project_id": content.get("project_id"),
    }


def legacy_promote_action(
    entry_id: str,
    content: dict[str, Any],
    source: str | None,
    source_id: str | None,
) -> dict[str, Any]:
    """A pre-v3 promotion: matched in the store, never created blindly."""
    action = promote_action(entry_id, 1, content, source, source_id)
    return {**action, "kind": LEGACY_PROMOTE}


FINGERPRINT_FIELDS = ("pattern", "problem", "solution", "type", "project_id")


def content_fingerprint(content: dict[str, Any]) -> str:
    """Stable digest of the semantically relevant content fields.

    Only the text fields (pattern, problem, solution), the type, the
    project and the tags (as a sorted set) count. Usage counters,
    timestamps and context are left out: context is a dict rendered in
    insertion order and changes on use, so it must not mark a learning as
    re-staged.
    """
    parts: dict[str, Any] = {f: content.get(f) for f in FINGERPRINT_FIELDS}
    tags = content.get("tags") or []
    parts["tags"] = sorted({str(t) for t in tags}) if isinstance(tags, list) else tags
    raw = json.dumps(parts, sort_keys=True, default=str).encode()
    return hashlib.sha256(raw).hexdigest()


def merge_action(
    entry_id: str, target_id: str, merged_content: dict[str, Any]
) -> dict[str, Any]:
    """Snapshot the inputs of merging into an existing store entry."""
    return {
        "kind": MERGE,
        "entry_id": entry_id,
        "target_id": target_id,
        "document": build_document(merged_content),
    }


def needs_repair_action(entry_id: str, reason: str) -> dict[str, Any]:
    """A placeholder action for a decision whose inputs are lost."""
    return {"kind": NEEDS_REPAIR, "entry_id": entry_id, "reason": reason}
