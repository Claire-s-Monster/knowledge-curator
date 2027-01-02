"""Review task for evaluating staged knowledge entries.

Implements FR-2.1 from PRD: review_staged_entry task that:
1. Fetches entry details from knowledge-bridge
2. Searches UCKN for similar entries
3. Uses LLM to evaluate quality and novelty
4. Makes promote/reject/merge/flag decision
5. Notifies knowledge-bridge of the decision
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, NoReturn

from pydantic import BaseModel, Field

from knowledge_curator.clients import (
    CurationDecision,
    KnowledgeBridgeClient,
    KnowledgeStoreClient,
    StagedEntry,
)
from knowledge_curator.clients.knowledge_store import IncompleteLookupError
from knowledge_curator.config import Settings
from knowledge_curator.core.models import DecisionType, ReviewDecision
from knowledge_curator.core.store_actions import (
    LEGACY_PROMOTE,
    MERGE,
    PROMOTE,
    content_fingerprint,
    merge_action,
    operation_marker,
    promote_action,
)
from knowledge_curator.llm.client import CuratorLLMClient, LLMUsage
from knowledge_curator.llm.prompts import REVIEW_SYSTEM_PROMPT, format_review_prompt
from knowledge_curator.tasks.notify import notify_payload

if TYPE_CHECKING:
    from knowledge_curator.database.repository import (
        Fence,
        Repository,
        StoredDecision,
    )

logger = logging.getLogger(__name__)


class ReviewPayload(BaseModel):
    """Payload for review_staged_entry task."""

    entry_id: str = Field(description="Staged entry ID to review")
    priority: int = Field(default=1, description="Task priority")
    revision: int = Field(
        default=1, ge=1, description="Staging revision the review decides"
    )
    content: dict[str, Any] | None = Field(
        default=None, description="Content snapshot the webhook staged"
    )


class ReviewSupersededError(ValueError):
    """The staged entry moved to another revision; this review must not act."""


class LLMReviewResponse(BaseModel):
    """Parsed response from LLM review."""

    decision: Literal["promote", "reject", "merge", "flag_human"]
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str
    merge_with: str | None = None
    merged_content: dict[str, Any] | None = None
    quality_score: float = Field(default=0.5, ge=0.0, le=1.0)
    novelty_score: float = Field(default=0.5, ge=0.0, le=1.0)
    generalizability_score: float = Field(default=0.5, ge=0.0, le=1.0)


@dataclass
class ReviewContext:
    """Dependencies for review task execution."""

    settings: Settings
    llm_client: CuratorLLMClient
    knowledge_store_client: KnowledgeStoreClient
    bridge_client: KnowledgeBridgeClient
    repository: Repository | None = None


async def review_staged_entry(
    payload: ReviewPayload,
    context: ReviewContext,
    task_id: str | None = None,
    fence: Fence | None = None,
) -> ReviewDecision:
    """Review a staged entry and make a curation decision.

    This is the main entry point for the review task, called by the
    task queue processor. With a repository and task id the decision is
    persisted with its frozen store-action inputs, the action is applied,
    and only then is the bridge notification queued (finalize); the review
    task then awaits that delivery. Any failure before finalize retries or
    dead-letters the review with no deliverable notification.

    Args:
        payload: Task payload with entry_id and revision.
        context: Execution context with clients.
        task_id: Queued task ID; enables the persisted decision path.
        fence: Worker lease fencing the persisted writes (None: unfenced).

    Returns:
        ReviewDecision with the decision and metadata.

    Raises:
        ValueError: If entry not found or LLM response invalid.
        RuntimeError: The store action or the direct notify failed.
    """
    entry_id = payload.entry_id
    revision = payload.revision
    logger.info(f"Starting review for entry {entry_id} (revision {revision})")

    # A recovered or retried review resumes from its persisted decision.
    stored = await _stored_decision(entry_id, revision, context, task_id)
    if stored is not None and task_id is not None:
        return await _resume_review(stored, context, task_id, fence)

    # Step 1: Fetch entry from knowledge-bridge
    entry = await context.bridge_client.get_staged_entry(entry_id)
    if entry is None:
        raise ValueError(f"Entry not found: {entry_id}")
    # The fetch is by entry id, so a delayed task can see a later revision:
    # it must never decide (or promote) content it was not queued for.
    superseded = _superseded_reason(entry, payload)
    if superseded is not None:
        await _abort_superseded(superseded, context, task_id, fence)

    # Step 2: Search for similar entries in UCKN
    similar_entries = await _search_similar(entry, context)

    # Step 3: Apply similarity-based pre-filtering
    merge_with: str | None = None
    prefilter_result = _prefilter_by_similarity(similar_entries, context.settings)
    if prefilter_result is not None:
        logger.info(f"Entry {entry_id} pre-filtered: {prefilter_result.decision}")
        decision = prefilter_result.model_copy(update={"entry_id": entry_id})
    else:
        # Step 4: LLM evaluation for novel/partial overlap cases
        llm_response, usage = await _llm_evaluate(entry, similar_entries, context)
        # Step 5: Build final decision
        decision = _build_decision(entry, llm_response, similar_entries, context, usage)
        merge_with = llm_response.merge_with

    action = _store_action(entry, revision, decision, merge_with)

    # Step 6: Persist the decision and its frozen action inputs, then apply
    # and finalize (delivery becomes eligible only after the action).
    if context.repository is not None and task_id is not None:
        stored = await context.repository.record_review_decision(
            task_id,
            decision.model_dump(mode="json"),
            notify_payload(_curation_decision(entry_id, decision), revision),
            merge_with,
            revision=revision,
            action=action,
            fence=fence,
        )
        return await _resume_review(stored, context, task_id, fence)

    # No repository: apply first, then notify directly.
    await _apply_action(action, context)
    await _notify_decision(entry_id, decision, context, revision)
    logger.info(
        f"Completed review for {entry_id}: {decision.decision} "
        f"(confidence: {decision.confidence:.2f})"
    )
    return decision


def _superseded_reason(entry: StagedEntry, payload: ReviewPayload) -> str | None:
    """Why the fetched entry is not the revision this review was queued for.

    The bridge's revision is compared when it exposes one; otherwise the
    content fields a store action is built from are compared with the
    webhook's snapshot. With neither, the entry cannot be checked (None).
    """
    if entry.revision is not None:
        if entry.revision != payload.revision:
            return (
                f"bridge holds revision {entry.revision}, "
                f"review was queued for revision {payload.revision}"
            )
        return None
    if payload.content is None:
        # Known residual: a task queued without a content snapshot (and no
        # bridge revision) cannot detect a reopened or re-staged entry, so it
        # reviews the current content under its queued revision. No reopen
        # or re-stage flow exists in the bridge today; when one is added the
        # bridge will send `revision` (knowledge-bridge#21), which the check
        # above compares.
        return None
    if content_fingerprint(entry.content) != content_fingerprint(payload.content):
        return (
            f"content changed since revision {payload.revision} was staged "
            "(entry reopened or re-staged)"
        )
    return None


async def _abort_superseded(
    reason: str,
    context: ReviewContext,
    task_id: str | None,
    fence: Fence | None,
) -> NoReturn:
    """End the review with no decision, no store action and no notify."""
    message = f"superseded: {reason}"
    if context.repository is not None and task_id is not None:
        await context.repository.supersede_review_task(task_id, message, fence)
    logger.warning(f"Review task {task_id} {message}")
    raise ReviewSupersededError(message)


async def _stored_decision(
    entry_id: str, revision: int, context: ReviewContext, task_id: str | None
) -> StoredDecision | None:
    if context.repository is None or task_id is None:
        return None
    return await context.repository.get_review_decision(entry_id, revision)


async def _resume_review(
    stored: StoredDecision,
    context: ReviewContext,
    task_id: str,
    fence: Fence | None,
) -> ReviewDecision:
    """Apply a persisted decision's action, then finalize its delivery.

    Never re-runs the LLM and never re-fetches the staged entry: the action
    is applied from the inputs frozen with the decision. finalize (applied_at
    plus the notify task) commits only after the action succeeded.

    Fencing (multi-host): the lease is checked before the store action
    starts, and finalize (the next state write after the external call)
    re-checks the generation and writes nothing if it is stale. A worker
    fenced out while a call is in flight can still complete that one
    external side effect; it is bounded by the operation marker (a promote
    is looked up before any create, so the new owner's retry finds it) and,
    for the bridge, by the per-revision Idempotency-Key.
    """
    decision = ReviewDecision.model_validate(stored.review)
    if context.repository is None:
        raise RuntimeError("resuming a persisted decision needs a repository")
    store_ref = stored.store_ref
    if not stored.applied:
        await context.repository.check_fence(fence)
        store_ref = await _apply_action(stored.action, context)
    await context.repository.finalize_review_decision(
        stored.decision_id, task_id, store_ref, fence
    )
    logger.info(
        f"Review of {stored.entry_id} r{stored.revision} decided "
        f"{decision.decision} (confidence: {decision.confidence:.2f}); "
        "notification queued"
    )
    return decision


def _store_action(
    entry: StagedEntry,
    revision: int,
    decision: ReviewDecision,
    merge_with: str | None,
) -> dict[str, Any] | None:
    """Freeze the knowledge-store action inputs of a decision (None: none)."""
    if decision.decision == DecisionType.PROMOTE:
        return promote_action(
            entry.id, revision, entry.content, entry.source, entry.source_id
        )
    if (
        decision.decision == DecisionType.MERGE
        and decision.merged_content
        and merge_with is not None
    ):
        return merge_action(entry.id, merge_with, decision.merged_content)
    return None


async def _apply_action(
    action: dict[str, Any] | None, context: ReviewContext
) -> str | None:
    """Run a frozen store action; raise unless it succeeded.

    Returns:
        The store entry the action created or updated (None: no action).

    Raises:
        RuntimeError: The store did not accept the write.
        ValueError: The action cannot be applied (unknown or needs repair).
    """
    if action is None:
        return None
    kind = action.get("kind")
    if kind == PROMOTE:
        return await _promote_to_knowledge_store(action, context)
    if kind == LEGACY_PROMOTE:
        return await _match_legacy_promotion(action, context)
    if kind == MERGE:
        return await _merge_with_existing(action, context)
    raise ValueError(
        f"store action for {action.get('entry_id')} cannot be applied: "
        f"{kind} {action.get('reason', '')}".rstrip()
    )


async def _search_similar(
    entry: StagedEntry,
    context: ReviewContext,
) -> list[dict[str, Any]]:
    """Search UCKN for similar entries.

    Args:
        entry: The staged entry to find similar entries for.
        context: Execution context.

    Returns:
        List of similar entries with similarity scores.
    """
    # Build search query from entry content
    content = entry.content
    query_parts = []

    if "pattern" in content:
        query_parts.append(content["pattern"])
    if "problem" in content:
        query_parts.append(content["problem"])
    if "solution" in content:
        query_parts.append(content["solution"][:500])  # Limit solution length

    query = " ".join(query_parts) or str(content)[:1000]

    try:
        results = await context.knowledge_store_client.search_similar(
            query=query,
            limit=10,
            min_similarity=context.settings.thresholds.similarity_related,
        )

        return [
            {
                "id": r.entry.id,
                "content": {
                    "problem_pattern": r.entry.problem_pattern,
                    "solution": r.entry.solution,
                },
                "similarity": r.similarity_score,
                "metadata": {
                    "tags": r.entry.tags,
                    "pattern_type": r.entry.pattern_type,
                    "quality_score": r.entry.quality_score,
                },
            }
            for r in results
        ]

    except Exception as e:
        logger.warning(f"Knowledge store search failed: {e}")
        return []


def _prefilter_by_similarity(
    similar_entries: list[dict[str, Any]],
    settings: Settings,
) -> ReviewDecision | None:
    """Pre-filter obvious duplicates without LLM.

    According to PRD decision tree:
    - similarity > 0.95 → DUPLICATE (reject)

    Args:
        similar_entries: Similar entries from UCKN.
        settings: Application settings.

    Returns:
        ReviewDecision if pre-filtered, None if LLM evaluation needed.
    """
    if not similar_entries:
        return None

    # Check for near-duplicates
    threshold = settings.thresholds.similarity_duplicate

    for entry in similar_entries:
        similarity = entry.get("similarity", 0)
        if similarity >= threshold:
            return ReviewDecision(
                entry_id="",  # Will be filled by caller
                decision=DecisionType.REJECT,
                confidence=similarity,
                reason=(
                    f"Near-duplicate of existing entry {entry['id']} "
                    f"(similarity: {similarity:.2f})"
                ),
                similar_entries=[entry["id"]],
                model_used="prefilter",
                tokens_input=0,
                tokens_output=0,
            )

    return None


async def _llm_evaluate(
    entry: StagedEntry,
    similar_entries: list[dict[str, Any]],
    context: ReviewContext,
) -> tuple[LLMReviewResponse, LLMUsage]:
    """Use LLM to evaluate entry quality and make decision.

    Args:
        entry: Staged entry to evaluate.
        similar_entries: Similar existing entries.
        context: Execution context.

    Returns:
        Tuple of (parsed LLM response, token usage from the LLM call).
    """
    # Format prompt
    prompt = format_review_prompt(
        entry_id=entry.id,
        content=entry.content,
        source=entry.source,
        session_id=entry.source_id,
        similar_entries=similar_entries,
    )

    # Log prompt details before LLM call
    logger.debug(
        f"REVIEW_DEBUG: About to call LLM - "
        f"prompt_length={len(prompt)}, "
        f"system_length={len(REVIEW_SYSTEM_PROMPT)}, "
        f"similar_entries_count={len(similar_entries)}"
    )

    # Call LLM
    response_dict, usage = await context.llm_client.complete_json(
        prompt=prompt,
        system=REVIEW_SYSTEM_PROMPT,
        task_type="review",
    )

    # Parse response
    try:
        response = LLMReviewResponse(**response_dict)
    except Exception as e:
        logger.error(f"Failed to parse LLM response: {e}")
        # Default to flag for human review
        response = LLMReviewResponse(
            decision="flag_human",
            confidence=0.5,
            reason=f"LLM response parsing failed: {e}",
        )

    logger.debug(
        f"LLM evaluation: {response.decision} "
        f"(tokens: {usage.input_tokens}+{usage.output_tokens})"
    )

    return response, usage


def _build_decision(
    entry: StagedEntry,
    llm_response: LLMReviewResponse,
    similar_entries: list[dict[str, Any]],
    context: ReviewContext,
    usage: LLMUsage | None = None,
) -> ReviewDecision:
    """Build final ReviewDecision from LLM response.

    Args:
        entry: Staged entry.
        llm_response: Parsed LLM response.
        similar_entries: Similar entries found.
        context: Execution context.
        usage: Token usage from the LLM call, if available. When absent,
            token counts default to 0.

    Returns:
        ReviewDecision with all metadata.
    """
    # Map LLM decision string to DecisionType enum
    decision_map = {
        "promote": DecisionType.PROMOTE,
        "reject": DecisionType.REJECT,
        "merge": DecisionType.MERGE,
        "flag_human": DecisionType.FLAG_HUMAN,
    }

    decision_type = decision_map.get(llm_response.decision, DecisionType.FLAG_HUMAN)

    return ReviewDecision(
        entry_id=entry.id,
        decision=decision_type,
        confidence=llm_response.confidence,
        reason=llm_response.reason,
        similar_entries=[e["id"] for e in similar_entries],
        merged_content=llm_response.merged_content,
        model_used=context.settings.models.default,
        tokens_input=usage.billed_input_tokens if usage is not None else 0,
        tokens_output=usage.output_tokens if usage is not None else 0,
    )


def _curation_decision(entry_id: str, decision: ReviewDecision) -> CurationDecision:
    """Map a ReviewDecision to the bridge's CurationDecision body."""
    decision_str: Literal["promote", "reject", "merge", "flag_human"]
    if decision.decision == DecisionType.PROMOTE:
        decision_str = "promote"
    elif decision.decision == DecisionType.REJECT:
        decision_str = "reject"
    elif decision.decision == DecisionType.MERGE:
        decision_str = "merge"
    else:
        decision_str = "flag_human"

    return CurationDecision(
        entry_id=entry_id,
        decision=decision_str,
        reason=decision.reason,
        confidence=decision.confidence,
        merged_content=decision.merged_content,
        similar_entries=decision.similar_entries,
    )


async def _notify_decision(
    entry_id: str,
    decision: ReviewDecision,
    context: ReviewContext,
    revision: int = 1,
) -> None:
    """Notify knowledge-bridge directly (no repository to persist into).

    Used only when the review has no repository or task id; with one, the
    decision is delivered by its persisted notify_decision task instead.

    Raises:
        RuntimeError: The bridge did not accept the decision, so the review
            must not be reported complete.
    """
    curation_decision = _curation_decision(entry_id, decision)
    key = notify_payload(curation_decision, revision)["delivery_key"]
    try:
        success = await context.bridge_client.notify_decision(
            curation_decision, idempotency_key=key
        )
    except Exception as e:
        logger.warning(f"Notify decision for {entry_id} raised: {e}")
        success = False
    if not success:
        raise RuntimeError(f"Failed to notify bridge of decision for {entry_id}")


async def _promote_to_knowledge_store(
    action: dict[str, Any], context: ReviewContext
) -> str:
    """Promote a frozen snapshot to the knowledge store, at most once.

    The store has no idempotency key, so the promotion carries a stable
    operation marker and is looked up before any create: a retry after a
    crash between the store write and finalize finds the earlier entry.

    Raises:
        RuntimeError: The store did not accept the promotion.
    """
    entry_id = action["entry_id"]
    store = context.knowledge_store_client
    marker = operation_marker(action["operation_id"])
    existing = await store.find_entry_by_source_session(marker)
    if existing:
        logger.info(f"Entry {entry_id} already promoted as {existing}; not re-created")
        return existing
    pattern_id = await store.contribute_pattern(
        document=action["document"],
        metadata=action["metadata"],
        project_id=action.get("project_id"),
    )
    if not pattern_id:
        raise RuntimeError(f"Knowledge store did not accept promotion of {entry_id}")
    logger.info(f"Promoted entry {entry_id} to knowledge-store as {pattern_id}")
    return pattern_id


async def _match_legacy_promotion(
    action: dict[str, Any], context: ReviewContext
) -> str:
    """Resolve a pre-v3 promotion to its store entry; create it once if absent.

    The old code tagged no operation marker, so an entry it created can
    only be found by exact title and description. Decision table (checked
    top to bottom; a status never excludes a match, so a deliberately
    archived original is never resurrected):

    ============================================  ===========================
    Lookup outcome                                Result
    ============================================  ===========================
    marker match (any status)                     applied (that entry)
    single exact content match (any status)       applied (that entry)
    multiple exact content matches                needs repair (no create)
    exhaustive, error-free, zero matches          create once, with marker
    error or non-exhaustive lookup                raise: retried, then DLQ
                                                  (non-exhaustive is tagged
                                                  needs repair)
    ============================================  ===========================

    Raises:
        ValueError: needs repair (ambiguous or non-exhaustive lookup).
        RuntimeError: The store did not accept the promotion.
    """
    entry_id = action["entry_id"]
    store = context.knowledge_store_client
    metadata = action["metadata"]
    try:
        existing = await store.find_entry_by_source_session(
            operation_marker(action["operation_id"])
        )
        if existing:
            return existing
        matches = await store.find_entries_by_content(
            str(metadata.get("title", "")), str(metadata.get("description", ""))
        )
    except IncompleteLookupError as e:
        raise ValueError(
            f"needs repair: legacy promotion of {entry_id} lookup incomplete "
            f"({e}); verify and promote manually"
        ) from e
    if len(matches) > 1:
        raise ValueError(
            f"needs repair: legacy promotion of {entry_id} is ambiguous "
            f"({dict(sorted(matches.items()))}); verify and promote manually"
        )
    if matches:
        [(existing, status)] = matches.items()
        logger.info(
            f"Legacy promotion of {entry_id} matched store entry {existing} "
            f"(status {status}); not re-created"
        )
        return existing
    pattern_id = await store.contribute_pattern(
        document=action["document"],
        metadata=action["metadata"],
        project_id=action.get("project_id"),
    )
    if not pattern_id:
        raise RuntimeError(f"Knowledge store did not accept promotion of {entry_id}")
    logger.info(f"Legacy promotion of {entry_id} was absent; created {pattern_id}")
    return pattern_id


async def _merge_with_existing(action: dict[str, Any], context: ReviewContext) -> str:
    """Merge a frozen document into its target entry (a replay is harmless).

    Raises:
        RuntimeError: The target is missing or the store refused the update.
    """
    entry_id = action["entry_id"]
    target_id = action["target_id"]
    store = context.knowledge_store_client
    existing = await store.get_pattern(target_id)
    if existing is None:
        raise RuntimeError(f"Merge target {target_id} of {entry_id} not found")
    updates = {
        "document": action["document"],
        "metadata": {**existing.get("metadata", {}), "merged_from": entry_id},
    }
    if not await store.update_pattern(target_id, updates):
        raise RuntimeError(
            f"Knowledge store refused merging {entry_id} into {target_id}"
        )
    logger.info(f"Merged entry {entry_id} into {target_id}")
    return str(target_id)
