"""Shared state schema for the loopgate research graph."""

from __future__ import annotations

from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

ApprovalStatus = Literal["pending", "approved", "rejected"]


class GraphState(TypedDict, total=False):
    """Runtime ledger that flows between loopgate graph nodes.

    ``total=False`` is intentional: every node returns only the keys it changes,
    and LangGraph merges those partial updates into the checkpointed state.
    """

    # Primary query submitted by the operator.
    topic: str

    # Conversation / execution log. ``add_messages`` appends instead of replacing.
    messages: Annotated[list[AnyMessage], add_messages]

    # Ordered search queries selected by the planning agent.
    research_plan: list[str]

    # Number of planned searches already executed.
    research_step: int

    # Evidence coverage and latest-pass telemetry used by the loop router.
    coverage_report: dict[str, Any]

    # Normalized, bounded, deduplicated research source records.
    raw_data: list[dict[str, Any]]

    # Structured metadata derived from the research pass.
    extracted_metrics: dict[str, Any]

    # Sanitized per-provider request counts, timings, statuses, and token usage.
    provider_telemetry: dict[str, Any]

    # Model-generated Markdown digest awaiting human review.
    compiled_digest: str

    # Human-in-the-loop decision: pending -> approved | rejected.
    approval_status: ApprovalStatus

    # Last node-level failure, if any. Kept in state so callers can inspect it.
    error: str | None
