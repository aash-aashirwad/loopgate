"""Graph assembly for the loopgate human-in-the-loop pipeline."""

from __future__ import annotations

from typing import Final

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from src.graph.nodes import (
    digest_compiler_node,
    evidence_review_node,
    failure_node,
    finalize_node,
    research_node,
    research_planner_node,
    review_gate_node,
    route_after_compilation,
    route_after_evidence_review,
    route_after_review,
)
from src.graph.state import GraphState

REVIEW_NODE: Final = "review_gate"
FAILURE_NODE: Final = "failure"
DEFAULT_INTERRUPT_BEFORE: Final[tuple[str, ...]] = (REVIEW_NODE,)


def build_graph(
    checkpointer: BaseCheckpointSaver | None = None, *, interrupt_before=None
):
    """Compile the research graph with a checkpointed review gate.

    Execution order::

        START -> planner -> researcher -> evidence_review -> compiler
                             ^               │                  │
                             └───────────────┘                  │
                                                    [INTERRUPT] review_gate
                                                                      │
                                                                   finalize
        Research and compilation failures route through failure to END before review.

    The graph halts *before* ``review_gate``. A caller can inspect the compiled
    digest, persist a decision with ``aupdate_state``, then resume with
    ``ainvoke(None, config=...)``.
    """
    workflow = StateGraph(GraphState)

    workflow.add_node("planner", research_planner_node)
    workflow.add_node("researcher", research_node)
    workflow.add_node("evidence_review", evidence_review_node)
    workflow.add_node("compiler", digest_compiler_node)
    workflow.add_node(FAILURE_NODE, failure_node)
    workflow.add_node(REVIEW_NODE, review_gate_node)
    workflow.add_node("finalize", finalize_node)

    workflow.add_edge(START, "planner")
    workflow.add_edge("planner", "researcher")
    workflow.add_edge("researcher", "evidence_review")
    workflow.add_conditional_edges(
        "evidence_review",
        route_after_evidence_review,
        {"research": "researcher", "compile": "compiler"},
    )
    workflow.add_conditional_edges(
        "compiler",
        route_after_compilation,
        {"review": REVIEW_NODE, "failed": FAILURE_NODE},
    )
    workflow.add_edge(FAILURE_NODE, END)
    workflow.add_conditional_edges(
        REVIEW_NODE,
        route_after_review,
        {"finalize": "finalize", "end": END},
    )
    workflow.add_edge("finalize", END)

    if interrupt_before is None:
        interrupt_before = DEFAULT_INTERRUPT_BEFORE

    return workflow.compile(
        checkpointer=checkpointer or MemorySaver(),
        interrupt_before=list(interrupt_before),
    )


# Backwards-compatible name used by the original scaffold.
assemble_graph = build_graph
