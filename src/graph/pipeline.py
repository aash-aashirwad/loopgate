"""Graph compilation helpers."""

from langgraph.graph import END, START, StateGraph

from graph.nodes import human_feedback_node, router_node, worker_node
from graph.state import LoopgateState


def _route_from_router(state: LoopgateState) -> str:
    if state["status"] == "needs_human":
        return "human_feedback"
    return "worker"


def _route_from_feedback(state: LoopgateState) -> str:
    if state["status"] == "ready":
        return "worker"
    return "human_feedback"


def build_graph(checkpointer=None):
    """Build and compile the loopgate graph."""

    graph = StateGraph(LoopgateState)
    graph.add_node("router", router_node)
    graph.add_node("human_feedback", human_feedback_node)
    graph.add_node("worker", worker_node)

    graph.add_edge(START, "router")
    graph.add_conditional_edges(
        "router",
        _route_from_router,
        {
            "human_feedback": "human_feedback",
            "worker": "worker",
        },
    )
    graph.add_conditional_edges(
        "human_feedback",
        _route_from_feedback,
        {
            "human_feedback": "human_feedback",
            "worker": "worker",
        },
    )
    graph.add_edge("worker", END)
    return graph.compile(checkpointer=checkpointer)
