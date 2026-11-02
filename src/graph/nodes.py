"""Node functions for the loopgate graph."""

from langgraph.types import interrupt

from graph.state import LoopgateState


async def router_node(state: LoopgateState) -> LoopgateState:
    """Route tasks that require human intervention."""

    text = state["user_input"]
    if "approve" in text.lower():
        return {**state, "status": "needs_human", "result": "Approval required before completion."}
    return {**state, "status": "ready"}


async def human_feedback_node(state: LoopgateState) -> LoopgateState:
    """Apply externally supplied feedback when resuming a thread."""

    feedback = interrupt("Waiting for webhook feedback.")
    return {**state, "status": "ready", "result": f"Feedback received: {feedback}"}


async def worker_node(state: LoopgateState) -> LoopgateState:
    """Synthesize a response and mark flow complete."""

    base = state.get("result") or state["user_input"]
    return {**state, "status": "done", "result": f"Processed: {base}"}
