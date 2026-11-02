"""State schema definitions for the LangGraph pipeline."""

from typing import Literal
from typing_extensions import NotRequired, TypedDict


class LoopgateState(TypedDict):
    """Shared state moved between graph nodes."""

    user_input: str
    status: Literal["new", "needs_human", "ready", "done"]
    result: NotRequired[str]
    human_feedback: NotRequired[str]
