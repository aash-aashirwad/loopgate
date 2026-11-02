from typing import Annotated, Dict, Any, List
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

class GraphState(TypedDict):
    """
    Central state schema representing the runtime telemetry ledger for loopgate.
    """
    topic: str
    messages: Annotated[List[BaseMessage], add_messages]
    raw_data: List[Dict[str, Any]]
    extracted_metrics: Dict[str, Any]
    compiled_digest: str
    approval_status: str
