"""FastAPI app exposing asynchronous webhook handlers for loopgate."""

from fastapi import FastAPI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from pydantic import BaseModel, Field

from graph.pipeline import build_graph


class RunRequest(BaseModel):
    user_input: str = Field(..., min_length=1)


class ResumeRequest(BaseModel):
    feedback: str = Field(..., min_length=1)


app = FastAPI(title="loopgate", version="0.1.0")
checkpointer = MemorySaver()
graph = build_graph(checkpointer=checkpointer)


@app.post("/threads/{thread_id}/run")
async def run_thread(thread_id: str, request: RunRequest):
    config = {"configurable": {"thread_id": thread_id}}
    result = await graph.ainvoke(
        {"user_input": request.user_input, "status": "new"},
        config=config,
    )
    return {"thread_id": thread_id, "state": result}


@app.post("/webhooks/threads/{thread_id}/resume")
async def resume_thread(thread_id: str, request: ResumeRequest):
    config = {"configurable": {"thread_id": thread_id}}
    result = await graph.ainvoke(
        Command(resume=request.feedback),
        config=config,
    )
    return {"thread_id": thread_id, "state": result}
