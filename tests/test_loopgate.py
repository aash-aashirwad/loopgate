import asyncio

from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from api.app import app
from graph.pipeline import build_graph


def test_graph_interrupt_and_resume() -> None:
    graph = build_graph(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "t-graph"}}

    interrupted = asyncio.run(
        graph.ainvoke({"user_input": "please approve this", "status": "new"}, config=config)
    )
    assert "__interrupt__" in interrupted

    resumed = asyncio.run(graph.ainvoke(Command(resume="approved"), config=config))
    assert resumed["status"] == "done"
    assert "approved" in resumed["result"]


def test_api_run_and_resume_webhook() -> None:
    client = TestClient(app)

    run_response = client.post("/threads/t-api/run", json={"user_input": "please approve this"})
    assert run_response.status_code == 200
    assert "__interrupt__" in run_response.json()["state"]

    resume_response = client.post("/webhooks/threads/t-api/resume", json={"feedback": "approved"})
    assert resume_response.status_code == 200
    payload = resume_response.json()["state"]
    assert payload["status"] == "done"
    assert "approved" in payload["result"]
