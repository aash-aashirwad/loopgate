"""CLI entrypoint to execute the loopgate graph pipeline."""

import argparse
import asyncio

from langgraph.checkpoint.memory import MemorySaver

from graph.pipeline import build_graph


async def _run(user_input: str, thread_id: str) -> None:
    graph = build_graph(checkpointer=MemorySaver())
    result = await graph.ainvoke(
        {"user_input": user_input, "status": "new"},
        config={"configurable": {"thread_id": thread_id}},
    )
    print(result)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run loopgate graph pipeline")
    parser.add_argument("user_input", help="Input text for the pipeline")
    parser.add_argument("--thread-id", default="local-cli-thread", help="Thread identifier")
    args = parser.parse_args()
    asyncio.run(_run(args.user_input, args.thread_id))


if __name__ == "__main__":
    main()
