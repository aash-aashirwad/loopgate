"""Command-line entry point for loopgate."""

from __future__ import annotations

import argparse
import asyncio
import sys

from src.config import get_settings
from src.pipeline import PipelineRunner, PipelineStatus


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="loopgate",
        description="Stateful research pipeline with human-in-the-loop approval.",
    )
    subparsers = parser.add_subparsers(dest="command")

    run_parser = subparsers.add_parser("run", help="Run the pipeline from the terminal.")
    run_parser.add_argument("--topic", "-t", required=True, help="Research topic.")
    run_parser.add_argument("--thread-id", default=None, help="Checkpoint thread id.")
    run_parser.add_argument(
        "--decision",
        choices=("approve", "reject"),
        default=None,
        help="Skip the interactive prompt and apply this decision.",
    )

    status_parser = subparsers.add_parser(
        "status", help="Inspect a checkpointed pipeline run."
    )
    status_parser.add_argument("thread_id", help="Checkpoint thread id.")

    resume_parser = subparsers.add_parser(
        "resume", help="Apply a decision to a run awaiting review."
    )
    resume_parser.add_argument("thread_id", help="Checkpoint thread id.")
    resume_parser.add_argument(
        "--decision",
        required=True,
        choices=("approve", "reject"),
        help="Decision to apply at the review gate.",
    )

    serve_parser = subparsers.add_parser("serve", help="Start the FastAPI gateway.")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.add_argument("--reload", action="store_true")

    return parser


def _print_status(status: PipelineStatus) -> None:
    print(f"\nThread: {status.thread_id}")
    print(f"Status: {status.to_dict(include_digest=False)['status']}")
    print(f"Approval: {status.approval_status}")
    print(f"Next node(s): {list(status.next) or 'none'}")
    error = status.values.get("error")
    if error:
        print(f"Error: {error}")


def _print_digest(status: PipelineStatus) -> None:
    if status.digest:
        print("\n" + "─" * 72)
        print(status.digest)
        print("─" * 72)


async def _ask_for_decision() -> str:
    while True:
        try:
            answer = await asyncio.to_thread(
                input, "\nDecision [approve/reject]: "
            )
        except EOFError:
            return "reject"
        answer = answer.strip().lower()
        if answer in ("approve", "approved", "reject", "rejected"):
            return answer
        print("Please type 'approve' or 'reject'.")


async def _run(topic: str, thread_id: str | None, decision: str | None) -> int:
    settings = get_settings()
    missing = [
        name
        for name, value in (("TAVILY_API_KEY", settings.tavily_api_key),)
        if not value
    ]
    if missing:
        print(
            "Configuration error: set " + ", ".join(missing) + " in your .env file.",
            file=sys.stderr,
        )
        return 1
    if not settings.openai_api_key:
        if getattr(settings, "ollama_base_url", None) and getattr(
            settings, "ollama_model", None
        ):
            print(
                f"ℹ Using local Ollama model {settings.ollama_model} for synthesis.",
                file=sys.stderr,
            )
        else:
            print(
                "ℹ No model provider configured -- digest will use the no-LLM fallback.",
                file=sys.stderr,
            )

    runner = PipelineRunner()
    try:
        return await _pipeline_session(runner, topic, thread_id, decision)
    finally:
        await runner.aclose()


async def _pipeline_session(
    runner: PipelineRunner, topic: str, thread_id: str | None, decision: str | None
) -> int:
    print(f"🚀 Starting research for: {topic}")
    try:
        status = await runner.start(topic, thread_id=thread_id)
    except Exception as exc:
        print(f"Pipeline failed to start: {exc}", file=sys.stderr)
        return 1

    _print_status(status)
    _print_digest(status)

    if not status.is_pending:
        return 0 if not status.values.get("error") else 1

    print("\n🛑 Graph paused at the human review gate.")
    choice = decision or await _ask_for_decision()
    try:
        status = await runner.resume(status.thread_id, choice)
    except Exception as exc:
        print(f"Failed to resume thread: {exc}", file=sys.stderr)
        return 1

    _print_status(status)
    return 0


async def _status(thread_id: str) -> int:
    runner = PipelineRunner()
    try:
        try:
            status = await runner.status(thread_id)
        except Exception as exc:
            print(f"Failed to inspect thread: {exc}", file=sys.stderr)
            return 1
        _print_status(status)
        _print_digest(status)
        return 0 if not status.values.get("error") else 1
    finally:
        await runner.aclose()


async def _resume(thread_id: str, decision: str) -> int:
    runner = PipelineRunner()
    try:
        try:
            status = await runner.resume(thread_id, decision)
        except Exception as exc:
            print(f"Failed to resume thread: {exc}", file=sys.stderr)
            return 1
        _print_status(status)
        return 0
    finally:
        await runner.aclose()


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "serve":
        try:
            import uvicorn
        except ImportError:
            print("uvicorn is not installed.", file=sys.stderr)
            return 1
        uvicorn.run(
            "src.api.main:app",
            host=args.host,
            port=args.port,
            reload=args.reload,
        )
        return 0

    if args.command in {"run", "status", "resume"}:
        try:
            if args.command == "run":
                return asyncio.run(_run(args.topic, args.thread_id, args.decision))
            if args.command == "status":
                return asyncio.run(_status(args.thread_id))
            return asyncio.run(_resume(args.thread_id, args.decision))
        except KeyboardInterrupt:
            print("\nCancelled.", file=sys.stderr)
            return 130

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
