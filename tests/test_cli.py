"""CLI command and lifecycle tests with an injected fake runner."""

from __future__ import annotations

import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

from src.main import main
from src.pipeline import PipelineNotFound, PipelineStatus


class _FakeRunner:
    def __init__(self) -> None:
        self.close_calls = 0
        self.status_calls: list[str] = []
        self.resume_calls: list[tuple[str, str]] = []
        self.status_error: Exception | None = None

    async def status(self, thread_id: str) -> PipelineStatus:
        self.status_calls.append(thread_id)
        if self.status_error is not None:
            raise self.status_error
        return PipelineStatus(
            thread_id=thread_id,
            values={
                "topic": "durable topic",
                "approval_status": "pending",
                "compiled_digest": "# Durable digest",
                "error": None,
            },
            next=("review_gate",),
        )

    async def resume(self, thread_id: str, action: str) -> PipelineStatus:
        self.resume_calls.append((thread_id, action))
        return PipelineStatus(
            thread_id=thread_id,
            values={
                "topic": "durable topic",
                "approval_status": "approved" if action == "approve" else "rejected",
                "error": None,
            },
            next=(),
        )

    async def aclose(self) -> None:
        self.close_calls += 1


class CliTests(unittest.TestCase):
    def test_status_command_prints_digest_and_closes_runner(self) -> None:
        runner = _FakeRunner()
        output = io.StringIO()
        with patch("src.main.PipelineRunner", return_value=runner), redirect_stdout(output):
            result = main(["status", "thread-a"])

        self.assertEqual(result, 0)
        self.assertEqual(runner.status_calls, ["thread-a"])
        self.assertEqual(runner.close_calls, 1)
        self.assertIn("awaiting_approval", output.getvalue())
        self.assertIn("# Durable digest", output.getvalue())

    def test_resume_command_applies_decision_and_closes_runner(self) -> None:
        runner = _FakeRunner()
        output = io.StringIO()
        with patch("src.main.PipelineRunner", return_value=runner), redirect_stdout(output):
            result = main(["resume", "thread-a", "--decision", "approve"])

        self.assertEqual(result, 0)
        self.assertEqual(runner.resume_calls, [("thread-a", "approve")])
        self.assertEqual(runner.close_calls, 1)
        self.assertIn("completed", output.getvalue())

    def test_status_error_returns_failure_and_closes_runner(self) -> None:
        runner = _FakeRunner()
        runner.status_error = PipelineNotFound("missing")
        errors = io.StringIO()
        with patch("src.main.PipelineRunner", return_value=runner), redirect_stderr(errors):
            result = main(["status", "missing"])

        self.assertEqual(result, 1)
        self.assertEqual(runner.close_calls, 1)
        self.assertIn("Failed to inspect thread", errors.getvalue())

    def test_run_checks_tavily_before_creating_runner(self) -> None:
        errors = io.StringIO()
        with patch(
            "src.main.get_settings",
            return_value=SimpleNamespace(tavily_api_key=None, openai_api_key=None),
        ), patch("src.main.PipelineRunner") as factory, redirect_stderr(errors):
            result = main(["run", "--topic", "topic", "--decision", "approve"])

        self.assertEqual(result, 1)
        factory.assert_not_called()
        self.assertIn("TAVILY_API_KEY", errors.getvalue())


if __name__ == "__main__":
    unittest.main()
