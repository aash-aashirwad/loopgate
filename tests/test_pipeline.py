"""Pipeline interrupt / resume tests using fake providers."""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from src.config import get_settings
from src.pipeline import (
    PipelineNotAwaitingApproval,
    PipelineNotFound,
    PipelineRunner,
)


class _FakeTavilyClient:
    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key

    def search(self, **_: object) -> dict[str, object]:
        return {
            "results": [
                {
                    "title": "Kernel telemetry",
                    "url": "https://example.test/kernel",
                    "content": "Telemetry throughput improved by 12%.",
                },
                {
                    "title": "Agent pipelines",
                    "url": "https://example.test/agents",
                    "content": "Checkpointed graphs resume without recomputation.",
                },
            ]
        }


class _FakeResponse:
    content = "# Digest\n\n### Technical Telemetry\nTelemetry improved by 12% [1]."


class _FakeChatOpenAI:
    def __init__(self, **_: object) -> None:
        pass

    async def ainvoke(self, _prompt: str) -> _FakeResponse:
        return _FakeResponse()


_SETTINGS = SimpleNamespace(
    tavily_api_key="test-tavily-key",
    openai_api_key="test-openai-key",
    openai_model="gpt-4o-mini",
)


class PipelineTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        # Default PipelineRunner must stay on the in-memory checkpointer in
        # tests, even when the developer's .env configures a durable one.
        self._env_patch = patch.dict(os.environ, {"LOOPGATE_CHECKPOINT_DB": ""})
        self._env_patch.start()
        get_settings.cache_clear()
        self._patches = [
            patch("src.graph.nodes.get_settings", return_value=_SETTINGS),
            patch("src.graph.nodes.TavilyClient", _FakeTavilyClient),
            patch("src.graph.nodes.ChatOpenAI", _FakeChatOpenAI),
        ]
        for active in self._patches:
            active.start()

    def tearDown(self) -> None:
        self._env_patch.stop()
        get_settings.cache_clear()
        for active in reversed(self._patches):
            active.stop()

    async def test_start_pauses_before_review_gate(self) -> None:
        runner = PipelineRunner()
        status = await runner.start("telemetry trends", thread_id="thread-a")

        self.assertTrue(status.is_pending)
        self.assertEqual(status.next, ("review_gate",))
        self.assertEqual(status.approval_status, "pending")
        self.assertEqual(status.values["error"], None)
        self.assertIn("Digest", status.digest)
        self.assertEqual(len(status.values["raw_data"]), 2)

    async def test_approve_resumes_to_completion(self) -> None:
        runner = PipelineRunner()
        paused = await runner.start("telemetry trends")
        resumed = await runner.resume(paused.thread_id, "approve")

        self.assertFalse(resumed.is_pending)
        self.assertEqual(resumed.approval_status, "approved")
        self.assertEqual(resumed.next, ())
        messages = [message.content for message in resumed.values["messages"]]
        self.assertTrue(any("approved" in message.lower() for message in messages))

    async def test_reject_closes_the_run(self) -> None:
        runner = PipelineRunner()
        paused = await runner.start("telemetry trends")
        resumed = await runner.resume(paused.thread_id, "rejected")

        self.assertFalse(resumed.is_pending)
        self.assertEqual(resumed.approval_status, "rejected")
        messages = [message.content for message in resumed.values["messages"]]
        self.assertTrue(any("rejected" in message.lower() for message in messages))

    async def test_fallback_digest_without_openai_key(self) -> None:
        with patch(
            "src.graph.nodes.get_settings",
            return_value=SimpleNamespace(
                tavily_api_key="test-tavily-key",
                openai_api_key=None,
                openai_model="gpt-4o-mini",
            ),
        ), patch(
            "src.graph.nodes.ChatOpenAI",
            side_effect=AssertionError("LLM must not be constructed in fallback mode"),
        ):
            runner = PipelineRunner()
            status = await runner.start("telemetry trends")

        self.assertTrue(status.is_pending)
        self.assertEqual(status.values["error"], None)
        self.assertIn("### Technical Telemetry", status.digest)
        self.assertIn("[1]", status.digest)
        self.assertFalse(status.values["extracted_metrics"]["llm_synthesis"])

    async def test_unknown_thread_raises(self) -> None:
        runner = PipelineRunner()
        with self.assertRaises(PipelineNotFound):
            await runner.status("missing")
        with self.assertRaises(PipelineNotFound):
            await runner.resume("missing", "approve")

    async def test_cannot_resume_twice(self) -> None:
        runner = PipelineRunner()
        paused = await runner.start("telemetry trends")
        await runner.resume(paused.thread_id, "approve")

        with self.assertRaises(PipelineNotAwaitingApproval):
            await runner.resume(paused.thread_id, "reject")

    async def test_invalid_decision_is_rejected(self) -> None:
        runner = PipelineRunner()
        paused = await runner.start("telemetry trends")
        with self.assertRaises(ValueError):
            await runner.resume(paused.thread_id, "maybe")


if __name__ == "__main__":
    unittest.main()
