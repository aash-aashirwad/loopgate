"""Pipeline interrupt / resume tests using fake providers."""

from __future__ import annotations

import asyncio
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from langgraph.checkpoint.memory import MemorySaver

from src.config import get_settings
from src.graph.graph import build_graph
from src.pipeline import (
    PipelineConflict,
    PipelineNotAwaitingApproval,
    PipelineNotFound,
    PipelineRunner,
    PipelineStatus,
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
    content = (
        "# Digest\n\n"
        "### Technical Telemetry\nTelemetry improved by 12% [1].\n\n"
        "### Core Narrative\nTelemetry improved [1].\n\n"
        "### Extracted Key Metrics\n- Improvement: 12% [1]."
    )
    usage_metadata = {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}


class _FakeChatOpenAI:
    def __init__(self, **_: object) -> None:
        pass

    async def ainvoke(self, _prompt: str) -> _FakeResponse:
        return _FakeResponse()


class _SlowChatOpenAI:
    def __init__(self, **_: object) -> None:
        pass

    async def ainvoke(self, _prompt: str) -> _FakeResponse:
        await asyncio.sleep(30)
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
        self.assertIn("### Sources", status.digest)
        self.assertTrue(status.values["extracted_metrics"]["llm_synthesis"])
        self.assertEqual(len(status.values["raw_data"]), 2)

    async def test_provider_telemetry_records_requests_latency_and_tokens(self) -> None:
        runner = PipelineRunner()
        status = await runner.start("telemetry trends", thread_id="telemetry")

        telemetry = status.values["provider_telemetry"]
        tavily = telemetry["tavily"]
        openai = telemetry["openai"]
        self.assertEqual(tavily["request_count"], 2)
        self.assertEqual(tavily["last_operation"], "search")
        self.assertEqual(tavily["last_status"], "success")
        self.assertEqual(openai["request_count"], 2)
        self.assertEqual(openai["last_operation"], "synthesis")
        self.assertEqual(openai["last_status"], "success")
        self.assertEqual(
            openai["token_usage"],
            {"input_tokens": 20, "output_tokens": 10, "total_tokens": 30},
        )
        for provider in (tavily, openai):
            self.assertEqual(len(provider["requests"]), provider["request_count"])
            self.assertEqual(
                provider["total_latency_ms"],
                round(sum(call["latency_ms"] for call in provider["requests"]), 3),
            )
            self.assertTrue(all(call["latency_ms"] >= 0 for call in provider["requests"]))
        self.assertEqual(status.to_dict()["provider_telemetry"], telemetry)
        self.assertNotIn("test-openai-key", str(status.to_dict()))

    async def test_overall_deadline_is_a_terminal_sanitized_failure(self) -> None:
        with patch("src.graph.nodes.ChatOpenAI", _SlowChatOpenAI), patch(
            "src.pipeline.get_settings",
            return_value=SimpleNamespace(run_deadline_seconds=0.02),
        ), self.assertLogs("src.pipeline", level="ERROR"):
            runner = PipelineRunner()
            status = await runner.start("slow research", thread_id="deadline")

        self.assertEqual(status.to_dict()["status"], "failed")
        self.assertEqual(status.next, ())
        self.assertFalse(status.is_pending)
        self.assertEqual(status.digest, "")
        self.assertEqual(
            status.values["error"], "Research run exceeded the overall deadline."
        )
        self.assertNotIn("SlowChat", str(status.to_dict()))
        with self.assertRaises(PipelineNotAwaitingApproval):
            await runner.resume("deadline", "approve")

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

    async def test_start_rejects_existing_paused_thread(self) -> None:
        runner = PipelineRunner()
        paused = await runner.start("telemetry trends", thread_id="thread-a")

        with self.assertRaises(PipelineConflict):
            await runner.start("different topic", thread_id="thread-a")

        current = await runner.status("thread-a")
        self.assertEqual(current.values["topic"], "telemetry trends")
        self.assertEqual(current.digest, paused.digest)
        self.assertEqual(current.values["raw_data"], paused.values["raw_data"])

    async def test_start_rejects_completed_thread(self) -> None:
        runner = PipelineRunner()
        paused = await runner.start("telemetry trends", thread_id="thread-a")
        await runner.resume("thread-a", "approve")

        with self.assertRaises(PipelineConflict):
            await runner.start("different topic", thread_id="thread-a")

        current = await runner.status("thread-a")
        self.assertEqual(current.values["topic"], "telemetry trends")
        self.assertEqual(current.approval_status, "approved")

    async def test_concurrent_starts_create_one_thread(self) -> None:
        runner = PipelineRunner()
        results = await asyncio.gather(
            runner.start("telemetry trends", thread_id="thread-a"),
            runner.start("different topic", thread_id="thread-a"),
            return_exceptions=True,
        )

        self.assertEqual(
            sum(isinstance(result, PipelineConflict) for result in results), 1
        )
        self.assertEqual(sum(isinstance(result, PipelineStatus) for result in results), 1)
        self.assertEqual(len((await runner.status("thread-a")).values["raw_data"]), 2)

    async def test_resume_requires_review_gate(self) -> None:
        checkpointer = MemorySaver()
        graph = build_graph(checkpointer, interrupt_before=("compiler",))
        runner = PipelineRunner(checkpointer=checkpointer, graph=graph)
        paused = await runner.start("telemetry trends", thread_id="thread-a")
        self.assertEqual(paused.next, ("compiler",))

        with self.assertRaises(PipelineNotAwaitingApproval):
            await runner.resume("thread-a", "approve")

        current = await runner.status("thread-a")
        self.assertEqual(current.next, ("compiler",))
        self.assertEqual(current.approval_status, "pending")
        self.assertEqual(current.digest, "")

    def test_error_state_is_failed_even_if_next_nodes_remain(self) -> None:
        status = PipelineStatus(
            thread_id="thread-a",
            values={"error": "provider failed"},
            next=("researcher",),
        )
        self.assertEqual(status.to_dict()["status"], "failed")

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
