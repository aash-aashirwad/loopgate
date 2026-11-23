"""Failure lifecycle tests with fake research and synthesis providers."""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from src.config import get_settings
from src.pipeline import PipelineNotAwaitingApproval, PipelineRunner, PipelineStatus


class _FailingTavilyClient:
    def __init__(self, api_key: str | None = None) -> None:
        pass

    def search(self, **_: object) -> dict[str, object]:
        raise RuntimeError("private Tavily failure details")


class _EmptyTavilyClient:
    def __init__(self, api_key: str | None = None) -> None:
        pass

    def search(self, **_: object) -> dict[str, object]:
        return {"results": []}


class _SuccessfulTavilyClient:
    def __init__(self, api_key: str | None = None) -> None:
        pass

    def search(self, **_: object) -> dict[str, object]:
        return {
            "results": [
                {
                    "title": "Reliable checkpoints",
                    "url": "https://example.test/checkpoints",
                    "content": "Checkpointed runs resume from persisted state.",
                }
            ]
        }


class _FailingChatOpenAI:
    def __init__(self, **_: object) -> None:
        pass

    async def ainvoke(self, _prompt: str):
        raise RuntimeError("private OpenAI failure details")


def _settings(*, tavily_api_key: str | None = "tavily-key") -> SimpleNamespace:
    return SimpleNamespace(
        tavily_api_key=tavily_api_key,
        openai_api_key="openai-key",
        openai_model="gpt-4o-mini",
    )


class FailureLifecycleTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._env_patch = patch.dict(os.environ, {"LOOPGATE_CHECKPOINT_DB": ""})
        self._env_patch.start()
        get_settings.cache_clear()
        self._chat_patch = patch("src.graph.nodes.ChatOpenAI", _FailingChatOpenAI)
        self._chat_patch.start()

    def tearDown(self) -> None:
        self._chat_patch.stop()
        self._env_patch.stop()
        get_settings.cache_clear()

    async def _assert_failed_before_review(self, status: PipelineStatus) -> None:
        self.assertEqual(status.to_dict()["status"], "failed")
        self.assertEqual(status.next, ())
        self.assertFalse(status.is_pending)
        self.assertEqual(status.digest, "")

    async def test_missing_tavily_key_fails_before_review(self) -> None:
        with patch(
            "src.graph.nodes.get_settings",
            return_value=_settings(tavily_api_key=None),
        ):
            runner = PipelineRunner()
            status = await runner.start("failure handling", thread_id="missing-key")

        await self._assert_failed_before_review(status)
        self.assertEqual(status.values["error"], "TAVILY_API_KEY is not configured.")
        with self.assertRaises(PipelineNotAwaitingApproval):
            await runner.resume("missing-key", "approve")

    async def test_tavily_exception_preserves_sanitized_root_error(self) -> None:
        with patch(
            "src.graph.nodes.get_settings", return_value=_settings()
        ), patch("src.graph.nodes.TavilyClient", _FailingTavilyClient):
            runner = PipelineRunner()
            status = await runner.start("failure handling", thread_id="search-error")

        await self._assert_failed_before_review(status)
        self.assertEqual(
            status.values["error"],
            "Research search failed. Check server logs for details.",
        )
        self.assertNotIn("private", str(status.to_dict()))
        tavily = status.values["provider_telemetry"]["tavily"]
        self.assertEqual(tavily["request_count"], 1)
        self.assertEqual(tavily["last_status"], "error")
        self.assertEqual(tavily["requests"][0]["status"], "error")
        self.assertTrue(
            any(
                "skipped because research failed" in message.content
                for message in status.values["messages"]
            )
        )
        with self.assertRaises(PipelineNotAwaitingApproval):
            await runner.resume("search-error", "approve")

    async def test_zero_results_fail_before_review(self) -> None:
        with patch(
            "src.graph.nodes.get_settings", return_value=_settings()
        ), patch("src.graph.nodes.TavilyClient", _EmptyTavilyClient):
            runner = PipelineRunner()
            status = await runner.start("failure handling", thread_id="no-results")

        await self._assert_failed_before_review(status)
        self.assertEqual(status.values["error"], "No research data available to compile.")
        with self.assertRaises(PipelineNotAwaitingApproval):
            await runner.resume("no-results", "approve")

    async def test_openai_exception_uses_sanitized_source_fallback(self) -> None:
        with patch(
            "src.graph.nodes.get_settings", return_value=_settings()
        ), patch(
            "src.graph.nodes.TavilyClient", _SuccessfulTavilyClient
        ), patch("src.graph.nodes.ChatOpenAI", _FailingChatOpenAI):
            runner = PipelineRunner()
            status = await runner.start("failure handling", thread_id="model-error")

        self.assertTrue(status.is_pending)
        self.assertEqual(status.next, ("review_gate",))
        self.assertIsNone(status.values["error"])
        self.assertEqual(len(status.values["raw_data"]), 1)
        self.assertEqual(
            status.values["extracted_metrics"]["fallback_reason"], "openai_error"
        )
        self.assertIn("### Sources", status.digest)
        self.assertIn("https://example.test/checkpoints", status.digest)
        self.assertNotIn("private", str(status.to_dict()))
        telemetry = status.values["provider_telemetry"]
        self.assertEqual(telemetry["tavily"]["last_status"], "success")
        self.assertEqual(telemetry["openai"]["request_count"], 2)
        self.assertEqual(telemetry["openai"]["last_status"], "error")
        self.assertEqual(
            [call["status"] for call in telemetry["openai"]["requests"]],
            ["error", "error"],
        )

        completed = await runner.resume("model-error", "approve")
        self.assertEqual(completed.approval_status, "approved")


if __name__ == "__main__":
    unittest.main()
