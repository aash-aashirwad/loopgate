"""Agentic planning and bounded evidence-loop regression tests."""

from __future__ import annotations

import json
import os
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from src.config import get_settings
from src.pipeline import PipelineRunner

_VALID_DIGEST = (
    "### Technical Telemetry\nEvidence improved [1].\n\n"
    "### Core Narrative\nCheckpointed evidence remained available [1].\n\n"
    "### Extracted Key Metrics\n- Sources: 1 [1]."
)


def _source(name: str, domain: str = "example.test") -> dict[str, str]:
    return {
        "title": name,
        "url": f"https://{domain}/{name}",
        "content": f"Verified evidence about {name}.",
    }


class _FakeTavilyClient:
    batches: list[list[dict[str, str]]] = []
    queries: list[str] = []
    fail_at: int | None = None

    def __init__(self, api_key: str | None = None) -> None:
        pass

    def search(self, **kwargs: object) -> dict[str, object]:
        type(self).queries.append(str(kwargs["query"]))
        call_index = len(type(self).queries) - 1
        if type(self).fail_at == call_index:
            raise RuntimeError("private follow-up failure")
        batches = type(self).batches
        results = batches[min(call_index, len(batches) - 1)]
        return {"results": results}


class _FakeChatOpenAI:
    plan: Any = None
    prompts: list[str] = []

    def __init__(self, **_: object) -> None:
        pass

    async def ainvoke(self, prompt: str) -> SimpleNamespace:
        type(self).prompts.append(prompt)
        if "research planning agent" in prompt:
            content = type(self).plan
        else:
            content = _VALID_DIGEST
        return SimpleNamespace(content=content)


def _settings(*, max_steps: int = 2, openai_api_key: str | None = "openai-key"):
    return SimpleNamespace(
        tavily_api_key="tavily-key",
        openai_api_key=openai_api_key,
        openai_model="gpt-4o-mini",
        max_research_steps=max_steps,
    )


class OrchestrationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._env_patch = patch.dict(os.environ, {"LOOPGATE_CHECKPOINT_DB": ""})
        self._env_patch.start()
        get_settings.cache_clear()
        _FakeTavilyClient.batches = [[_source("first")]]
        _FakeTavilyClient.queries = []
        _FakeTavilyClient.fail_at = None
        _FakeChatOpenAI.plan = json.dumps(
            {"queries": ["recent agent news", "agent limitations"]}
        )
        _FakeChatOpenAI.prompts = []
        self._patches = [
            patch("src.graph.nodes.get_settings", return_value=_settings()),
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

    async def _start(self, thread_id: str):
        runner = PipelineRunner()
        return await runner.start("agent orchestration", thread_id=thread_id)

    async def test_followup_expands_evidence_until_coverage_is_sufficient(self) -> None:
        _FakeTavilyClient.batches = [
            [_source("first")],
            [_source("second", "other.test"), _source("third", "third.test")],
        ]

        status = await self._start("expanded-evidence")

        self.assertTrue(status.is_pending)
        self.assertEqual(_FakeTavilyClient.queries, ["recent agent news", "agent limitations"])
        self.assertEqual(status.values["research_step"], 2)
        self.assertEqual(len(status.values["raw_data"]), 3)
        self.assertEqual(status.values["coverage_report"]["status"], "sufficient")
        self.assertEqual(status.values["coverage_report"]["unique_domains"], 3)
        self.assertEqual(status.values["coverage_report"]["planning_mode"], "openai")
        self.assertEqual(status.values["extracted_metrics"]["research_steps"], 2)
        self.assertEqual(status.to_dict()["research_step"], 2)

    async def test_loop_honors_the_configured_search_bound(self) -> None:
        with patch(
            "src.graph.nodes.get_settings", return_value=_settings(max_steps=2)
        ):
            _FakeChatOpenAI.plan = json.dumps({"queries": ["one", "two", "three"]})
            _FakeTavilyClient.batches = [
                [_source("first")],
                [_source("second")],
                [_source("third")],
            ]
            status = await self._start("bounded-loop")

        self.assertEqual(status.values["research_plan"], ["one", "two"])
        self.assertEqual(status.values["research_step"], 2)
        self.assertEqual(len(_FakeTavilyClient.queries), 2)
        self.assertEqual(status.values["coverage_report"]["status"], "partial")
        self.assertEqual(
            status.values["coverage_report"]["reason"],
            "all planned searches were executed",
        )

    async def test_duplicate_followup_stops_the_loop_early(self) -> None:
        with patch(
            "src.graph.nodes.get_settings", return_value=_settings(max_steps=3)
        ):
            _FakeChatOpenAI.plan = json.dumps({"queries": ["one", "two", "three"]})
            _FakeTavilyClient.batches = [[_source("same")], [_source("same")]]
            status = await self._start("duplicate-evidence")

        self.assertEqual(status.values["research_step"], 2)
        self.assertEqual(len(_FakeTavilyClient.queries), 2)
        self.assertEqual(len(status.values["raw_data"]), 1)
        self.assertEqual(
            status.values["coverage_report"]["reason"],
            "the latest search produced no new sources",
        )

    async def test_followup_failure_retains_existing_sources_for_review(self) -> None:
        _FakeTavilyClient.fail_at = 1
        with self.assertLogs("src.graph.nodes", level="ERROR"):
            status = await self._start("partial-provider-failure")

        self.assertTrue(status.is_pending)
        self.assertIsNone(status.values["error"])
        self.assertEqual(len(status.values["raw_data"]), 1)
        self.assertTrue(status.values["coverage_report"]["search_error"])
        self.assertNotIn("private", str(status.to_dict()))
        tavily = status.values["provider_telemetry"]["tavily"]
        self.assertEqual(tavily["request_count"], 2)
        self.assertEqual(tavily["last_status"], "error")
        self.assertEqual(
            [call["status"] for call in tavily["requests"]], ["success", "error"]
        )
        self.assertIn("### Sources", status.digest)

    async def test_invalid_model_plan_uses_heuristic_queries(self) -> None:
        _FakeChatOpenAI.plan = "not JSON"

        status = await self._start("invalid-plan")

        self.assertTrue(status.is_pending)
        self.assertEqual(status.values["coverage_report"]["planning_mode"], "heuristic")
        self.assertEqual(
            status.values["research_plan"][0],
            "latest news metrics trends updates on agent orchestration",
        )

    async def test_no_openai_uses_heuristic_plan_and_source_fallback(self) -> None:
        with patch(
            "src.graph.nodes.get_settings",
            return_value=_settings(openai_api_key=None),
        ), patch(
            "src.graph.nodes.ChatOpenAI",
            side_effect=AssertionError("no-LLM mode must not construct ChatOpenAI"),
        ):
            status = await self._start("no-openai-plan")

        self.assertTrue(status.is_pending)
        self.assertEqual(status.values["coverage_report"]["planning_mode"], "heuristic")
        self.assertFalse(status.values["extracted_metrics"]["llm_synthesis"])
        self.assertEqual(
            status.values["extracted_metrics"]["fallback_reason"],
            "openai_not_configured",
        )


if __name__ == "__main__":
    unittest.main()
