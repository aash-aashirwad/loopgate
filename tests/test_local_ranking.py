"""Optional local-ranking tests with fake tensor operations and providers."""

from __future__ import annotations

import math
import os
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from src.config import get_settings
from src.pipeline import PipelineRunner
from src.utils.ranking import rank_sources


class _Vector:
    def __init__(self, data: Any) -> None:
        self.data = data

    def unsqueeze(self, _: int) -> "_Vector":
        return self


class _Scores:
    def __init__(self, values: list[float]) -> None:
        self.values = values

    def tolist(self) -> list[float]:
        return self.values


class _Functional:
    @staticmethod
    def cosine_similarity(query: _Vector, documents: _Vector, dim: int) -> _Scores:
        assert dim == 1
        query_norm = math.sqrt(sum(value * value for value in query.data))
        scores = []
        for document in documents.data:
            document_norm = math.sqrt(sum(value * value for value in document))
            denominator = query_norm * document_norm
            dot = sum(left * right for left, right in zip(query.data, document))
            scores.append(dot / denominator if denominator else 0.0)
        return _Scores(scores)


class _FakeTorch:
    float32 = "float32"
    nn = SimpleNamespace(functional=_Functional())

    @staticmethod
    def tensor(data: Any, dtype: str) -> _Vector:
        assert dtype == _FakeTorch.float32
        return _Vector(data)


def _source(index: int) -> dict[str, str]:
    return {
        "title": f"Source {index}",
        "url": f"https://example.test/{index}",
        "content": f"Content for source {index}.",
    }


class _FakeTavilyClient:
    search_kwargs: dict[str, Any] = {}

    def __init__(self, api_key: str | None = None) -> None:
        pass

    def search(self, **kwargs: object) -> dict[str, object]:
        type(self).search_kwargs = dict(kwargs)
        return {"results": [_source(index) for index in range(6)]}


class LocalRankingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._env_patch = patch.dict(os.environ, {"LOOPGATE_CHECKPOINT_DB": ""})
        self._env_patch.start()
        get_settings.cache_clear()
        _FakeTavilyClient.search_kwargs = {}
        self.settings = SimpleNamespace(
            tavily_api_key="tavily-key",
            openai_api_key=None,
            openai_model="gpt-4o-mini",
            max_research_steps=1,
            local_ranking_enabled=True,
        )

    def tearDown(self) -> None:
        self._env_patch.stop()
        get_settings.cache_clear()

    async def _start(self):
        runner = PipelineRunner()
        return await runner.start("local source ranking", thread_id="local-ranking")

    async def test_ranker_orders_sources_by_query_similarity(self) -> None:
        sources = [
            {"title": "Unrelated", "content": "cooking bread recipes"},
            {"title": "Agent checkpoints", "content": "checkpointed agent state"},
        ]
        with patch("src.utils.ranking.import_module", return_value=_FakeTorch):
            ranked = rank_sources("agent checkpoint", sources)

        self.assertEqual(ranked[0]["title"], "Agent checkpoints")

    async def test_ranker_is_stable_for_equal_scores(self) -> None:
        sources = [{"title": "first"}, {"title": "second"}]
        with patch("src.utils.ranking.import_module", return_value=_FakeTorch):
            ranked = rank_sources("unmatched", sources)

        self.assertEqual([item["title"] for item in ranked], ["first", "second"])

    async def test_disabled_ranking_never_invokes_the_ranker(self) -> None:
        self.settings.local_ranking_enabled = False
        with patch(
            "src.graph.nodes.get_settings", return_value=self.settings
        ), patch("src.graph.nodes.TavilyClient", _FakeTavilyClient), patch(
            "src.graph.nodes.rank_sources",
            side_effect=AssertionError("disabled ranking must not run"),
        ) as rank:
            status = await self._start()

        self.assertTrue(status.is_pending)
        rank.assert_not_called()
        self.assertEqual(_FakeTavilyClient.search_kwargs["max_results"], 5)
        self.assertEqual(status.values["coverage_report"]["local_ranking"], "disabled")

    async def test_enabled_ranking_fetches_more_candidates_and_caps_results(self) -> None:
        with patch(
            "src.graph.nodes.get_settings", return_value=self.settings
        ), patch("src.graph.nodes.TavilyClient", _FakeTavilyClient), patch(
            "src.graph.nodes.rank_sources", side_effect=lambda _, sources: list(reversed(sources))
        ) as rank:
            status = await self._start()

        self.assertTrue(status.is_pending)
        self.assertEqual(_FakeTavilyClient.search_kwargs["max_results"], 10)
        rank.assert_called_once()
        self.assertEqual(len(status.values["raw_data"]), 5)
        self.assertEqual(status.values["raw_data"][0]["url"], "https://example.test/5")
        self.assertEqual(status.values["coverage_report"]["local_ranking"], "applied")

    async def test_missing_torch_retains_provider_order(self) -> None:
        with patch(
            "src.graph.nodes.get_settings", return_value=self.settings
        ), patch("src.graph.nodes.TavilyClient", _FakeTavilyClient), patch(
            "src.utils.ranking.import_module", side_effect=ImportError("torch missing")
        ):
            status = await self._start()

        self.assertTrue(status.is_pending)
        self.assertEqual(len(status.values["raw_data"]), 5)
        self.assertEqual(status.values["raw_data"][0]["url"], "https://example.test/0")
        self.assertEqual(status.values["coverage_report"]["local_ranking"], "unavailable")

    async def test_ranking_failure_does_not_fail_research(self) -> None:
        with patch(
            "src.graph.nodes.get_settings", return_value=self.settings
        ), patch("src.graph.nodes.TavilyClient", _FakeTavilyClient), patch(
            "src.graph.nodes.rank_sources", side_effect=RuntimeError("private tensor error")
        ), self.assertLogs("src.graph.nodes", level="ERROR"):
            status = await self._start()

        self.assertTrue(status.is_pending)
        self.assertIsNone(status.values["error"])
        self.assertEqual(status.values["coverage_report"]["local_ranking"], "failed")
        self.assertNotIn("private", str(status.to_dict()))


if __name__ == "__main__":
    unittest.main()
