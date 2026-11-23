"""Optional Ollama client, provider precedence, and fallback tests."""

from __future__ import annotations

import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx

from src.config import get_settings
from src.pipeline import PipelineRunner
from src.utils.ollama import OllamaChatClient

_VALID_DIGEST = (
    "### Technical Telemetry\nLocal evidence [1].\n\n"
    "### Core Narrative\nThe local model used cited evidence [1].\n\n"
    "### Extracted Key Metrics\n- Sources: 3 [1]."
)


def _source(index: int) -> dict[str, str]:
    domain = "example.test" if index < 2 else "other.test"
    return {
        "title": f"Source {index}",
        "url": f"https://{domain}/{index}",
        "content": f"Verified local evidence {index}.",
    }


class _FakeTavilyClient:
    def __init__(self, api_key: str | None = None) -> None:
        pass

    def search(self, **_: object) -> dict[str, object]:
        return {"results": [_source(index) for index in range(1, 4)]}


class _FakeOllamaClient:
    prompts: list[str] = []
    fail = False

    def __init__(self, **_: object) -> None:
        pass

    async def ainvoke(self, prompt: str) -> SimpleNamespace:
        type(self).prompts.append(prompt)
        if type(self).fail:
            raise RuntimeError("private Ollama failure")
        content = (
            json.dumps({"queries": ["local model evidence"]})
            if "research planning agent" in prompt
            else _VALID_DIGEST
        )
        return SimpleNamespace(
            content=content,
            usage_metadata={"input_tokens": 6, "output_tokens": 3, "total_tokens": 9},
        )


class _FakeOpenAIClient(_FakeOllamaClient):
    pass


def _settings(*, openai_api_key: str | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        tavily_api_key="tavily-key",
        openai_api_key=openai_api_key,
        openai_model="gpt-4o-mini",
        ollama_base_url="http://127.0.0.1:11434",
        ollama_model="qwen3:4b",
        max_research_steps=2,
        local_ranking_enabled=False,
    )


class OllamaClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_non_streaming_http_contract_and_token_usage(self) -> None:
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(
                200,
                json={
                    "message": {"content": "Local answer"},
                    "prompt_eval_count": 11,
                    "eval_count": 7,
                },
            )

        client = OllamaChatClient(
            base_url="http://127.0.0.1:11434/",
            model="qwen3:4b",
            temperature=0.1,
            timeout=12.0,
            max_completion_tokens=321,
            transport=httpx.MockTransport(handler),
        )
        response = await client.ainvoke("Answer with local evidence")

        self.assertEqual(response.content, "Local answer")
        self.assertEqual(
            response.usage_metadata,
            {"input_tokens": 11, "output_tokens": 7, "total_tokens": 18},
        )
        request = requests[0]
        self.assertEqual(str(request.url), "http://127.0.0.1:11434/api/chat")
        payload = json.loads(request.content)
        self.assertEqual(payload["model"], "qwen3:4b")
        self.assertFalse(payload["stream"])
        self.assertEqual(payload["options"]["num_predict"], 321)
        self.assertEqual(payload["messages"][0]["role"], "user")


class OllamaGraphTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._env_patch = patch.dict(os.environ, {"LOOPGATE_CHECKPOINT_DB": ""})
        self._env_patch.start()
        get_settings.cache_clear()
        _FakeOllamaClient.prompts = []
        _FakeOllamaClient.fail = False
        self._tavily_patch = patch(
            "src.graph.nodes.TavilyClient", _FakeTavilyClient
        )
        self._tavily_patch.start()

    def tearDown(self) -> None:
        self._tavily_patch.stop()
        self._env_patch.stop()
        get_settings.cache_clear()

    async def test_ollama_supports_planning_synthesis_and_telemetry(self) -> None:
        with patch(
            "src.graph.nodes.get_settings", return_value=_settings()
        ), patch(
            "src.graph.nodes.OllamaChatClient", _FakeOllamaClient
        ), patch(
            "src.graph.nodes.ChatOpenAI",
            side_effect=AssertionError("OpenAI must not be constructed"),
        ):
            status = await PipelineRunner().start(
                "local model research", thread_id="ollama-success"
            )

        self.assertTrue(status.is_pending)
        self.assertEqual(status.values["coverage_report"]["planning_mode"], "ollama")
        self.assertEqual(status.values["extracted_metrics"]["model_provider"], "ollama")
        self.assertTrue(status.values["extracted_metrics"]["llm_synthesis"])
        telemetry = status.values["provider_telemetry"]["ollama"]
        self.assertEqual(telemetry["request_count"], 2)
        self.assertEqual(telemetry["last_operation"], "synthesis")
        self.assertEqual(
            telemetry["token_usage"],
            {"input_tokens": 12, "output_tokens": 6, "total_tokens": 18},
        )
        self.assertEqual(len(_FakeOllamaClient.prompts), 2)

    async def test_ollama_failure_uses_sanitized_fallbacks(self) -> None:
        _FakeOllamaClient.fail = True
        with patch(
            "src.graph.nodes.get_settings", return_value=_settings()
        ), patch(
            "src.graph.nodes.OllamaChatClient", _FakeOllamaClient
        ), self.assertLogs("src.graph.nodes", level="ERROR"):
            status = await PipelineRunner().start(
                "local model research", thread_id="ollama-failure"
            )

        self.assertTrue(status.is_pending)
        self.assertEqual(status.values["coverage_report"]["planning_mode"], "heuristic")
        self.assertEqual(
            status.values["extracted_metrics"]["fallback_reason"], "ollama_error"
        )
        self.assertEqual(
            status.values["provider_telemetry"]["ollama"]["request_count"], 2
        )
        self.assertNotIn("private", str(status.to_dict()))
        self.assertIn("### Sources", status.digest)

    async def test_openai_has_explicit_precedence_over_ollama(self) -> None:
        with patch(
            "src.graph.nodes.get_settings",
            return_value=_settings(openai_api_key="openai-key"),
        ), patch(
            "src.graph.nodes.ChatOpenAI", _FakeOpenAIClient
        ), patch(
            "src.graph.nodes.OllamaChatClient",
            side_effect=AssertionError("Ollama must not be constructed"),
        ):
            status = await PipelineRunner().start(
                "provider precedence", thread_id="provider-precedence"
            )

        self.assertEqual(status.values["coverage_report"]["planning_mode"], "openai")
        self.assertEqual(status.values["extracted_metrics"]["model_provider"], "openai")
        self.assertNotIn("ollama", status.values["provider_telemetry"])


if __name__ == "__main__":
    unittest.main()
