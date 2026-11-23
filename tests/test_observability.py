"""Optional Langfuse initialization, sanitization, and failure-isolation tests."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.config import Settings
from src.graph.nodes import _provider_request
from src.utils.observability import (
    Observability,
    get_observability,
    traced_node,
)


class _FakeObservation:
    def __init__(self) -> None:
        self.updates: list[dict[str, object]] = []

    def update(self, **kwargs: object) -> None:
        self.updates.append(kwargs)


class _FakeManager:
    def __init__(self) -> None:
        self.observation = _FakeObservation()
        self.close_calls = 0

    def __enter__(self) -> _FakeObservation:
        return self.observation

    def __exit__(self, *args: object) -> None:
        self.close_calls += 1


class _FakeClient:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []
        self.managers: list[_FakeManager] = []
        self.flush_calls = 0

    def start_as_current_observation(self, **kwargs: object) -> _FakeManager:
        self.calls.append(kwargs)
        manager = _FakeManager()
        self.managers.append(manager)
        return manager

    def flush(self) -> None:
        self.flush_calls += 1


class ObservabilityTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        get_observability.cache_clear()

    def tearDown(self) -> None:
        get_observability.cache_clear()

    def test_unconfigured_tracing_does_not_import_langfuse(self) -> None:
        with patch("src.utils.observability.get_settings", return_value=Settings()), patch(
            "src.utils.observability.import_module"
        ) as importer:
            observability = get_observability()

        self.assertIsNone(observability.client)
        importer.assert_not_called()
        with observability.observation(name="noop") as observation:
            observation.update(output={"status": "ok"})

    def test_configured_client_receives_sanitized_observation_and_flushes(self) -> None:
        settings = Settings(
            langfuse_public_key="public-test",
            langfuse_secret_key="secret-test",
            langfuse_host="https://langfuse.test",
        )
        client = _FakeClient()
        factory = Mock(return_value=client)
        with patch("src.utils.observability.get_settings", return_value=settings), patch(
            "src.utils.observability.import_module",
            return_value=SimpleNamespace(Langfuse=factory),
        ):
            observability = get_observability()

        factory.assert_called_once_with(
            public_key="public-test",
            secret_key="secret-test",
            base_url="https://langfuse.test",
        )
        with observability.observation(
            name="loopgate.test", input={"research_step": 1}, model="local-model"
        ) as observation:
            observation.update(output={"status": "success"})
        observability.flush()

        self.assertEqual(client.calls[0]["name"], "loopgate.test")
        self.assertNotIn("secret-test", str(client.calls))
        self.assertEqual(client.managers[0].close_calls, 1)
        self.assertEqual(client.flush_calls, 1)

    def test_missing_optional_package_degrades_to_noop(self) -> None:
        settings = Settings(
            langfuse_public_key="public-test", langfuse_secret_key="secret-test"
        )
        with patch("src.utils.observability.get_settings", return_value=settings), patch(
            "src.utils.observability.import_module", side_effect=ImportError("missing")
        ), self.assertLogs("src.utils.observability", level="WARNING"):
            observability = get_observability()

        self.assertIsNone(observability.client)
        with observability.observation(name="noop") as observation:
            observation.update(output={"status": "ok"})

    async def test_node_tracing_excludes_digest_and_source_content(self) -> None:
        client = _FakeClient()
        observability = Observability(client=client)

        @traced_node("demo")
        async def node(state: dict[str, object]) -> dict[str, object]:
            return {
                "compiled_digest": "private full digest",
                "raw_data": [{"content": "private source text"}],
                "research_step": 2,
                "extracted_metrics": {"model_provider": "ollama"},
            }

        with patch(
            "src.utils.observability.get_observability", return_value=observability
        ):
            result = await node({"research_step": 1})

        self.assertEqual(result["research_step"], 2)
        observation_data = str(client.calls) + str(
            client.managers[0].observation.updates
        )
        self.assertIn("ollama", observation_data)
        self.assertNotIn("private full digest", observation_data)
        self.assertNotIn("private source text", observation_data)

    async def test_provider_generation_records_usage_without_model_content(self) -> None:
        client = _FakeClient()
        observability = Observability(client=client)

        async def call() -> SimpleNamespace:
            return SimpleNamespace(
                content="private model output",
                usage_metadata={"input_tokens": 4, "output_tokens": 2, "total_tokens": 6},
            )

        with patch("src.graph.nodes.get_observability", return_value=observability):
            _, error, _ = await _provider_request(
                {}, "ollama", "synthesis", call(), model="qwen3:4b"
            )

        self.assertIsNone(error)
        self.assertEqual(client.calls[0]["as_type"], "generation")
        self.assertEqual(client.calls[0]["model"], "qwen3:4b")
        update = client.managers[0].observation.updates[0]
        self.assertEqual(
            update["usage_details"], {"input": 4, "output": 2, "total": 6}
        )
        self.assertNotIn("private model output", str(client.calls) + str(update))

    def test_application_exceptions_propagate_and_close_observation(self) -> None:
        client = _FakeClient()
        observability = Observability(client=client)

        with self.assertRaisesRegex(ValueError, "application failure"):
            with observability.observation(name="loopgate.failure"):
                raise ValueError("application failure")

        self.assertEqual(client.managers[0].close_calls, 1)


if __name__ == "__main__":
    unittest.main()
