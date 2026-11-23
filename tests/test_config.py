"""Environment loading tests for release and security settings."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from src.config import get_settings


class SettingsTests(unittest.TestCase):
    def tearDown(self) -> None:
        get_settings.cache_clear()

    def test_loads_security_environment(self) -> None:
        with patch.dict(
            os.environ,
            {
                "LOOPGATE_ENV": "production",
                "LOOPGATE_API_KEY": "api-secret",
                "OPENAI_MODEL": "test-model",
            },
            clear=True,
        ):
            get_settings.cache_clear()
            settings = get_settings()

        self.assertTrue(settings.is_production)
        self.assertEqual(settings.api_key, "api-secret")
        self.assertEqual(settings.openai_model, "test-model")

    def test_blank_model_and_placeholder_api_key_use_safe_defaults(self) -> None:
        with patch.dict(
            os.environ,
            {"LOOPGATE_API_KEY": "your_api_key_here", "OPENAI_MODEL": "   "},
            clear=True,
        ):
            get_settings.cache_clear()
            settings = get_settings()

        self.assertIsNone(settings.api_key)
        self.assertEqual(settings.openai_model, "gpt-4o-mini")
        self.assertFalse(settings.is_production)

    def test_research_controls_are_typed_and_bounded(self) -> None:
        with patch.dict(
            os.environ,
            {
                "LOOPGATE_MAX_RESEARCH_STEPS": "99",
                "LOOPGATE_LOCAL_RANKING": "TRUE",
            },
            clear=True,
        ):
            get_settings.cache_clear()
            settings = get_settings()

        self.assertEqual(settings.max_research_steps, 5)
        self.assertTrue(settings.local_ranking_enabled)

    def test_loads_optional_ollama_configuration(self) -> None:
        with patch.dict(
            os.environ,
            {
                "OLLAMA_BASE_URL": "http://127.0.0.1:11434/",
                "OLLAMA_MODEL": "qwen3:4b",
            },
            clear=True,
        ):
            get_settings.cache_clear()
            settings = get_settings()

        self.assertEqual(settings.ollama_base_url, "http://127.0.0.1:11434")
        self.assertEqual(settings.ollama_model, "qwen3:4b")

    def test_run_deadline_is_typed_and_positive(self) -> None:
        with patch.dict(
            os.environ, {"LOOPGATE_RUN_DEADLINE_SECONDS": "12.5"}, clear=True
        ):
            get_settings.cache_clear()
            settings = get_settings()

        self.assertEqual(settings.run_deadline_seconds, 12.5)

    def test_invalid_run_deadlines_use_safe_default(self) -> None:
        for value in ("not-a-number", "0", "-1", "nan", "inf"):
            with self.subTest(value=value), patch.dict(
                os.environ, {"LOOPGATE_RUN_DEADLINE_SECONDS": value}, clear=True
            ):
                get_settings.cache_clear()
                self.assertEqual(get_settings().run_deadline_seconds, 300.0)

    def test_invalid_research_controls_use_safe_defaults(self) -> None:
        with patch.dict(
            os.environ,
            {
                "LOOPGATE_MAX_RESEARCH_STEPS": "not-a-number",
                "LOOPGATE_LOCAL_RANKING": "false",
            },
            clear=True,
        ):
            get_settings.cache_clear()
            settings = get_settings()

        self.assertEqual(settings.max_research_steps, 2)
        self.assertFalse(settings.local_ranking_enabled)


if __name__ == "__main__":
    unittest.main()
