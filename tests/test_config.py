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


if __name__ == "__main__":
    unittest.main()
