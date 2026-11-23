"""Environment-backed configuration for loopgate."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from math import isfinite

from dotenv import load_dotenv

# Load .env once at import time. Real environment variables still win because
# python-dotenv does not override existing values by default.
load_dotenv()

_PLACEHOLDER_PREFIXES = ("your_", "changeme", "replace_me")
_DEFAULT_MAX_RESEARCH_STEPS = 2
_MAX_RESEARCH_STEPS = 5
_DEFAULT_RUN_DEADLINE_SECONDS = 300.0


def _clean(value: str | None) -> str | None:
    """Treat empty strings and template placeholders as "not configured"."""
    if value is None:
        return None
    value = value.strip()
    if not value:
        return None
    lowered = value.lower()
    if any(lowered.startswith(prefix) for prefix in _PLACEHOLDER_PREFIXES):
        return None
    return value


def _enabled(value: str | None) -> bool:
    return bool(value and value.strip().lower() in {"1", "true", "yes", "on"})


def _bounded_research_steps(value: str | None) -> int:
    try:
        steps = int(value) if value is not None else _DEFAULT_MAX_RESEARCH_STEPS
    except ValueError:
        return _DEFAULT_MAX_RESEARCH_STEPS
    return min(max(steps, 1), _MAX_RESEARCH_STEPS)


def _run_deadline_seconds(value: str | None) -> float:
    try:
        seconds = float(value) if value is not None else _DEFAULT_RUN_DEADLINE_SECONDS
    except ValueError:
        return _DEFAULT_RUN_DEADLINE_SECONDS
    if not isfinite(seconds) or seconds <= 0:
        return _DEFAULT_RUN_DEADLINE_SECONDS
    return seconds


@dataclass(frozen=True, slots=True)
class Settings:
    """Typed view over loopgate's environment variables."""

    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"
    ollama_base_url: str | None = None
    ollama_model: str | None = None
    tavily_api_key: str | None = None
    max_research_steps: int = _DEFAULT_MAX_RESEARCH_STEPS
    run_deadline_seconds: float = _DEFAULT_RUN_DEADLINE_SECONDS
    local_ranking_enabled: bool = False

    api_key: str | None = None
    environment: str = "development"
    telegram_bot_token: str | None = None
    telegram_chat_id: str | None = None
    telegram_webhook_secret: str | None = None

    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str = "https://cloud.langfuse.com"

    # Optional SQLite file path for durable, restart-safe checkpoints.
    checkpoint_db: str | None = None

    @property
    def telegram_enabled(self) -> bool:
        """True when the bot can actually deliver approval prompts."""
        return bool(self.telegram_bot_token and self.telegram_chat_id)

    @property
    def is_production(self) -> bool:
        return self.environment.strip().lower() == "production"


def _load_settings() -> Settings:
    return Settings(
        openai_api_key=_clean(os.getenv("OPENAI_API_KEY")),
        openai_model=_clean(os.getenv("OPENAI_MODEL")) or "gpt-4o-mini",
        ollama_base_url=(
            _clean(os.getenv("OLLAMA_BASE_URL")) or ""
        ).rstrip("/")
        or None,
        ollama_model=_clean(os.getenv("OLLAMA_MODEL")),
        tavily_api_key=_clean(os.getenv("TAVILY_API_KEY")),
        max_research_steps=_bounded_research_steps(
            os.getenv("LOOPGATE_MAX_RESEARCH_STEPS")
        ),
        run_deadline_seconds=_run_deadline_seconds(
            os.getenv("LOOPGATE_RUN_DEADLINE_SECONDS")
        ),
        local_ranking_enabled=_enabled(os.getenv("LOOPGATE_LOCAL_RANKING")),
        api_key=_clean(os.getenv("LOOPGATE_API_KEY")),
        environment=_clean(os.getenv("LOOPGATE_ENV")) or "development",
        telegram_bot_token=_clean(os.getenv("TELEGRAM_BOT_TOKEN")),
        telegram_chat_id=_clean(os.getenv("TELEGRAM_CHAT_ID")),
        telegram_webhook_secret=_clean(os.getenv("TELEGRAM_WEBHOOK_SECRET")),
        langfuse_public_key=_clean(os.getenv("LANGFUSE_PUBLIC_KEY")),
        langfuse_secret_key=_clean(os.getenv("LANGFUSE_SECRET_KEY")),
        langfuse_host=os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com"),
        checkpoint_db=_clean(os.getenv("LOOPGATE_CHECKPOINT_DB")),
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached process settings. Call ``get_settings.cache_clear()`` in tests."""
    return _load_settings()
