"""Minimal asynchronous client for non-streaming local Ollama chat requests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx


@dataclass(slots=True)
class OllamaResponse:
    """LangChain-shaped response fields consumed by the graph compiler."""

    content: Any
    usage_metadata: dict[str, int]


@dataclass(slots=True)
class OllamaChatClient:
    """Call a local Ollama server without downloading or managing models."""

    base_url: str
    model: str
    temperature: float
    timeout: float
    max_completion_tokens: int
    transport: httpx.AsyncBaseTransport | None = None

    async def ainvoke(self, prompt: str) -> OllamaResponse:
        """Return one complete chat response with normalized token usage."""
        async with httpx.AsyncClient(
            timeout=self.timeout, transport=self.transport
        ) as client:
            response = await client.post(
                f"{self.base_url.rstrip('/')}/api/chat",
                json={
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                    "options": {
                        "temperature": self.temperature,
                        "num_predict": self.max_completion_tokens,
                    },
                },
            )
            response.raise_for_status()
            payload = response.json()

        message = payload.get("message") if isinstance(payload, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        usage: dict[str, int] = {}
        if isinstance(payload, dict):
            for name, source in (
                ("input_tokens", "prompt_eval_count"),
                ("output_tokens", "eval_count"),
            ):
                value = payload.get(source)
                if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                    usage[name] = value
        if len(usage) == 2:
            usage["total_tokens"] = usage["input_tokens"] + usage["output_tokens"]
        return OllamaResponse(content=content, usage_metadata=usage)
