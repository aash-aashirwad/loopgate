"""Minimal async Telegram Bot API client for approval prompts."""

from __future__ import annotations

import logging
from typing import Any

import httpx

from src.config import Settings

logger = logging.getLogger(__name__)

TELEGRAM_API_BASE = "https://api.telegram.org"
MAX_MESSAGE_LENGTH = 4_096
MAX_CALLBACK_DATA_BYTES = 64


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 3)].rstrip() + "..."


def _split_text(text: str, limit: int) -> list[str]:
    """Split without dropping text, preferring newline boundaries."""
    if not text:
        return [""]
    parts: list[str] = []
    remaining = text
    while len(remaining) > limit:
        newline = remaining.rfind("\n", 0, limit + 1)
        split_at = newline + 1 if newline >= limit // 2 else limit
        parts.append(remaining[:split_at])
        remaining = remaining[split_at:]
    parts.append(remaining)
    return parts


class TelegramClient:
    """Small wrapper around the Telegram Bot API.

    Delivery failures are logged and reported via ``False`` rather than raised:
    a Telegram outage must never crash the pipeline.
    """

    def __init__(
        self,
        *,
        bot_token: str | None = None,
        chat_id: str | None = None,
        timeout: float = 15.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.bot_token = bot_token
        self.chat_id = chat_id
        self.timeout = timeout
        self._transport = transport

    @classmethod
    def from_settings(cls, settings: Settings) -> "TelegramClient":
        return cls(
            bot_token=settings.telegram_bot_token,
            chat_id=settings.telegram_chat_id,
        )

    @property
    def enabled(self) -> bool:
        return bool(self.bot_token and self.chat_id)

    async def send_digest(self, *, thread_id: str, topic: str, digest: str) -> bool:
        """Send the complete digest, with approval buttons on the final part."""
        if not self.enabled:
            logger.info("Telegram is not configured; skipping digest delivery.")
            return False

        approve = f"approve:{thread_id}"
        reject = f"reject:{thread_id}"
        if max(len(approve), len(reject)) > MAX_CALLBACK_DATA_BYTES:
            logger.error("thread_id %r is too long for Telegram callback_data", thread_id)
            return False

        body = digest.strip() or "(The compiler did not produce a digest.)"
        text = (
            "📊 loopgate research digest\n"
            f"Topic: {topic}\n"
            f"Thread: {thread_id}\n\n"
            f"{body}"
        )

        reply_markup = {
            "inline_keyboard": [
                [{"text": "✅ Approve", "callback_data": approve}],
                [{"text": "❌ Reject", "callback_data": reject}],
            ]
        }
        parts = _split_text(text, MAX_MESSAGE_LENGTH)
        for index, part in enumerate(parts):
            delivered = await self.send_message(
                part,
                reply_markup=reply_markup if index == len(parts) - 1 else None,
            )
            if not delivered:
                return False
        return True

    async def send_message(
        self,
        text: str,
        *,
        chat_id: str | None = None,
        reply_markup: dict[str, Any] | None = None,
    ) -> bool:
        if not self.enabled:
            logger.info("Telegram is not configured; skipping message delivery.")
            return False

        payload: dict[str, Any] = {
            "chat_id": chat_id or self.chat_id,
            "text": _truncate(text, MAX_MESSAGE_LENGTH),
            "disable_web_page_preview": True,
        }
        if reply_markup is not None:
            payload["reply_markup"] = reply_markup

        return await self._post("sendMessage", payload)

    async def answer_callback_query(
        self, callback_query_id: str, *, text: str | None = None
    ) -> bool:
        """Stop the Telegram client-side loading spinner for a button press."""
        if not self.enabled or not callback_query_id:
            return False
        payload: dict[str, Any] = {"callback_query_id": callback_query_id}
        if text:
            payload["text"] = _truncate(text, 200)
        return await self._post("answerCallbackQuery", payload)

    async def _post(self, method: str, payload: dict[str, Any]) -> bool:
        assert self.bot_token  # guarded by ``enabled``
        url = f"{TELEGRAM_API_BASE}/bot{self.bot_token}/{method}"
        try:
            async with httpx.AsyncClient(
                timeout=self.timeout, transport=self._transport
            ) as client:
                response = await client.post(url, json=payload)
            if response.status_code >= 400:
                logger.error(
                    "Telegram %s failed (%s): %s",
                    method,
                    response.status_code,
                    response.text[:500],
                )
                return False
            return True
        except httpx.HTTPError:
            logger.exception("Telegram %s request failed", method)
            return False
