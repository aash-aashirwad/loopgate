"""Telegram Bot API client tests using a mock transport."""

from __future__ import annotations

import json
import unittest

import httpx

from src.utils.telegram import MAX_MESSAGE_LENGTH, TelegramClient


class TelegramClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_send_digest_posts_approval_keyboard(self) -> None:
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(200, json={"ok": True})

        client = TelegramClient(
            bot_token="token",
            chat_id="chat",
            transport=httpx.MockTransport(handler),
        )
        sent = await client.send_digest(
            thread_id="thread-a", topic="telemetry", digest="x" * 5_000
        )

        self.assertTrue(sent)
        self.assertEqual(len(requests), 2)
        payloads = [json.loads(request.content) for request in requests]
        self.assertTrue(
            all("/bottoken/sendMessage" in str(request.url) for request in requests)
        )
        self.assertTrue(all(payload["chat_id"] == "chat" for payload in payloads))
        self.assertTrue(
            all(len(payload["text"]) <= MAX_MESSAGE_LENGTH for payload in payloads)
        )
        reconstructed = "".join(payload["text"] for payload in payloads)
        self.assertEqual(
            reconstructed,
            "📊 loopgate research digest\n"
            "Topic: telemetry\n"
            "Thread: thread-a\n\n" + "x" * 5_000,
        )
        self.assertNotIn("reply_markup", payloads[0])
        buttons = payloads[-1]["reply_markup"]["inline_keyboard"]
        self.assertEqual(buttons[0][0]["callback_data"], "approve:thread-a")
        self.assertEqual(buttons[1][0]["callback_data"], "reject:thread-a")

    async def test_multipart_delivery_stops_after_a_failed_part(self) -> None:
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            if len(requests) == 2:
                return httpx.Response(400, json={"ok": False})
            return httpx.Response(200, json={"ok": True})

        client = TelegramClient(
            bot_token="token",
            chat_id="chat",
            transport=httpx.MockTransport(handler),
        )
        sent = await client.send_digest(
            thread_id="thread-a", topic="telemetry", digest="x" * 9_000
        )

        self.assertFalse(sent)
        self.assertEqual(len(requests), 2)

    async def test_answer_callback_query(self) -> None:
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(200, json={"ok": True})

        client = TelegramClient(
            bot_token="token",
            chat_id="chat",
            transport=httpx.MockTransport(handler),
        )
        answered = await client.answer_callback_query("cq1", text="Approved")

        self.assertTrue(answered)
        self.assertIn("/bottoken/answerCallbackQuery", str(requests[0].url))
        payload = json.loads(requests[0].content)
        self.assertEqual(payload, {"callback_query_id": "cq1", "text": "Approved"})

    async def test_disabled_client_is_a_noop(self) -> None:
        client = TelegramClient(bot_token=None, chat_id=None)
        self.assertFalse(
            await client.send_digest(thread_id="t", topic="topic", digest="digest")
        )
        self.assertFalse(await client.send_message("hello"))
        self.assertFalse(await client.answer_callback_query("cq1"))

    async def test_overlong_thread_id_is_refused(self) -> None:
        client = TelegramClient(bot_token="token", chat_id="chat")
        self.assertFalse(
            await client.send_digest(
                thread_id="t" * 60, topic="topic", digest="digest"
            )
        )

    async def test_api_errors_return_false(self) -> None:
        def handler(_: httpx.Request) -> httpx.Response:
            return httpx.Response(400, json={"ok": False, "description": "bad"})

        client = TelegramClient(
            bot_token="token",
            chat_id="chat",
            transport=httpx.MockTransport(handler),
        )
        self.assertFalse(await client.send_message("hello"))


if __name__ == "__main__":
    unittest.main()
