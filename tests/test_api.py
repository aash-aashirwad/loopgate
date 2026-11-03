"""FastAPI gateway and Telegram webhook tests with injected fakes."""

from __future__ import annotations

import unittest
from typing import Any

from fastapi.testclient import TestClient

from src.api.main import create_app, parse_webhook_update
from src.config import Settings
from src.pipeline import (
    PipelineNotAwaitingApproval,
    PipelineNotFound,
    PipelineStatus,
)

SECRET_HEADERS = {"X-Telegram-Bot-Api-Secret-Token": "test-secret"}


class FakeRunner:
    def __init__(self, *, resume_error: Exception | None = None) -> None:
        self.resume_error = resume_error
        self.start_calls: list[tuple[str, str | None]] = []
        self.resume_calls: list[tuple[str, str]] = []

    async def start(self, topic: str, *, thread_id: str | None = None) -> PipelineStatus:
        self.start_calls.append((topic, thread_id))
        return PipelineStatus(
            thread_id=thread_id or "generated",
            values={
                "topic": topic,
                "approval_status": "pending",
                "compiled_digest": "# Digest",
                "raw_data": [{"title": "one"}],
                "messages": [],
            },
            next=("review_gate",),
        )

    async def resume(self, thread_id: str, action: str) -> PipelineStatus:
        self.resume_calls.append((thread_id, action))
        if self.resume_error is not None:
            raise self.resume_error
        return PipelineStatus(
            thread_id=thread_id,
            values={"topic": "topic", "approval_status": "approved", "messages": []},
            next=(),
        )

    async def status(self, thread_id: str) -> PipelineStatus:
        if thread_id == "missing":
            raise PipelineNotFound("Unknown thread: missing")
        return PipelineStatus(
            thread_id=thread_id,
            values={"topic": "topic", "approval_status": "pending"},
            next=("review_gate",),
        )


class FakeTelegram:
    enabled = True

    def __init__(self) -> None:
        self.digests: list[dict[str, str]] = []
        self.messages: list[str] = []
        self.answers: list[tuple[str, str | None]] = []

    async def send_digest(self, *, thread_id: str, topic: str, digest: str) -> bool:
        self.digests.append(
            {"thread_id": thread_id, "topic": topic, "digest": digest}
        )
        return True

    async def send_message(self, text: str, **_: Any) -> bool:
        self.messages.append(text)
        return True

    async def answer_callback_query(
        self, callback_query_id: str, *, text: str | None = None
    ) -> bool:
        self.answers.append((callback_query_id, text))
        return True


class WebhookTests(unittest.TestCase):
    def _client(
        self, *, runner: FakeRunner | None = None, telegram: FakeTelegram | None = None
    ) -> tuple[TestClient, FakeRunner, FakeTelegram]:
        self.runner = runner or FakeRunner()
        self.telegram = telegram or FakeTelegram()
        app = create_app(
            runner=self.runner,  # type: ignore[arg-type]
            telegram=self.telegram,  # type: ignore[arg-type]
            settings=Settings(telegram_webhook_secret="test-secret"),
        )
        self._client_context = TestClient(app)
        return self._client_context.__enter__(), self.runner, self.telegram

    def tearDown(self) -> None:
        context = getattr(self, "_client_context", None)
        if context is not None:
            context.__exit__(None, None, None)

    def test_health(self) -> None:
        client, _, _ = self._client()
        response = client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["service"], "loopgate-backend")

    def test_webhook_requires_secret(self) -> None:
        client, runner, _ = self._client()
        response = client.post(
            "/webhook/telegram",
            json={"callback_query": {"id": "cq1", "data": "approve:thread-a"}},
        )
        self.assertEqual(response.status_code, 401)
        self.assertEqual(runner.resume_calls, [])

    def test_wrong_secret_is_rejected(self) -> None:
        client, runner, _ = self._client()
        response = client.post(
            "/webhook/telegram",
            json={"thread_id": "thread-a", "action": "approve"},
            headers={"X-Telegram-Bot-Api-Secret-Token": "wrong"},
        )
        self.assertEqual(response.status_code, 401)
        self.assertEqual(runner.resume_calls, [])

    def test_callback_query_approves_and_acknowledges(self) -> None:
        client, runner, telegram = self._client()
        response = client.post(
            "/webhook/telegram",
            json={"callback_query": {"id": "cq1", "data": "approve:thread-a"}},
            headers=SECRET_HEADERS,
        )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(body["handled"])
        self.assertEqual(runner.resume_calls, [("thread-a", "approve")])
        self.assertEqual(telegram.answers, [("cq1", "Approved")])
        self.assertTrue(any("approved" in message for message in telegram.messages))

    def test_direct_payload_can_reject(self) -> None:
        client, runner, telegram = self._client()
        response = client.post(
            "/webhook/telegram",
            json={"thread_id": "thread-a", "action": "rejected"},
            headers=SECRET_HEADERS,
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(runner.resume_calls, [("thread-a", "reject")])
        self.assertEqual(telegram.answers, [])
        self.assertTrue(any("rejected" in message for message in telegram.messages))

    def test_unknown_thread_is_reported(self) -> None:
        client, _, telegram = self._client(
            runner=FakeRunner(resume_error=PipelineNotFound("nope"))
        )
        response = client.post(
            "/webhook/telegram",
            json={"callback_query": {"id": "cq1", "data": "approve:missing"}},
            headers=SECRET_HEADERS,
        )
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["handled"])
        self.assertEqual(response.json()["error"], "unknown_thread")
        self.assertIn("no longer awaiting review", telegram.answers[0][1])

    def test_not_awaiting_approval_is_reported(self) -> None:
        client, _, _ = self._client(
            runner=FakeRunner(resume_error=PipelineNotAwaitingApproval("done"))
        )
        response = client.post(
            "/webhook/telegram",
            json={"thread_id": "thread-a", "action": "approve"},
            headers=SECRET_HEADERS,
        )
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["handled"])
        self.assertEqual(response.json()["error"], "not_awaiting_approval")

    def test_unrecognized_action_is_ignored(self) -> None:
        client, runner, telegram = self._client()
        response = client.post(
            "/webhook/telegram",
            json={"callback_query": {"id": "cq1", "data": "publish:thread-a"}},
            headers=SECRET_HEADERS,
        )
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["handled"])
        self.assertEqual(runner.resume_calls, [])
        self.assertEqual(telegram.answers[0][1], "Unrecognized approval action.")

    def test_start_research_dispatches_and_sends_digest(self) -> None:
        client, runner, telegram = self._client()
        response = client.post(
            "/research",
            json={"topic": "telemetry trends", "thread_id": "thread-a"},
        )
        self.assertEqual(response.status_code, 202)
        self.assertEqual(runner.start_calls, [("telemetry trends", "thread-a")])
        self.assertEqual(telegram.digests[0]["thread_id"], "thread-a")
        self.assertEqual(telegram.digests[0]["digest"], "# Digest")

    def test_status_endpoint(self) -> None:
        client, _, _ = self._client()
        response = client.get("/research/thread-a")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "awaiting_approval")

    def test_status_endpoint_missing_thread(self) -> None:
        client, _, _ = self._client()
        response = client.get("/research/missing")
        self.assertEqual(response.status_code, 404)

    def test_thread_id_validation(self) -> None:
        client, _, _ = self._client()
        response = client.post(
            "/research",
            json={"topic": "telemetry trends", "thread_id": "bad id!"},
        )
        self.assertEqual(response.status_code, 422)


class ParserTests(unittest.TestCase):
    def test_parses_telegram_callback(self) -> None:
        action = parse_webhook_update(
            {"callback_query": {"id": "cq1", "data": "reject:thread-a"}}
        )
        assert action is not None
        self.assertEqual(action.action, "reject")
        self.assertEqual(action.thread_id, "thread-a")
        self.assertEqual(action.callback_query_id, "cq1")

    def test_parses_direct_payload(self) -> None:
        action = parse_webhook_update({"thread_id": "thread-a", "action": "APPROVED"})
        assert action is not None
        self.assertEqual(action.action, "approve")

    def test_rejects_malformed_payloads(self) -> None:
        self.assertIsNone(parse_webhook_update({}))
        self.assertIsNone(parse_webhook_update({"callback_query": {"data": "approve"}}))
        self.assertIsNone(
            parse_webhook_update({"callback_query": {"data": "publish:thread-a"}})
        )


if __name__ == "__main__":
    unittest.main()
