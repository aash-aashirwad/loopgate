"""FastAPI gateway and Telegram webhook tests with injected fakes."""

from __future__ import annotations

import unittest
from typing import Any
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.api.main import create_app, parse_webhook_update
from src.config import Settings
from src.pipeline import (
    PipelineConflict,
    PipelineNotAwaitingApproval,
    PipelineNotFound,
    PipelineStatus,
)

SECRET_HEADERS = {"X-Telegram-Bot-Api-Secret-Token": "test-secret"}
TEST_SETTINGS = Settings(
    telegram_webhook_secret="test-secret", tavily_api_key="tavily-key"
)


class FakeRunner:
    def __init__(
        self,
        *,
        resume_error: Exception | None = None,
        start_error: str | None = None,
        start_digest: str = "# Digest",
        start_exception: Exception | None = None,
    ) -> None:
        self.resume_error = resume_error
        self.start_error = start_error
        self.start_exception = start_exception
        self.start_digest = start_digest
        self.start_calls: list[tuple[str, str | None]] = []
        self.resume_calls: list[tuple[str, str]] = []
        self.threads: dict[str, PipelineStatus] = {}
        self.close_calls = 0

    async def start(self, topic: str, *, thread_id: str | None = None) -> PipelineStatus:
        self.start_calls.append((topic, thread_id))
        if self.start_exception is not None:
            raise self.start_exception
        thread_id = thread_id or "generated"
        if thread_id in self.threads:
            raise PipelineConflict(f"Thread already exists: {thread_id}")
        status = PipelineStatus(
            thread_id=thread_id,
            values={
                "topic": topic,
                "approval_status": "pending",
                "compiled_digest": self.start_digest,
                "raw_data": [{"title": "one"}],
                "messages": [],
                "provider_telemetry": {
                    "tavily": {
                        "request_count": 1,
                        "total_latency_ms": 1.25,
                        "last_operation": "search",
                        "last_status": "success",
                        "requests": [
                            {
                                "operation": "search",
                                "latency_ms": 1.25,
                                "status": "success",
                            }
                        ],
                    }
                },
                "error": self.start_error,
            },
            next=() if self.start_error else ("review_gate",),
        )
        self.threads[thread_id] = status
        return status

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
        try:
            return self.threads[thread_id]
        except KeyError as exc:
            raise PipelineNotFound(f"Unknown thread: {thread_id}") from exc

    async def aclose(self) -> None:
        self.close_calls += 1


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
        self,
        *,
        runner: FakeRunner | None = None,
        telegram: FakeTelegram | None = None,
        settings: Settings | None = None,
    ) -> tuple[TestClient, FakeRunner, FakeTelegram]:
        self.runner = runner or FakeRunner()
        self.telegram = telegram or FakeTelegram()
        app = create_app(
            runner=self.runner,  # type: ignore[arg-type]
            telegram=self.telegram,  # type: ignore[arg-type]
            settings=settings or TEST_SETTINGS,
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

    def test_readiness_reports_provider_configuration(self) -> None:
        client, _, _ = self._client()
        response = client.get("/health/ready")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ready")

    def test_missing_tavily_configuration_is_not_ready(self) -> None:
        client, runner, _ = self._client(settings=Settings())
        readiness = client.get("/health/ready")
        started = client.post("/research", json={"topic": "telemetry trends"})

        self.assertEqual(readiness.status_code, 503)
        self.assertEqual(started.status_code, 503)
        self.assertEqual(runner.start_calls, [])

    def test_api_key_protects_research_and_status(self) -> None:
        settings = Settings(tavily_api_key="tavily-key", api_key="api-secret")
        client, _, _ = self._client(settings=settings)
        unauthorized = client.post(
            "/research",
            json={"topic": "telemetry trends", "thread_id": "thread-a"},
        )
        authorized = client.post(
            "/research",
            json={"topic": "telemetry trends", "thread_id": "thread-a"},
            headers={"X-API-Key": "api-secret"},
        )
        status_without_key = client.get("/research/thread-a")
        status_with_key = client.get(
            "/research/thread-a", headers={"X-API-Key": "api-secret"}
        )

        self.assertEqual(unauthorized.status_code, 401)
        self.assertEqual(authorized.status_code, 202)
        self.assertEqual(status_without_key.status_code, 401)
        self.assertEqual(status_with_key.status_code, 200)

    def test_production_requires_security_configuration(self) -> None:
        with self.assertRaisesRegex(ValueError, "LOOPGATE_API_KEY"):
            create_app(
                runner=FakeRunner(),  # type: ignore[arg-type]
                telegram=FakeTelegram(),  # type: ignore[arg-type]
                settings=Settings(environment="production"),
            )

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

    def test_telegram_chat_authorization(self) -> None:
        settings = Settings(
            tavily_api_key="tavily-key",
            telegram_webhook_secret="test-secret",
            telegram_chat_id="allowed-chat",
        )
        client, runner, _ = self._client(settings=settings)
        payload = {
            "callback_query": {
                "id": "cq1",
                "data": "approve:thread-a",
                "message": {"chat": {"id": "wrong-chat"}},
            }
        }
        forbidden = client.post(
            "/webhook/telegram", json=payload, headers=SECRET_HEADERS
        )
        payload["callback_query"]["message"]["chat"]["id"] = "allowed-chat"
        allowed = client.post(
            "/webhook/telegram", json=payload, headers=SECRET_HEADERS
        )

        self.assertEqual(forbidden.status_code, 403)
        self.assertEqual(allowed.status_code, 200)
        self.assertEqual(runner.resume_calls, [("thread-a", "approve")])

    def test_production_rejects_non_telegram_webhook_payloads(self) -> None:
        settings = Settings(
            environment="production",
            api_key="api-secret",
            tavily_api_key="tavily-key",
            telegram_webhook_secret="test-secret",
        )
        client, runner, _ = self._client(settings=settings)
        response = client.post(
            "/webhook/telegram",
            json={"thread_id": "thread-a", "action": "approve"},
            headers=SECRET_HEADERS,
        )
        self.assertEqual(response.status_code, 400)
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

    def test_transient_resume_failure_is_retryable(self) -> None:
        client, _, telegram = self._client(
            runner=FakeRunner(resume_error=RuntimeError("temporary failure"))
        )
        response = client.post(
            "/webhook/telegram",
            json={"callback_query": {"id": "cq1", "data": "approve:thread-a"}},
            headers=SECRET_HEADERS,
        )
        self.assertEqual(response.status_code, 503)
        self.assertIn("retry later", response.json()["detail"])
        self.assertEqual(len(telegram.answers), 1)
        self.assertIn("Please try again", telegram.answers[0][1])
        self.assertNotIn("no longer awaiting review", telegram.answers[0][1])
        self.assertEqual(telegram.messages, [])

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
        client.post(
            "/research",
            json={"topic": "telemetry trends", "thread_id": "thread-a"},
        )
        response = client.get("/research/thread-a")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "awaiting_approval")
        self.assertEqual(
            response.json()["provider_telemetry"]["tavily"]["request_count"], 1
        )

    def test_default_lifespan_runner_handles_start_and_status(self) -> None:
        default_runner = FakeRunner()
        telegram = FakeTelegram()
        with patch("src.api.main.PipelineRunner", return_value=default_runner) as factory:
            app = create_app(
                telegram=telegram,  # type: ignore[arg-type]
                settings=TEST_SETTINGS,
            )
            with TestClient(app) as client:
                started = client.post(
                    "/research",
                    json={"topic": "telemetry trends", "thread_id": "thread-a"},
                )
                self.assertEqual(started.status_code, 202)
                response = client.get("/research/thread-a")
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["topic"], "telemetry trends")

        factory.assert_called_once_with()
        self.assertEqual(default_runner.start_calls, [("telemetry trends", "thread-a")])
        self.assertEqual(default_runner.close_calls, 1)

    def test_duplicate_thread_id_returns_conflict(self) -> None:
        client, runner, telegram = self._client()
        payload = {"topic": "telemetry trends", "thread_id": "thread-a"}
        first = client.post("/research", json=payload)
        second = client.post("/research", json=payload)

        self.assertEqual(first.status_code, 202)
        self.assertEqual(second.status_code, 409)
        self.assertEqual(len(runner.start_calls), 1)
        self.assertEqual(len(telegram.digests), 1)

    def test_reserved_submission_is_visible_and_conflicts(self) -> None:
        client, runner, _ = self._client()
        client.app.state.submissions["accepted"] = {
            "thread_id": "accepted",
            "status": "running",
            "approval_status": "pending",
            "next": ["planner"],
            "topic": "accepted topic",
            "source_count": 0,
            "research_step": 0,
            "coverage": {},
            "provider_telemetry": {},
            "error": None,
            "digest": "",
            "messages": [],
        }

        status = client.get("/research/accepted")
        duplicate = client.post(
            "/research", json={"topic": "accepted topic", "thread_id": "accepted"}
        )

        self.assertEqual(status.status_code, 200)
        self.assertEqual(status.json()["status"], "running")
        self.assertEqual(status.json()["provider_telemetry"], {})
        self.assertEqual(duplicate.status_code, 409)
        self.assertEqual(runner.start_calls, [])

    def test_pre_checkpoint_background_failure_remains_visible(self) -> None:
        client, _, _ = self._client(
            runner=FakeRunner(start_exception=RuntimeError("startup failed"))
        )
        started = client.post(
            "/research", json={"topic": "telemetry trends", "thread_id": "thread-a"}
        )
        status = client.get("/research/thread-a")

        self.assertEqual(started.status_code, 202)
        self.assertEqual(status.status_code, 200)
        self.assertEqual(status.json()["status"], "failed")
        self.assertIn("before a checkpoint", status.json()["error"])

    def test_failed_run_does_not_send_approval_prompt(self) -> None:
        client, _, telegram = self._client(
            runner=FakeRunner(start_error="Research search failed.", start_digest="")
        )
        response = client.post(
            "/research",
            json={"topic": "telemetry trends", "thread_id": "thread-a"},
        )
        self.assertEqual(response.status_code, 202)
        self.assertEqual(telegram.digests, [])

    def test_empty_digest_does_not_send_approval_prompt(self) -> None:
        client, _, telegram = self._client(runner=FakeRunner(start_digest=""))
        response = client.post(
            "/research",
            json={"topic": "telemetry trends", "thread_id": "thread-a"},
        )
        self.assertEqual(response.status_code, 202)
        self.assertEqual(telegram.digests, [])

    def test_status_endpoint_missing_thread(self) -> None:
        client, _, _ = self._client()
        response = client.get("/research/missing")
        self.assertEqual(response.status_code, 404)

    def test_whitespace_only_topic_is_rejected(self) -> None:
        client, runner, _ = self._client()
        response = client.post("/research", json={"topic": "   "})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(runner.start_calls, [])

    def test_topic_is_trimmed_before_dispatch(self) -> None:
        client, runner, _ = self._client()
        response = client.post(
            "/research",
            json={"topic": "  telemetry trends  ", "thread_id": "thread-a"},
        )
        self.assertEqual(response.status_code, 202)
        self.assertEqual(runner.start_calls, [("telemetry trends", "thread-a")])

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
