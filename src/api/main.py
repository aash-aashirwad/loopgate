"""FastAPI gateway for starting runs and resuming them from Telegram."""

from __future__ import annotations

import asyncio
import logging
import secrets
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Literal
from uuid import uuid4

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field, field_validator

from src.config import Settings, get_settings
from src.pipeline import (
    PipelineConflict,
    PipelineNotFound,
    PipelineNotAwaitingApproval,
    PipelineRunner,
    PipelineStatus,
)
from src.utils.telegram import TelegramClient

logger = logging.getLogger(__name__)

_APPROVE_ALIASES = {"approve", "approved"}
_REJECT_ALIASES = {"reject", "rejected"}


class ResearchRequest(BaseModel):
    topic: str = Field(min_length=3, max_length=500)
    thread_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=48,
        pattern=r"^[A-Za-z0-9_-]+$",
    )

    @field_validator("topic")
    @classmethod
    def normalize_topic(cls, value: str) -> str:
        normalized = value.strip()
        if len(normalized) < 3:
            raise ValueError("topic must contain at least 3 non-whitespace characters")
        return normalized


@dataclass(slots=True)
class WebhookAction:
    action: Literal["approve", "reject"]
    thread_id: str
    callback_query_id: str | None = None


def parse_webhook_update(update: dict[str, Any]) -> WebhookAction | None:
    """Extract an approval action from a Telegram update or a dev payload."""
    callback_query = update.get("callback_query")
    if isinstance(callback_query, dict):
        raw_data = str(callback_query.get("data") or "")
        action, separator, thread_id = raw_data.partition(":")
        if not separator or not thread_id:
            return None
        normalized = _normalize_action(action)
        if normalized is None:
            return None
        callback_id = callback_query.get("id")
        return WebhookAction(
            action=normalized,
            thread_id=thread_id,
            callback_query_id=str(callback_id) if callback_id else None,
        )

    # Convenience payload for local testing / non-Telegram callers.
    thread_id = update.get("thread_id")
    normalized = _normalize_action(update.get("action"))
    if not thread_id or normalized is None:
        return None
    return WebhookAction(action=normalized, thread_id=str(thread_id))


def _normalize_action(value: Any) -> Literal["approve", "reject"] | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip().lower()
    if normalized in _APPROVE_ALIASES:
        return "approve"
    if normalized in _REJECT_ALIASES:
        return "reject"
    return None


def _is_valid_secret(request: Request, settings: Settings) -> bool:
    expected = settings.telegram_webhook_secret
    if not expected:
        return True
    supplied = request.headers.get("x-telegram-bot-api-secret-token", "")
    return secrets.compare_digest(supplied, expected)


def _is_valid_api_key(request: Request, settings: Settings) -> bool:
    if not settings.api_key:
        return True
    supplied = request.headers.get("x-api-key", "")
    return secrets.compare_digest(supplied, settings.api_key)


def _is_authorized_telegram_chat(update: dict[str, Any], settings: Settings) -> bool:
    expected = settings.telegram_chat_id
    if not expected:
        return True
    callback = update.get("callback_query")
    message = callback.get("message") if isinstance(callback, dict) else None
    chat = message.get("chat") if isinstance(message, dict) else None
    supplied = str(chat.get("id") or "") if isinstance(chat, dict) else ""
    return bool(supplied) and secrets.compare_digest(supplied, expected)


def _validate_security_settings(settings: Settings) -> None:
    if not settings.is_production:
        return
    missing = [
        name
        for name, value in (
            ("LOOPGATE_API_KEY", settings.api_key),
            ("TELEGRAM_WEBHOOK_SECRET", settings.telegram_webhook_secret),
        )
        if not value
    ]
    if missing:
        raise ValueError(
            "Production security configuration is incomplete: set "
            + ", ".join(missing)
        )


def create_app(
    *,
    runner: PipelineRunner | None = None,
    telegram: TelegramClient | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    """Application factory so tests can inject fake collaborators."""
    settings = settings or get_settings()
    _validate_security_settings(settings)
    telegram = telegram or TelegramClient.from_settings(settings)

    if not settings.telegram_webhook_secret:
        logger.warning(
            "TELEGRAM_WEBHOOK_SECRET is not set; the webhook accepts unsigned calls."
        )

    async def _run_research(thread_id: str, topic: str) -> None:
        try:
            status = await app.state.runner.start(topic, thread_id=thread_id)
        except PipelineConflict:
            app.state.submissions.pop(thread_id, None)
            logger.warning("Research thread already exists: %s", thread_id)
            return
        except Exception:
            submission = app.state.submissions.get(thread_id)
            if submission is not None:
                submission.update(
                    status="failed",
                    next=[],
                    error="Research failed before a checkpoint was created.",
                )
            logger.exception("Research run failed for thread %s", thread_id)
            return

        app.state.submissions.pop(thread_id, None)
        if status.values.get("error") or not status.is_pending:
            logger.warning(
                "Thread %s stopped before the review gate: %s",
                thread_id,
                status.values.get("error"),
            )
            return
        if not status.digest:
            logger.warning("Thread %s has no digest to review", thread_id)
            return

        delivered = await telegram.send_digest(
            thread_id=thread_id,
            topic=str(status.values.get("topic") or topic),
            digest=status.digest,
        )
        if not delivered:
            logger.warning("Digest for thread %s was not delivered to Telegram", thread_id)

    async def _apply_decision(action: WebhookAction) -> dict[str, Any]:
        try:
            status = await app.state.runner.resume(action.thread_id, action.action)
        except PipelineNotFound:
            return {
                "ok": True,
                "handled": False,
                "error": "unknown_thread",
                "thread_id": action.thread_id,
            }
        except PipelineNotAwaitingApproval:
            return {
                "ok": True,
                "handled": False,
                "error": "not_awaiting_approval",
                "thread_id": action.thread_id,
            }
        except Exception:
            logger.exception("Failed to resume thread %s", action.thread_id)
            return {
                "ok": False,
                "handled": False,
                "error": "resume_failed",
                "thread_id": action.thread_id,
            }

        return {
            "ok": True,
            "handled": True,
            "thread_id": action.thread_id,
            "action": action.action,
            "status": status.to_dict(include_digest=False, include_messages=False),
        }

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        app.state.submission_lock = asyncio.Lock()
        # Built here, inside a running loop, so LOOPGATE_CHECKPOINT_DB can select
        # the durable AsyncSqliteSaver (which requires an event loop at init).
        built_here = app.state.runner is None
        if built_here:
            app.state.runner = PipelineRunner()
        logger.info(
            "loopgate API ready (telegram=%s, webhook_secret=%s, checkpoints=%s)",
            "enabled" if telegram.enabled else "disabled",
            "set" if settings.telegram_webhook_secret else "unset",
            settings.checkpoint_db or "in-memory",
        )
        yield
        if built_here:
            await app.state.runner.aclose()

    app = FastAPI(
        title="loopgate API Gateway",
        description=(
            "Stateful research pipeline with a LangGraph interrupt gate and "
            "Telegram webhook approvals."
        ),
        version="0.2.0",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.runner = runner
    app.state.telegram = telegram
    app.state.submissions = {}

    @app.get("/")
    async def root() -> dict[str, Any]:
        return {
            "service": "loopgate",
            "endpoints": [
                "/health",
                "/health/ready",
                "/research",
                "/research/{thread_id}",
                "/webhook/telegram",
            ],
        }

    @app.get("/health")
    async def health_check() -> dict[str, Any]:
        return {
            "status": "operational",
            "service": "loopgate-backend",
            "telegram_enabled": telegram.enabled,
        }

    @app.get("/health/ready")
    async def readiness_check(response: Response) -> dict[str, Any]:
        ready = bool(settings.tavily_api_key)
        response.status_code = 200 if ready else 503
        return {
            "status": "ready" if ready else "unavailable",
            "service": "loopgate-backend",
            "tavily_configured": ready,
            "telegram_enabled": telegram.enabled,
        }

    @app.post("/research", status_code=202)
    async def start_research(
        payload: ResearchRequest, background_tasks: BackgroundTasks, request: Request
    ) -> dict[str, Any]:
        if not _is_valid_api_key(request, settings):
            raise HTTPException(status_code=401, detail="Invalid API key")

        if not settings.tavily_api_key:
            raise HTTPException(
                status_code=503, detail="TAVILY_API_KEY is not configured"
            )

        thread_id = payload.thread_id or uuid4().hex
        async with app.state.submission_lock:
            if thread_id in app.state.submissions:
                raise HTTPException(
                    status_code=409, detail=f"Thread already exists: {thread_id}"
                )
            try:
                await app.state.runner.status(thread_id)
            except PipelineNotFound:
                pass
            else:
                raise HTTPException(
                    status_code=409, detail=f"Thread already exists: {thread_id}"
                )

            app.state.submissions[thread_id] = {
                "thread_id": thread_id,
                "status": "running",
                "approval_status": "pending",
                "next": ["planner"],
                "topic": payload.topic,
                "source_count": 0,
                "research_step": 0,
                "coverage": {},
                "provider_telemetry": {},
                "error": None,
                "digest": "",
                "messages": [],
            }
            background_tasks.add_task(_run_research, thread_id, payload.topic)

        return {
            "thread_id": thread_id,
            "status": "started",
            "status_url": f"/research/{thread_id}",
        }

    @app.get("/research/{thread_id}")
    async def get_research(
        thread_id: str,
        request: Request,
        include_digest: bool = Query(default=True),
        include_messages: bool = Query(default=True),
    ) -> dict[str, Any]:
        if not _is_valid_api_key(request, settings):
            raise HTTPException(status_code=401, detail="Invalid API key")

        try:
            status = await app.state.runner.status(thread_id)
        except PipelineNotFound as exc:
            submission = app.state.submissions.get(thread_id)
            if submission is None:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            payload = dict(submission)
            if not include_digest:
                payload.pop("digest", None)
            if not include_messages:
                payload.pop("messages", None)
            return payload
        return status.to_dict(
            include_digest=include_digest,
            include_messages=include_messages,
        )

    @app.post("/webhook/telegram")
    async def handle_telegram_callback(request: Request) -> dict[str, Any]:
        if not _is_valid_secret(request, settings):
            raise HTTPException(status_code=401, detail="Invalid webhook secret")

        try:
            update = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON payload") from exc
        if not isinstance(update, dict):
            raise HTTPException(status_code=400, detail="Update must be a JSON object")

        action = parse_webhook_update(update)
        callback_query = update.get("callback_query")
        is_telegram = isinstance(callback_query, dict)
        callback_id = (
            str(callback_query.get("id"))
            if is_telegram and callback_query.get("id")
            else None
        )

        if settings.is_production and not is_telegram:
            raise HTTPException(
                status_code=400, detail="Only Telegram callback updates are allowed"
            )
        if is_telegram and not _is_authorized_telegram_chat(update, settings):
            raise HTTPException(status_code=403, detail="Unauthorized Telegram chat")

        if action is None:
            if callback_id:
                await telegram.answer_callback_query(
                    callback_id, text="Unrecognized approval action."
                )
            return {"ok": True, "handled": False, "error": "unrecognized_action"}

        result = await _apply_decision(action)

        if not result.get("ok"):
            if callback_id:
                await telegram.answer_callback_query(
                    callback_id,
                    text="Temporary failure while applying the decision. Please try again.",
                )
            raise HTTPException(
                status_code=503, detail="Failed to resume the research run; retry later."
            )

        if callback_id:
            decision = "Approved" if action.action == "approve" else "Rejected"
            note = decision if result.get("handled") else "Thread is no longer awaiting review."
            await telegram.answer_callback_query(callback_id, text=note)

        if result.get("handled"):
            decision = "✅ approved" if action.action == "approve" else "⛔ rejected"
            await telegram.send_message(
                f"loopgate thread {action.thread_id} was {decision} by an operator."
            )

        return result

    return app


app = create_app()
