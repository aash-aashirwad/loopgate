"""Checkpointed pipeline runner used by the CLI and the API gateway."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver

from src.checkpointing import build_checkpointer
from src.config import get_settings
from src.graph.graph import FAILURE_NODE, REVIEW_NODE, build_graph
from src.graph.state import GraphState
from src.utils.observability import get_observability

logger = logging.getLogger(__name__)

_APPROVE_ALIASES = {"approve", "approved"}
_REJECT_ALIASES = {"reject", "rejected"}


class PipelineError(Exception):
    """Base exception for pipeline lifecycle errors."""


class PipelineNotFound(PipelineError):
    """Raised when a thread has no checkpointed state."""


class PipelineConflict(PipelineError):
    """Raised when a new run attempts to reuse an existing thread."""


class PipelineNotAwaitingApproval(PipelineError):
    """Raised when a resume is attempted on a run that is not paused."""


def _message_text(message: Any) -> str:
    if isinstance(message, str):
        return message
    if isinstance(message, dict):
        content = message.get("content")
        return content if isinstance(content, str) else str(content)
    content = getattr(message, "content", None)
    return content if isinstance(content, str) else str(content)


@dataclass(slots=True)
class PipelineStatus:
    """Immutable snapshot of a pipeline thread."""

    thread_id: str
    values: dict[str, Any] = field(default_factory=dict)
    next: tuple[str, ...] = ()

    @property
    def is_pending(self) -> bool:
        """True while the graph is paused at the human review gate."""
        return "review_gate" in self.next

    @property
    def approval_status(self) -> str:
        return str(self.values.get("approval_status") or "pending")

    @property
    def digest(self) -> str:
        return str(self.values.get("compiled_digest") or "")

    def to_dict(
        self, *, include_digest: bool = True, include_messages: bool = True
    ) -> dict[str, Any]:
        if self.values.get("error"):
            state = "failed"
        elif self.is_pending:
            state = "awaiting_approval"
        elif self.next:
            state = "running"
        else:
            state = "completed"

        payload: dict[str, Any] = {
            "thread_id": self.thread_id,
            "status": state,
            "approval_status": self.approval_status,
            "next": list(self.next),
            "topic": self.values.get("topic"),
            "source_count": len(self.values.get("raw_data") or []),
            "research_step": self.values.get("research_step", 0),
            "coverage": self.values.get("coverage_report") or {},
            "provider_telemetry": self.values.get("provider_telemetry") or {},
            "error": self.values.get("error"),
        }
        if include_digest:
            payload["digest"] = self.digest
        if include_messages:
            payload["messages"] = [
                _message_text(item) for item in (self.values.get("messages") or [])[-5:]
            ]
        return payload


class PipelineRunner:
    """Owns the compiled graph and serializes operations per thread."""

    def __init__(
        self,
        *,
        checkpointer: BaseCheckpointSaver | None = None,
        graph: Any | None = None,
    ) -> None:
        self.checkpointer = checkpointer or build_checkpointer()
        self.graph = graph or build_graph(self.checkpointer)
        self._locks: dict[str, asyncio.Lock] = {}

    @staticmethod
    def _config(thread_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": thread_id}}

    def _lock(self, thread_id: str) -> asyncio.Lock:
        return self._locks.setdefault(thread_id, asyncio.Lock())

    async def aclose(self) -> None:
        """Release the checkpointer's connection, if it owns one.

        aiosqlite runs a non-daemon helper thread, so forgetting to close the
        durable checkpointer keeps the process alive at exit.
        """
        conn = getattr(self.checkpointer, "conn", None)
        if conn is not None:
            try:
                await conn.close()
                logger.debug("Checkpointer connection closed")
            except Exception:
                logger.debug("Checkpointer close skipped", exc_info=True)
        await asyncio.to_thread(get_observability().flush)

    async def _drain(self, input_state: GraphState | None, thread_id: str) -> None:
        async for _ in self.graph.astream(
            input_state,
            config=self._config(thread_id),
            stream_mode="values",
        ):
            pass

    async def start(
        self, topic: str, *, thread_id: str | None = None
    ) -> PipelineStatus:
        """Execute until review or terminal failure under the configured deadline."""
        topic = topic.strip()
        if not topic:
            raise ValueError("topic must not be empty")

        thread_id = thread_id or uuid4().hex
        initial: GraphState = {
            "topic": topic,
            "messages": [HumanMessage(content=f"Research request: {topic}")],
            "research_plan": [],
            "research_step": 0,
            "coverage_report": {},
            "raw_data": [],
            "extracted_metrics": {},
            "provider_telemetry": {},
            "compiled_digest": "",
            "approval_status": "pending",
            "error": None,
        }

        with get_observability().observation(
            name="loopgate.research",
            input={"topic": topic},
            metadata={"thread_id": thread_id},
        ) as observation:
            async with self._lock(thread_id):
                snapshot = await self.graph.aget_state(self._config(thread_id))
                if snapshot.values:
                    raise PipelineConflict(f"Thread already exists: {thread_id}")
                try:
                    async with asyncio.timeout(get_settings().run_deadline_seconds):
                        await self._drain(initial, thread_id)
                except TimeoutError:
                    logger.error("Research run exceeded the overall deadline: %s", thread_id)
                    await self.graph.aupdate_state(
                        self._config(thread_id),
                        {
                            "compiled_digest": "",
                            "approval_status": "pending",
                            "error": "Research run exceeded the overall deadline.",
                        },
                        as_node=FAILURE_NODE,
                    )

            status = await self.status(thread_id)
            observation.update(
                output={
                    "status": status.to_dict(
                        include_digest=False, include_messages=False
                    )["status"],
                    "source_count": len(status.values.get("raw_data") or []),
                    "error": status.values.get("error"),
                }
            )
            return status

    async def resume(self, thread_id: str, action: str) -> PipelineStatus:
        """Apply a human decision and continue the graph to completion."""
        normalized = action.strip().lower()
        if normalized in _APPROVE_ALIASES:
            decision = "approved"
        elif normalized in _REJECT_ALIASES:
            decision = "rejected"
        else:
            raise ValueError("action must be 'approve' or 'reject'")

        with get_observability().observation(
            name="loopgate.review",
            input={"thread_id": thread_id, "decision": decision},
            metadata={"thread_id": thread_id},
        ) as observation:
            async with self._lock(thread_id):
                snapshot = await self.graph.aget_state(self._config(thread_id))
                if not snapshot.values:
                    raise PipelineNotFound(f"Unknown thread: {thread_id}")
                if snapshot.values.get("error") or tuple(snapshot.next) != (REVIEW_NODE,):
                    raise PipelineNotAwaitingApproval(
                        f"Thread {thread_id} is not waiting for approval."
                    )

                await self.graph.aupdate_state(
                    self._config(thread_id), {"approval_status": decision}
                )
                await self._drain(None, thread_id)

            status = await self.status(thread_id)
            observation.update(
                output={
                    "status": status.to_dict(
                        include_digest=False, include_messages=False
                    )["status"],
                    "approval_status": status.approval_status,
                }
            )
            return status

    async def status(self, thread_id: str) -> PipelineStatus:
        """Return the current checkpoint snapshot for ``thread_id``."""
        snapshot = await self.graph.aget_state(self._config(thread_id))
        if not snapshot.values:
            raise PipelineNotFound(f"Unknown thread: {thread_id}")
        return PipelineStatus(
            thread_id=thread_id,
            values=dict(snapshot.values),
            next=tuple(snapshot.next),
        )
