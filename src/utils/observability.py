"""Optional, failure-isolated Langfuse tracing for graph and provider execution."""

from __future__ import annotations

import logging
import sys
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache, wraps
from importlib import import_module
from typing import Any

from src.config import get_settings

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class _SafeObservation:
    observation: Any = None

    def update(self, **kwargs: Any) -> None:
        if self.observation is None:
            return
        try:
            self.observation.update(**kwargs)
        except Exception:
            logger.debug("Langfuse observation update failed", exc_info=True)


@dataclass(slots=True)
class Observability:
    """Small no-op-compatible wrapper around the optional Langfuse SDK."""

    client: Any = None

    @contextmanager
    def observation(
        self,
        *,
        name: str,
        as_type: str = "span",
        input: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        model: str | None = None,
    ) -> Iterator[_SafeObservation]:
        """Create one observation, or yield a no-op when tracing is disabled."""
        if self.client is None:
            yield _SafeObservation()
            return
        kwargs: dict[str, Any] = {"name": name, "as_type": as_type}
        if input is not None:
            kwargs["input"] = input
        if metadata is not None:
            kwargs["metadata"] = metadata
        if model is not None:
            kwargs["model"] = model
        try:
            manager = self.client.start_as_current_observation(**kwargs)
            observation = manager.__enter__()
        except Exception:
            logger.warning("Langfuse observation failed; continuing untraced", exc_info=True)
            yield _SafeObservation()
            return
        try:
            yield _SafeObservation(observation)
        except BaseException:
            try:
                manager.__exit__(*sys.exc_info())
            except Exception:
                logger.debug("Langfuse observation close failed", exc_info=True)
            raise
        else:
            try:
                manager.__exit__(None, None, None)
            except Exception:
                logger.debug("Langfuse observation close failed", exc_info=True)

    def flush(self) -> None:
        """Flush queued traces during CLI/API shutdown without failing cleanup."""
        if self.client is None:
            return
        try:
            self.client.flush()
        except Exception:
            logger.warning("Langfuse flush failed during shutdown", exc_info=True)


@lru_cache(maxsize=1)
def get_observability() -> Observability:
    """Build the optional client lazily from centralized settings."""
    settings = get_settings()
    if not settings.langfuse_public_key or not settings.langfuse_secret_key:
        return Observability()
    try:
        module = import_module("langfuse")
        client = module.Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            base_url=settings.langfuse_host,
        )
    except ImportError:
        logger.warning("Langfuse is configured but the 'observability' extra is not installed")
        return Observability()
    except Exception:
        logger.exception("Langfuse initialization failed; continuing untraced")
        return Observability()
    return Observability(client=client)


def _node_output(result: dict[str, Any]) -> dict[str, Any]:
    coverage = result.get("coverage_report") or {}
    metrics = result.get("extracted_metrics") or {}
    return {
        "research_step": result.get("research_step"),
        "planned_queries": len(result.get("research_plan") or []),
        "source_count": len(result.get("raw_data") or []),
        "coverage_status": coverage.get("status"),
        "planning_mode": coverage.get("planning_mode"),
        "approval_status": result.get("approval_status"),
        "model_provider": metrics.get("model_provider"),
        "fallback_reason": metrics.get("fallback_reason"),
        "error": result.get("error"),
    }


def traced_node(
    name: str,
) -> Callable[
    [Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]],
    Callable[[dict[str, Any]], Awaitable[dict[str, Any]]],
]:
    """Trace a graph node using only sanitized execution metadata."""

    def decorator(
        function: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]],
    ) -> Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]:
        @wraps(function)
        async def wrapper(state: dict[str, Any]) -> dict[str, Any]:
            with get_observability().observation(
                name=f"loopgate.node.{name}",
                input={"research_step": state.get("research_step", 0)},
            ) as observation:
                result = await function(state)
                observation.update(output=_node_output(result))
                return result

        return wrapper

    return decorator
