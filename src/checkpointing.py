"""Checkpoint storage selection for loopgate.

Zero-config default is the in-process ``MemorySaver``. Set
``LOOPGATE_CHECKPOINT_DB`` to a SQLite file path (requires the
``sqlite-checkpointer`` extra) and every ``PipelineRunner`` — CLI and API —
persists state so paused runs survive process restarts.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver

from src.config import Settings, get_settings

logger = logging.getLogger(__name__)


def build_checkpointer(settings: Settings | None = None) -> BaseCheckpointSaver:
    """Return the checkpointer configured for the current runtime."""
    settings = settings or get_settings()
    db_path = os.path.expanduser(settings.checkpoint_db or "")
    if not db_path:
        return MemorySaver()

    try:
        import aiosqlite
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
    except ImportError as exc:
        raise RuntimeError(
            "LOOPGATE_CHECKPOINT_DB is set but the SQLite checkpointer is not "
            'installed. Add it with: pip install -e ".[sqlite-checkpointer]"'
        ) from exc

    if db_path != ":memory:":
        # aiosqlite creates the file but not missing parent directories.
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)

    logger.info("Using durable SQLite checkpoints at %s", db_path)
    try:
        return AsyncSqliteSaver(aiosqlite.connect(db_path))
    except RuntimeError as exc:
        raise RuntimeError(
            "LOOPGATE_CHECKPOINT_DB is configured, but AsyncSqliteSaver can only be "
            "created inside a running event loop. Construct PipelineRunner from "
            "async code (e.g. the FastAPI lifespan or inside asyncio.run())."
        ) from exc
