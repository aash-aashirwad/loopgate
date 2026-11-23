"""Checkpointer selection tests, including restart-safe SQLite behavior."""

from __future__ import annotations

import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from langgraph.checkpoint.memory import MemorySaver

from src.checkpointing import build_checkpointer
from src.config import Settings, get_settings
from src.pipeline import PipelineRunner

try:
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    HAS_SQLITE_EXTRA = True
except ImportError:  # pragma: no cover - depends on optional extra
    HAS_SQLITE_EXTRA = False


class _FakeTavilyClient:
    def __init__(self, api_key: str | None = None) -> None:
        pass

    def search(self, **_: object) -> dict[str, object]:
        return {
            "results": [
                {
                    "title": "Durable state",
                    "url": "https://example.test/durable",
                    "content": "Checkpointed graphs persist across restarts.",
                }
            ]
        }


class _FakeChatOpenAI:
    def __init__(self, **_: object) -> None:
        pass

    async def ainvoke(self, _prompt: str):
        return SimpleNamespace(
            content=(
                "# Digest\n\n### Technical Telemetry\nPersisted [1].\n\n"
                "### Core Narrative\nState survives [1].\n\n"
                "### Extracted Key Metrics\n- Sources: 1 [1]."
            )
        )


_FAKE_NODE_SETTINGS = SimpleNamespace(
    tavily_api_key="tavily-key",
    openai_api_key="openai-key",
    openai_model="gpt-4o-mini",
)


class CheckpointerFactoryTests(unittest.TestCase):
    _CACHE_MARKER = object()

    def setUp(self) -> None:
        get_settings.cache_clear()

    def tearDown(self) -> None:
        get_settings.cache_clear()

    def test_memory_is_default_when_env_unset(self) -> None:
        with patch.dict(os.environ, {"LOOPGATE_CHECKPOINT_DB": ""}):
            try:
                checkpointer = build_checkpointer()
            finally:
                get_settings.cache_clear()
        self.assertIsInstance(checkpointer, MemorySaver)

    def test_sync_construction_with_db_env_gives_guidance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "checks.sqlite")
            with patch.dict(os.environ, {"LOOPGATE_CHECKPOINT_DB": db_path}):
                try:
                    get_settings.cache_clear()
                    with self.assertRaises(RuntimeError) as ctx:
                        build_checkpointer()
                finally:
                    get_settings.cache_clear()
        self.assertIn("running event loop", str(ctx.exception))

    @unittest.skipUnless(HAS_SQLITE_EXTRA, "sqlite-checkpointer extra not installed")
    def test_env_var_selects_durable_sqlite_saver(self) -> None:
        return asyncio.run(self._selects_sqlite())

    @staticmethod
    async def _selects_sqlite() -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "checks.sqlite")
            with patch.dict(os.environ, {"LOOPGATE_CHECKPOINT_DB": db_path}):
                try:
                    get_settings.cache_clear()
                    checkpointer = build_checkpointer()
                finally:
                    get_settings.cache_clear()
            assert isinstance(checkpointer, AsyncSqliteSaver)
            await checkpointer.conn.close()


@unittest.skipUnless(HAS_SQLITE_EXTRA, "sqlite-checkpointer extra not installed")
class SqliteRestartSafetyTests(unittest.IsolatedAsyncioTestCase):
    """A paused thread must resume on a *fresh* runner over the same file."""

    async def test_missing_parent_directory_is_created(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            nested_path = str(Path(tmp) / "does" / "not" / "exist" / "yet.sqlite")
            saver = build_checkpointer(Settings(checkpoint_db=nested_path))
            self.assertIsInstance(saver, AsyncSqliteSaver)
            # aiosqlite opens the database lazily; awaiting the connection on
            # its own thread is the saver's own _ensure_connected idiom. Force
            # the open so SQLite materializes the file before teardown.
            await saver.conn
            await saver.conn.execute("SELECT 1")
            await saver.conn.close()
            self.assertTrue(Path(nested_path).exists())

    async def test_paused_thread_survives_new_runner(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = Settings(checkpoint_db=str(Path(tmp) / "checks.sqlite"))

            with patch(
                "src.graph.nodes.get_settings", return_value=_FAKE_NODE_SETTINGS
            ), patch(
                "src.graph.nodes.TavilyClient", _FakeTavilyClient
            ), patch(
                "src.graph.nodes.ChatOpenAI", _FakeChatOpenAI
            ):
                first = PipelineRunner(checkpointer=build_checkpointer(settings))
                paused = await first.start("durable state", thread_id="dur-1")
                self.assertTrue(paused.is_pending)
                self.assertEqual(paused.approval_status, "pending")

            # Simulate a process restart: brand-new checkpointer + runner from
            # the same on-disk file.
            second = PipelineRunner(checkpointer=build_checkpointer(settings))
            resumed_status = await second.status("dur-1")
            self.assertTrue(resumed_status.is_pending)
            self.assertEqual(
                resumed_status.values["provider_telemetry"]["openai"]["request_count"],
                2,
            )
            self.assertEqual(
                resumed_status.values["provider_telemetry"]["tavily"]["request_count"],
                2,
            )

            completed = await second.resume("dur-1", "approve")
            self.assertFalse(completed.is_pending)
            self.assertEqual(completed.approval_status, "approved")

            for saver in (first.checkpointer, second.checkpointer):
                await saver.conn.close()  # aiosqlite connections


if __name__ == "__main__":
    unittest.main()
