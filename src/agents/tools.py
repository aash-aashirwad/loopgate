"""LLM tool definitions for loopgate."""

from langchain_core.tools import tool


@tool
async def normalize_text(text: str) -> str:
    """Normalize user text before synthesis."""

    return " ".join(text.split())
