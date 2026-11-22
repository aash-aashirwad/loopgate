"""LangGraph nodes for the loopgate research pipeline."""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any

from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI
from tavily import TavilyClient

from src.config import get_settings
from src.graph.state import GraphState

logger = logging.getLogger(__name__)

# Keep prompts bounded so a single huge page cannot blow the context window.
_MAX_SOURCE_CHARS = 4_000


def _message(text: str) -> dict[str, list[AIMessage]]:
    return {"messages": [AIMessage(content=text)]}


async def research_node(state: GraphState) -> dict[str, Any]:
    """Search the web for the requested topic and store the raw results."""
    topic = (state.get("topic") or "").strip()
    if not topic:
        return {
            "error": "No research topic was provided.",
            "approval_status": "pending",
            **_message("Research node aborted: no topic supplied."),
        }

    settings = get_settings()
    if not settings.tavily_api_key:
        return {
            "error": "TAVILY_API_KEY is not configured.",
            "approval_status": "pending",
            **_message("Research node aborted: TAVILY_API_KEY is not configured."),
        }

    client = TavilyClient(api_key=settings.tavily_api_key)

    def _search() -> dict[str, Any]:
        return client.search(
            query=f"latest news metrics trends updates on {topic}",
            search_depth="advanced",
            max_results=5,
        )

    try:
        # Tavily's client is synchronous; keep the event loop responsive.
        search_result = await asyncio.to_thread(_search)
        raw_results = search_result.get("results", []) or []
        return {
            "raw_data": raw_results,
            "approval_status": "pending",
            "error": None,
            **_message(
                f"Research node collected {len(raw_results)} sources for '{topic}'."
            ),
        }
    except Exception:  # pragma: no cover - depends on external service
        logger.exception("Research search failed")
        return {
            "error": "Research search failed. Check server logs for details.",
            "approval_status": "pending",
            **_message("Research node failed during the provider search."),
        }


def _format_sources(raw_data: list[dict[str, Any]]) -> str:
    sections: list[str] = []
    for index, item in enumerate(raw_data, start=1):
        content = str(item.get("content") or "")[:_MAX_SOURCE_CHARS]
        sections.append(
            f"\n[{index}] Source: {item.get('title') or 'Untitled'}"
            f"\nURL: {item.get('url') or 'n/a'}"
            f"\nContent: {content}\n---"
        )
    return "".join(sections)


def _compile_from_sources(topic: str, raw_data: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a digest directly from retrieved snippets, with no language model.

    Strictly source-backed: every cited statement is a verbatim first sentence
    from the stored snippet, so nothing is synthesized or hallucinated.
    """
    sources: list[tuple[int, str, str, str]] = []
    for index, item in enumerate(raw_data, start=1):
        title = str(item.get("title") or f"Untitled source {index}")
        url = str(item.get("url") or "n/a")
        content = re.sub(r"\s+", " ", str(item.get("content") or "")).strip()
        sources.append((index, title, url, content[:600]))

    telemetry_lines = "\n".join(
        f"- **[{idx}] {title}** — {url}\n  {content}"
        for idx, title, url, content in sources
    )
    narrative = " ".join(
        f"[{idx}] \"{content.split('. ')[0]}\""
        for idx, _title, _url, content in sources[:4]
        if content
    )
    metrics = "\n".join(
        [
            f"- Retrieved sources: {len(raw_data)}",
            f"- Topic: {topic}",
            "- Synthesis mode: no-LLM fallback (no language model was invoked)",
        ]
    )

    digest = (
        f"# Digest (no-LLM fallback) — {topic}\n\n"
        "> Compiled directly from the retrieved sources because "
        "OPENAI_API_KEY is not configured; no model-generated text below.\n\n"
        "### Technical Telemetry\n"
        f"{telemetry_lines}\n\n"
        "### Core Narrative\n"
        f"{narrative or 'No source sentences available.'}\n\n"
        "### Extracted Key Metrics\n"
        f"{metrics}"
    )
    return {
        "compiled_digest": digest,
        "extracted_metrics": {"source_count": len(raw_data), "llm_synthesis": False},
        "error": None,
        **_message("Digest compiler used the no-LLM fallback (source-quoting only)."),
    }


async def digest_compiler_node(state: GraphState) -> dict[str, Any]:
    """Synthesize scraped sources into a Markdown digest for human review."""
    raw_data = state.get("raw_data") or []
    topic = state.get("topic") or "General Research"

    if state.get("error"):
        return _message("Digest compiler skipped because research failed.")

    if not raw_data:
        return {
            "compiled_digest": "",
            "error": "No research data available to compile.",
            **_message("Digest compiler skipped: no research data available."),
        }

    settings = get_settings()
    if not settings.openai_api_key:
        return _compile_from_sources(topic, raw_data)

    prompt = f"""You are an advanced intelligence synthesis engine for the project 'loopgate'.
Your task is to compile a precise weekly research digest on the topic: '{topic}'.

Using the telemetry sources below, extract key quantitative metrics, isolate major
technical updates, and format the output as clean, professional Markdown suitable
for an executive email briefing.

CRITICAL INSTRUCTIONS:
- Base all claims strictly on the source text.
- Do not invent numbers, dates, or indicators.
- Use exactly these headers: ### Technical Telemetry, ### Core Narrative,
  ### Extracted Key Metrics.
- Cite sources inline as [1], [2], ... matching the source numbers below.

Raw Data Telemetry:
{_format_sources(raw_data)}
"""

    try:
        llm = ChatOpenAI(
            model=settings.openai_model,
            temperature=0.2,
            api_key=settings.openai_api_key,
        )
        response = await llm.ainvoke(prompt)
        content = response.content
        if not isinstance(content, str):
            content = str(content)

        return {
            "compiled_digest": content,
            "extracted_metrics": {"source_count": len(raw_data)},
            "error": None,
            **_message("Digest compiler synthesized the research into Markdown."),
        }
    except Exception:  # pragma: no cover - depends on external service
        logger.exception("Digest compilation failed")
        return {
            "error": "Digest compilation failed. Check server logs for details.",
            **_message("Digest compiler failed during model synthesis."),
        }


def route_after_compilation(state: GraphState) -> str:
    """Allow only successfully compiled research to reach human review."""
    if state.get("error"):
        return "failed"
    return "review"


async def review_gate_node(state: GraphState) -> dict[str, Any]:
    """Run after the interrupt; records which human decision was applied."""
    status = state.get("approval_status", "pending")
    if status not in ("approved", "rejected"):
        status = "pending"

    labels = {
        "approved": "Human operator approved the digest.",
        "rejected": "Human operator rejected the digest.",
        "pending": "Review gate resumed without an approval decision.",
    }
    return {
        "approval_status": status,
        **_message(labels[status]),
    }


async def finalize_node(state: GraphState) -> dict[str, Any]:
    """Terminal node that records the outcome of the human review."""
    if state.get("approval_status") == "approved":
        text = "Digest approved. loopgate run completed successfully."
    else:
        text = "Digest rejected. loopgate run closed without publishing."
    return _message(text)


def route_after_review(state: GraphState) -> str:
    """Send decided runs to finalize; anything else exits the graph."""
    if state.get("approval_status") in ("approved", "rejected"):
        return "finalize"
    return "end"
