"""Repeatable offline research-quality evaluation using labeled graph fixtures."""

from __future__ import annotations

import asyncio
import json
import os
import re
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from src.config import get_settings
from src.pipeline import PipelineRunner

_CITATION_PATTERN = re.compile(r"\[(\d+)\]")
_REQUIRED_SECTIONS = (
    "### Technical Telemetry",
    "### Core Narrative",
    "### Extracted Key Metrics",
    "### Sources",
)


@dataclass(frozen=True, slots=True)
class EvaluationCase:
    """One labeled research case with claims tied to source IDs."""

    name: str
    topic: str
    sources: tuple[dict[str, str], ...]
    claims: tuple[tuple[int, str], ...]
    mode: str = "valid"

    @property
    def expects_fallback(self) -> bool:
        return self.mode != "valid"

    @property
    def fallback_reason(self) -> str | None:
        return {
            "valid": None,
            "invalid": "invalid_model_output",
            "error": "openai_error",
            "unconfigured": "openai_not_configured",
        }[self.mode]

    def model_digest(self) -> str:
        claims = " ".join(f"{claim} [{source_id}]" for source_id, claim in self.claims)
        return (
            f"### Technical Telemetry\n{claims}\n\n"
            f"### Core Narrative\nThe digest preserves labeled evidence: {claims}\n\n"
            f"### Extracted Key Metrics\n- Labeled claims: {len(self.claims)}"
        )


def _sources(topic: str, first: str, second: str) -> tuple[dict[str, str], ...]:
    slug = topic.lower().replace(" ", "-")
    return (
        {
            "title": f"{topic} measurements",
            "url": f"https://research.test/{slug}",
            "content": f"The primary study reports {first}.",
        },
        {
            "title": f"{topic} operations",
            "url": f"https://engineering.test/{slug}",
            "content": f"The operational review reports {second}.",
        },
        {
            "title": f"{topic} corroboration",
            "url": f"https://research.test/{slug}/corroboration",
            "content": f"Independent analysis corroborates {first} and {second}.",
        },
    )


EVALUATION_CASES = (
    EvaluationCase(
        name="valid_model_synthesis",
        topic="kernel telemetry improvements",
        sources=_sources("kernel telemetry", "12% higher throughput", "30 seconds of latency"),
        claims=((1, "12% higher throughput"), (2, "30 seconds of latency")),
    ),
    EvaluationCase(
        name="invalid_citation_fallback",
        topic="checkpointed agent pipelines",
        sources=_sources("checkpointed agents", "99.9% successful resumes", "five search steps"),
        claims=((1, "99.9% successful resumes"), (2, "five search steps")),
        mode="invalid",
    ),
    EvaluationCase(
        name="provider_error_fallback",
        topic="local source ranking",
        sources=_sources("local ranking", "20% better precision", "ten retrieved candidates"),
        claims=((1, "20% better precision"), (2, "ten retrieved candidates")),
        mode="error",
    ),
    EvaluationCase(
        name="unconfigured_model_fallback",
        topic="human review workflows",
        sources=_sources("human review", "two approval decisions", "zero silent truncations"),
        claims=((1, "two approval decisions"), (2, "zero silent truncations")),
        mode="unconfigured",
    ),
)


def score_digest(
    *,
    digest: str,
    raw_data: list[dict[str, Any]],
    coverage_report: dict[str, Any],
    extracted_metrics: dict[str, Any],
    claims: tuple[tuple[int, str], ...],
    expects_fallback: bool,
    fallback_reason: str | None,
) -> dict[str, float]:
    """Score deterministic citation, coverage, claim-support, and fallback checks."""
    body, separator, manifest = digest.partition("### Sources")
    citations = [int(value) for value in _CITATION_PATTERN.findall(body)]
    valid_citations = sum(1 <= citation <= len(raw_data) for citation in citations)
    citation_score = valid_citations / len(citations) if citations else 0.0
    manifest_valid = bool(separator) and all(
        f"[{index}]" in manifest and str(source.get("url")) in manifest
        for index, source in enumerate(raw_data, start=1)
    )
    if not manifest_valid:
        citation_score = 0.0

    domains = {
        str(source.get("url", "")).split("/")[2]
        for source in raw_data
        if str(source.get("url", "")).startswith(("http://", "https://"))
    }
    coverage_score = (
        min(len(raw_data) / 3, 1.0) + min(len(domains) / 2, 1.0)
    ) / 2
    if coverage_report.get("continue_research"):
        coverage_score = 0.0

    supported_claims = 0
    for source_id, claim in claims:
        if not 1 <= source_id <= len(raw_data):
            continue
        source_text = str(raw_data[source_id - 1].get("content", ""))
        if claim in source_text and claim in body and f"[{source_id}]" in body:
            supported_claims += 1
    factual_score = supported_claims / len(claims) if claims else 0.0

    if expects_fallback:
        fallback_checks = (
            extracted_metrics.get("llm_synthesis") is False,
            extracted_metrics.get("fallback_reason") == fallback_reason,
            "# Digest (no-LLM fallback)" in digest,
            all(section in digest for section in _REQUIRED_SECTIONS),
            bool(raw_data)
            and str(raw_data[0].get("content", ""))[:100] in digest,
        )
    else:
        fallback_checks = (
            extracted_metrics.get("llm_synthesis") is True,
            extracted_metrics.get("fallback_reason") is None,
            "# Digest (no-LLM fallback)" not in digest,
            all(section in digest for section in _REQUIRED_SECTIONS),
        )
    fallback_score = sum(fallback_checks) / len(fallback_checks)
    scores = {
        "citation_accuracy": round(citation_score, 4),
        "coverage": round(coverage_score, 4),
        "factual_consistency": round(factual_score, 4),
        "fallback_quality": round(fallback_score, 4),
    }
    scores["overall"] = round(sum(scores.values()) / len(scores), 4)
    return scores


class _EvaluationTavilyClient:
    sources: tuple[dict[str, str], ...] = ()

    def __init__(self, api_key: str | None = None) -> None:
        pass

    def search(self, **_: object) -> dict[str, Any]:
        return {"results": [dict(source) for source in type(self).sources]}


class _EvaluationChatOpenAI:
    mode = "valid"
    digest = ""

    def __init__(self, **_: object) -> None:
        pass

    async def ainvoke(self, prompt: str) -> SimpleNamespace:
        if "research planning agent" in prompt:
            return SimpleNamespace(content=json.dumps({"queries": ["labeled evidence"]}))
        if type(self).mode == "error":
            raise RuntimeError("intentional evaluation provider failure")
        if type(self).mode == "invalid":
            return SimpleNamespace(content="### Technical Telemetry\nInvalid [99]")
        return SimpleNamespace(content=type(self).digest)


async def _run_case(case: EvaluationCase) -> dict[str, Any]:
    _EvaluationTavilyClient.sources = case.sources
    _EvaluationChatOpenAI.mode = case.mode
    _EvaluationChatOpenAI.digest = case.model_digest()
    settings = SimpleNamespace(
        tavily_api_key="evaluation-tavily",
        openai_api_key=None if case.mode == "unconfigured" else "evaluation-openai",
        openai_model="evaluation-model",
        ollama_base_url=None,
        ollama_model=None,
        max_research_steps=2,
        local_ranking_enabled=False,
    )
    runner = PipelineRunner()
    try:
        with patch("src.graph.nodes.get_settings", return_value=settings), patch(
            "src.graph.nodes.TavilyClient", _EvaluationTavilyClient
        ), patch("src.graph.nodes.ChatOpenAI", _EvaluationChatOpenAI):
            status = await runner.start(case.topic, thread_id=f"evaluation-{case.name}")
    finally:
        await runner.aclose()

    scores = score_digest(
        digest=status.digest,
        raw_data=status.values["raw_data"],
        coverage_report=status.values["coverage_report"],
        extracted_metrics=status.values["extracted_metrics"],
        claims=case.claims,
        expects_fallback=case.expects_fallback,
        fallback_reason=case.fallback_reason,
    )
    passed = status.is_pending and all(
        score == 1.0 for name, score in scores.items() if name != "overall"
    )
    return {
        "name": case.name,
        "topic": case.topic,
        "mode": case.mode,
        "scores": scores,
        "passed": passed,
        "provider_telemetry": status.values["provider_telemetry"],
    }


async def run_evaluation() -> dict[str, Any]:
    """Run all labeled cases offline and return a JSON-serializable report."""
    with patch.dict(os.environ, {"LOOPGATE_CHECKPOINT_DB": ""}):
        get_settings.cache_clear()
        try:
            results = [await _run_case(case) for case in EVALUATION_CASES]
        finally:
            get_settings.cache_clear()
    metric_names = ("citation_accuracy", "coverage", "factual_consistency", "fallback_quality", "overall")
    summary = {
        name: round(sum(case["scores"][name] for case in results) / len(results), 4)
        for name in metric_names
    }
    return {
        "evaluation_version": 1,
        "mode": "offline_labeled_fixtures",
        "case_count": len(results),
        "all_passed": all(case["passed"] for case in results),
        "summary": summary,
        "cases": results,
    }


def main() -> int:
    """Print the deterministic faculty/report-friendly JSON evaluation."""
    report = asyncio.run(run_evaluation())
    print(json.dumps(report, indent=2))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
