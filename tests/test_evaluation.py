"""Deterministic research-quality evaluation regression tests."""

from __future__ import annotations

import unittest

from src.evaluation import EVALUATION_CASES, run_evaluation, score_digest


class EvaluationTests(unittest.IsolatedAsyncioTestCase):
    async def test_labeled_offline_evaluation_passes_all_cases(self) -> None:
        report = await run_evaluation()

        self.assertTrue(report["all_passed"])
        self.assertEqual(report["case_count"], 4)
        self.assertEqual(report["mode"], "offline_labeled_fixtures")
        self.assertEqual(report["summary"]["overall"], 1.0)
        self.assertEqual(
            {case["mode"] for case in report["cases"]},
            {"valid", "invalid", "error", "unconfigured"},
        )

    async def test_every_fixture_scores_all_quality_dimensions(self) -> None:
        report = await run_evaluation()

        for case in report["cases"]:
            with self.subTest(case=case["name"]):
                self.assertTrue(case["passed"])
                self.assertEqual(case["scores"]["citation_accuracy"], 1.0)
                self.assertEqual(case["scores"]["coverage"], 1.0)
                self.assertEqual(case["scores"]["factual_consistency"], 1.0)
                self.assertEqual(case["scores"]["fallback_quality"], 1.0)

    def test_scoring_rejects_unknown_citations_and_unsupported_claims(self) -> None:
        case = EVALUATION_CASES[0]
        manifest = "\n\n### Sources\n" + "\n".join(
            f"[{index}] {source['title']}\n    {source['url']}"
            for index, source in enumerate(case.sources, start=1)
        )
        scores = score_digest(
            digest=case.model_digest().replace("[1]", "[99]") + manifest,
            raw_data=[dict(source) for source in case.sources],
            coverage_report={"continue_research": False},
            extracted_metrics={"llm_synthesis": True, "fallback_reason": None},
            claims=((1, "unsupported 500% claim"),),
            expects_fallback=False,
            fallback_reason=None,
        )

        self.assertEqual(scores["citation_accuracy"], 0.5)
        self.assertEqual(scores["factual_consistency"], 0.0)
        self.assertLess(scores["overall"], 1.0)


if __name__ == "__main__":
    unittest.main()
