from __future__ import annotations

import json
import tempfile
import unittest
from datetime import date
from pathlib import Path

from src.generate import (
    MAX_EXPLAINER_BULLETS,
    MAX_PULSE_WORDS,
    build_explainer,
    build_pulse,
    generate_artifacts,
    run_generation,
    validate_explainer,
    validate_pulse,
)

INSIGHTS = {
    "review_window": {"start": "2025-09-01", "end": "2025-10-31", "count": 128},
    "themes": [
        {
            "label": "Exit-load clarity",
            "description": "Customers are surprised by deductions on redemption.",
            "review_count": 42,
            "share": 0.33,
            "avg_rating": 2.1,
        },
        {
            "label": "Redemption timeline",
            "description": "Customers want clarity on when money will arrive.",
            "review_count": 27,
            "share": 0.21,
            "avg_rating": 2.8,
        },
        {
            "label": "Support response",
            "description": "Customers want consistent explanations from support.",
            "review_count": 19,
            "share": 0.15,
            "avg_rating": 3.1,
        },
    ],
    "top_themes": ["Exit-load clarity", "Redemption timeline", "Support response"],
    "quotes": [
        {
            "theme": "Exit-load clarity",
            "text": "I redeemed after ten months and was surprised by the exit load deduction.",
            "date": "2025-10-12",
            "rating": 1,
        },
        {
            "theme": "Redemption timeline",
            "text": "The money arrived later than I expected and I could not find a clear timeline.",
            "date": "2025-10-08",
            "rating": 2,
        },
        {
            "theme": "Support response",
            "text": "Support explained the charge differently each time I asked about it.",
            "date": "2025-09-29",
            "rating": 2,
        },
    ],
    "fee_issue": {
        "name": "Exit load misunderstanding",
        "confusion_summary": (
            "Investors expect no deduction after a few months, but the scheme "
            "applies a 1% exit load within 12 months."
        ),
        "mention_count": 42,
    },
}

RETRIEVAL = {
    "status": "ok",
    "sufficient": True,
    "official_sources": [
        {
            "title": "Official exit load page",
            "source_url": "https://official.example/exit-load",
        },
        {
            "title": "Official fee schedule",
            "source_url": "https://official.example/fees",
        },
    ],
    "chunks": [
        {
            "official": True,
            "source_url": "https://official.example/exit-load",
            "text": (
                "Exit load is a fee charged when units are redeemed before the "
                "holding period ends. For this scheme, an exit load of 1.00% "
                "applies within 12 months. No exit load applies after 12 months."
            ),
        },
        {
            "official": True,
            "source_url": "https://official.example/fees",
            "text": (
                "The exit load is deducted from redemption proceeds. The fee "
                "schedule is disclosed in the scheme information document."
            ),
        },
    ],
}


def _without_fee_issue() -> dict:
    payload = json.loads(json.dumps(INSIGHTS))
    payload["fee_issue"] = None
    return payload


class PulseGenerationTest(unittest.TestCase):
    def test_pulse_has_required_sections_and_limits(self) -> None:
        pulse = build_pulse(INSIGHTS)
        self.assertEqual(validate_pulse(pulse, INSIGHTS), [])
        self.assertLessEqual(len(pulse.split()), MAX_PULSE_WORDS + 20)
        for heading in ("Top themes", "Supporting quotes", "Key observation", "Action ideas"):
            self.assertIn(f"## {heading}", pulse)
        self.assertIn("## Action ideas\n1. ", pulse)
        self.assertIn("\n3. Assign", pulse)
        self.assertEqual(len(INSIGHTS["quotes"]), 3)
        for quote in INSIGHTS["quotes"]:
            self.assertIn(quote["text"], pulse)

    def test_pulse_validator_rejects_wrong_action_count(self) -> None:
        pulse = build_pulse(INSIGHTS).replace("3. Assign", "Assign")
        issues = validate_pulse(pulse, INSIGHTS)
        self.assertTrue(any("exactly 3 action ideas" in issue for issue in issues))

    def test_oversized_pulse_is_blocked(self) -> None:
        pulse = build_pulse(INSIGHTS) + " ".join(["extra"] * MAX_PULSE_WORDS)
        issues = validate_pulse(pulse, INSIGHTS)
        self.assertTrue(any("limit is 250" in issue for issue in issues))

    def test_no_fee_issue_generates_pulse_only(self) -> None:
        result = generate_artifacts(_without_fee_issue(), RETRIEVAL)
        self.assertEqual(result.status, "pulse_only")
        self.assertTrue(result.pulse)
        self.assertFalse(result.explainer)
        self.assertTrue(any("no fee issue" in warning for warning in result.warnings))


class ExplainerGenerationTest(unittest.TestCase):
    def test_explainer_is_grounded_and_formatted(self) -> None:
        explainer = build_explainer(
            INSIGHTS,
            RETRIEVAL,
            today=date(2026, 1, 2),
        )
        self.assertEqual(validate_explainer(explainer, INSIGHTS, RETRIEVAL), [])
        self.assertIn("Exit load misunderstanding", explainer)
        self.assertIn("Last checked: 2026-01-02", explainer)
        self.assertEqual(explainer.count("](https://"), 2)
        bullets = [line for line in explainer.splitlines() if line.startswith("- ")]
        self.assertLessEqual(len(bullets), MAX_EXPLAINER_BULLETS)
        self.assertIn("https://official.example/exit-load", explainer)
        self.assertIn("https://official.example/fees", explainer)

    def test_insufficient_official_sources_blocks_explainer(self) -> None:
        retrieval = json.loads(json.dumps(RETRIEVAL))
        retrieval["official_sources"] = retrieval["official_sources"][:1]
        retrieval["sufficient"] = False
        retrieval["status"] = "insufficient_official_sources"
        result = generate_artifacts(INSIGHTS, retrieval)
        self.assertEqual(result.status, "pulse_only")
        self.assertTrue(result.pulse)
        self.assertFalse(result.explainer)
        self.assertTrue(any("explainer blocked" in warning for warning in result.warnings))

    def test_build_explainer_requires_two_sources(self) -> None:
        retrieval = json.loads(json.dumps(RETRIEVAL))
        retrieval["official_sources"] = retrieval["official_sources"][:1]
        with self.assertRaises(ValueError):
            build_explainer(INSIGHTS, retrieval)


class RunGenerationTest(unittest.TestCase):
    def test_writes_artifacts_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            insights_path = root / "insights.json"
            retrieval_path = root / "retrieval.json"
            pulse_path = root / "weekly_pulse.md"
            explainer_path = root / "fee_explainer.md"
            manifest_path = root / "generation.json"
            insights_path.write_text(json.dumps(INSIGHTS), encoding="utf-8")
            retrieval_path.write_text(json.dumps(RETRIEVAL), encoding="utf-8")

            code, summary = run_generation(
                insights_path=insights_path,
                retrieval_path=retrieval_path,
                pulse_path=pulse_path,
                explainer_path=explainer_path,
                manifest_path=manifest_path,
            )

            self.assertEqual(code, 0, summary)
            self.assertEqual(summary["status"], "ok")
            self.assertTrue(pulse_path.exists())
            self.assertTrue(explainer_path.exists())
            self.assertTrue(manifest_path.exists())
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "ok")
            self.assertEqual(len(manifest["explainer"]["source_links"]), 2)

    def test_dry_run_does_not_write(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            insights_path = root / "insights.json"
            retrieval_path = root / "retrieval.json"
            insights_path.write_text(json.dumps(INSIGHTS), encoding="utf-8")
            retrieval_path.write_text(json.dumps(RETRIEVAL), encoding="utf-8")

            code, summary = run_generation(
                insights_path=insights_path,
                retrieval_path=retrieval_path,
                pulse_path=root / "weekly_pulse.md",
                explainer_path=root / "fee_explainer.md",
                manifest_path=root / "generation.json",
                dry_run=True,
            )

            self.assertEqual(code, 0, summary)
            self.assertFalse((root / "weekly_pulse.md").exists())
            self.assertFalse((root / "generation.json").exists())

    def test_missing_insights_returns_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            code, summary = run_generation(
                insights_path=root / "missing.json",
                retrieval_path=root / "retrieval.json",
                pulse_path=root / "weekly_pulse.md",
                explainer_path=root / "fee_explainer.md",
                manifest_path=root / "generation.json",
            )
            self.assertEqual(code, 2)
            self.assertIn("error", summary)


if __name__ == "__main__":
    unittest.main()
