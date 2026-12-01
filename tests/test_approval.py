from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.approval import build_approval_payloads
from src.config import load_config
from src.webapp import seed_demo
from src.workflow import approval_state, submit_approval


def _demo_config(tmp: str):
    config = load_config(root=tmp)
    seed_demo(config)
    return config


def _artifacts(config):
    outputs = config.paths.outputs
    insights = json.loads((outputs / "insights.json").read_text(encoding="utf-8"))
    pulse = (outputs / "weekly_pulse.md").read_text(encoding="utf-8")
    explainer = (outputs / "fee_explainer.md").read_text(encoding="utf-8")
    generation = json.loads(
        (outputs / "generation_manifest.json").read_text(encoding="utf-8")
    )
    return insights, pulse, explainer, generation


class ApprovalPayloadTest(unittest.TestCase):
    def test_builds_doc_and_email_payloads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = _demo_config(tmp)
            insights, pulse, explainer, generation = _artifacts(config)
            payloads = build_approval_payloads(
                insights, pulse, explainer, generation
            )

            self.assertEqual(payloads.doc["identified_fee_issue"], "Exit load misunderstanding")
            self.assertEqual(len(payloads.doc["source_links"]), 2)
            self.assertTrue(payloads.doc["weekly_pulse"].startswith("# Weekly Product Pulse"))
            self.assertTrue(payloads.doc["explanation_bullets"])
            self.assertTrue(payloads.email["draft_only"])
            self.assertIn("Weekly Product Pulse + Customer Clarification", payloads.email["subject"])
            self.assertIn("Fee Explainer", payloads.email["body"])
            self.assertTrue(payloads.payload_hash.startswith("sha256:"))

    def test_requires_exactly_two_source_links(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = _demo_config(tmp)
            insights, pulse, explainer, generation = _artifacts(config)
            generation["explainer"]["source_links"] = generation["explainer"][
                "source_links"
            ][:1]
            with self.assertRaises(ValueError):
                build_approval_payloads(insights, pulse, explainer, generation)


class ApprovalDecisionTest(unittest.TestCase):
    def test_reject_writes_audit_and_zero_actions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = _demo_config(tmp)
            state = approval_state(config)
            self.assertTrue(state["available"])

            code, summary = submit_approval(config, "REJECTED")

            self.assertEqual(code, 0, summary)
            self.assertEqual(summary["decision"]["decision"], "REJECTED")
            self.assertEqual(summary["actions"], [])
            audit = config.paths.logs / "approval_audit.jsonl"
            self.assertTrue(audit.exists())
            entry = json.loads(audit.read_text(encoding="utf-8").strip())
            self.assertEqual(entry["decision"], "REJECTED")
            self.assertEqual(entry["actions"], [])
            self.assertFalse(list(config.paths.outputs.glob("mcp_doc_entry_*.md")))

    def test_approve_runs_two_actions_and_drafts_email(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = _demo_config(tmp)
            code, summary = submit_approval(config, "APPROVED")

            self.assertEqual(code, 0, summary)
            self.assertEqual(summary["decision"]["decision"], "APPROVED")
            self.assertEqual(len(summary["actions"]), 2)
            self.assertTrue(all(action["ok"] for action in summary["actions"]))
            doc_entries = list(config.paths.outputs.glob("mcp_doc_entry_*.md"))
            drafts = list(config.paths.outputs.glob("mcp_email_draft_*.md"))
            self.assertEqual(len(doc_entries), 1)
            self.assertEqual(len(drafts), 1)
            draft = drafts[0].read_text(encoding="utf-8")
            self.assertIn("DRAFT ONLY", draft)
            self.assertIn("no send path", draft)

            state = approval_state(config)
            self.assertEqual(state["last_decision"]["decision"], "APPROVED")
            self.assertFalse(state["stale"])

    def test_invalid_decision_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = _demo_config(tmp)
            code, summary = submit_approval(config, "MAYBE")
            self.assertEqual(code, 2)
            self.assertIn("APPROVED or REJECTED", summary["error"])

    def test_approval_requires_generation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(root=tmp)
            config.ensure_directories()
            state = approval_state(config)
            self.assertFalse(state["available"])
            code, summary = submit_approval(config, "APPROVED")
            self.assertEqual(code, 2)
            self.assertIn("error", summary)


if __name__ == "__main__":
    unittest.main()
