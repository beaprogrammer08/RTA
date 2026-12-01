from __future__ import annotations

import shutil
import unittest

import src.vercel_app as vercel_app


class VercelDemoTest(unittest.TestCase):
    def setUp(self) -> None:
        vercel_app._CONFIG = None

    def tearDown(self) -> None:
        config = vercel_app._CONFIG
        if config is not None:
            shutil.rmtree(config.paths.root, ignore_errors=True)
        vercel_app._CONFIG = None

    def test_status_returns_hosted_generated_demo(self) -> None:
        status = vercel_app.status_payload()
        self.assertTrue(status["app"]["hosted"])
        self.assertTrue(status["app"]["vercel"])
        self.assertEqual(status["generation"]["manifest"]["status"], "ok")
        self.assertTrue(status["approval"]["available"])
        self.assertIn("Demo official", status["generation"]["explainer_markdown"])

    def test_run_generate_and_approve(self) -> None:
        code, payload = vercel_app.run_payload("generate")
        self.assertEqual(code, 0, payload)
        self.assertEqual(payload["status"]["generation"]["manifest"]["status"], "ok")

        code, approved = vercel_app.approve_payload("APPROVED")
        self.assertEqual(code, 0, approved)
        self.assertEqual(len(approved["summary"]["actions"]), 2)
        self.assertEqual(
            approved["status"]["approval"]["last_decision"]["decision"],
            "APPROVED",
        )

    def test_hosted_stage_restrictions(self) -> None:
        code, payload = vercel_app.run_payload("scrape")
        self.assertEqual(code, 2)
        self.assertIn("Hosted demo supports", payload["error"])


if __name__ == "__main__":
    unittest.main()
