from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from src.config import load_config
from src.webapp import (
    DemoConflictError,
    build_status,
    create_server,
    run_stage,
    seed_demo,
)

ROOT = Path(__file__).resolve().parent.parent


class DemoSeedTest(unittest.TestCase):
    def test_seed_demo_builds_grounded_retrieval(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(root=tmp)
            summary = seed_demo(config)

            self.assertEqual(summary["status"], "ok")
            status = build_status(config)
            self.assertTrue(status["app"]["demo"])
            self.assertEqual(status["insights"]["fee_issue"]["name"], "Exit load misunderstanding")
            self.assertEqual(status["counts"]["documents"], 5)
            self.assertEqual(status["counts"]["chunks"], 5)
            self.assertEqual(status["counts"]["vectors"], 5)
            self.assertTrue(status["retrieval"]["sufficient"])
            self.assertEqual(status["retrieval"]["status"], "ok")
            self.assertGreaterEqual(status["counts"]["official_sources"], 2)
            self.assertTrue((Path(tmp) / "outputs" / "retrieval_context.json").exists())
            self.assertTrue((Path(tmp) / "outputs" / "weekly_pulse.md").exists())
            self.assertTrue((Path(tmp) / "outputs" / "fee_explainer.md").exists())
            self.assertTrue((Path(tmp) / "outputs" / "generation_manifest.json").exists())
            self.assertEqual(status["generation"]["manifest"]["status"], "ok")
            self.assertIn("Weekly Product Pulse", status["generation"]["pulse_markdown"])
            self.assertIn("Fee Explainer", status["generation"]["explainer_markdown"])
            generate_stage = next(
                stage for stage in status["stages"] if stage["id"] == "generate"
            )
            self.assertTrue(generate_stage["done"])
            self.assertTrue(generate_stage["implemented"])
            self.assertTrue((Path(tmp) / "outputs" / "demo_manifest.json").exists())

    def test_seed_demo_is_repeatable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(root=tmp)
            seed_demo(config)
            summary = seed_demo(config)
            self.assertEqual(summary["status"], "ok")

    def test_seed_demo_refuses_real_insights(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(root=tmp)
            config.ensure_directories()
            insights = config.paths.outputs / "insights.json"
            insights.write_text(
                json.dumps({"fee_issue": {"name": "Real issue"}}),
                encoding="utf-8",
            )

            with self.assertRaises(DemoConflictError):
                seed_demo(config)
            self.assertEqual(
                json.loads(insights.read_text(encoding="utf-8"))["fee_issue"]["name"],
                "Real issue",
            )

    def test_force_allows_replacing_real_insights(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(root=tmp)
            config.ensure_directories()
            (config.paths.outputs / "insights.json").write_text(
                json.dumps({"fee_issue": {"name": "Real issue"}}),
                encoding="utf-8",
            )
            summary = seed_demo(config, force=True)
            self.assertEqual(summary["status"], "ok")

    def test_retrieve_stage_runs_from_demo_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(root=tmp)
            seed_demo(config)
            code, summary = run_stage(config, "retrieve")
            self.assertEqual(code, 0, summary)
            self.assertTrue(summary["sufficient"])

    def test_generate_stage_writes_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(root=tmp)
            seed_demo(config)
            code, summary = run_stage(config, "generate")
            self.assertEqual(code, 0, summary)
            self.assertEqual(summary["status"], "ok")
            status = build_status(config)
            self.assertTrue(status["generation"]["pulse_markdown"])
            self.assertTrue(status["generation"]["explainer_markdown"])


class WebAppHttpTest(unittest.TestCase):
    def test_demo_status_and_run_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(root=tmp)
            server = create_server(
                config,
                host="127.0.0.1",
                port=0,
                static_dir=ROOT / "web",
            )
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_address[1]}"
            try:
                with urllib.request.urlopen(f"{base}/", timeout=5) as response:
                    html = response.read().decode("utf-8")
                self.assertIn("Review-to-Action", html)

                with urllib.request.urlopen(f"{base}/static/app.js", timeout=5) as response:
                    script = response.read().decode("utf-8")
                    content_type = response.headers.get("Content-Type", "")
                self.assertIn("loadDemo", script)
                self.assertIn("javascript", content_type)

                with urllib.request.urlopen(f"{base}/api/status", timeout=5) as response:
                    status = json.loads(response.read().decode("utf-8"))
                self.assertFalse(status["app"]["demo"])
                self.assertEqual(status["counts"]["vectors"], 0)

                request = urllib.request.Request(
                    f"{base}/api/demo",
                    data=b"{}",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(request, timeout=30) as response:
                    demo = json.loads(response.read().decode("utf-8"))
                self.assertTrue(demo["ok"])
                self.assertEqual(demo["summary"]["status"], "ok")
                self.assertTrue(demo["status"]["retrieval"]["sufficient"])
                self.assertEqual(
                    demo["status"]["generation"]["manifest"]["status"],
                    "ok",
                )

                request = urllib.request.Request(
                    f"{base}/api/run",
                    data=json.dumps({"stage": "generate"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(request, timeout=30) as response:
                    rerun = json.loads(response.read().decode("utf-8"))
                self.assertTrue(rerun["ok"])
                self.assertEqual(rerun["summary"]["status"], "ok")
                self.assertTrue(rerun["status"]["generation"]["pulse_markdown"])
                self.assertTrue(rerun["status"]["approval"]["available"])

                request = urllib.request.Request(
                    f"{base}/api/approve",
                    data=json.dumps({"decision": "APPROVED"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(request, timeout=30) as response:
                    approved = json.loads(response.read().decode("utf-8"))
                self.assertTrue(approved["ok"])
                self.assertEqual(approved["summary"]["decision"]["decision"], "APPROVED")
                self.assertEqual(len(approved["summary"]["actions"]), 2)
                approve_stage = next(
                    stage
                    for stage in approved["status"]["stages"]
                    if stage["id"] == "approve"
                )
                self.assertTrue(approve_stage["done"])
                self.assertTrue(approve_stage["implemented"])
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

    def test_unknown_stage_returns_bad_request(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(root=tmp)
            server = create_server(
                config,
                host="127.0.0.1",
                port=0,
                static_dir=ROOT / "web",
            )
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_address[1]}"
            try:
                request = urllib.request.Request(
                    f"{base}/api/run",
                    data=json.dumps({"stage": "nope"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as caught:
                    urllib.request.urlopen(request, timeout=5)
                self.assertEqual(caught.exception.code, 400)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
