from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_cli(*args: str, env: dict[str, str] | None = None) -> "subprocess.CompletedProcess[str]":
    merged = os.environ.copy()
    for key in ("LLM_TEMPERATURE", "LLM_SEED", "LLM_MODEL", "EMBEDDING_MODEL"):
        merged.pop(key, None)
    if env:
        merged.update(env)
    return subprocess.run(
        [sys.executable, "-m", "src.main", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env=merged,
    )


class CliTest(unittest.TestCase):
    def test_help(self) -> None:
        result = run_cli("--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("usage:", result.stdout.lower())
        self.assertIn("--dry-run", result.stdout)
        self.assertIn("--store", result.stdout)
        self.assertIn("--vector-backend", result.stdout)

    def test_version(self) -> None:
        result = run_cli("--version")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("review-to-action 0.1.0", result.stdout)

    def test_dry_run_prints_config_and_stages(self) -> None:
        result = run_cli("--dry-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertTrue(payload["dry_run"])
        self.assertIn("paths", payload)
        self.assertIn("planned_stages", payload)
        self.assertGreaterEqual(len(payload["planned_stages"]), 7)

    def test_dry_run_creates_directories(self) -> None:
        result = run_cli("--dry-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        for relative in ("data", "data/raw", "prompts", "outputs", "logs"):
            self.assertTrue((ROOT / relative).is_dir(), relative)

    def test_out_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "custom_outputs"
            result = run_cli("--dry-run", "--out", str(target))
            self.assertEqual(result.returncode, 0, result.stderr)
            payload = json.loads(result.stdout)
            self.assertEqual(payload["paths"]["outputs"], str(target.resolve()))
            self.assertTrue(target.is_dir())


if __name__ == "__main__":
    unittest.main()
