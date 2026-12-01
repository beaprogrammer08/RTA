from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from src.load_documents import load_documents, write_documents_jsonl
from src.load_documents import main as load_main


class LoadDocumentsTest(unittest.TestCase):
    def write_manifest(self, directory: Path, records: list[dict[str, object]]) -> Path:
        manifest = Path(directory) / "manifest.json"
        manifest.write_text(
            json.dumps(
                {
                    "generated_at": "2026-01-01T00:00:00+00:00",
                    "requested": len(records),
                    "succeeded": sum(1 for record in records if record.get("ok")),
                    "failed": sum(1 for record in records if not record.get("ok")),
                    "records": records,
                }
            ),
            encoding="utf-8",
        )
        return manifest

    def test_loads_only_successful_records(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            good = directory / "good.txt"
            good.write_text("Exit load text.\n", encoding="utf-8")
            empty = directory / "empty.txt"
            empty.write_text("   \n", encoding="utf-8")

            manifest = self.write_manifest(
                directory,
                [
                    {
                        "url": "https://example.com/good",
                        "ok": True,
                        "file": str(good),
                        "title": "Good",
                        "source_type": "official",
                        "content_hash": "sha256:abc",
                    },
                    {"url": "https://example.com/failed", "ok": False, "file": ""},
                    {
                        "url": "https://example.com/missing",
                        "ok": True,
                        "file": str(directory / "missing.txt"),
                    },
                    {
                        "url": "https://example.com/empty",
                        "ok": True,
                        "file": str(empty),
                    },
                ],
            )

            result = load_documents(manifest)

            self.assertEqual(len(result.documents), 1)
            document = result.documents[0]
            self.assertEqual(document.source_url, "https://example.com/good")
            self.assertEqual(document.text, "Exit load text.")
            self.assertEqual(document.title, "Good")
            self.assertEqual(document.source_type, "official")
            self.assertEqual(len(result.skipped), 3)
            self.assertTrue(any("file not found" in warning for warning in result.warnings))
            self.assertTrue(any("empty document" in warning for warning in result.warnings))

    def test_relative_paths_resolve_against_raw_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "good.txt").write_text("Relative file text.", encoding="utf-8")
            manifest = self.write_manifest(
                directory,
                [{"url": "https://example.com/relative", "ok": True, "file": "good.txt"}],
            )

            result = load_documents(manifest, raw_dir=directory)

            self.assertEqual(len(result.documents), 1)
            self.assertEqual(result.documents[0].text, "Relative file text.")

    def test_doc_id_is_stable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            good = directory / "good.txt"
            good.write_text("Stable text.", encoding="utf-8")
            manifest = self.write_manifest(
                directory,
                [
                    {
                        "url": "https://example.com/stable",
                        "ok": True,
                        "file": str(good),
                        "content_hash": "sha256:stable",
                    }
                ],
            )
            first = load_documents(manifest).documents[0].doc_id
            second = load_documents(manifest).documents[0].doc_id
            self.assertEqual(first, second)

    def test_writes_jsonl_with_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            good = directory / "good.txt"
            good.write_text("Body text.", encoding="utf-8")
            manifest = self.write_manifest(
                directory,
                [{"url": "https://example.com/good", "ok": True, "file": str(good)}],
            )
            result = load_documents(manifest)
            output = write_documents_jsonl(result.documents, directory / "loaded.jsonl")

            lines = output.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 1)
            payload = json.loads(lines[0])
            self.assertEqual(payload["text"], "Body text.")
            self.assertEqual(payload["source_url"], "https://example.com/good")
            self.assertIn("doc_id", payload)

    def test_missing_manifest_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_documents("/nonexistent/manifest.json")

    def test_invalid_manifest_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.json"
            manifest.write_text('{"records": "not-a-list"}', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_documents(manifest)

    def test_cli_dry_run_does_not_write(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            good = directory / "good.txt"
            good.write_text("Dry run text.", encoding="utf-8")
            manifest = self.write_manifest(
                directory,
                [{"url": "https://example.com/good", "ok": True, "file": str(good)}],
            )
            output = directory / "loaded.jsonl"
            stdout = StringIO()
            with redirect_stdout(stdout):
                code = load_main(
                    ["--manifest", str(manifest), "--out", str(output), "--dry-run"]
                )

            self.assertEqual(code, 0)
            self.assertFalse(output.exists())
            summary = json.loads(stdout.getvalue())
            self.assertEqual(summary["loaded"], 1)
            self.assertTrue(summary["dry_run"])

    def test_cli_writes_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            good = directory / "good.txt"
            good.write_text("Written text.", encoding="utf-8")
            manifest = self.write_manifest(
                directory,
                [{"url": "https://example.com/good", "ok": True, "file": str(good)}],
            )
            output = directory / "loaded.jsonl"
            stdout = StringIO()
            with redirect_stdout(stdout):
                code = load_main(["--manifest", str(manifest), "--out", str(output)])

            self.assertEqual(code, 0)
            self.assertTrue(output.exists())
            summary = json.loads(stdout.getvalue())
            self.assertEqual(summary["output"], str(output))


if __name__ == "__main__":
    unittest.main()
