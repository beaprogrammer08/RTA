from __future__ import annotations

import json
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
from pathlib import Path

from src.clients.fetcher import HttpSourceFetcher
from src.scrape import (
    collect_urls,
    extract_source_types,
    extract_urls,
    scrape_urls,
)
from src.scrape import main as scrape_main

PAGE = b"""<html><head><title>Fee Help</title></head><body>
<h1>Exit load</h1><p>Details about exit load.</p>
<a href="/internal-secret">internal link</a>
</body></html>"""

PLAIN = b"Official fee text."


class _SourceHandler(BaseHTTPRequestHandler):
    requested_paths: list[str] = []
    lock = threading.Lock()

    def do_GET(self) -> None:
        with self.lock:
            self.requested_paths.append(self.path)
        if self.path == "/page":
            self._send(200, PAGE, "text/html; charset=utf-8")
        elif self.path == "/plain":
            self._send(200, PLAIN, "text/plain; charset=utf-8")
        elif self.path == "/internal-secret":
            self._send(200, b"should not be fetched", "text/plain")
        else:
            self._send(404, b"not found", "text/plain")

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:
        pass


class ScrapeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _SourceHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def setUp(self) -> None:
        with _SourceHandler.lock:
            _SourceHandler.requested_paths.clear()

    def fetcher(self) -> HttpSourceFetcher:
        return HttpSourceFetcher(timeout_seconds=5, allow_private=True)

    def test_fetches_only_shared_urls_and_does_not_follow_links(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            urls = [f"{self.base}/page", f"{self.base}/plain"]
            summary = scrape_urls(urls, self.fetcher(), raw_dir=tmp)

            self.assertEqual(summary.requested, 2)
            self.assertEqual(summary.succeeded, 2)
            self.assertEqual(summary.failed, 0)
            self.assertEqual(sorted(_SourceHandler.requested_paths), ["/page", "/plain"])
            self.assertNotIn("/internal-secret", _SourceHandler.requested_paths)

            manifest = Path(tmp) / "manifest.json"
            self.assertTrue(manifest.exists())
            data = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(data["requested"], 2)
            for record in data["records"]:
                self.assertTrue(record["ok"], record)
                self.assertTrue(Path(record["file"]).exists())

            page_file = next(
                record["file"] for record in data["records"] if record["url"].endswith("/page")
            )
            text = Path(page_file).read_text(encoding="utf-8")
            self.assertIn("Exit load", text)
            self.assertNotIn("/internal-secret", text)

    def test_extract_urls_dedupes_and_orders(self) -> None:
        text = (
            "Official: [fee page](https://example.com/fee). "
            "Also https://example.com/help, and again https://example.com/fee."
        )
        self.assertEqual(
            extract_urls(text),
            ["https://example.com/fee", "https://example.com/help"],
        )

    def test_extract_source_types_uses_sections(self) -> None:
        text = """# Sources

## Official sources (cited by the Fee Explainer)
- https://example.com/official
- [Fee schedule](https://example.com/fees)

## Supporting sources
- https://example.com/help
- https://example.com/reviews
"""
        self.assertEqual(
            extract_source_types(text),
            {
                "https://example.com/official": "official",
                "https://example.com/fees": "official",
                "https://example.com/help": "support",
                "https://example.com/reviews": "support",
            },
        )

    def test_scrape_records_source_type(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            url = f"{self.base}/plain"
            summary = scrape_urls(
                [url],
                self.fetcher(),
                raw_dir=tmp,
                source_types={url: "official"},
            )
            self.assertEqual(summary.records[0]["source_type"], "official")

    def test_private_urls_blocked_by_default(self) -> None:
        result = HttpSourceFetcher(timeout_seconds=2).fetch(f"{self.base}/page")
        self.assertFalse(result.ok)
        self.assertIn("private", result.error.lower())

    def test_http_error_is_recorded_without_aborting_batch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            urls = [f"{self.base}/missing", f"{self.base}/plain"]
            summary = scrape_urls(urls, self.fetcher(), raw_dir=tmp)

            self.assertEqual(summary.requested, 2)
            self.assertEqual(summary.succeeded, 1)
            self.assertEqual(summary.failed, 1)
            statuses = {record["url"]: record["status"] for record in summary.records}
            self.assertEqual(statuses[f"{self.base}/missing"], 404)

    def test_collect_urls_combines_explicit_and_sources_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sources = Path(tmp) / "links.md"
            sources.write_text(
                "- https://example.com/a\n- https://example.com/b\n",
                encoding="utf-8",
            )
            urls = collect_urls(
                explicit=["https://example.com/c"],
                sources_file=sources,
            )
            self.assertEqual(
                urls,
                ["https://example.com/c", "https://example.com/a", "https://example.com/b"],
            )

    def test_missing_sources_file_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            collect_urls(sources_file="/nonexistent/SOURCES.md")

    def test_cli_dry_run_lists_urls_without_fetching(self) -> None:
        out = StringIO()
        with redirect_stdout(out):
            code = scrape_main(["--url", f"{self.base}/page", "--dry-run"])

        self.assertEqual(code, 0)
        payload = json.loads(out.getvalue())
        self.assertEqual(payload["urls"], [f"{self.base}/page"])
        self.assertFalse(payload["crawl"])
        self.assertEqual(_SourceHandler.requested_paths, [])

    def test_cli_scrapes_to_output_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = StringIO()
            with redirect_stdout(out):
                code = scrape_main(
                    [
                        "--url",
                        f"{self.base}/plain",
                        "--allow-private",
                        "--out",
                        tmp,
                    ]
                )

            self.assertEqual(code, 0)
            self.assertTrue((Path(tmp) / "manifest.json").exists())
            self.assertEqual(_SourceHandler.requested_paths, ["/plain"])


if __name__ == "__main__":
    unittest.main()
