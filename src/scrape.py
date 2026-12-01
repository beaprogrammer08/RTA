from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.parse
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .clients.fetcher import HttpSourceFetcher, FetchResult, SourceFetcher
from .config import PROJECT_ROOT, AppConfig, load_config

DEFAULT_SOURCES_FILE = PROJECT_ROOT / "SOURCES.md"

_MD_LINK_RE = re.compile(r"\[[^\]]*\]\(\s*(https?://[^)\s]+)\s*\)")
_URL_RE = re.compile(r"https?://[^\s<>()\[\]{}\"']+")


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _clean_url(url: str) -> str:
    cleaned = url.strip().strip("<>\"'")
    return cleaned.rstrip(".,;:!?")


def _dedupe_urls(urls: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for raw in urls:
        url = _clean_url(str(raw))
        if not url:
            continue
        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            continue
        if url not in seen:
            seen.add(url)
            result.append(url)
    return result


def _urls_in_text(text: str) -> list[str]:
    found: list[str] = [match.group(1) for match in _MD_LINK_RE.finditer(text)]
    without_markdown = _MD_LINK_RE.sub(" ", text)
    found.extend(match.group(0) for match in _URL_RE.finditer(without_markdown))
    return found


def extract_urls(text: str) -> list[str]:
    return _dedupe_urls(_urls_in_text(text))


def _source_type_for_heading(heading: str) -> str:
    normalized = heading.casefold()
    if "official" in normalized or "regulator" in normalized:
        return "official"
    if "review" in normalized:
        return "review"
    if "help" in normalized:
        return "help-center"
    return "support"


def extract_source_types(text: str) -> dict[str, str]:
    """Map URLs to the source type implied by their SOURCES.md section."""
    source_types: dict[str, str] = {}
    current_type = "support"
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            current_type = _source_type_for_heading(
                stripped.lstrip("#").strip()
            )
            continue
        for url in _dedupe_urls(_urls_in_text(stripped)):
            source_types.setdefault(url, current_type)
    return source_types


def collect_urls(
    explicit: Iterable[str] | None = None,
    sources_file: str | Path | None = None,
) -> list[str]:
    candidates: list[str] = list(explicit or [])

    path: Path | None = None
    if sources_file is not None:
        path = Path(sources_file).expanduser()
        if not path.exists():
            raise FileNotFoundError(str(path))
    elif not candidates and DEFAULT_SOURCES_FILE.exists():
        path = DEFAULT_SOURCES_FILE

    if path is not None:
        candidates.extend(extract_urls(path.read_text(encoding="utf-8")))

    return _dedupe_urls(candidates)


def _filename_for(url: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    host = re.sub(r"[^A-Za-z0-9.-]+", "-", parsed.netloc or "source")[:60]
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:12]
    return f"{host}-{digest}.txt"


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


@dataclass
class ScrapeSummary:
    requested: int
    succeeded: int
    failed: int
    records: list[dict[str, Any]] = field(default_factory=list)
    sources_file: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "generated_at": _utc_now(),
            "sources_file": self.sources_file,
            "requested": self.requested,
            "succeeded": self.succeeded,
            "failed": self.failed,
            "records": self.records,
        }


def _record(
    url: str,
    result: FetchResult,
    source_type: str = "support",
) -> dict[str, Any]:
    return {
        "url": url,
        "ok": result.ok,
        "status": result.status,
        "source_type": source_type,
        "final_url": result.final_url,
        "title": result.title,
        "content_type": result.content_type,
        "fetched_at": result.fetched_at,
        "content_hash": result.content_hash,
        "error": result.error,
    }


def scrape_urls(
    urls: Iterable[str],
    fetcher: SourceFetcher,
    raw_dir: str | Path,
    manifest_path: str | Path | None = None,
    sources_file: str = "",
    source_types: dict[str, str] | None = None,
) -> ScrapeSummary:
    raw_path = Path(raw_dir).expanduser().resolve()
    raw_path.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    succeeded = 0
    failed = 0

    for url in _dedupe_urls(urls):
        result = fetcher.fetch(url)
        record = _record(url, result, (source_types or {}).get(url, "support"))
        if result.ok:
            target = raw_path / _filename_for(url)
            target.write_text(result.text.rstrip() + "\n", encoding="utf-8")
            record["file"] = str(target)
            succeeded += 1
        else:
            failed += 1
        records.append(record)

    summary = ScrapeSummary(
        requested=len(records),
        succeeded=succeeded,
        failed=failed,
        records=records,
        sources_file=sources_file,
    )
    target_manifest = Path(manifest_path).expanduser() if manifest_path else raw_path / "manifest.json"
    _write_json(target_manifest, summary.as_dict())
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="review-to-action-scrape",
        description=(
            "Fetch only the explicitly shared source URLs. "
            "No crawling, no link-following, no internal documents."
        ),
    )
    parser.add_argument(
        "--sources",
        metavar="PATH",
        help="File containing shared URLs (default: SOURCES.md if present).",
    )
    parser.add_argument(
        "--url",
        dest="urls",
        action="append",
        default=[],
        metavar="URL",
        help="Explicit URL to fetch. Repeatable.",
    )
    parser.add_argument("--out", metavar="DIR", help="Raw output directory (default: data/raw).")
    parser.add_argument("--manifest", metavar="PATH", help="Manifest output path.")
    parser.add_argument(
        "--allow-private",
        action="store_true",
        help="Allow localhost/private URLs (testing only).",
    )
    parser.add_argument("--timeout", type=float, metavar="SECONDS", help="HTTP timeout override.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List the URLs that would be fetched and exit.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config()

    try:
        urls = collect_urls(explicit=args.urls, sources_file=args.sources)
    except FileNotFoundError as exc:
        print(f"error: sources file not found: {exc}", file=sys.stderr)
        return 2

    if not urls:
        print(
            "error: no source URLs found; add the shared links to SOURCES.md or pass --url",
            file=sys.stderr,
        )
        return 2

    if args.dry_run:
        print(json.dumps({"urls": urls, "crawl": False}, indent=2))
        return 0

    timeout = args.timeout if args.timeout is not None else config.scrape.timeout_seconds
    fetcher = HttpSourceFetcher(
        timeout_seconds=timeout,
        max_bytes=config.scrape.max_bytes,
        user_agent=config.scrape.user_agent,
        allow_private=args.allow_private or config.scrape.allow_private,
    )
    raw_dir = Path(args.out).expanduser() if args.out else config.paths.raw
    sources_path = (
        Path(args.sources).expanduser()
        if args.sources
        else DEFAULT_SOURCES_FILE if DEFAULT_SOURCES_FILE.exists() else None
    )
    source_types = (
        extract_source_types(sources_path.read_text(encoding="utf-8"))
        if sources_path is not None
        else {}
    )
    summary = scrape_urls(
        urls,
        fetcher=fetcher,
        raw_dir=raw_dir,
        manifest_path=args.manifest,
        sources_file=str(sources_path) if sources_path is not None else "",
        source_types=source_types,
    )
    print(json.dumps(summary.as_dict(), indent=2))
    return 0 if summary.failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
