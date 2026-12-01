from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import AppConfig, load_config


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _normalize_text(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def _doc_id(source_url: str, path: Path, content_hash: str) -> str:
    basis = f"{source_url}|{path}|{content_hash}".encode("utf-8")
    return hashlib.sha256(basis).hexdigest()[:16]


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


@dataclass(frozen=True)
class Document:
    doc_id: str
    text: str
    source_url: str
    final_url: str = ""
    title: str = ""
    source_type: str = ""
    content_type: str = ""
    fetched_at: str = ""
    content_hash: str = ""
    path: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "text": self.text,
            "source_url": self.source_url,
            "final_url": self.final_url,
            "title": self.title,
            "source_type": self.source_type,
            "content_type": self.content_type,
            "fetched_at": self.fetched_at,
            "content_hash": self.content_hash,
            "path": self.path,
        }

    def summary(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "source_url": self.source_url,
            "title": self.title,
            "source_type": self.source_type,
            "chars": len(self.text),
            "path": self.path,
        }


@dataclass
class LoadResult:
    manifest: str
    documents: list[Document] = field(default_factory=list)
    skipped: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "generated_at": _utc_now(),
            "manifest": self.manifest,
            "loaded": len(self.documents),
            "skipped": len(self.skipped),
            "skipped_records": self.skipped,
            "warnings": self.warnings,
            "documents": [document.summary() for document in self.documents],
        }


def _read_manifest(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"manifest not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("manifest must be a JSON object")
    if not isinstance(data.get("records"), list):
        raise ValueError("manifest.records must be a list")
    return data


def _resolve_file(record: dict[str, Any], raw_dir: Path) -> Path | None:
    raw = record.get("file")
    if not raw:
        return None
    path = Path(str(raw)).expanduser()
    if not path.is_absolute():
        path = raw_dir / path
    return path


def load_documents(
    manifest_path: str | Path,
    raw_dir: str | Path | None = None,
) -> LoadResult:
    manifest_file = Path(manifest_path).expanduser().resolve()
    manifest = _read_manifest(manifest_file)
    base_dir = (
        Path(raw_dir).expanduser().resolve() if raw_dir is not None else manifest_file.parent
    )

    result = LoadResult(manifest=str(manifest_file))

    for index, record in enumerate(manifest["records"]):
        if not isinstance(record, dict):
            result.warnings.append(f"record {index} is not an object")
            result.skipped.append({"index": index, "reason": "record is not an object"})
            continue

        url = str(record.get("url", ""))
        if not record.get("ok"):
            result.skipped.append({"url": url, "reason": "record is not ok"})
            continue

        file_path = _resolve_file(record, base_dir)
        if file_path is None:
            result.warnings.append(f"missing file path for {url}")
            result.skipped.append({"url": url, "reason": "missing file path"})
            continue

        if not file_path.exists():
            result.warnings.append(f"file not found for {url}: {file_path}")
            result.skipped.append(
                {"url": url, "reason": "file not found", "file": str(file_path)}
            )
            continue

        try:
            text = _normalize_text(file_path.read_text(encoding="utf-8"))
        except OSError as exc:
            result.warnings.append(f"could not read {file_path}: {exc}")
            result.skipped.append(
                {"url": url, "reason": f"read error: {exc}", "file": str(file_path)}
            )
            continue

        if not text:
            result.warnings.append(f"empty document for {url}: {file_path}")
            result.skipped.append(
                {"url": url, "reason": "empty text", "file": str(file_path)}
            )
            continue

        source_url = url or str(record.get("final_url", "")) or str(file_path)
        content_hash = str(record.get("content_hash", ""))
        result.documents.append(
            Document(
                doc_id=_doc_id(source_url, file_path, content_hash),
                text=text,
                source_url=source_url,
                final_url=str(record.get("final_url", "")),
                title=str(record.get("title", "")),
                source_type=str(record.get("source_type", "")),
                content_type=str(record.get("content_type", "")),
                fetched_at=str(record.get("fetched_at", "")),
                content_hash=content_hash,
                path=str(file_path),
            )
        )

    return result


def write_documents_jsonl(documents: list[Document], output_path: str | Path) -> Path:
    target = Path(output_path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for document in documents:
            handle.write(json.dumps(document.as_dict(), ensure_ascii=False) + "\n")
    tmp.replace(target)
    return target


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="review-to-action-load",
        description=(
            "Load scraped source documents from the manifest into documents.jsonl. "
            "Does not fetch, crawl, or follow links."
        ),
    )
    parser.add_argument(
        "--manifest",
        metavar="PATH",
        help="Scrape manifest (default: data/raw/manifest.json).",
    )
    parser.add_argument(
        "--raw-dir",
        metavar="DIR",
        help="Base directory for relative file paths in the manifest.",
    )
    parser.add_argument(
        "--out",
        metavar="PATH",
        help="Output JSONL (default: data/loaded/documents.jsonl).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Load and report without writing the output file.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config()

    manifest = (
        Path(args.manifest).expanduser()
        if args.manifest
        else config.paths.raw / "manifest.json"
    )
    output = (
        Path(args.out).expanduser() if args.out else config.paths.loaded / "documents.jsonl"
    )

    try:
        result = load_documents(manifest, raw_dir=args.raw_dir)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (ValueError, json.JSONDecodeError) as exc:
        print(f"error: invalid manifest: {exc}", file=sys.stderr)
        return 2

    summary = result.as_dict()
    summary["dry_run"] = args.dry_run
    if args.dry_run:
        summary["output"] = ""
    else:
        write_documents_jsonl(result.documents, output)
        summary["output"] = str(output)

    print(json.dumps(summary, indent=2))
    return 0 if result.documents else 1


if __name__ == "__main__":
    raise SystemExit(main())
