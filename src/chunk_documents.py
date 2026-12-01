from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .config import ChunkConfig, load_config

CHARS_PER_TOKEN = 4


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _normalize(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def _approx_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / CHARS_PER_TOKEN))


def _find_break(text: str, start: int, end: int, max_chars: int) -> int:
    search_start = start + max_chars // 2
    if search_start >= end:
        return end
    window = text[search_start:end]
    for separator in ("\n\n", "\n", ". ", "? ", "! ", " "):
        index = window.rfind(separator)
        if index != -1:
            candidate = search_start + index + len(separator)
            if candidate - start >= max_chars // 3:
                return candidate
    return end


def _previous_word_start(text: str, position: int, lower: int) -> int:
    while position > lower and not text[position - 1].isspace():
        position -= 1
    return position


@dataclass(frozen=True)
class _Span:
    start: int
    end: int
    text: str


def split_text(
    text: str,
    size_tokens: int,
    overlap_tokens: int,
    min_chars: int,
) -> list[_Span]:
    normalized = _normalize(text)
    if not normalized:
        return []

    max_chars = max(1, size_tokens * CHARS_PER_TOKEN)
    overlap_chars = min(max_chars - 1, overlap_tokens * CHARS_PER_TOKEN)

    spans: list[_Span] = []
    start = 0
    length = len(normalized)

    while start < length:
        if spans and length - start <= min_chars:
            last = spans[-1]
            spans[-1] = _Span(last.start, length, normalized[last.start:length].strip())
            break

        end = min(start + max_chars, length)
        if end < length:
            end = _find_break(normalized, start, end, max_chars)

        piece = normalized[start:end].strip()
        if piece:
            spans.append(_Span(start, end, piece))

        if end >= length:
            break

        next_start = end - overlap_chars
        if next_start <= start:
            next_start = end
        else:
            next_start = _previous_word_start(normalized, next_start, start)
            if next_start <= start:
                next_start = end

        start = next_start

    return spans


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    source_url: str
    title: str
    source_type: str
    fetched_at: str
    text: str
    chunk_index: int
    start_char: int
    end_char: int
    char_count: int
    approx_tokens: int
    content_hash: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "source_url": self.source_url,
            "title": self.title,
            "source_type": self.source_type,
            "fetched_at": self.fetched_at,
            "text": self.text,
            "chunk_index": self.chunk_index,
            "start_char": self.start_char,
            "end_char": self.end_char,
            "char_count": self.char_count,
            "approx_tokens": self.approx_tokens,
            "content_hash": self.content_hash,
        }

    def summary(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "source_url": self.source_url,
            "source_type": self.source_type,
            "fetched_at": self.fetched_at,
            "chunk_index": self.chunk_index,
            "start_char": self.start_char,
            "end_char": self.end_char,
            "char_count": self.char_count,
            "approx_tokens": self.approx_tokens,
            "content_hash": self.content_hash,
        }


@dataclass
class ChunkResult:
    documents_file: str
    documents: int = 0
    chunks: list[Chunk] = field(default_factory=list)
    duplicates_removed: int = 0
    skipped_documents: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "generated_at": _utc_now(),
            "documents_file": self.documents_file,
            "documents": self.documents,
            "chunks": len(self.chunks),
            "duplicates_removed": self.duplicates_removed,
            "skipped_documents": self.skipped_documents,
            "warnings": self.warnings,
            "chunk_summaries": [chunk.summary() for chunk in self.chunks],
        }


def read_documents(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path).expanduser()
    if not source.exists():
        raise FileNotFoundError(f"documents file not found: {source}")

    documents: list[dict[str, Any]] = []
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                data = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on line {line_number}: {exc}") from exc
            if not isinstance(data, dict):
                raise ValueError(f"line {line_number} is not a JSON object")
            documents.append(data)
    return documents


def chunk_documents(
    documents: Iterable[dict[str, Any]],
    config: ChunkConfig | None = None,
    documents_file: str = "",
) -> ChunkResult:
    chunk_config = config or ChunkConfig()
    result = ChunkResult(documents_file=documents_file)
    seen_hashes: set[str] = set()

    for position, document in enumerate(documents):
        doc_id = str(document.get("doc_id", "")).strip()
        text = _normalize(str(document.get("text", "")))

        if not doc_id:
            result.warnings.append(f"document {position} has no doc_id")
            result.skipped_documents.append({"index": position, "reason": "missing doc_id"})
            continue
        if not text:
            result.warnings.append(f"document {doc_id} has no text")
            result.skipped_documents.append(
                {"index": position, "doc_id": doc_id, "reason": "empty text"}
            )
            continue

        result.documents += 1
        source_url = str(document.get("source_url", ""))
        title = str(document.get("title", ""))
        source_type = str(document.get("source_type", "")).strip() or "support"
        fetched_at = str(document.get("fetched_at", ""))

        spans = split_text(
            text,
            size_tokens=chunk_config.size_tokens,
            overlap_tokens=chunk_config.overlap_tokens,
            min_chars=chunk_config.min_chars,
        )

        chunk_index = 0
        for span in spans:
            content_hash = "sha256:" + hashlib.sha256(span.text.encode("utf-8")).hexdigest()
            if content_hash in seen_hashes:
                result.duplicates_removed += 1
                continue
            seen_hashes.add(content_hash)

            chunk_id = hashlib.sha256(
                f"{doc_id}|{chunk_index}|{content_hash}".encode("utf-8")
            ).hexdigest()[:16]
            result.chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    source_url=source_url,
                    title=title,
                    source_type=source_type,
                    fetched_at=fetched_at,
                    text=span.text,
                    chunk_index=chunk_index,
                    start_char=span.start,
                    end_char=span.end,
                    char_count=len(span.text),
                    approx_tokens=_approx_tokens(span.text),
                    content_hash=content_hash,
                )
            )
            chunk_index += 1

    return result


def write_chunks_jsonl(chunks: list[Chunk], output_path: str | Path) -> Path:
    target = Path(output_path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk.as_dict(), ensure_ascii=False) + "\n")
    tmp.replace(target)
    return target


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="review-to-action-chunk",
        description="Split loaded documents into overlapping, metadata-tagged chunks.",
    )
    parser.add_argument(
        "--documents",
        metavar="PATH",
        help="Loaded documents JSONL (default: data/loaded/documents.jsonl).",
    )
    parser.add_argument(
        "--out",
        metavar="PATH",
        help="Output chunks JSONL (default: data/chunks.jsonl).",
    )
    parser.add_argument("--size-tokens", type=int, help="Target chunk size in tokens.")
    parser.add_argument("--overlap-tokens", type=int, help="Overlap between chunks in tokens.")
    parser.add_argument("--min-chars", type=int, help="Minimum chunk length in characters.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report chunking results without writing the output file.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config()

    defaults = config.chunk
    try:
        chunk_config = ChunkConfig(
            size_tokens=args.size_tokens if args.size_tokens is not None else defaults.size_tokens,
            overlap_tokens=(
                args.overlap_tokens
                if args.overlap_tokens is not None
                else defaults.overlap_tokens
            ),
            min_chars=args.min_chars if args.min_chars is not None else defaults.min_chars,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    documents_path = (
        Path(args.documents).expanduser()
        if args.documents
        else config.paths.loaded / "documents.jsonl"
    )
    output = Path(args.out).expanduser() if args.out else config.paths.data / "chunks.jsonl"

    try:
        documents = read_documents(documents_path)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    result = chunk_documents(documents, config=chunk_config, documents_file=str(documents_path))
    summary = result.as_dict()
    summary["dry_run"] = args.dry_run
    if args.dry_run:
        summary["output"] = ""
    else:
        write_chunks_jsonl(result.chunks, output)
        summary["output"] = str(output)

    print(json.dumps(summary, indent=2))
    return 0 if result.chunks else 1


if __name__ == "__main__":
    raise SystemExit(main())
