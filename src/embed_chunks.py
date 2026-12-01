from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Protocol

from .config import load_config

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class Embedder(Protocol):
    name: str
    dimension: int

    def embed(self, texts: list[str]) -> list[list[float]]:
        ...


class HashingEmbedder:
    def __init__(self, dimension: int = 384, max_ngram: int = 2) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        if max_ngram < 1:
            raise ValueError("max_ngram must be >= 1")
        self.dimension = dimension
        self.max_ngram = max_ngram
        self.name = f"hashing-{dimension}"

    def _tokens(self, text: str) -> list[str]:
        words = _TOKEN_RE.findall(text.lower())
        tokens = list(words)
        for size in range(2, self.max_ngram + 1):
            for index in range(len(words) - size + 1):
                tokens.append(" ".join(words[index : index + size]))
        return tokens

    def _embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for token in self._tokens(text):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dimension
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[bucket] += sign
        norm = math.sqrt(sum(value * value for value in vector))
        if norm:
            vector = [value / norm for value in vector]
        return vector

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, batch_size: int = 32) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is not installed; install with: "
                "pip install -e '.[embeddings]'"
            ) from exc
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self._model = SentenceTransformer(model_name)
        self.name = model_name
        self.dimension = int(self._model.get_sentence_embedding_dimension())
        self.batch_size = batch_size

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [[float(value) for value in vector] for vector in vectors]


def get_embedder(
    backend: str,
    model_name: str,
    dimension: int,
    batch_size: int,
) -> tuple[Embedder, str]:
    if backend == "hashing":
        return HashingEmbedder(dimension=dimension), ""
    if backend == "sentence-transformers":
        return SentenceTransformerEmbedder(model_name, batch_size=batch_size), ""
    if backend == "auto":
        try:
            return SentenceTransformerEmbedder(model_name, batch_size=batch_size), ""
        except Exception as exc:
            return (
                HashingEmbedder(dimension=dimension),
                f"sentence-transformers unavailable ({exc}); using offline hashing embedder",
            )
    raise ValueError(f"unknown embedding backend: {backend}")


@dataclass(frozen=True)
class EmbeddingRecord:
    chunk_id: str
    doc_id: str
    source_url: str
    title: str
    text: str
    vector: list[float]
    model: str
    content_hash: str
    embedded_at: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "source_url": self.source_url,
            "title": self.title,
            "text": self.text,
            "vector": self.vector,
            "dimension": len(self.vector),
            "model": self.model,
            "content_hash": self.content_hash,
            "embedded_at": self.embedded_at,
            "metadata": self.metadata,
        }

    def summary(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "source_url": self.source_url,
            "dimension": len(self.vector),
            "model": self.model,
            "content_hash": self.content_hash,
        }


@dataclass
class EmbeddingResult:
    chunks_file: str
    chunks: int = 0
    embeddings: list[EmbeddingRecord] = field(default_factory=list)
    duplicates_reused: int = 0
    cache_hits: int = 0
    skipped: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    model: str = ""
    dimension: int = 0
    backend: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "generated_at": _utc_now(),
            "chunks_file": self.chunks_file,
            "chunks": self.chunks,
            "embeddings": len(self.embeddings),
            "duplicates_reused": self.duplicates_reused,
            "cache_hits": self.cache_hits,
            "skipped": self.skipped,
            "warnings": self.warnings,
            "model": self.model,
            "dimension": self.dimension,
            "backend": self.backend,
            "embedding_summaries": [embedding.summary() for embedding in self.embeddings],
        }


@dataclass(frozen=True)
class _PreparedChunk:
    chunk: dict[str, Any]
    chunk_id: str
    text: str
    content_hash: str


def _prepare_chunks(
    chunks: Iterable[dict[str, Any]],
) -> tuple[list[_PreparedChunk], list[str], dict[str, str], list[dict[str, Any]], list[str]]:
    prepared: list[_PreparedChunk] = []
    unique_order: list[str] = []
    unique_text: dict[str, str] = {}
    skipped: list[dict[str, Any]] = []
    warnings: list[str] = []

    for position, chunk in enumerate(chunks):
        if not isinstance(chunk, dict):
            skipped.append({"index": position, "reason": "chunk is not an object"})
            warnings.append(f"chunk {position} is not an object")
            continue

        chunk_id = str(chunk.get("chunk_id", "")).strip()
        text = str(chunk.get("text", "")).strip()

        if not chunk_id:
            skipped.append({"index": position, "reason": "missing chunk_id"})
            warnings.append(f"chunk {position} has no chunk_id")
            continue
        if not text:
            skipped.append({"index": position, "chunk_id": chunk_id, "reason": "empty text"})
            warnings.append(f"chunk {chunk_id} has no text")
            continue

        content_hash = str(chunk.get("content_hash", "")).strip()
        if not content_hash:
            content_hash = "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()

        prepared.append(
            _PreparedChunk(
                chunk=chunk,
                chunk_id=chunk_id,
                text=text,
                content_hash=content_hash,
            )
        )
        if content_hash not in unique_text:
            unique_text[content_hash] = text
            unique_order.append(content_hash)

    return prepared, unique_order, unique_text, skipped, warnings


def _validate_vector(vector: Any, dimension: int, chunk_id: str) -> list[float]:
    if not isinstance(vector, (list, tuple)):
        raise ValueError(f"embedder returned a non-list vector for chunk {chunk_id}")
    if len(vector) != dimension:
        raise ValueError(
            f"vector for chunk {chunk_id} has dimension {len(vector)}, expected {dimension}"
        )
    cleaned: list[float] = []
    for value in vector:
        if not isinstance(value, (int, float)):
            raise ValueError(f"vector for chunk {chunk_id} contains a non-numeric value")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"vector for chunk {chunk_id} contains a non-finite value")
        cleaned.append(number)
    return cleaned


def load_embedding_cache(
    path: str | Path,
    model: str,
    dimension: int,
) -> tuple[dict[str, list[float]], list[str]]:
    source = Path(path).expanduser()
    if not source.exists():
        return {}, []

    cache: dict[str, list[float]] = {}
    warnings: list[str] = []
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                data = json.loads(stripped)
            except json.JSONDecodeError:
                warnings.append(
                    f"ignored invalid cache line {line_number} in {source}"
                )
                continue
            if not isinstance(data, dict):
                warnings.append(
                    f"ignored non-object cache line {line_number} in {source}"
                )
                continue
            if str(data.get("model", "")) != model:
                continue
            content_hash = str(data.get("content_hash", "")).strip()
            if not content_hash:
                continue
            try:
                vector = _validate_vector(data.get("vector"), dimension, content_hash)
            except ValueError:
                continue
            cache[content_hash] = vector
    return cache, warnings


def embed_chunks(
    chunks: Iterable[dict[str, Any]],
    embedder: Embedder,
    *,
    backend: str = "",
    chunks_file: str = "",
    batch_size: int = 32,
    cache: dict[str, list[float]] | None = None,
) -> EmbeddingResult:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    result = EmbeddingResult(
        chunks_file=chunks_file,
        model=embedder.name,
        dimension=embedder.dimension,
        backend=backend,
    )

    prepared, unique_order, unique_text, skipped, warnings = _prepare_chunks(chunks)
    result.chunks = len(prepared)
    result.skipped = skipped
    result.warnings.extend(warnings)

    if not prepared:
        return result

    cache = cache or {}
    vectors: dict[str, list[float]] = {}
    missing: list[str] = []
    for content_hash in unique_order:
        cached = cache.get(content_hash)
        if cached is None:
            missing.append(content_hash)
            continue
        try:
            vectors[content_hash] = _validate_vector(
                cached, embedder.dimension, content_hash
            )
        except ValueError as exc:
            result.warnings.append(
                f"ignored cached vector for {content_hash}: {exc}"
            )
            missing.append(content_hash)
            continue
        result.cache_hits += 1

    for start in range(0, len(missing), batch_size):
        batch_hashes = missing[start : start + batch_size]
        batch_texts = [unique_text[content_hash] for content_hash in batch_hashes]
        batch_vectors = embedder.embed(batch_texts)
        if len(batch_vectors) != len(batch_texts):
            raise ValueError(
                f"embedder returned {len(batch_vectors)} vectors for {len(batch_texts)} texts"
            )
        for content_hash, vector in zip(batch_hashes, batch_vectors):
            vectors[content_hash] = _validate_vector(
                vector, embedder.dimension, content_hash
            )

    embedded_at = _utc_now()
    seen_hashes: set[str] = set()
    for item in prepared:
        vector = vectors[item.content_hash]
        if item.content_hash in seen_hashes:
            result.duplicates_reused += 1
        seen_hashes.add(item.content_hash)

        result.embeddings.append(
            EmbeddingRecord(
                chunk_id=item.chunk_id,
                doc_id=str(item.chunk.get("doc_id", "")),
                source_url=str(item.chunk.get("source_url", "")),
                title=str(item.chunk.get("title", "")),
                text=item.text,
                vector=vector,
                model=embedder.name,
                content_hash=item.content_hash,
                embedded_at=embedded_at,
                metadata={
                    key: value
                    for key, value in item.chunk.items()
                    if key not in {"text", "vector"}
                },
            )
        )

    return result


def plan_embedding(
    chunks: Iterable[dict[str, Any]],
    *,
    backend: str,
    model: str,
    dimension: int,
    chunks_file: str = "",
) -> dict[str, Any]:
    prepared, unique_order, _unique_text, skipped, warnings = _prepare_chunks(chunks)
    return {
        "generated_at": _utc_now(),
        "chunks_file": chunks_file,
        "chunks": len(prepared),
        "unique_texts": len(unique_order),
        "planned_embeddings": len(prepared),
        "duplicates_reused": len(prepared) - len(unique_order),
        "skipped": skipped,
        "warnings": warnings,
        "backend": backend,
        "model": model,
        "dimension": dimension,
        "dry_run": True,
        "output": "",
    }


def read_chunks(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path).expanduser()
    if not source.exists():
        raise FileNotFoundError(f"chunks file not found: {source}")

    chunks: list[dict[str, Any]] = []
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
            chunks.append(data)
    return chunks


def _write_jsonl(records: Iterable[dict[str, Any]], output_path: str | Path) -> Path:
    target = Path(output_path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    tmp.replace(target)
    return target


def write_embeddings_jsonl(
    embeddings: list[EmbeddingRecord], output_path: str | Path
) -> Path:
    return _write_jsonl((embedding.as_dict() for embedding in embeddings), output_path)


def write_manifest(manifest: dict[str, Any], output_path: str | Path) -> Path:
    target = Path(output_path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    tmp.replace(target)
    return target


def run_embedding(
    *,
    chunks_path: str | Path,
    output_path: str | Path,
    manifest_path: str | Path,
    backend: str,
    model_name: str,
    dimension: int,
    batch_size: int,
    dry_run: bool = False,
) -> tuple[int, dict[str, Any]]:
    if dimension <= 0:
        return 2, {"error": "dimension must be positive"}
    if batch_size <= 0:
        return 2, {"error": "batch-size must be positive"}

    try:
        chunks = read_chunks(chunks_path)
    except (FileNotFoundError, ValueError) as exc:
        return 2, {"error": str(exc)}

    if dry_run:
        summary = plan_embedding(
            chunks,
            backend=backend,
            model=model_name,
            dimension=dimension,
            chunks_file=str(chunks_path),
        )
        return (0 if summary["chunks"] else 1), summary

    try:
        embedder, warning = get_embedder(backend, model_name, dimension, batch_size)
    except (ValueError, RuntimeError) as exc:
        return 2, {"error": str(exc)}

    cache, cache_warnings = load_embedding_cache(
        output_path, embedder.name, embedder.dimension
    )
    try:
        result = embed_chunks(
            chunks,
            embedder,
            backend=backend,
            chunks_file=str(chunks_path),
            batch_size=batch_size,
            cache=cache,
        )
    except ValueError as exc:
        return 2, {"error": str(exc)}

    result.warnings.extend(cache_warnings)
    if warning:
        result.warnings.append(warning)

    write_embeddings_jsonl(result.embeddings, output_path)
    summary = result.as_dict()
    summary["output"] = str(output_path)
    summary["manifest"] = str(manifest_path)
    summary["dry_run"] = False
    write_manifest(summary, manifest_path)
    return (0 if result.embeddings else 1), summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="review-to-action-embed",
        description="Embed chunks into deterministic vectors and write embeddings.jsonl.",
    )
    parser.add_argument(
        "--chunks",
        metavar="PATH",
        help="Chunks JSONL (default: data/chunks.jsonl).",
    )
    parser.add_argument(
        "--out",
        metavar="PATH",
        help="Output embeddings JSONL (default: data/embeddings.jsonl).",
    )
    parser.add_argument(
        "--manifest",
        metavar="PATH",
        help="Output manifest (default: data/embeddings_manifest.json).",
    )
    parser.add_argument(
        "--backend",
        metavar="NAME",
        help="Embedding backend: auto, hashing, sentence-transformers (default: auto).",
    )
    parser.add_argument("--model", metavar="NAME", help="Embedding model name.")
    parser.add_argument("--dimension", type=int, help="Hashing embedding dimension.")
    parser.add_argument("--batch-size", type=int, help="Embedding batch size.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what would be embedded without loading a model or writing output.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config()

    backend = args.backend or config.model.embedding_backend
    model_name = args.model or config.model.embedding_model
    dimension = (
        args.dimension if args.dimension is not None else config.model.embedding_dim
    )
    batch_size = (
        args.batch_size
        if args.batch_size is not None
        else config.model.embedding_batch_size
    )

    chunks_path = (
        Path(args.chunks).expanduser()
        if args.chunks
        else config.paths.data / "chunks.jsonl"
    )
    output = (
        Path(args.out).expanduser()
        if args.out
        else config.paths.data / "embeddings.jsonl"
    )
    manifest_path = (
        Path(args.manifest).expanduser()
        if args.manifest
        else config.paths.data / "embeddings_manifest.json"
    )

    code, summary = run_embedding(
        chunks_path=chunks_path,
        output_path=output,
        manifest_path=manifest_path,
        backend=backend,
        model_name=model_name,
        dimension=dimension,
        batch_size=batch_size,
        dry_run=args.dry_run,
    )
    if "error" in summary:
        print(f"error: {summary['error']}", file=sys.stderr)
    else:
        print(json.dumps(summary, indent=2))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
