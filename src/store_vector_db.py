from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .clients.vector_store import (
    VectorRecord,
    VectorStore,
    get_vector_store,
    validate_embedding,
)
from .config import load_config


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@dataclass
class StoreResult:
    embeddings_file: str
    store_path: str
    collection: str
    backend: str
    records: int = 0
    upserted: int = 0
    deleted: int = 0
    count: int = 0
    dimension: int | None = None
    skipped: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    health: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "generated_at": _utc_now(),
            "embeddings_file": self.embeddings_file,
            "store_path": self.store_path,
            "collection": self.collection,
            "backend": self.backend,
            "records": self.records,
            "expected_count": self.records,
            "upserted": self.upserted,
            "deleted": self.deleted,
            "count": self.count,
            "dimension": self.dimension,
            "skipped": self.skipped,
            "warnings": self.warnings,
            "health": self.health,
        }


def read_embeddings(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path).expanduser()
    if not source.exists():
        raise FileNotFoundError(f"embeddings file not found: {source}")

    embeddings: list[dict[str, Any]] = []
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
            embeddings.append(data)
    return embeddings


def _sanitize_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    safe: dict[str, Any] = {}
    for key, value in metadata.items():
        name = str(key)
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            safe[name] = value
        else:
            safe[name] = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return safe


def to_vector_records(
    embeddings: Iterable[dict[str, Any]],
) -> tuple[list[VectorRecord], list[dict[str, Any]], list[str], int | None]:
    records: list[VectorRecord] = []
    skipped: list[dict[str, Any]] = []
    warnings: list[str] = []
    seen_ids: set[str] = set()
    dimension: int | None = None

    for position, item in enumerate(embeddings):
        if not isinstance(item, dict):
            skipped.append({"index": position, "reason": "embedding is not an object"})
            warnings.append(f"embedding {position} is not an object")
            continue

        record_id = str(item.get("chunk_id") or item.get("id") or "").strip()
        if not record_id:
            skipped.append({"index": position, "reason": "missing chunk_id"})
            warnings.append(f"embedding {position} has no chunk_id")
            continue
        if record_id in seen_ids:
            skipped.append(
                {"index": position, "chunk_id": record_id, "reason": "duplicate chunk_id"}
            )
            warnings.append(f"duplicate chunk_id {record_id} ignored")
            continue

        text = str(item.get("text", ""))
        if not text.strip():
            skipped.append(
                {"index": position, "chunk_id": record_id, "reason": "empty text"}
            )
            warnings.append(f"chunk {record_id} has no text")
            continue

        try:
            vector = validate_embedding(item.get("vector"))
        except ValueError as exc:
            skipped.append(
                {"index": position, "chunk_id": record_id, "reason": str(exc)}
            )
            warnings.append(f"chunk {record_id} has an invalid vector: {exc}")
            continue

        if dimension is None:
            dimension = len(vector)
        elif len(vector) != dimension:
            raise ValueError(
                f"embedding {record_id} has dimension {len(vector)}, "
                f"expected {dimension}"
            )

        metadata: dict[str, Any] = {}
        raw_metadata = item.get("metadata")
        if isinstance(raw_metadata, dict):
            metadata.update(raw_metadata)
        elif raw_metadata is not None:
            warnings.append(f"chunk {record_id} metadata is not an object")

        for key in ("chunk_id", "doc_id", "source_url", "title", "content_hash", "model"):
            value = item.get(key)
            if value not in (None, ""):
                metadata[key] = value
        metadata.setdefault("chunk_id", record_id)

        records.append(
            VectorRecord(
                id=record_id,
                embedding=vector,
                document=text,
                metadata=_sanitize_metadata(metadata),
            )
        )
        seen_ids.add(record_id)

    return records, skipped, warnings, dimension


def health_check(
    store: VectorStore,
    expected_count: int,
    expected_dimension: int | None,
) -> dict[str, Any]:
    count = store.count()
    dimension = getattr(store, "dimension", None)
    exists = bool(getattr(store, "exists", True))
    issues: list[str] = []

    if not exists:
        issues.append("vector store does not exist")
    if expected_count == 0:
        issues.append("no embeddings to store")
    elif count == 0:
        issues.append("vector store is empty")
    if count != expected_count:
        issues.append(
            f"stored count {count} does not match expected {expected_count}"
        )
    if expected_dimension is not None:
        if dimension is None:
            issues.append("stored vector dimension is unknown")
        elif dimension != expected_dimension:
            issues.append(
                f"stored vector dimension {dimension} does not match "
                f"expected {expected_dimension}"
            )

    return {
        "ok": not issues,
        "exists": exists,
        "collection": getattr(store, "collection", ""),
        "count": count,
        "expected_count": expected_count,
        "dimension": dimension,
        "expected_dimension": expected_dimension,
        "issues": issues,
    }


def store_embeddings(
    embeddings: Iterable[dict[str, Any]],
    store: VectorStore,
    *,
    embeddings_file: str = "",
    backend: str = "",
    store_path: str = "",
    expected_dimension: int | None = None,
    prune: bool = True,
) -> StoreResult:
    records, skipped, warnings, dimension = to_vector_records(embeddings)

    result = StoreResult(
        embeddings_file=embeddings_file,
        store_path=str(getattr(store, "path", store_path)),
        collection=getattr(store, "collection", ""),
        backend=backend,
        records=len(records),
        dimension=dimension,
        skipped=skipped,
        warnings=warnings,
    )

    if expected_dimension is not None:
        if dimension is not None and dimension != expected_dimension:
            raise ValueError(
                f"embeddings have dimension {dimension}, expected {expected_dimension}"
            )
        result.dimension = expected_dimension

    if not records:
        result.count = store.count()
        result.health = health_check(store, 0, expected_dimension)
        return result

    existing_ids = set(store.list_ids())
    result.upserted = store.upsert(records)
    if prune:
        stale = sorted(existing_ids - {record.id for record in records})
        if stale:
            result.deleted = store.delete(stale)

    result.count = store.count()
    stored_dimension = getattr(store, "dimension", None)
    if stored_dimension is not None:
        result.dimension = stored_dimension
    result.health = health_check(
        store,
        len(records),
        expected_dimension if expected_dimension is not None else dimension,
    )
    return result


def write_manifest(manifest: dict[str, Any], output_path: str | Path) -> Path:
    target = Path(output_path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    tmp.replace(target)
    return target


def run_store(
    *,
    embeddings_path: str | Path,
    store_path: str | Path,
    collection: str,
    backend: str,
    manifest_path: str | Path,
    expected_dimension: int | None = None,
    dry_run: bool = False,
    prune: bool = True,
) -> tuple[int, dict[str, Any]]:
    try:
        embeddings = read_embeddings(embeddings_path)
    except (FileNotFoundError, ValueError) as exc:
        return 2, {"error": str(exc)}

    if dry_run:
        try:
            records, skipped, warnings, dimension = to_vector_records(embeddings)
        except ValueError as exc:
            return 2, {"error": str(exc)}
        summary = {
            "generated_at": _utc_now(),
            "embeddings_file": str(embeddings_path),
            "store_path": str(store_path),
            "collection": collection,
            "backend": backend,
            "embeddings": len(embeddings),
            "records": len(records),
            "dimension": dimension if dimension is not None else expected_dimension,
            "skipped": skipped,
            "warnings": warnings,
            "prune": prune,
            "dry_run": True,
            "output": "",
        }
        return (0 if records else 1), summary

    try:
        store, warning = get_vector_store(
            backend,
            store_path,
            collection,
            expected_dimension,
        )
    except (ValueError, RuntimeError) as exc:
        return 2, {"error": str(exc)}

    try:
        result = store_embeddings(
            embeddings,
            store,
            embeddings_file=str(embeddings_path),
            backend=backend,
            store_path=str(store_path),
            expected_dimension=expected_dimension,
            prune=prune,
        )
    except ValueError as exc:
        return 2, {"error": str(exc)}

    if warning:
        result.warnings.append(warning)

    summary = result.as_dict()
    summary["prune"] = prune
    summary["dry_run"] = False
    summary["output"] = str(getattr(store, "path", store_path))
    summary["manifest"] = str(manifest_path)
    write_manifest(summary, manifest_path)
    return (0 if result.health.get("ok") else 1), summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="review-to-action-store",
        description="Store embeddings in a persistent vector database and verify it.",
    )
    parser.add_argument(
        "--embeddings",
        metavar="PATH",
        help="Embeddings JSONL (default: data/embeddings.jsonl).",
    )
    parser.add_argument(
        "--vector-db",
        metavar="PATH",
        help="Vector DB path (default: data/vector_db).",
    )
    parser.add_argument(
        "--vector-collection",
        metavar="NAME",
        help="Vector collection name (default: fee_sources).",
    )
    parser.add_argument(
        "--vector-backend",
        metavar="NAME",
        help="Vector backend: auto, local, chroma (default: auto).",
    )
    parser.add_argument(
        "--manifest",
        metavar="PATH",
        help="Output manifest (default: data/vector_db_manifest.json).",
    )
    parser.add_argument(
        "--dimension",
        type=int,
        help="Expected embedding dimension to verify.",
    )
    parser.add_argument(
        "--no-prune",
        action="store_true",
        help="Keep stale chunk ids instead of deleting them.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what would be stored without writing the vector DB.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config()

    embeddings_path = (
        Path(args.embeddings).expanduser()
        if args.embeddings
        else config.paths.data / "embeddings.jsonl"
    )
    store_path = (
        Path(args.vector_db).expanduser()
        if args.vector_db
        else config.vector.resolved_path(config.paths)
    )
    collection = args.vector_collection or config.vector.collection
    backend = args.vector_backend or config.vector.backend
    manifest_path = (
        Path(args.manifest).expanduser()
        if args.manifest
        else config.paths.data / "vector_db_manifest.json"
    )

    code, summary = run_store(
        embeddings_path=embeddings_path,
        store_path=store_path,
        collection=collection,
        backend=backend,
        manifest_path=manifest_path,
        expected_dimension=args.dimension,
        dry_run=args.dry_run,
        prune=not args.no_prune,
    )
    if "error" in summary:
        print(f"error: {summary['error']}", file=sys.stderr)
    else:
        print(json.dumps(summary, indent=2))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
