from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .clients.vector_store import (
    VectorMatch,
    VectorStore,
    get_vector_store,
    validate_embedding,
)
from .config import load_config
from .embed_chunks import Embedder, get_embedder

_OFFICIAL_SOURCE_TYPES = {
    "official",
    "regulator",
    "fund house",
    "fund-house",
    "help center",
    "help centre",
    "help-center",
    "help-centre",
    "product help",
    "product-help",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _normalize_source_type(value: Any) -> str:
    text = str(value or "").strip().lower()
    return re.sub(r"[_\s]+", "-", text)


def is_official_source(metadata: dict[str, Any]) -> bool:
    source_type = _normalize_source_type(metadata.get("source_type"))
    if source_type in _OFFICIAL_SOURCE_TYPES:
        return True
    official = metadata.get("official")
    if isinstance(official, bool):
        return official
    if isinstance(official, str):
        return official.strip().lower() in {"true", "1", "yes", "official"}
    return False


def build_query(
    fee_issue: dict[str, Any] | str | None,
    top_themes: list[str] | None = None,
    extra_terms: list[str] | None = None,
) -> str:
    parts: list[str] = []
    if isinstance(fee_issue, dict):
        for key in ("name", "confusion_summary"):
            value = fee_issue.get(key)
            if isinstance(value, str) and value.strip():
                parts.append(value.strip())
    elif isinstance(fee_issue, str) and fee_issue.strip():
        parts.append(fee_issue.strip())

    for value in top_themes or []:
        if value and str(value).strip():
            parts.append(str(value).strip())
    for value in extra_terms or []:
        if value and str(value).strip():
            parts.append(str(value).strip())

    seen: set[str] = set()
    ordered: list[str] = []
    for part in parts:
        key = part.casefold()
        if key not in seen:
            seen.add(key)
            ordered.append(part)
    return " ".join(ordered)


def extract_fee_issue(insights: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(insights, dict):
        return None
    fee_issue = insights.get("fee_issue")
    if not isinstance(fee_issue, dict):
        return None
    name = str(fee_issue.get("name") or "").strip()
    if not name:
        return None
    return fee_issue


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    text: str
    source_url: str
    title: str
    score: float
    metadata: dict[str, Any]
    official: bool

    @property
    def citation(self) -> str:
        if self.title and self.source_url:
            return f"{self.title} — {self.source_url}"
        return self.title or self.source_url

    def as_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "source_url": self.source_url,
            "title": self.title,
            "score": self.score,
            "official": self.official,
            "citation": self.citation,
            "metadata": self.metadata,
        }


@dataclass
class RetrievalResult:
    query: str
    fee_issue_name: str | None
    top_k: int
    min_official_sources: int
    retrieved: list[RetrievedChunk] = field(default_factory=list)
    official_sources: list[dict[str, str]] = field(default_factory=list)
    candidate_count: int = 0
    status: str = "ok"
    warnings: list[str] = field(default_factory=list)

    @property
    def sufficient(self) -> bool:
        return self.status == "ok"

    def as_dict(self) -> dict[str, Any]:
        source_urls = [chunk.source_url for chunk in self.retrieved if chunk.source_url]
        return {
            "generated_at": _utc_now(),
            "query": self.query,
            "fee_issue": self.fee_issue_name,
            "top_k": self.top_k,
            "min_official_sources": self.min_official_sources,
            "candidate_count": self.candidate_count,
            "retrieved_count": len(self.retrieved),
            "distinct_source_count": len(set(source_urls)),
            "official_source_count": len(self.official_sources),
            "official_sources": self.official_sources,
            "sufficient": self.sufficient,
            "status": self.status,
            "warnings": self.warnings,
            "chunks": [chunk.as_dict() for chunk in self.retrieved],
        }


def _source_url(metadata: dict[str, Any]) -> str:
    return str(metadata.get("source_url") or "").strip()


def _title(metadata: dict[str, Any]) -> str:
    return str(metadata.get("title") or "").strip()


def _to_chunk(match: VectorMatch) -> RetrievedChunk:
    metadata = dict(match.metadata or {})
    source_url = _source_url(metadata)
    return RetrievedChunk(
        chunk_id=match.id,
        text=match.document,
        source_url=source_url,
        title=_title(metadata),
        score=float(match.score),
        metadata=metadata,
        official=is_official_source(metadata) and bool(source_url),
    )


def _dedupe_by_source(matches: list[VectorMatch]) -> list[VectorMatch]:
    seen: set[str] = set()
    deduped: list[VectorMatch] = []
    for match in matches:
        source_url = _source_url(match.metadata or {})
        key = source_url or f"chunk:{match.id}"
        if key in seen:
            continue
        seen.add(key)
        deduped.append(match)
    return deduped


def _official_urls(chunks: list[RetrievedChunk]) -> list[str]:
    urls: list[str] = []
    seen: set[str] = set()
    for chunk in chunks:
        if chunk.official and chunk.source_url not in seen:
            seen.add(chunk.source_url)
            urls.append(chunk.source_url)
    return urls


def retrieve_context(
    store: VectorStore,
    embedder: Embedder,
    query: str,
    *,
    fee_issue_name: str | None = None,
    top_k: int = 6,
    min_official_sources: int = 2,
    official_only: bool = False,
) -> RetrievalResult:
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if min_official_sources <= 0:
        raise ValueError("min_official_sources must be positive")
    if min_official_sources > top_k:
        raise ValueError("min_official_sources must be <= top_k")

    cleaned_query = query.strip()
    if not cleaned_query:
        raise ValueError("query must not be empty")

    result = RetrievalResult(
        query=cleaned_query,
        fee_issue_name=fee_issue_name,
        top_k=top_k,
        min_official_sources=min_official_sources,
    )

    count = store.count()
    if count == 0:
        result.status = "empty_store"
        result.warnings.append("vector store is empty; explainer is blocked")
        return result

    vectors = embedder.embed([cleaned_query])
    if len(vectors) != 1:
        raise ValueError(
            f"embedder returned {len(vectors)} vectors for 1 query"
        )
    query_vector = validate_embedding(vectors[0])

    candidate_k = min(count, top_k * 3)
    matches = store.query(query_vector, candidate_k)
    if official_only:
        matches = [
            match
            for match in matches
            if is_official_source(match.metadata or {})
        ]
    result.candidate_count = len(matches)

    if not matches:
        result.status = "no_results"
        result.warnings.append("no matching chunks found; explainer is blocked")
        return result

    for match in matches:
        metadata = match.metadata or {}
        if is_official_source(metadata) and not _source_url(metadata):
            result.warnings.append(
                f"chunk {match.id} is marked official but has no source_url"
            )

    deduped = _dedupe_by_source(matches)
    official_candidates = [
        match
        for match in deduped
        if is_official_source(match.metadata or {})
        and bool(_source_url(match.metadata or {}))
    ]
    official_candidate_urls: list[str] = []
    for match in official_candidates:
        url = _source_url(match.metadata or {})
        if url not in official_candidate_urls:
            official_candidate_urls.append(url)

    if len(official_candidate_urls) < min_official_sources:
        selected = deduped[:top_k]
        result.status = "insufficient_official_sources"
        result.warnings.append(
            f"found {len(official_candidate_urls)} official source(s), "
            f"need at least {min_official_sources}; explainer is blocked"
        )
    else:
        required: list[VectorMatch] = []
        required_urls: set[str] = set()
        for match in official_candidates:
            url = _source_url(match.metadata or {})
            if url in required_urls:
                continue
            required.append(match)
            required_urls.add(url)
            if len(required) >= min_official_sources:
                break

        required_ids = {match.id for match in required}
        remaining = [match for match in deduped if match.id not in required_ids]
        selected = required + remaining[: max(0, top_k - len(required))]
        selected.sort(key=lambda match: (-float(match.score), match.id))
        result.status = "ok"

    result.retrieved = [_to_chunk(match) for match in selected]

    for chunk in result.retrieved:
        if not chunk.official or not chunk.source_url:
            continue
        if any(item["source_url"] == chunk.source_url for item in result.official_sources):
            continue
        result.official_sources.append(
            {"title": chunk.title, "source_url": chunk.source_url}
        )

    if len(result.official_sources) < min_official_sources and result.status == "ok":
        result.status = "insufficient_official_sources"
        result.warnings.append(
            f"retrieved context has {len(result.official_sources)} official source(s), "
            f"need at least {min_official_sources}; explainer is blocked"
        )

    return result


def retrieve_from_insights(
    insights: dict[str, Any],
    store: VectorStore,
    embedder: Embedder,
    *,
    top_k: int = 6,
    min_official_sources: int = 2,
    query_override: str | None = None,
    official_only: bool = False,
) -> RetrievalResult:
    fee_issue = extract_fee_issue(insights)
    override = (query_override or "").strip()
    if fee_issue is None and not override:
        return RetrievalResult(
            query="",
            fee_issue_name=None,
            top_k=top_k,
            min_official_sources=min_official_sources,
            status="no_fee_issue",
            warnings=[
                "no dominant fee confusion; explainer is skipped"
            ],
        )

    top_themes = insights.get("top_themes") if isinstance(insights, dict) else None
    if override:
        query = override
    else:
        query = build_query(fee_issue, top_themes)

    fee_name = None
    if fee_issue is not None:
        fee_name = str(fee_issue.get("name") or "").strip() or None

    return retrieve_context(
        store,
        embedder,
        query,
        fee_issue_name=fee_name,
        top_k=top_k,
        min_official_sources=min_official_sources,
        official_only=official_only,
    )


def read_insights(path: str | Path) -> dict[str, Any]:
    source = Path(path).expanduser()
    if not source.exists():
        raise FileNotFoundError(f"insights file not found: {source}")
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid insights JSON in {source}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"insights file {source} is not a JSON object")
    return data


def write_retrieval(result: dict[str, Any], output_path: str | Path) -> Path:
    target = Path(output_path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    tmp.replace(target)
    return target


def run_retrieval(
    *,
    insights_path: str | Path | None,
    query_override: str | None,
    store_path: str | Path,
    collection: str,
    vector_backend: str,
    embedding_backend: str,
    embedding_model: str,
    embedding_dimension: int,
    embedding_batch_size: int,
    top_k: int,
    min_official_sources: int,
    output_path: str | Path,
    official_only: bool = False,
    dry_run: bool = False,
) -> tuple[int, dict[str, Any]]:
    insights: dict[str, Any] | None = None
    if insights_path is not None:
        try:
            insights = read_insights(insights_path)
        except (FileNotFoundError, ValueError) as exc:
            return 2, {"error": str(exc)}

    override = (query_override or "").strip()
    if insights is None and not override:
        return 2, {"error": "provide --insights or --query"}

    fee_issue = extract_fee_issue(insights) if insights is not None else None
    top_themes = insights.get("top_themes") if isinstance(insights, dict) else None
    fee_name = (
        str(fee_issue.get("name") or "").strip() or None
        if fee_issue is not None
        else None
    )
    query = override or build_query(fee_issue, top_themes)

    if dry_run:
        summary = {
            "generated_at": _utc_now(),
            "query": query,
            "fee_issue": fee_name,
            "top_k": top_k,
            "min_official_sources": min_official_sources,
            "official_only": official_only,
            "store_path": str(store_path),
            "collection": collection,
            "vector_backend": vector_backend,
            "embedding_backend": embedding_backend,
            "embedding_model": embedding_model,
            "embedding_dimension": embedding_dimension,
            "dry_run": True,
            "output": "",
        }
        return (0 if query else 1), summary

    if insights is not None and fee_issue is None and not override:
        result = RetrievalResult(
            query="",
            fee_issue_name=None,
            top_k=top_k,
            min_official_sources=min_official_sources,
            status="no_fee_issue",
            warnings=["no dominant fee confusion; explainer is skipped"],
        )
        summary = result.as_dict()
        summary["dry_run"] = False
        summary["output"] = str(output_path)
        write_retrieval(summary, output_path)
        return 1, summary

    try:
        embedder, embed_warning = get_embedder(
            embedding_backend,
            embedding_model,
            embedding_dimension,
            embedding_batch_size,
        )
    except (ValueError, RuntimeError) as exc:
        return 2, {"error": str(exc)}

    try:
        store, store_warning = get_vector_store(
            vector_backend,
            store_path,
            collection,
        )
    except (ValueError, RuntimeError, OSError) as exc:
        return 2, {"error": str(exc)}

    try:
        if insights is not None:
            result = retrieve_from_insights(
                insights,
                store,
                embedder,
                top_k=top_k,
                min_official_sources=min_official_sources,
                query_override=override or None,
                official_only=official_only,
            )
        else:
            result = retrieve_context(
                store,
                embedder,
                query,
                fee_issue_name=fee_name,
                top_k=top_k,
                min_official_sources=min_official_sources,
                official_only=official_only,
            )
    except (ValueError, OSError) as exc:
        return 2, {"error": str(exc)}

    if embed_warning:
        result.warnings.append(embed_warning)
    if store_warning:
        result.warnings.append(store_warning)

    summary = result.as_dict()
    summary["dry_run"] = False
    summary["output"] = str(output_path)
    write_retrieval(summary, output_path)
    return (0 if result.sufficient else 1), summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="review-to-action-retrieve",
        description="Retrieve grounded official context for the fee explainer.",
    )
    parser.add_argument(
        "--insights",
        metavar="PATH",
        help="insights.json containing fee_issue and top_themes.",
    )
    parser.add_argument(
        "--query",
        metavar="TEXT",
        help="Explicit retrieval query (overrides the insights-derived query).",
    )
    parser.add_argument(
        "--vector-db",
        metavar="PATH",
        help="Vector DB path (default: data/vector_db).",
    )
    parser.add_argument(
        "--vector-collection",
        metavar="NAME",
        help="Vector collection (default: fee_sources).",
    )
    parser.add_argument(
        "--vector-backend",
        metavar="NAME",
        help="Vector backend: auto, local, chroma (default: auto).",
    )
    parser.add_argument(
        "--embedding-backend",
        metavar="NAME",
        help="Embedding backend: auto, hashing, sentence-transformers (default: auto).",
    )
    parser.add_argument("--embedding-model", metavar="NAME", help="Embedding model name.")
    parser.add_argument(
        "--embedding-dim", type=int, help="Hashing embedding dimension."
    )
    parser.add_argument(
        "--embedding-batch-size", type=int, help="Embedding batch size."
    )
    parser.add_argument("--top-k", type=int, help="Number of chunks to retrieve.")
    parser.add_argument(
        "--min-official-sources",
        type=int,
        help="Minimum distinct official sources required.",
    )
    parser.add_argument(
        "--out",
        metavar="PATH",
        help="Output retrieval JSON (default: outputs/retrieval_context.json).",
    )
    parser.add_argument(
        "--official-only",
        action="store_true",
        help="Only consider chunks marked as official sources.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the retrieval query without loading the store or embedding.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config()

    store_path = (
        Path(args.vector_db).expanduser()
        if args.vector_db
        else config.vector.resolved_path(config.paths)
    )
    collection = args.vector_collection or config.vector.collection
    vector_backend = args.vector_backend or config.vector.backend
    embedding_backend = args.embedding_backend or config.model.embedding_backend
    embedding_model = args.embedding_model or config.model.embedding_model
    embedding_dimension = (
        args.embedding_dim
        if args.embedding_dim is not None
        else config.model.embedding_dim
    )
    embedding_batch_size = (
        args.embedding_batch_size
        if args.embedding_batch_size is not None
        else config.model.embedding_batch_size
    )
    top_k = args.top_k if args.top_k is not None else config.retrieval.top_k
    min_official_sources = (
        args.min_official_sources
        if args.min_official_sources is not None
        else config.retrieval.min_official_sources
    )
    output_path = (
        Path(args.out).expanduser()
        if args.out
        else config.paths.outputs / "retrieval_context.json"
    )
    if args.insights:
        insights_path: Path | None = Path(args.insights).expanduser()
    elif args.query:
        insights_path = None
    else:
        insights_path = config.paths.outputs / "insights.json"

    code, summary = run_retrieval(
        insights_path=insights_path,
        query_override=args.query,
        store_path=store_path,
        collection=collection,
        vector_backend=vector_backend,
        embedding_backend=embedding_backend,
        embedding_model=embedding_model,
        embedding_dimension=embedding_dimension,
        embedding_batch_size=embedding_batch_size,
        top_k=top_k,
        min_official_sources=min_official_sources,
        output_path=output_path,
        official_only=args.official_only,
        dry_run=args.dry_run,
    )
    if "error" in summary:
        print(f"error: {summary['error']}", file=sys.stderr)
    else:
        print(json.dumps(summary, indent=2))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
