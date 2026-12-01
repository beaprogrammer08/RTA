from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .chunk_documents import chunk_documents, read_documents, write_chunks_jsonl
from .clients.fetcher import HttpSourceFetcher
from .config import AppConfig, ChunkConfig, load_config
from .embed_chunks import run_embedding
from .generate import run_generation
from .load_documents import load_documents, write_documents_jsonl
from .retrieval import run_retrieval
from .scrape import (
    DEFAULT_SOURCES_FILE,
    collect_urls,
    extract_source_types,
    scrape_urls,
)
from .store_vector_db import run_store

PIPELINE_STAGES = [
    "create_directory",
    "scrape_documents",
    "load_documents",
    "chunk_documents",
    "embed_chunks",
    "store_in_vector_db",
    "retrieve_and_render_ui",
    "generate_pulse_and_explainer",
    "validate_guardrails",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="review-to-action",
        description="Weekly Product Pulse + Fee Explainer workflow (Milestone 5).",
    )
    parser.add_argument(
        "--reviews",
        metavar="PATH",
        help="Path to the reviews CSV (default: data/reviews_sample.csv).",
    )
    parser.add_argument(
        "--out",
        metavar="DIR",
        help="Override the outputs directory.",
    )
    parser.add_argument(
        "--scrape",
        action="store_true",
        help="Fetch only the explicitly shared source URLs (no crawling or link-following).",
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
    parser.add_argument(
        "--raw-out",
        metavar="DIR",
        help="Override data/raw for --scrape.",
    )
    parser.add_argument(
        "--load",
        action="store_true",
        help="Load scraped documents from the manifest into documents.jsonl (no fetching).",
    )
    parser.add_argument(
        "--manifest",
        metavar="PATH",
        help="Scrape manifest for --load (default: data/raw/manifest.json).",
    )
    parser.add_argument(
        "--raw-dir",
        metavar="DIR",
        help="Base directory for relative file paths in the manifest.",
    )
    parser.add_argument(
        "--loaded-out",
        metavar="PATH",
        help="Output JSONL for --load (default: data/loaded/documents.jsonl).",
    )
    parser.add_argument(
        "--chunk",
        action="store_true",
        help="Split loaded documents into overlapping, metadata-tagged chunks.",
    )
    parser.add_argument(
        "--documents",
        metavar="PATH",
        help="Loaded documents JSONL for --chunk (default: data/loaded/documents.jsonl).",
    )
    parser.add_argument(
        "--chunks-out",
        metavar="PATH",
        help="Output chunks JSONL for --chunk (default: data/chunks.jsonl).",
    )
    parser.add_argument("--size-tokens", type=int, help="Target chunk size in tokens.")
    parser.add_argument("--overlap-tokens", type=int, help="Chunk overlap in tokens.")
    parser.add_argument("--min-chars", type=int, help="Minimum chunk length in characters.")
    parser.add_argument(
        "--embed",
        action="store_true",
        help="Embed chunks into vectors for the vector store (no network required).",
    )
    parser.add_argument(
        "--chunks",
        metavar="PATH",
        help="Chunks JSONL for --embed (default: data/chunks.jsonl).",
    )
    parser.add_argument(
        "--embeddings-out",
        metavar="PATH",
        help="Output embeddings JSONL for --embed (default: data/embeddings.jsonl).",
    )
    parser.add_argument(
        "--embeddings-manifest",
        metavar="PATH",
        help="Embedding manifest for --embed (default: data/embeddings_manifest.json).",
    )
    parser.add_argument(
        "--embedding-backend",
        metavar="NAME",
        help="Embedding backend for --embed: auto, hashing, sentence-transformers (default: auto).",
    )
    parser.add_argument(
        "--embedding-model",
        metavar="NAME",
        help="Embedding model name for --embed.",
    )
    parser.add_argument(
        "--embedding-dim",
        type=int,
        help="Hashing embedding dimension for --embed.",
    )
    parser.add_argument(
        "--embedding-batch-size",
        type=int,
        help="Embedding batch size for --embed.",
    )
    parser.add_argument(
        "--store",
        action="store_true",
        help="Store embeddings in the persistent vector DB and verify the index.",
    )
    parser.add_argument(
        "--embeddings",
        metavar="PATH",
        help="Embeddings JSONL for --store (default: data/embeddings.jsonl).",
    )
    parser.add_argument(
        "--vector-db",
        metavar="PATH",
        help="Vector DB path for --store (default: data/vector_db).",
    )
    parser.add_argument(
        "--vector-collection",
        metavar="NAME",
        help="Vector collection for --store (default: fee_sources).",
    )
    parser.add_argument(
        "--vector-backend",
        metavar="NAME",
        help="Vector backend for --store: auto, local, chroma (default: auto).",
    )
    parser.add_argument(
        "--vector-manifest",
        metavar="PATH",
        help="Vector DB manifest for --store (default: data/vector_db_manifest.json).",
    )
    parser.add_argument(
        "--vector-dimension",
        type=int,
        help="Expected embedding dimension for --store.",
    )
    parser.add_argument(
        "--no-prune",
        action="store_true",
        help="Keep stale chunk ids in the vector DB instead of deleting them.",
    )
    parser.add_argument(
        "--retrieve",
        action="store_true",
        help="Retrieve grounded official context for the fee explainer.",
    )
    parser.add_argument(
        "--insights",
        metavar="PATH",
        help="insights.json for --retrieve (default: outputs/insights.json).",
    )
    parser.add_argument(
        "--query",
        metavar="TEXT",
        help="Explicit retrieval query for --retrieve (overrides insights query).",
    )
    parser.add_argument(
        "--retrieval-out",
        metavar="PATH",
        help="Retrieval output for --retrieve (default: outputs/retrieval_context.json).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        help="Number of chunks to retrieve for --retrieve.",
    )
    parser.add_argument(
        "--min-official-sources",
        type=int,
        help="Minimum distinct official sources required for --retrieve.",
    )
    parser.add_argument(
        "--official-only",
        action="store_true",
        help="Only consider chunks marked as official sources for --retrieve.",
    )
    parser.add_argument(
        "--generate",
        action="store_true",
        help="Generate the weekly pulse and grounded fee explainer.",
    )
    parser.add_argument(
        "--pulse-out",
        metavar="PATH",
        help="Pulse markdown output for --generate (default: outputs/weekly_pulse.md).",
    )
    parser.add_argument(
        "--explainer-out",
        metavar="PATH",
        help="Explainer markdown output for --generate (default: outputs/fee_explainer.md).",
    )
    parser.add_argument(
        "--generation-manifest",
        metavar="PATH",
        help="Generation manifest for --generate (default: outputs/generation_manifest.json).",
    )
    parser.add_argument(
        "--allow-private",
        action="store_true",
        help="Allow localhost/private URLs (testing only).",
    )
    parser.add_argument("--timeout", type=float, metavar="SECONDS", help="HTTP timeout override.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved config and planned stages without running the pipeline.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version="review-to-action 0.1.0",
    )
    return parser


def _run_scrape(args: argparse.Namespace, config: AppConfig) -> int:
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
    raw_dir = Path(args.raw_out).expanduser() if args.raw_out else config.paths.raw
    sources_label = args.sources or (
        str(DEFAULT_SOURCES_FILE) if DEFAULT_SOURCES_FILE.exists() else ""
    )
    source_types: dict[str, str] = {}
    if sources_label:
        sources_path = Path(sources_label).expanduser()
        if sources_path.exists():
            source_types = extract_source_types(
                sources_path.read_text(encoding="utf-8")
            )
    summary = scrape_urls(
        urls,
        fetcher=fetcher,
        raw_dir=raw_dir,
        sources_file=sources_label,
        source_types=source_types,
    )
    print(json.dumps(summary.as_dict(), indent=2))
    return 0 if summary.failed == 0 else 1


def _run_load(args: argparse.Namespace, config: AppConfig) -> int:
    manifest = (
        Path(args.manifest).expanduser()
        if args.manifest
        else config.paths.raw / "manifest.json"
    )
    output = (
        Path(args.loaded_out).expanduser()
        if args.loaded_out
        else config.paths.loaded / "documents.jsonl"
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


def _run_chunk(args: argparse.Namespace, config: AppConfig) -> int:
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
    output = Path(args.chunks_out).expanduser() if args.chunks_out else config.paths.data / "chunks.jsonl"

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


def _run_embed(args: argparse.Namespace, config: AppConfig) -> int:
    model = config.model
    backend = args.embedding_backend or model.embedding_backend
    model_name = args.embedding_model or model.embedding_model
    dimension = (
        args.embedding_dim
        if args.embedding_dim is not None
        else model.embedding_dim
    )
    batch_size = (
        args.embedding_batch_size
        if args.embedding_batch_size is not None
        else model.embedding_batch_size
    )

    chunks_path = (
        Path(args.chunks).expanduser()
        if args.chunks
        else config.paths.data / "chunks.jsonl"
    )
    output = (
        Path(args.embeddings_out).expanduser()
        if args.embeddings_out
        else config.paths.data / "embeddings.jsonl"
    )
    manifest = (
        Path(args.embeddings_manifest).expanduser()
        if args.embeddings_manifest
        else config.paths.data / "embeddings_manifest.json"
    )

    code, summary = run_embedding(
        chunks_path=chunks_path,
        output_path=output,
        manifest_path=manifest,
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


def _run_store(args: argparse.Namespace, config: AppConfig) -> int:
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
        Path(args.vector_manifest).expanduser()
        if args.vector_manifest
        else config.paths.data / "vector_db_manifest.json"
    )

    code, summary = run_store(
        embeddings_path=embeddings_path,
        store_path=store_path,
        collection=collection,
        backend=backend,
        manifest_path=manifest_path,
        expected_dimension=args.vector_dimension,
        dry_run=args.dry_run,
        prune=not args.no_prune,
    )
    if "error" in summary:
        print(f"error: {summary['error']}", file=sys.stderr)
    else:
        print(json.dumps(summary, indent=2))
    return code


def _run_retrieve(args: argparse.Namespace, config: AppConfig) -> int:
    model = config.model
    if args.insights:
        insights_path: Path | None = Path(args.insights).expanduser()
    elif args.query:
        insights_path = None
    else:
        insights_path = config.paths.outputs / "insights.json"

    store_path = (
        Path(args.vector_db).expanduser()
        if args.vector_db
        else config.vector.resolved_path(config.paths)
    )
    collection = args.vector_collection or config.vector.collection
    vector_backend = args.vector_backend or config.vector.backend
    embedding_backend = args.embedding_backend or model.embedding_backend
    embedding_model = args.embedding_model or model.embedding_model
    embedding_dimension = (
        args.embedding_dim
        if args.embedding_dim is not None
        else model.embedding_dim
    )
    embedding_batch_size = (
        args.embedding_batch_size
        if args.embedding_batch_size is not None
        else model.embedding_batch_size
    )
    top_k = args.top_k if args.top_k is not None else config.retrieval.top_k
    min_official_sources = (
        args.min_official_sources
        if args.min_official_sources is not None
        else config.retrieval.min_official_sources
    )
    output = (
        Path(args.retrieval_out).expanduser()
        if args.retrieval_out
        else config.paths.outputs / "retrieval_context.json"
    )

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
        output_path=output,
        official_only=args.official_only,
        dry_run=args.dry_run,
    )
    if "error" in summary:
        print(f"error: {summary['error']}", file=sys.stderr)
    else:
        print(json.dumps(summary, indent=2))
    return code


def _run_generate(args: argparse.Namespace, config: AppConfig) -> int:
    insights_path = (
        Path(args.insights).expanduser()
        if args.insights
        else config.paths.outputs / "insights.json"
    )
    retrieval_path = (
        Path(args.retrieval_out).expanduser()
        if args.retrieval_out
        else config.paths.outputs / "retrieval_context.json"
    )
    pulse_path = (
        Path(args.pulse_out).expanduser()
        if args.pulse_out
        else config.paths.outputs / "weekly_pulse.md"
    )
    explainer_path = (
        Path(args.explainer_out).expanduser()
        if args.explainer_out
        else config.paths.outputs / "fee_explainer.md"
    )
    manifest_path = (
        Path(args.generation_manifest).expanduser()
        if args.generation_manifest
        else config.paths.outputs / "generation_manifest.json"
    )

    code, summary = run_generation(
        insights_path=insights_path,
        retrieval_path=retrieval_path,
        pulse_path=pulse_path,
        explainer_path=explainer_path,
        manifest_path=manifest_path,
        dry_run=args.dry_run,
    )
    if "error" in summary:
        print(f"error: {summary['error']}", file=sys.stderr)
    else:
        print(json.dumps(summary, indent=2))
    return code


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(
        reviews_csv=args.reviews,
        out_dir=args.out,
        dry_run=args.dry_run,
    )
    config.ensure_directories()

    if (
        args.scrape
        or args.load
        or args.chunk
        or args.embed
        or args.store
        or args.retrieve
        or args.generate
    ):
        codes: list[int] = []
        if args.scrape:
            codes.append(_run_scrape(args, config))
        if args.load:
            codes.append(_run_load(args, config))
        if args.chunk:
            codes.append(_run_chunk(args, config))
        if args.embed:
            codes.append(_run_embed(args, config))
        if args.store:
            codes.append(_run_store(args, config))
        if args.retrieve:
            codes.append(_run_retrieve(args, config))
        if args.generate:
            codes.append(_run_generate(args, config))
        return max(codes)

    payload = config.as_dict()
    payload["planned_stages"] = PIPELINE_STAGES

    if config.dry_run:
        print(json.dumps(payload, indent=2))
        return 0

    print(
        json.dumps(
            {
                "status": "scaffold",
                "reviews_csv": str(config.reviews_csv),
                "outputs": str(config.paths.outputs),
                "planned_stages": PIPELINE_STAGES,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
