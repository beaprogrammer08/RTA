from __future__ import annotations

import argparse
import csv
import json
import mimetypes
import sys
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .chunk_documents import chunk_documents, read_documents, write_chunks_jsonl
from .clients.fetcher import HttpSourceFetcher
from .clients.vector_store import LocalVectorStore
from .config import PROJECT_ROOT, AppConfig, load_config
from .embed_chunks import run_embedding
from .generate import run_generation
from .load_documents import Document, load_documents, write_documents_jsonl
from .retrieval import run_retrieval
from .scrape import (
    collect_urls,
    extract_source_types,
    extract_urls,
    scrape_urls,
)
from .store_vector_db import run_store
from .feedback import submit_feedback
from .workflow import approval_state, submit_approval

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
DEFAULT_STATIC_DIR = PROJECT_ROOT / "web"
SUPPORTED_STAGES = {
    "scrape",
    "load",
    "chunk",
    "embed",
    "store",
    "retrieve",
    "generate",
    "demo",
}
MAX_REQUEST_BYTES = 64_000


class DemoConflictError(RuntimeError):
    pass


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)
    return path


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _read_text(path: Path, *, limit: int = 200_000) -> str | None:
    if not path.exists():
        return None
    try:
        return path.read_text(encoding="utf-8")[:limit]
    except OSError:
        return None


def _jsonl_count(path: Path) -> int:
    if not path.exists():
        return 0
    count = 0
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    count += 1
    except OSError:
        return 0
    return count


def _artifact(path: Path) -> dict[str, Any]:
    payload: dict[str, Any] = {"path": str(path), "exists": path.exists()}
    if path.exists():
        try:
            stat = path.stat()
            payload["size_bytes"] = stat.st_size
            payload["modified"] = datetime.fromtimestamp(
                stat.st_mtime, tz=timezone.utc
            ).replace(microsecond=0).isoformat()
        except OSError:
            pass
    return payload


def _demo_documents() -> list[Document]:
    sources = [
        (
            "demo-exit-load",
            "https://demo.example/official/exit-load",
            "Demo official: exit load and redemption fees",
            (
                "Exit load is a fee charged by the fund house when an investor "
                "redeems mutual fund units before the specified holding period. "
                "For this demo scheme, an exit load of 1.00% applies if units are "
                "redeemed within 12 months from the date of allotment. No exit load "
                "applies after 12 months. The exit load is deducted from the "
                "redemption proceeds before the amount is paid to the investor. "
                "The applicable exit load is disclosed in the scheme information "
                "document and the key information memorandum."
            ),
        ),
        (
            "demo-fee-schedule",
            "https://demo.example/official/fee-schedule",
            "Demo official: scheme fee schedule",
            (
                "Scheme fee schedule (demo): exit load is 1.00% for redemptions "
                "within 12 months and nil after 12 months. The fee is calculated "
                "on the redemption amount, not on the purchase amount. Stamp duty "
                "and taxes may apply separately. The fund house updates the fee "
                "schedule when the scheme information document changes. Investors "
                "should check the applicable NAV and exit load before placing a "
                "redemption request."
            ),
        ),
        (
            "demo-redemption",
            "https://demo.example/official/redemption-process",
            "Demo official: redemption process and timelines",
            (
                "Redemption requests are processed on business days. When a "
                "redemption is submitted, the fund house applies the exit load "
                "applicable on the date the request is received, subject to "
                "cut-off rules. The exit load and applicable taxes are deducted "
                "from the redemption proceeds. The remaining amount is credited "
                "to the investor's bank account within the disclosed payout "
                "timeline."
            ),
        ),
        (
            "demo-help-center",
            "https://demo.example/help/exit-load",
            "Demo help center: why was I charged an exit load?",
            (
                "An exit load may apply when units are redeemed before the "
                "holding period ends. Check the scheme information document for "
                "the exit load percentage and holding period. The charge is "
                "deducted from redemption proceeds. If the redemption was after "
                "the holding period, contact support with the transaction details "
                "and the applicable scheme name."
            ),
        ),
        (
            "demo-community",
            "https://demo.example/community/exit-load",
            "Demo community discussion: exit load deductions",
            (
                "User discussion: I redeemed my units after 10 months and noticed "
                "a deduction. Other users said the scheme charges an exit load "
                "within one year. Some said the fee depends on the scheme. This is "
                "a demonstration source, not an official policy page. Always verify "
                "the fee with the official scheme documents before acting."
            ),
        ),
    ]

    documents: list[Document] = []
    for doc_id, url, title, text in sources:
        if "help" in url:
            source_type = "help-center"
        elif "community" in url:
            source_type = "community"
        else:
            source_type = "official"
        documents.append(
            Document(
                doc_id=doc_id,
                text=text,
                source_url=url,
                final_url=url,
                title=title,
                source_type=source_type,
                content_type="text/plain",
                fetched_at=_utc_now(),
                content_hash=f"demo:{source_type}",
                path=f"{url}#demo",
            )
        )
    return documents


def _demo_insights() -> dict[str, Any]:
    return {
        "generated_at": _utc_now(),
        "demo": True,
        "demo_note": (
            "Sample data for the local UI demo. Quotes and review metrics are "
            "illustrative, not analysis of real customer reviews."
        ),
        "review_window": {
            "start": "2025-09-01",
            "end": "2025-10-31",
            "count": 128,
        },
        "themes": [
            {
                "label": "Exit-load clarity",
                "description": "Customers are surprised by deductions on redemption.",
                "review_count": 42,
                "share": 0.33,
                "avg_rating": 2.1,
            },
            {
                "label": "Redemption timeline",
                "description": "Customers want clarity on when money will arrive.",
                "review_count": 27,
                "share": 0.21,
                "avg_rating": 2.8,
            },
            {
                "label": "Support response",
                "description": "Customers want consistent explanations from support.",
                "review_count": 19,
                "share": 0.15,
                "avg_rating": 3.1,
            },
        ],
        "top_themes": [
            "Exit-load clarity",
            "Redemption timeline",
            "Support response",
        ],
        "quotes": [
            {
                "theme": "Exit-load clarity",
                "text": "I redeemed after ten months and was surprised by the exit load deduction.",
                "date": "2025-10-12",
                "rating": 1,
            },
            {
                "theme": "Redemption timeline",
                "text": "The money arrived later than I expected and I could not find a clear timeline.",
                "date": "2025-10-08",
                "rating": 2,
            },
            {
                "theme": "Support response",
                "text": "Support explained the charge differently each time I asked about it.",
                "date": "2025-09-29",
                "rating": 2,
            },
        ],
        "fee_issue": {
            "name": "Exit load misunderstanding",
            "confusion_summary": (
                "Investors expect no deduction after a few months, but the scheme "
                "applies a 1% exit load within 12 months."
            ),
            "mention_count": 42,
            "evidence_quotes": [
                "I redeemed after ten months and was surprised by the exit load deduction.",
                "The app did not show the exit load before I confirmed the redemption.",
                "Support said the charge applies for one year, but the fee was not obvious.",
            ],
        },
    }


def seed_demo(config: AppConfig, *, force: bool = False) -> dict[str, Any]:
    insights_path = config.paths.outputs / "insights.json"
    existing = _read_json(insights_path)
    if (
        existing is not None
        and not existing.get("demo")
        and not force
    ):
        raise DemoConflictError(
            "outputs/insights.json contains non-demo data; pass force to overwrite"
        )

    config.ensure_directories()
    documents_path = config.paths.loaded / "documents.jsonl"
    documents = _demo_documents()
    write_documents_jsonl(documents, documents_path)

    chunk_result = chunk_documents(
        [document.as_dict() for document in documents],
        config=config.chunk,
        documents_file=str(documents_path),
    )
    chunks_path = config.paths.data / "chunks.jsonl"
    write_chunks_jsonl(chunk_result.chunks, chunks_path)

    steps: list[dict[str, Any]] = [
        {
            "stage": "demo_sources",
            "ok": True,
            "documents": len(documents),
            "chunks": len(chunk_result.chunks),
        }
    ]

    embed_code, embed_summary = run_embedding(
        chunks_path=chunks_path,
        output_path=config.paths.data / "embeddings.jsonl",
        manifest_path=config.paths.data / "embeddings_manifest.json",
        backend="hashing",
        model_name="hashing-demo",
        dimension=config.model.embedding_dim,
        batch_size=config.model.embedding_batch_size,
    )
    steps.append({"stage": "embed", "ok": embed_code == 0, "summary": embed_summary})
    if embed_code != 0:
        raise RuntimeError(embed_summary.get("error") or "demo embedding failed")

    store_path = config.vector.resolved_path(config.paths)
    store_code, store_summary = run_store(
        embeddings_path=config.paths.data / "embeddings.jsonl",
        store_path=store_path,
        collection=config.vector.collection,
        backend="local",
        manifest_path=config.paths.data / "vector_db_manifest.json",
    )
    steps.append({"stage": "store", "ok": store_code == 0, "summary": store_summary})
    if store_code != 0:
        raise RuntimeError(store_summary.get("error") or "demo vector store failed")

    _write_json(insights_path, _demo_insights())

    retrieval_path = config.paths.outputs / "retrieval_context.json"
    retrieval_code, retrieval_summary = run_retrieval(
        insights_path=insights_path,
        query_override=None,
        store_path=store_path,
        collection=config.vector.collection,
        vector_backend="local",
        embedding_backend="hashing",
        embedding_model="hashing-demo",
        embedding_dimension=config.model.embedding_dim,
        embedding_batch_size=config.model.embedding_batch_size,
        top_k=config.retrieval.top_k,
        min_official_sources=config.retrieval.min_official_sources,
        output_path=retrieval_path,
        official_only=False,
        dry_run=False,
    )
    steps.append(
        {
            "stage": "retrieve",
            "ok": retrieval_code == 0,
            "summary": retrieval_summary,
        }
    )

    pulse_path = config.paths.outputs / "weekly_pulse.md"
    explainer_path = config.paths.outputs / "fee_explainer.md"
    generation_path = config.paths.outputs / "generation_manifest.json"
    generation_code, generation_summary = run_generation(
        insights_path=insights_path,
        retrieval_path=retrieval_path,
        pulse_path=pulse_path,
        explainer_path=explainer_path,
        manifest_path=generation_path,
    )
    steps.append(
        {
            "stage": "generate",
            "ok": generation_code == 0,
            "summary": generation_summary,
        }
    )

    demo_summary = {
        "generated_at": _utc_now(),
        "demo": True,
        "status": "ok"
        if retrieval_code == 0 and generation_code == 0
        else "insufficient_grounding",
        "insights": str(insights_path),
        "retrieval": str(retrieval_path),
        "pulse": str(pulse_path),
        "explainer": str(explainer_path),
        "generation": str(generation_path),
        "steps": steps,
    }
    _write_json(config.paths.outputs / "demo_manifest.json", demo_summary)
    if retrieval_code != 0:
        raise RuntimeError(
            retrieval_summary.get("error")
            or f"demo retrieval returned status {retrieval_summary.get('status')}"
        )
    if generation_code != 0:
        raise RuntimeError(
            generation_summary.get("error")
            or f"demo generation returned status {generation_summary.get('status')}"
        )
    return demo_summary


def _run_scrape_stage(config: AppConfig) -> tuple[int, dict[str, Any]]:
    sources_file = config.paths.root / "SOURCES.md"
    try:
        urls = collect_urls(
            sources_file=sources_file if sources_file.exists() else None
        )
    except FileNotFoundError as exc:
        return 2, {"error": f"sources file not found: {exc}"}
    if not urls:
        return 2, {
            "error": (
                "no source URLs found; add official links to SOURCES.md "
                "before running scrape"
            )
        }

    fetcher = HttpSourceFetcher(
        timeout_seconds=config.scrape.timeout_seconds,
        max_bytes=config.scrape.max_bytes,
        user_agent=config.scrape.user_agent,
        allow_private=config.scrape.allow_private,
    )
    source_types = (
        extract_source_types(sources_file.read_text(encoding="utf-8"))
        if sources_file.exists()
        else {}
    )
    summary = scrape_urls(
        urls,
        fetcher=fetcher,
        raw_dir=config.paths.raw,
        sources_file=str(sources_file),
        source_types=source_types,
    )
    return (0 if summary.failed == 0 else 1), summary.as_dict()


def _run_load_stage(config: AppConfig) -> tuple[int, dict[str, Any]]:
    manifest = config.paths.raw / "manifest.json"
    try:
        result = load_documents(manifest)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        return 2, {"error": str(exc)}
    output = config.paths.loaded / "documents.jsonl"
    write_documents_jsonl(result.documents, output)
    summary = result.as_dict()
    summary["output"] = str(output)
    return (0 if result.documents else 1), summary


def _run_chunk_stage(config: AppConfig) -> tuple[int, dict[str, Any]]:
    documents_path = config.paths.loaded / "documents.jsonl"
    try:
        documents = read_documents(documents_path)
    except (FileNotFoundError, ValueError) as exc:
        return 2, {"error": str(exc)}
    result = chunk_documents(
        documents,
        config=config.chunk,
        documents_file=str(documents_path),
    )
    output = config.paths.data / "chunks.jsonl"
    write_chunks_jsonl(result.chunks, output)
    summary = result.as_dict()
    summary["output"] = str(output)
    return (0 if result.chunks else 1), summary


def _run_embed_stage(config: AppConfig) -> tuple[int, dict[str, Any]]:
    return run_embedding(
        chunks_path=config.paths.data / "chunks.jsonl",
        output_path=config.paths.data / "embeddings.jsonl",
        manifest_path=config.paths.data / "embeddings_manifest.json",
        backend=config.model.embedding_backend,
        model_name=config.model.embedding_model,
        dimension=config.model.embedding_dim,
        batch_size=config.model.embedding_batch_size,
    )


def _run_store_stage(config: AppConfig) -> tuple[int, dict[str, Any]]:
    return run_store(
        embeddings_path=config.paths.data / "embeddings.jsonl",
        store_path=config.vector.resolved_path(config.paths),
        collection=config.vector.collection,
        backend=config.vector.backend,
        manifest_path=config.paths.data / "vector_db_manifest.json",
    )


def _run_retrieve_stage(config: AppConfig) -> tuple[int, dict[str, Any]]:
    return run_retrieval(
        insights_path=config.paths.outputs / "insights.json",
        query_override=None,
        store_path=config.vector.resolved_path(config.paths),
        collection=config.vector.collection,
        vector_backend=config.vector.backend,
        embedding_backend=config.model.embedding_backend,
        embedding_model=config.model.embedding_model,
        embedding_dimension=config.model.embedding_dim,
        embedding_batch_size=config.model.embedding_batch_size,
        top_k=config.retrieval.top_k,
        min_official_sources=config.retrieval.min_official_sources,
        output_path=config.paths.outputs / "retrieval_context.json",
        official_only=False,
        dry_run=False,
    )


def _run_generate_stage(config: AppConfig) -> tuple[int, dict[str, Any]]:
    return run_generation(
        insights_path=config.paths.outputs / "insights.json",
        retrieval_path=config.paths.outputs / "retrieval_context.json",
        pulse_path=config.paths.outputs / "weekly_pulse.md",
        explainer_path=config.paths.outputs / "fee_explainer.md",
        manifest_path=config.paths.outputs / "generation_manifest.json",
    )


def run_stage(config: AppConfig, stage: str) -> tuple[int, dict[str, Any]]:
    if stage not in SUPPORTED_STAGES:
        return 2, {"error": f"unsupported stage: {stage}"}
    try:
        if stage == "demo":
            return 0, seed_demo(config)
        if stage == "scrape":
            return _run_scrape_stage(config)
        if stage == "load":
            return _run_load_stage(config)
        if stage == "chunk":
            return _run_chunk_stage(config)
        if stage == "embed":
            return _run_embed_stage(config)
        if stage == "store":
            return _run_store_stage(config)
        if stage == "generate":
            return _run_generate_stage(config)
        return _run_retrieve_stage(config)
    except DemoConflictError:
        raise
    except Exception as exc:
        return 2, {"error": f"{type(exc).__name__}: {exc}"}


def _stage(
    stage_id: str,
    label: str,
    *,
    done: bool,
    detail: str,
    implemented: bool = True,
) -> dict[str, Any]:
    return {
        "id": stage_id,
        "label": label,
        "done": done,
        "detail": detail,
        "implemented": implemented,
    }


def build_status(config: AppConfig) -> dict[str, Any]:
    warnings: list[str] = []
    outputs = config.paths.outputs
    insights_path = outputs / "insights.json"
    retrieval_path = outputs / "retrieval_context.json"
    pulse_path = outputs / "weekly_pulse.md"
    explainer_path = outputs / "fee_explainer.md"
    generation_path = outputs / "generation_manifest.json"
    insights = _read_json(insights_path)
    retrieval = _read_json(retrieval_path)
    generation = _read_json(generation_path)
    if insights_path.exists() and insights is None:
        warnings.append("outputs/insights.json exists but is not valid JSON")
    if retrieval_path.exists() and retrieval is None:
        warnings.append("outputs/retrieval_context.json exists but is not valid JSON")
    if generation_path.exists() and generation is None:
        warnings.append("outputs/generation_manifest.json exists but is not valid JSON")

    vector_path = config.vector.resolved_path(config.paths)
    vector: dict[str, Any] = {
        "path": str(vector_path),
        "exists": False,
        "count": 0,
        "dimension": None,
        "collection": config.vector.collection,
    }
    try:
        store = LocalVectorStore(vector_path, collection=config.vector.collection)
        vector.update(
            {
                "path": str(store.path),
                "exists": store.exists,
                "count": store.count(),
                "dimension": store.dimension,
            }
        )
    except (OSError, ValueError) as exc:
        warnings.append(f"could not read local vector store: {exc}")

    sources_file = config.paths.root / "SOURCES.md"
    source_urls: list[str] = []
    if sources_file.exists():
        try:
            source_urls = extract_urls(sources_file.read_text(encoding="utf-8"))
        except OSError as exc:
            warnings.append(f"could not read SOURCES.md: {exc}")

    reviews_rows = 0
    if config.reviews_csv.exists():
        try:
            with config.reviews_csv.open("r", encoding="utf-8", newline="") as handle:
                reviews_rows = max(0, sum(1 for _ in csv.DictReader(handle)))
        except (OSError, csv.Error) as exc:
            warnings.append(f"could not read reviews CSV: {exc}")

    raw_manifest = _read_json(config.paths.raw / "manifest.json")
    loaded_path = config.paths.loaded / "documents.jsonl"
    chunks_path = config.paths.data / "chunks.jsonl"
    embeddings_path = config.paths.data / "embeddings.jsonl"
    vector_manifest = config.paths.data / "vector_db_manifest.json"
    demo = bool(insights and insights.get("demo"))

    generation_status = "Not run"
    if generation:
        generation_status = str(generation.get("status") or "unknown")
        if generation_status == "ok":
            generation_status = "pulse + explainer generated"
        elif generation_status == "pulse_only":
            generation_status = "pulse generated; explainer blocked"
    elif pulse_path.exists() or explainer_path.exists():
        generation_status = "artifacts present; manifest missing"

    approval = approval_state(config)
    approval_detail = "Awaiting human decision"
    last_decision = approval.get("last_decision")
    if isinstance(last_decision, dict):
        actions = last_decision.get("actions")
        action_count = len(actions) if isinstance(actions, list) else 0
        approval_detail = f"{last_decision.get('decision')} · {action_count} action(s)"
        if approval.get("stale"):
            approval_detail += " · stale artifacts"
    elif not approval.get("available"):
        approval_detail = str(approval.get("reason") or "Generation required")

    scrape_detail = "Not run"
    if raw_manifest:
        scrape_detail = (
            f"{int(raw_manifest.get('succeeded') or 0)} fetched, "
            f"{int(raw_manifest.get('failed') or 0)} failed"
        )

    retrieval_status = "Not run"
    if retrieval:
        retrieval_status = str(retrieval.get("status") or "unknown")
        if retrieval.get("sufficient"):
            retrieval_status = "grounded"

    stages = [
        _stage(
            "scrape",
            "Scrape sources",
            done=(config.paths.raw / "manifest.json").exists(),
            detail=scrape_detail,
        ),
        _stage(
            "load",
            "Load documents",
            done=loaded_path.exists(),
            detail=f"{_jsonl_count(loaded_path)} documents",
        ),
        _stage(
            "chunk",
            "Chunk documents",
            done=chunks_path.exists(),
            detail=f"{_jsonl_count(chunks_path)} chunks",
        ),
        _stage(
            "embed",
            "Embed chunks",
            done=embeddings_path.exists(),
            detail=f"{_jsonl_count(embeddings_path)} embeddings",
        ),
        _stage(
            "store",
            "Store vectors",
            done=vector_manifest.exists() or vector["exists"],
            detail=f"{vector['count']} vectors",
        ),
        _stage(
            "retrieve",
            "Retrieve official context",
            done=retrieval_path.exists(),
            detail=retrieval_status,
        ),
        _stage(
            "generate",
            "Generate pulse + explainer",
            done=generation_path.exists(),
            detail=generation_status,
        ),
        _stage(
            "approve",
            "Approval gate",
            done=bool(last_decision),
            detail=approval_detail,
        ),
    ]

    mcp_doc_entries = sorted(outputs.glob("mcp_doc_entry_*.md"))
    mcp_email_drafts = sorted(outputs.glob("mcp_email_draft_*.md"))
    artifacts = {
        "reviews_csv": _artifact(config.reviews_csv),
        "sources_md": _artifact(sources_file),
        "raw_manifest": _artifact(config.paths.raw / "manifest.json"),
        "documents": _artifact(loaded_path),
        "chunks": _artifact(chunks_path),
        "embeddings": _artifact(embeddings_path),
        "embeddings_manifest": _artifact(
            config.paths.data / "embeddings_manifest.json"
        ),
        "vector_store": _artifact(Path(vector["path"])),
        "vector_manifest": _artifact(vector_manifest),
        "insights": _artifact(insights_path),
        "retrieval": _artifact(retrieval_path),
        "weekly_pulse": _artifact(pulse_path),
        "fee_explainer": _artifact(explainer_path),
        "generation_manifest": _artifact(generation_path),
        "approval_audit": _artifact(Path(str(approval.get("audit_path") or ""))),
        "mcp_doc_entry": _artifact(
            mcp_doc_entries[-1] if mcp_doc_entries else outputs / "mcp_doc_entry.md"
        ),
        "mcp_email_draft": _artifact(
            mcp_email_drafts[-1] if mcp_email_drafts else outputs / "mcp_email_draft.md"
        ),
        "demo_manifest": _artifact(outputs / "demo_manifest.json"),
    }

    official_sources = (
        retrieval.get("official_sources", [])
        if isinstance(retrieval, dict)
        else []
    )

    return {
        "generated_at": _utc_now(),
        "app": {
            "name": "Review-to-Action",
            "root": str(config.paths.root),
            "demo": demo,
            "warnings": warnings,
        },
        "settings": {
            "reviews_csv": str(config.reviews_csv),
            "vector_backend": config.vector.backend,
            "vector_collection": config.vector.collection,
            "vector_path": str(config.vector.resolved_path(config.paths)),
            "embedding_backend": config.model.embedding_backend,
            "embedding_model": config.model.embedding_model,
            "embedding_dimension": config.model.embedding_dim,
            "top_k": config.retrieval.top_k,
            "min_official_sources": config.retrieval.min_official_sources,
        },
        "counts": {
            "source_urls": len(source_urls),
            "reviews": reviews_rows,
            "documents": _jsonl_count(loaded_path),
            "chunks": _jsonl_count(chunks_path),
            "embeddings": _jsonl_count(embeddings_path),
            "vectors": vector["count"],
            "official_sources": len(official_sources),
            "retrieved_chunks": (
                int(retrieval.get("retrieved_count") or 0)
                if isinstance(retrieval, dict)
                else 0
            ),
        },
        "stages": stages,
        "artifacts": artifacts,
        "insights": insights,
        "retrieval": retrieval,
        "generation": {
            "manifest": generation,
            "status": generation_status,
            "pulse_markdown": _read_text(pulse_path),
            "explainer_markdown": _read_text(explainer_path),
        },
        "approval": approval,
        "vector": vector,
        "source_urls": source_urls,
    }


@dataclass
class WebApp:
    config: AppConfig
    static_dir: Path
    lock: threading.Lock = field(default_factory=threading.Lock)


class AppServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple[str, int], app: WebApp) -> None:
        self.app = app
        super().__init__(address, AppRequestHandler)


class AppRequestHandler(BaseHTTPRequestHandler):
    server_version = "ReviewToActionWeb/0.1"

    @property
    def app(self) -> WebApp:
        return self.server.app  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: Any) -> None:
        sys.stderr.write(
            "%s - - [%s] %s\n"
            % (self.address_string(), self.log_date_time_string(), format % args)
        )

    def _common_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; "
            "script-src 'self'; img-src 'self' data:; connect-src 'self'",
        )
        self.send_header("Cache-Control", "no-store")

    def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._common_headers()
        self.end_headers()
        self.wfile.write(body)

    def _send_text(
        self,
        text: str,
        status: int = HTTPStatus.OK,
        content_type: str = "text/plain; charset=utf-8",
    ) -> None:
        body = text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self._common_headers()
        self.end_headers()
        self.wfile.write(body)

    def _serve_static(self, relative: str) -> None:
        base = self.app.static_dir.resolve()
        target = (base / relative).resolve()
        try:
            target.relative_to(base)
        except ValueError:
            self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            return
        if not target.is_file():
            self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            return
        content_type, _encoding = mimetypes.guess_type(str(target))
        if target.suffix == ".js":
            content_type = "application/javascript; charset=utf-8"
        elif target.suffix == ".css":
            content_type = "text/css; charset=utf-8"
        elif target.suffix == ".html":
            content_type = "text/html; charset=utf-8"
        content_type = content_type or "application/octet-stream"
        body = target.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self._common_headers()
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path
        if path in {"/", "/index.html"}:
            self._serve_static("index.html")
            return
        if path.startswith("/static/"):
            self._serve_static(path[len("/static/") :])
            return
        if path in {"/styles.css", "/app.js"}:
            self._serve_static(path.lstrip("/"))
            return
        if path == "/api/status":
            self._send_json(build_status(self.app.config))
            return
        if path == "/healthz":
            self._send_json({"status": "ok", "time": _utc_now()})
            return
        if path == "/favicon.ico":
            self.send_response(HTTPStatus.NO_CONTENT)
            self._common_headers()
            self.end_headers()
            return
        self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path
        if path not in {"/api/run", "/api/demo", "/api/approve", "/api/feedback"}:
            self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            return

        length_header = self.headers.get("Content-Length", "0")
        try:
            length = int(length_header)
        except ValueError:
            self._send_json({"error": "invalid content length"}, HTTPStatus.BAD_REQUEST)
            return
        if length > MAX_REQUEST_BYTES:
            self._send_json({"error": "request too large"}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            return
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw.decode("utf-8") or "{}")
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json({"error": "invalid JSON body"}, HTTPStatus.BAD_REQUEST)
            return
        if not isinstance(body, dict):
            self._send_json({"error": "body must be a JSON object"}, HTTPStatus.BAD_REQUEST)
            return

        if path == "/api/feedback":
            code, payload = submit_feedback(
                self.app.config.paths.logs,
                str(body.get("message") or ""),
                email=str(body.get("email") or ""),
                name=str(body.get("name") or ""),
                page=str(body.get("page") or "/"),
            )
            self._send_json(payload, HTTPStatus.OK if code == 0 else HTTPStatus.BAD_REQUEST)
            return

        stage = "demo"
        decision: Any = None
        if path == "/api/run":
            stage = str(body.get("stage") or "").strip()
            if stage not in SUPPORTED_STAGES:
                self._send_json(
                    {"error": f"stage must be one of: {', '.join(sorted(SUPPORTED_STAGES))}"},
                    HTTPStatus.BAD_REQUEST,
                )
                return
        elif path == "/api/approve":
            stage = "approve"
            decision = body.get("decision")

        with self.app.lock:
            try:
                if path == "/api/approve":
                    code, summary = submit_approval(self.app.config, decision)
                else:
                    code, summary = run_stage(self.app.config, stage)
            except DemoConflictError as exc:
                self._send_json(
                    {"ok": False, "stage": stage, "error": str(exc)},
                    HTTPStatus.CONFLICT,
                )
                return
            except Exception as exc:
                self._send_json(
                    {"ok": False, "stage": stage, "error": f"{type(exc).__name__}: {exc}"},
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                )
                return
            status = build_status(self.app.config)

        self._send_json(
            {
                "ok": code == 0,
                "stage": stage,
                "code": code,
                "summary": summary,
                "status": status,
            }
        )


def create_server(
    config: AppConfig,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    *,
    static_dir: str | Path | None = None,
) -> AppServer:
    static_path = (
        Path(static_dir).expanduser().resolve()
        if static_dir is not None
        else config.paths.root / "web"
    )
    if not static_path.exists():
        static_path = DEFAULT_STATIC_DIR
    return AppServer((host, port), WebApp(config=config, static_dir=static_path))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="review-to-action-web",
        description="Local demo UI for the Review-to-Action pipeline.",
    )
    parser.add_argument(
        "--root",
        metavar="DIR",
        help="Project root containing data/, outputs/, and SOURCES.md.",
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help="Bind host (default: 127.0.0.1).")
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help="Bind port (default: 8000; use 0 for an ephemeral port).",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Seed the built-in demo corpus before serving.",
    )
    parser.add_argument(
        "--force-demo",
        action="store_true",
        help="Allow demo seeding to replace non-demo insights.json.",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="Open the UI in the default browser after the server starts.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(root=args.root)
    config.ensure_directories()

    if args.demo:
        try:
            demo_summary = seed_demo(config, force=args.force_demo)
        except DemoConflictError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        except Exception as exc:
            print(f"error: demo seeding failed: {exc}", file=sys.stderr)
            return 1
        print(
            json.dumps(
                {
                    "demo": True,
                    "status": demo_summary["status"],
                    "insights": demo_summary["insights"],
                    "retrieval": demo_summary["retrieval"],
                },
                indent=2,
            ),
            flush=True,
        )

    server = create_server(config, args.host, args.port)
    host, port = server.server_address[:2]
    url = f"http://{host}:{port}/"
    print(f"Review-to-Action UI: {url}", flush=True)
    if args.open:
        import webbrowser

        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down", file=sys.stderr)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
