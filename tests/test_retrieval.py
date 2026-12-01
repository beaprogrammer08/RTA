from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

from src.clients.vector_store import LocalVectorStore, VectorRecord
from src.config import RetrievalConfig
from src.embed_chunks import HashingEmbedder
from src.main import main as pipeline_main
from src.retrieval import (
    build_query,
    extract_fee_issue,
    is_official_source,
    retrieve_context,
    retrieve_from_insights,
)
from src.retrieval import main as retrieval_main


class ConstantEmbedder:
    name = "constant"
    dimension = 2

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [[1.0, 0.0] for _ in texts]


def make_record(
    record_id: str,
    vector: list[float],
    *,
    source_url: str,
    source_type: str = "official",
    title: str = "",
    text: str = "",
) -> VectorRecord:
    return VectorRecord(
        id=record_id,
        embedding=vector,
        document=text or f"document for {record_id}",
        metadata={
            "chunk_id": record_id,
            "source_url": source_url,
            "source_type": source_type,
            "title": title or f"title for {record_id}",
        },
    )


def seed_store(
    path: Path,
    collection: str = "test",
) -> LocalVectorStore:
    store = LocalVectorStore(path, collection=collection)
    store.upsert(
        [
            make_record(
                "c1",
                [1.0, 0.0],
                source_url="https://official.example/exit-load",
                title="Official exit load page",
                text="Exit load applies within one year.",
            ),
            make_record(
                "c2",
                [0.9, 0.1],
                source_url="https://official.example/exit-load",
                title="Official exit load page",
                text="The exit load percentage is deducted from redemption.",
            ),
            make_record(
                "c3",
                [0.8, 0.2],
                source_url="https://official.example/fees",
                title="Official fee schedule",
                text="Exit load and expense ratio are disclosed.",
            ),
            make_record(
                "c4",
                [0.7, 0.3],
                source_url="https://help.example/community",
                source_type="help",
                title="Community answer",
                text="Users discuss exit load.",
            ),
        ]
    )
    return store


class QueryBuilderTest(unittest.TestCase):
    def test_builds_query_from_fee_issue_and_themes(self) -> None:
        fee_issue = {
            "name": "Exit load",
            "confusion_summary": "When is it charged?",
        }
        query = build_query(fee_issue, ["Exit load", "Fees", "Redemption"])
        self.assertIn("Exit load", query)
        self.assertIn("When is it charged?", query)
        self.assertIn("Fees", query)
        self.assertIn("Redemption", query)
        self.assertEqual(query.lower().count("exit load"), 1)

    def test_extract_fee_issue_requires_name(self) -> None:
        self.assertIsNone(extract_fee_issue({"fee_issue": None}))
        self.assertIsNone(extract_fee_issue({"fee_issue": {"name": "  "}}))
        self.assertEqual(
            extract_fee_issue({"fee_issue": {"name": "Exit load"}})["name"],
            "Exit load",
        )

    def test_official_source_detection(self) -> None:
        self.assertTrue(is_official_source({"source_type": "official"}))
        self.assertTrue(is_official_source({"source_type": "Help Center"}))
        self.assertTrue(is_official_source({"official": True}))
        self.assertFalse(is_official_source({"source_type": "customer_help"}))
        self.assertFalse(is_official_source({}))


class RetrieveContextTest(unittest.TestCase):
    def test_returns_sufficient_official_context(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = seed_store(Path(tmp) / "vectors")
            embedder = ConstantEmbedder()

            result = retrieve_context(
                store,
                embedder,
                "exit load confusion",
                fee_issue_name="Exit load",
                top_k=6,
                min_official_sources=2,
            )

            self.assertTrue(result.sufficient, result.warnings)
            self.assertEqual(result.status, "ok")
            self.assertEqual(len(result.official_sources), 2)
            self.assertEqual(
                {source["source_url"] for source in result.official_sources},
                {
                    "https://official.example/exit-load",
                    "https://official.example/fees",
                },
            )
            self.assertEqual(result.candidate_count, 4)
            self.assertEqual(
                {chunk.source_url for chunk in result.retrieved},
                {
                    "https://official.example/exit-load",
                    "https://official.example/fees",
                    "https://help.example/community",
                },
            )
            self.assertEqual(embedder.calls, [["exit load confusion"]])

            payload = result.as_dict()
            self.assertTrue(payload["sufficient"])
            self.assertEqual(payload["official_source_count"], 2)
            self.assertEqual(payload["distinct_source_count"], 3)
            self.assertTrue(
                all("citation" in chunk for chunk in payload["chunks"])
            )

    def test_dedupes_repeated_source_urls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalVectorStore(Path(tmp) / "vectors", collection="test")
            store.upsert(
                [
                    make_record(
                        "c1", [1.0, 0.0], source_url="https://official.example/one"
                    ),
                    make_record(
                        "c2", [0.9, 0.1], source_url="https://official.example/one"
                    ),
                    make_record(
                        "c3", [0.8, 0.2], source_url="https://official.example/two"
                    ),
                ]
            )
            result = retrieve_context(
                store,
                ConstantEmbedder(),
                "fee",
                top_k=6,
                min_official_sources=2,
            )

            self.assertTrue(result.sufficient, result.warnings)
            source_urls = [chunk.source_url for chunk in result.retrieved]
            self.assertEqual(source_urls.count("https://official.example/one"), 1)
            self.assertIn("https://official.example/two", source_urls)

    def test_insufficient_official_sources_blocks_explainer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalVectorStore(Path(tmp) / "vectors", collection="test")
            store.upsert(
                [
                    make_record(
                        "c1", [1.0, 0.0], source_url="https://official.example/one"
                    ),
                    make_record(
                        "c2",
                        [0.9, 0.1],
                        source_url="https://help.example/one",
                        source_type="help",
                    ),
                ]
            )
            result = retrieve_context(
                store,
                ConstantEmbedder(),
                "fee",
                top_k=6,
                min_official_sources=2,
            )

            self.assertFalse(result.sufficient)
            self.assertEqual(result.status, "insufficient_official_sources")
            self.assertEqual(len(result.official_sources), 1)
            self.assertTrue(any("need at least 2" in warning for warning in result.warnings))

    def test_empty_store_is_detected_before_embedding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalVectorStore(Path(tmp) / "vectors", collection="test")
            embedder = ConstantEmbedder()
            result = retrieve_context(
                store,
                embedder,
                "fee",
                top_k=6,
                min_official_sources=2,
            )

            self.assertEqual(result.status, "empty_store")
            self.assertFalse(result.sufficient)
            self.assertEqual(embedder.calls, [])

    def test_official_only_can_produce_no_results(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalVectorStore(Path(tmp) / "vectors", collection="test")
            store.upsert(
                [
                    make_record(
                        "c1",
                        [1.0, 0.0],
                        source_url="https://help.example/one",
                        source_type="help",
                    )
                ]
            )
            result = retrieve_context(
                store,
                ConstantEmbedder(),
                "fee",
                top_k=6,
                min_official_sources=2,
                official_only=True,
            )

            self.assertEqual(result.status, "no_results")
            self.assertFalse(result.sufficient)

    def test_no_fee_issue_skips_explainer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = seed_store(Path(tmp) / "vectors")
            embedder = ConstantEmbedder()
            result = retrieve_from_insights(
                {"fee_issue": None, "top_themes": ["Fees"]},
                store,
                embedder,
            )

            self.assertEqual(result.status, "no_fee_issue")
            self.assertFalse(result.sufficient)
            self.assertEqual(embedder.calls, [])

    def test_retrieve_from_insights_builds_query(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = seed_store(Path(tmp) / "vectors")
            embedder = ConstantEmbedder()
            result = retrieve_from_insights(
                {
                    "fee_issue": {
                        "name": "Exit load",
                        "confusion_summary": "When is it charged?",
                    },
                    "top_themes": ["Fees", "Redemption"],
                },
                store,
                embedder,
                top_k=6,
                min_official_sources=2,
            )

            self.assertTrue(result.sufficient, result.warnings)
            query = embedder.calls[0][0]
            self.assertIn("Exit load", query)
            self.assertIn("When is it charged?", query)
            self.assertIn("Fees", query)

    def test_query_override_works_without_fee_issue(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = seed_store(Path(tmp) / "vectors")
            result = retrieve_from_insights(
                {"fee_issue": None},
                store,
                ConstantEmbedder(),
                top_k=6,
                min_official_sources=2,
                query_override="exit load",
            )

            self.assertTrue(result.sufficient, result.warnings)
            self.assertIsNone(result.fee_issue_name)

    def test_config_requires_min_sources_within_top_k(self) -> None:
        with self.assertRaises(ValueError):
            RetrievalConfig(top_k=1, min_official_sources=2)


def seed_hashing_store(
    path: Path,
    collection: str = "test",
    dimension: int = 16,
) -> LocalVectorStore:
    embedder = HashingEmbedder(dimension=dimension)
    texts = [
        "Exit load applies within one year of purchase and is deducted from redemption.",
        "The scheme fee schedule states the exit load percentage and holding period.",
        "Community users discuss exit load charges.",
    ]
    vectors = embedder.embed(texts)
    store = LocalVectorStore(path, collection=collection)
    store.upsert(
        [
            VectorRecord(
                id="c1",
                embedding=vectors[0],
                document=texts[0],
                metadata={
                    "chunk_id": "c1",
                    "source_url": "https://official.example/exit-load",
                    "source_type": "official",
                    "title": "Official exit load page",
                },
            ),
            VectorRecord(
                id="c2",
                embedding=vectors[1],
                document=texts[1],
                metadata={
                    "chunk_id": "c2",
                    "source_url": "https://official.example/fees",
                    "source_type": "official",
                    "title": "Official fee schedule",
                },
            ),
            VectorRecord(
                id="c3",
                embedding=vectors[2],
                document=texts[2],
                metadata={
                    "chunk_id": "c3",
                    "source_url": "https://help.example/community",
                    "source_type": "help",
                    "title": "Community answer",
                },
            ),
        ]
    )
    return store


def write_insights(path: Path, fee_issue: dict[str, object] | None) -> Path:
    path.write_text(
        json.dumps(
            {
                "review_window": {"start": "", "end": "", "count": 0},
                "themes": [],
                "top_themes": ["Fees", "Redemption"],
                "quotes": [],
                "fee_issue": fee_issue,
            }
        ),
        encoding="utf-8",
    )
    return path


class RetrievalCliTest(unittest.TestCase):
    def run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        stdout = StringIO()
        stderr = StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = retrieval_main(argv)
        return code, stdout.getvalue(), stderr.getvalue()

    def base_args(
        self,
        insights: Path,
        store_path: Path,
        out: Path,
    ) -> list[str]:
        return [
            "--insights",
            str(insights),
            "--vector-db",
            str(store_path),
            "--vector-collection",
            "test",
            "--vector-backend",
            "local",
            "--embedding-backend",
            "hashing",
            "--embedding-dim",
            "16",
            "--out",
            str(out),
            "--top-k",
            "6",
            "--min-official-sources",
            "2",
        ]

    def test_writes_retrieval_context(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store_path = Path(tmp) / "vectors"
            seed_hashing_store(store_path)
            insights = write_insights(
                Path(tmp) / "insights.json",
                {
                    "name": "Exit load",
                    "confusion_summary": "When is it charged?",
                    "mention_count": 3,
                    "evidence_quotes": [],
                },
            )
            out = Path(tmp) / "retrieval.json"

            code, _stdout, stderr = self.run_cli(
                self.base_args(insights, store_path, out)
            )

            self.assertEqual(code, 0, stderr)
            self.assertTrue(out.exists())
            summary = json.loads(out.read_text(encoding="utf-8"))
            self.assertTrue(summary["sufficient"])
            self.assertEqual(summary["status"], "ok")
            self.assertEqual(summary["official_source_count"], 2)
            self.assertEqual(len(summary["chunks"]), 3)

    def test_insufficient_sources_returns_one(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store_path = Path(tmp) / "vectors"
            embedder = HashingEmbedder(dimension=16)
            vector = embedder.embed(["exit load"])[0]
            LocalVectorStore(store_path, collection="test").upsert(
                [
                    VectorRecord(
                        id="c1",
                        embedding=vector,
                        document="exit load",
                        metadata={
                            "chunk_id": "c1",
                            "source_url": "https://official.example/one",
                            "source_type": "official",
                            "title": "Official page",
                        },
                    )
                ]
            )
            insights = write_insights(
                Path(tmp) / "insights.json",
                {"name": "Exit load", "confusion_summary": "When?"},
            )
            out = Path(tmp) / "retrieval.json"

            code, _stdout, _stderr = self.run_cli(
                self.base_args(insights, store_path, out)
            )

            self.assertEqual(code, 1)
            summary = json.loads(out.read_text(encoding="utf-8"))
            self.assertFalse(summary["sufficient"])
            self.assertEqual(summary["status"], "insufficient_official_sources")

    def test_no_fee_issue_writes_status_and_returns_one(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            insights = write_insights(Path(tmp) / "insights.json", None)
            out = Path(tmp) / "retrieval.json"

            code, _stdout, _stderr = self.run_cli(
                self.base_args(insights, Path(tmp) / "vectors", out)
            )

            self.assertEqual(code, 1)
            summary = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "no_fee_issue")

    def test_missing_insights_returns_two(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code, _stdout, stderr = self.run_cli(
                self.base_args(
                    Path(tmp) / "missing.json",
                    Path(tmp) / "vectors",
                    Path(tmp) / "retrieval.json",
                )
            )
            self.assertEqual(code, 2)
            self.assertIn("insights file not found", stderr)

    def test_dry_run_prints_query_without_writing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            insights = write_insights(
                Path(tmp) / "insights.json",
                {"name": "Exit load", "confusion_summary": "When is it charged?"},
            )
            out = Path(tmp) / "retrieval.json"

            code, stdout, stderr = self.run_cli(
                self.base_args(insights, Path(tmp) / "vectors", out)
                + ["--dry-run"]
            )

            self.assertEqual(code, 0, stderr)
            self.assertFalse(out.exists())
            summary = json.loads(stdout)
            self.assertTrue(summary["dry_run"])
            self.assertIn("Exit load", summary["query"])


class PipelineRetrievalCliTest(unittest.TestCase):
    def test_retrieve_stage_runs_through_main(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store_path = Path(tmp) / "vectors"
            seed_hashing_store(store_path)
            insights = write_insights(
                Path(tmp) / "insights.json",
                {"name": "Exit load", "confusion_summary": "When is it charged?"},
            )
            out = Path(tmp) / "retrieval.json"

            stdout = StringIO()
            stderr = StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = pipeline_main(
                    [
                        "--retrieve",
                        "--insights",
                        str(insights),
                        "--vector-db",
                        str(store_path),
                        "--vector-collection",
                        "test",
                        "--vector-backend",
                        "local",
                        "--embedding-backend",
                        "hashing",
                        "--embedding-dim",
                        "16",
                        "--retrieval-out",
                        str(out),
                        "--top-k",
                        "6",
                        "--min-official-sources",
                        "2",
                    ]
                )

            self.assertEqual(code, 0, stderr.getvalue())
            self.assertTrue(out.exists())
            summary = json.loads(stdout.getvalue())
            self.assertTrue(summary["sufficient"])
            self.assertEqual(summary["official_source_count"], 2)


if __name__ == "__main__":
    unittest.main()
