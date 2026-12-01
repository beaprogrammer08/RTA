from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

from src.clients.vector_store import LocalVectorStore, VectorRecord
from src.config import VectorStoreConfig
from src.main import main as pipeline_main
from src.store_vector_db import (
    health_check,
    read_embeddings,
    store_embeddings,
    to_vector_records,
)
from src.store_vector_db import main as store_main


def make_embedding(
    record_id: str,
    vector: list[float],
    *,
    text: str | None = None,
    metadata: dict[str, object] | None = None,
    doc_id: str = "doc-1",
) -> dict[str, object]:
    return {
        "chunk_id": record_id,
        "doc_id": doc_id,
        "source_url": "https://example.com/fees",
        "title": "Fee schedule",
        "text": text or f"text for {record_id}",
        "vector": vector,
        "dimension": len(vector),
        "model": "hashing-2",
        "content_hash": f"sha256:{record_id}",
        "embedded_at": "",
        "metadata": metadata or {},
    }


def write_embeddings(path: Path, records: list[dict[str, object]]) -> Path:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    return path


def sample_embeddings() -> list[dict[str, object]]:
    return [
        make_embedding(
            "doc-1:0001",
            [1.0, 0.0],
            metadata={"chunk_index": 0, "source_type": "official"},
        ),
        make_embedding(
            "doc-2:0001",
            [0.0, 1.0],
            metadata={"chunk_index": 0, "source_type": "official"},
            doc_id="doc-2",
        ),
    ]


class ToVectorRecordsTest(unittest.TestCase):
    def test_merges_chunk_and_embedding_metadata(self) -> None:
        records, skipped, warnings, dimension = to_vector_records(
            [
                make_embedding(
                    "c1",
                    [1.0, 0.0],
                    metadata={"chunk_index": 3, "source_type": "official"},
                )
            ]
        )

        self.assertEqual(skipped, [])
        self.assertEqual(warnings, [])
        self.assertEqual(dimension, 2)
        self.assertEqual(records[0].id, "c1")
        self.assertEqual(records[0].document, "text for c1")
        self.assertEqual(records[0].metadata["chunk_index"], 3)
        self.assertEqual(records[0].metadata["source_type"], "official")
        self.assertEqual(records[0].metadata["doc_id"], "doc-1")
        self.assertEqual(records[0].metadata["content_hash"], "sha256:c1")

    def test_skips_missing_ids_empty_text_and_bad_vectors(self) -> None:
        records, skipped, warnings, dimension = to_vector_records(
            [
                {"text": "no id", "vector": [1.0, 0.0]},
                {"chunk_id": "empty", "text": "  ", "vector": [1.0, 0.0]},
                {"chunk_id": "bad", "text": "bad", "vector": []},
                make_embedding("c1", [1.0, 0.0]),
                make_embedding("c1", [0.0, 1.0]),
            ]
        )

        self.assertEqual([record.id for record in records], ["c1"])
        self.assertEqual(len(skipped), 4)
        self.assertEqual(len(warnings), 4)
        self.assertEqual(dimension, 2)

    def test_dimension_mismatch_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "dimension"):
            to_vector_records(
                [
                    make_embedding("c1", [1.0, 0.0]),
                    make_embedding("c2", [1.0, 0.0, 0.0]),
                ]
            )

    def test_read_embeddings_skips_blank_lines(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "embeddings.jsonl"
            path.write_text('{"chunk_id": "c1"}\n\n{"chunk_id": "c2"}\n', encoding="utf-8")
            self.assertEqual(
                [record["chunk_id"] for record in read_embeddings(path)],
                ["c1", "c2"],
            )


class StoreEmbeddingsTest(unittest.TestCase):
    def test_stores_and_reports_health(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalVectorStore(Path(tmp) / "vectors", collection="test")
            result = store_embeddings(
                sample_embeddings(), store, backend="local"
            )

            self.assertEqual(result.records, 2)
            self.assertEqual(result.upserted, 2)
            self.assertEqual(result.count, 2)
            self.assertEqual(result.dimension, 2)
            self.assertTrue(result.health["ok"], result.health)
            self.assertEqual(result.health["expected_count"], 2)

    def test_prunes_stale_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalVectorStore(Path(tmp) / "vectors", collection="test")
            store.upsert(
                [
                    VectorRecord(
                        id="stale",
                        embedding=[1.0, 0.0],
                        document="old",
                        metadata={"chunk_id": "stale"},
                    )
                ]
            )

            result = store_embeddings(
                sample_embeddings(), store, backend="local"
            )

            self.assertEqual(result.deleted, 1)
            self.assertEqual(store.list_ids(), ["doc-1:0001", "doc-2:0001"])
            self.assertEqual(result.count, 2)

    def test_no_prune_keeps_stale_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalVectorStore(Path(tmp) / "vectors", collection="test")
            store.upsert(
                [
                    VectorRecord(
                        id="stale",
                        embedding=[1.0, 0.0],
                        document="old",
                        metadata={"chunk_id": "stale"},
                    )
                ]
            )

            result = store_embeddings(
                sample_embeddings(), store, backend="local", prune=False
            )

            self.assertEqual(result.deleted, 0)
            self.assertEqual(store.count(), 3)
            self.assertFalse(result.health["ok"])

    def test_empty_embeddings_reports_empty_store(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalVectorStore(Path(tmp) / "vectors", collection="test")
            result = store_embeddings([], store, backend="local")

            self.assertEqual(result.count, 0)
            self.assertFalse(result.health["ok"])
            self.assertIn("no embeddings to store", result.health["issues"])
            self.assertFalse(store.exists)

    def test_health_check_detects_count_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalVectorStore(Path(tmp) / "vectors", collection="test")
            store.upsert(
                [
                    VectorRecord(
                        id="a",
                        embedding=[1.0, 0.0],
                        document="a",
                        metadata={},
                    )
                ]
            )
            health = health_check(store, expected_count=2, expected_dimension=2)
            self.assertFalse(health["ok"])
            self.assertTrue(any("does not match" in issue for issue in health["issues"]))


class StoreCliTest(unittest.TestCase):
    def run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        stdout = StringIO()
        stderr = StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = store_main(argv)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_dry_run_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            embeddings = write_embeddings(
                Path(tmp) / "embeddings.jsonl", sample_embeddings()
            )
            store_path = Path(tmp) / "vectors"
            manifest = Path(tmp) / "manifest.json"

            code, stdout, stderr = self.run_cli(
                [
                    "--embeddings",
                    str(embeddings),
                    "--vector-db",
                    str(store_path),
                    "--vector-collection",
                    "test",
                    "--vector-backend",
                    "local",
                    "--manifest",
                    str(manifest),
                    "--dry-run",
                ]
            )

            self.assertEqual(code, 0, stderr)
            self.assertFalse((store_path / "test.json").exists())
            self.assertFalse(manifest.exists())
            summary = json.loads(stdout)
            self.assertTrue(summary["dry_run"])
            self.assertEqual(summary["records"], 2)
            self.assertEqual(summary["dimension"], 2)

    def test_writes_vector_db_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            embeddings = write_embeddings(
                Path(tmp) / "embeddings.jsonl", sample_embeddings()
            )
            store_path = Path(tmp) / "vectors"
            manifest = Path(tmp) / "manifest.json"

            code, _stdout, stderr = self.run_cli(
                [
                    "--embeddings",
                    str(embeddings),
                    "--vector-db",
                    str(store_path),
                    "--vector-collection",
                    "test",
                    "--vector-backend",
                    "local",
                    "--manifest",
                    str(manifest),
                    "--dimension",
                    "2",
                ]
            )

            self.assertEqual(code, 0, stderr)
            self.assertTrue((store_path / "test.json").exists())
            self.assertTrue(manifest.exists())

            store = LocalVectorStore(store_path, collection="test")
            self.assertEqual(store.count(), 2)
            self.assertEqual(
                [match.id for match in store.query([1.0, 0.0], top_k=1)],
                ["doc-1:0001"],
            )

            summary = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(summary["count"], 2)
            self.assertEqual(summary["expected_count"], 2)
            self.assertEqual(summary["dimension"], 2)
            self.assertTrue(summary["health"]["ok"])
            self.assertFalse(summary["dry_run"])

    def test_prunes_stale_ids_through_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store_path = Path(tmp) / "vectors"
            existing = LocalVectorStore(store_path, collection="test")
            existing.upsert(
                [
                    VectorRecord(
                        id="stale",
                        embedding=[1.0, 0.0],
                        document="old",
                        metadata={"chunk_id": "stale"},
                    )
                ]
            )
            embeddings = write_embeddings(
                Path(tmp) / "embeddings.jsonl", sample_embeddings()
            )
            manifest = Path(tmp) / "manifest.json"

            code, _stdout, stderr = self.run_cli(
                [
                    "--embeddings",
                    str(embeddings),
                    "--vector-db",
                    str(store_path),
                    "--vector-collection",
                    "test",
                    "--vector-backend",
                    "local",
                    "--manifest",
                    str(manifest),
                ]
            )

            self.assertEqual(code, 0, stderr)
            store = LocalVectorStore(store_path, collection="test")
            self.assertEqual(store.list_ids(), ["doc-1:0001", "doc-2:0001"])
            summary = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(summary["deleted"], 1)

    def test_empty_embeddings_returns_one_without_store(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            embeddings = write_embeddings(Path(tmp) / "embeddings.jsonl", [])
            store_path = Path(tmp) / "vectors"
            manifest = Path(tmp) / "manifest.json"

            code, _stdout, _stderr = self.run_cli(
                [
                    "--embeddings",
                    str(embeddings),
                    "--vector-db",
                    str(store_path),
                    "--vector-collection",
                    "test",
                    "--vector-backend",
                    "local",
                    "--manifest",
                    str(manifest),
                ]
            )

            self.assertEqual(code, 1)
            self.assertFalse((store_path / "test.json").exists())
            summary = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertFalse(summary["health"]["ok"])

    def test_missing_embeddings_returns_two(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code, _stdout, stderr = self.run_cli(
                [
                    "--embeddings",
                    str(Path(tmp) / "missing.jsonl"),
                    "--vector-db",
                    str(Path(tmp) / "vectors"),
                    "--vector-backend",
                    "local",
                    "--manifest",
                    str(Path(tmp) / "manifest.json"),
                ]
            )
            self.assertEqual(code, 2)
            self.assertIn("embeddings file not found", stderr)

    def test_dimension_mismatch_returns_two(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            embeddings = write_embeddings(
                Path(tmp) / "embeddings.jsonl", sample_embeddings()
            )
            code, _stdout, stderr = self.run_cli(
                [
                    "--embeddings",
                    str(embeddings),
                    "--vector-db",
                    str(Path(tmp) / "vectors"),
                    "--vector-collection",
                    "test",
                    "--vector-backend",
                    "local",
                    "--manifest",
                    str(Path(tmp) / "manifest.json"),
                    "--dimension",
                    "8",
                ]
            )
            self.assertEqual(code, 2)
            self.assertIn("expected 8", stderr)


class PipelineStoreCliTest(unittest.TestCase):
    def test_store_stage_runs_through_main(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            embeddings = write_embeddings(
                Path(tmp) / "embeddings.jsonl", sample_embeddings()
            )
            store_path = Path(tmp) / "vectors"
            manifest = Path(tmp) / "manifest.json"

            stdout = StringIO()
            stderr = StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = pipeline_main(
                    [
                        "--store",
                        "--embeddings",
                        str(embeddings),
                        "--vector-db",
                        str(store_path),
                        "--vector-collection",
                        "test",
                        "--vector-backend",
                        "local",
                        "--vector-manifest",
                        str(manifest),
                        "--vector-dimension",
                        "2",
                    ]
                )

            self.assertEqual(code, 0, stderr.getvalue())
            self.assertTrue((store_path / "test.json").exists())
            summary = json.loads(stdout.getvalue())
            self.assertEqual(summary["count"], 2)
            self.assertTrue(summary["health"]["ok"])


class VectorStoreConfigTest(unittest.TestCase):
    def test_defaults(self) -> None:
        config = VectorStoreConfig()
        self.assertEqual(config.collection, "fee_sources")
        self.assertIn(config.backend, {"auto", "local", "chroma"})

    def test_rejects_empty_collection(self) -> None:
        with self.assertRaises(ValueError):
            VectorStoreConfig(collection="  ")

    def test_rejects_unknown_backend(self) -> None:
        with self.assertRaises(ValueError):
            VectorStoreConfig(backend="nope")


if __name__ == "__main__":
    unittest.main()
