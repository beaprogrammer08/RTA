from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

from src.config import ModelConfig
from src.embed_chunks import (
    HashingEmbedder,
    embed_chunks,
    get_embedder,
    read_chunks,
)
from src.embed_chunks import main as embed_main
from src.main import main as pipeline_main


def write_chunks(path: Path, chunks: list[dict[str, object]]) -> Path:
    with path.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk) + "\n")
    return path


def sample_chunks() -> list[dict[str, object]]:
    return [
        {
            "chunk_id": "doc-1:0001",
            "doc_id": "doc-1",
            "source_url": "https://example.com/fees",
            "title": "Fee schedule",
            "text": "Exit load applies within one year of purchase.",
            "content_hash": "sha256:aaa",
        },
        {
            "chunk_id": "doc-1:0002",
            "doc_id": "doc-1",
            "source_url": "https://example.com/fees",
            "title": "Fee schedule",
            "text": "Exit load applies within one year of purchase.",
            "content_hash": "sha256:aaa",
        },
        {
            "chunk_id": "doc-2:0001",
            "doc_id": "doc-2",
            "source_url": "https://example.com/expense",
            "title": "Expense ratio",
            "text": "The expense ratio is disclosed daily.",
            "content_hash": "sha256:bbb",
        },
    ]


class HashingEmbedderTest(unittest.TestCase):
    def test_embedding_is_deterministic_and_normalized(self) -> None:
        embedder = HashingEmbedder(dimension=64)
        first = embedder.embed(["exit load applies", "exit load applies"])
        second = embedder.embed(["exit load applies"])

        self.assertEqual(first[0], first[1])
        self.assertEqual(first[0], second[0])
        self.assertEqual(len(first[0]), 64)
        norm = sum(value * value for value in first[0])
        self.assertAlmostEqual(norm, 1.0, places=6)

    def test_empty_text_produces_zero_vector(self) -> None:
        vector = HashingEmbedder(dimension=8).embed([""])[0]
        self.assertEqual(vector, [0.0] * 8)

    def test_rejects_non_positive_dimension(self) -> None:
        with self.assertRaises(ValueError):
            HashingEmbedder(dimension=0)


class FakeEmbedder:
    name = "fake"
    dimension = 3

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [[float(len(text)), 1.0, 0.0] for text in texts]


class EmbedChunksTest(unittest.TestCase):
    def test_duplicate_content_is_embedded_once_and_reused(self) -> None:
        embedder = FakeEmbedder()
        result = embed_chunks(sample_chunks(), embedder, backend="fake")

        self.assertEqual(result.chunks, 3)
        self.assertEqual(len(result.embeddings), 3)
        self.assertEqual(result.duplicates_reused, 1)
        self.assertEqual(embedder.calls, [["Exit load applies within one year of purchase.", "The expense ratio is disclosed daily."]])

        vectors = [embedding.vector for embedding in result.embeddings]
        self.assertEqual(vectors[0], vectors[1])
        self.assertNotEqual(vectors[0], vectors[2])

    def test_cache_reuses_vectors_by_content_hash(self) -> None:
        embedder = FakeEmbedder()
        cache = {"sha256:aaa": [9.0, 8.0, 7.0]}

        result = embed_chunks(sample_chunks(), embedder, cache=cache)

        self.assertEqual(result.cache_hits, 1)
        self.assertEqual(
            embedder.calls, [["The expense ratio is disclosed daily."]]
        )
        self.assertEqual(result.embeddings[0].vector, cache["sha256:aaa"])
        self.assertEqual(result.embeddings[1].vector, cache["sha256:aaa"])

    def test_stale_cache_with_wrong_dimension_is_ignored(self) -> None:
        embedder = FakeEmbedder()
        cache = {"sha256:aaa": [1.0, 2.0]}

        result = embed_chunks(sample_chunks(), embedder, cache=cache)

        self.assertEqual(result.cache_hits, 0)
        self.assertEqual(len(embedder.calls), 1)

    def test_missing_ids_and_empty_text_are_skipped(self) -> None:
        result = embed_chunks(
            [
                {"text": "no id"},
                {"chunk_id": "c2", "text": "   "},
                {"chunk_id": "c3", "text": "valid text"},
            ],
            HashingEmbedder(dimension=8),
        )

        self.assertEqual(result.chunks, 1)
        self.assertEqual(len(result.embeddings), 1)
        self.assertEqual(len(result.skipped), 2)
        self.assertEqual(len(result.warnings), 2)

    def test_missing_content_hash_is_derived_from_text(self) -> None:
        result = embed_chunks(
            [{"chunk_id": "c1", "text": "derived hash"}],
            HashingEmbedder(dimension=8),
        )
        self.assertTrue(result.embeddings[0].content_hash.startswith("sha256:"))

    def test_preserves_chunk_metadata(self) -> None:
        result = embed_chunks(
            [
                {
                    "chunk_id": "c1",
                    "text": "metadata",
                    "content_hash": "sha256:ccc",
                    "chunk_index": 3,
                    "source_type": "official",
                }
            ],
            HashingEmbedder(dimension=8),
        )

        metadata = result.embeddings[0].metadata
        self.assertEqual(metadata["chunk_index"], 3)
        self.assertEqual(metadata["source_type"], "official")
        self.assertNotIn("text", metadata)

    def test_empty_chunks_returns_empty_result(self) -> None:
        result = embed_chunks([], HashingEmbedder(dimension=8))
        self.assertEqual(result.chunks, 0)
        self.assertEqual(result.embeddings, [])

    def test_dimension_mismatch_raises(self) -> None:
        class WrongEmbedder:
            name = "wrong"
            dimension = 4

            def embed(self, texts: list[str]) -> list[list[float]]:
                return [[1.0, 2.0]]

        with self.assertRaises(ValueError):
            embed_chunks([{"chunk_id": "c1", "text": "text"}], WrongEmbedder())

    def test_non_finite_values_raise(self) -> None:
        class NanEmbedder:
            name = "nan"
            dimension = 2

            def embed(self, texts: list[str]) -> list[list[float]]:
                return [[float("nan"), 1.0]]

        with self.assertRaises(ValueError):
            embed_chunks([{"chunk_id": "c1", "text": "text"}], NanEmbedder())


class GetEmbedderTest(unittest.TestCase):
    def test_hashing_backend(self) -> None:
        embedder, warning = get_embedder("hashing", "unused", 16, 8)
        self.assertIsInstance(embedder, HashingEmbedder)
        self.assertEqual(embedder.dimension, 16)
        self.assertEqual(warning, "")

    def test_unknown_backend_raises(self) -> None:
        with self.assertRaises(ValueError):
            get_embedder("does-not-exist", "unused", 16, 8)


class ReadChunksTest(unittest.TestCase):
    def test_reads_blank_lines_and_objects(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "chunks.jsonl"
            path.write_text('{"chunk_id": "c1"}\n\n{"chunk_id": "c2"}\n', encoding="utf-8")
            self.assertEqual(
                read_chunks(path),
                [{"chunk_id": "c1"}, {"chunk_id": "c2"}],
            )

    def test_invalid_json_raises_with_line_number(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "chunks.jsonl"
            path.write_text("{not json}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "line 1"):
                read_chunks(path)

    def test_non_object_line_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "chunks.jsonl"
            path.write_text("[1, 2, 3]\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "line 1"):
                read_chunks(path)

    def test_missing_file_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                read_chunks(Path(tmp) / "missing.jsonl")


class EmbedCliTest(unittest.TestCase):
    def run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        stdout = StringIO()
        stderr = StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = embed_main(argv)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_dry_run_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            chunks = write_chunks(Path(tmp) / "chunks.jsonl", sample_chunks())
            out = Path(tmp) / "embeddings.jsonl"
            manifest = Path(tmp) / "manifest.json"

            code, stdout, stderr = self.run_cli(
                [
                    "--chunks",
                    str(chunks),
                    "--out",
                    str(out),
                    "--manifest",
                    str(manifest),
                    "--backend",
                    "hashing",
                    "--dimension",
                    "8",
                    "--dry-run",
                ]
            )

            self.assertEqual(code, 0, stderr)
            self.assertFalse(out.exists())
            self.assertFalse(manifest.exists())
            summary = json.loads(stdout)
            self.assertTrue(summary["dry_run"])
            self.assertEqual(summary["chunks"], 3)
            self.assertEqual(summary["unique_texts"], 2)

    def test_writes_embeddings_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            chunks = write_chunks(Path(tmp) / "chunks.jsonl", sample_chunks())
            out = Path(tmp) / "embeddings.jsonl"
            manifest = Path(tmp) / "manifest.json"

            code, stdout, stderr = self.run_cli(
                [
                    "--chunks",
                    str(chunks),
                    "--out",
                    str(out),
                    "--manifest",
                    str(manifest),
                    "--backend",
                    "hashing",
                    "--dimension",
                    "8",
                ]
            )

            self.assertEqual(code, 0, stderr)
            self.assertTrue(out.exists())
            self.assertTrue(manifest.exists())

            records = [
                json.loads(line)
                for line in out.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(records), 3)
            for record in records:
                self.assertEqual(len(record["vector"]), 8)
                self.assertEqual(record["dimension"], 8)
                self.assertEqual(record["model"], "hashing-8")

            summary = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(summary["embeddings"], 3)
            self.assertEqual(summary["duplicates_reused"], 1)
            self.assertFalse(summary["dry_run"])

    def test_reuses_existing_embeddings_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            chunks = write_chunks(Path(tmp) / "chunks.jsonl", sample_chunks())
            out = Path(tmp) / "embeddings.jsonl"
            manifest = Path(tmp) / "manifest.json"
            cached_vector = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            out.write_text(
                json.dumps(
                    {
                        "chunk_id": "old",
                        "doc_id": "old",
                        "source_url": "",
                        "title": "",
                        "text": "old",
                        "vector": cached_vector,
                        "dimension": 8,
                        "model": "hashing-8",
                        "content_hash": "sha256:aaa",
                        "embedded_at": "",
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            code, _stdout, stderr = self.run_cli(
                [
                    "--chunks",
                    str(chunks),
                    "--out",
                    str(out),
                    "--manifest",
                    str(manifest),
                    "--backend",
                    "hashing",
                    "--dimension",
                    "8",
                ]
            )

            self.assertEqual(code, 0, stderr)
            records = [
                json.loads(line)
                for line in out.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            cached_records = [
                record
                for record in records
                if record["content_hash"] == "sha256:aaa"
            ]
            self.assertEqual(len(cached_records), 2)
            for record in cached_records:
                self.assertEqual(record["vector"], cached_vector)

            summary = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(summary["cache_hits"], 1)

    def test_empty_chunks_returns_one_and_empty_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            chunks = write_chunks(Path(tmp) / "chunks.jsonl", [])
            out = Path(tmp) / "embeddings.jsonl"
            manifest = Path(tmp) / "manifest.json"

            code, _stdout, _stderr = self.run_cli(
                [
                    "--chunks",
                    str(chunks),
                    "--out",
                    str(out),
                    "--manifest",
                    str(manifest),
                    "--backend",
                    "hashing",
                    "--dimension",
                    "8",
                ]
            )

            self.assertEqual(code, 1)
            self.assertEqual(out.read_text(encoding="utf-8"), "")

    def test_unknown_backend_returns_two(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            chunks = write_chunks(Path(tmp) / "chunks.jsonl", sample_chunks())
            out = Path(tmp) / "embeddings.jsonl"
            manifest = Path(tmp) / "manifest.json"

            code, _stdout, stderr = self.run_cli(
                [
                    "--chunks",
                    str(chunks),
                    "--out",
                    str(out),
                    "--manifest",
                    str(manifest),
                    "--backend",
                    "nope",
                    "--dimension",
                    "8",
                ]
            )
            self.assertEqual(code, 2)
            self.assertIn("unknown embedding backend", stderr)
            self.assertFalse(out.exists())

    def test_missing_chunks_file_returns_two(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code, _stdout, stderr = self.run_cli(
                [
                    "--chunks",
                    str(Path(tmp) / "missing.jsonl"),
                    "--out",
                    str(Path(tmp) / "embeddings.jsonl"),
                    "--manifest",
                    str(Path(tmp) / "manifest.json"),
                ]
            )
            self.assertEqual(code, 2)
            self.assertIn("chunks file not found", stderr)


class PipelineEmbedCliTest(unittest.TestCase):
    def test_embed_stage_runs_through_main(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            chunks = write_chunks(Path(tmp) / "chunks.jsonl", sample_chunks())
            out = Path(tmp) / "embeddings.jsonl"
            manifest = Path(tmp) / "manifest.json"

            stdout = StringIO()
            stderr = StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = pipeline_main(
                    [
                        "--embed",
                        "--chunks",
                        str(chunks),
                        "--embeddings-out",
                        str(out),
                        "--embeddings-manifest",
                        str(manifest),
                        "--embedding-backend",
                        "hashing",
                        "--embedding-dim",
                        "8",
                    ]
                )

            self.assertEqual(code, 0, stderr.getvalue())
            self.assertTrue(out.exists())
            self.assertTrue(manifest.exists())
            summary = json.loads(stdout.getvalue())
            self.assertEqual(summary["embeddings"], 3)


class ModelConfigEmbeddingTest(unittest.TestCase):
    def test_embedding_defaults_are_positive(self) -> None:
        config = ModelConfig()
        self.assertGreater(config.embedding_dim, 0)
        self.assertGreater(config.embedding_batch_size, 0)
        self.assertIn(
            config.embedding_backend, {"auto", "hashing", "sentence-transformers"}
        )

    def test_rejects_non_positive_dimension(self) -> None:
        with self.assertRaises(ValueError):
            ModelConfig(embedding_dim=0)

    def test_rejects_non_positive_batch_size(self) -> None:
        with self.assertRaises(ValueError):
            ModelConfig(embedding_batch_size=0)


if __name__ == "__main__":
    unittest.main()
