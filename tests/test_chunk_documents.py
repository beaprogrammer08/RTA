from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

from src.chunk_documents import (
    ChunkConfig,
    chunk_documents,
    read_documents,
    split_text,
    write_chunks_jsonl,
)
from src.chunk_documents import main as chunk_main


def write_documents(path: Path, documents: list[dict[str, object]]) -> Path:
    with path.open("w", encoding="utf-8") as handle:
        for document in documents:
            handle.write(json.dumps(document) + "\n")
    return path


class SplitTextTest(unittest.TestCase):
    def test_short_document_is_single_chunk(self) -> None:
        text = "Short but valid text."
        spans = split_text(text, size_tokens=10, overlap_tokens=2, min_chars=1)

        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0].start, 0)
        self.assertEqual(spans[0].end, len(text))
        self.assertEqual(spans[0].text, text)

    def test_long_document_has_overlap_and_valid_offsets(self) -> None:
        text = "Exit load applies within one year. " * 50
        size_tokens = 20
        overlap_tokens = 5
        min_chars = 10
        spans = split_text(
            text,
            size_tokens=size_tokens,
            overlap_tokens=overlap_tokens,
            min_chars=min_chars,
        )

        self.assertGreater(len(spans), 1)
        max_chars = size_tokens * 4
        for span in spans:
            self.assertEqual(span.text, text[span.start:span.end].strip())
            self.assertGreater(span.end, span.start)

        for span in spans[:-1]:
            self.assertLessEqual(span.end - span.start, max_chars)

        overlaps = [
            spans[index + 1].start < spans[index].end for index in range(len(spans) - 1)
        ]
        self.assertTrue(any(overlaps))

    def test_starts_strictly_increase(self) -> None:
        text = "Sentence one. Sentence two. Sentence three. " * 30
        spans = split_text(text, size_tokens=10, overlap_tokens=2, min_chars=5)
        starts = [span.start for span in spans]
        self.assertEqual(starts, sorted(starts))
        self.assertEqual(len(starts), len(set(starts)))


class ChunkDocumentsTest(unittest.TestCase):
    def config(self, **overrides: int) -> ChunkConfig:
        values = {"size_tokens": 10, "overlap_tokens": 2, "min_chars": 5}
        values.update(overrides)
        return ChunkConfig(**values)

    def test_dedupes_identical_chunks(self) -> None:
        text = "Same paragraph. " * 40
        result = chunk_documents(
            [
                {"doc_id": "d1", "text": text, "source_url": "https://example.com/1"},
                {"doc_id": "d2", "text": text, "source_url": "https://example.com/2"},
            ],
            config=self.config(overlap_tokens=0, min_chars=1),
        )

        self.assertGreater(result.duplicates_removed, 0)
        hashes = [chunk.content_hash for chunk in result.chunks]
        self.assertEqual(len(hashes), len(set(hashes)))

    def test_skips_empty_and_missing_ids(self) -> None:
        result = chunk_documents(
            [
                {"doc_id": "", "text": "No id."},
                {"doc_id": "empty", "text": "   \n"},
                {"doc_id": "ok", "text": "Valid text here.", "source_url": "https://example.com"},
            ],
            config=self.config(),
        )

        self.assertEqual(result.documents, 1)
        self.assertEqual(len(result.chunks), 1)
        self.assertEqual(len(result.skipped_documents), 2)
        self.assertEqual(result.chunks[0].doc_id, "ok")
        self.assertEqual(result.chunks[0].source_url, "https://example.com")

    def test_chunk_ids_are_stable(self) -> None:
        documents = [{"doc_id": "stable", "text": "Stable text. " * 20}]
        first = chunk_documents(documents, config=self.config())
        second = chunk_documents(documents, config=self.config())
        self.assertEqual(
            [chunk.chunk_id for chunk in first.chunks],
            [chunk.chunk_id for chunk in second.chunks],
        )

    def test_short_tail_is_merged_into_previous_chunk(self) -> None:
        text = "A" * 60 + "B" * 15
        spans = split_text(text, size_tokens=15, overlap_tokens=0, min_chars=20)
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0].end, len(text))

    def test_propagates_source_metadata(self) -> None:
        result = chunk_documents(
            [
                {
                    "doc_id": "d1",
                    "text": "Official exit load text.",
                    "source_url": "https://example.com/fees",
                    "source_type": "official",
                    "fetched_at": "2026-01-01T00:00:00+00:00",
                }
            ],
            config=self.config(),
        )

        chunk = result.chunks[0]
        self.assertEqual(chunk.source_type, "official")
        self.assertEqual(chunk.fetched_at, "2026-01-01T00:00:00+00:00")
        self.assertEqual(chunk.as_dict()["source_type"], "official")

    def test_defaults_source_type_to_support(self) -> None:
        result = chunk_documents(
            [{"doc_id": "d1", "text": "Unclassified source text."}],
            config=self.config(),
        )
        self.assertEqual(result.chunks[0].source_type, "support")


class ReadDocumentsTest(unittest.TestCase):
    def test_missing_file_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            read_documents("/nonexistent/documents.jsonl")

    def test_invalid_json_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "documents.jsonl"
            path.write_text("{not-json}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_documents(path)

    def test_blank_lines_are_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "documents.jsonl"
            path.write_text(
                '\n{"doc_id": "a", "text": "one"}\n\n{"doc_id": "b", "text": "two"}\n',
                encoding="utf-8",
            )
            documents = read_documents(path)
            self.assertEqual(len(documents), 2)


class ChunkCliTest(unittest.TestCase):
    def make_documents(self, directory: Path) -> Path:
        text = " ".join(
            f"Review {index} mentions exit load confusion for scheme {index}."
            for index in range(40)
        )
        return write_documents(
            directory / "documents.jsonl",
            [{"doc_id": "d1", "text": text}],
        )

    def test_cli_dry_run_does_not_write(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            documents = self.make_documents(directory)
            output = directory / "chunks.jsonl"
            stdout = StringIO()

            with redirect_stdout(stdout):
                code = chunk_main(
                    [
                        "--documents",
                        str(documents),
                        "--out",
                        str(output),
                        "--dry-run",
                    ]
                )

            self.assertEqual(code, 0)
            self.assertFalse(output.exists())
            summary = json.loads(stdout.getvalue())
            self.assertGreater(summary["chunks"], 0)
            self.assertTrue(summary["dry_run"])

    def test_cli_writes_chunks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            documents = self.make_documents(directory)
            output = directory / "chunks.jsonl"
            stdout = StringIO()

            with redirect_stdout(stdout):
                code = chunk_main(
                    [
                        "--documents",
                        str(documents),
                        "--out",
                        str(output),
                        "--size-tokens",
                        "10",
                        "--overlap-tokens",
                        "2",
                        "--min-chars",
                        "5",
                    ]
                )

            self.assertEqual(code, 0)
            self.assertTrue(output.exists())
            lines = output.read_text(encoding="utf-8").splitlines()
            self.assertGreater(len(lines), 1)
            payload = json.loads(lines[0])
            self.assertIn("text", payload)
            self.assertIn("chunk_id", payload)
            self.assertIn("start_char", payload)
            summary = json.loads(stdout.getvalue())
            self.assertEqual(summary["output"], str(output))

    def test_cli_rejects_invalid_chunk_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            documents = self.make_documents(directory)
            stderr = StringIO()

            with redirect_stderr(stderr):
                code = chunk_main(
                    [
                        "--documents",
                        str(documents),
                        "--size-tokens",
                        "10",
                        "--overlap-tokens",
                        "10",
                    ]
                )

            self.assertEqual(code, 2)
            self.assertIn("overlap_tokens", stderr.getvalue())

    def test_write_chunks_jsonl_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            result = chunk_documents(
                [{"doc_id": "d1", "text": "Round trip text. " * 10}],
                config=ChunkConfig(size_tokens=10, overlap_tokens=0, min_chars=1),
            )
            output = write_chunks_jsonl(result.chunks, directory / "chunks.jsonl")
            lines = output.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), len(result.chunks))
            first = json.loads(lines[0])
            self.assertEqual(first["text"], result.chunks[0].text)


if __name__ == "__main__":
    unittest.main()
