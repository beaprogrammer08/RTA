from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.clients.vector_store import (
    LocalVectorStore,
    VectorRecord,
    get_vector_store,
    validate_embedding,
)


def make_record(
    record_id: str,
    embedding: list[float],
    metadata: dict[str, object] | None = None,
    document: str | None = None,
) -> VectorRecord:
    return VectorRecord(
        id=record_id,
        embedding=embedding,
        document=document or f"document for {record_id}",
        metadata=metadata or {"chunk_id": record_id},
    )


class LocalVectorStoreTest(unittest.TestCase):
    def test_upsert_query_and_count(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalVectorStore(Path(tmp) / "vectors", collection="test")
            inserted = store.upsert(
                [
                    make_record("a", [1.0, 0.0]),
                    make_record("b", [0.0, 1.0]),
                    make_record("c", [0.9, 0.1]),
                ]
            )

            self.assertEqual(inserted, 3)
            self.assertEqual(store.count(), 3)
            self.assertEqual(store.dimension, 2)
            self.assertEqual(store.list_ids(), ["a", "b", "c"])

            matches = store.query([1.0, 0.0], top_k=3)
            self.assertEqual([match.id for match in matches], ["a", "c", "b"])
            self.assertAlmostEqual(matches[0].score, 1.0, places=6)

    def test_persists_across_instances(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "vectors"
            first = LocalVectorStore(path, collection="test")
            first.upsert([make_record("a", [1.0, 0.0])])

            second = LocalVectorStore(path, collection="test")
            self.assertEqual(second.count(), 1)
            self.assertEqual(second.list_ids(), ["a"])
            self.assertEqual(second.query([1.0, 0.0], top_k=1)[0].id, "a")

    def test_upsert_replaces_existing_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalVectorStore(Path(tmp) / "vectors")
            store.upsert([make_record("a", [1.0, 0.0])])
            store.upsert([make_record("a", [0.0, 1.0])])

            self.assertEqual(store.count(), 1)
            matches = store.query([0.0, 1.0], top_k=1)
            self.assertEqual(matches[0].id, "a")
            self.assertAlmostEqual(matches[0].score, 1.0, places=6)

    def test_dimension_mismatch_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalVectorStore(Path(tmp) / "vectors")
            store.upsert([make_record("a", [1.0, 0.0])])

            with self.assertRaises(ValueError):
                store.upsert([make_record("b", [1.0, 0.0, 0.0])])
            with self.assertRaises(ValueError):
                store.query([1.0, 0.0, 0.0], top_k=1)

    def test_where_filter_matches_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalVectorStore(Path(tmp) / "vectors")
            store.upsert(
                [
                    make_record("a", [1.0, 0.0], {"source_type": "official"}),
                    make_record("b", [1.0, 0.0], {"source_type": "help"}),
                ]
            )

            matches = store.query(
                [1.0, 0.0], top_k=5, where={"source_type": "official"}
            )
            self.assertEqual([match.id for match in matches], ["a"])

    def test_delete_and_list_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalVectorStore(Path(tmp) / "vectors")
            store.upsert([make_record("a", [1.0, 0.0]), make_record("b", [0.0, 1.0])])

            self.assertEqual(store.delete(["a", "missing"]), 1)
            self.assertEqual(store.list_ids(), ["b"])
            self.assertEqual(store.count(), 1)

    def test_empty_batch_does_not_create_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalVectorStore(Path(tmp) / "vectors")
            self.assertEqual(store.upsert([]), 0)
            self.assertFalse(store.exists)
            self.assertEqual(store.count(), 0)

    def test_corrupt_store_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "broken.json"
            path.write_text("{not json}", encoding="utf-8")
            with self.assertRaises(ValueError):
                LocalVectorStore(path)

    def test_collection_mismatch_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "vectors.json"
            LocalVectorStore(path, collection="one").upsert(
                [make_record("a", [1.0, 0.0])]
            )
            with self.assertRaises(ValueError):
                LocalVectorStore(path, collection="two")

    def test_rejects_invalid_records(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalVectorStore(Path(tmp) / "vectors")
            with self.assertRaises(ValueError):
                store.upsert([make_record("", [1.0, 0.0])])
            with self.assertRaises(ValueError):
                store.upsert([make_record("a", [])])
            with self.assertRaises(ValueError):
                store.upsert([make_record("a", [1.0, float("nan")])])

    def test_validate_embedding(self) -> None:
        self.assertEqual(validate_embedding([1, 2.5]), [1.0, 2.5])
        with self.assertRaises(ValueError):
            validate_embedding("not a list")
        with self.assertRaises(ValueError):
            validate_embedding([1.0], expected_dimension=2)


class GetVectorStoreTest(unittest.TestCase):
    def test_local_backend(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store, warning = get_vector_store("local", Path(tmp) / "vectors")
            self.assertIsInstance(store, LocalVectorStore)
            self.assertEqual(warning, "")

    def test_unknown_backend_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                get_vector_store("nope", Path(tmp) / "vectors")

    def test_auto_falls_back_to_local_without_chromadb(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            sys.modules, {"chromadb": None}
        ):
            store, warning = get_vector_store("auto", Path(tmp) / "vectors")
            self.assertIsInstance(store, LocalVectorStore)
            self.assertIn("chromadb unavailable", warning)


if __name__ == "__main__":
    unittest.main()
