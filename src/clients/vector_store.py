from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Protocol


@dataclass(frozen=True)
class VectorRecord:
    id: str
    embedding: list[float]
    document: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class VectorMatch:
    id: str
    document: str
    metadata: dict[str, Any]
    score: float


class VectorStore(Protocol):
    def upsert(self, records: list[VectorRecord]) -> int:
        ...

    def query(
        self,
        embedding: list[float],
        top_k: int,
        where: dict[str, Any] | None = None,
    ) -> list[VectorMatch]:
        ...

    def count(self) -> int:
        ...

    def list_ids(self) -> list[str]:
        ...

    def delete(self, ids: Iterable[str]) -> int:
        ...


def validate_embedding(
    embedding: Any, expected_dimension: int | None = None
) -> list[float]:
    if not isinstance(embedding, (list, tuple)):
        raise ValueError("embedding must be a list of numbers")
    if not embedding:
        raise ValueError("embedding must not be empty")
    values: list[float] = []
    for value in embedding:
        if not isinstance(value, (int, float)):
            raise ValueError("embedding contains a non-numeric value")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("embedding contains a non-finite value")
        values.append(number)
    if expected_dimension is not None and len(values) != expected_dimension:
        raise ValueError(
            f"embedding has dimension {len(values)}, expected {expected_dimension}"
        )
    return values


def _validate_record(record: VectorRecord) -> tuple[str, list[float], str, dict[str, Any]]:
    if not isinstance(record, VectorRecord):
        raise ValueError("record must be a VectorRecord")
    record_id = str(record.id).strip()
    if not record_id:
        raise ValueError("record id must not be empty")
    embedding = validate_embedding(record.embedding)
    if not isinstance(record.document, str):
        raise ValueError(f"document for {record_id} must be a string")
    if not isinstance(record.metadata, dict):
        raise ValueError(f"metadata for {record_id} must be a dict")
    return record_id, embedding, record.document, dict(record.metadata)


def _matches_where(metadata: dict[str, Any], where: dict[str, Any] | None) -> bool:
    if not where:
        return True
    for key, expected in where.items():
        if metadata.get(key) != expected:
            return False
    return True


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right))
    norm_left = math.sqrt(sum(a * a for a in left))
    norm_right = math.sqrt(sum(b * b for b in right))
    if norm_left == 0.0 or norm_right == 0.0:
        return 0.0
    return dot / (norm_left * norm_right)


class LocalVectorStore:
    """A small persistent vector index backed by a JSON file.

    It provides the same core operations as a hosted vector DB (upsert, query,
    count, delete) without requiring a heavy dependency, so offline tests and
    demos can validate the pipeline.
    """

    def __init__(
        self,
        path: str | Path,
        collection: str = "fee_sources",
        dimension: int | None = None,
    ) -> None:
        if not str(collection).strip():
            raise ValueError("collection must not be empty")
        if dimension is not None and dimension <= 0:
            raise ValueError("dimension must be positive")
        raw_path = Path(path).expanduser()
        if raw_path.suffix == ".json":
            self.path = raw_path
        else:
            safe_collection = "".join(
                char if char.isalnum() or char in "-_." else "_"
                for char in collection
            )
            self.path = raw_path / f"{safe_collection or 'vector_store'}.json"
        self.collection = collection
        self._expected_dimension = dimension
        self._dimension: int | None = None
        self._records: dict[str, dict[str, Any]] = {}
        self._load()

    @property
    def exists(self) -> bool:
        return self.path.exists()

    @property
    def dimension(self) -> int | None:
        return self._dimension

    def _load(self) -> None:
        if not self.path.exists():
            return
        if self.path.is_dir():
            raise ValueError(f"vector store path is a directory: {self.path}")
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid vector store file {self.path}: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"vector store file {self.path} is not a JSON object")

        stored_collection = data.get("collection")
        if stored_collection is not None and stored_collection != self.collection:
            raise ValueError(
                f"vector store collection is {stored_collection!r}, "
                f"expected {self.collection!r}"
            )

        stored_dimension = data.get("dimension")
        if stored_dimension is not None:
            if not isinstance(stored_dimension, int) or stored_dimension <= 0:
                raise ValueError("stored vector dimension must be a positive integer")
            if (
                self._expected_dimension is not None
                and stored_dimension != self._expected_dimension
            ):
                raise ValueError(
                    f"stored vector dimension is {stored_dimension}, "
                    f"expected {self._expected_dimension}"
                )
            self._dimension = stored_dimension

        records = data.get("records", {})
        if not isinstance(records, dict):
            raise ValueError("vector store records must be an object")

        loaded: dict[str, dict[str, Any]] = {}
        for key, value in records.items():
            if not isinstance(value, dict):
                raise ValueError(f"vector record {key!r} is not an object")
            record_id = str(key).strip()
            if not record_id:
                raise ValueError("vector record id must not be empty")
            embedding = validate_embedding(value.get("embedding"), self._dimension)
            if self._dimension is None:
                self._dimension = len(embedding)
            document = value.get("document", "")
            if not isinstance(document, str):
                raise ValueError(f"document for {record_id} must be a string")
            metadata = value.get("metadata", {})
            if not isinstance(metadata, dict):
                raise ValueError(f"metadata for {record_id} must be an object")
            loaded[record_id] = {
                "embedding": embedding,
                "document": document,
                "metadata": dict(metadata),
            }
        self._records = loaded

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "collection": self.collection,
            "dimension": self._dimension,
            "records": self._records,
        }
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        tmp.replace(self.path)

    def upsert(self, records: list[VectorRecord]) -> int:
        records = list(records)
        if not records:
            return 0

        prepared: list[tuple[str, list[float], str, dict[str, Any]]] = []
        for record in records:
            record_id, embedding, document, metadata = _validate_record(record)
            if self._dimension is None:
                self._dimension = len(embedding)
            elif len(embedding) != self._dimension:
                raise ValueError(
                    f"embedding for {record_id} has dimension {len(embedding)}, "
                    f"expected {self._dimension}"
                )
            prepared.append((record_id, embedding, document, metadata))

        for record_id, embedding, document, metadata in prepared:
            self._records[record_id] = {
                "embedding": embedding,
                "document": document,
                "metadata": metadata,
            }
        self._save()
        return len(prepared)

    def query(
        self,
        embedding: list[float],
        top_k: int,
        where: dict[str, Any] | None = None,
    ) -> list[VectorMatch]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        query_vector = validate_embedding(embedding, self._dimension)
        matches: list[VectorMatch] = []
        for record_id, record in self._records.items():
            metadata = record["metadata"]
            if not _matches_where(metadata, where):
                continue
            matches.append(
                VectorMatch(
                    id=record_id,
                    document=record["document"],
                    metadata=dict(metadata),
                    score=_cosine_similarity(query_vector, record["embedding"]),
                )
            )
        matches.sort(key=lambda match: (-match.score, match.id))
        return matches[:top_k]

    def count(self) -> int:
        return len(self._records)

    def list_ids(self) -> list[str]:
        return sorted(self._records)

    def delete(self, ids: Iterable[str]) -> int:
        removed = 0
        for record_id in ids:
            if record_id in self._records:
                del self._records[record_id]
                removed += 1
        if removed:
            self._save()
        return removed


class ChromaVectorStore:
    """Chroma-backed store used when the optional `vector` extra is installed."""

    def __init__(
        self,
        path: str | Path,
        collection: str = "fee_sources",
        dimension: int | None = None,
    ) -> None:
        if not str(collection).strip():
            raise ValueError("collection must not be empty")
        if dimension is not None and dimension <= 0:
            raise ValueError("dimension must be positive")
        try:
            import chromadb
        except ImportError as exc:
            raise RuntimeError(
                "chromadb is not installed; install with: pip install -e '.[vector]'"
            ) from exc

        self.path = Path(path).expanduser()
        self.path.mkdir(parents=True, exist_ok=True)
        self.collection = collection
        self._dimension = dimension
        self._client = chromadb.PersistentClient(path=str(self.path))
        self._collection = self._client.get_or_create_collection(
            name=collection,
            metadata={"hnsw:space": "cosine"},
        )

    @property
    def exists(self) -> bool:
        return True

    @property
    def dimension(self) -> int | None:
        return self._dimension

    def upsert(self, records: list[VectorRecord]) -> int:
        records = list(records)
        if not records:
            return 0

        ids: list[str] = []
        embeddings: list[list[float]] = []
        documents: list[str] = []
        metadatas: list[dict[str, Any]] = []
        for record in records:
            record_id, embedding, document, metadata = _validate_record(record)
            if self._dimension is None:
                self._dimension = len(embedding)
            elif len(embedding) != self._dimension:
                raise ValueError(
                    f"embedding for {record_id} has dimension {len(embedding)}, "
                    f"expected {self._dimension}"
                )
            ids.append(record_id)
            embeddings.append(embedding)
            documents.append(document)
            metadatas.append(metadata)

        self._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )
        return len(ids)

    def query(
        self,
        embedding: list[float],
        top_k: int,
        where: dict[str, Any] | None = None,
    ) -> list[VectorMatch]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        query_vector = validate_embedding(embedding, self._dimension)
        result = self._collection.query(
            query_embeddings=[query_vector],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        ids = (result.get("ids") or [[]])[0]
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]

        matches: list[VectorMatch] = []
        for record_id, document, metadata, distance in zip(
            ids, documents, metadatas, distances
        ):
            score = 1.0 - float(distance) if distance is not None else 0.0
            matches.append(
                VectorMatch(
                    id=str(record_id),
                    document=document or "",
                    metadata=dict(metadata or {}),
                    score=score,
                )
            )
        return matches

    def count(self) -> int:
        return int(self._collection.count())

    def list_ids(self) -> list[str]:
        result = self._collection.get()
        return sorted(str(record_id) for record_id in result.get("ids", []))

    def delete(self, ids: Iterable[str]) -> int:
        record_ids = [str(record_id) for record_id in ids]
        if not record_ids:
            return 0
        self._collection.delete(ids=record_ids)
        return len(record_ids)


def get_vector_store(
    backend: str,
    path: str | Path,
    collection: str = "fee_sources",
    dimension: int | None = None,
) -> tuple[VectorStore, str]:
    if backend == "local":
        return LocalVectorStore(path, collection, dimension), ""
    if backend == "chroma":
        return ChromaVectorStore(path, collection, dimension), ""
    if backend == "auto":
        try:
            return ChromaVectorStore(path, collection, dimension), ""
        except Exception as exc:
            return (
                LocalVectorStore(path, collection, dimension),
                f"chromadb unavailable ({exc}); using local JSON vector store",
            )
    raise ValueError(f"unknown vector store backend: {backend}")


class UnimplementedVectorStore:
    def upsert(self, records: list[VectorRecord]) -> int:
        raise NotImplementedError("Vector storage is implemented in Phase 5")

    def query(
        self,
        embedding: list[float],
        top_k: int,
        where: dict[str, Any] | None = None,
    ) -> list[VectorMatch]:
        raise NotImplementedError("Vector search is implemented in Phase 5")

    def count(self) -> int:
        raise NotImplementedError("Vector storage is implemented in Phase 5")

    def list_ids(self) -> list[str]:
        raise NotImplementedError("Vector storage is implemented in Phase 5")

    def delete(self, ids: Iterable[str]) -> int:
        raise NotImplementedError("Vector storage is implemented in Phase 5")
