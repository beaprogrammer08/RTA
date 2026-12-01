from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REVIEWS_CSV = PROJECT_ROOT / "data" / "reviews_sample.csv"


def _env_str(name: str, default: str) -> str:
    value = os.getenv(name)
    return value if value not in (None, "") else default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw in (None, ""):
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw in (None, ""):
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


@dataclass(frozen=True)
class Paths:
    root: Path
    data: Path
    raw: Path
    loaded: Path
    vector: Path
    prompts: Path
    outputs: Path
    logs: Path

    @classmethod
    def under(cls, root: Path) -> "Paths":
        resolved = Path(root).expanduser().resolve()
        return cls(
            root=resolved,
            data=resolved / "data",
            raw=resolved / "data" / "raw",
            loaded=resolved / "data" / "loaded",
            vector=resolved / "data" / "vector_db",
            prompts=resolved / "prompts",
            outputs=resolved / "outputs",
            logs=resolved / "logs",
        )

    def ensure(self) -> None:
        for path in (
            self.data,
            self.raw,
            self.loaded,
            self.vector,
            self.prompts,
            self.outputs,
            self.logs,
        ):
            path.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class ModelConfig:
    llm_model: str = field(default_factory=lambda: _env_str("LLM_MODEL", "gpt-4o-mini"))
    embedding_model: str = field(
        default_factory=lambda: _env_str("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    )
    temperature: float = field(default_factory=lambda: _env_float("LLM_TEMPERATURE", 0.0))
    seed: int = field(default_factory=lambda: _env_int("LLM_SEED", 42))
    embedding_backend: str = field(
        default_factory=lambda: _env_str("EMBEDDING_BACKEND", "auto")
    )
    embedding_dim: int = field(default_factory=lambda: _env_int("EMBEDDING_DIM", 384))
    embedding_batch_size: int = field(
        default_factory=lambda: _env_int("EMBEDDING_BATCH_SIZE", 32)
    )

    def __post_init__(self) -> None:
        if self.embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive")
        if self.embedding_batch_size <= 0:
            raise ValueError("embedding_batch_size must be positive")


@dataclass(frozen=True)
class VectorStoreConfig:
    backend: str = field(default_factory=lambda: _env_str("VECTOR_BACKEND", "auto"))
    collection: str = field(
        default_factory=lambda: _env_str("VECTOR_COLLECTION", "fee_sources")
    )
    path: str = field(default_factory=lambda: _env_str("VECTOR_DB_PATH", ""))

    def __post_init__(self) -> None:
        if not self.collection.strip():
            raise ValueError("vector collection must not be empty")
        if self.backend not in {"auto", "local", "chroma"}:
            raise ValueError(
                "vector backend must be one of: auto, local, chroma"
            )

    def resolved_path(self, paths: Paths) -> Path:
        if self.path:
            return Path(self.path).expanduser()
        return paths.vector


@dataclass(frozen=True)
class ChunkConfig:
    size_tokens: int = 600
    overlap_tokens: int = 80
    min_chars: int = 80

    def __post_init__(self) -> None:
        if self.size_tokens <= 0:
            raise ValueError("size_tokens must be positive")
        if self.overlap_tokens < 0 or self.overlap_tokens >= self.size_tokens:
            raise ValueError("overlap_tokens must be >= 0 and < size_tokens")
        if self.min_chars < 0:
            raise ValueError("min_chars must be >= 0")


@dataclass(frozen=True)
class ScrapeConfig:
    timeout_seconds: float = 20.0
    max_bytes: int = 5_000_000
    user_agent: str = "review-to-action/0.1 (explicit-source-fetch)"
    allow_private: bool = False

    def __post_init__(self) -> None:
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if self.max_bytes <= 0:
            raise ValueError("max_bytes must be positive")


@dataclass(frozen=True)
class RetrievalConfig:
    top_k: int = 6
    min_official_sources: int = 2

    def __post_init__(self) -> None:
        if self.top_k <= 0:
            raise ValueError("top_k must be positive")
        if self.min_official_sources <= 0:
            raise ValueError("min_official_sources must be positive")
        if self.min_official_sources > self.top_k:
            raise ValueError("min_official_sources must be <= top_k")


@dataclass(frozen=True)
class ReviewConfig:
    min_weeks: int = 8
    max_weeks: int = 12
    max_themes: int = 5
    top_themes: int = 3
    pulse_max_words: int = 250
    explainer_max_bullets: int = 6
    explainer_min_sources: int = 2


@dataclass
class AppConfig:
    paths: Paths
    reviews_csv: Path
    model: ModelConfig = field(default_factory=ModelConfig)
    chunk: ChunkConfig = field(default_factory=ChunkConfig)
    vector: VectorStoreConfig = field(default_factory=VectorStoreConfig)
    scrape: ScrapeConfig = field(default_factory=ScrapeConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    reviews: ReviewConfig = field(default_factory=ReviewConfig)
    dry_run: bool = False

    def ensure_directories(self) -> None:
        self.paths.ensure()

    def as_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))


def load_config(
    *,
    reviews_csv: str | Path | None = None,
    out_dir: str | Path | None = None,
    dry_run: bool = False,
    root: str | Path | None = None,
) -> AppConfig:
    paths = Paths.under(Path(root) if root is not None else PROJECT_ROOT)
    if out_dir is not None:
        paths = replace(paths, outputs=Path(out_dir).expanduser().resolve())
    csv_path = (
        Path(reviews_csv).expanduser().resolve()
        if reviews_csv is not None
        else DEFAULT_REVIEWS_CSV
    )
    return AppConfig(paths=paths, reviews_csv=csv_path, dry_run=dry_run)
