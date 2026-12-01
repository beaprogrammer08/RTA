from __future__ import annotations

from typing import Any, Protocol


class LLMClient(Protocol):
    def generate_json(self, prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        ...

    def embed(self, texts: list[str]) -> list[list[float]]:
        ...


class UnimplementedLLMClient:
    def generate_json(self, prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError("LLM generation is implemented in Phase 3")

    def embed(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError("Embeddings are implemented in Phase 4")
