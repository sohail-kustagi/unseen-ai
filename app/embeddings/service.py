"""Local CPU/ONNX Embedding Service using fastembed (zero PyTorch/CUDA footprint)."""

from __future__ import annotations

import math
from functools import lru_cache

from fastembed import TextEmbedding

from app.config import get_settings


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return vec
    return [v / norm for v in vec]


class EmbeddingService:
    def __init__(self, model_name: str, dimension: int, version: str) -> None:
        self.model_name = model_name
        self.dimension = dimension
        self.version = version
        self._model: TextEmbedding | None = None

    def _ensure_model(self) -> TextEmbedding:
        if self._model is None:
            self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        model = self._ensure_model()
        vectors = list(model.embed(texts))
        result: list[list[float]] = []
        for vec in vectors:
            py_vec = [float(x) for x in vec.tolist()]
            if len(py_vec) != self.dimension:
                raise ValueError(f"Expected embedding dim {self.dimension}, got {len(py_vec)}")
            result.append(_l2_normalize(py_vec))
        return result


@lru_cache(maxsize=1)
def get_embedding_service() -> EmbeddingService:
    settings = get_settings()
    return EmbeddingService(
        model_name=settings.embeddings.model_name,
        dimension=settings.embeddings.dimension,
        version=settings.embeddings.version,
    )
