"""Embedding generation using Sentence Transformers.

Author: Sai Siddharth N
"""

import math
from typing import Sequence
from sentence_transformers import SentenceTransformer

from config import Config


class EmbeddingModel:
    """Wrapper around SentenceTransformer for document and query embeddings."""

    def __init__(self, model_name: str = Config.EMBEDDING_MODEL_NAME) -> None:
        self.model_name = model_name
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        """Lazily load and cache the SentenceTransformer model."""
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Generate normalized dense vector embeddings for a sequence of texts."""
        if not texts:
            raise ValueError("Cannot generate embeddings for an empty text list.")
        cleaned = [t.strip() for t in texts]
        if any(not t for t in cleaned):
            raise ValueError("All texts passed to embed_texts must be non-empty.")

        vectors = self.model.encode(
            cleaned,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [vec.tolist() for vec in vectors]

    def embed_query(self, query: str) -> list[float]:
        """Generate a normalized dense vector embedding for a single user query."""
        if not query or not query.strip():
            raise ValueError("Query text cannot be empty.")
        return self.embed_texts([query.strip()])[0]

    @staticmethod
    def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
        """Compute cosine similarity between two equal-length vectors."""
        if len(vec_a) != len(vec_b) or not vec_a:
            raise ValueError("Vectors must be non-empty and of equal length.")
        dot = sum(a * b for a, b in zip(vec_a, vec_b))
        norm_a = math.sqrt(sum(a * a for a in vec_a))
        norm_b = math.sqrt(sum(b * b for b in vec_b))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)
