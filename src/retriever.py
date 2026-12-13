"""Semantic retrieval module connecting query embeddings with ChromaDB.

Author: Sai Siddharth N
"""

from dataclasses import dataclass
from typing import Any

from src.embeddings import EmbeddingModel
from src.utils import validate_positive_int
from src.vector_store import VectorStore


@dataclass(frozen=True)
class RetrievedChunk:
    """Represents a retrieved document chunk with relevance score and source metadata."""

    chunk_id: str
    text: str
    source: str
    chunk_index: int
    similarity_score: float
    metadata: dict[str, Any]


class Retriever:
    """Retrieves top-k semantically relevant chunks for a natural-language query."""

    def __init__(self, embedding_model: EmbeddingModel, vector_store: VectorStore) -> None:
        self.embedding_model = embedding_model
        self.vector_store = vector_store

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        min_similarity: float = 0.0,
        filename_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        """Embed the query and retrieve the most relevant chunks."""
        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")
        validate_positive_int(top_k, "top_k", minimum=1)

        query_embedding = self.embedding_model.embed_query(query.strip())
        raw_matches = self.vector_store.query(
            query_embedding=query_embedding,
            top_k=top_k,
            filename_filter=filename_filter,
        )

        retrieved: list[RetrievedChunk] = []
        for item in raw_matches:
            score = float(item["similarity"])
            if score < min_similarity:
                continue
            meta = item.get("metadata", {})
            retrieved.append(
                RetrievedChunk(
                    chunk_id=item["chunk_id"],
                    text=item["text"],
                    source=str(meta.get("source", "unknown")),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    similarity_score=score,
                    metadata=meta,
                )
            )
        return retrieved
