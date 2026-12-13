"""Unit tests for embeddings, vector_store, and retriever."""

from pathlib import Path
import pytest

from src.embeddings import EmbeddingModel
from src.retriever import Retriever
from src.text_chunker import TextChunk
from src.vector_store import VectorStore


class DeterministicEmbeddingStub:
    """Fast deterministic embedding stub for isolated vector store and retrieval tests."""

    @staticmethod
    def _encode(text: str) -> list[float]:
        t = text.lower()
        # 4-dimensional semantic stub: [chromadb/vector, python/code, cooking/food, finance]
        vec = [
            1.0 if any(k in t for k in ("chroma", "vector", "embedding", "rag")) else 0.1,
            1.0 if any(k in t for k in ("python", "streamlit", "code")) else 0.1,
            1.0 if any(k in t for k in ("pasta", "recipe", "cook")) else 0.1,
            1.0 if any(k in t for k in ("budget", "tax", "invoice")) else 0.1,
        ]
        norm = sum(x * x for x in vec) ** 0.5
        return [x / norm for x in vec]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._encode(query)


def test_embedding_cosine_similarity() -> None:
    sim_same = EmbeddingModel.cosine_similarity([1.0, 0.0], [1.0, 0.0])
    sim_ortho = EmbeddingModel.cosine_similarity([1.0, 0.0], [0.0, 1.0])
    assert sim_same == pytest.approx(1.0)
    assert sim_ortho == pytest.approx(0.0)


def test_vector_store_insert_dedup_retrieve_and_delete(tmp_path: Path) -> None:
    store = VectorStore(persist_dir=tmp_path / "chroma", collection_name="test_collection")
    embedder = DeterministicEmbeddingStub()

    chunks = [
        TextChunk(
            chunk_id="hash1_0",
            text="ChromaDB stores vector embeddings for fast similarity search.",
            metadata={"source": "rag.txt", "file_hash": "hash1", "chunk_index": 0, "file_type": "txt"},
        ),
        TextChunk(
            chunk_id="hash1_1",
            text="A pasta recipe requires boiling water and fresh tomatoes.",
            metadata={"source": "rag.txt", "file_hash": "hash1", "chunk_index": 1, "file_type": "txt"},
        ),
    ]
    vectors = embedder.embed_texts([c.text for c in chunks])
    added = store.add_document_chunks(chunks, vectors)
    assert added == 2
    assert store.count_chunks() == 2

    # Duplicate indexing must raise ValueError unless replace_existing=True
    with pytest.raises(ValueError):
        store.add_document_chunks(chunks, vectors, replace_existing=False)

    retriever = Retriever(embedding_model=embedder, vector_store=store)  # type: ignore[arg-type]
    results = retriever.retrieve("How does ChromaDB store vector embeddings?", top_k=2)
    assert len(results) == 2
    assert results[0].source == "rag.txt"
    assert "ChromaDB" in results[0].text
    assert results[0].similarity_score >= results[1].similarity_score

    deleted = store.delete_document(filename="rag.txt")
    assert deleted == 2
    assert store.count_chunks() == 0
