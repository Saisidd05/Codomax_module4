"""ChromaDB persistent vector store management.

Author: Sai Siddharth N
"""

from pathlib import Path
from typing import Any
import chromadb

from config import Config
from src.text_chunker import TextChunk


class VectorStore:
    """Manages persistent storage, deduplication, deletion, and similarity search in ChromaDB."""

    def __init__(
        self,
        persist_dir: Path | str = Config.CHROMA_PERSIST_DIR,
        collection_name: str = Config.CHROMA_COLLECTION_NAME,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def count_chunks(self) -> int:
        """Return total number of stored chunks in the collection."""
        return self._collection.count()

    def has_document(self, file_hash: str | None = None, filename: str | None = None) -> bool:
        """Check whether a document is already indexed by file_hash or filename."""
        if file_hash:
            res = self._collection.get(where={"file_hash": file_hash}, limit=1)
            if res and res.get("ids"):
                return True
        if filename:
            res = self._collection.get(where={"source": filename}, limit=1)
            if res and res.get("ids"):
                return True
        return False

    def add_document_chunks(
        self,
        chunks: list[TextChunk],
        embeddings: list[list[float]],
        replace_existing: bool = False,
    ) -> int:
        """Store document chunks and their embeddings, preventing duplicate indexing."""
        if not chunks:
            raise ValueError("Cannot add empty chunk list to vector store.")
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings.")

        file_hash = chunks[0].metadata.get("file_hash")
        filename = chunks[0].metadata.get("source")

        if self.has_document(file_hash=file_hash, filename=filename):
            if not replace_existing:
                raise ValueError(
                    f"Document '{filename}' is already indexed. Enable replace to re-index it."
                )
            if filename:
                self.delete_document(filename=filename)
            if file_hash:
                self.delete_document(file_hash=file_hash)

        ids = [chunk.chunk_id for chunk in chunks]
        documents = [chunk.text for chunk in chunks]
        metadatas = [chunk.metadata for chunk in chunks]

        self._collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )
        return len(chunks)

    def delete_document(
        self, filename: str | None = None, file_hash: str | None = None
    ) -> int:
        """Delete all chunks belonging to a document by filename or file_hash."""
        if not filename and not file_hash:
            raise ValueError("Provide either filename or file_hash to delete a document.")

        where_filter: dict[str, Any] = (
            {"source": filename} if filename else {"file_hash": file_hash}
        )
        existing = self._collection.get(where=where_filter)
        ids_to_delete = existing.get("ids", []) if existing else []
        if not ids_to_delete:
            return 0
        self._collection.delete(ids=ids_to_delete)
        return len(ids_to_delete)

    def list_indexed_documents(self) -> list[dict[str, Any]]:
        """Return a summary list of all unique documents currently indexed."""
        total = self._collection.count()
        if total == 0:
            return []

        data = self._collection.get(include=["metadatas"])
        metadatas = data.get("metadatas") or []

        docs_map: dict[str, dict[str, Any]] = {}
        for meta in metadatas:
            if not meta:
                continue
            source = str(meta.get("source", "unknown"))
            if source not in docs_map:
                docs_map[source] = {
                    "filename": source,
                    "file_hash": meta.get("file_hash", ""),
                    "file_type": meta.get("file_type", "unknown"),
                    "page_count": meta.get("page_count"),
                    "chunk_count": 0,
                }
            docs_map[source]["chunk_count"] += 1

        return sorted(docs_map.values(), key=lambda d: d["filename"].lower())

    def query(
        self,
        query_embedding: list[float],
        top_k: int = 4,
        filename_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query the vector store and return top-k matching chunks with similarity scores."""
        total = self._collection.count()
        if total == 0:
            return []

        n_results = min(max(top_k, 1), total)
        query_kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if filename_filter:
            query_kwargs["where"] = {"source": filename_filter}

        results = self._collection.query(**query_kwargs)
        ids = (results.get("ids") or [[]])[0]
        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        dists = (results.get("distances") or [[]])[0]

        matches: list[dict[str, Any]] = []
        for chunk_id, text, meta, dist in zip(ids, docs, metas, dists):
            # ChromaDB cosine distance is (1 - cosine_similarity)
            similarity = max(0.0, min(1.0, 1.0 - float(dist)))
            matches.append(
                {
                    "chunk_id": chunk_id,
                    "text": text,
                    "metadata": meta or {},
                    "distance": float(dist),
                    "similarity": similarity,
                }
            )
        return matches

    def clear_all(self) -> None:
        """Delete all documents from the collection and recreate it empty."""
        self._client.delete_collection(name=self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
