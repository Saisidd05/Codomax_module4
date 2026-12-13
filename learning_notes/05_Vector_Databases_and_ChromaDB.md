# 05. Vector Databases and ChromaDB

**Author:** Sai Siddharth N

## What is a Vector Database?
A **vector database** is built to store high-dimensional embeddings alongside raw text and structured metadata, and to run fast **Approximate Nearest Neighbor (ANN)** similarity searches.

## Why ChromaDB?
- Runs locally in Python with zero external server setup.
- `PersistentClient` saves data to disk (`chroma_db/`) so documents survive app restarts.
- Supports metadata filtering (e.g., searching within a single filename) and deletion by ID or filter.

## Preventing Duplicate Indexing
If a user uploads the same file twice, duplicate chunks waste storage and fill up top-$k$ results. We compute a **SHA-256 hash** of the file bytes and check ChromaDB before inserting.

## Code Example
```python
import chromadb

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(
    name="documents",
    metadata={"hnsw:space": "cosine"},
)
```
Note: ChromaDB returns cosine **distance** (`1 - similarity`), so similarity is `1.0 - distance`.
