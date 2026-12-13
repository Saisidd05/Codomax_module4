# 03. Embeddings and Semantic Similarity

**Author:** Sai Siddharth N

## What are Embeddings?
An **embedding** is a fixed-length list of floating-point numbers (a vector) that represents the semantic meaning of text. For example, `all-MiniLM-L6-v2` turns any sentence into a 384-dimensional vector.

## Why Numerical Vectors?
Keyword search only matches exact words ("car" will not match "automobile"). Embeddings capture **meaning**, so "How do I reset my password?" and "Recovering account login" have vectors that point in a similar direction.

## Cosine Similarity
Cosine similarity measures the angle between two vectors on a scale from `-1` to `1` (or `0` to `1` for normalized positive-aligned text embeddings):
- **1.0:** Identical meaning/direction.
- **0.0:** Unrelated (orthogonal).

## Code Example
```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")
vectors = model.encode(
    ["Resetting a user password", "How to recover account login"],
    normalize_embeddings=True,
)
similarity = float(vectors[0] @ vectors[1])
print(f"Cosine similarity: {similarity:.3f}")
```
