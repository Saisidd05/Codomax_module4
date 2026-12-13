# 06. RAG Evaluation and Retrieval Quality

**Author:** Sai Siddharth N

## Two Halves of RAG Quality
A RAG system can fail in two places:
1. **Retrieval failure:** The right chunk was never found (bad chunking, wrong `top_k`, or weak query phrasing).
2. **Generation failure:** The right chunk was retrieved, but the LLM ignored it or hallucinated.

## Practical Metrics to Check
- **Context Recall / Hit Rate:** Does the expected source chunk appear in the top-$k$ results?
- **Similarity Score Distribution:** Are retrieved chunks genuinely close (e.g., `> 0.30`), or are irrelevant chunks sneaking in?
- **Faithfulness (Groundedness):** Is every statement in the LLM answer supported by the retrieved excerpts?
- **Negative / Unanswerable Queries:** Does the system correctly refuse to answer when the topic is absent from the documents?

## Improving Retrieval Quality
- Tune `chunk_size` and `chunk_overlap` to match document structure.
- Apply a `min_similarity` threshold to filter out weak matches.
- Use metadata filters when the user wants answers from a specific file.
