# 01. Retrieval-Augmented Generation (RAG) Concepts

**Author:** Sai Siddharth N

## What is RAG?
**Retrieval-Augmented Generation (RAG)** is a design pattern that pairs a Large Language Model (LLM) with an external knowledge retrieval step. Instead of asking the LLM to answer from memory alone, the system first searches your documents, fetches the most relevant excerpts, and includes them in the prompt.

## Why RAG Matters
- **Fresh knowledge:** You can add or update documents anytime without retraining the model.
- **Grounded answers:** The LLM bases its response on verified text rather than guessing.
- **Traceable sources:** You can display exact filenames and chunk IDs to the user.

## End-to-End RAG Flow
1. **Load:** Extract text from PDF or TXT files.
2. **Chunk:** Split long text into smaller overlapping pieces.
3. **Embed:** Convert each chunk into a numerical vector.
4. **Store:** Save vectors and metadata in a vector database (ChromaDB).
5. **Retrieve:** Embed the user's question and find the top-$k$ most similar chunks.
6. **Generate:** Send the retrieved chunks + question to Google Gemini with strict grounding instructions.

## Minimal Code Example
```python
chunks = retriever.retrieve("What embedding model is used?", top_k=3)
prompt = build_rag_prompt("What embedding model is used?", chunks)
# Pass prompt to Gemini with system instructions to answer only from context
```
