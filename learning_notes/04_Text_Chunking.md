# 04. Document Extraction and Text Chunking

**Author:** Sai Siddharth N

## Document Extraction
Before chunking, raw files must be parsed into clean text:
- **TXT files:** Decoded safely (`utf-8-sig`, `utf-8`, `cp1252`, `latin-1`).
- **PDF files:** Extracted page-by-page using `pypdf.PdfReader`, catching encrypted or corrupted files and empty/scanned PDFs.

## Why Chunking is Necessary
1. Embedding models have token limits (often 256–512 tokens).
2. A whole 50-page PDF has too many topics mixed into one vector, diluting search precision.
3. Smaller chunks let us retrieve only the exact paragraphs needed for a question.

## Chunk Size and Chunk Overlap
- **Chunk Size (e.g., 500 chars):** Controls how much text each vector represents. Too small loses context; too large adds noise.
- **Chunk Overlap (e.g., 100 chars):** Repeats the end of chunk $i$ at the start of chunk $i+1$ so sentences or ideas spanning a boundary are not cut in half.

## Preserving Metadata
Every chunk should store metadata (`source`, `chunk_index`, `file_hash`, `start_char`, `end_char`) so the UI and LLM can cite where each fact came from.
