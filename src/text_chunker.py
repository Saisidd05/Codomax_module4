"""Text chunking with configurable chunk size, overlap, and metadata preservation.

Author: Sai Siddharth N
"""

from dataclasses import dataclass
from typing import Any

from src.utils import validate_positive_int


@dataclass(frozen=True)
class TextChunk:
    """A single text chunk with unique ID and provenance metadata."""

    chunk_id: str
    text: str
    metadata: dict[str, Any]


def _find_split_boundary(text: str, start: int, target_end: int) -> int:
    """Find a clean boundary near target_end (paragraph, sentence, or word)."""
    if target_end >= len(text):
        return len(text)

    window_start = max(start + (target_end - start) // 2, start)
    window = text[window_start:target_end]

    for sep in ("\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " "):
        idx = window.rfind(sep)
        if idx != -1:
            candidate = window_start + idx + len(sep)
            if candidate > start:
                return candidate

    return target_end


def chunk_text(
    text: str,
    filename: str,
    file_hash: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
    extra_metadata: dict[str, Any] | None = None,
) -> list[TextChunk]:
    """Split text into overlapping chunks while preserving contextual metadata."""
    validate_positive_int(chunk_size, "chunk_size", minimum=50)
    validate_positive_int(chunk_overlap, "chunk_overlap", minimum=0)
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be strictly less than chunk_size.")

    cleaned = text.strip()
    if not cleaned:
        return []

    raw_segments: list[tuple[int, int, str]] = []
    start = 0
    text_len = len(cleaned)

    while start < text_len:
        target_end = min(start + chunk_size, text_len)
        end = _find_split_boundary(cleaned, start, target_end)
        segment = cleaned[start:end].strip()
        if segment:
            raw_segments.append((start, end, segment))

        if end >= text_len:
            break

        next_start = max(end - chunk_overlap, start + 1)
        # Align next_start forward to avoid starting mid-word when stepping back
        if next_start > 0 and next_start < text_len and cleaned[next_start - 1] not in (" ", "\n"):
            space_idx = cleaned.find(" ", next_start, end)
            if space_idx != -1 and space_idx + 1 < end:
                next_start = space_idx + 1
        start = next_start

    total_chunks = len(raw_segments)
    base_meta: dict[str, Any] = dict(extra_metadata) if extra_metadata else {}

    chunks: list[TextChunk] = []
    for idx, (s_char, e_char, seg_text) in enumerate(raw_segments):
        chunk_id = f"{file_hash[:12]}_chunk_{idx}"
        metadata: dict[str, Any] = {
            **base_meta,
            "source": filename,
            "file_hash": file_hash,
            "chunk_index": idx,
            "total_chunks": total_chunks,
            "start_char": s_char,
            "end_char": e_char,
        }
        chunks.append(TextChunk(chunk_id=chunk_id, text=seg_text, metadata=metadata))

    return chunks
