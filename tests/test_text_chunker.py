"""Unit tests for text_chunker.py."""

import pytest

from src.text_chunker import chunk_text


def test_chunk_generation_and_metadata() -> None:
    text = " ".join(f"Sentence {i} explains vector databases and embeddings." for i in range(30))
    chunks = chunk_text(
        text=text,
        filename="sample.txt",
        file_hash="abc123def4567890",
        chunk_size=200,
        chunk_overlap=50,
        extra_metadata={"file_type": "txt"},
    )
    assert len(chunks) > 1
    for idx, chunk in enumerate(chunks):
        assert chunk.text
        assert chunk.metadata["source"] == "sample.txt"
        assert chunk.metadata["file_hash"] == "abc123def4567890"
        assert chunk.metadata["chunk_index"] == idx
        assert chunk.metadata["total_chunks"] == len(chunks)
        assert chunk.metadata["file_type"] == "txt"


def test_chunk_overlap_preserves_context() -> None:
    words = [f"word{i}" for i in range(80)]
    text = " ".join(words)
    chunks = chunk_text(
        text=text,
        filename="overlap.txt",
        file_hash="1111222233334444",
        chunk_size=120,
        chunk_overlap=40,
    )
    assert len(chunks) >= 2
    first_tail_words = set(chunks[0].text.split()[-4:])
    second_head_words = set(chunks[1].text.split()[:10])
    assert first_tail_words.intersection(second_head_words)


def test_invalid_chunk_parameters() -> None:
    with pytest.raises(ValueError):
        chunk_text("Some text", "a.txt", "hash1234567890", chunk_size=20, chunk_overlap=5)

    with pytest.raises(ValueError):
        chunk_text("Some text", "a.txt", "hash1234567890", chunk_size=200, chunk_overlap=200)

    with pytest.raises(ValueError):
        chunk_text("Some text", "a.txt", "hash1234567890", chunk_size=200, chunk_overlap=-1)
