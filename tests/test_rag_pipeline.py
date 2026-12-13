"""Unit tests for rag_pipeline.py."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import pytest

from src.rag_pipeline import RAGPipeline, build_rag_prompt
from src.retriever import RetrievedChunk


def _sample_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="abc_0",
        text="Module 04 uses ChromaDB for persistent local vector storage.",
        source="sample_faq.txt",
        chunk_index=0,
        similarity_score=0.88,
        metadata={"source": "sample_faq.txt", "chunk_index": 0},
    )


def test_build_rag_prompt_includes_context_and_question() -> None:
    prompt = build_rag_prompt("Which vector DB is used?", [_sample_chunk()])
    assert "sample_faq.txt" in prompt
    assert "ChromaDB" in prompt
    assert "Which vector DB is used?" in prompt


def test_missing_context_returns_explicit_message() -> None:
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = []
    pipeline = RAGPipeline(retriever=mock_retriever, api_key="fake-key")

    res = pipeline.answer_question("What is the company holiday policy?")
    assert res.has_context is False
    assert res.retrieved_chunks == []
    assert "could not find" in res.answer.lower()


def test_missing_api_key_handled_gracefully() -> None:
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = [_sample_chunk()]
    pipeline = RAGPipeline(retriever=mock_retriever, api_key="")

    res = pipeline.answer_question("Which vector DB is used?")
    assert res.has_context is True
    assert res.error == "Missing GEMINI_API_KEY"
    assert len(res.retrieved_chunks) == 1


@patch("src.rag_pipeline.genai.Client")
def test_gemini_generation_success(mock_client_cls: MagicMock) -> None:
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = [_sample_chunk()]
    mock_client = mock_client_cls.return_value
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text="Module 04 uses ChromaDB [sample_faq.txt, chunk 0]."
    )

    pipeline = RAGPipeline(retriever=mock_retriever, api_key="test-key")
    res = pipeline.answer_question("Which vector DB is used?")

    assert res.error is None
    assert "ChromaDB" in res.answer
    assert res.sources == ["sample_faq.txt"]


@patch("src.rag_pipeline.genai.Client")
def test_gemini_api_error_handling(mock_client_cls: MagicMock) -> None:
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = [_sample_chunk()]
    mock_client = mock_client_cls.return_value
    mock_client.models.generate_content.side_effect = RuntimeError("API quota exceeded")

    pipeline = RAGPipeline(retriever=mock_retriever, api_key="test-key")
    res = pipeline.answer_question("Which vector DB is used?")

    assert res.error == "API quota exceeded"
    assert "Failed to generate answer" in res.answer
    assert len(res.retrieved_chunks) == 1
