"""Context-grounded RAG pipeline using Google Gemini (google-genai).

Author: Sai Siddharth N
"""

from dataclasses import dataclass
from google import genai
from google.genai import types

from config import Config
from src.retriever import RetrievedChunk, Retriever


SYSTEM_INSTRUCTION = (
    "You are a strict document-grounded question-answering assistant. "
    "Answer the user's question ONLY using the provided retrieved document excerpts. "
    "Cite the source filename and chunk index in your answer (e.g., [sample_faq.txt, chunk 0]). "
    "If the provided excerpts do not contain enough information to answer the question, "
    "explicitly state: 'I could not find the answer to that question in the uploaded documents.' "
    "Never guess, extrapolate, or fabricate any facts not present in the retrieved excerpts."
)


@dataclass(frozen=True)
class RAGResponse:
    """Structured output from the RAG question-answering pipeline."""

    answer: str
    retrieved_chunks: list[RetrievedChunk]
    sources: list[str]
    has_context: bool
    error: str | None = None


def build_rag_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    """Construct a structured, context-grounded prompt from retrieved chunks."""
    context_blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        context_blocks.append(
            f"--- Excerpt {idx} | Source: {chunk.source} | Chunk: {chunk.chunk_index} "
            f"| Similarity: {chunk.similarity_score:.2f} ---\n{chunk.text}"
        )

    joined_context = "\n\n".join(context_blocks)
    return (
        f"Retrieved Document Context:\n{joined_context}\n\n"
        f"User Question: {question.strip()}\n\n"
        "Provide a clear, accurate answer grounded strictly in the excerpts above."
    )


class RAGPipeline:
    """Coordinates semantic retrieval and Gemini-powered grounded answer generation."""

    def __init__(
        self,
        retriever: Retriever,
        api_key: str | None = None,
        model_name: str = Config.GEMINI_MODEL,
    ) -> None:
        self.retriever = retriever
        self.api_key = (api_key if api_key is not None else Config.GEMINI_API_KEY).strip()
        self.model_name = model_name

    def answer_question(
        self,
        question: str,
        top_k: int = Config.DEFAULT_TOP_K,
        min_similarity: float = 0.0,
        filename_filter: str | None = None,
    ) -> RAGResponse:
        """Retrieve relevant context and generate a grounded answer via Gemini."""
        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        chunks = self.retriever.retrieve(
            query=question,
            top_k=top_k,
            min_similarity=min_similarity,
            filename_filter=filename_filter,
        )

        if not chunks:
            return RAGResponse(
                answer=(
                    "I could not find relevant information in the uploaded documents to answer "
                    "your question. Please upload relevant documents or rephrase your query."
                ),
                retrieved_chunks=[],
                sources=[],
                has_context=False,
            )

        unique_sources = sorted({c.source for c in chunks})

        if not self.api_key:
            return RAGResponse(
                answer=(
                    "Gemini API key is not configured. Please set GEMINI_API_KEY in your .env "
                    "file to generate answers. Relevant document excerpts were still retrieved below."
                ),
                retrieved_chunks=chunks,
                sources=unique_sources,
                has_context=True,
                error="Missing GEMINI_API_KEY",
            )

        prompt = build_rag_prompt(question, chunks)

        try:
            client = genai.Client(api_key=self.api_key)
            response = client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    temperature=0.2,
                ),
            )
            answer_text = (response.text or "").strip()
            if not answer_text:
                answer_text = (
                    "I could not find the answer to that question in the uploaded documents."
                )
            return RAGResponse(
                answer=answer_text,
                retrieved_chunks=chunks,
                sources=unique_sources,
                has_context=True,
            )
        except Exception as exc:
            return RAGResponse(
                answer=f"Failed to generate answer from Gemini API: {exc}",
                retrieved_chunks=chunks,
                sources=unique_sources,
                has_context=True,
                error=str(exc),
            )
