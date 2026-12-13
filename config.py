"""Configuration settings for Module 04: Chat With Your Documents (RAG).

Author: Sai Siddharth N
"""

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR: Path = Path(__file__).resolve().parent
load_dotenv(dotenv_path=BASE_DIR / ".env")


class Config:
    """Centralized application configuration loaded from environment variables."""

    APP_TITLE: str = "Chat With Your Documents"
    APP_SUBTITLE: str = "RAG, Embeddings & Vector Databases (CodoMax Module 04)"
    AUTHOR: str = "Sai Siddharth N"

    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"

    EMBEDDING_MODEL_NAME: str = (
        os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2").strip() or "all-MiniLM-L6-v2"
    )

    CHROMA_PERSIST_DIR: Path = Path(
        os.getenv("CHROMA_PERSIST_DIR", str(BASE_DIR / "chroma_db"))
    )
    CHROMA_COLLECTION_NAME: str = "codomax_rag_documents"

    DATA_DIR: Path = BASE_DIR / "data"

    DEFAULT_CHUNK_SIZE: int = 500
    DEFAULT_CHUNK_OVERLAP: int = 100
    DEFAULT_TOP_K: int = 4
    MAX_FILE_SIZE_MB: int = 25
    SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".txt"})
