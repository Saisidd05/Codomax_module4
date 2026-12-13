"""Shared utility functions for document processing and validation.

Author: Sai Siddharth N
"""

import hashlib
import re
from pathlib import Path


def compute_file_hash(content: bytes) -> str:
    """Return the SHA-256 hex digest of raw file bytes."""
    if not isinstance(content, (bytes, bytearray)):
        raise TypeError("content must be bytes or bytearray")
    return hashlib.sha256(content).hexdigest()


def sanitize_filename(filename: str) -> str:
    """Normalize a filename by stripping directory components and unsafe chars."""
    name = Path(filename).name.strip()
    if not name:
        return "untitled"
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name)


def format_file_size(num_bytes: int) -> str:
    """Format byte size into a human-readable string."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def clean_text(text: str) -> str:
    """Normalize line endings and excessive whitespace while preserving paragraphs."""
    if not text:
        return ""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse horizontal whitespace runs on each line
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in normalized.split("\n")]
    # Collapse 3+ consecutive blank lines into 2 newlines
    joined = "\n".join(lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def validate_positive_int(value: int, name: str, minimum: int = 1) -> int:
    """Validate that an integer parameter meets a minimum threshold."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value
