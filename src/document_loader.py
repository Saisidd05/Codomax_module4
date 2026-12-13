"""Document loading, validation, and text extraction for PDF and TXT files.

Author: Sai Siddharth N
"""

from dataclasses import dataclass
import io
from pathlib import Path
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from config import Config
from src.utils import clean_text, compute_file_hash, sanitize_filename


class DocumentLoadError(Exception):
    """Base exception for document loading failures."""


class UnsupportedFileTypeError(DocumentLoadError):
    """Raised when an uploaded file has an unsupported extension."""


class EmptyDocumentError(DocumentLoadError):
    """Raised when a document contains no extractable text."""


class CorruptedDocumentError(DocumentLoadError):
    """Raised when a document cannot be parsed or is corrupted."""


@dataclass(frozen=True)
class LoadedDocument:
    """Represents a validated and extracted document."""

    filename: str
    file_type: str
    content: str
    file_hash: str
    char_count: int
    word_count: int
    page_count: int | None
    size_bytes: int


def validate_file_extension(filename: str) -> str:
    """Validate and return the normalized lowercase file extension."""
    ext = Path(filename).suffix.lower()
    if ext not in Config.SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(Config.SUPPORTED_EXTENSIONS))
        raise UnsupportedFileTypeError(
            f"Unsupported file format '{ext or 'unknown'}'. Supported formats: {supported}."
        )
    return ext


def load_txt(file_bytes: bytes, filename: str) -> LoadedDocument:
    """Extract and validate text from a plain-text (.txt) file."""
    if not file_bytes:
        raise EmptyDocumentError(f"The file '{filename}' is empty.")

    text: str | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            text = file_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if text is None:
        raise CorruptedDocumentError(
            f"Unable to decode '{filename}' as a valid text file."
        )

    cleaned = clean_text(text)
    if not cleaned:
        raise EmptyDocumentError(
            f"The file '{filename}' contains no readable text content."
        )

    safe_name = sanitize_filename(filename)
    return LoadedDocument(
        filename=safe_name,
        file_type="txt",
        content=cleaned,
        file_hash=compute_file_hash(file_bytes),
        char_count=len(cleaned),
        word_count=len(cleaned.split()),
        page_count=None,
        size_bytes=len(file_bytes),
    )


def load_pdf(file_bytes: bytes, filename: str) -> LoadedDocument:
    """Extract and validate text from a PDF (.pdf) file."""
    if not file_bytes:
        raise EmptyDocumentError(f"The file '{filename}' is empty.")

    try:
        reader = PdfReader(io.BytesIO(file_bytes))
        if reader.is_encrypted:
            raise CorruptedDocumentError(
                f"The PDF '{filename}' is encrypted and cannot be read without a password."
            )
        pages_text: list[str] = []
        for idx, page in enumerate(reader.pages, start=1):
            extracted = page.extract_text() or ""
            cleaned_page = clean_text(extracted)
            if cleaned_page:
                pages_text.append(f"[Page {idx}]\n{cleaned_page}")
        page_count = len(reader.pages)
    except DocumentLoadError:
        raise
    except (PdfReadError, Exception) as exc:
        raise CorruptedDocumentError(
            f"Failed to parse PDF '{filename}': {exc}"
        ) from exc

    full_text = "\n\n".join(pages_text).strip()
    if not full_text:
        raise EmptyDocumentError(
            f"No extractable text found in PDF '{filename}'. It may be empty or scanned images only."
        )

    safe_name = sanitize_filename(filename)
    return LoadedDocument(
        filename=safe_name,
        file_type="pdf",
        content=full_text,
        file_hash=compute_file_hash(file_bytes),
        char_count=len(full_text),
        word_count=len(full_text.split()),
        page_count=page_count,
        size_bytes=len(file_bytes),
    )


def load_document(file_bytes: bytes, filename: str) -> LoadedDocument:
    """Load and extract text from a PDF or TXT byte payload."""
    if not filename or not filename.strip():
        raise DocumentLoadError("Filename cannot be empty.")

    max_bytes = Config.MAX_FILE_SIZE_MB * 1024 * 1024
    if len(file_bytes) > max_bytes:
        raise DocumentLoadError(
            f"File '{filename}' exceeds the maximum allowed size of {Config.MAX_FILE_SIZE_MB} MB."
        )

    ext = validate_file_extension(filename)
    if ext == ".txt":
        return load_txt(file_bytes, filename)
    return load_pdf(file_bytes, filename)


def load_document_from_path(file_path: Path) -> LoadedDocument:
    """Load a document from a local filesystem path."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise DocumentLoadError(f"File not found: {path}")
    return load_document(path.read_bytes(), path.name)
