"""Unit tests for document_loader.py."""

import io
import pytest
from pypdf import PdfWriter

from src.document_loader import (
    CorruptedDocumentError,
    EmptyDocumentError,
    UnsupportedFileTypeError,
    load_document,
)


def _create_blank_pdf_bytes() -> bytes:
    """Create a valid PDF with one blank page (no text)."""
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _create_text_pdf_bytes(text: str) -> bytes:
    """Create a minimal valid PDF containing extractable text."""
    safe_text = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream_content = f"BT /F1 12 Tf 50 700 Td ({safe_text}) Tj ET".encode("latin-1")
    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n",
        f"4 0 obj << /Length {len(stream_content)} >>\nstream\n".encode("latin-1")
        + stream_content
        + b"\nendstream endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    header = b"%PDF-1.4\n"
    offsets = []
    body = bytearray(header)
    for obj in objects:
        offsets.append(len(body))
        body.extend(obj)
    xref_pos = len(body)
    body.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets:
        body.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    body.extend(
        f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "latin-1"
        )
    )
    return bytes(body)


def test_load_txt_success() -> None:
    content = b"Hello CodoMax!\nThis is a sample text document."
    doc = load_document(content, "notes.txt")
    assert doc.filename == "notes.txt"
    assert doc.file_type == "txt"
    assert "Hello CodoMax!" in doc.content
    assert doc.word_count == 8
    assert doc.page_count is None


def test_load_pdf_success() -> None:
    pdf_bytes = _create_text_pdf_bytes("CodoMax RAG Pipeline Test")
    doc = load_document(pdf_bytes, "guide.pdf")
    assert doc.filename == "guide.pdf"
    assert doc.file_type == "pdf"
    assert "CodoMax RAG Pipeline Test" in doc.content
    assert doc.page_count == 1


def test_unsupported_file_extension() -> None:
    with pytest.raises(UnsupportedFileTypeError):
        load_document(b"some content", "spreadsheet.xlsx")


def test_empty_txt_document() -> None:
    with pytest.raises(EmptyDocumentError):
        load_document(b"   \n\t  ", "empty.txt")


def test_empty_pdf_document() -> None:
    blank_pdf = _create_blank_pdf_bytes()
    with pytest.raises(EmptyDocumentError):
        load_document(blank_pdf, "blank.pdf")


def test_corrupted_pdf_document() -> None:
    with pytest.raises(CorruptedDocumentError):
        load_document(b"not-a-valid-pdf-stream", "broken.pdf")
