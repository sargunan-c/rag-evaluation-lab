"""Tests for PDF/TXT document validation, in-memory extraction, and chunking."""

from __future__ import annotations

import pymupdf
import pytest

from rag_eval_lab.config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE
from rag_eval_lab.dataset import get_sample_kit
from rag_eval_lab.document_processor import (
    ExtractedDocument,
    ExtractedPage,
    chunk_documents,
    chunk_text,
    extract_document,
    validate_chunk_settings,
)
from rag_eval_lab.exceptions import (
    DocumentExtractionError,
    EmptyDocumentError,
    FileSizeLimitError,
    UnsupportedFileTypeError,
    ValidationError,
)


def _make_pdf_bytes(pages_text: list[str], *, password: str | None = None) -> bytes:
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    if password:
        raw = doc.tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            owner_pw=password,
            user_pw=password,
        )
    else:
        raw = doc.tobytes()
    doc.close()
    return raw


def test_extract_txt_document_normalizes_whitespace() -> None:
    content = "\ufeffLine one.\r\n\r\n\r\nLine   two.\t\n".encode("utf-8")
    doc = extract_document("notes.txt", content)

    assert doc.filename == "notes.txt"
    assert doc.file_type == "txt"
    assert doc.page_count == 1
    assert doc.full_text == "Line one.\n\nLine two."


def test_extract_multipage_pdf_document() -> None:
    pdf_bytes = _make_pdf_bytes(
        [
            "Page one introduces vector retrieval.",
            "Page two covers faithfulness metrics.",
        ]
    )
    doc = extract_document("guide.pdf", pdf_bytes)

    assert doc.filename == "guide.pdf"
    assert doc.file_type == "pdf"
    assert doc.page_count == 2
    assert "vector retrieval" in doc.pages[0].text
    assert "faithfulness metrics" in doc.pages[1].text


def test_rejects_unsupported_file_extension() -> None:
    with pytest.raises(UnsupportedFileTypeError):
        extract_document("slides.docx", b"dummy bytes")


def test_rejects_empty_zero_byte_file() -> None:
    with pytest.raises(EmptyDocumentError):
        extract_document("empty.txt", b"")


def test_rejects_whitespace_only_txt() -> None:
    with pytest.raises(EmptyDocumentError):
        extract_document("blank.txt", b"   \n\t\r\n  ")


def test_rejects_binary_content_in_txt() -> None:
    with pytest.raises(DocumentExtractionError):
        extract_document("binary.txt", b"hello\x00world\x00binary")


def test_rejects_oversized_file() -> None:
    with pytest.raises(FileSizeLimitError):
        extract_document("large.txt", b"x" * 2048, max_file_bytes=1024)


def test_rejects_corrupted_pdf() -> None:
    with pytest.raises(DocumentExtractionError):
        extract_document("broken.pdf", b"%PDF-1.4\nnot-a-valid-pdf-body")


def test_rejects_scanned_pdf_without_extractable_text() -> None:
    blank_pdf = _make_pdf_bytes([""])
    with pytest.raises(EmptyDocumentError):
        extract_document("scanned.pdf", blank_pdf)


def test_rejects_encrypted_pdf() -> None:
    locked_pdf = _make_pdf_bytes(["Secret text"], password="topsecret")
    with pytest.raises(DocumentExtractionError, match="encrypted"):
        extract_document("locked.pdf", locked_pdf)


def test_chunk_text_respects_size_and_overlap() -> None:
    sentences = [f"Sentence number {i} explains RAG retrieval quality clearly." for i in range(1, 25)]
    text = " ".join(sentences)
    chunks = chunk_text(text, chunk_size=220, chunk_overlap=50)

    assert len(chunks) > 2
    assert all(len(c) <= 220 for c in chunks)
    # Adjacent chunks should share overlapping content.
    assert chunks[0][-25:].strip() in chunks[1] or any(
        word in chunks[1] for word in chunks[0].split()[-4:]
    )


def test_chunk_settings_validation() -> None:
    with pytest.raises(ValidationError):
        validate_chunk_settings(50, 10)
    with pytest.raises(ValidationError):
        validate_chunk_settings(300, 300)
    with pytest.raises(ValidationError):
        validate_chunk_settings(300, -5)


def test_chunk_documents_tracks_source_and_page_numbers() -> None:
    doc = ExtractedDocument(
        filename="report.pdf",
        file_type="pdf",
        size_bytes=500,
        pages=(
            ExtractedPage(page_number=1, text="Alpha section " * 20),
            ExtractedPage(page_number=2, text="Beta section " * 20),
        ),
    )
    chunks = chunk_documents([doc], chunk_size=250, chunk_overlap=40)

    assert len(chunks) >= 2
    assert chunks[0].chunk_id.startswith("report.pdf::chunk_")
    assert chunks[0].source_name == "report.pdf"
    assert 1 in chunks[0].page_numbers
    assert any(2 in c.page_numbers for c in chunks)


def test_chunk_documents_rejects_empty_list() -> None:
    with pytest.raises(EmptyDocumentError):
        chunk_documents([], chunk_size=500, chunk_overlap=100)


def test_chunk_text_avoids_broken_word_fragments_at_start_and_end() -> None:
    text = (
        "Comprehensive observability across retrieval pipelines prevents silent regressions. "
        "Configuration parameters determine chunking boundaries, semantic overlap, vector "
        "similarity indexing, and groundedness verification across engineering evaluations. "
        "Consistent tokenization ensures individual fragments remain human readable."
    )
    source_tokens = set(text.split())

    for chunk_size, overlap in ((110, 25), (125, 40), (140, 0)):
        chunks = chunk_text(text, chunk_size=chunk_size, chunk_overlap=overlap)
        assert len(chunks) >= 2
        assert all(len(c) <= chunk_size for c in chunks)
        for chunk in chunks:
            tokens = chunk.split()
            assert tokens[0] in source_tokens, f"Broken start word '{tokens[0]}' in '{chunk}'"
            assert tokens[-1] in source_tokens, f"Broken end word '{tokens[-1]}' in '{chunk}'"


def test_chunk_text_preserves_paragraph_and_sentence_boundaries() -> None:
    text = (
        "Paragraph one introduces retrieval precision. It checks ranking quality.\n\n"
        "Paragraph two verifies faithfulness against retrieved passages. Hallucinations reduce scores.\n\n"
        "Paragraph three evaluates answer relevancy directly against user questions."
    )
    chunks = chunk_text(text, chunk_size=120, chunk_overlap=0)
    assert len(chunks) == 3
    assert chunks[0].endswith("ranking quality.")
    assert chunks[1].startswith("Paragraph two")
    assert chunks[1].endswith("reduce scores.")
    assert chunks[2].startswith("Paragraph three")

    # With overlap enabled, next chunk should begin cleanly on a sentence boundary when available
    sentence_text = (
        "First sentence establishes baseline context precision metrics cleanly. "
        "Second sentence validates faithfulness against grounded context chunks. "
        "Third sentence confirms answer relevancy without semantic drift."
    )
    overlapped = chunk_text(sentence_text, chunk_size=145, chunk_overlap=75)
    assert len(overlapped) >= 2
    assert overlapped[0].endswith(".")
    assert overlapped[1].startswith("Second sentence")


def test_chunk_text_handles_single_unbroken_token_exceeding_chunk_size() -> None:
    huge_token = "A" * 260
    chunks = chunk_text(huge_token, chunk_size=100, chunk_overlap=20)
    assert len(chunks) >= 3
    assert all(len(c) <= 100 for c in chunks)


def test_acme_runbook_chunking_isolates_sections_without_cross_section_bleed() -> None:
    filename, raw_bytes, _ = get_sample_kit()
    doc = extract_document(filename, raw_bytes)
    chunks = chunk_documents(
        [doc],
        chunk_size=DEFAULT_CHUNK_SIZE,
        chunk_overlap=DEFAULT_CHUNK_OVERLAP,
    )

    assert len(chunks) == 4
    source_words = set(doc.full_text.split())
    for chunk in chunks:
        assert chunk.char_count <= DEFAULT_CHUNK_SIZE
        tokens = chunk.text.split()
        assert tokens[0] in source_words
        assert tokens[-1] in source_words

    caching_chunks = [c for c in chunks if "Vector Retrieval & Caching Tier" in c.text]
    assert len(caching_chunks) == 1
    caching_text = caching_chunks[0].text
    assert "Embedding index refreshes run every 6 hours" in caching_text
    assert "Kafka change-data-capture events" in caching_text
    assert "SEV-1" not in caching_text
    assert "Service Level Objectives" not in caching_text

    incident_chunks = [c for c in chunks if "Incident Escalation" in c.text]
    assert len(incident_chunks) == 1
    incident_text = incident_chunks[0].text
    assert "SEV-1" in incident_text
    assert "Kafka change-data-capture" not in incident_text
    assert "Stale cache entries" not in incident_text
    assert "Embedding index refreshes" not in incident_text


def test_chunk_documents_small_windows_with_large_overlap_keep_intact_words() -> None:
    filename, raw_bytes, _ = get_sample_kit()
    doc = extract_document(filename, raw_bytes)
    source_words = set(doc.full_text.split())

    for chunk_size, overlap in ((150, 100), (200, 150), (300, 250)):
        chunks = chunk_documents([doc], chunk_size=chunk_size, chunk_overlap=overlap)
        assert all(c.char_count <= chunk_size for c in chunks)
        for chunk in chunks:
            tokens = chunk.text.split()
            assert tokens[0] in source_words
            assert tokens[-1] in source_words
