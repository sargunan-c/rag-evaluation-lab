"""In-memory PDF/TXT document validation, text extraction, and overlap-aware chunking."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import pymupdf

from rag_eval_lab.config import (
    MAX_CHUNK_SIZE,
    MIN_CHUNK_OVERLAP,
    MIN_CHUNK_SIZE,
    SUPPORTED_EXTENSIONS,
    get_max_file_bytes,
)
from rag_eval_lab.exceptions import (
    DocumentExtractionError,
    EmptyDocumentError,
    FileSizeLimitError,
    UnsupportedFileTypeError,
    ValidationError,
)


@dataclass(frozen=True)
class ExtractedPage:
    """Text extracted from a single logical page or TXT document."""

    page_number: int
    text: str


@dataclass(frozen=True)
class ExtractedDocument:
    """Validated in-memory document representation with per-page text."""

    filename: str
    file_type: str
    size_bytes: int
    pages: tuple[ExtractedPage, ...]

    @property
    def full_text(self) -> str:
        return "\n\n".join(page.text for page in self.pages if page.text.strip())

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def char_count(self) -> int:
        return len(self.full_text)


@dataclass(frozen=True)
class DocumentChunk:
    """A text chunk ready for embedding and retrieval."""

    chunk_id: str
    source_name: str
    chunk_index: int
    text: str
    page_numbers: tuple[int, ...] = field(default_factory=tuple)

    @property
    def char_count(self) -> int:
        return len(self.text)


def normalize_text(text: str) -> str:
    """Normalize line endings and excessive whitespace while keeping paragraph breaks."""
    cleaned = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.strip()


def validate_uploaded_file(
    filename: str,
    content: bytes,
    *,
    max_file_bytes: int | None = None,
) -> str:
    """Validate file extension, non-emptiness, and upload size limit.

    Returns the normalized lowercase file extension (e.g. '.pdf' or '.txt').
    """
    if not filename or not filename.strip():
        raise UnsupportedFileTypeError(
            "Uploaded file has no filename.",
            guidance="Ensure the file has a valid .pdf or .txt extension.",
        )

    ext = Path(filename.strip()).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileTypeError(
            f"Unsupported file type '{ext or 'unknown'}' for '{filename}'.",
            guidance="Only .pdf and .txt documents are supported.",
        )

    if not content:
        raise EmptyDocumentError(
            f"Uploaded file '{filename}' is empty (0 bytes).",
            guidance="Upload a non-empty PDF or TXT document containing readable text.",
        )

    limit = max_file_bytes if max_file_bytes is not None else get_max_file_bytes()
    if len(content) > limit:
        limit_mb = limit / (1024 * 1024)
        actual_mb = len(content) / (1024 * 1024)
        raise FileSizeLimitError(
            f"'{filename}' is {actual_mb:.2f} MB, exceeding the {limit_mb:.1f} MB per-file limit.",
            guidance="Split or compress the document before uploading.",
        )

    return ext


def _decode_txt_bytes(content: bytes, filename: str) -> str:
    """Decode raw TXT bytes safely while rejecting likely binary files."""
    if b"\x00" in content[:4096]:
        raise DocumentExtractionError(
            f"'{filename}' appears to contain binary data rather than plain text.",
            guidance="Upload a valid UTF-8 or plain-text .txt file.",
        )

    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue

    raise DocumentExtractionError(
        f"Unable to decode '{filename}' as readable text.",
        guidance="Re-save the text file using UTF-8 encoding and re-upload.",
    )


def _extract_pdf_pages(content: bytes, filename: str) -> tuple[ExtractedPage, ...]:
    """Extract text page-by-page from an in-memory PDF using PyMuPDF."""
    try:
        doc = pymupdf.open(stream=content, filetype="pdf")
    except Exception as exc:
        raise DocumentExtractionError(
            f"Failed to open PDF '{filename}': it may be corrupted or malformed.",
            guidance="Verify that the PDF opens locally and re-export it before uploading.",
        ) from exc

    try:
        if getattr(doc, "is_encrypted", False):
            raise DocumentExtractionError(
                f"PDF '{filename}' is encrypted or password-protected.",
                guidance="Remove password protection from the PDF before uploading.",
            )

        pages: list[ExtractedPage] = []
        for idx, page in enumerate(doc, start=1):
            raw_text = page.get_text("text") or ""
            normalized = normalize_text(raw_text)
            if normalized:
                pages.append(ExtractedPage(page_number=idx, text=normalized))
        return tuple(pages)
    except DocumentExtractionError:
        raise
    except Exception as exc:
        raise DocumentExtractionError(
            f"Failed while extracting text from PDF '{filename}'.",
            guidance="Ensure the PDF is valid and uncorrupted.",
        ) from exc
    finally:
        doc.close()


def extract_document(
    filename: str,
    content: bytes,
    *,
    max_file_bytes: int | None = None,
) -> ExtractedDocument:
    """Validate and extract text from an uploaded PDF or TXT file in memory."""
    ext = validate_uploaded_file(filename, content, max_file_bytes=max_file_bytes)
    safe_name = Path(filename.strip()).name

    if ext == ".txt":
        decoded = _decode_txt_bytes(content, safe_name)
        normalized = normalize_text(decoded)
        if not normalized:
            raise EmptyDocumentError(
                f"Text file '{safe_name}' contains only whitespace or no readable text.",
                guidance="Upload a TXT file containing substantive text content.",
            )
        pages = (ExtractedPage(page_number=1, text=normalized),)
        return ExtractedDocument(
            filename=safe_name,
            file_type="txt",
            size_bytes=len(content),
            pages=pages,
        )

    pages = _extract_pdf_pages(content, safe_name)
    if not pages:
        raise EmptyDocumentError(
            f"No extractable text found in PDF '{safe_name}'.",
            guidance=(
                "The PDF may contain only scanned images without an embedded text layer. "
                "Run OCR on the PDF or upload a text-based PDF/TXT file."
            ),
        )

    return ExtractedDocument(
        filename=safe_name,
        file_type="pdf",
        size_bytes=len(content),
        pages=pages,
    )


def validate_chunk_settings(chunk_size: int, chunk_overlap: int) -> tuple[int, int]:
    """Validate chunk size and overlap bounds."""
    if not isinstance(chunk_size, int) or chunk_size < MIN_CHUNK_SIZE or chunk_size > MAX_CHUNK_SIZE:
        raise ValidationError(
            f"Chunk size must be an integer between {MIN_CHUNK_SIZE} and {MAX_CHUNK_SIZE}.",
            guidance=f"Choose a chunk size in [{MIN_CHUNK_SIZE}, {MAX_CHUNK_SIZE}] characters.",
        )
    if not isinstance(chunk_overlap, int) or chunk_overlap < MIN_CHUNK_OVERLAP:
        raise ValidationError(
            f"Chunk overlap must be an integer >= {MIN_CHUNK_OVERLAP}.",
            guidance="Set chunk overlap to 0 or a positive integer smaller than chunk size.",
        )
    if chunk_overlap >= chunk_size:
        raise ValidationError(
            f"Chunk overlap ({chunk_overlap}) must be strictly less than chunk size ({chunk_size}).",
            guidance="Reduce chunk overlap or increase chunk size.",
        )
    return chunk_size, chunk_overlap


_SENTENCE_END_RE = re.compile(r"[.!?][\"'\)\]]*(?=\s|$)")
_SECTION_HEADING_RE = re.compile(
    r"\n\n(?=(?:#{1,6}\s+\S[^\n]*|\d+(?:\.\d+)*\.\s+[A-Z][^\n]{1,90}[^.\n!?])\n)"
)
_SENTENCE_TERMINAL_RE = re.compile(r"[.!?][\"'\)\]]*$")


def _is_clean_paragraph_break(text: str, pos: int) -> bool:
    """Return True when pos sits on a paragraph separator ending a complete sentence."""
    if pos <= 0 or pos >= len(text):
        return False
    at_break = (
        text[pos - 2 : pos] == "\n\n"
        or text[pos : pos + 2] == "\n\n"
        or text[pos - 1 : pos + 1] == "\n\n"
    )
    if not at_break:
        return False
    before = text[:pos].rstrip()
    return bool(before) and bool(_SENTENCE_TERMINAL_RE.search(before[-16:]))


def _find_split_point(
    text: str,
    start: int,
    max_end: int,
    *,
    min_end: int | None = None,
) -> int:
    """Find a clean boundary near max_end without breaking words or mixing sections."""
    text_len = len(text)
    window_len = max_end - start
    base_floor = min_end if min_end is not None else (start + 1)

    # Prefer splitting before an explicit section heading once the current chunk
    # holds substantive content, keeping distinct sections isolated for retrieval.
    min_section_floor = max(
        start + min(220, max(window_len // 3, 120)),
        base_floor,
    )
    heading_scan_limit = min(max_end + 120, text_len)
    for match in _SECTION_HEADING_RE.finditer(text, start, heading_scan_limit):
        section_start = match.start() + 2
        if section_start > max_end:
            break
        tail_remaining = text_len - section_start
        if section_start >= min_section_floor and (max_end < text_len or tail_remaining >= 80):
            return section_start

    if max_end >= text_len:
        return text_len
    floor_para = max(start + max(window_len // 3, 1), base_floor)
    floor_sentence = max(start + max(window_len // 2, 1), base_floor)

    # 1. Paragraph boundaries (\n\n)
    if (
        max_end >= floor_para
        and (
            text[max_end : max_end + 2] == "\n\n"
            or (max_end > start and text[max_end - 1 : max_end + 1] == "\n\n")
        )
    ):
        return max_end

    para_idx = text.rfind("\n\n", start, max_end)
    if para_idx != -1:
        para_end = min(para_idx + 2, max_end)
        if para_end >= floor_para:
            return para_end

    # 2. Sentence boundaries (. ? ! followed by whitespace or end of text)
    scan_limit = min(max_end + 1, text_len)
    sentence_candidate: int | None = None
    for match in _SENTENCE_END_RE.finditer(text, start, scan_limit):
        end_pos = match.end()
        if floor_sentence <= end_pos <= max_end:
            sentence_candidate = end_pos
    if sentence_candidate is not None:
        return sentence_candidate

    # 3. Line breaks
    nl_idx = text.rfind("\n", start, max_end)
    if nl_idx != -1 and (nl_idx + 1) >= floor_sentence:
        return nl_idx + 1

    # 4. Clause punctuation
    for sep in ("; ", ", "):
        sep_idx = text.rfind(sep, start, max_end)
        if sep_idx != -1 and (sep_idx + len(sep)) >= floor_sentence:
            return sep_idx + len(sep)

    # 5. Any word boundary (avoid mid-word splits wherever whitespace exists)
    if max_end < text_len and text[max_end].isspace():
        return max_end

    for pos in range(max_end - 1, base_floor - 1, -1):
        if text[pos].isspace():
            return pos

    # Fallback only when a single unbroken token exceeds the available window
    return max_end


def _find_overlap_start(
    text: str,
    prev_start: int,
    end: int,
    chunk_overlap: int,
    *,
    min_start: int | None = None,
) -> int:
    """Compute the next chunk start aligned to a sentence/paragraph or word boundary."""
    text_len = len(text)
    floor_start = min_start if min_start is not None else (prev_start + 1)
    if chunk_overlap <= 0:
        pos = end
        while pos < text_len and text[pos].isspace():
            pos += 1
        return pos

    target = max(end - chunk_overlap, floor_start)
    if target >= end:
        pos = end
        while pos < text_len and text[pos].isspace():
            pos += 1
        return pos

    # Prefer starting on a paragraph or sentence boundary while retaining >= 50% overlap.
    min_retained_overlap = max(chunk_overlap // 2, 1)
    max_boundary_start = end - min_retained_overlap
    if max_boundary_start > target:
        search_from = max(floor_start, target - 2)
        para_idx = text.find("\n\n", search_from, max_boundary_start)
        if para_idx != -1:
            candidate = para_idx + 2
            while candidate < end and text[candidate].isspace():
                candidate += 1
            if floor_start <= candidate <= max_boundary_start:
                return candidate

        for match in _SENTENCE_END_RE.finditer(text, search_from, max_boundary_start):
            candidate = match.end()
            while candidate < end and text[candidate].isspace():
                candidate += 1
            if floor_start <= candidate <= max_boundary_start:
                return candidate

    # Snap whitespace to the next word start.
    if text[target].isspace():
        pos = target
        while pos < end and text[pos].isspace():
            pos += 1
        if pos < end:
            return pos

    # If target lands inside a word, snap cleanly to a word boundary.
    if target > 0 and not text[target].isspace() and not text[target - 1].isspace():
        forward = target
        while forward < end and not text[forward].isspace():
            forward += 1
        while forward < end and text[forward].isspace():
            forward += 1
        if forward < end and (end - forward) >= max(chunk_overlap // 3, 1):
            return forward

        backward = target
        while backward > floor_start and not text[backward - 1].isspace():
            backward -= 1
        if backward >= floor_start and (backward == 0 or text[backward - 1].isspace()):
            return backward

        if forward < end:
            return forward

        # Avoid mid-word splits when whitespace exists inside this chunk.
        if any(ch.isspace() for ch in text[prev_start:end]):
            pos = end
            while pos < text_len and text[pos].isspace():
                pos += 1
            return pos

    return target


def chunk_text(
    text: str,
    *,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[str]:
    """Split normalized text into overlapping chunks respecting natural boundaries."""
    validate_chunk_settings(chunk_size, chunk_overlap)
    cleaned = normalize_text(text)
    if not cleaned:
        return []

    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    text_len = len(cleaned)
    prev_end = 0

    while start < text_len:
        max_end = min(start + chunk_size, text_len)
        min_end = (prev_end + 1) if max_end > prev_end else (start + 1)
        end = _find_split_point(cleaned, start, max_end, min_end=min_end)
        if end <= start:
            end = max_end

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_len:
            break

        prev_end = end
        if _is_clean_paragraph_break(cleaned, end):
            next_start = end
            while next_start < text_len and cleaned[next_start].isspace():
                next_start += 1
        else:
            last_para = cleaned.rfind("\n\n", start, end)
            para_floor = (
                (last_para + 2)
                if last_para != -1 and (end - (last_para + 2)) >= max(chunk_overlap // 2, 1)
                else (start + 1)
            )
            next_start = _find_overlap_start(
                cleaned,
                start,
                end,
                chunk_overlap,
                min_start=max(start + 1, para_floor),
            )
            if next_start <= start:
                next_start = end
                while next_start < text_len and cleaned[next_start].isspace():
                    next_start += 1
        start = next_start

    return chunks


def chunk_documents(
    documents: Sequence[ExtractedDocument],
    *,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[DocumentChunk]:
    """Chunk a collection of extracted documents while tracking source and page metadata."""
    validate_chunk_settings(chunk_size, chunk_overlap)
    if not documents:
        raise EmptyDocumentError(
            "No documents available for chunking.",
            guidance="Upload and process at least one PDF or TXT document first.",
        )

    all_chunks: list[DocumentChunk] = []
    for doc in documents:
        # Build joined text and track character spans for each page.
        page_spans: list[tuple[int, int, int]] = []
        parts: list[str] = []
        cursor = 0
        for page in doc.pages:
            page_text = page.text.strip()
            if not page_text:
                continue
            if parts:
                parts.append("\n\n")
                cursor += 2
            start_offset = cursor
            parts.append(page_text)
            cursor += len(page_text)
            page_spans.append((start_offset, cursor, page.page_number))

        combined = "".join(parts)
        raw_chunks = chunk_text(
            combined,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        if not raw_chunks:
            continue

        search_from = 0
        for local_idx, piece in enumerate(raw_chunks):
            pos = combined.find(piece, search_from)
            if pos == -1:
                pos = combined.find(piece)
            if pos != -1:
                end_pos = pos + len(piece)
                pages_hit = tuple(
                    page_num
                    for span_start, span_end, page_num in page_spans
                    if span_end > pos and span_start < end_pos
                )
                search_from = max(0, pos + 1)
            else:
                pages_hit = tuple(page.page_number for page in doc.pages)

            all_chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc.filename}::chunk_{local_idx + 1:04d}",
                    source_name=doc.filename,
                    chunk_index=local_idx + 1,
                    text=piece,
                    page_numbers=pages_hit,
                )
            )

    if not all_chunks:
        raise EmptyDocumentError(
            "Document chunking produced zero chunks.",
            guidance="Ensure uploaded documents contain readable text.",
        )

    return all_chunks
