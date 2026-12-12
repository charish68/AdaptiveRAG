"""Unit tests for Phase 2 document ingestion (cleaning, loading, chunking)."""

from __future__ import annotations

from pathlib import Path

import pytest

from adaptiverag.common.config import IngestionConfig
from adaptiverag.ingestion import (
    LoadedDocument,
    chunk_documents,
    chunk_text,
    clean_text,
    ingest_path,
    load_directory,
    load_document,
    load_pdf_file,
    load_text_file,
)


def _build_pdf_bytes(page_texts: list[str]) -> bytes:
    """Create a valid minimal PDF containing one page per entry in ``page_texts``."""
    objects: list[bytes] = []
    # 1: Catalog, 2: Pages, 3: Font, then per-page (Page, Content)
    page_ids = [4 + 2 * i for i in range(len(page_texts))]
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Count {len(page_texts)} /Kids [{kids}] >>".encode("ascii"))
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    for idx, text in enumerate(page_texts):
        page_id = 4 + 2 * idx
        content_id = page_id + 1
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
        page_obj = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>"
        ).encode("ascii")
        content_obj = (
            f"<< /Length {len(stream)} >>\nstream\n".encode("ascii")
            + stream
            + b"\nendstream"
        )
        objects.append(page_obj)
        objects.append(content_obj)

    chunks = [b"%PDF-1.4\n"]
    offsets = [0]
    for obj_num, body in enumerate(objects, start=1):
        offsets.append(sum(len(c) for c in chunks))
        chunks.append(f"{obj_num} 0 obj\n".encode("ascii") + body + b"\nendobj\n")

    xref_offset = sum(len(c) for c in chunks)
    xref_lines = [f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii")]
    for off in offsets[1:]:
        xref_lines.append(f"{off:010d} 00000 n \n".encode("ascii"))
    trailer = (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n"
    ).encode("ascii")
    return b"".join(chunks + xref_lines + [trailer])


def test_clean_text_normalizes_whitespace_and_control_chars() -> None:
    raw = "Line  one\t\twith   spaces\r\n\r\n\r\n\r\nLine\x00 two  \rLine three"
    cleaned = clean_text(raw)
    assert cleaned == "Line one with spaces\n\nLine two\nLine three"
    assert clean_text("") == ""
    assert clean_text("   \t\r\n  ") == ""


def test_load_text_file_and_cp1252_fallback(tmp_path: Path) -> None:
    utf8_file = tmp_path / "sample.txt"
    utf8_file.write_bytes(b"AdaptiveRAG   test\r\nSecond   line.")
    doc = load_text_file(utf8_file)
    assert doc.text == "AdaptiveRAG test\nSecond line."
    assert doc.metadata["file_name"] == "sample.txt"
    assert doc.metadata["file_type"] == "txt"

    cp_file = tmp_path / "latin.md"
    cp_file.write_bytes("Café — note".encode("cp1252"))
    doc_cp = load_document(cp_file)
    assert "Café" in doc_cp.text
    assert doc_cp.metadata["file_type"] == "md"


def test_load_real_pdf_file_and_empty_pdf(tmp_path: Path) -> None:
    from pypdf import PdfWriter

    pdf_path = tmp_path / "sample.pdf"
    pdf_path.write_bytes(
        _build_pdf_bytes(
            [
                "AdaptiveRAG   first page   evidence.",
                "",
                "Second page verification text.",
            ]
        )
    )
    doc = load_pdf_file(pdf_path)
    assert doc.text == "AdaptiveRAG first page evidence.\n\nSecond page verification text."
    assert doc.metadata["file_name"] == "sample.pdf"
    assert doc.metadata["file_type"] == "pdf"
    assert doc.metadata["page_count"] == "3"

    empty_pdf = tmp_path / "blank.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with empty_pdf.open("wb") as handle:
        writer.write(handle)
    blank_doc = load_pdf_file(empty_pdf)
    assert blank_doc.text == ""
    assert blank_doc.metadata["page_count"] == "1"


def test_load_document_rejects_unsupported_extension(tmp_path: Path) -> None:
    bad = tmp_path / "data.csv"
    bad.write_text("a,b\n1,2", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported document extension"):
        load_document(bad)


def test_load_directory_deterministic_and_skips_empty(tmp_path: Path) -> None:
    (tmp_path / "b.txt").write_text("Second file words.", encoding="utf-8")
    (tmp_path / "empty.txt").write_text("   \n\t  ", encoding="utf-8")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "a.md").write_text("Nested markdown file.", encoding="utf-8")
    (tmp_path / "ignored.json").write_text("{}", encoding="utf-8")

    docs = load_directory(tmp_path, recursive=True)
    assert [Path(d.source).name for d in docs] == ["b.txt", "a.md"]


def test_chunk_text_overlap_boundaries_and_min_words() -> None:
    words = [f"w{i}" for i in range(25)]
    text = " ".join(words)
    chunks = chunk_text(
        text=text,
        source="doc.txt",
        chunk_size_words=10,
        chunk_overlap_words=3,
        min_chunk_words=4,
        doc_id="testdoc",
    )
    # step = 7: [0:10], [7:17], [14:24], [21:25] (4 words >= min_chunk_words=4)
    assert len(chunks) == 4
    assert chunks[0].chunk_id == "testdoc::chunk_0000"
    assert chunks[0].text.split() == words[0:10]
    assert chunks[1].text.split() == words[7:17]
    assert chunks[2].text.split() == words[14:24]
    assert chunks[3].text.split() == words[21:25]
    assert chunks[1].metadata["start_word"] == "7"
    assert chunks[1].metadata["end_word"] == "17"
    assert chunks[1].metadata["word_count"] == "10"


def test_chunk_text_skips_short_document_and_short_tail() -> None:
    assert chunk_text("too short text", source="s.txt", chunk_size_words=10, chunk_overlap_words=2, min_chunk_words=5) == []

    words = [f"w{i}" for i in range(12)]
    # step = 8: [0:10] (10 words), [8:12] (4 words < min_chunk_words=5 -> skipped)
    chunks = chunk_text(
        " ".join(words),
        source="s.txt",
        chunk_size_words=10,
        chunk_overlap_words=2,
        min_chunk_words=5,
    )
    assert len(chunks) == 1
    assert chunks[0].text.split() == words[0:10]


def test_chunk_text_invalid_params_raise() -> None:
    with pytest.raises(ValueError, match="chunk_size_words"):
        chunk_text("a b c", source="s", chunk_size_words=0)
    with pytest.raises(ValueError, match="chunk_overlap_words"):
        chunk_text("a b c", source="s", chunk_size_words=5, chunk_overlap_words=5)
    with pytest.raises(ValueError, match="min_chunk_words"):
        chunk_text("a b c", source="s", chunk_size_words=5, chunk_overlap_words=1, min_chunk_words=0)


def test_chunk_documents_and_ingest_path(tmp_path: Path) -> None:
    file_path = tmp_path / "article.txt"
    file_path.write_text(" ".join(f"tok{i}" for i in range(30)), encoding="utf-8")
    pdf_path = tmp_path / "paper.pdf"
    pdf_path.write_bytes(_build_pdf_bytes([" ".join(f"pdf{i}" for i in range(25))]))
    (tmp_path / "empty.txt").write_text("   \n ", encoding="utf-8")
    cfg = IngestionConfig(chunk_size_words=15, chunk_overlap_words=5, min_chunk_words=5)

    chunks = ingest_path(file_path, cfg)
    assert len(chunks) == 3
    assert all(c.source == str(file_path.resolve()) for c in chunks)
    assert chunks[0].metadata["file_name"] == "article.txt"
    assert chunks[0].metadata["file_type"] == "txt"

    dir_chunks = ingest_path(tmp_path, cfg)
    sources = {Path(c.source).name for c in dir_chunks}
    assert sources == {"article.txt", "paper.pdf"}
    pdf_chunks = [c for c in dir_chunks if Path(c.source).name == "paper.pdf"]
    assert len(pdf_chunks) == 2
    assert pdf_chunks[0].metadata["file_type"] == "pdf"
    assert pdf_chunks[0].metadata["page_count"] == "1"

    docs = [LoadedDocument(text=" ".join(f"x{i}" for i in range(20)), source="mem://1", metadata={"topic": "qa"})]
    doc_chunks = chunk_documents(docs, cfg)
    assert len(doc_chunks) == 2
    assert doc_chunks[0].chunk_id == "doc_0000::chunk_0000"
    assert doc_chunks[0].metadata["topic"] == "qa"
    assert chunk_text("", source="empty.txt") == []
