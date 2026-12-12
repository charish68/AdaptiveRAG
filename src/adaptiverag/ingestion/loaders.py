"""PDF and plain-text document loaders."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from pathlib import Path

from adaptiverag.ingestion.cleaning import clean_text

logger = logging.getLogger(__name__)

SUPPORTED_TEXT_EXTENSIONS = {".txt", ".md"}
SUPPORTED_PDF_EXTENSIONS = {".pdf"}
SUPPORTED_EXTENSIONS = SUPPORTED_TEXT_EXTENSIONS | SUPPORTED_PDF_EXTENSIONS


@dataclass(frozen=True)
class LoadedDocument:
    """Cleaned text and provenance metadata extracted from a source file."""

    text: str
    source: str
    metadata: dict[str, str] = field(default_factory=dict)


def _read_text_with_fallback(path: Path) -> str:
    raw_bytes = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-8", "cp1252"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Could not decode text file with supported encodings: {path}")


def load_text_file(path: Path) -> LoadedDocument:
    """Load and clean a UTF-8 or Windows-1252 plain-text/markdown file."""
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Text file not found: {resolved}")
    cleaned = clean_text(_read_text_with_fallback(resolved))
    return LoadedDocument(
        text=cleaned,
        source=str(resolved),
        metadata={"file_name": resolved.name, "file_type": resolved.suffix.lower().lstrip(".")},
    )


def load_pdf_file(path: Path) -> LoadedDocument:
    """Load and clean text from a PDF file using ``pypdf``."""
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"PDF file not found: {resolved}")

    # Lazy import keeps non-PDF callers free of pypdf overhead at import time.
    from pypdf import PdfReader

    reader = PdfReader(str(resolved))
    pages: list[str] = []
    for page in reader.pages:
        extracted = clean_text(page.extract_text() or "")
        if extracted:
            pages.append(extracted)
    combined = "\n\n".join(pages)
    return LoadedDocument(
        text=combined,
        source=str(resolved),
        metadata={
            "file_name": resolved.name,
            "file_type": "pdf",
            "page_count": str(len(reader.pages)),
        },
    )


def load_document(path: Path) -> LoadedDocument:
    """Load a single ``.txt``, ``.md``, or ``.pdf`` document."""
    suffix = path.suffix.lower()
    if suffix in SUPPORTED_TEXT_EXTENSIONS:
        return load_text_file(path)
    if suffix in SUPPORTED_PDF_EXTENSIONS:
        return load_pdf_file(path)
    raise ValueError(
        f"Unsupported document extension '{path.suffix}' for {path}. "
        f"Supported: {sorted(SUPPORTED_EXTENSIONS)}."
    )


def load_directory(directory: Path, recursive: bool = True) -> list[LoadedDocument]:
    """Load all supported documents in ``directory`` in deterministic path order."""
    resolved = directory.resolve()
    if not resolved.is_dir():
        raise NotADirectoryError(f"Directory not found: {resolved}")

    pattern = "**/*" if recursive else "*"
    candidates = sorted(
        p for p in resolved.glob(pattern) if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    documents: list[LoadedDocument] = []
    for file_path in candidates:
        doc = load_document(file_path)
        if not doc.text:
            logger.warning("Skipping empty document after cleaning: %s", file_path)
            continue
        documents.append(doc)
    return documents
