"""Document ingestion: PDF/TXT loading, text cleaning, and word chunking."""

from adaptiverag.ingestion.chunker import chunk_documents, chunk_text, ingest_path
from adaptiverag.ingestion.cleaning import clean_text
from adaptiverag.ingestion.loaders import (
    LoadedDocument,
    load_directory,
    load_document,
    load_pdf_file,
    load_text_file,
)

__all__ = [
    "LoadedDocument",
    "chunk_documents",
    "chunk_text",
    "clean_text",
    "ingest_path",
    "load_directory",
    "load_document",
    "load_pdf_file",
    "load_text_file",
]
