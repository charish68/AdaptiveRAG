"""Word-based sliding-window chunking for cleaned documents."""

from __future__ import annotations

from collections.abc import Sequence
import hashlib
from pathlib import Path

from adaptiverag.common.config import IngestionConfig
from adaptiverag.common.types import Chunk
from adaptiverag.ingestion.cleaning import clean_text
from adaptiverag.ingestion.loaders import LoadedDocument, load_directory, load_document


def _make_doc_prefix(source: str, doc_id: str | None = None) -> str:
    if doc_id:
        return doc_id
    digest = hashlib.sha1(source.encode("utf-8")).hexdigest()[:10]
    return f"doc_{digest}"


def chunk_text(
    text: str,
    source: str,
    chunk_size_words: int = 180,
    chunk_overlap_words: int = 40,
    min_chunk_words: int = 20,
    metadata: dict[str, str] | None = None,
    doc_id: str | None = None,
) -> list[Chunk]:
    """Split text into overlapping word chunks.

    Chunks with fewer than ``min_chunk_words`` words are omitted so noisy
    document fragments and short trailing overlaps do not enter the index.
    """
    if chunk_size_words <= 0:
        raise ValueError("chunk_size_words must be positive.")
    if chunk_overlap_words < 0 or chunk_overlap_words >= chunk_size_words:
        raise ValueError("chunk_overlap_words must satisfy 0 <= overlap < chunk_size_words.")
    if min_chunk_words <= 0:
        raise ValueError("min_chunk_words must be positive.")

    cleaned = clean_text(text)
    if not cleaned:
        return []

    words = cleaned.split()
    if len(words) < min_chunk_words:
        return []

    step = chunk_size_words - chunk_overlap_words
    prefix = _make_doc_prefix(source, doc_id=doc_id)
    base_meta = dict(metadata or {})
    chunks: list[Chunk] = []

    start = 0
    chunk_idx = 0
    total_words = len(words)
    while start < total_words:
        end = min(start + chunk_size_words, total_words)
        window = words[start:end]
        if len(window) >= min_chunk_words:
            chunk_meta = {
                **base_meta,
                "chunk_index": str(chunk_idx),
                "start_word": str(start),
                "end_word": str(end),
                "word_count": str(len(window)),
            }
            chunks.append(
                Chunk(
                    chunk_id=f"{prefix}::chunk_{chunk_idx:04d}",
                    text=" ".join(window),
                    source=source,
                    metadata=chunk_meta,
                )
            )
            chunk_idx += 1
        if end == total_words:
            break
        start += step

    return chunks


def chunk_documents(
    documents: Sequence[LoadedDocument],
    config: IngestionConfig,
) -> list[Chunk]:
    """Chunk a sequence of loaded documents using ``IngestionConfig``."""
    all_chunks: list[Chunk] = []
    for index, doc in enumerate(documents):
        doc_chunks = chunk_text(
            text=doc.text,
            source=doc.source,
            chunk_size_words=config.chunk_size_words,
            chunk_overlap_words=config.chunk_overlap_words,
            min_chunk_words=config.min_chunk_words,
            metadata=doc.metadata,
            doc_id=f"doc_{index:04d}",
        )
        all_chunks.extend(doc_chunks)
    return all_chunks


def ingest_path(path: Path, config: IngestionConfig, recursive: bool = True) -> list[Chunk]:
    """Load and chunk a single file or a directory of documents."""
    resolved = path.resolve()
    if resolved.is_dir():
        docs = load_directory(resolved, recursive=recursive)
        return chunk_documents(docs, config)
    if resolved.is_file():
        doc = load_document(resolved)
        return chunk_documents([doc], config)
    raise FileNotFoundError(f"Ingestion path does not exist: {resolved}")
