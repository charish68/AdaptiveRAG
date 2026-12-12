"""Dense retriever combining ``EmbeddingEncoder`` and ``FaissIndex``."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from adaptiverag.common.types import Chunk
from adaptiverag.embeddings.encoder import EmbeddingEncoder
from adaptiverag.retrieval.faiss_store import FaissIndex, RetrievedChunk

if TYPE_CHECKING:
    from adaptiverag.common.config import AppConfig


class DenseRetriever:
    """High-level dense retriever supporting initial top-k and expanded retrieval."""

    def __init__(
        self,
        encoder: EmbeddingEncoder,
        index: FaissIndex,
        default_top_k: int = 5,
        retrieve_more_k: int = 10,
    ) -> None:
        if default_top_k <= 0 or retrieve_more_k < default_top_k:
            raise ValueError("retrieve_more_k must be >= a positive default_top_k.")
        self.encoder = encoder
        self.index = index
        self.default_top_k = default_top_k
        self.retrieve_more_k = retrieve_more_k

    @classmethod
    def from_chunks(
        cls,
        chunks: Sequence[Chunk],
        encoder: EmbeddingEncoder,
        index_type: str = "IndexFlatIP",
        default_top_k: int = 5,
        retrieve_more_k: int = 10,
    ) -> DenseRetriever:
        """Encode ``chunks`` and build an in-memory ``DenseRetriever``."""
        embeddings = encoder.encode_chunks(chunks)
        index = FaissIndex.build(
            chunks=chunks,
            embeddings=embeddings,
            index_type=index_type,
            normalize=encoder.normalize,
        )
        return cls(
            encoder=encoder,
            index=index,
            default_top_k=default_top_k,
            retrieve_more_k=retrieve_more_k,
        )

    @classmethod
    def from_config(
        cls,
        chunks: Sequence[Chunk],
        config: AppConfig,
        encoder: EmbeddingEncoder | None = None,
    ) -> DenseRetriever:
        """Construct a ``DenseRetriever`` from ``AppConfig``."""
        active_encoder = encoder or EmbeddingEncoder.from_config(config)
        return cls.from_chunks(
            chunks=chunks,
            encoder=active_encoder,
            index_type=config.retrieval.index_type,
            default_top_k=config.retrieval.top_k,
            retrieve_more_k=config.retrieval.retrieve_more_k,
        )

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """Retrieve top-k chunks for ``query``."""
        k = self.default_top_k if top_k is None else top_k
        query_vec = self.encoder.encode_query(query)
        return self.index.search(query_vec, top_k=k)

    def retrieve_more(self, query: str, extra_k: int | None = None) -> list[RetrievedChunk]:
        """Retrieve an expanded set of chunks (``retrieve_more_k`` by default)."""
        k = self.retrieve_more_k if extra_k is None else extra_k
        return self.retrieve(query, top_k=k)

    def save(self, directory: Path) -> Path:
        """Persist the underlying FAISS index to ``directory``."""
        return self.index.save(directory)

    @classmethod
    def load(
        cls,
        directory: Path,
        encoder: EmbeddingEncoder,
        default_top_k: int = 5,
        retrieve_more_k: int = 10,
    ) -> DenseRetriever:
        """Reload a persisted ``FaissIndex`` paired with ``encoder``."""
        index = FaissIndex.load(directory)
        return cls(
            encoder=encoder,
            index=index,
            default_top_k=default_top_k,
            retrieve_more_k=retrieve_more_k,
        )
