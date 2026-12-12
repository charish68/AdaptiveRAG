"""FAISS vector index construction, persistence, and top-k search."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

from adaptiverag.common.types import Chunk
from adaptiverag.embeddings.encoder import l2_normalize

SUPPORTED_INDEX_TYPES = {"IndexFlatIP"}


@dataclass(frozen=True)
class RetrievedChunk:
    """One retrieved chunk paired with its similarity score and 1-based rank."""

    chunk: Chunk
    score: float
    rank: int


def extract_provenance(
    retrieved: Sequence[RetrievedChunk],
) -> tuple[tuple[str, ...], tuple[dict[str, str], ...]]:
    """Extract deduplicated source references and per-chunk metadata from hits."""
    sources: list[str] = []
    seen_sources: set[str] = set()
    metadata_entries: list[dict[str, str]] = []

    for item in retrieved:
        src = item.chunk.source
        if src not in seen_sources:
            seen_sources.add(src)
            sources.append(src)
        metadata_entries.append(
            {
                **dict(item.chunk.metadata),
                "chunk_id": item.chunk.chunk_id,
                "source": src,
                "rank": str(item.rank),
                "score": f"{item.score:.6f}",
            }
        )
    return tuple(sources), tuple(metadata_entries)


def _prepare_vectors(vectors: np.ndarray, normalize: bool) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D embeddings array, got shape {arr.shape}.")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"Embeddings array must be non-empty, got shape {arr.shape}.")
    if normalize:
        arr = l2_normalize(arr)
    return np.ascontiguousarray(arr, dtype=np.float32)


class FaissIndex:
    """FAISS index paired with ordered ``Chunk`` metadata."""

    def __init__(
        self,
        index: Any,
        chunks: Sequence[Chunk],
        dimension: int,
        index_type: str = "IndexFlatIP",
        normalize: bool = True,
    ) -> None:
        self._index = index
        self._chunks = list(chunks)
        self.dimension = dimension
        self.index_type = index_type
        self.normalize = normalize

    def __len__(self) -> int:
        return len(self._chunks)

    @property
    def chunks(self) -> tuple[Chunk, ...]:
        """Return an immutable view of indexed chunks."""
        return tuple(self._chunks)

    @classmethod
    def build(
        cls,
        chunks: Sequence[Chunk],
        embeddings: np.ndarray,
        index_type: str = "IndexFlatIP",
        normalize: bool = True,
    ) -> FaissIndex:
        """Build a FAISS index from chunks and precomputed embeddings."""
        if index_type not in SUPPORTED_INDEX_TYPES:
            raise ValueError(
                f"Unsupported index_type '{index_type}'. Supported: {sorted(SUPPORTED_INDEX_TYPES)}."
            )
        chunk_list = list(chunks)
        if not chunk_list:
            raise ValueError("Cannot build a FAISS index from zero chunks.")

        vectors = _prepare_vectors(embeddings, normalize=normalize)
        if vectors.shape[0] != len(chunk_list):
            raise ValueError(
                f"Chunk count ({len(chunk_list)}) does not match embedding rows ({vectors.shape[0]})."
            )

        import faiss

        dimension = int(vectors.shape[1])
        index = faiss.IndexFlatIP(dimension)
        index.add(vectors)
        return cls(
            index=index,
            chunks=chunk_list,
            dimension=dimension,
            index_type=index_type,
            normalize=normalize,
        )

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[RetrievedChunk]:
        """Return up to ``top_k`` chunks ranked by descending inner-product score."""
        if top_k <= 0:
            raise ValueError("top_k must be positive.")
        if not self._chunks:
            return []

        query = np.asarray(query_embedding, dtype=np.float32)
        if query.ndim == 1:
            query = query.reshape(1, -1)
        elif query.ndim != 2 or query.shape[0] != 1:
            raise ValueError(
                f"Expected a single 1D or (1, D) query vector, got shape {query.shape}."
            )
        if query.shape[1] != self.dimension:
            raise ValueError(
                f"Query dimension ({query.shape[1]}) does not match index dimension ({self.dimension})."
            )
        if self.normalize:
            query = l2_normalize(query)
        query = np.ascontiguousarray(query, dtype=np.float32)

        k = min(top_k, len(self._chunks))
        scores, indices = self._index.search(query, k)

        results: list[RetrievedChunk] = []
        rank = 1
        for score, idx in zip(scores[0], indices[0]):
            if int(idx) < 0:
                continue
            results.append(
                RetrievedChunk(
                    chunk=self._chunks[int(idx)],
                    score=float(score),
                    rank=rank,
                )
            )
            rank += 1
        return results

    def save(self, directory: Path) -> Path:
        """Persist the FAISS index, chunks, and metadata to ``directory``."""
        import faiss

        target_dir = directory.resolve()
        target_dir.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self._index, str(target_dir / "index.faiss"))
        serialized_chunks = [
            {
                "chunk_id": chunk.chunk_id,
                "text": chunk.text,
                "source": chunk.source,
                "metadata": dict(chunk.metadata),
            }
            for chunk in self._chunks
        ]
        (target_dir / "chunks.json").write_text(
            json.dumps(serialized_chunks, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        meta = {
            "dimension": self.dimension,
            "index_type": self.index_type,
            "normalize": self.normalize,
            "count": len(self._chunks),
        }
        (target_dir / "meta.json").write_text(
            json.dumps(meta, indent=2),
            encoding="utf-8",
        )
        return target_dir

    @classmethod
    def load(cls, directory: Path) -> FaissIndex:
        """Load a persisted ``FaissIndex`` from ``directory``."""
        import faiss

        source_dir = directory.resolve()
        index_path = source_dir / "index.faiss"
        chunks_path = source_dir / "chunks.json"
        meta_path = source_dir / "meta.json"
        for required in (index_path, chunks_path, meta_path):
            if not required.is_file():
                raise FileNotFoundError(f"Missing persisted index artifact: {required}")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        raw_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        chunks = [
            Chunk(
                chunk_id=item["chunk_id"],
                text=item["text"],
                source=item["source"],
                metadata=dict(item.get("metadata", {})),
            )
            for item in raw_chunks
        ]
        index = faiss.read_index(str(index_path))

        dimension = int(meta["dimension"])
        if index.d != dimension or index.ntotal != len(chunks):
            raise ValueError(
                f"Corrupted index artifacts in {source_dir}: "
                f"index(d={index.d}, ntotal={index.ntotal}) vs "
                f"meta(d={dimension}, count={len(chunks)})."
            )

        return cls(
            index=index,
            chunks=chunks,
            dimension=dimension,
            index_type=str(meta["index_type"]),
            normalize=bool(meta["normalize"]),
        )
