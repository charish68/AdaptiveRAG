"""Unit tests for Phase 3 embeddings and FAISS retrieval."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from adaptiverag.common.config import load_config
from adaptiverag.common.types import Chunk
from adaptiverag.embeddings import EmbeddingEncoder, l2_normalize
from adaptiverag.retrieval import DenseRetriever, FaissIndex


class _FakeSentenceTransformer:
    """Deterministic lightweight stand-in for SentenceTransformer."""

    def __init__(self) -> None:
        self.calls: list[tuple[list[str], int, bool]] = []

    def encode(
        self,
        sentences: list[str],
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        del convert_to_numpy, show_progress_bar
        self.calls.append((list(sentences), batch_size, normalize_embeddings))
        vectors = []
        for text in sentences:
            lower = text.lower()
            v0 = float(lower.count("paris") + lower.count("france"))
            v1 = float(lower.count("python") + lower.count("code"))
            v2 = float(lower.count("faiss") + lower.count("vector"))
            v3 = 0.1
            vectors.append([v0, v1, v2, v3])
        arr = np.asarray(vectors, dtype=np.float32)
        if normalize_embeddings:
            arr = l2_normalize(arr)
        return arr


def _sample_chunks() -> list[Chunk]:
    return [
        Chunk(chunk_id="c0", text="Paris is the capital of France.", source="geo.txt"),
        Chunk(chunk_id="c1", text="Python code runs on CPU.", source="prog.txt"),
        Chunk(chunk_id="c2", text="FAISS performs vector similarity search.", source="ir.txt"),
        Chunk(chunk_id="c3", text="France borders Spain and Italy.", source="geo2.txt"),
    ]


def test_l2_normalize_handles_zero_rows() -> None:
    arr = np.asarray([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    normed = l2_normalize(arr)
    assert np.allclose(normed[0], [0.6, 0.8], atol=1e-6)
    assert np.allclose(normed[1], [0.0, 0.0], atol=1e-6)

    vec = l2_normalize(np.asarray([0.0, 5.0], dtype=np.float32))
    assert np.allclose(vec, [0.0, 1.0], atol=1e-6)


def test_embedding_encoder_lazy_load_and_unload() -> None:
    load_count = 0
    fake = _FakeSentenceTransformer()

    def _loader() -> _FakeSentenceTransformer:
        nonlocal load_count
        load_count += 1
        return fake

    config = load_config()
    encoder = EmbeddingEncoder.from_config(config, model_loader=_loader)
    assert encoder.is_loaded is False
    assert load_count == 0

    empty = encoder.encode_texts([])
    assert empty.shape == (0, 0)
    assert encoder.is_loaded is False

    vecs = encoder.encode_texts(["Paris France", "Python code"])
    assert encoder.is_loaded is True
    assert load_count == 1
    assert vecs.dtype == np.float32
    assert vecs.shape == (2, 4)
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5)

    # Subsequent encode reuses loaded model rather than reloading.
    q = encoder.encode_query("Paris")
    assert q.shape == (4,)
    assert load_count == 1

    encoder.unload()
    assert encoder.is_loaded is False


def test_embedding_encoder_rejects_empty_query() -> None:
    encoder = EmbeddingEncoder(model_loader=_FakeSentenceTransformer)
    with pytest.raises(ValueError, match="non-empty"):
        encoder.encode_query("   ")
    assert encoder.is_loaded is False


def test_faiss_index_build_search_save_and_load(tmp_path: Path) -> None:
    chunks = _sample_chunks()
    encoder = EmbeddingEncoder(model_loader=_FakeSentenceTransformer)
    embeddings = encoder.encode_chunks(chunks)

    index = FaissIndex.build(chunks=chunks, embeddings=embeddings, index_type="IndexFlatIP")
    assert len(index) == 4
    assert index.dimension == 4

    q = encoder.encode_query("capital of Paris France")
    hits = index.search(q, top_k=2)
    assert len(hits) == 2
    assert hits[0].rank == 1
    assert hits[0].chunk.chunk_id == "c0"
    assert hits[0].score >= hits[1].score

    # top_k larger than corpus returns all available chunks.
    all_hits = index.search(q, top_k=10)
    assert len(all_hits) == 4

    saved_dir = index.save(tmp_path / "faiss_store")
    reloaded = FaissIndex.load(saved_dir)
    assert len(reloaded) == 4
    assert reloaded.dimension == 4
    assert reloaded.chunks == tuple(chunks)

    reloaded_hits = reloaded.search(q, top_k=2)
    assert [h.chunk.chunk_id for h in reloaded_hits] == [h.chunk.chunk_id for h in hits]
    assert np.allclose([h.score for h in reloaded_hits], [h.score for h in hits], atol=1e-6)


def test_faiss_index_validation_errors(tmp_path: Path) -> None:
    chunks = _sample_chunks()[:2]
    embeddings = np.ones((2, 4), dtype=np.float32)

    with pytest.raises(ValueError, match="zero chunks"):
        FaissIndex.build([], embeddings)

    with pytest.raises(ValueError, match="Unsupported index_type"):
        FaissIndex.build(chunks, embeddings, index_type="IndexIVFFlat")

    with pytest.raises(ValueError, match="does not match"):
        FaissIndex.build(chunks, np.ones((3, 4), dtype=np.float32))

    idx = FaissIndex.build(chunks, embeddings)
    with pytest.raises(ValueError, match="dimension"):
        idx.search(np.ones(5, dtype=np.float32), top_k=1)

    with pytest.raises(FileNotFoundError, match="Missing persisted index"):
        FaissIndex.load(tmp_path / "does_not_exist")


def test_dense_retriever_retrieve_and_retrieve_more(tmp_path: Path) -> None:
    chunks = _sample_chunks()
    config = load_config()
    encoder = EmbeddingEncoder.from_config(config, model_loader=_FakeSentenceTransformer)

    retriever = DenseRetriever.from_config(chunks=chunks, config=config, encoder=encoder)
    hits_initial = retriever.retrieve("FAISS vector search", top_k=2)
    assert len(hits_initial) == 2
    assert hits_initial[0].chunk.chunk_id == "c2"

    hits_more = retriever.retrieve_more("FAISS vector search")
    assert len(hits_more) == 4  # min(retrieve_more_k=10, corpus=4)

    save_dir = retriever.save(tmp_path / "ret_idx")
    reloaded = DenseRetriever.load(
        save_dir,
        encoder=encoder,
        default_top_k=config.retrieval.top_k,
        retrieve_more_k=config.retrieval.retrieve_more_k,
    )
    assert [h.chunk.chunk_id for h in reloaded.retrieve("FAISS vector search", top_k=2)] == [
        h.chunk.chunk_id for h in hits_initial
    ]


def test_embedding_dimensions_normalization_flag_and_cpu_device(tmp_path: Path) -> None:
    import torch

    assert torch.device("cpu").type == "cpu"

    unnorm_encoder = EmbeddingEncoder(normalize=False, device="cpu", model_loader=_FakeSentenceTransformer)
    raw = unnorm_encoder.encode_texts(["Paris France", "Python code"])
    assert raw.shape == (2, 4)
    assert not np.allclose(np.linalg.norm(raw, axis=1), 1.0, atol=1e-3)

    norm_encoder = EmbeddingEncoder(normalize=True, device="cpu", model_loader=_FakeSentenceTransformer)
    normed = norm_encoder.encode_texts(["Paris France", "Python code"])
    assert normed.shape == (2, 4)
    assert np.allclose(np.linalg.norm(normed, axis=1), 1.0, atol=1e-5)

    # Corrupted persisted metadata should raise on load.
    chunks = _sample_chunks()[:2]
    idx = FaissIndex.build(chunks, normed)
    saved = idx.save(tmp_path / "corrupt")
    (saved / "meta.json").write_text('{"dimension": 8, "index_type": "IndexFlatIP", "normalize": true, "count": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupted index artifacts"):
        FaissIndex.load(saved)
