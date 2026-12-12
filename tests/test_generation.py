"""Unit tests for Phase 4 local LLM wrapper, DirectLLM, and BaselineRAG."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pytest
import torch

from adaptiverag.common.config import load_config
from adaptiverag.common.types import Chunk
from adaptiverag.embeddings import EmbeddingEncoder, l2_normalize
from adaptiverag.generation import (
    BaselineRAG,
    DIRECT_SYSTEM_PROMPT,
    DirectLLM,
    GenerationError,
    GenerationResult,
    LoadedLLMArtifacts,
    LocalLLM,
    RAG_SYSTEM_PROMPT,
    build_direct_prompt,
    build_rag_prompt,
    format_evidence_context,
)
from adaptiverag.retrieval import DenseRetriever, FaissIndex, RetrievedChunk


class _FakeTokenizer:
    """Lightweight deterministic tokenizer supporting optional chat templates."""

    def __init__(self, with_chat_template: bool = True) -> None:
        self.pad_token_id = 0
        self.eos_token_id = 2
        self.chat_template = "fake-template" if with_chat_template else None
        self.last_formatted: str | None = None

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        del tokenize
        parts = [f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages]
        if add_generation_prompt:
            parts.append("<assistant>")
        return "\n".join(parts)

    def __call__(
        self,
        text: str,
        return_tensors: str | None = None,
        truncation: bool = True,
        max_length: int = 1024,
        add_special_tokens: bool = True,
    ) -> dict[str, Any]:
        del add_special_tokens
        self.last_formatted = text
        words = text.split()
        ids = [10 + (idx % 50) for idx in range(len(words))]
        if truncation and len(ids) > max_length:
            ids = ids[:max_length]
        if return_tensors == "pt":
            tensor = torch.tensor([ids], dtype=torch.long)
            return {"input_ids": tensor, "attention_mask": torch.ones_like(tensor)}
        return {"input_ids": ids}

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        mapping = {101: "Paris", 102: "is", 103: "the", 104: "capital."}
        return " ".join(mapping.get(int(tok), f"tok{tok}") for tok in token_ids)


class _FakeCausalModel:
    """Mock causal LM verifying CPU tensors and returning deterministic token IDs."""

    def __init__(
        self,
        output_tokens: list[int] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.output_tokens = output_tokens if output_tokens is not None else [101, 102, 103, 104]
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def generate(self, **kwargs: Any) -> torch.Tensor:
        self.calls.append(kwargs)
        input_ids = kwargs["input_ids"]
        assert input_ids.device.type == "cpu"
        if self.error is not None:
            raise self.error
        out = torch.tensor([self.output_tokens], dtype=torch.long)
        return torch.cat([input_ids, out], dim=1)


class _FakeSeq2SeqModel:
    """Mock encoder-decoder LM returning only target token IDs."""

    def __init__(self, output_tokens: list[int] | None = None) -> None:
        self.output_tokens = output_tokens if output_tokens is not None else [101, 104]
        self.calls: list[dict[str, Any]] = []

    def generate(self, **kwargs: Any) -> torch.Tensor:
        self.calls.append(kwargs)
        assert kwargs["input_ids"].device.type == "cpu"
        return torch.tensor([self.output_tokens], dtype=torch.long)


class _FakeEmbeddingModel:
    def encode(
        self,
        sentences: list[str],
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        del batch_size, convert_to_numpy, show_progress_bar
        rows = []
        for text in sentences:
            low = text.lower()
            rows.append(
                [
                    float(low.count("paris") + low.count("france")),
                    float(low.count("faiss") + low.count("vector")),
                    0.1,
                ]
            )
        arr = np.asarray(rows, dtype=np.float32)
        return l2_normalize(arr) if normalize_embeddings else arr


def _make_mock_llm(
    output_tokens: list[int] | None = None,
    error: Exception | None = None,
    with_chat_template: bool = True,
    is_encoder_decoder: bool = False,
    max_input_tokens: int = 1024,
    temperature: float = 0.0,
) -> tuple[LocalLLM, list[str]]:
    loaded_names: list[str] = []

    def _loader(name: str) -> LoadedLLMArtifacts:
        loaded_names.append(name)
        tokenizer = _FakeTokenizer(with_chat_template=with_chat_template)
        model = (
            _FakeSeq2SeqModel(output_tokens=output_tokens)
            if is_encoder_decoder
            else _FakeCausalModel(output_tokens=output_tokens, error=error)
        )
        return LoadedLLMArtifacts(
            model=model,
            tokenizer=tokenizer,
            is_encoder_decoder=is_encoder_decoder,
            model_name=name,
        )

    llm = LocalLLM(
        model_name="Qwen/Qwen2.5-0.5B-Instruct",
        fallback_model_name="google/flan-t5-base",
        max_new_tokens=64,
        max_input_tokens=max_input_tokens,
        temperature=temperature,
        device="cpu",
        timeout_seconds=10.0,
        seed=42,
        model_loader=_loader,
    )
    return llm, loaded_names


def test_prompt_construction_direct_and_rag() -> None:
    sys_d, usr_d = build_direct_prompt("  What is the capital of France?  ")
    assert sys_d == DIRECT_SYSTEM_PROMPT
    assert "Question: What is the capital of France?" in usr_d

    chunks = [
        RetrievedChunk(
            chunk=Chunk(chunk_id="c0", text="Paris is the capital of France.", source="geo.txt"),
            score=0.92,
            rank=1,
        ),
        RetrievedChunk(
            chunk=Chunk(chunk_id="c1", text="Lyon is a city in France.", source="geo2.txt"),
            score=0.51,
            rank=2,
        ),
    ]
    sys_r, usr_r = build_rag_prompt("What is the capital of France?", chunks, max_context_chars=500)
    assert sys_r == RAG_SYSTEM_PROMPT
    assert "Do NOT invent facts" in sys_r
    assert "[1] (source=geo.txt, chunk_id=c0, score=0.9200)" in usr_r
    assert "Paris is the capital of France." in usr_r

    empty_ctx = format_evidence_context([])
    assert "No evidence passages retrieved" in empty_ctx

    with pytest.raises(ValueError, match="non-empty"):
        build_direct_prompt("   ")
    with pytest.raises(ValueError, match="non-empty"):
        build_rag_prompt("", chunks)


def test_local_llm_lazy_init_cpu_truncation_and_unload() -> None:
    llm, loaded = _make_mock_llm(max_input_tokens=12)
    assert llm.is_loaded is False
    assert loaded == []

    # Long prompt triggers truncation at max_input_tokens=12.
    long_prompt = " ".join(f"w{i}" for i in range(40))
    out = llm.generate(user_prompt=long_prompt, system_prompt="System instruction.")
    assert llm.is_loaded is True
    assert loaded == ["Qwen/Qwen2.5-0.5B-Instruct"]
    assert out.model_name == "Qwen/Qwen2.5-0.5B-Instruct"
    assert out.input_tokens == 12
    assert out.truncated is True
    assert out.output_tokens == 4
    assert out.text == "Paris is the capital."
    assert out.latency_s >= 0.0
    assert out.model_config["device"] == "cpu"
    assert out.generation_params["do_sample"] is False

    llm.unload()
    assert llm.is_loaded is False


def test_local_llm_seq2seq_and_fallback_on_load_error() -> None:
    attempts: list[str] = []

    def _fallback_loader(name: str) -> LoadedLLMArtifacts:
        attempts.append(name)
        if name == "Qwen/Qwen2.5-0.5B-Instruct":
            raise MemoryError("Simulated OOM for primary model")
        return LoadedLLMArtifacts(
            model=_FakeSeq2SeqModel(output_tokens=[101, 104]),
            tokenizer=_FakeTokenizer(with_chat_template=False),
            is_encoder_decoder=True,
            model_name=name,
        )

    llm = LocalLLM(
        model_name="Qwen/Qwen2.5-0.5B-Instruct",
        fallback_model_name="google/flan-t5-base",
        device="cpu",
        allow_fallback=True,
        model_loader=_fallback_loader,
    )
    out = llm.generate("What is the capital?")
    assert attempts == ["Qwen/Qwen2.5-0.5B-Instruct", "google/flan-t5-base"]
    assert llm.active_model_name == "google/flan-t5-base"
    assert out.text == "Paris capital."
    assert out.output_tokens == 2
    assert out.model_config["is_encoder_decoder"] is True


def test_local_llm_generation_failures_and_validation() -> None:
    with pytest.raises(ValueError, match="CPU-only"):
        LocalLLM(device="cuda")

    timeout_llm, _ = _make_mock_llm(error=TimeoutError("Timed out"))
    with pytest.raises(GenerationError, match="timed out"):
        timeout_llm.generate("Test question")

    crash_llm, _ = _make_mock_llm(error=RuntimeError("Backend failure"))
    with pytest.raises(GenerationError, match="Generation failed"):
        crash_llm.generate("Test question")


def test_direct_llm_pipeline_and_logging(caplog: pytest.LogCaptureFixture) -> None:
    config = load_config()
    llm, _ = _make_mock_llm()
    direct = DirectLLM.from_config(config, llm=llm)

    with caplog.at_level(logging.INFO, logger="adaptiverag"):
        result = direct.answer("What is the capital of France?")

    assert isinstance(result, GenerationResult)
    assert result.mode == "direct_llm"
    assert result.answer == "Paris is the capital."
    assert result.retrieved_chunks == ()
    assert result.sources == ()
    assert result.source_metadata == ()
    assert result.retrieval_latency_s == 0.0
    assert result.generation_latency_s >= 0.0
    assert result.total_latency_s >= result.generation_latency_s
    assert result.input_tokens > 0
    assert result.output_tokens == 4
    assert "direct_llm model=Qwen/Qwen2.5-0.5B-Instruct" in caplog.text
    assert "model_config=" in caplog.text
    assert "generation_params=" in caplog.text


def test_baseline_rag_integration_metadata_and_unload(caplog: pytest.LogCaptureFixture) -> None:
    config = load_config()
    chunks = [
        Chunk(
            chunk_id="geo_0",
            text="Paris is the capital of France.",
            source="docs/france.txt",
            metadata={"file_type": "txt", "section": "overview"},
        ),
        Chunk(
            chunk_id="geo_1",
            text="Paris hosts major museums in France.",
            source="docs/france.txt",
            metadata={"file_type": "txt", "section": "culture"},
        ),
        Chunk(
            chunk_id="ir_0",
            text="FAISS provides vector similarity search.",
            source="docs/faiss.pdf",
            metadata={"file_type": "pdf", "page_count": "2"},
        ),
    ]
    encoder = EmbeddingEncoder.from_config(config, model_loader=_FakeEmbeddingModel)
    retriever = DenseRetriever.from_config(chunks=chunks, config=config, encoder=encoder)
    llm, _ = _make_mock_llm()
    rag = BaselineRAG.from_config(
        config=config,
        retriever=retriever,
        llm=llm,
        unload_encoder_before_generation=True,
    )

    with caplog.at_level(logging.INFO, logger="adaptiverag"):
        result = rag.answer("What is the capital of Paris France?", top_k=2)

    assert result.mode == "conventional_rag"
    assert result.answer == "Paris is the capital."
    assert len(result.retrieved_chunks) == 2
    assert result.retrieved_chunks[0].chunk.chunk_id in {"geo_0", "geo_1"}
    # Deduplicated sources preserving rank order.
    assert result.sources == ("docs/france.txt",)
    assert len(result.source_metadata) == 2
    assert result.source_metadata[0]["source"] == "docs/france.txt"
    assert result.source_metadata[0]["file_type"] == "txt"
    assert result.source_metadata[0]["rank"] == "1"
    assert "score" in result.source_metadata[0]
    assert result.retrieval_latency_s >= 0.0
    assert result.generation_latency_s >= 0.0
    assert result.total_latency_s >= (result.retrieval_latency_s + result.generation_latency_s)
    # Encoder was unloaded prior to generation to save RAM.
    assert encoder.is_loaded is False
    assert llm.is_loaded is True
    assert "baseline_rag model=Qwen/Qwen2.5-0.5B-Instruct" in caplog.text


def test_baseline_rag_empty_retrieval_handling() -> None:
    class _EmptyIndex(FaissIndex):
        def __init__(self) -> None:
            super().__init__(index=None, chunks=[], dimension=3)

        def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[RetrievedChunk]:
            del query_embedding, top_k
            return []

    encoder = EmbeddingEncoder(model_loader=_FakeEmbeddingModel)
    retriever = DenseRetriever(encoder=encoder, index=_EmptyIndex(), default_top_k=5, retrieve_more_k=10)
    llm, _ = _make_mock_llm(output_tokens=[101])
    rag = BaselineRAG(retriever=retriever, llm=llm, top_k=5)

    result = rag.answer("Unanswerable question?")
    assert result.retrieved_chunks == ()
    assert result.sources == ()
    assert result.source_metadata == ()
    assert "No evidence passages retrieved." in (llm._tokenizer.last_formatted or "")
