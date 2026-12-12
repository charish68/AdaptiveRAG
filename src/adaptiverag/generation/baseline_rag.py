"""Conventional Baseline RAG: always retrieve top-k chunks and generate an answer."""

from __future__ import annotations

import json
import logging
import time
from typing import TYPE_CHECKING

from adaptiverag.common.seed import set_global_seed
from adaptiverag.generation.llm import LocalLLM
from adaptiverag.generation.prompts import build_rag_prompt
from adaptiverag.generation.results import GenerationResult
from adaptiverag.retrieval.faiss_store import RetrievedChunk, extract_provenance
from adaptiverag.retrieval.retriever import DenseRetriever

if TYPE_CHECKING:
    from adaptiverag.common.config import AppConfig

logger = logging.getLogger(__name__)

_extract_provenance = extract_provenance


class BaselineRAG:
    """Conventional RAG baseline that always generates from top-k retrieved chunks."""

    def __init__(
        self,
        retriever: DenseRetriever,
        llm: LocalLLM,
        top_k: int | None = None,
        max_context_chars: int = 4000,
        unload_encoder_before_generation: bool = False,
        seed: int | None = 42,
    ) -> None:
        if top_k is not None and top_k <= 0:
            raise ValueError("top_k must be positive when provided.")
        if max_context_chars <= 0:
            raise ValueError("max_context_chars must be positive.")

        self.retriever = retriever
        self.llm = llm
        self.top_k = top_k
        self.max_context_chars = max_context_chars
        self.unload_encoder_before_generation = unload_encoder_before_generation
        self.seed = seed

    @classmethod
    def from_config(
        cls,
        config: AppConfig,
        retriever: DenseRetriever,
        llm: LocalLLM | None = None,
        max_context_chars: int = 4000,
        unload_encoder_before_generation: bool = False,
    ) -> BaselineRAG:
        """Construct ``BaselineRAG`` from ``AppConfig``."""
        active_llm = llm or LocalLLM.from_config(config)
        return cls(
            retriever=retriever,
            llm=active_llm,
            top_k=config.retrieval.top_k,
            max_context_chars=max_context_chars,
            unload_encoder_before_generation=unload_encoder_before_generation,
            seed=config.seed,
        )

    def answer(self, question: str, top_k: int | None = None) -> GenerationResult:
        """Retrieve evidence for ``question`` and generate an evidence-grounded answer."""
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question must be a non-empty string.")
        if self.seed is not None:
            set_global_seed(self.seed)

        total_t0 = time.perf_counter()

        k = self.top_k if top_k is None else top_k
        ret_t0 = time.perf_counter()
        retrieved = self.retriever.retrieve(question, top_k=k)
        retrieval_latency_s = time.perf_counter() - ret_t0

        if self.unload_encoder_before_generation:
            self.retriever.encoder.unload()

        system_prompt, user_prompt = build_rag_prompt(
            question=question,
            retrieved=retrieved,
            max_context_chars=self.max_context_chars,
        )
        gen_out = self.llm.generate(user_prompt=user_prompt, system_prompt=system_prompt)
        total_latency_s = time.perf_counter() - total_t0

        sources, source_metadata = _extract_provenance(retrieved)
        logger.info(
            "baseline_rag model=%s retrieved=%d input_tokens=%d output_tokens=%d "
            "retrieval_latency_s=%.3f generation_latency_s=%.3f total_latency_s=%.3f "
            "model_config=%s generation_params=%s",
            gen_out.model_name,
            len(retrieved),
            gen_out.input_tokens,
            gen_out.output_tokens,
            retrieval_latency_s,
            gen_out.latency_s,
            total_latency_s,
            json.dumps(gen_out.model_config, sort_keys=True),
            json.dumps(gen_out.generation_params, sort_keys=True),
        )
        return GenerationResult(
            question=question.strip(),
            answer=gen_out.text,
            mode="conventional_rag",
            model_name=gen_out.model_name,
            model_config=dict(gen_out.model_config),
            generation_params=dict(gen_out.generation_params),
            retrieved_chunks=tuple(retrieved),
            sources=sources,
            source_metadata=source_metadata,
            input_tokens=gen_out.input_tokens,
            output_tokens=gen_out.output_tokens,
            retrieval_latency_s=retrieval_latency_s,
            generation_latency_s=gen_out.latency_s,
            total_latency_s=total_latency_s,
        )
