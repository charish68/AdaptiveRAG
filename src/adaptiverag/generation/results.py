"""Structured generation outputs and errors for DirectLLM and RAG baselines."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from adaptiverag.retrieval.faiss_store import RetrievedChunk


class GenerationError(RuntimeError):
    """Raised when local model loading or text generation fails or times out."""


@dataclass(frozen=True)
class LLMGenerationOutput:
    """Raw output and token/timing telemetry from ``LocalLLM.generate``."""

    text: str
    model_name: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    truncated: bool = False
    model_config: dict[str, Any] = field(default_factory=dict)
    generation_params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GenerationResult:
    """Structured answer, provenance, and latency record for an inference arm."""

    question: str
    answer: str
    mode: str
    model_name: str
    model_config: dict[str, Any]
    generation_params: dict[str, Any]
    retrieved_chunks: tuple[RetrievedChunk, ...] = ()
    sources: tuple[str, ...] = ()
    source_metadata: tuple[dict[str, str], ...] = ()
    input_tokens: int = 0
    output_tokens: int = 0
    retrieval_latency_s: float = 0.0
    generation_latency_s: float = 0.0
    total_latency_s: float = 0.0
