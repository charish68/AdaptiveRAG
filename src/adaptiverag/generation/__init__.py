"""Local answer generation for the DirectLLM and Conventional Baseline RAG arms."""

from adaptiverag.generation.baseline_rag import BaselineRAG
from adaptiverag.generation.direct import DirectLLM
from adaptiverag.generation.llm import LoadedLLMArtifacts, LocalLLM
from adaptiverag.generation.prompts import (
    DIRECT_SYSTEM_PROMPT,
    RAG_SYSTEM_PROMPT,
    build_direct_prompt,
    build_rag_prompt,
    format_evidence_context,
)
from adaptiverag.generation.results import (
    GenerationError,
    GenerationResult,
    LLMGenerationOutput,
)

__all__ = [
    "BaselineRAG",
    "DIRECT_SYSTEM_PROMPT",
    "DirectLLM",
    "GenerationError",
    "GenerationResult",
    "LLMGenerationOutput",
    "LoadedLLMArtifacts",
    "LocalLLM",
    "RAG_SYSTEM_PROMPT",
    "build_direct_prompt",
    "build_rag_prompt",
    "format_evidence_context",
]
