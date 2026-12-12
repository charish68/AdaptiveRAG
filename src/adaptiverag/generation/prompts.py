"""Prompt templates for question-only DirectLLM and evidence-grounded RAG."""

from __future__ import annotations

from collections.abc import Sequence

from adaptiverag.retrieval.faiss_store import RetrievedChunk

DIRECT_SYSTEM_PROMPT = (
    "You are a concise, factual question-answering assistant. "
    "Answer the question directly. If you are not sure of the answer, state that you do not know "
    "rather than guessing."
)

RAG_SYSTEM_PROMPT = (
    "You are a factual question-answering assistant. "
    "Answer the question using ONLY the provided evidence passages. "
    "Do NOT invent facts, extrapolate, or rely on outside knowledge. "
    "If the provided evidence does not contain enough information to answer the question, "
    "state clearly: 'Insufficient evidence in the provided passages.'"
)


def build_direct_prompt(question: str) -> tuple[str, str]:
    """Return ``(system_prompt, user_prompt)`` for question-only generation."""
    cleaned = question.strip()
    if not cleaned:
        raise ValueError("Question must be a non-empty string.")
    user_prompt = f"Question: {cleaned}\nAnswer:"
    return DIRECT_SYSTEM_PROMPT, user_prompt


def format_evidence_context(
    retrieved: Sequence[RetrievedChunk],
    max_context_chars: int = 4000,
) -> str:
    """Format retrieved chunks into numbered evidence passages bounded by character budget."""
    if max_context_chars <= 0:
        raise ValueError("max_context_chars must be positive.")
    if not retrieved:
        return "[No evidence passages retrieved.]"

    blocks: list[str] = []
    used_chars = 0
    for item in retrieved:
        block = (
            f"[{item.rank}] (source={item.chunk.source}, "
            f"chunk_id={item.chunk.chunk_id}, score={item.score:.4f})\n"
            f"{item.chunk.text.strip()}"
        )
        separator_len = 2 if blocks else 0
        if used_chars + separator_len + len(block) > max_context_chars:
            remaining = max_context_chars - used_chars - separator_len
            if not blocks and remaining > 32:
                blocks.append(block[:remaining].rstrip() + "...")
            break
        blocks.append(block)
        used_chars += separator_len + len(block)

    return "\n\n".join(blocks)


def build_rag_prompt(
    question: str,
    retrieved: Sequence[RetrievedChunk],
    max_context_chars: int = 4000,
) -> tuple[str, str]:
    """Return ``(system_prompt, user_prompt)`` grounded in retrieved passages."""
    cleaned = question.strip()
    if not cleaned:
        raise ValueError("Question must be a non-empty string.")
    context_block = format_evidence_context(retrieved, max_context_chars=max_context_chars)
    user_prompt = (
        f"Question: {cleaned}\n\n"
        f"Evidence Passages:\n{context_block}\n\n"
        "Answer using only the evidence passages above:"
    )
    return RAG_SYSTEM_PROMPT, user_prompt
