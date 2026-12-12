"""AdaptiveRAG controller with bounded retrieval expansion and abstention."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
import time
from typing import TYPE_CHECKING, Any

from adaptiverag.common.seed import set_global_seed
from adaptiverag.common.types import Decision
from adaptiverag.confidence.evaluator import EvidenceEvaluator
from adaptiverag.confidence.relevance import RelevanceAssessment
from adaptiverag.confidence.support import SupportAssessment
from adaptiverag.generation.llm import LocalLLM
from adaptiverag.generation.prompts import build_rag_prompt
from adaptiverag.retrieval.faiss_store import RetrievedChunk, extract_provenance
from adaptiverag.retrieval.retriever import DenseRetriever

if TYPE_CHECKING:
    from adaptiverag.common.config import AppConfig

logger = logging.getLogger(__name__)

ABSTAIN_MESSAGE = "Abstained: insufficient or contradictory evidence in retrieved passages."


@dataclass(frozen=True)
class AdaptiveRoundTrace:
    """Telemetry recorded for one retrieval/evaluation round."""

    round_index: int
    k_requested: int
    retrieved_count: int
    decision: Decision
    stage: str
    reason: str
    relevance_score: float
    support_score: float | None = None


@dataclass(frozen=True)
class AdaptiveResult:
    """Structured result emitted by ``AdaptiveRAG.answer``."""

    question: str
    decision: Decision
    abstained: bool
    answer: str
    raw_candidate_answer: str | None
    decision_reason: str
    decision_history: tuple[Decision, ...]
    round_traces: tuple[AdaptiveRoundTrace, ...]
    retrieval_rounds_used: int
    relevance: RelevanceAssessment | None = None
    support: SupportAssessment | None = None
    retrieved_chunks: tuple[RetrievedChunk, ...] = ()
    sources: tuple[str, ...] = ()
    source_metadata: tuple[dict[str, str], ...] = ()
    model_name: str = ""
    model_config: dict[str, Any] = field(default_factory=dict)
    generation_params: dict[str, Any] = field(default_factory=dict)
    input_tokens: int = 0
    output_tokens: int = 0
    retrieval_latency_s: float = 0.0
    generation_latency_s: float = 0.0
    evaluation_latency_s: float = 0.0
    total_latency_s: float = 0.0


def _deduplicate_retrieved(retrieved: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Preserve highest-ranked unique chunks by ``chunk_id``."""
    deduped: list[RetrievedChunk] = []
    seen_ids: set[str] = set()
    for item in retrieved:
        if item.chunk.chunk_id in seen_ids:
            continue
        seen_ids.add(item.chunk.chunk_id)
        deduped.append(
            RetrievedChunk(chunk=item.chunk, score=item.score, rank=len(deduped) + 1)
        )
    return deduped


class AdaptiveRAG:
    """Confidence-aware RAG controller choosing ANSWER, RETRIEVE_MORE, or ABSTAIN."""

    def __init__(
        self,
        retriever: DenseRetriever,
        llm: LocalLLM,
        evaluator: EvidenceEvaluator | None = None,
        initial_k: int | None = None,
        retrieve_more_k: int | None = None,
        max_retrieve_rounds: int = 1,
        max_context_chars: int = 4000,
        unload_encoder_before_generation: bool = False,
        seed: int | None = 42,
    ) -> None:
        if max_retrieve_rounds < 0:
            raise ValueError("max_retrieve_rounds must be non-negative.")
        if max_context_chars <= 0:
            raise ValueError("max_context_chars must be positive.")

        resolved_initial = retriever.default_top_k if initial_k is None else initial_k
        resolved_more = retriever.retrieve_more_k if retrieve_more_k is None else retrieve_more_k
        if resolved_initial <= 0 or resolved_more < resolved_initial:
            raise ValueError("retrieve_more_k must be >= a positive initial_k.")

        self.retriever = retriever
        self.llm = llm
        self.evaluator = evaluator or EvidenceEvaluator()
        self.initial_k = resolved_initial
        self.retrieve_more_k = resolved_more
        self.max_retrieve_rounds = max_retrieve_rounds
        self.max_context_chars = max_context_chars
        self.unload_encoder_before_generation = unload_encoder_before_generation
        self.seed = seed

    @classmethod
    def from_config(
        cls,
        config: AppConfig,
        retriever: DenseRetriever,
        llm: LocalLLM | None = None,
        evaluator: EvidenceEvaluator | None = None,
        max_context_chars: int = 4000,
        unload_encoder_before_generation: bool = False,
    ) -> AdaptiveRAG:
        """Construct ``AdaptiveRAG`` from ``AppConfig``."""
        active_llm = llm or LocalLLM.from_config(config)
        active_eval = evaluator or EvidenceEvaluator.from_config(config)
        return cls(
            retriever=retriever,
            llm=active_llm,
            evaluator=active_eval,
            initial_k=config.retrieval.top_k,
            retrieve_more_k=config.retrieval.retrieve_more_k,
            max_retrieve_rounds=config.adaptive.max_retrieve_rounds,
            max_context_chars=max_context_chars,
            unload_encoder_before_generation=unload_encoder_before_generation,
            seed=config.seed,
        )

    def _k_for_round(self, round_index: int) -> int:
        if round_index == 0:
            return self.initial_k
        # Scale smoothly up to retrieve_more_k if max_retrieve_rounds > 1.
        if self.max_retrieve_rounds <= 1:
            return self.retrieve_more_k
        delta = self.retrieve_more_k - self.initial_k
        step = max(1, (delta + self.max_retrieve_rounds - 1) // self.max_retrieve_rounds)
        return min(self.retrieve_more_k, self.initial_k + round_index * step)

    def _can_expand_retrieval(self, round_index: int, current_count: int) -> bool:
        if round_index >= self.max_retrieve_rounds:
            return False
        next_k = self._k_for_round(round_index + 1)
        corpus_size = len(self.retriever.index)
        effective_next = min(next_k, corpus_size)
        return effective_next > current_count

    def answer(self, question: str) -> AdaptiveResult:
        """Run bounded adaptive retrieval, evidence evaluation, and controlled generation."""
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question must be a non-empty string.")
        if self.seed is not None:
            set_global_seed(self.seed)

        total_t0 = time.perf_counter()
        retrieval_latency_s = 0.0
        generation_latency_s = 0.0
        evaluation_latency_s = 0.0
        total_input_tokens = 0
        total_output_tokens = 0

        decision_history: list[Decision] = []
        round_traces: list[AdaptiveRoundTrace] = []
        last_retrieved: list[RetrievedChunk] = []
        last_relevance: RelevanceAssessment | None = None
        last_support: SupportAssessment | None = None
        last_candidate: str | None = None
        last_model_name = self.llm.active_model_name
        last_model_config = self.llm.model_config_dict()
        last_gen_params = self.llm.generation_params_dict()

        final_decision = Decision.ABSTAIN
        final_reason = "Abstained after exhausting retrieval budget."
        rounds_used = 0

        for round_index in range(self.max_retrieve_rounds + 1):
            rounds_used = round_index + 1
            k_requested = self._k_for_round(round_index)

            ret_t0 = time.perf_counter()
            if round_index == 0:
                raw_hits = self.retriever.retrieve(question, top_k=k_requested)
            else:
                raw_hits = self.retriever.retrieve_more(question, extra_k=k_requested)
            retrieval_latency_s += time.perf_counter() - ret_t0
            retrieved = _deduplicate_retrieved(raw_hits)
            last_retrieved = retrieved

            can_expand = self._can_expand_retrieval(round_index, len(retrieved))

            eval_t0 = time.perf_counter()
            pre_gate = self.evaluator.decide_pre_generation(
                question=question,
                retrieved=retrieved,
                can_retrieve_more=can_expand,
            )
            evaluation_latency_s += time.perf_counter() - eval_t0
            last_relevance = pre_gate.relevance

            if pre_gate.decision == Decision.RETRIEVE_MORE:
                decision_history.append(Decision.RETRIEVE_MORE)
                round_traces.append(
                    AdaptiveRoundTrace(
                        round_index=round_index,
                        k_requested=k_requested,
                        retrieved_count=len(retrieved),
                        decision=Decision.RETRIEVE_MORE,
                        stage="pre_generation",
                        reason=pre_gate.reason,
                        relevance_score=pre_gate.relevance.score,
                    )
                )
                continue

            if pre_gate.decision == Decision.ABSTAIN:
                final_decision = Decision.ABSTAIN
                final_reason = pre_gate.reason
                decision_history.append(Decision.ABSTAIN)
                round_traces.append(
                    AdaptiveRoundTrace(
                        round_index=round_index,
                        k_requested=k_requested,
                        retrieved_count=len(retrieved),
                        decision=Decision.ABSTAIN,
                        stage="pre_generation",
                        reason=pre_gate.reason,
                        relevance_score=pre_gate.relevance.score,
                    )
                )
                break

            # Pre-generation gate passed -> generate candidate answer.
            if self.unload_encoder_before_generation:
                self.retriever.encoder.unload()

            system_prompt, user_prompt = build_rag_prompt(
                question=question,
                retrieved=retrieved,
                max_context_chars=self.max_context_chars,
            )
            gen_out = self.llm.generate(user_prompt=user_prompt, system_prompt=system_prompt)
            generation_latency_s += gen_out.latency_s
            total_input_tokens += gen_out.input_tokens
            total_output_tokens += gen_out.output_tokens
            last_candidate = gen_out.text
            last_model_name = gen_out.model_name
            last_model_config = dict(gen_out.model_config)
            last_gen_params = dict(gen_out.generation_params)

            eval_t1 = time.perf_counter()
            post_gate = self.evaluator.decide_post_generation(
                question=question,
                answer=gen_out.text,
                retrieved=retrieved,
                relevance=pre_gate.relevance,
                can_retrieve_more=can_expand,
            )
            evaluation_latency_s += time.perf_counter() - eval_t1
            last_support = post_gate.support

            decision_history.append(post_gate.decision)
            round_traces.append(
                AdaptiveRoundTrace(
                    round_index=round_index,
                    k_requested=k_requested,
                    retrieved_count=len(retrieved),
                    decision=post_gate.decision,
                    stage="post_generation",
                    reason=post_gate.reason,
                    relevance_score=pre_gate.relevance.score,
                    support_score=post_gate.support.score if post_gate.support else None,
                )
            )

            if post_gate.decision == Decision.RETRIEVE_MORE:
                continue

            final_decision = post_gate.decision
            final_reason = post_gate.reason
            break

        total_latency_s = time.perf_counter() - total_t0
        abstained = final_decision != Decision.ANSWER
        emitted_answer = last_candidate if (not abstained and last_candidate is not None) else ABSTAIN_MESSAGE
        sources, source_metadata = extract_provenance(last_retrieved)

        logger.info(
            "adaptive_rag decision=%s abstained=%s rounds=%d retrieved=%d "
            "relevance=%.3f support=%s retrieval_s=%.3f generation_s=%.3f eval_s=%.3f total_s=%.3f "
            "history=%s model_config=%s",
            final_decision.value,
            abstained,
            rounds_used,
            len(last_retrieved),
            last_relevance.score if last_relevance else 0.0,
            f"{last_support.score:.3f}" if last_support else "none",
            retrieval_latency_s,
            generation_latency_s,
            evaluation_latency_s,
            total_latency_s,
            [d.value for d in decision_history],
            json.dumps(last_model_config, sort_keys=True),
        )

        return AdaptiveResult(
            question=question.strip(),
            decision=final_decision,
            abstained=abstained,
            answer=emitted_answer,
            raw_candidate_answer=last_candidate,
            decision_reason=final_reason,
            decision_history=tuple(decision_history),
            round_traces=tuple(round_traces),
            retrieval_rounds_used=rounds_used,
            relevance=last_relevance,
            support=last_support,
            retrieved_chunks=tuple(last_retrieved),
            sources=sources,
            source_metadata=source_metadata,
            model_name=last_model_name,
            model_config=last_model_config,
            generation_params=last_gen_params,
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
            retrieval_latency_s=retrieval_latency_s,
            generation_latency_s=generation_latency_s,
            evaluation_latency_s=evaluation_latency_s,
            total_latency_s=total_latency_s,
        )
