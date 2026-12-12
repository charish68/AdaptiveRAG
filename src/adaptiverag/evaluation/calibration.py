"""Validation-only trace caching, offline policy replay, and threshold calibration.

Limitations of offline policy replay:
1. Replay relies on deterministic (temperature=0.0) candidate generations cached
   independently for round 0 (top_k) and round 1 (retrieve_more_k). Stochastic
   decoding or threshold-dependent prompt changes cannot be replayed without
   re-running the generator.
2. Pre-computing round 0 and round 1 unconditionally exercises retrieval and
   generation on both rounds during trace capture, whereas live AdaptiveRAG skips
   round 1 (and skips generation on pre-gate abstention). Simulated latency and
   LLM-call counts therefore reflect policy routing over cached timings rather
   than separate cold/warm wall-clock runs.
3. Calibration must only ever receive the validation split; test examples must
   remain isolated until thresholds are frozen.
"""

from __future__ import annotations

from collections.abc import Sequence
import csv
from dataclasses import asdict, dataclass
import json
import logging
from pathlib import Path
import time
from typing import Any

from adaptiverag.adaptive.controller import ABSTAIN_MESSAGE
from adaptiverag.common.memory import get_process_memory_mb
from adaptiverag.common.seed import set_global_seed
from adaptiverag.common.types import Decision
from adaptiverag.confidence.evaluator import EvidenceEvaluator, EvidenceGateConfig
from adaptiverag.evaluation.dataset import SquadExample
from adaptiverag.evaluation.metrics import (
    AggregateMetrics,
    aggregate_records,
    compute_exact_match,
    compute_token_f1,
    precision_at_k,
    recall_at_k,
)
from adaptiverag.evaluation.nli_judge import HeuristicNLIJudge
from adaptiverag.evaluation.runner import EvidenceJudge
from adaptiverag.generation.llm import LocalLLM
from adaptiverag.generation.prompts import build_rag_prompt
from adaptiverag.retrieval.faiss_store import RetrievedChunk
from adaptiverag.retrieval.retriever import DenseRetriever

logger = logging.getLogger(__name__)

REPLAY_LIMITATIONS: tuple[str, ...] = (
    "Offline policy replay uses deterministic (temperature=0.0) candidate answers pre-cached at round 0 and round 1.",
    "Simulated latency and LLM-call counts sum cached per-round timings along the replayed decision path rather than re-measuring wall-clock execution.",
    "Live end-to-end validation and held-out test runs still execute full AdaptiveRAG with frozen thresholds to confirm real runtime and memory.",
)

DEFAULT_REL_ANSWER_GRID: tuple[float, ...] = (0.35, 0.45, 0.55, 0.65)
DEFAULT_REL_ABSTAIN_GRID: tuple[float, ...] = (0.15, 0.25, 0.35)
DEFAULT_SUP_ANSWER_GRID: tuple[float, ...] = (0.35, 0.50, 0.65, 0.80)


@dataclass(frozen=True)
class RoundTraceData:
    """Threshold-independent retrieval, candidate generation, and judge signals."""

    round_index: int
    k_requested: int
    retrieved_chunk_ids: tuple[str, ...]
    retrieved_sources: tuple[str, ...]
    retrieval_latency_s: float
    relevance_score: float
    top1_similarity: float
    mean_similarity: float
    score_margin: float
    question_term_coverage: float
    candidate_answer: str
    generation_latency_s: float
    input_tokens: int
    output_tokens: int
    support_score: float
    novel_answer_support: float
    answer_term_coverage: float
    numeric_consistency: float
    contradiction_score: float
    contradiction_detected: bool
    answer_claims_insufficient: bool
    nli_entailment: float
    nli_contradiction: float
    nli_neutral: float
    nli_supported: bool
    judge_type: str
    judge_latency_s: float


@dataclass(frozen=True)
class ValidationExampleTrace:
    """Cached round-0 and round-1 traces for one validation example."""

    question_id: str
    title: str
    question: str
    is_impossible: bool
    gold_answers: tuple[str, ...]
    gold_context_id: str
    round0: RoundTraceData
    round1: RoundTraceData | None = None


@dataclass(frozen=True)
class CalibrationCandidate:
    """One grid point evaluated during validation threshold search."""

    relevance_abstain_threshold: float
    relevance_answer_threshold: float
    support_answer_threshold: float
    objective_score: float
    constraint_satisfied: bool
    coverage: float
    answerable_coverage: float
    false_abstention_rate: float
    unanswerable_abstention_rate: float
    unanswerable_handling_rate: float
    answerable_f1: float
    selective_f1: float
    unsupported_rate_overall: float
    unsupported_rate_among_answered: float
    ok_examples: int
    answerable_count: int
    unanswerable_count: int
    answered_count: int
    judged_answered_count: int
    judged_applicable_count: int
    mean_total_latency_s: float
    mean_llm_calls: float


@dataclass(frozen=True)
class CalibrationResult:
    """Selected frozen thresholds, full grid results, and calibration metadata."""

    selected: CalibrationCandidate
    best_unconstrained: CalibrationCandidate
    best_constrained: CalibrationCandidate | None
    calibration_status: str
    constraint_satisfied: bool
    max_grid_coverage: float
    selected_rejection_breakdown: dict[str, int]
    grid: tuple[CalibrationCandidate, ...]
    min_coverage: float
    objective_formula: str
    tie_breaker: str
    validation_count: int
    replay_limitations: tuple[str, ...]


def _dedup_hits(hits: list[RetrievedChunk]) -> list[RetrievedChunk]:
    deduped: list[RetrievedChunk] = []
    seen: set[str] = set()
    for item in hits:
        if item.chunk.chunk_id in seen:
            continue
        seen.add(item.chunk.chunk_id)
        deduped.append(RetrievedChunk(chunk=item.chunk, score=item.score, rank=len(deduped) + 1))
    return deduped


def _trace_to_dict(trace: ValidationExampleTrace) -> dict[str, Any]:
    payload = asdict(trace)
    return payload


def _round_from_dict(raw: dict[str, Any]) -> RoundTraceData:
    return RoundTraceData(
        **{
            **raw,
            "retrieved_chunk_ids": tuple(raw["retrieved_chunk_ids"]),
            "retrieved_sources": tuple(raw["retrieved_sources"]),
        }
    )


def _trace_from_dict(raw: dict[str, Any]) -> ValidationExampleTrace:
    return ValidationExampleTrace(
        question_id=str(raw["question_id"]),
        title=str(raw["title"]),
        question=str(raw["question"]),
        is_impossible=bool(raw["is_impossible"]),
        gold_answers=tuple(raw["gold_answers"]),
        gold_context_id=str(raw["gold_context_id"]),
        round0=_round_from_dict(raw["round0"]),
        round1=_round_from_dict(raw["round1"]) if raw.get("round1") else None,
    )


def load_validation_traces(trace_path: Path) -> list[ValidationExampleTrace]:
    """Load cached validation traces from a JSONL file."""
    resolved = trace_path.resolve()
    if not resolved.is_file():
        return []
    traces: list[ValidationExampleTrace] = []
    for line in resolved.read_text(encoding="utf-8").splitlines():
        if line.strip():
            traces.append(_trace_from_dict(json.loads(line)))
    return traces


def collect_validation_traces(
    *,
    validation_examples: Sequence[SquadExample],
    retriever: DenseRetriever,
    llm: LocalLLM,
    judge: EvidenceJudge | None = None,
    trace_path: Path | None = None,
    initial_k: int = 5,
    retrieve_more_k: int = 10,
    max_context_chars: int = 2500,
    seed: int = 42,
    overwrite: bool = False,
) -> list[ValidationExampleTrace]:
    """Capture threshold-independent round-0 and round-1 validation traces.

    Resumable via ``trace_path``: completed ``question_id`` entries are preserved
    when ``overwrite=False``. Encoder + LLM are unloaded before ``judge`` loads.
    """
    set_global_seed(seed)
    active_judge = judge or HeuristicNLIJudge()
    evaluator = EvidenceEvaluator()

    existing_by_id: dict[str, ValidationExampleTrace] = {}
    if trace_path is not None and trace_path.is_file() and not overwrite:
        for item in load_validation_traces(trace_path):
            existing_by_id[item.question_id] = item
    elif trace_path is not None and overwrite and trace_path.is_file():
        trace_path.unlink()

    pending = [ex for ex in validation_examples if ex.question_id not in existing_by_id]
    if not pending:
        return [existing_by_id[ex.question_id] for ex in validation_examples]

    # Phase A: retrieval and candidate generation (round 0 and round 1) without judge in RAM.
    pending_raw: list[tuple[SquadExample, dict[str, Any], list[str], dict[str, Any] | None, list[str] | None]] = []
    for ex in pending:
        # Round 0
        t_r0 = time.perf_counter()
        hits0 = _dedup_hits(retriever.retrieve(ex.question, top_k=initial_k))
        ret0_s = time.perf_counter() - t_r0
        rel0 = evaluator.evaluate_relevance(ex.question, hits0)
        sys0, usr0 = build_rag_prompt(ex.question, hits0, max_context_chars=max_context_chars)
        gen0 = llm.generate(user_prompt=usr0, system_prompt=sys0)
        sup0 = evaluator.evaluate_support(ex.question, gen0.text, hits0)
        r0_data = {
            "round_index": 0,
            "k_requested": initial_k,
            "retrieved_chunk_ids": tuple(h.chunk.chunk_id for h in hits0),
            "retrieved_sources": tuple(dict.fromkeys(h.chunk.source for h in hits0)),
            "retrieval_latency_s": ret0_s,
            "relevance_score": rel0.score,
            "top1_similarity": rel0.top1_similarity,
            "mean_similarity": rel0.mean_similarity,
            "score_margin": rel0.score_margin,
            "question_term_coverage": rel0.question_term_coverage,
            "candidate_answer": gen0.text,
            "generation_latency_s": gen0.latency_s,
            "input_tokens": gen0.input_tokens,
            "output_tokens": gen0.output_tokens,
            "support_score": sup0.score,
            "novel_answer_support": sup0.novel_answer_support,
            "answer_term_coverage": sup0.answer_term_coverage,
            "numeric_consistency": sup0.numeric_consistency,
            "contradiction_score": sup0.contradiction_score,
            "contradiction_detected": sup0.contradiction_detected,
            "answer_claims_insufficient": sup0.answer_claims_insufficient,
        }
        texts0 = [h.chunk.text for h in hits0]

        # Round 1 (only distinct if retrieve_more_k expands beyond round 0 count)
        r1_data: dict[str, Any] | None = None
        texts1: list[str] | None = None
        if retrieve_more_k > len(hits0) and len(retriever.index) > len(hits0):
            t_r1 = time.perf_counter()
            hits1 = _dedup_hits(retriever.retrieve_more(ex.question, extra_k=retrieve_more_k))
            ret1_s = time.perf_counter() - t_r1
            rel1 = evaluator.evaluate_relevance(ex.question, hits1)
            sys1, usr1 = build_rag_prompt(ex.question, hits1, max_context_chars=max_context_chars)
            gen1 = llm.generate(user_prompt=usr1, system_prompt=sys1)
            sup1 = evaluator.evaluate_support(ex.question, gen1.text, hits1)
            r1_data = {
                "round_index": 1,
                "k_requested": retrieve_more_k,
                "retrieved_chunk_ids": tuple(h.chunk.chunk_id for h in hits1),
                "retrieved_sources": tuple(dict.fromkeys(h.chunk.source for h in hits1)),
                "retrieval_latency_s": ret1_s,
                "relevance_score": rel1.score,
                "top1_similarity": rel1.top1_similarity,
                "mean_similarity": rel1.mean_similarity,
                "score_margin": rel1.score_margin,
                "question_term_coverage": rel1.question_term_coverage,
                "candidate_answer": gen1.text,
                "generation_latency_s": gen1.latency_s,
                "input_tokens": gen1.input_tokens,
                "output_tokens": gen1.output_tokens,
                "support_score": sup1.score,
                "novel_answer_support": sup1.novel_answer_support,
                "answer_term_coverage": sup1.answer_term_coverage,
                "numeric_consistency": sup1.numeric_consistency,
                "contradiction_score": sup1.contradiction_score,
                "contradiction_detected": sup1.contradiction_detected,
                "answer_claims_insufficient": sup1.answer_claims_insufficient,
            }
            texts1 = [h.chunk.text for h in hits1]

        pending_raw.append((ex, r0_data, texts0, r1_data, texts1))

    # Unload retriever + LLM before loading external NLI judge.
    llm.unload()
    retriever.encoder.unload()

    # Phase B: judge cached round-0 and round-1 candidates sequentially.
    try:
        if trace_path is not None:
            trace_path.parent.mkdir(parents=True, exist_ok=True)
        for ex, r0_data, texts0, r1_data, texts1 in pending_raw:
            t_j0 = time.perf_counter()
            j0 = active_judge.judge_against_evidence(ex.question, r0_data["candidate_answer"], texts0)
            r0_round = RoundTraceData(
                **r0_data,
                nli_entailment=j0.entailment,
                nli_contradiction=j0.contradiction,
                nli_neutral=j0.neutral,
                nli_supported=j0.supported,
                judge_type=j0.judge_type,
                judge_latency_s=time.perf_counter() - t_j0,
            )

            r1_round: RoundTraceData | None = None
            if r1_data is not None and texts1 is not None:
                t_j1 = time.perf_counter()
                j1 = active_judge.judge_against_evidence(ex.question, r1_data["candidate_answer"], texts1)
                r1_round = RoundTraceData(
                    **r1_data,
                    nli_entailment=j1.entailment,
                    nli_contradiction=j1.contradiction,
                    nli_neutral=j1.neutral,
                    nli_supported=j1.supported,
                    judge_type=j1.judge_type,
                    judge_latency_s=time.perf_counter() - t_j1,
                )

            trace_obj = ValidationExampleTrace(
                question_id=ex.question_id,
                title=ex.title,
                question=ex.question,
                is_impossible=ex.is_impossible,
                gold_answers=ex.answers,
                gold_context_id=ex.context_id,
                round0=r0_round,
                round1=r1_round,
            )
            existing_by_id[ex.question_id] = trace_obj
            if trace_path is not None:
                with trace_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(_trace_to_dict(trace_obj), ensure_ascii=False) + "\n")
    finally:
        active_judge.unload()

    return [existing_by_id[ex.question_id] for ex in validation_examples]


def _can_expand(trace: ValidationExampleTrace, max_retrieve_rounds: int) -> bool:
    if max_retrieve_rounds < 1 or trace.round1 is None:
        return False
    return len(trace.round1.retrieved_chunk_ids) > len(trace.round0.retrieved_chunk_ids)


def replay_policy_on_traces(
    traces: Sequence[ValidationExampleTrace],
    gate_config: EvidenceGateConfig,
    *,
    experiment_id: str = "replay_adaptiverag",
    split: str = "validation",
    max_retrieve_rounds: int = 1,
    k_values: Sequence[int] = (1, 3, 5),
) -> tuple[list[dict[str, Any]], AggregateMetrics]:
    """Deterministically replay a threshold/ablation policy on cached validation traces."""
    records: list[dict[str, Any]] = []
    _, peak_rss = get_process_memory_mb()

    for tr in traces:
        r0 = tr.round0
        r1 = tr.round1
        can_expand = _can_expand(tr, max_retrieve_rounds)

        history: list[str] = []
        chosen_round: RoundTraceData = r0
        retrieval_attempts = 1
        llm_calls = 0
        retrieval_s = r0.retrieval_latency_s
        generation_s = 0.0
        abstained = True

        # Round 0 pre-generation gate
        abstention_reason: str | None = None
        r0_pre_pass = True
        if gate_config.use_relevance_signal:
            if not r0.retrieved_chunk_ids:
                r0_pre_pass = not gate_config.allow_abstention
                if not r0_pre_pass:
                    abstention_reason = "threshold_relevance_rejection"
            elif r0.relevance_score < gate_config.relevance_abstain_threshold:
                r0_pre_pass = False
                if not gate_config.allow_abstention and can_expand:
                    history.append(Decision.RETRIEVE_MORE.value)
                    chosen_round = r1  # type: ignore[assignment]
                elif not gate_config.allow_abstention:
                    r0_pre_pass = True
                else:
                    abstention_reason = "threshold_relevance_rejection"
            elif r0.relevance_score < gate_config.relevance_answer_threshold:
                if can_expand:
                    history.append(Decision.RETRIEVE_MORE.value)
                    chosen_round = r1  # type: ignore[assignment]
                    r0_pre_pass = False
                elif not gate_config.allow_abstention:
                    r0_pre_pass = True
                else:
                    r0_pre_pass = False
                    abstention_reason = "threshold_relevance_rejection"

        if not r0_pre_pass and not history:
            history.append(Decision.ABSTAIN.value)
            abstained = True
        elif r0_pre_pass:
            llm_calls += 1
            generation_s += r0.generation_latency_s
            contra0 = gate_config.use_contradiction_check and r0.contradiction_detected
            if contra0:
                if not gate_config.allow_abstention and can_expand:
                    history.append(Decision.RETRIEVE_MORE.value)
                    chosen_round = r1  # type: ignore[assignment]
                elif not gate_config.allow_abstention:
                    history.append(Decision.ANSWER.value)
                    abstained = False
                else:
                    history.append(Decision.ABSTAIN.value)
                    abstained = True
                    abstention_reason = "heuristic_contradiction_rejection"
            elif r0.answer_claims_insufficient:
                if can_expand:
                    history.append(Decision.RETRIEVE_MORE.value)
                    chosen_round = r1  # type: ignore[assignment]
                elif not gate_config.allow_abstention:
                    history.append(Decision.ANSWER.value)
                    abstained = False
                else:
                    history.append(Decision.ABSTAIN.value)
                    abstained = True
                    abstention_reason = "self_abstention"
            elif (not gate_config.use_support_signal) or (
                r0.support_score >= gate_config.support_answer_threshold
            ):
                history.append(Decision.ANSWER.value)
                abstained = False
            elif can_expand:
                history.append(Decision.RETRIEVE_MORE.value)
                chosen_round = r1  # type: ignore[assignment]
            elif not gate_config.allow_abstention:
                history.append(Decision.ANSWER.value)
                abstained = False
            else:
                history.append(Decision.ABSTAIN.value)
                abstained = True
                abstention_reason = "threshold_support_rejection"

        # Round 1 (only when round 0 emitted RETRIEVE_MORE)
        if history == [Decision.RETRIEVE_MORE.value] and r1 is not None:
            retrieval_attempts = 2
            retrieval_s += r1.retrieval_latency_s
            chosen_round = r1

            r1_pre_pass = True
            if gate_config.use_relevance_signal:
                if r1.relevance_score < gate_config.relevance_answer_threshold:
                    r1_pre_pass = not gate_config.allow_abstention

            if not r1_pre_pass:
                history.append(Decision.ABSTAIN.value)
                abstained = True
                abstention_reason = "threshold_relevance_rejection"
            else:
                llm_calls += 1
                generation_s += r1.generation_latency_s
                contra1 = gate_config.use_contradiction_check and r1.contradiction_detected
                if contra1:
                    if not gate_config.allow_abstention:
                        history.append(Decision.ANSWER.value)
                        abstained = False
                    else:
                        history.append(Decision.ABSTAIN.value)
                        abstained = True
                        abstention_reason = "heuristic_contradiction_rejection"
                elif r1.answer_claims_insufficient:
                    if not gate_config.allow_abstention:
                        history.append(Decision.ANSWER.value)
                        abstained = False
                    else:
                        history.append(Decision.ABSTAIN.value)
                        abstained = True
                        abstention_reason = "self_abstention"
                elif (not gate_config.use_support_signal) or (
                    r1.support_score >= gate_config.support_answer_threshold
                ):
                    history.append(Decision.ANSWER.value)
                    abstained = False
                elif not gate_config.allow_abstention:
                    history.append(Decision.ANSWER.value)
                    abstained = False
                else:
                    history.append(Decision.ABSTAIN.value)
                    abstained = True
                    abstention_reason = "threshold_support_rejection"

        emitted_answer = ABSTAIN_MESSAGE if abstained else chosen_round.candidate_answer
        decision_str = Decision.ABSTAIN.value if abstained else Decision.ANSWER.value

        gold_ids = {tr.gold_context_id} if not tr.is_impossible else set()
        recall_map: dict[str, float] = {}
        precision_map: dict[str, float] = {}
        if not tr.is_impossible:
            for k in k_values:
                recall_map[str(k)] = recall_at_k(chosen_round.retrieved_chunk_ids, gold_ids, k)
                precision_map[str(k)] = precision_at_k(chosen_round.retrieved_chunk_ids, gold_ids, k)

        em = compute_exact_match(
            emitted_answer,
            tr.gold_answers,
            is_impossible=tr.is_impossible,
            abstained=abstained,
        )
        f1 = compute_token_f1(
            emitted_answer,
            tr.gold_answers,
            is_impossible=tr.is_impossible,
            abstained=abstained,
        )
        unsupported = None if abstained else ((not chosen_round.nli_supported) or tr.is_impossible)

        records.append(
            {
                "experiment_id": experiment_id,
                "split": split,
                "question_id": tr.question_id,
                "title": tr.title,
                "question": tr.question,
                "is_impossible": tr.is_impossible,
                "gold_answers": list(tr.gold_answers),
                "gold_context_id": tr.gold_context_id,
                "retrieval_applicable": True,
                "evidence_source": "retrieved_evidence",
                "status": "ok",
                "error_message": None,
                "answer": emitted_answer,
                "abstained": abstained,
                "abstention_reason": abstention_reason if abstained else None,
                "decision": decision_str,
                "decision_history": history,
                "retrieval_attempts": retrieval_attempts,
                "llm_calls": llm_calls,
                "retrieved_chunk_ids": list(chosen_round.retrieved_chunk_ids),
                "retrieved_sources": list(chosen_round.retrieved_sources),
                "input_tokens": chosen_round.input_tokens if llm_calls > 0 else 0,
                "output_tokens": chosen_round.output_tokens if llm_calls > 0 else 0,
                "retrieval_latency_s": retrieval_s,
                "generation_latency_s": generation_s,
                "evaluation_latency_s": 0.0,
                "total_latency_s": retrieval_s + generation_s,
                "exact_match": em,
                "token_f1": f1,
                "recall_at_k": recall_map,
                "precision_at_k": precision_map,
                "nli_entailment": None if abstained else chosen_round.nli_entailment,
                "nli_contradiction": None if abstained else chosen_round.nli_contradiction,
                "nli_neutral": None if abstained else chosen_round.nli_neutral,
                "unsupported": unsupported,
                "judge_type": None if abstained else chosen_round.judge_type,
                "judge_latency_s": 0.0 if abstained else chosen_round.judge_latency_s,
                "oracle_evidence_source": None,
                "oracle_nli_entailment": None,
                "oracle_nli_contradiction": None,
                "oracle_nli_neutral": None,
                "oracle_unsupported": None,
            }
        )

    metrics = aggregate_records(
        records,
        experiment_id=experiment_id,
        split=split,
        k_values=k_values,
        peak_rss_mb=round(peak_rss, 1),
    )
    return records, metrics


def calibrate_thresholds(
    traces: Sequence[ValidationExampleTrace],
    *,
    min_coverage: float = 0.45,
    relevance_answer_grid: Sequence[float] = DEFAULT_REL_ANSWER_GRID,
    relevance_abstain_grid: Sequence[float] = DEFAULT_REL_ABSTAIN_GRID,
    support_answer_grid: Sequence[float] = DEFAULT_SUP_ANSWER_GRID,
    max_retrieve_rounds: int = 1,
    k_values: Sequence[int] = (1, 3, 5),
) -> CalibrationResult:
    """Grid-search thresholds on validation traces without touching held-out test data."""
    if not traces:
        raise ValueError("Cannot calibrate thresholds on zero validation traces.")

    candidates: list[CalibrationCandidate] = []
    for rel_abs in relevance_abstain_grid:
        for rel_ans in relevance_answer_grid:
            if rel_abs > rel_ans:
                continue
            for sup_ans in support_answer_grid:
                gate_cfg = EvidenceGateConfig(
                    relevance_answer_threshold=float(rel_ans),
                    relevance_abstain_threshold=float(rel_abs),
                    support_answer_threshold=float(sup_ans),
                    support_abstain_threshold=min(0.25, float(sup_ans)),
                )
                _, metrics = replay_policy_on_traces(
                    traces,
                    gate_cfg,
                    max_retrieve_rounds=max_retrieve_rounds,
                    k_values=k_values,
                )
                unsup_overall = metrics.unsupported_rate_overall or 0.0
                unsup_answered = metrics.unsupported_rate_among_answered or 0.0
                objective = (
                    metrics.unanswerable_handling_rate
                    + metrics.answerable_f1
                    - unsup_overall
                )
                candidates.append(
                    CalibrationCandidate(
                        relevance_abstain_threshold=float(rel_abs),
                        relevance_answer_threshold=float(rel_ans),
                        support_answer_threshold=float(sup_ans),
                        objective_score=objective,
                        constraint_satisfied=metrics.coverage >= min_coverage,
                        coverage=metrics.coverage,
                        answerable_coverage=metrics.answerable_coverage,
                        false_abstention_rate=metrics.false_abstention_rate,
                        unanswerable_abstention_rate=metrics.unanswerable_abstention_rate,
                        unanswerable_handling_rate=metrics.unanswerable_handling_rate,
                        answerable_f1=metrics.answerable_f1,
                        selective_f1=metrics.selective_f1,
                        unsupported_rate_overall=unsup_overall,
                        unsupported_rate_among_answered=unsup_answered,
                        ok_examples=metrics.ok_examples,
                        answerable_count=metrics.answerable_count,
                        unanswerable_count=metrics.unanswerable_count,
                        answered_count=metrics.answered_count,
                        judged_answered_count=metrics.judged_answered_count,
                        judged_applicable_count=metrics.judged_applicable_count,
                        mean_total_latency_s=metrics.mean_total_latency_s,
                        mean_llm_calls=metrics.mean_llm_calls,
                    )
                )

    def _rank_key(c: CalibrationCandidate) -> tuple[float, float, float, float]:
        return (
            round(c.objective_score, 8),
            round(c.answerable_coverage, 8),
            round(c.selective_f1, 8),
            -round(c.unsupported_rate_among_answered, 8),
        )

    best_unconstrained = max(candidates, key=_rank_key)
    eligible = [c for c in candidates if c.constraint_satisfied]
    best_constrained = max(eligible, key=_rank_key) if eligible else None
    constraint_satisfied = best_constrained is not None
    selected = best_constrained if best_constrained is not None else best_unconstrained
    calibration_status = (
        "constrained_optimum"
        if constraint_satisfied
        else "unconstrained_fallback_constraint_unsatisfied"
    )
    max_grid_coverage = max(c.coverage for c in candidates)

    if not constraint_satisfied:
        logger.warning(
            "Calibration constraint UNSATISFIED: no threshold point reached min_coverage=%.2f "
            "(max_grid_coverage=%.2f); recording unconstrained fallback.",
            min_coverage,
            max_grid_coverage,
        )

    selected_cfg = EvidenceGateConfig(
        relevance_answer_threshold=selected.relevance_answer_threshold,
        relevance_abstain_threshold=selected.relevance_abstain_threshold,
        support_answer_threshold=selected.support_answer_threshold,
        support_abstain_threshold=min(0.25, selected.support_answer_threshold),
    )
    selected_records, _ = replay_policy_on_traces(
        traces,
        selected_cfg,
        max_retrieve_rounds=max_retrieve_rounds,
        k_values=k_values,
    )
    rejection_breakdown = {
        "answered": sum(1 for r in selected_records if not r["abstained"]),
        "abstained": sum(1 for r in selected_records if r["abstained"]),
        "self_abstention": sum(
            1 for r in selected_records if r.get("abstention_reason") == "self_abstention"
        ),
        "heuristic_contradiction_rejection": sum(
            1
            for r in selected_records
            if r.get("abstention_reason") == "heuristic_contradiction_rejection"
        ),
        "threshold_relevance_rejection": sum(
            1
            for r in selected_records
            if r.get("abstention_reason") == "threshold_relevance_rejection"
        ),
        "threshold_support_rejection": sum(
            1 for r in selected_records if r.get("abstention_reason") == "threshold_support_rejection"
        ),
    }

    return CalibrationResult(
        selected=selected,
        best_unconstrained=best_unconstrained,
        best_constrained=best_constrained,
        calibration_status=calibration_status,
        constraint_satisfied=constraint_satisfied,
        max_grid_coverage=max_grid_coverage,
        selected_rejection_breakdown=rejection_breakdown,
        grid=tuple(candidates),
        min_coverage=min_coverage,
        objective_formula="unanswerable_handling_rate + answerable_f1 - unsupported_rate_overall",
        tie_breaker="higher answerable_coverage, then higher selective_f1, then lower unsupported_rate_among_answered",
        validation_count=len(traces),
        replay_limitations=REPLAY_LIMITATIONS,
    )


def save_calibration_outputs(result: CalibrationResult, output_dir: Path) -> tuple[Path, Path]:
    """Persist ``calibration_grid.csv`` and ``selected_thresholds.json``."""
    target_dir = output_dir.resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    grid_path = target_dir / "calibration_grid.csv"
    rows = [asdict(item) for item in result.grid]
    if rows:
        fieldnames = list(rows[0].keys())
        with grid_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    selected_path = target_dir / "selected_thresholds.json"
    payload = {
        "validation_count": result.validation_count,
        "min_coverage": result.min_coverage,
        "calibration_status": result.calibration_status,
        "constraint_satisfied": result.constraint_satisfied,
        "max_grid_coverage": result.max_grid_coverage,
        "objective_formula": result.objective_formula,
        "tie_breaker": result.tie_breaker,
        "selected_rejection_breakdown": result.selected_rejection_breakdown,
        "selected": asdict(result.selected),
        "best_constrained": (
            asdict(result.best_constrained) if result.best_constrained is not None else None
        ),
        "best_unconstrained": asdict(result.best_unconstrained),
        "replay_limitations": list(result.replay_limitations),
    }
    selected_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return grid_path, selected_path
