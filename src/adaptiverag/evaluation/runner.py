"""Unified evaluation harness and machine-readable result serialization."""

from __future__ import annotations

from collections.abc import Sequence
import csv
from dataclasses import asdict
import json
import logging
from pathlib import Path
import time
from typing import Any, Protocol

from adaptiverag.adaptive.controller import AdaptiveRAG, AdaptiveResult
from adaptiverag.common.memory import get_process_memory_mb
from adaptiverag.common.seed import set_global_seed
from adaptiverag.common.types import Decision
from adaptiverag.confidence.text_utils import contains_abstention_phrase
from adaptiverag.evaluation.dataset import SquadExample
from adaptiverag.evaluation.metrics import (
    AggregateMetrics,
    aggregate_records,
    compute_exact_match,
    compute_token_f1,
    precision_at_k,
    recall_at_k,
)
from adaptiverag.evaluation.nli_judge import HeuristicNLIJudge, NLIJudgment
from adaptiverag.generation.baseline_rag import BaselineRAG
from adaptiverag.generation.direct import DirectLLM
from adaptiverag.generation.results import GenerationResult

logger = logging.getLogger(__name__)


class EvidenceJudge(Protocol):
    """Protocol implemented by ``ExternalNLIJudge`` and ``HeuristicNLIJudge``."""

    def judge_against_evidence(
        self,
        question: str,
        answer: str,
        passages: Sequence[str],
    ) -> NLIJudgment:
        """Judge whether ``answer`` is supported by ``passages``."""

    def unload(self) -> None:
        """Release any resident model weights."""


def _is_direct_arm(system: Any) -> bool:
    return isinstance(system, DirectLLM)


def _run_single_example(
    experiment_id: str,
    split: str,
    example: SquadExample,
    system: DirectLLM | BaselineRAG | AdaptiveRAG,
    k_values: Sequence[int],
) -> tuple[dict[str, Any], list[str]]:
    """Run one system on one example and return a serializable record + evidence texts."""
    try:
        output = system.answer(example.question)
    except Exception as exc:
        logger.warning(
            "Evaluation error arm=%s qid=%s: %s",
            experiment_id,
            example.question_id,
            exc,
        )
        return (
            {
                "experiment_id": experiment_id,
                "split": split,
                "question_id": example.question_id,
                "title": example.title,
                "question": example.question,
                "is_impossible": example.is_impossible,
                "gold_answers": list(example.answers),
                "gold_context_id": example.context_id,
                "retrieval_applicable": not _is_direct_arm(system),
                "evidence_source": "retrieved_evidence" if not _is_direct_arm(system) else "none",
                "status": "error",
                "error_message": str(exc),
                "answer": "",
                "abstained": False,
                "decision": "ERROR",
                "decision_history": [],
                "retrieval_attempts": 0,
                "llm_calls": 0,
                "retrieved_chunk_ids": [],
                "retrieved_sources": [],
                "input_tokens": 0,
                "output_tokens": 0,
                "retrieval_latency_s": 0.0,
                "generation_latency_s": 0.0,
                "evaluation_latency_s": 0.0,
                "total_latency_s": 0.0,
                "exact_match": 0.0,
                "token_f1": 0.0,
                "recall_at_k": {},
                "precision_at_k": {},
                "nli_entailment": None,
                "nli_contradiction": None,
                "nli_neutral": None,
                "unsupported": None,
                "judge_type": None,
                "judge_latency_s": 0.0,
                "oracle_evidence_source": None,
                "oracle_nli_entailment": None,
                "oracle_nli_contradiction": None,
                "oracle_nli_neutral": None,
                "oracle_unsupported": None,
            },
            [],
        )

    if isinstance(output, AdaptiveResult):
        abstained = output.abstained
        decision = output.decision.value
        decision_history = [d.value for d in output.decision_history]
        retrieval_attempts = output.retrieval_rounds_used
        llm_calls = sum(1 for trace in output.round_traces if trace.stage == "post_generation")
        eval_latency_s = output.evaluation_latency_s
        retrieval_applicable = True
    elif isinstance(output, GenerationResult):
        abstained = contains_abstention_phrase(output.answer)
        decision = Decision.ABSTAIN.value if abstained else Decision.ANSWER.value
        decision_history = [decision]
        retrieval_attempts = 0 if output.mode == "direct_llm" else 1
        llm_calls = 1
        eval_latency_s = 0.0
        retrieval_applicable = output.mode != "direct_llm"
    else:
        raise TypeError(f"Unsupported system output type: {type(output)}")

    retrieved_ids = [item.chunk.chunk_id for item in output.retrieved_chunks]
    retrieved_texts = [item.chunk.text for item in output.retrieved_chunks]
    gold_ids = {example.context_id} if (not example.is_impossible and retrieval_applicable) else set()

    recall_map: dict[str, float] = {}
    precision_map: dict[str, float] = {}
    if retrieval_applicable and not example.is_impossible:
        for k in k_values:
            recall_map[str(k)] = recall_at_k(retrieved_ids, gold_ids, k)
            precision_map[str(k)] = precision_at_k(retrieved_ids, gold_ids, k)

    em = compute_exact_match(
        output.answer,
        example.answers,
        is_impossible=example.is_impossible,
        abstained=abstained,
    )
    f1 = compute_token_f1(
        output.answer,
        example.answers,
        is_impossible=example.is_impossible,
        abstained=abstained,
    )

    record: dict[str, Any] = {
        "experiment_id": experiment_id,
        "split": split,
        "question_id": example.question_id,
        "title": example.title,
        "question": example.question,
        "is_impossible": example.is_impossible,
        "gold_answers": list(example.answers),
        "gold_context_id": example.context_id,
        "retrieval_applicable": retrieval_applicable,
        "evidence_source": "retrieved_evidence" if retrieval_applicable else "none",
        "status": "ok",
        "error_message": None,
        "answer": output.answer,
        "abstained": abstained,
        "decision": decision,
        "decision_history": decision_history,
        "retrieval_attempts": retrieval_attempts,
        "llm_calls": llm_calls,
        "retrieved_chunk_ids": retrieved_ids,
        "retrieved_sources": list(output.sources),
        "input_tokens": output.input_tokens,
        "output_tokens": output.output_tokens,
        "retrieval_latency_s": output.retrieval_latency_s,
        "generation_latency_s": output.generation_latency_s,
        "evaluation_latency_s": eval_latency_s,
        "total_latency_s": output.total_latency_s,
        "exact_match": em,
        "token_f1": f1,
        "recall_at_k": recall_map,
        "precision_at_k": precision_map,
        "nli_entailment": None,
        "nli_contradiction": None,
        "nli_neutral": None,
        "unsupported": None,
        "judge_type": None,
        "judge_latency_s": 0.0,
        "oracle_evidence_source": None,
        "oracle_nli_entailment": None,
        "oracle_nli_contradiction": None,
        "oracle_nli_neutral": None,
        "oracle_unsupported": None,
    }
    return record, retrieved_texts


def _unload_system_models(system: DirectLLM | BaselineRAG | AdaptiveRAG) -> None:
    if hasattr(system, "llm") and system.llm is not None:
        system.llm.unload()
    if hasattr(system, "retriever") and system.retriever is not None:
        system.retriever.encoder.unload()


def evaluate_system(
    *,
    experiment_id: str,
    split: str,
    examples: Sequence[SquadExample],
    system: DirectLLM | BaselineRAG | AdaptiveRAG,
    judge: EvidenceJudge | None = None,
    k_values: Sequence[int] = (1, 3, 5),
    seed: int = 42,
    unload_before_judge: bool = True,
    include_oracle_diagnostic: bool = False,
) -> tuple[list[dict[str, Any]], AggregateMetrics]:
    """Run one system sequentially over ``examples`` and score support with ``judge``.

    Retrieval-based arms (``ConventionalRAG``, ``AdaptiveRAG``) are judged solely
    against the passages actually retrieved and supplied to generation.
    ``DirectLLM`` receives no retrieved evidence, so its ``unsupported`` and
    ``nli_*`` fields stay ``None``; optional gold-context checking is only run
    into separate ``oracle_*`` diagnostic fields when ``include_oracle_diagnostic=True``.
    """
    set_global_seed(seed)
    active_judge = judge or HeuristicNLIJudge()

    records: list[dict[str, Any]] = []
    evidence_for_record: list[list[str]] = []
    _, peak_rss = get_process_memory_mb()

    for example in examples:
        rec, retrieved_texts = _run_single_example(
            experiment_id=experiment_id,
            split=split,
            example=example,
            system=system,
            k_values=k_values,
        )
        records.append(rec)
        evidence_for_record.append(retrieved_texts)
        _, current_peak = get_process_memory_mb()
        peak_rss = max(peak_rss, current_peak)

    if unload_before_judge:
        _unload_system_models(system)

    # Phase B: judge non-abstained retrieval answers sequentially after system models unload.
    try:
        for idx, (rec, retrieved_texts) in enumerate(zip(records, evidence_for_record)):
            if rec["status"] != "ok" or rec["abstained"]:
                continue
            example = examples[idx]
            if rec["retrieval_applicable"]:
                judge_t0 = time.perf_counter()
                judgment = active_judge.judge_against_evidence(
                    question=example.question,
                    answer=str(rec["answer"]),
                    passages=retrieved_texts,
                )
                rec["judge_latency_s"] = time.perf_counter() - judge_t0
                rec["nli_entailment"] = judgment.entailment
                rec["nli_contradiction"] = judgment.contradiction
                rec["nli_neutral"] = judgment.neutral
                rec["unsupported"] = (not judgment.supported) or bool(example.is_impossible)
                rec["judge_type"] = judgment.judge_type

            if include_oracle_diagnostic:
                oracle_judgment = active_judge.judge_against_evidence(
                    question=example.question,
                    answer=str(rec["answer"]),
                    passages=[example.context],
                )
                rec["oracle_evidence_source"] = "oracle_gold_context"
                rec["oracle_nli_entailment"] = oracle_judgment.entailment
                rec["oracle_nli_contradiction"] = oracle_judgment.contradiction
                rec["oracle_nli_neutral"] = oracle_judgment.neutral
                rec["oracle_unsupported"] = (
                    (not oracle_judgment.supported) or bool(example.is_impossible)
                )

            _, current_peak = get_process_memory_mb()
            peak_rss = max(peak_rss, current_peak)
    finally:
        if unload_before_judge:
            active_judge.unload()

    metrics = aggregate_records(
        records,
        experiment_id=experiment_id,
        split=split,
        k_values=k_values,
        peak_rss_mb=round(peak_rss, 1),
    )
    return records, metrics


def save_records_jsonl(records: Sequence[dict[str, Any]], output_path: Path) -> Path:
    """Write per-example evaluation records as UTF-8 JSONL."""
    target = output_path.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(row, ensure_ascii=False) for row in records]
    target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return target


def save_records_csv(records: Sequence[dict[str, Any]], output_path: Path) -> Path:
    """Write per-example evaluation records as UTF-8 CSV (serializing nested fields)."""
    target = output_path.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        target.write_text("", encoding="utf-8")
        return target

    fieldnames = list(records[0].keys())
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in records:
            flat = {
                k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v)
                for k, v in row.items()
            }
            writer.writerow(flat)
    return target


def save_summary_json(metrics_list: Sequence[AggregateMetrics], output_path: Path) -> Path:
    """Write aggregate comparison metrics to JSON."""
    target = output_path.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = [asdict(m) for m in metrics_list]
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return target
