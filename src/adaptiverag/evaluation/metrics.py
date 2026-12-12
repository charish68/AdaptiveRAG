"""Evaluation metrics for QA correctness, abstention, support, retrieval, and cost."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence, Set as AbstractSet
from dataclasses import dataclass
import re
import string
from typing import Any

from adaptiverag.confidence.text_utils import contains_abstention_phrase

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def normalize_answer(text: str) -> str:
    """Official SQuAD text normalization: lowercase, strip punctuation/articles/whitespace."""
    lowered = text.lower()
    no_punct = lowered.translate(_PUNCT_TABLE)
    no_articles = _ARTICLES_RE.sub(" ", no_punct)
    return " ".join(no_articles.split())


def compute_exact_match(
    prediction: str,
    ground_truths: Sequence[str],
    *,
    is_impossible: bool = False,
    abstained: bool = False,
) -> float:
    """Return 1.0 if prediction matches any gold answer (or abstains on impossible)."""
    if is_impossible:
        return 1.0 if (abstained or contains_abstention_phrase(prediction)) else 0.0
    if abstained or contains_abstention_phrase(prediction) or not ground_truths:
        return 0.0
    norm_pred = normalize_answer(prediction)
    return 1.0 if any(norm_pred == normalize_answer(gt) for gt in ground_truths) else 0.0


def _single_token_f1(prediction: str, ground_truth: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(ground_truth).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return (2.0 * precision * recall) / (precision + recall)


def compute_token_f1(
    prediction: str,
    ground_truths: Sequence[str],
    *,
    is_impossible: bool = False,
    abstained: bool = False,
) -> float:
    """Return maximum SQuAD token-level F1 over valid ground-truth answers."""
    if is_impossible:
        return 1.0 if (abstained or contains_abstention_phrase(prediction)) else 0.0
    if abstained or contains_abstention_phrase(prediction) or not ground_truths:
        return 0.0
    return max(_single_token_f1(prediction, gt) for gt in ground_truths)


def recall_at_k(
    retrieved_ids: Sequence[str],
    gold_ids: AbstractSet[str],
    k: int,
) -> float:
    """Fraction of ``gold_ids`` retrieved within the top ``k`` ranked chunks."""
    if k <= 0:
        raise ValueError("k must be positive.")
    if not gold_ids:
        return 0.0
    top_k_ids = set(retrieved_ids[:k])
    return len(top_k_ids & gold_ids) / len(gold_ids)


def precision_at_k(
    retrieved_ids: Sequence[str],
    gold_ids: AbstractSet[str],
    k: int,
) -> float:
    """Fraction of top ``k`` slots occupied by gold chunks (denominator ``k``)."""
    if k <= 0:
        raise ValueError("k must be positive.")
    if not retrieved_ids:
        return 0.0
    top_k_ids = retrieved_ids[:k]
    hits = sum(1 for cid in top_k_ids if cid in gold_ids)
    return hits / k


@dataclass(frozen=True)
class AggregateMetrics:
    """Summary metrics computed over per-example evaluation records."""

    experiment_id: str
    split: str
    total_examples: int
    ok_examples: int
    error_count: int
    exact_match: float
    token_f1: float
    answerable_count: int
    answerable_answered_count: int
    answerable_coverage: float
    false_abstention_rate: float
    answerable_em: float
    answerable_f1: float
    unanswerable_count: int
    unanswerable_handling_rate: float
    unanswerable_abstention_rate: float
    abstention_rate: float
    coverage: float
    answered_count: int
    judged_answered_count: int
    judged_applicable_count: int
    unsupported_rate_among_answered: float | None
    unsupported_rate_overall: float | None
    oracle_unsupported_rate_among_answered: float | None
    oracle_unsupported_rate_overall: float | None
    selective_em: float
    selective_f1: float
    retrieval_recall_at_k: dict[int, float]
    retrieval_precision_at_k: dict[int, float]
    mean_retrieval_latency_s: float
    mean_generation_latency_s: float
    mean_evaluation_latency_s: float
    mean_total_latency_s: float
    mean_retrieval_attempts: float
    mean_llm_calls: float
    peak_rss_mb: float


def _safe_mean(values: Sequence[float]) -> float:
    return (sum(values) / len(values)) if values else 0.0


def aggregate_records(
    records: Sequence[dict[str, Any]],
    *,
    experiment_id: str,
    split: str,
    k_values: Sequence[int] = (1, 3, 5),
    peak_rss_mb: float = 0.0,
) -> AggregateMetrics:
    """Aggregate per-example evaluation dictionaries into ``AggregateMetrics``."""
    total = len(records)
    ok_rows = [r for r in records if r.get("status") == "ok"]
    error_count = total - len(ok_rows)

    em_all = [float(r["exact_match"]) for r in ok_rows]
    f1_all = [float(r["token_f1"]) for r in ok_rows]

    ans_rows = [r for r in ok_rows if not r.get("is_impossible", False)]
    ans_answered = [r for r in ans_rows if not r.get("abstained", False)]
    ans_abstained = [r for r in ans_rows if r.get("abstained", False)]
    imp_rows = [r for r in ok_rows if r.get("is_impossible", False)]
    abstained_rows = [r for r in ok_rows if r.get("abstained", False)]
    answered_rows = [r for r in ok_rows if not r.get("abstained", False)]

    judged_applicable = [r for r in ok_rows if r.get("retrieval_applicable", True)]
    judged_answered = [r for r in answered_rows if r.get("retrieval_applicable", True)]
    unsupported_answered = [r for r in judged_answered if r.get("unsupported") is True]

    oracle_answered = [r for r in answered_rows if r.get("oracle_unsupported") is not None]
    oracle_unsupported_answered = [r for r in oracle_answered if r.get("oracle_unsupported") is True]

    recall_dict: dict[int, float] = {}
    precision_dict: dict[int, float] = {}
    retrieval_rows = [r for r in ans_rows if r.get("retrieval_applicable", True)]
    for k in k_values:
        key = str(k)
        r_vals = [float(r["recall_at_k"][key]) for r in retrieval_rows if key in r.get("recall_at_k", {})]
        p_vals = [float(r["precision_at_k"][key]) for r in retrieval_rows if key in r.get("precision_at_k", {})]
        recall_dict[k] = _safe_mean(r_vals)
        precision_dict[k] = _safe_mean(p_vals)

    return AggregateMetrics(
        experiment_id=experiment_id,
        split=split,
        total_examples=total,
        ok_examples=len(ok_rows),
        error_count=error_count,
        exact_match=_safe_mean(em_all),
        token_f1=_safe_mean(f1_all),
        answerable_count=len(ans_rows),
        answerable_answered_count=len(ans_answered),
        answerable_coverage=(len(ans_answered) / len(ans_rows)) if ans_rows else 0.0,
        false_abstention_rate=(len(ans_abstained) / len(ans_rows)) if ans_rows else 0.0,
        answerable_em=_safe_mean([float(r["exact_match"]) for r in ans_rows]),
        answerable_f1=_safe_mean([float(r["token_f1"]) for r in ans_rows]),
        unanswerable_count=len(imp_rows),
        unanswerable_handling_rate=_safe_mean(
            [1.0 if r.get("abstained", False) else 0.0 for r in imp_rows]
        ),
        unanswerable_abstention_rate=_safe_mean(
            [1.0 if r.get("abstained", False) else 0.0 for r in imp_rows]
        ),
        abstention_rate=(len(abstained_rows) / len(ok_rows)) if ok_rows else 0.0,
        coverage=(len(answered_rows) / len(ok_rows)) if ok_rows else 0.0,
        answered_count=len(answered_rows),
        judged_answered_count=len(judged_answered),
        judged_applicable_count=len(judged_applicable),
        unsupported_rate_among_answered=(
            len(unsupported_answered) / len(judged_answered)
            if judged_answered
            else None
        ),
        unsupported_rate_overall=(
            len(unsupported_answered) / len(judged_applicable)
            if judged_applicable
            else None
        ),
        oracle_unsupported_rate_among_answered=(
            len(oracle_unsupported_answered) / len(oracle_answered)
            if oracle_answered
            else None
        ),
        oracle_unsupported_rate_overall=(
            len(oracle_unsupported_answered) / len(ok_rows)
            if (ok_rows and any(r.get("oracle_unsupported") is not None for r in ok_rows))
            else None
        ),
        selective_em=_safe_mean([float(r["exact_match"]) for r in answered_rows]),
        selective_f1=_safe_mean([float(r["token_f1"]) for r in answered_rows]),
        retrieval_recall_at_k=recall_dict,
        retrieval_precision_at_k=precision_dict,
        mean_retrieval_latency_s=_safe_mean([float(r.get("retrieval_latency_s", 0.0)) for r in ok_rows]),
        mean_generation_latency_s=_safe_mean([float(r.get("generation_latency_s", 0.0)) for r in ok_rows]),
        mean_evaluation_latency_s=_safe_mean([float(r.get("evaluation_latency_s", 0.0)) for r in ok_rows]),
        mean_total_latency_s=_safe_mean([float(r.get("total_latency_s", 0.0)) for r in ok_rows]),
        mean_retrieval_attempts=_safe_mean([float(r.get("retrieval_attempts", 0)) for r in ok_rows]),
        mean_llm_calls=_safe_mean([float(r.get("llm_calls", 0)) for r in ok_rows]),
        peak_rss_mb=peak_rss_mb,
    )
