"""Answer-evidence support and consistency evaluation (distinct from relevance)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from adaptiverag.confidence.text_utils import (
    contains_abstention_phrase,
    content_term_set,
    extract_numbers,
    has_negation,
    split_sentences,
)
from adaptiverag.retrieval.faiss_store import RetrievedChunk


@dataclass(frozen=True)
class NLIScores:
    """Three-way NLI scores for (premise=evidence, hypothesis=answer)."""

    entailment: float
    contradiction: float
    neutral: float


class NLIScorer(Protocol):
    """Optional external NLI scorer for answer-evidence entailment/contradiction."""

    def score_pair(self, premise: str, hypothesis: str) -> NLIScores:
        """Score whether ``premise`` entails or contradicts ``hypothesis``."""


@dataclass(frozen=True)
class SupportWeights:
    """Weights for combining uncalibrated answer-support signals into [0, 1]."""

    novel_answer_support: float = 0.55
    answer_term_coverage: float = 0.25
    numeric_consistency: float = 0.20
    nli_entailment: float = 0.0

    def __post_init__(self) -> None:
        for name, val in (
            ("novel_answer_support", self.novel_answer_support),
            ("answer_term_coverage", self.answer_term_coverage),
            ("numeric_consistency", self.numeric_consistency),
            ("nli_entailment", self.nli_entailment),
        ):
            if val < 0.0:
                raise ValueError(f"Weight '{name}' must be non-negative; got {val}.")


@dataclass(frozen=True)
class SupportAssessment:
    """Uncalibrated answer-evidence support signals and contradiction flags."""

    score: float
    novel_answer_support: float
    answer_term_coverage: float
    numeric_consistency: float
    contradiction_score: float
    contradiction_detected: bool
    contradiction_reason: str | None
    answer_claims_insufficient: bool
    nli_entailment: float | None
    active_signals: dict[str, float] = field(default_factory=dict)


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _detect_lexical_contradiction(
    question: str,
    answer: str,
    retrieved: Sequence[RetrievedChunk],
) -> tuple[float, str | None]:
    """Detect polarity or numeric conflicts against matching evidence sentences.

    Requires meaningful overlap with the answer/anchor terms and avoids letting
    an unrelated low-overlap negated sentence veto a claim that is directly
    supported by a same-polarity sentence elsewhere in the retrieved set.
    """
    if not retrieved or not answer.strip():
        return 0.0, None

    ans_terms = content_term_set(answer)
    q_terms = content_term_set(question)
    anchor_terms = ans_terms | q_terms
    ans_neg = has_negation(answer)
    ans_nums = extract_numbers(answer)

    candidates: list[tuple[str, set[str], set[str], bool, set[str]]] = []
    best_same_polarity_overlap = 0.0
    confirmed_num_overlap = 0.0

    for item in retrieved:
        for sentence in split_sentences(item.chunk.text):
            sent_terms = content_term_set(sentence)
            shared_with_answer = ans_terms & sent_terms
            shared_with_anchor = anchor_terms & sent_terms
            if len(shared_with_anchor) < 2:
                continue

            sent_neg = has_negation(sentence)
            sent_nums = extract_numbers(sentence)
            candidates.append(
                (item.chunk.chunk_id, shared_with_answer, shared_with_anchor, sent_neg, sent_nums)
            )

            if len(shared_with_answer) >= 2 and ans_neg == sent_neg:
                same_ratio = len(shared_with_answer) / max(len(ans_terms), 1)
                if same_ratio > best_same_polarity_overlap:
                    best_same_polarity_overlap = same_ratio

            if ans_nums and ans_nums.issubset(sent_nums):
                num_ratio = len(shared_with_anchor) / max(len(anchor_terms), 1)
                if num_ratio > confirmed_num_overlap:
                    confirmed_num_overlap = num_ratio

    best_conflict_score = 0.0
    conflict_reason: str | None = None

    for chunk_id, shared_with_answer, shared_with_anchor, sent_neg, sent_nums in candidates:
        overlap_ratio = len(shared_with_answer) / max(len(ans_terms), 1)
        if len(shared_with_answer) >= 2 and overlap_ratio >= 0.35 and ans_neg != sent_neg:
            # Do not let a weak background negation override a stronger same-polarity match.
            if not (
                best_same_polarity_overlap >= 0.45
                and best_same_polarity_overlap > overlap_ratio + 0.10
            ):
                polarity_score = min(1.0, 0.40 + 0.60 * overlap_ratio)
                if polarity_score > best_conflict_score:
                    best_conflict_score = polarity_score
                    conflict_reason = (
                        f"Polarity mismatch with {chunk_id}: "
                        f"answer_negated={ans_neg}, evidence_negated={sent_neg}, "
                        f"overlap={overlap_ratio:.2f}."
                    )

        if ans_nums and sent_nums and not (ans_nums & sent_nums) and len(shared_with_anchor) >= 2:
            if confirmed_num_overlap <= 0.0:
                num_conflict = 0.70
                if num_conflict > best_conflict_score:
                    best_conflict_score = num_conflict
                    conflict_reason = (
                        f"Numeric mismatch with {chunk_id}: "
                        f"answer_numbers={sorted(ans_nums)}, evidence_numbers={sorted(sent_nums)}."
                    )

    return best_conflict_score, conflict_reason


def evaluate_support(
    question: str,
    answer: str,
    retrieved: Sequence[RetrievedChunk],
    *,
    weights: SupportWeights | None = None,
    contradiction_threshold: float = 0.50,
    use_lexical_coverage: bool = True,
    use_numeric_consistency: bool = True,
    use_contradiction_check: bool = True,
    nli_scorer: NLIScorer | None = None,
) -> SupportAssessment:
    """Evaluate whether ``retrieved`` passages actually support ``answer``.

    All scores are uncalibrated bounded values in ``[0.0, 1.0]``:
    - ``answer_term_coverage``: ``|A_terms ∩ E_terms| / |A_terms|``.
    - ``novel_answer_support``: ``|(A_terms - Q_terms) ∩ E_terms| / |A_terms - Q_terms|``
      (falls back to ``answer_term_coverage`` when ``A_terms - Q_terms`` is empty).
    - ``numeric_consistency``: ``|A_nums ∩ E_nums| / |A_nums|`` (``1.0`` if ``A_nums`` empty).
    - ``contradiction_score``: max of lexical polarity/numeric conflict and optional NLI contradiction.
    """
    active_weights = weights or SupportWeights()
    claims_insufficient = contains_abstention_phrase(answer)

    if not retrieved or not answer.strip() or claims_insufficient:
        return SupportAssessment(
            score=0.0,
            novel_answer_support=0.0,
            answer_term_coverage=0.0,
            numeric_consistency=0.0 if extract_numbers(answer) else 1.0,
            contradiction_score=0.0,
            contradiction_detected=False,
            contradiction_reason=None,
            answer_claims_insufficient=claims_insufficient,
            nli_entailment=None,
            active_signals={},
        )

    evidence_text = "\n".join(item.chunk.text for item in retrieved)
    evidence_terms = content_term_set(evidence_text)
    evidence_nums = extract_numbers(evidence_text)

    q_terms = content_term_set(question)
    ans_terms = content_term_set(answer)
    novel_terms = ans_terms - q_terms

    ans_coverage = (len(ans_terms & evidence_terms) / len(ans_terms)) if ans_terms else 0.0
    novel_support = (
        (len(novel_terms & evidence_terms) / len(novel_terms))
        if novel_terms
        else ans_coverage
    )

    ans_nums = extract_numbers(answer)
    num_consistency = (len(ans_nums & evidence_nums) / len(ans_nums)) if ans_nums else 1.0

    contradiction_score = 0.0
    contradiction_reason: str | None = None
    if use_contradiction_check:
        contradiction_score, contradiction_reason = _detect_lexical_contradiction(
            question=question,
            answer=answer,
            retrieved=retrieved,
        )

    nli_entailment: float | None = None
    if nli_scorer is not None:
        premise = " ".join(item.chunk.text for item in retrieved)
        nli_out = nli_scorer.score_pair(premise=premise, hypothesis=answer)
        nli_entailment = _clip01(nli_out.entailment)
        nli_contra = _clip01(nli_out.contradiction)
        if use_contradiction_check and nli_contra > contradiction_score:
            contradiction_score = nli_contra
            contradiction_reason = f"NLI contradiction score={nli_contra:.3f}"

    contradiction_detected = (
        use_contradiction_check and contradiction_score >= contradiction_threshold
    )

    weighted_terms: list[tuple[float, float]] = []
    active_signals: dict[str, float] = {}
    if use_lexical_coverage:
        active_signals["novel_answer_support"] = novel_support
        active_signals["answer_term_coverage"] = ans_coverage
        weighted_terms.append((active_weights.novel_answer_support, novel_support))
        weighted_terms.append((active_weights.answer_term_coverage, ans_coverage))
    if use_numeric_consistency:
        active_signals["numeric_consistency"] = num_consistency
        weighted_terms.append((active_weights.numeric_consistency, num_consistency))
    if nli_entailment is not None and active_weights.nli_entailment > 0.0:
        active_signals["nli_entailment"] = nli_entailment
        weighted_terms.append((active_weights.nli_entailment, nli_entailment))

    weight_sum = sum(w for w, _ in weighted_terms)
    base_score = (
        sum(w * s for w, s in weighted_terms) / weight_sum
        if weight_sum > 0.0
        else 0.0
    )
    if contradiction_detected:
        final_score = 0.0
    else:
        final_score = _clip01(base_score * (1.0 - contradiction_score))

    if use_contradiction_check:
        active_signals["contradiction_score"] = contradiction_score

    return SupportAssessment(
        score=final_score,
        novel_answer_support=novel_support,
        answer_term_coverage=ans_coverage,
        numeric_consistency=num_consistency,
        contradiction_score=contradiction_score,
        contradiction_detected=contradiction_detected,
        contradiction_reason=contradiction_reason,
        answer_claims_insufficient=False,
        nli_entailment=nli_entailment,
        active_signals=active_signals,
    )
