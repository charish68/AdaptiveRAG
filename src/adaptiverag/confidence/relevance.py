"""Question-evidence relevance scoring (distinct from answer support)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import math
from typing import Protocol

from adaptiverag.confidence.text_utils import content_term_set
from adaptiverag.retrieval.faiss_store import RetrievedChunk


class RelevanceScorer(Protocol):
    """Optional external scorer (e.g., cross-encoder) for query-passage relevance."""

    def score_pairs(self, query: str, passages: Sequence[str]) -> list[float]:
        """Return relevance scores aligned with ``passages``."""


@dataclass(frozen=True)
class RelevanceWeights:
    """Weights for combining uncalibrated relevance signals into [0, 1]."""

    top1_similarity: float = 0.45
    mean_similarity: float = 0.15
    question_coverage: float = 0.40
    cross_encoder: float = 0.0

    def __post_init__(self) -> None:
        for name, val in (
            ("top1_similarity", self.top1_similarity),
            ("mean_similarity", self.mean_similarity),
            ("question_coverage", self.question_coverage),
            ("cross_encoder", self.cross_encoder),
        ):
            if val < 0.0:
                raise ValueError(f"Weight '{name}' must be non-negative; got {val}.")


@dataclass(frozen=True)
class RelevanceAssessment:
    """Uncalibrated question-evidence relevance signals and composite score."""

    score: float
    top1_similarity: float
    mean_similarity: float
    score_margin: float
    question_term_coverage: float
    cross_encoder_score: float | None
    chunk_count: int
    active_signals: dict[str, float] = field(default_factory=dict)


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _sigmoid(logit: float) -> float:
    if logit >= 0:
        z = math.exp(-logit)
        return 1.0 / (1.0 + z)
    z = math.exp(logit)
    return z / (1.0 + z)


def evaluate_relevance(
    question: str,
    retrieved: Sequence[RetrievedChunk],
    *,
    weights: RelevanceWeights | None = None,
    use_retrieval_score: bool = True,
    use_lexical_coverage: bool = True,
    relevance_scorer: RelevanceScorer | None = None,
) -> RelevanceAssessment:
    """Evaluate how relevant the retrieved passages are to ``question``.

    All individual signals and the composite ``score`` are uncalibrated values
    bounded in ``[0.0, 1.0]`` (not calibrated probabilities):
    - ``top1_similarity``: ``clip(score_1, 0, 1)`` from dense retrieval.
    - ``mean_similarity``: mean of ``clip(score_i, 0, 1)`` across retrieved chunks.
    - ``score_margin``: ``max(0, clip(score_1, 0, 1) - clip(score_2, 0, 1))``.
    - ``question_term_coverage``: ``|Q_terms ∩ E_terms| / |Q_terms|``.
    - ``cross_encoder_score``: optional sigmoid-mapped max cross-encoder score.
    """
    active_weights = weights or RelevanceWeights()
    if not retrieved:
        return RelevanceAssessment(
            score=0.0,
            top1_similarity=0.0,
            mean_similarity=0.0,
            score_margin=0.0,
            question_term_coverage=0.0,
            cross_encoder_score=None,
            chunk_count=0,
            active_signals={},
        )

    clipped_scores = [_clip01(item.score) for item in retrieved]
    top1_sim = clipped_scores[0]
    mean_sim = sum(clipped_scores) / len(clipped_scores)
    margin = max(0.0, clipped_scores[0] - clipped_scores[1]) if len(clipped_scores) >= 2 else 0.0

    q_terms = content_term_set(question)
    evidence_terms: set[str] = set()
    for item in retrieved:
        evidence_terms.update(content_term_set(item.chunk.text))
    q_coverage = (len(q_terms & evidence_terms) / len(q_terms)) if q_terms else 0.0

    ce_score: float | None = None
    if relevance_scorer is not None:
        raw_ce = relevance_scorer.score_pairs(question, [item.chunk.text for item in retrieved])
        if raw_ce:
            ce_score = max(_sigmoid(float(val)) for val in raw_ce)

    weighted_terms: list[tuple[float, float]] = []
    active_signals: dict[str, float] = {}
    if use_retrieval_score:
        active_signals["top1_similarity"] = top1_sim
        active_signals["mean_similarity"] = mean_sim
        active_signals["score_margin"] = margin
        weighted_terms.append((active_weights.top1_similarity, top1_sim))
        weighted_terms.append((active_weights.mean_similarity, mean_sim))
    if use_lexical_coverage:
        active_signals["question_term_coverage"] = q_coverage
        weighted_terms.append((active_weights.question_coverage, q_coverage))
    if ce_score is not None and active_weights.cross_encoder > 0.0:
        active_signals["cross_encoder_score"] = ce_score
        weighted_terms.append((active_weights.cross_encoder, ce_score))

    weight_sum = sum(w for w, _ in weighted_terms)
    composite = (
        sum(w * s for w, s in weighted_terms) / weight_sum
        if weight_sum > 0.0
        else 0.0
    )
    return RelevanceAssessment(
        score=_clip01(composite),
        top1_similarity=top1_sim,
        mean_similarity=mean_sim,
        score_margin=margin,
        question_term_coverage=q_coverage,
        cross_encoder_score=ce_score,
        chunk_count=len(retrieved),
        active_signals=active_signals,
    )
