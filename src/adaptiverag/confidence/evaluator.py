"""Combined evidence-gate decision logic for ANSWER, RETRIEVE_MORE, and ABSTAIN."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from adaptiverag.common.types import Decision
from adaptiverag.confidence.relevance import (
    RelevanceAssessment,
    RelevanceScorer,
    RelevanceWeights,
    evaluate_relevance,
)
from adaptiverag.confidence.support import (
    NLIScorer,
    SupportAssessment,
    SupportWeights,
    evaluate_support,
)
from adaptiverag.retrieval.faiss_store import RetrievedChunk

if TYPE_CHECKING:
    from adaptiverag.common.config import AppConfig

DEFAULT_RELEVANCE_ANSWER_THRESHOLD = 0.45
DEFAULT_RELEVANCE_ABSTAIN_THRESHOLD = 0.25
DEFAULT_SUPPORT_ANSWER_THRESHOLD = 0.50
DEFAULT_SUPPORT_ABSTAIN_THRESHOLD = 0.25
DEFAULT_CONTRADICTION_THRESHOLD = 0.50


@dataclass(frozen=True)
class EvidenceGateConfig:
    """Configurable thresholds and ablation switches for the evidence gate."""

    relevance_answer_threshold: float = DEFAULT_RELEVANCE_ANSWER_THRESHOLD
    relevance_abstain_threshold: float = DEFAULT_RELEVANCE_ABSTAIN_THRESHOLD
    support_answer_threshold: float = DEFAULT_SUPPORT_ANSWER_THRESHOLD
    support_abstain_threshold: float = DEFAULT_SUPPORT_ABSTAIN_THRESHOLD
    contradiction_threshold: float = DEFAULT_CONTRADICTION_THRESHOLD
    use_relevance_signal: bool = True
    use_support_signal: bool = True
    use_retrieval_score: bool = True
    use_lexical_coverage: bool = True
    use_numeric_consistency: bool = True
    use_contradiction_check: bool = True
    allow_abstention: bool = True
    relevance_weights: RelevanceWeights = RelevanceWeights()
    support_weights: SupportWeights = SupportWeights()

    def __post_init__(self) -> None:
        if self.relevance_abstain_threshold > self.relevance_answer_threshold:
            raise ValueError("relevance_abstain_threshold cannot exceed relevance_answer_threshold.")
        if self.support_abstain_threshold > self.support_answer_threshold:
            raise ValueError("support_abstain_threshold cannot exceed support_answer_threshold.")
        if not 0.0 <= self.contradiction_threshold <= 1.0:
            raise ValueError("contradiction_threshold must be in [0, 1].")

    @classmethod
    def from_app_config(cls, config: AppConfig) -> EvidenceGateConfig:
        """Build gate thresholds from ``AppConfig``, applying defaults if unset."""
        ans_thresh = config.confidence.answer_threshold
        abs_thresh = config.confidence.abstain_threshold
        return cls(
            relevance_answer_threshold=(
                float(ans_thresh) if ans_thresh is not None else DEFAULT_RELEVANCE_ANSWER_THRESHOLD
            ),
            relevance_abstain_threshold=(
                float(abs_thresh) if abs_thresh is not None else DEFAULT_RELEVANCE_ABSTAIN_THRESHOLD
            ),
            support_answer_threshold=(
                float(ans_thresh) if ans_thresh is not None else DEFAULT_SUPPORT_ANSWER_THRESHOLD
            ),
            support_abstain_threshold=(
                float(abs_thresh) if abs_thresh is not None else DEFAULT_SUPPORT_ABSTAIN_THRESHOLD
            ),
        )


@dataclass(frozen=True)
class GateDecision:
    """Output of a single pre-generation or post-generation evidence gate check."""

    decision: Decision
    reason: str
    relevance: RelevanceAssessment
    support: SupportAssessment | None = None


class EvidenceEvaluator:
    """Evaluates retrieved evidence and candidate answers into adaptive decisions."""

    def __init__(
        self,
        config: EvidenceGateConfig | None = None,
        relevance_scorer: RelevanceScorer | None = None,
        nli_scorer: NLIScorer | None = None,
    ) -> None:
        self.config = config or EvidenceGateConfig()
        self.relevance_scorer = relevance_scorer
        self.nli_scorer = nli_scorer

    @classmethod
    def from_config(
        cls,
        config: AppConfig,
        relevance_scorer: RelevanceScorer | None = None,
        nli_scorer: NLIScorer | None = None,
    ) -> EvidenceEvaluator:
        """Construct ``EvidenceEvaluator`` from ``AppConfig``."""
        return cls(
            config=EvidenceGateConfig.from_app_config(config),
            relevance_scorer=relevance_scorer,
            nli_scorer=nli_scorer,
        )

    def evaluate_relevance(
        self,
        question: str,
        retrieved: Sequence[RetrievedChunk],
    ) -> RelevanceAssessment:
        """Score question-evidence relevance using active configuration and ablations."""
        return evaluate_relevance(
            question=question,
            retrieved=retrieved,
            weights=self.config.relevance_weights,
            use_retrieval_score=self.config.use_retrieval_score,
            use_lexical_coverage=self.config.use_lexical_coverage,
            relevance_scorer=self.relevance_scorer,
        )

    def evaluate_support(
        self,
        question: str,
        answer: str,
        retrieved: Sequence[RetrievedChunk],
    ) -> SupportAssessment:
        """Score answer-evidence support and contradiction using active ablations."""
        return evaluate_support(
            question=question,
            answer=answer,
            retrieved=retrieved,
            weights=self.config.support_weights,
            contradiction_threshold=self.config.contradiction_threshold,
            use_lexical_coverage=self.config.use_lexical_coverage,
            use_numeric_consistency=self.config.use_numeric_consistency,
            use_contradiction_check=self.config.use_contradiction_check,
            nli_scorer=self.nli_scorer,
        )

    def decide_pre_generation(
        self,
        question: str,
        retrieved: Sequence[RetrievedChunk],
        *,
        can_retrieve_more: bool,
    ) -> GateDecision:
        """Decide before LLM generation whether evidence warrants generation or more retrieval."""
        relevance = self.evaluate_relevance(question, retrieved)

        if not retrieved:
            if can_retrieve_more:
                return GateDecision(
                    decision=Decision.RETRIEVE_MORE,
                    reason="No chunks retrieved yet; additional retrieval requested.",
                    relevance=relevance,
                )
            if not self.config.allow_abstention:
                return GateDecision(
                    decision=Decision.ANSWER,
                    reason="Abstention disabled (ablation); proceeding without retrieved chunks.",
                    relevance=relevance,
                )
            return GateDecision(
                decision=Decision.ABSTAIN,
                reason="No evidence passages available after retrieval.",
                relevance=relevance,
            )

        if not self.config.use_relevance_signal:
            return GateDecision(
                decision=Decision.ANSWER,
                reason="Relevance gate disabled (ablation); proceeding to generation.",
                relevance=relevance,
            )

        if relevance.score >= self.config.relevance_answer_threshold:
            return GateDecision(
                decision=Decision.ANSWER,
                reason=(
                    f"Relevance score {relevance.score:.3f} >= "
                    f"answer_threshold {self.config.relevance_answer_threshold:.3f}."
                ),
                relevance=relevance,
            )

        if relevance.score < self.config.relevance_abstain_threshold:
            if not self.config.allow_abstention:
                return GateDecision(
                    decision=Decision.RETRIEVE_MORE if can_retrieve_more else Decision.ANSWER,
                    reason="Abstention disabled (ablation); continuing despite low relevance.",
                    relevance=relevance,
                )
            return GateDecision(
                decision=Decision.ABSTAIN,
                reason=(
                    f"Relevance score {relevance.score:.3f} < "
                    f"abstain_threshold {self.config.relevance_abstain_threshold:.3f}."
                ),
                relevance=relevance,
            )

        if can_retrieve_more:
            return GateDecision(
                decision=Decision.RETRIEVE_MORE,
                reason=(
                    f"Relevance score {relevance.score:.3f} in "
                    f"[{self.config.relevance_abstain_threshold:.3f}, "
                    f"{self.config.relevance_answer_threshold:.3f}); "
                    "trying expanded retrieval."
                ),
                relevance=relevance,
            )

        if not self.config.allow_abstention:
            return GateDecision(
                decision=Decision.ANSWER,
                reason="Abstention disabled (ablation); accepting retrieval after budget exhausted.",
                relevance=relevance,
            )

        return GateDecision(
            decision=Decision.ABSTAIN,
            reason=(
                f"Relevance score {relevance.score:.3f} remained below "
                f"{self.config.relevance_answer_threshold:.3f} after retrieval budget exhausted."
            ),
            relevance=relevance,
        )

    def decide_post_generation(
        self,
        question: str,
        answer: str,
        retrieved: Sequence[RetrievedChunk],
        *,
        relevance: RelevanceAssessment | None = None,
        can_retrieve_more: bool,
    ) -> GateDecision:
        """Decide after candidate generation whether to ANSWER, RETRIEVE_MORE, or ABSTAIN."""
        rel = relevance if relevance is not None else self.evaluate_relevance(question, retrieved)
        support = self.evaluate_support(question, answer, retrieved)

        if support.contradiction_detected:
            if not self.config.allow_abstention:
                return GateDecision(
                    decision=Decision.RETRIEVE_MORE if can_retrieve_more else Decision.ANSWER,
                    reason="Abstention disabled (ablation); continuing despite contradiction signal.",
                    relevance=rel,
                    support=support,
                )
            return GateDecision(
                decision=Decision.ABSTAIN,
                reason=support.contradiction_reason or "Answer contradicts retrieved evidence.",
                relevance=rel,
                support=support,
            )

        if support.answer_claims_insufficient:
            if can_retrieve_more:
                return GateDecision(
                    decision=Decision.RETRIEVE_MORE,
                    reason="Generator indicated current evidence is insufficient; trying expanded retrieval.",
                    relevance=rel,
                    support=support,
                )
            if not self.config.allow_abstention:
                return GateDecision(
                    decision=Decision.ANSWER,
                    reason="Abstention disabled (ablation); returning candidate answer.",
                    relevance=rel,
                    support=support,
                )
            return GateDecision(
                decision=Decision.ABSTAIN,
                reason="Generator indicated evidence remains insufficient.",
                relevance=rel,
                support=support,
            )

        if not self.config.use_support_signal:
            return GateDecision(
                decision=Decision.ANSWER,
                reason="Support gate disabled (ablation); accepting candidate answer.",
                relevance=rel,
                support=support,
            )

        if support.score >= self.config.support_answer_threshold:
            return GateDecision(
                decision=Decision.ANSWER,
                reason=(
                    f"Support score {support.score:.3f} >= "
                    f"support_threshold {self.config.support_answer_threshold:.3f}."
                ),
                relevance=rel,
                support=support,
            )

        if can_retrieve_more:
            return GateDecision(
                decision=Decision.RETRIEVE_MORE,
                reason=(
                    f"Support score {support.score:.3f} < "
                    f"support_threshold {self.config.support_answer_threshold:.3f}; "
                    "trying expanded retrieval."
                ),
                relevance=rel,
                support=support,
            )

        if not self.config.allow_abstention:
            return GateDecision(
                decision=Decision.ANSWER,
                reason="Abstention disabled (ablation); returning candidate answer after budget exhausted.",
                relevance=rel,
                support=support,
            )

        return GateDecision(
            decision=Decision.ABSTAIN,
            reason=(
                f"Support score {support.score:.3f} remained below "
                f"{self.config.support_answer_threshold:.3f} after retrieval budget exhausted."
            ),
            relevance=rel,
            support=support,
        )
