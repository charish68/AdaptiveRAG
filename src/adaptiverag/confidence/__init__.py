"""Evidence sufficiency features and adaptive decision gate."""

from adaptiverag.confidence.evaluator import (
    DEFAULT_CONTRADICTION_THRESHOLD,
    DEFAULT_RELEVANCE_ABSTAIN_THRESHOLD,
    DEFAULT_RELEVANCE_ANSWER_THRESHOLD,
    DEFAULT_SUPPORT_ABSTAIN_THRESHOLD,
    DEFAULT_SUPPORT_ANSWER_THRESHOLD,
    EvidenceEvaluator,
    EvidenceGateConfig,
    GateDecision,
)
from adaptiverag.confidence.relevance import (
    RelevanceAssessment,
    RelevanceScorer,
    RelevanceWeights,
    evaluate_relevance,
)
from adaptiverag.confidence.support import (
    NLIScorer,
    NLIScores,
    SupportAssessment,
    SupportWeights,
    evaluate_support,
)

__all__ = [
    "DEFAULT_CONTRADICTION_THRESHOLD",
    "DEFAULT_RELEVANCE_ABSTAIN_THRESHOLD",
    "DEFAULT_RELEVANCE_ANSWER_THRESHOLD",
    "DEFAULT_SUPPORT_ABSTAIN_THRESHOLD",
    "DEFAULT_SUPPORT_ANSWER_THRESHOLD",
    "EvidenceEvaluator",
    "EvidenceGateConfig",
    "GateDecision",
    "NLIScorer",
    "NLIScores",
    "RelevanceAssessment",
    "RelevanceScorer",
    "RelevanceWeights",
    "SupportAssessment",
    "SupportWeights",
    "evaluate_relevance",
    "evaluate_support",
]
