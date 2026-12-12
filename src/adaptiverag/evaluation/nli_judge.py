"""External NLI judge and heuristic fallback for answer-evidence support evaluation."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import gc
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from adaptiverag.common.hf_cache import (
    ModelCacheError,
    inspect_local_model_cache,
    is_offline_env,
)
from adaptiverag.common.types import Chunk
from adaptiverag.confidence.support import NLIScores, evaluate_support
from adaptiverag.retrieval.faiss_store import RetrievedChunk

if TYPE_CHECKING:
    from adaptiverag.common.config import AppConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LoadedNLIArtifacts:
    """Container returned by custom/injected NLI loaders in tests."""

    model: Any
    tokenizer: Any
    id2label: dict[int, str]
    model_name: str | None = None


@dataclass(frozen=True)
class NLIJudgment:
    """Support judgment for a proposed answer against evidence passages.

    Note: ``entailment``, ``contradiction``, and ``neutral`` are uncalibrated
    softmax scores (or heuristic bounds) unless post-hoc calibration is applied.
    """

    entailment: float
    contradiction: float
    neutral: float
    supported: bool
    judge_type: str
    model_name: str
    best_passage_index: int | None = None


def _resolve_nli_indices(id2label: dict[int, str]) -> tuple[int, int, int]:
    """Map model label strings dynamically to ``(entailment, contradiction, neutral)`` ids."""
    norm = {int(k): str(v).strip().lower() for k, v in id2label.items()}
    entail_idx = next((k for k, v in norm.items() if "entail" in v), None)
    contra_idx = next((k for k, v in norm.items() if "contradict" in v), None)
    neutral_idx = next((k for k, v in norm.items() if "neutral" in v), None)
    if entail_idx is None or contra_idx is None or neutral_idx is None:
        raise ValueError(f"Could not resolve NLI labels from id2label={id2label}.")
    return entail_idx, contra_idx, neutral_idx


class ExternalNLIJudge:
    """Lazy-loaded CPU NLI cross-encoder judge (e.g. ``nli-deberta-v3-xsmall``)."""

    def __init__(
        self,
        model_name: str = "cross-encoder/nli-deberta-v3-xsmall",
        *,
        device: str = "cpu",
        max_length: int = 512,
        entailment_threshold: float = 0.50,
        contradiction_threshold: float = 0.50,
        cache_dir: Path | None = None,
        local_files_only: bool = False,
        model_loader: Callable[[str], LoadedNLIArtifacts] | None = None,
    ) -> None:
        if device != "cpu":
            raise ValueError(f"ExternalNLIJudge supports CPU-only inference; got '{device}'.")
        if max_length <= 0:
            raise ValueError("max_length must be positive.")

        self.model_name = model_name
        self.device = device
        self.max_length = max_length
        self.entailment_threshold = entailment_threshold
        self.contradiction_threshold = contradiction_threshold
        self.cache_dir = cache_dir
        self.local_files_only = local_files_only
        self._model_loader = model_loader

        self._model: Any = None
        self._tokenizer: Any = None
        self._label_indices: tuple[int, int, int] | None = None

    @classmethod
    def from_config(
        cls,
        config: AppConfig,
        *,
        local_files_only: bool = False,
        model_loader: Callable[[str], LoadedNLIArtifacts] | None = None,
    ) -> ExternalNLIJudge:
        """Construct ``ExternalNLIJudge`` from ``AppConfig`` without loading weights."""
        return cls(
            model_name=config.confidence.nli_model,
            device=config.generation.device,
            cache_dir=config.paths.model_cache,
            local_files_only=local_files_only,
            model_loader=model_loader,
        )

    @property
    def is_loaded(self) -> bool:
        """Return ``True`` when NLI weights and tokenizer are resident in RAM."""
        return self._model is not None and self._tokenizer is not None

    def load(self) -> None:
        """Load the NLI model lazily, using local cache detection and offline checks."""
        if self.is_loaded:
            return

        if self._model_loader is not None:
            artifacts = self._model_loader(self.model_name)
            self._model = artifacts.model
            self._tokenizer = artifacts.tokenizer
            self._label_indices = _resolve_nli_indices(artifacts.id2label)
            return

        offline = self.local_files_only or is_offline_env()
        inspection = inspect_local_model_cache(
            self.model_name,
            cache_dir=self.cache_dir,
            require_sentence_transformer=False,
        )
        if inspection.status != "complete":
            if offline:
                raise ModelCacheError(
                    f"Offline mode enabled and NLI model '{self.model_name}' is "
                    f"{inspection.status}: {inspection.reason} "
                    "Incomplete downloads were preserved and not deleted."
                )
            if inspection.status == "incomplete":
                logger.warning(
                    "Detected incomplete local cache for NLI model '%s'; attempting online resume (%s).",
                    self.model_name,
                    inspection.reason,
                )

        use_local_only = offline or inspection.status == "complete"

        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        cache_str: str | None = None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            cache_str = str(self.cache_dir)

        logger.info(
            "Loading ExternalNLIJudge model=%s device=%s cache=%s local_files_only=%s",
            self.model_name,
            self.device,
            cache_str,
            use_local_only,
        )
        tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            cache_dir=cache_str,
            local_files_only=use_local_only,
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            cache_dir=cache_str,
            low_cpu_mem_usage=True,
            local_files_only=use_local_only,
        )
        model.to("cpu")
        model.eval()
        id2label = getattr(model.config, "id2label", None) or {
            0: "contradiction",
            1: "entailment",
            2: "neutral",
        }
        self._label_indices = _resolve_nli_indices(id2label)
        self._model = model
        self._tokenizer = tokenizer

    def unload(self) -> None:
        """Release NLI model and tokenizer references and run garbage collection."""
        had_state = self._model is not None or self._tokenizer is not None
        self._model = None
        self._tokenizer = None
        self._label_indices = None
        if had_state:
            logger.info("Unloaded ExternalNLIJudge: %s", self.model_name)
            gc.collect()

    def score_pair(self, premise: str, hypothesis: str) -> NLIScores:
        """Compute uncalibrated softmax NLI scores for ``(premise, hypothesis)``."""
        self.load()
        assert self._label_indices is not None

        import torch

        encoded = self._tokenizer(
            premise,
            hypothesis,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
            padding=True,
        )
        encoded_cpu = {
            k: v.to("cpu") if hasattr(v, "to") else v for k, v in encoded.items()
        }
        with torch.inference_mode():
            outputs = self._model(**encoded_cpu)
            logits = outputs.logits[0]
            probs = torch.softmax(logits, dim=-1).tolist()

        ent_idx, con_idx, neu_idx = self._label_indices
        return NLIScores(
            entailment=float(probs[ent_idx]),
            contradiction=float(probs[con_idx]),
            neutral=float(probs[neu_idx]),
        )

    def judge_against_evidence(
        self,
        question: str,
        answer: str,
        passages: Sequence[str],
    ) -> NLIJudgment:
        """Evaluate ``answer`` against ``passages`` and return support/contradiction verdict."""
        del question
        if not passages or not answer.strip():
            return NLIJudgment(
                entailment=0.0,
                contradiction=0.0,
                neutral=1.0,
                supported=False,
                judge_type="nli_cross_encoder",
                model_name=self.model_name,
                best_passage_index=None,
            )

        best_ent = -1.0
        max_con = -1.0
        best_ent_scores: NLIScores | None = None
        best_con_scores: NLIScores | None = None
        best_ent_idx: int | None = None
        best_con_idx: int | None = None

        for idx, passage in enumerate(passages):
            if not passage.strip():
                continue
            scores = self.score_pair(premise=passage, hypothesis=answer)
            if scores.contradiction > max_con:
                max_con = scores.contradiction
                best_con_scores = scores
                best_con_idx = idx
            if scores.entailment > best_ent:
                best_ent = scores.entailment
                best_ent_scores = scores
                best_ent_idx = idx

        if best_ent_scores is None:
            return NLIJudgment(
                entailment=0.0,
                contradiction=0.0,
                neutral=1.0,
                supported=False,
                judge_type="nli_cross_encoder",
                model_name=self.model_name,
                best_passage_index=None,
            )

        # Report scores from a single decisive passage so (ent, con, neu) stay on one simplex.
        if best_con_scores is not None and max_con >= self.contradiction_threshold:
            chosen_scores = best_con_scores
            chosen_idx = best_con_idx
            supported = False
        else:
            chosen_scores = best_ent_scores
            chosen_idx = best_ent_idx
            supported = (
                chosen_scores.entailment >= self.entailment_threshold
                and max_con < self.contradiction_threshold
            )

        return NLIJudgment(
            entailment=chosen_scores.entailment,
            contradiction=chosen_scores.contradiction,
            neutral=chosen_scores.neutral,
            supported=supported,
            judge_type="nli_cross_encoder",
            model_name=self.model_name,
            best_passage_index=chosen_idx,
        )


class HeuristicNLIJudge:
    """Lightweight CPU fallback judge using lexical/numeric/polarity support."""

    def __init__(self, support_threshold: float = 0.50) -> None:
        self.support_threshold = support_threshold

    def unload(self) -> None:
        """No-op for interface parity with ``ExternalNLIJudge``."""
        return None

    def judge_against_evidence(
        self,
        question: str,
        answer: str,
        passages: Sequence[str],
    ) -> NLIJudgment:
        """Evaluate ``answer`` against ``passages`` using ``evaluate_support``."""
        if not passages or not answer.strip():
            return NLIJudgment(
                entailment=0.0,
                contradiction=0.0,
                neutral=1.0,
                supported=False,
                judge_type="heuristic_fallback",
                model_name="heuristic_support",
                best_passage_index=None,
            )

        retrieved = [
            RetrievedChunk(
                chunk=Chunk(chunk_id=f"ev_{i}", text=text, source="judge"),
                score=1.0,
                rank=i + 1,
            )
            for i, text in enumerate(passages)
            if text.strip()
        ]
        assessment = evaluate_support(question=question, answer=answer, retrieved=retrieved)
        supported = (
            not assessment.answer_claims_insufficient
            and not assessment.contradiction_detected
            and assessment.score >= self.support_threshold
        )
        neutral = max(0.0, 1.0 - max(assessment.score, assessment.contradiction_score))
        return NLIJudgment(
            entailment=assessment.score,
            contradiction=assessment.contradiction_score,
            neutral=neutral,
            supported=supported,
            judge_type="heuristic_fallback",
            model_name="heuristic_support",
            best_passage_index=0 if retrieved else None,
        )
