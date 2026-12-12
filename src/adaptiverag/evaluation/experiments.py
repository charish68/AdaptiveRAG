"""Controlled comparison, ablation, sensitivity, and held-out test orchestration."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
import json
import logging
from pathlib import Path
from typing import Any

from adaptiverag.adaptive import AdaptiveRAG
from adaptiverag.common.config import AppConfig
from adaptiverag.common.hf_cache import inspect_local_model_cache
from adaptiverag.common.seed import set_global_seed
from adaptiverag.confidence import EvidenceEvaluator, EvidenceGateConfig, SupportWeights
from adaptiverag.embeddings import EmbeddingEncoder
from adaptiverag.evaluation.calibration import (
    DEFAULT_REL_ABSTAIN_GRID,
    DEFAULT_REL_ANSWER_GRID,
    DEFAULT_SUP_ANSWER_GRID,
    CalibrationResult,
    ValidationExampleTrace,
    calibrate_thresholds,
    collect_validation_traces,
    save_calibration_outputs,
)
from adaptiverag.evaluation.dataset import (
    SquadDatasetBundle,
    SquadExample,
    build_evaluation_splits,
    download_squad_v2,
    load_dataset_bundle,
    parse_squad_v2,
    save_dataset_bundle,
)
from adaptiverag.evaluation.metrics import AggregateMetrics
from adaptiverag.evaluation.nli_judge import ExternalNLIJudge, HeuristicNLIJudge
from adaptiverag.evaluation.runner import (
    EvidenceJudge,
    evaluate_system,
    save_records_csv,
    save_records_jsonl,
    save_summary_json,
)
from adaptiverag.generation import BaselineRAG, DirectLLM, LocalLLM
from adaptiverag.retrieval import DenseRetriever

logger = logging.getLogger(__name__)

HELD_OUT_SPLIT_LABEL = "held_out_test_internal_squad_v2_dev"


@dataclass(frozen=True)
class ArmRunResult:
    """Outputs and provenance for a single evaluated experimental arm."""

    experiment_id: str
    split: str
    corpus_mode: str
    records: list[dict[str, Any]]
    metrics: AggregateMetrics
    note: str = ""
    resumed_from_checkpoint: bool = False


@dataclass(frozen=True)
class ExperimentSuiteResult:
    """Complete artifacts produced across calibration, validation, ablations, and test."""

    run_dir: Path
    sample_size: int
    primary_corpus_mode: str
    sensitivity_corpus_mode: str | None
    calibration: CalibrationResult
    validation_arms: tuple[ArmRunResult, ...]
    ablation_arms: tuple[ArmRunResult, ...]
    test_arms: tuple[ArmRunResult, ...]
    sensitivity_arms: tuple[ArmRunResult, ...]
    primary_bundle_meta: dict[str, Any]
    sensitivity_bundle_meta: dict[str, Any] | None


def _load_records_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _load_summary_metrics(path: Path) -> AggregateMetrics:
    payload = json.loads(path.read_text(encoding="utf-8"))
    row = payload[0] if isinstance(payload, list) else payload
    return AggregateMetrics(
        **{
            **row,
            "retrieval_recall_at_k": {int(k): float(v) for k, v in row["retrieval_recall_at_k"].items()},
            "retrieval_precision_at_k": {int(k): float(v) for k, v in row["retrieval_precision_at_k"].items()},
        }
    )


def run_or_load_arm(
    *,
    arm_dir: Path,
    experiment_id: str,
    split: str,
    corpus_mode: str,
    examples: Sequence[SquadExample],
    system: DirectLLM | BaselineRAG | AdaptiveRAG,
    judge: EvidenceJudge,
    k_values: Sequence[int],
    seed: int,
    overwrite: bool = False,
    note: str = "",
) -> ArmRunResult:
    """Execute one arm or load its completed checkpoint when ``overwrite=False``."""
    jsonl_path = arm_dir / "records.jsonl"
    csv_path = arm_dir / "records.csv"
    summary_path = arm_dir / "summary.json"

    if not overwrite and jsonl_path.is_file() and summary_path.is_file():
        logger.info("Resuming completed arm from checkpoint: %s (%s)", experiment_id, arm_dir)
        return ArmRunResult(
            experiment_id=experiment_id,
            split=split,
            corpus_mode=corpus_mode,
            records=_load_records_jsonl(jsonl_path),
            metrics=_load_summary_metrics(summary_path),
            note=note,
            resumed_from_checkpoint=True,
        )

    records, metrics = evaluate_system(
        experiment_id=experiment_id,
        split=split,
        examples=examples,
        system=system,
        judge=judge,
        k_values=k_values,
        seed=seed,
        unload_before_judge=True,
    )
    save_records_jsonl(records, jsonl_path)
    save_records_csv(records, csv_path)
    save_summary_json([metrics], summary_path)
    return ArmRunResult(
        experiment_id=experiment_id,
        split=split,
        corpus_mode=corpus_mode,
        records=records,
        metrics=metrics,
        note=note,
        resumed_from_checkpoint=False,
    )


def prepare_split_bundle(
    *,
    config: AppConfig,
    sample_size: int,
    corpus_mode: str,
    bundle_dir: Path,
    offline: bool = False,
    overwrite: bool = False,
    allowed_test_titles: set[str] | frozenset[str] | None = None,
) -> SquadDatasetBundle:
    """Load or deterministically create a split-isolated SQuAD 2.0 bundle."""
    manifest = bundle_dir / "squad_v2_bundle.json"
    if manifest.is_file() and not overwrite:
        loaded = load_dataset_bundle(manifest)
        loaded_test_titles = {ex.title for ex in loaded.test}
        titles_ok = allowed_test_titles is None or loaded_test_titles.issubset(set(allowed_test_titles))
        if (
            loaded.metadata.corpus_mode == corpus_mode
            and (loaded.metadata.validation_count + loaded.metadata.test_count) == sample_size
            and loaded.validation_corpus_chunks
            and loaded.test_corpus_chunks
            and titles_ok
        ):
            return loaded

    raw_path = download_squad_v2(
        config.paths.raw_dir,
        split="dev",
        local_files_only=offline,
    )
    examples, chunks, version = parse_squad_v2(raw_path)
    bundle = build_evaluation_splits(
        examples,
        chunks,
        raw_file=str(raw_path),
        version=version,
        seed=config.seed,
        val_fraction=config.evaluation.val_fraction,
        sample_size=sample_size,
        corpus_mode=corpus_mode,
        n_distractors=config.evaluation.n_distractors,
        allowed_test_titles=allowed_test_titles,
    )
    save_dataset_bundle(bundle, bundle_dir)
    return bundle


def _build_retriever(
    *,
    chunks: Sequence[Any],
    config: AppConfig,
    encoder: EmbeddingEncoder,
) -> DenseRetriever:
    retriever = DenseRetriever.from_config(chunks=chunks, config=config, encoder=encoder)
    encoder.unload()
    return retriever


def run_experiment_suite(
    *,
    config: AppConfig,
    run_dir: Path,
    sample_size: int,
    primary_corpus_mode: str = "article_index",
    sensitivity_corpus_mode: str | None = "gold_plus_distractors",
    min_coverage: float = 0.45,
    relevance_answer_grid: Sequence[float] = DEFAULT_REL_ANSWER_GRID,
    relevance_abstain_grid: Sequence[float] = DEFAULT_REL_ABSTAIN_GRID,
    support_answer_grid: Sequence[float] = DEFAULT_SUP_ANSWER_GRID,
    max_input_tokens: int = 1280,
    max_context_chars: int = 2500,
    offline: bool = False,
    overwrite: bool = False,
    allowed_test_titles: set[str] | frozenset[str] | None = None,
    test_split_label: str = HELD_OUT_SPLIT_LABEL,
    encoder: EmbeddingEncoder | None = None,
    llm: LocalLLM | None = None,
    judge: EvidenceJudge | None = None,
    nli_ablation_scorer: Any | None = None,
) -> ExperimentSuiteResult:
    """Execute calibration, validation comparison, ablations, held-out test, and sensitivity."""
    set_global_seed(config.seed)
    target_dir = run_dir.resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    active_encoder = encoder or EmbeddingEncoder.from_config(config, local_files_only=offline)
    # Lock float32 across all controlled arms so RAM fluctuations never alter precision.
    active_llm = llm or LocalLLM.from_config(
        config,
        max_input_tokens=max_input_tokens,
        dtype="float32",
        timeout_seconds=90.0,
        allow_fallback=False,
        local_files_only=offline,
    )

    if judge is not None:
        active_judge: EvidenceJudge = judge
    else:
        nli_cache = inspect_local_model_cache(
            config.confidence.nli_model,
            cache_dir=config.paths.model_cache,
        )
        if nli_cache.status == "complete":
            active_judge = ExternalNLIJudge.from_config(config, local_files_only=True)
        elif offline:
            active_judge = HeuristicNLIJudge()
        else:
            active_judge = ExternalNLIJudge.from_config(config, local_files_only=False)

    # Prepare primary (article_index) bundle — validation and test are strictly disjoint.
    primary_bundle = prepare_split_bundle(
        config=config,
        sample_size=sample_size,
        corpus_mode=primary_corpus_mode,
        bundle_dir=target_dir / "bundles" / primary_corpus_mode,
        offline=offline,
        overwrite=overwrite,
        allowed_test_titles=allowed_test_titles,
    )

    val_retriever = _build_retriever(
        chunks=primary_bundle.validation_corpus_chunks or primary_bundle.corpus_chunks,
        config=config,
        encoder=active_encoder,
    )

    # Stage 1: Validation-only trace capture and threshold calibration.
    cal_dir = target_dir / "calibration"
    traces: list[ValidationExampleTrace] = collect_validation_traces(
        validation_examples=primary_bundle.validation,
        retriever=val_retriever,
        llm=active_llm,
        judge=active_judge,
        trace_path=cal_dir / "validation_traces.jsonl",
        initial_k=config.retrieval.top_k,
        retrieve_more_k=config.retrieval.retrieve_more_k,
        max_context_chars=max_context_chars,
        seed=config.seed,
        overwrite=overwrite,
    )
    calibration = calibrate_thresholds(
        traces,
        min_coverage=min_coverage,
        relevance_answer_grid=relevance_answer_grid,
        relevance_abstain_grid=relevance_abstain_grid,
        support_answer_grid=support_answer_grid,
        max_retrieve_rounds=config.adaptive.max_retrieve_rounds,
        k_values=config.evaluation.k_values,
    )
    save_calibration_outputs(calibration, cal_dir)

    # Freeze thresholds strictly from validation calibration before running comparison/test.
    frozen_gate = EvidenceGateConfig(
        relevance_answer_threshold=calibration.selected.relevance_answer_threshold,
        relevance_abstain_threshold=calibration.selected.relevance_abstain_threshold,
        support_answer_threshold=calibration.selected.support_answer_threshold,
        support_abstain_threshold=min(0.25, calibration.selected.support_answer_threshold),
    )
    frozen_payload = {
        "seed": config.seed,
        "primary_corpus_mode": primary_corpus_mode,
        "generation_dtype": getattr(active_llm, "dtype", "float32"),
        "calibration_status": calibration.calibration_status,
        "constraint_satisfied": calibration.constraint_satisfied,
        "max_retrieve_rounds": config.adaptive.max_retrieve_rounds,
        "top_k": config.retrieval.top_k,
        "retrieve_more_k": config.retrieval.retrieve_more_k,
        "frozen_gate": asdict(frozen_gate),
    }
    (cal_dir / "frozen_config.json").write_text(
        json.dumps(frozen_payload, indent=2),
        encoding="utf-8",
    )

    # Stage 2: Controlled validation comparison (primary corpus).
    val_specs = (
        ("direct_llm", DirectLLM.from_config(config, llm=active_llm), "Question-only baseline; no retrieved evidence."),
        (
            "conventional_rag",
            BaselineRAG.from_config(
                config,
                retriever=val_retriever,
                llm=active_llm,
                max_context_chars=max_context_chars,
                unload_encoder_before_generation=False,
            ),
            "Always answers from top-k retrieved chunks.",
        ),
        (
            "adaptiverag",
            AdaptiveRAG.from_config(
                config,
                retriever=val_retriever,
                llm=active_llm,
                evaluator=EvidenceEvaluator(frozen_gate),
                max_context_chars=max_context_chars,
                unload_encoder_before_generation=False,
            ),
            "Primary AdaptiveRAG with validation-calibrated heuristic gate.",
        ),
    )
    validation_arms = tuple(
        run_or_load_arm(
            arm_dir=target_dir / "arms" / "validation" / arm_id,
            experiment_id=arm_id,
            split="validation",
            corpus_mode=primary_corpus_mode,
            examples=primary_bundle.validation,
            system=system,
            judge=active_judge,
            k_values=config.evaluation.k_values,
            seed=config.seed,
            overwrite=overwrite,
            note=note,
        )
        for arm_id, system, note in val_specs
    )

    # Stage 2B: Controlled validation ablations.
    nli_gate_scorer = nli_ablation_scorer
    if nli_gate_scorer is None and isinstance(active_judge, ExternalNLIJudge):
        nli_gate_scorer = active_judge

    ablation_configs: list[tuple[str, EvidenceGateConfig, int, Any, str]] = [
        (
            "ablation_no_relevance_gate",
            replace(frozen_gate, use_relevance_signal=False),
            config.adaptive.max_retrieve_rounds,
            None,
            "Disables pre-generation relevance gate.",
        ),
        (
            "ablation_no_support_gate",
            replace(frozen_gate, use_support_signal=False),
            config.adaptive.max_retrieve_rounds,
            None,
            "Disables post-generation support threshold gate (contradiction check active).",
        ),
        (
            "ablation_no_retrieve_more",
            frozen_gate,
            0,
            None,
            "Disables RETRIEVE_MORE expansion (max_retrieve_rounds=0).",
        ),
        (
            "ablation_no_abstention",
            replace(frozen_gate, allow_abstention=False),
            config.adaptive.max_retrieve_rounds,
            None,
            "Disables abstention; always emits candidate answer after retrieval.",
        ),
    ]
    if nli_gate_scorer is not None:
        ablation_configs.append(
            (
                "ablation_nli_gate",
                replace(
                    frozen_gate,
                    support_weights=SupportWeights(
                        novel_answer_support=0.35,
                        answer_term_coverage=0.15,
                        numeric_consistency=0.15,
                        nli_entailment=0.35,
                    ),
                ),
                config.adaptive.max_retrieve_rounds,
                nli_gate_scorer,
                (
                    "Exploratory NLI-assisted controller gate. CAVEAT: shares the same "
                    "NLI model family with ExternalNLIJudge (judge-controller circularity)."
                ),
            )
        )

    ablation_arms: list[ArmRunResult] = []
    for abl_id, abl_gate, max_rounds, gate_nli, note in ablation_configs:
        abl_eval = EvidenceEvaluator(abl_gate, nli_scorer=gate_nli)
        abl_system = AdaptiveRAG(
            retriever=val_retriever,
            llm=active_llm,
            evaluator=abl_eval,
            initial_k=config.retrieval.top_k,
            retrieve_more_k=config.retrieval.retrieve_more_k,
            max_retrieve_rounds=max_rounds,
            max_context_chars=max_context_chars,
            unload_encoder_before_generation=False,
            seed=config.seed,
        )
        ablation_arms.append(
            run_or_load_arm(
                arm_dir=target_dir / "arms" / "ablations" / abl_id,
                experiment_id=abl_id,
                split="validation",
                corpus_mode=primary_corpus_mode,
                examples=primary_bundle.validation,
                system=abl_system,
                judge=active_judge,
                k_values=config.evaluation.k_values,
                seed=config.seed,
                overwrite=overwrite,
                note=note,
            )
        )

    # Stage 3: Frozen held-out test evaluation (article_index, untouched test split).
    test_retriever = _build_retriever(
        chunks=primary_bundle.test_corpus_chunks or primary_bundle.corpus_chunks,
        config=config,
        encoder=active_encoder,
    )
    test_specs = (
        ("direct_llm", DirectLLM.from_config(config, llm=active_llm), "Held-out test DirectLLM baseline."),
        (
            "conventional_rag",
            BaselineRAG.from_config(
                config,
                retriever=test_retriever,
                llm=active_llm,
                max_context_chars=max_context_chars,
                unload_encoder_before_generation=False,
            ),
            "Held-out test ConventionalRAG baseline.",
        ),
        (
            "adaptiverag",
            AdaptiveRAG.from_config(
                config,
                retriever=test_retriever,
                llm=active_llm,
                evaluator=EvidenceEvaluator(frozen_gate),
                max_context_chars=max_context_chars,
                unload_encoder_before_generation=False,
            ),
            "Held-out test AdaptiveRAG with frozen validation thresholds.",
        ),
    )
    test_arms = tuple(
        run_or_load_arm(
            arm_dir=target_dir / "arms" / "held_out_test" / arm_id,
            experiment_id=arm_id,
            split=test_split_label,
            corpus_mode=primary_corpus_mode,
            examples=primary_bundle.test,
            system=system,
            judge=active_judge,
            k_values=config.evaluation.k_values,
            seed=config.seed,
            overwrite=overwrite,
            note=note,
        )
        for arm_id, system, note in test_specs
    )

    # Stage 4: Optional secondary sensitivity experiment (gold_plus_distractors).
    sensitivity_arms: list[ArmRunResult] = []
    sensitivity_meta: dict[str, Any] | None = None
    if sensitivity_corpus_mode:
        sens_bundle = prepare_split_bundle(
            config=config,
            sample_size=sample_size,
            corpus_mode=sensitivity_corpus_mode,
            bundle_dir=target_dir / "bundles" / sensitivity_corpus_mode,
            offline=offline,
            overwrite=overwrite,
            allowed_test_titles=allowed_test_titles,
        )
        sensitivity_meta = asdict(sens_bundle.metadata)
        sens_retriever = _build_retriever(
            chunks=sens_bundle.test_corpus_chunks or sens_bundle.corpus_chunks,
            config=config,
            encoder=active_encoder,
        )
        sens_specs = (
            (
                "conventional_rag",
                BaselineRAG.from_config(
                    config,
                    retriever=sens_retriever,
                    llm=active_llm,
                    max_context_chars=max_context_chars,
                    unload_encoder_before_generation=False,
                ),
                "Sensitivity check on gold_plus_distractors corpus.",
            ),
            (
                "adaptiverag",
                AdaptiveRAG.from_config(
                    config,
                    retriever=sens_retriever,
                    llm=active_llm,
                    evaluator=EvidenceEvaluator(frozen_gate),
                    max_context_chars=max_context_chars,
                    unload_encoder_before_generation=False,
                ),
                "Sensitivity check on gold_plus_distractors corpus with frozen thresholds.",
            ),
        )
        for arm_id, system, note in sens_specs:
            sensitivity_arms.append(
                run_or_load_arm(
                    arm_dir=target_dir / "arms" / f"sensitivity_{sensitivity_corpus_mode}" / arm_id,
                    experiment_id=arm_id,
                    split=f"{test_split_label}_sensitivity",
                    corpus_mode=sensitivity_corpus_mode,
                    examples=sens_bundle.test,
                    system=system,
                    judge=active_judge,
                    k_values=config.evaluation.k_values,
                    seed=config.seed,
                    overwrite=overwrite,
                    note=note,
                )
            )

    return ExperimentSuiteResult(
        run_dir=target_dir,
        sample_size=sample_size,
        primary_corpus_mode=primary_corpus_mode,
        sensitivity_corpus_mode=sensitivity_corpus_mode,
        calibration=calibration,
        validation_arms=validation_arms,
        ablation_arms=tuple(ablation_arms),
        test_arms=test_arms,
        sensitivity_arms=tuple(sensitivity_arms),
        primary_bundle_meta=asdict(primary_bundle.metadata),
        sensitivity_bundle_meta=sensitivity_meta,
    )
