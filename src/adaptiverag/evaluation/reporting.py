"""Tables, reproducibility metadata, matplotlib plots, and error analysis."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict
import importlib
import json
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from adaptiverag.common.config import AppConfig
from adaptiverag.evaluation.calibration import CalibrationResult
from adaptiverag.evaluation.experiments import ArmRunResult, ExperimentSuiteResult


def _arm_to_table_row(arm: ArmRunResult) -> dict[str, Any]:
    m = arm.metrics
    return {
        "experiment_id": arm.experiment_id,
        "split": arm.split,
        "corpus_mode": arm.corpus_mode,
        "total_examples": m.total_examples,
        "ok_examples": m.ok_examples,
        "error_count": m.error_count,
        "answerable_count": m.answerable_count,
        "answerable_answered_count": m.answerable_answered_count,
        "unanswerable_count": m.unanswerable_count,
        "answered_count": m.answered_count,
        "judged_answered_count": m.judged_answered_count,
        "judged_applicable_count": m.judged_applicable_count,
        "coverage": round(m.coverage, 4),
        "answerable_coverage": round(m.answerable_coverage, 4),
        "false_abstention_rate": round(m.false_abstention_rate, 4),
        "unanswerable_abstention_rate": round(m.unanswerable_abstention_rate, 4),
        "abstention_rate": round(m.abstention_rate, 4),
        "exact_match": round(m.exact_match, 4),
        "token_f1": round(m.token_f1, 4),
        "answerable_em": round(m.answerable_em, 4),
        "answerable_f1": round(m.answerable_f1, 4),
        "selective_em": round(m.selective_em, 4),
        "selective_f1": round(m.selective_f1, 4),
        "unanswerable_handling_rate": round(m.unanswerable_handling_rate, 4),
        "unsupported_rate_among_answered": (
            round(m.unsupported_rate_among_answered, 4)
            if m.unsupported_rate_among_answered is not None
            else None
        ),
        "unsupported_rate_overall": (
            round(m.unsupported_rate_overall, 4)
            if m.unsupported_rate_overall is not None
            else None
        ),
        "recall_at_1": round(m.retrieval_recall_at_k.get(1, 0.0), 4),
        "recall_at_3": round(m.retrieval_recall_at_k.get(3, 0.0), 4),
        "recall_at_5": round(m.retrieval_recall_at_k.get(5, 0.0), 4),
        "precision_at_1": round(m.retrieval_precision_at_k.get(1, 0.0), 4),
        "precision_at_3": round(m.retrieval_precision_at_k.get(3, 0.0), 4),
        "precision_at_5": round(m.retrieval_precision_at_k.get(5, 0.0), 4),
        "mean_retrieval_attempts": round(m.mean_retrieval_attempts, 3),
        "mean_llm_calls": round(m.mean_llm_calls, 3),
        "mean_retrieval_latency_s": round(m.mean_retrieval_latency_s, 4),
        "mean_generation_latency_s": round(m.mean_generation_latency_s, 4),
        "mean_total_latency_s": round(m.mean_total_latency_s, 4),
        "peak_rss_mb": m.peak_rss_mb,
        "note": arm.note,
    }


def save_tables(suite: ExperimentSuiteResult) -> dict[str, Path]:
    """Write comparison, ablation, and sensitivity summary CSV/JSON tables."""
    tables_dir = suite.run_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    comparison_rows = [
        _arm_to_table_row(arm)
        for arm in (*suite.validation_arms, *suite.test_arms, *suite.sensitivity_arms)
    ]
    comp_df = pd.DataFrame(comparison_rows)
    comp_csv = tables_dir / "comparison_table.csv"
    comp_json = tables_dir / "comparison_table.json"
    comp_df.to_csv(comp_csv, index=False)
    comp_json.write_text(json.dumps(comparison_rows, indent=2), encoding="utf-8")

    # Include primary validation adaptiverag row first in ablation table as reference.
    ref_adaptive = [a for a in suite.validation_arms if a.experiment_id == "adaptiverag"]
    ablation_rows = [_arm_to_table_row(arm) for arm in (*ref_adaptive, *suite.ablation_arms)]
    abl_df = pd.DataFrame(ablation_rows)
    abl_csv = tables_dir / "ablation_table.csv"
    abl_json = tables_dir / "ablation_table.json"
    abl_df.to_csv(abl_csv, index=False)
    abl_json.write_text(json.dumps(ablation_rows, indent=2), encoding="utf-8")

    return {
        "comparison_csv": comp_csv,
        "comparison_json": comp_json,
        "ablation_csv": abl_csv,
        "ablation_json": abl_json,
    }


def _package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for mod_name in (
        "numpy",
        "pandas",
        "matplotlib",
        "sklearn",
        "torch",
        "transformers",
        "sentence_transformers",
        "faiss",
        "pypdf",
        "yaml",
        "pytest",
    ):
        try:
            mod = importlib.import_module(mod_name)
            versions[mod_name] = str(getattr(mod, "__version__", "unknown"))
        except ImportError:
            versions[mod_name] = "not_installed"
    return versions


def _git_status_info(repo_root: Path) -> dict[str, Any]:
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=5,
        )
        status = subprocess.run(
            ["git", "status", "--short"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return {
            "commit": head.stdout.strip() if head.returncode == 0 else None,
            "dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
        }
    except Exception:
        return {"commit": None, "dirty": None}


def save_reproducibility_manifest(
    suite: ExperimentSuiteResult,
    config: AppConfig,
) -> Path:
    """Save software, seed, model, threshold, and dataset split provenance."""
    repo_root = Path(__file__).resolve().parents[3]
    payload = {
        "seed": config.seed,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "package_versions": _package_versions(),
        "git": _git_status_info(repo_root),
        "models": {
            "embedding_model": config.embedding.model_name,
            "generation_model": config.generation.model_name,
            "fallback_generation_model": config.generation.fallback_model_name,
            "nli_judge_model": config.confidence.nli_model,
            "device": config.generation.device,
            "generation_dtype": "float32",
            "temperature": config.generation.temperature,
            "max_new_tokens": config.generation.max_new_tokens,
        },
        "retrieval": asdict(config.retrieval),
        "adaptive": asdict(config.adaptive),
        "calibration_status": suite.calibration.calibration_status,
        "calibration_constraint_satisfied": suite.calibration.constraint_satisfied,
        "calibration_max_grid_coverage": suite.calibration.max_grid_coverage,
        "selected_rejection_breakdown": suite.calibration.selected_rejection_breakdown,
        "selected_thresholds": asdict(suite.calibration.selected),
        "calibration_objective": suite.calibration.objective_formula,
        "calibration_min_coverage": suite.calibration.min_coverage,
        "replay_limitations": list(suite.calibration.replay_limitations),
        "primary_dataset_split": suite.primary_bundle_meta,
        "sensitivity_dataset_split": suite.sensitivity_bundle_meta,
        "test_split_caveat": (
            "Held-out test split is an internal article-grouped partition of official "
            "SQuAD 2.0 dev-v2.0.json, not the hidden CodaLab official test set."
        ),
    }
    out_path = suite.run_dir / "reproducibility.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path


def generate_plots(suite: ExperimentSuiteResult) -> dict[str, Path]:
    """Generate calibration risk-coverage, ablation, and retrieval plots."""
    plots_dir = suite.run_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    cal: CalibrationResult = suite.calibration

    # 1) Coverage vs Unsupported Risk across validation calibration grid.
    fig, ax = plt.subplots(figsize=(7, 4.5))
    covs = [c.coverage for c in cal.grid]
    risks = [c.unsupported_rate_overall for c in cal.grid]
    objs = [c.objective_score for c in cal.grid]
    scatter = ax.scatter(covs, risks, c=objs, cmap="viridis", s=55, alpha=0.85, edgecolors="black", linewidths=0.5)
    ax.scatter(
        [cal.selected.coverage],
        [cal.selected.unsupported_rate_overall],
        color="red",
        marker="*",
        s=220,
        zorder=5,
        label=(
            f"Selected (rel_abs={cal.selected.relevance_abstain_threshold}, "
            f"rel_ans={cal.selected.relevance_answer_threshold}, "
            f"sup_ans={cal.selected.support_answer_threshold})"
        ),
    )
    ax.axvline(cal.min_coverage, color="gray", linestyle="--", linewidth=1.2, label=f"Min coverage ({cal.min_coverage:.2f})")
    fig.colorbar(scatter, ax=ax, label="Validation Objective")
    ax.set_xlabel("Coverage (Answered / Total)")
    ax.set_ylabel("Unsupported Answer Rate (Overall)")
    ax.set_title("Validation Calibration: Coverage vs. Unsupported Risk")
    ax.set_xlim(-0.02, 1.05)
    ax.set_ylim(-0.02, 1.05)
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    cov_plot = plots_dir / "coverage_vs_unsupported_risk.png"
    fig.savefig(cov_plot, dpi=150)
    plt.close(fig)

    # 2) Ablation Comparison Bar Chart.
    ref_adaptive = [a for a in suite.validation_arms if a.experiment_id == "adaptiverag"]
    abl_list = [*ref_adaptive, *suite.ablation_arms]
    if abl_list:
        fig, ax = plt.subplots(figsize=(9, 4.8))
        labels = [a.experiment_id.replace("ablation_", "no_") if "no_" in a.experiment_id else a.experiment_id for a in abl_list]
        x = list(range(len(abl_list)))
        width = 0.20
        metrics_series = [
            ("Coverage", [a.metrics.coverage for a in abl_list]),
            ("Unans. Handling", [a.metrics.unanswerable_handling_rate for a in abl_list]),
            ("Ans. F1", [a.metrics.answerable_f1 for a in abl_list]),
            ("Unsup. (Overall)", [a.metrics.unsupported_rate_overall or 0.0 for a in abl_list]),
        ]
        for idx, (name, vals) in enumerate(metrics_series):
            offsets = [pos + (idx - 1.5) * width for pos in x]
            ax.bar(offsets, vals, width=width, label=name)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
        ax.set_ylim(0.0, 1.08)
        ax.set_ylabel("Rate / Score")
        ax.set_title("Validation Ablation Study")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(loc="upper right", fontsize=8)
        fig.tight_layout()
        abl_plot = plots_dir / "ablation_comparison.png"
        fig.savefig(abl_plot, dpi=150)
        plt.close(fig)
    else:
        abl_plot = plots_dir / "ablation_comparison.png"

    # 3) Retrieval Recall@k / Precision@k comparing primary vs sensitivity corpus.
    fig, ax = plt.subplots(figsize=(7, 4.5))
    primary_rag = next((a for a in suite.test_arms if a.experiment_id == "conventional_rag"), None)
    sens_rag = next((a for a in suite.sensitivity_arms if a.experiment_id == "conventional_rag"), None)
    ks = sorted((primary_rag.metrics.retrieval_recall_at_k if primary_rag else {1: 0.0, 3: 0.0, 5: 0.0}).keys())
    if primary_rag is not None:
        ax.plot(ks, [primary_rag.metrics.retrieval_recall_at_k[k] for k in ks], marker="o", label=f"Recall@k ({suite.primary_corpus_mode})")
        ax.plot(ks, [primary_rag.metrics.retrieval_precision_at_k[k] for k in ks], marker="s", linestyle="--", label=f"Precision@k ({suite.primary_corpus_mode})")
    if sens_rag is not None:
        ax.plot(ks, [sens_rag.metrics.retrieval_recall_at_k[k] for k in ks], marker="^", label=f"Recall@k ({suite.sensitivity_corpus_mode})")
        ax.plot(ks, [sens_rag.metrics.retrieval_precision_at_k[k] for k in ks], marker="d", linestyle=":", label=f"Precision@k ({suite.sensitivity_corpus_mode})")
    ax.set_xticks(ks)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("k")
    ax.set_ylabel("Score")
    ax.set_title("Held-Out Test Retrieval: article_index vs. gold_plus_distractors")
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    ret_plot = plots_dir / "retrieval_recall_precision_at_k.png"
    fig.savefig(ret_plot, dpi=150)
    plt.close(fig)

    return {
        "coverage_vs_unsupported_risk": cov_plot,
        "ablation_comparison": abl_plot,
        "retrieval_recall_precision_at_k": ret_plot,
    }


def generate_error_analysis(suite: ExperimentSuiteResult, max_per_category: int = 5) -> tuple[Path, Path]:
    """Extract representative failures from measured held-out test records."""
    test_by_arm = {arm.experiment_id: {r["question_id"]: r for r in arm.records} for arm in suite.test_arms}
    rag_rows = test_by_arm.get("conventional_rag", {})
    adap_rows = test_by_arm.get("adaptiverag", {})

    false_abstentions: list[dict[str, Any]] = []
    missed_unanswerables: list[dict[str, Any]] = []
    retrieval_misses: list[dict[str, Any]] = []
    unsupported_rag_answers: list[dict[str, Any]] = []

    for qid, row in adap_rows.items():
        rag_row = rag_rows.get(qid, {})
        summary_entry = {
            "question_id": qid,
            "title": row["title"],
            "question": row["question"],
            "is_impossible": row["is_impossible"],
            "gold_answers": row["gold_answers"],
            "gold_context_id": row["gold_context_id"],
            "adaptiverag_decision": row["decision_history"],
            "adaptiverag_answer": row["answer"],
            "conventional_rag_answer": rag_row.get("answer", ""),
            "nli_entailment": row.get("nli_entailment"),
            "nli_contradiction": row.get("nli_contradiction"),
            "top_retrieved_ids": row.get("retrieved_chunk_ids", [])[:5],
        }
        if (not row["is_impossible"]) and row.get("abstained") and len(false_abstentions) < max_per_category:
            false_abstentions.append(summary_entry)
        if row["is_impossible"] and (not row.get("abstained")) and len(missed_unanswerables) < max_per_category:
            missed_unanswerables.append(summary_entry)
        if (
            (not row["is_impossible"])
            and row.get("recall_at_k", {}).get("5", 1.0) == 0.0
            and len(retrieval_misses) < max_per_category
        ):
            retrieval_misses.append(summary_entry)
        if (not row.get("abstained")) and row.get("unsupported") is True and len(unsupported_rag_answers) < max_per_category:
            unsupported_rag_answers.append(summary_entry)

    payload = {
        "split": "held_out_test",
        "corpus_mode": suite.primary_corpus_mode,
        "categories": {
            "false_abstentions_on_answerable": false_abstentions,
            "missed_unanswerable_questions": missed_unanswerables,
            "retrieval_misses_at_5": retrieval_misses,
            "unsupported_adaptiverag_answers": unsupported_rag_answers,
        },
    }
    json_path = suite.run_dir / "error_analysis.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Held-Out Error Analysis",
        "",
        f"Split: `{suite.primary_corpus_mode}` (internal held-out partition of official SQuAD 2.0 `dev-v2.0.json`).",
        "",
    ]
    for title, items in (
        ("False Abstentions on Answerable Questions", false_abstentions),
        ("Missed Unanswerable Questions (AdaptiveRAG Answered)", missed_unanswerables),
        ("Retrieval Misses (`Recall@5 == 0.0`)", retrieval_misses),
        ("Unsupported AdaptiveRAG Answers", unsupported_rag_answers),
    ):
        lines.append(f"## {title} ({len(items)} shown)")
        if not items:
            lines.append("None observed in this split.\n")
            continue
        for item in items:
            lines.append(
                f"- **{item['question_id']}** ({item['title']}, `impossible={item['is_impossible']}`): "
                f"Q: *{item['question']}* | Gold: `{item['gold_answers']}` | "
                f"Decision: `{item['adaptiverag_decision']}` | "
                f"AdaptiveRAG: `{item['adaptiverag_answer'][:140]}` | "
                f"ConventionalRAG: `{str(item['conventional_rag_answer'])[:140]}`"
            )
        lines.append("")

    md_path = suite.run_dir / "error_analysis.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path, json_path


def write_suite_reports(suite: ExperimentSuiteResult, config: AppConfig) -> dict[str, Any]:
    """Generate all Phase 7 tables, manifest, plots, and error analysis artifacts."""
    tables = save_tables(suite)
    manifest = save_reproducibility_manifest(suite, config)
    plots = generate_plots(suite)
    err_md, err_json = generate_error_analysis(suite)
    return {
        "tables": {k: str(v) for k, v in tables.items()},
        "reproducibility": str(manifest),
        "plots": {k: str(v) for k, v in plots.items()},
        "error_analysis": {"md": str(err_md), "json": str(err_json)},
    }
