"""CLI runner for Phase 7 calibration, comparison, ablations, and held-out test."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from adaptiverag.common.config import load_config
from adaptiverag.common.logging_utils import configure_logging
from adaptiverag.evaluation.experiments import run_experiment_suite
from adaptiverag.evaluation.reporting import write_suite_reports


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Phase 7 AdaptiveRAG experiments.")
    parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Total SQuAD 2.0 dev subset size (defaults to config.evaluation.smoke_size).",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Subdirectory name under experiments/results/ (defaults to smoke_<n> or run_<n>).",
    )
    parser.add_argument(
        "--primary-corpus",
        type=str,
        default="article_index",
        choices=("article_index", "gold_plus_distractors"),
    )
    parser.add_argument(
        "--sensitivity-corpus",
        type=str,
        default="gold_plus_distractors",
        choices=("gold_plus_distractors", "article_index", "none"),
    )
    parser.add_argument("--min-coverage", type=float, default=0.45)
    parser.add_argument(
        "--split-mode",
        type=str,
        default="exploratory",
        choices=("exploratory", "confirmatory", "standard"),
        help=(
            "exploratory excludes the 11 reserved confirmatory holdout articles; "
            "confirmatory uses only the 11 reserved confirmatory holdout articles."
        ),
    )
    parser.add_argument("--offline", action="store_true", help="Require local cached files only.")
    parser.add_argument("--overwrite", action="store_true", help="Re-run and overwrite checkpoints.")
    args = parser.parse_args(argv)

    config = load_config(override_path=Path("configs/experiment.yaml"))
    configure_logging(level="INFO")

    size = args.sample_size if args.sample_size is not None else config.evaluation.smoke_size
    run_name = args.run_name or (f"smoke_{size}" if size <= 40 else f"run_{size}")
    run_dir = config.paths.results_dir / run_name
    sens_mode = None if args.sensitivity_corpus == "none" else args.sensitivity_corpus

    allowed_test_titles: set[str] | None = None
    test_split_label = "held_out_test_internal_squad_v2_dev"
    holdout_manifest_path = Path("experiments/reserved_confirmatory_holdout.json")
    if args.split_mode in {"exploratory", "confirmatory"} and holdout_manifest_path.is_file():
        manifest = json.loads(holdout_manifest_path.read_text(encoding="utf-8"))
        if args.split_mode == "exploratory":
            allowed_test_titles = set(manifest["exploratory_dev_test_articles"])
            test_split_label = "exploratory_test_internal_squad_v2_dev"
        else:
            allowed_test_titles = set(manifest["reserved_confirmatory_articles"])
            test_split_label = "confirmatory_held_out_test_internal_squad_v2_dev"

    suite = run_experiment_suite(
        config=config,
        run_dir=run_dir,
        sample_size=size,
        primary_corpus_mode=args.primary_corpus,
        sensitivity_corpus_mode=sens_mode,
        min_coverage=args.min_coverage,
        offline=args.offline,
        overwrite=args.overwrite,
        allowed_test_titles=allowed_test_titles,
        test_split_label=test_split_label,
    )
    report_paths = write_suite_reports(suite, config)

    summary = {
        "run_dir": str(suite.run_dir),
        "sample_size": suite.sample_size,
        "split_mode": args.split_mode,
        "calibration_status": suite.calibration.calibration_status,
        "constraint_satisfied": suite.calibration.constraint_satisfied,
        "max_grid_coverage": suite.calibration.max_grid_coverage,
        "selected_rejection_breakdown": suite.calibration.selected_rejection_breakdown,
        "selected_thresholds": asdict(suite.calibration.selected),
        "validation": [asdict(a.metrics) for a in suite.validation_arms],
        "ablations": [asdict(a.metrics) for a in suite.ablation_arms],
        "held_out_test": [asdict(a.metrics) for a in suite.test_arms],
        "sensitivity": [asdict(a.metrics) for a in suite.sensitivity_arms],
        "reports": report_paths,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
