# AdaptiveRAG Submission Checklist

Last verified: 2026-12-13

## 1. Reproducibility & Environment
- [x] Deterministic global seeding configured (`seed: 42` in `configs/default.yaml` & `configs/experiment.yaml`).
- [x] Generation precision locked to `dtype="float32"` across all controlled arms (`14/14` `LocalLLM` loads verified in `confirmatory_200`).
- [x] Offline local Hugging Face cache verified for all 3 models (`all-MiniLM-L6-v2`, `Qwen/Qwen2.5-0.5B-Instruct`, `cross-encoder/nli-deberta-v3-xsmall`).
- [x] Reproducibility manifest saved at `experiments/results/confirmatory_200/reproducibility.json` (software versions, model IDs, thresholds, split metadata).

## 2. Research Integrity & Split Isolation
- [x] Official SQuAD 2.0 `dev-v2.0.json` (`11,873` QAs, `35` articles) partitioned into 3 disjoint article groups: `18` validation, `6` quarantined exploratory (`5` sampled in `smoke_20_verified`), and `11` reserved confirmatory (`experiments/reserved_confirmatory_holdout.json`).
- [x] Verified `0` article or `question_id` overlap between validation/exploratory and confirmatory holdout.
- [x] Validation threshold calibration (`coverage >= 0.45`, `constrained_optimum`) fit exclusively on validation traces (`calibration/validation_traces.jsonl`) before freezing thresholds (`calibration/frozen_config.json`).
- [x] Confirmatory holdout (`n=100`, 50 answerable / 50 unanswerable) evaluated once with frozen thresholds; never used for tuning.
- [x] `DirectLLM` evaluated without oracle gold-context NLI leakage (`evidence_source="none"`, `unsupported=None`).
- [x] Limitations honestly documented: selective abstention trade-off (`coverage=0.40`, `false_abstention_rate=0.58`, `unsupported_among_answered=0.80`), internal dev-split holdout caveat, `ablation_nli_gate` judge circularity, and Windows sleep latency outliers (`median` reported alongside `mean`).

## 3. Preserved Artifacts
- [x] `experiments/results/confirmatory_200/tables/{comparison,ablation}_table.{csv,json}`
- [x] `experiments/results/confirmatory_200/calibration/{validation_traces.jsonl,calibration_grid.csv,selected_thresholds.json,frozen_config.json}`
- [x] `experiments/results/confirmatory_200/arms/{validation,ablations,held_out_test,sensitivity_gold_plus_distractors}/*/records.{jsonl,csv}` & `summary.json` (`0` metric mismatches, `0` runtime errors)
- [x] `experiments/results/confirmatory_200/plots/{coverage_vs_unsupported_risk,ablation_comparison,retrieval_recall_precision_at_k}.png`
- [x] `experiments/results/confirmatory_200/error_analysis.{md,json}`
- [x] Exploratory runs preserved separately (`experiments/results/smoke_20/EXPLORATORY_NOTICE.md`, `experiments/results/smoke_20_verified/`).

## 4. Documentation & Testing
- [x] `research/report.md` written directly from audited `confirmatory_200` data.
- [x] `README.md` updated with architecture, installation, offline setup, reproduction commands, benchmark tables, and plot links.
- [x] `PROGRESS.md` updated with Phases 1–7 & 9 completed, Phase 8 (`Streamlit`) explicitly marked `Not started (deferred)`.
- [x] Full unit & integration test suite (`pytest -v tests`) passes (`63/63`) after all documentation edits.

## 5. Remaining Optional Work (If Desired Before Submission)
- [ ] Phase 8: Implement Streamlit demonstration app (`app/`) and install `streamlit>=1.36` (currently deferred).
- [ ] Commit final changes to Git (working tree currently has uncommitted edits).
