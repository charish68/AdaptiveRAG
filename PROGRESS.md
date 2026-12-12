# AdaptiveRAG Progress Report

Last updated: 2026-12-13

## Phase Status

| Phase | Scope | Status | Key Modules |
| --- | --- | --- | --- |
| 1 | Scaffold, config, logging, seeding, types | **Completed** | `src/adaptiverag/common/` |
| 2 | PDF/TXT ingestion, cleaning, word chunking | **Completed** | `src/adaptiverag/ingestion/` |
| 3 | Lazy SentenceTransformer encoder & FAISS retrieval | **Completed** | `src/adaptiverag/embeddings/`, `src/adaptiverag/retrieval/` |
| 4 | Local CPU LLM, Direct LLM & Baseline RAG | **Completed & Verified** | `src/adaptiverag/generation/`, `scripts/prepare_models.py`, `scripts/smoke_phase4.py` |
| 5 | Confidence features, threshold calibration & adaptive gate | **Implemented & Unit-Tested** | `src/adaptiverag/confidence/`, `src/adaptiverag/adaptive/` |
| 6 | SQuAD 2.0 dataset loader, metrics, NLI judge & audit | **Completed & Approved** | `src/adaptiverag/evaluation/`, `scripts/smoke_phase6.py` |
| 7 | Experiment runner, threshold calibration, ablations, CSV/JSON tables & plots | **Completed (`confirmatory_200` Verified)** | `src/adaptiverag/evaluation/{calibration,experiments,reporting}.py`, `scripts/run_experiments.py` |
| 8 | Streamlit demonstration interface | **Not started (deferred)** | `app/` (`streamlit` not yet installed) |
| 9 | Research documentation, README, audit & submission checklist | **Completed** | `research/report.md`, `README.md`, `SUBMISSION_CHECKLIST.md` |

---

## Environment & Dependency Verification

- **Python**: `3.12.10` in `.venv` (`D:\Projects\AdaptiveRAG\.venv\Scripts\python.exe`)
- **Editable package**: `adaptiverag==0.1.0` installed via `pip install --no-deps --no-build-isolation -e .`
- **Installed Phase 1–7 stack**: `pyyaml==6.0.4`, `pytest==9.2.0`, `setuptools==84.2.1`, `pypdf==7.3.1`, `numpy==2.5.5`, `scipy==1.18.1`, `scikit-learn==1.10.0`, `pandas==3.1.2`, `matplotlib==3.11.2`, `torch==2.15.0+cpu`, `transformers==5.27.0`, `sentence-transformers==6.3.0`, `faiss-cpu==1.16.1`.
- **Deferred packages (for Phase 8)**: `streamlit>=1.36`.
- **Cached pretrained models (`models/`)**:
  - `sentence-transformers/all-MiniLM-L6-v2` (`model.safetensors`: `90.87 MB`)
  - `Qwen/Qwen2.5-0.5B-Instruct` (`model.safetensors`: `988.10 MB`)
  - `cross-encoder/nli-deberta-v3-xsmall` (`model.safetensors`: `283.35 MB`)

---

## Phase 6 Architecture & Methodology

### Dataset & Split Design (`src/adaptiverag/evaluation/dataset.py`)
- **Source**: Official SQuAD 2.0 development file (`https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json`, cached once at `data/raw/dev-v2.0.json`, `11,873` questions across `35` Wikipedia articles).
- **Important label boundary**: The official SQuAD 2.0 test set is private on CodaLab. Therefore `validation` and `test` in `SquadDatasetBundle` are **internal article-grouped splits of the official development set** (`val_fraction=0.5`, `seed=42`, disjoint article titles so zero contexts overlap between validation and held-out test).
- **Split-isolated corpora**: `build_evaluation_splits` constructs `validation_corpus_chunks` (validation gold contexts + distractors excluding test articles) and `test_corpus_chunks` (test gold contexts + distractors excluding validation articles), preventing test-article context leakage during validation tuning.
- **Smoke manifest**: Saved at `data/processed/smoke/squad_v2_bundle.json` (`10` validation / `10` test examples, balanced 50% answerable / 50% unanswerable). Only `4` validation examples were used in the Phase 6 smoke run; the held-out test split remains untouched.

### Metrics (`src/adaptiverag/evaluation/metrics.py`)
- **Exact Match & Token F1**: Standard SQuAD normalization (`lowercase`, punctuation/article removal, whitespace collapse). On `is_impossible=True`, EM and F1 equal `1.0` iff the system abstains (`abstained=True` or abstention phrase); on `is_impossible=False`, abstention scores `0.0`.
- **Unanswerable Handling & Abstention Rate**: Fraction of `is_impossible=True` examples abstained (`unanswerable_handling_rate`) and overall abstention fraction (`abstention_rate`).
- **Unsupported Answer Rate**: Computed over non-abstained answers (`unsupported_rate_among_answered`, denominator `answered_count`) and over all successful examples (`unsupported_rate_overall`, denominator `ok_examples`) for retrieval-based arms (`evidence_source="retrieved_evidence"`). For `DirectLLM` (`evidence_source="none"`), `unsupported` and `nli_*` remain `None` (no silent oracle gold-context usage); optional gold-context checks are strictly isolated under `oracle_*` diagnostic fields (`include_oracle_diagnostic=True`).
- **Retrieval Metrics**: `recall@k` and `precision@k` (`k in (1, 3, 5)`) are evaluated against the exact `example.context_id` (paragraph-level, NOT article title) on answerable examples.
- **Failure Recording**: Per-sample exceptions are recorded with `status="error"` and `error_message` instead of being silently dropped.

### External NLI Judge (`src/adaptiverag/evaluation/nli_judge.py`)
- Uses `cross-encoder/nli-deberta-v3-xsmall` (`283.35 MB`, CPU-only, lazy load, `unload()` + `gc.collect()`, offline cache detection, dynamic `id2label` mapping `{0: contradiction, 1: entailment, 2: neutral}`).
- Scores `(premise=passage, hypothesis=answer)` solely against retrieved passages actually supplied to `ConventionalRAG` and `AdaptiveRAG` (`evidence_source="retrieved_evidence"`). `DirectLLM` (`evidence_source="none"`) is not judged against oracle gold evidence unless `include_oracle_diagnostic=True` is explicitly requested into separate `oracle_*` fields. Scores are **uncalibrated softmax outputs**, not calibrated probabilities.
- `HeuristicNLIJudge` remains available as a lightweight CPU fallback.

### Phase 6 Audit Findings & Fixes Applied
1. **Multi-passage NLI simplex bug (fixed)**: `judge_against_evidence` previously combined `best_scores.entailment`/`neutral` from one passage with `max_contradiction` from another passage (producing sums > 1.0). Fixed to report `(entailment, contradiction, neutral)` from the single decisive passage (contradicting passage if `max_con >= contradiction_threshold`, else highest-entailment passage).
2. **Validation/test distractor coupling (fixed)**: Added `validation_corpus_chunks` and `test_corpus_chunks` so validation distractors exclude test-split articles (and vice versa), and updated `smoke_phase6.py` to use `validation_corpus_chunks`.
3. **Redundant encoder reloads & judge latency logging (fixed)**: Added `judge_latency_s` per record in `runner.py`; switched `smoke_phase6.py` batch arms to `unload_encoder_before_generation=False` (keeping `90 MB` MiniLM loaded during a batch arm and unloading both encoder and LLM before `ExternalNLIJudge` loads), dropping mean retrieval latency from `0.269s` to `0.062s`.
4. **DirectLLM oracle isolation (fixed)**: Removed silent fallback to `example.context` when `retrieval_applicable=False` (`DirectLLM`), setting `evidence_source="none"`, `unsupported=None`, and `nli_*=None`; isolated optional gold-context checking into explicit `oracle_*` diagnostic fields (`include_oracle_diagnostic`).
5. **Known methodological limitations**:
   - `gold_plus_distractors` with `n_distractors=20` creates a small (~30–40 chunk) corpus where retrieval is artificially easy (`Recall@1 = 1.0` in smoke), motivating `article_index` or larger distractor ablations in Phase 7.
   - Generative sentence answers often achieve `EM=0.0` / low `token_f1` against short extractive SQuAD spans even when factually entailed (`nli_entailment=0.994`).
   - Reported `total_latency_s` includes cold model load on the first query of each arm, and `PeakWorkingSetSize` (`3467.4 MB` peak in single-process smoke) reflects monotonic OS working-set high-water mark across sequential PyTorch allocator arenas.

---

## Phase 7 Architecture & `smoke_20` Results

### Implemented Modules & CLI
- `src/adaptiverag/confidence/evaluator.py`: Added `allow_abstention: bool = True` to `EvidenceGateConfig` to support controlled `ablation_no_abstention`.
- `src/adaptiverag/evaluation/metrics.py`: Extended `AggregateMetrics` and `aggregate_records` with `answerable_answered_count`, `answerable_coverage`, `false_abstention_rate`, `unanswerable_abstention_rate`, `coverage`, `judged_answered_count`, and `judged_applicable_count`.
- `src/adaptiverag/evaluation/calibration.py`: Trace-independent round-0 (`top_k=5`) and round-1 (`retrieve_more_k=10`) validation capture (`validation_traces.jsonl`, resumable) and offline policy replay (`replay_policy_on_traces`, `calibrate_thresholds`) maximizing `unanswerable_handling_rate + answerable_f1 - unsupported_rate_overall` subject to `coverage >= 0.45` (tie-breaking on `answerable_coverage`, `selective_f1`, lower `unsupported_rate_among_answered`).
- `src/adaptiverag/evaluation/experiments.py`: Resumable suite orchestrator (`run_experiment_suite`, `run_or_load_arm`) running validation calibration -> frozen configuration -> validation comparison (`direct_llm`, `conventional_rag`, `adaptiverag`) -> 5 validation ablations -> internal held-out test (`held_out_test_internal_squad_v2_dev`) on primary `article_index` corpus -> `gold_plus_distractors` sensitivity check.
- `src/adaptiverag/evaluation/reporting.py`: Generates `tables/comparison_table.{csv,json}`, `tables/ablation_table.{csv,json}`, `reproducibility.json`, 3 matplotlib PNG plots (`plots/coverage_vs_unsupported_risk.png`, `plots/ablation_comparison.png`, `plots/retrieval_recall_precision_at_k.png`), and `error_analysis.{md,json}`.
- `scripts/run_experiments.py`: CLI entry point supporting `--sample-size`, `--run-name`, `--primary-corpus`, `--sensitivity-corpus`, `--min-coverage`, `--offline`, `--overwrite`.

### `smoke_20` (Exploratory Baseline) vs `smoke_20_verified` (Post-Audit)
- **`smoke_20` (marked exploratory in `experiments/results/smoke_20/EXPLORATORY_NOTICE.md`)**: Pre-fix run where false contradiction triggers on `Rhine` (`contradiction_score=0.634`, NLI entailment `0.994`) and `Southern_California` (`contradiction_score=0.673`, NLI entailment `0.907`) capped validation coverage at `0.40 < 0.45`, triggering unconstrained calibration fallback (`coverage=0.20`, `rel_ans=0.65`, `sup_ans=0.35`), and `dtype="auto"` briefly switched to `bfloat16` on one ablation.
- **Fixes applied (Stages 1–3)**:
  1. `src/adaptiverag/confidence/support.py`: `_detect_lexical_contradiction` now requires meaningful overlap (`overlap_ratio >= 0.35`), prevents weak background negations from overriding stronger same-polarity matches (`best_same_polarity_overlap >= 0.45`), and avoids flagging unrelated numeric tokens when answer numbers are confirmed in evidence; threshold `0.50` unchanged.
  2. `src/adaptiverag/evaluation/calibration.py`: Explicitly records `calibration_status` (`"constrained_optimum"` vs `"unconstrained_fallback_constraint_unsatisfied"`), `constraint_satisfied`, `max_grid_coverage`, `best_constrained`, `best_unconstrained`, and `selected_rejection_breakdown` separating `self_abstention`, `heuristic_contradiction_rejection`, `threshold_relevance_rejection`, and `threshold_support_rejection`.
  3. `src/adaptiverag/evaluation/experiments.py` & `dataset.py`: Locked `dtype="float32"` across all arms (`14/14` LLM loads in `smoke_20_verified` confirmed `dtype=float32`); added `experiments/reserved_confirmatory_holdout.json` reserving `11` untouched test-side articles (`3,661` examples) disjoint from all validation and exploratory test articles.
- **`smoke_20_verified` (`--sample-size 20 --run-name smoke_20_verified --split-mode exploratory --offline`)**:
  - **Calibration (`n=10` validation)**: `calibration_status="constrained_optimum"`, `constraint_satisfied=true`, `max_grid_coverage=0.80`; selected `rel_abs=0.15`, `rel_ans=0.35`, `sup_ans=0.65`; validation `coverage=0.70`, `answerable_coverage=0.80`, `false_abstention_rate=0.20`, `unanswerable_handling_rate=0.40`, `answerable_f1=0.0686`, `unsupported_overall=0.40`; rejection breakdown: `answered=7`, `self_abstention=2`, `heuristic_contradiction_rejection=0`, `threshold_relevance_rejection=0`, `threshold_support_rejection=1`.
  - **Exploratory test (`exploratory_test_internal_squad_v2_dev`, `article_index`, `n=10`, peak RSS `3496.5 MB`)**:
    - `direct_llm`: `coverage=1.0`, `answerable_f1=0.0993`, `unanswerable_handling=0.0`, `unsupported_overall=null`, `mean_total_latency=4.6312s`.
    - `conventional_rag`: `coverage=0.90`, `answerable_f1=0.0267`, `unanswerable_handling=0.20`, `unsupported_overall=0.80` (`8/10`, `0.8889` among answered), `mean_total_latency=3.8222s`.
    - `adaptiverag`: `coverage=0.70` (`answerable_coverage=0.80`, `false_abstention_rate=0.20`), `answerable_f1=0.0267`, `selective_f1=0.0190`, `unanswerable_handling=0.40`, `unsupported_overall=0.70` (`7/10`, `1.0` among answered), `mean_total_latency=5.0973s`.
  - **Reserved confirmatory holdout**: Untouched during `smoke_20_verified` (`0` examples accessed).
- **`confirmatory_200` (`--sample-size 200 --run-name confirmatory_200 --split-mode confirmatory --offline`)**:
  - **Preflight & split integrity**: `100` validation examples (`50` answerable, `50` unanswerable; `18` articles, `638` chunks) and `100` confirmatory examples (`50` answerable, `50` unanswerable; all `11` reserved confirmatory articles, `372` chunks; `0` overlap with validation or exploratory articles); `14/14` LLM loads confirmed `dtype=float32`; `0` errors across all arms; identical `100` question IDs across `direct_llm`, `conventional_rag`, and `adaptiverag`.
  - **Validation calibration (`n=100`)**: `calibration_status="constrained_optimum"`, `constraint_satisfied=true`, `max_grid_coverage=0.77`; frozen thresholds: `relevance_abstain=0.15`, `relevance_answer=0.55`, `support_answer=0.80`; validation `coverage=0.50`, `answerable_coverage=0.56`, `false_abstention_rate=0.44`, `unanswerable_handling_rate=0.56`, `answerable_f1=0.1454`, `unsupported_overall=0.45`; rejection breakdown: `answered=50`, `self_abstention=3`, `heuristic_contradiction_rejection=14`, `threshold_relevance_rejection=17`, `threshold_support_rejection=16`.
  - **Confirmatory held-out comparison (`confirmatory_held_out_test_internal_squad_v2_dev`, `article_index`, `n=100`, peak RSS `3442.9 MB`)**:
    - `direct_llm`: `coverage=1.0`, `answerable_f1=0.0552`, `unanswerable_handling=0.0`, `unsupported_overall=null` (`evidence_source="none"`), `mean_total_latency=4.8798s`.
    - `conventional_rag`: `coverage=0.95`, `answerable_coverage=0.94`, `answerable_f1=0.2113`, `selective_f1=0.1112`, `unanswerable_handling=0.04`, `unsupported_overall=0.83` (`83/100`), `unsupported_among_answered=0.8737` (`83/95`), `Recall@5=0.94`, `mean_total_latency=159.7487s` (wall-clock mean inflated by host sleep/hibernation during run).
    - `adaptiverag` (frozen): `coverage=0.40`, `answerable_coverage=0.42`, `false_abstention_rate=0.58`, `answerable_f1=0.1207`, `selective_f1=0.1509`, `unanswerable_handling=0.62`, `unsupported_overall=0.32` (`32/100`), `unsupported_among_answered=0.80` (`32/40`), `Recall@5=0.94`, `mean_total_latency=15.0581s`.
  - **Sensitivity (`gold_plus_distractors`, `n=100`, `194` total chunks)**: `conventional_rag` (`coverage=0.94`, `answerable_f1=0.2740`, `unanswerable_handling=0.08`, `unsupported_overall=0.85`, `unsupported_among_answered=0.9043`, `Recall@5=0.98`) vs `adaptiverag` (`coverage=0.39`, `answerable_coverage=0.50`, `answerable_f1=0.1602`, `selective_f1=0.2054`, `unanswerable_handling=0.72`, `unsupported_overall=0.32`, `unsupported_among_answered=0.8205`, `Recall@5=0.98`).
  - **Artifacts**: Saved under `experiments/results/confirmatory_200/` (`tables/{comparison,ablation}_table.{csv,json}`, `calibration/{validation_traces.jsonl,calibration_grid.csv,selected_thresholds.json,frozen_config.json}`, `arms/{validation,ablations,held_out_test,sensitivity_gold_plus_distractors}/`, `plots/*.png`, `error_analysis.{md,json}`, `reproducibility.json`).
- **Known caveats & audit verification**:
  1. Offline replay uses pre-cached `temperature=0.0` round-0/round-1 outputs and sums per-round timings rather than re-running live wall-clock generation across the 48 grid points.
  2. `ablation_nli_gate` shares `cross-encoder/nli-deberta-v3-xsmall` with `ExternalNLIJudge` (judge-controller circularity).
  3. Wall-clock latency on `confirmatory_200` (`conventional_rag` test mean `159.75s` vs median `5.31s`; `ablation_no_relevance_gate` mean `62.60s` vs median `4.97s`) includes Windows system sleep/hibernation intervals captured by `time.perf_counter()`.
  4. **Post-run audit (`2026-12-13`)**: Recomputing all aggregate metrics directly from `records.jsonl` across all 13 arms produced `0` mismatches; dataset article/question-ID disjointness (`18` validation / `5` exploratory / `11` confirmatory articles, `0` overlap) was verified. Full findings are documented in `research/report.md` and `SUBMISSION_CHECKLIST.md`.

---

## Test Results

### Full Pytest Suite
- **Command**: `Set-Location d:\Projects\AdaptiveRAG; d:\Projects\AdaptiveRAG\.venv\Scripts\python.exe -m pytest -v tests`
- **Outcome**: `63 passed in 12.20s`
  - `tests/test_adaptive_confidence.py`: 10 passed (includes `Rhine`, `Southern_California`, and genuine negation/date/number/entity contradiction regressions)
  - `tests/test_embeddings_retrieval.py`: 7 passed
  - `tests/test_evaluation.py`: 4 passed (includes NLI simplex, split-corpus isolation, DirectLLM evidence isolation, and `judge_latency_s` tests)
  - `tests/test_generation.py`: 7 passed
  - `tests/test_hf_cache.py`: 8 passed
  - `tests/test_ingestion.py`: 9 passed
  - `tests/test_phase7_experiments.py`: 3 passed (trace capture & resumability, constrained/unsatisfied calibration integrity & rejection breakdown, end-to-end suite + ablations + reports)
  - `tests/test_scaffold.py`: 15 passed

### Validation Smoke Run (`scripts/smoke_phase6.py --val-limit 4 --offline`)
- `4` validation examples (`2` answerable, `2` impossible), `0` errors, held-out test split untouched.
- Sequential execution verified (`Qwen` unloaded before `ExternalNLIJudge` loaded); peak process RSS `3467.4 MB`, end RSS `2386.2 MB`.
- Artifacts saved to `data/evaluation/smoke_phase6/{records.jsonl, records.csv, summary.json}`.
