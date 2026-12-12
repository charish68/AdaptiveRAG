# AdaptiveRAG

Confidence-aware Retrieval-Augmented Generation for studying selective abstention and unsupported answers on CPU-local hardware.

AdaptiveRAG evaluates retrieved evidence **before** and **after** candidate generation to route each query to one of three explicit actions:

- **`ANSWER`** — retrieved evidence passes relevance, support, and contradiction checks.
- **`RETRIEVE_MORE`** — one expanded retrieval round (`top_k=5` → `retrieve_more_k=10`) is attempted.
- **`ABSTAIN`** — evidence remains insufficient or contradictory, so the system abstains rather than emitting an unsupported answer.

> **Scope note:** Jeong, Baek, Cho, Hwang, and Park (*Adaptive-RAG*, NAACL 2024) route by *query complexity*. This project routes by **evidence sufficiency** and evaluates how well lightweight confidence gating trades coverage for abstention on mixed answerable/unanswerable SQuAD 2.0 queries.

---

## Project Status

| Phase | Scope | State |
| --- | --- | --- |
| 1 | Scaffold, YAML config, logging, seeding, types | **Completed** |
| 2 | PDF/TXT ingestion, cleaning, word chunking | **Completed** |
| 3 | Lazy SentenceTransformer embeddings & FAISS `IndexFlatIP` retrieval | **Completed** |
| 4 | Local CPU LLM (`Qwen/Qwen2.5-0.5B-Instruct`), `DirectLLM` & `BaselineRAG` | **Completed & Verified** |
| 5 | Pre-/post-generation confidence signals & adaptive controller | **Completed & Unit-Tested** |
| 6 | SQuAD 2.0 split isolation, metrics & sequential `ExternalNLIJudge` | **Completed & Audited** |
| 7 | Validation replay calibration, confirmatory `n=200` suite, ablations & plots | **Completed & Audited (`confirmatory_200`)** |
| 8 | Streamlit demonstration interface | **Not started (deferred)** |
| 9 | Research report, submission checklist & audit documentation | **Completed** |

---

## Architecture

```text
Question
  │
  ▼
DenseRetriever (all-MiniLM-L6-v2 + FAISS IndexFlatIP, top_k=5)
  │
  ▼
Pre-Generation Relevance Gate (top1, mean, margin, question-term coverage)
  ├── relevance < abstain_thresh ──────────────────────────────► ABSTAIN
  ├── abstain_thresh <= relevance < answer_thresh (round 0) ───► RETRIEVE_MORE (k=10)
  └── relevance >= answer_thresh ──► LocalLLM (Qwen2.5-0.5B-Instruct, float32)
                                        │
                                        ▼
                                 Post-Generation Support & Contradiction Gate
                                   ├── contradiction / self-abstention / support < thresh ─► RETRIEVE_MORE or ABSTAIN
                                   └── sufficient support ────────────────────────────────► ANSWER
```

- **Sequential RAM management (`<= 3.44 GB` peak RSS):** `EmbeddingEncoder` and `LocalLLM` (`dtype="float32"`) unload before `ExternalNLIJudge` (`cross-encoder/nli-deberta-v3-xsmall`) loads for post-hoc support evaluation.
- **No paid APIs:** All embeddings, generation, and NLI scoring run locally on CPU with offline cache detection (`--offline` / `local_files_only=True`).

---

## Hardware & Environment

Verified on Windows 11 (12th Gen Intel Core i5-1240P, 16 GB RAM, CPU-only, Python 3.12.10):

- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (`90.87 MB`)
- **Generator:** `Qwen/Qwen2.5-0.5B-Instruct` (`988.10 MB`, locked `float32`, `temperature=0.0`, `max_new_tokens=128`, `seed=42`)
- **NLI Judge:** `cross-encoder/nli-deberta-v3-xsmall` (`283.35 MB`, uncalibrated softmax output)

---

## Installation & Offline Setup

From PowerShell at the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -U pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-deps --no-build-isolation -e .
```

Verify environment and cache local Hugging Face weights into `models/`:

```powershell
.\.venv\Scripts\python.exe scripts\check_env.py
.\.venv\Scripts\python.exe scripts\prepare_models.py
```

---

## Running Tests & Reproducing Experiments

### 1. Run Unit Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v tests
```
All `63` tests pass offline using deterministic mocks/caches.

### 2. Run Exploratory Smoke or Confirmatory Benchmark
- **Exploratory smoke (`n=20`, excludes the 11 reserved confirmatory articles):**
```powershell
.\.venv\Scripts\python.exe -u scripts\run_experiments.py --sample-size 20 --run-name smoke_20_verified --split-mode exploratory --offline
```
- **Confirmatory benchmark (`n=200`: `100` validation / `100` confirmatory holdout, frozen thresholds fit on validation only):**
```powershell
.\.venv\Scripts\python.exe -u scripts\run_experiments.py --sample-size 200 --run-name confirmatory_200 --split-mode confirmatory --offline
```
*(Existing completed outputs under `experiments/results/confirmatory_200/` are preserved by default unless `--overwrite` is passed.)*

---

## Audited Benchmark Results (`confirmatory_200`)

Evaluated on an internal article-grouped partition of SQuAD 2.0 `dev-v2.0.json` (`100` validation QAs across 18 articles; `100` confirmatory QAs across 11 disjoint reserved articles; 50% answerable / 50% unanswerable; `0` errors).

### Main Confirmatory Comparison (`article_index`, `n=100`)

| Arm | Coverage | Answerable Coverage | False Abstain | Answerable F1 | Selective F1 | Unanswerable Handling | Unsupported Overall (`Answered`) | Median Latency | Mean Latency |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `direct_llm` | 1.00 | 1.00 | 0.00 | 0.0552 | 0.0276 | 0.00 | N/A (`none`) | 3.80s | 4.88s |
| `conventional_rag` | 0.95 | 0.94 | 0.06 | 0.2113 | 0.1112 | 0.04 | 0.83 (`0.8737`) | 5.31s | 159.75s* |
| `adaptiverag` | 0.40 | 0.42 | 0.58 | 0.1207 | 0.1509 | 0.62 | 0.32 (`0.8000`) | 11.80s | 15.06s |

*\*`conventional_rag` confirmatory mean latency (`159.75s`) and `ablation_no_relevance_gate` validation mean (`62.60s`) include Windows host sleep/hibernation intervals captured by `time.perf_counter()`. Median latencies (`5.31s` and `4.97s`) reflect active per-query CPU runtime.*

### Secondary Sensitivity (`gold_plus_distractors`, `n=100`, `194` chunks)

| Arm | Coverage | Answerable F1 | Selective F1 | Unanswerable Handling | Unsupported Overall (`Answered`) | Median Latency | Mean Latency |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `conventional_rag` | 0.94 | 0.2740 | 0.1457 | 0.08 | 0.85 (`0.9043`) | 18.58s | 19.91s |
| `adaptiverag` | 0.39 | 0.1602 | 0.2054 | 0.72 | 0.32 (`0.8205`) | 4.23s | 6.94s |

### Key Takeaways & Limitations
- **Selective abstention, not universal dominance:** `AdaptiveRAG` reduced overall unsupported outputs (`0.32` vs `0.83`) and improved unanswerable abstention (`0.62` vs `0.04`), but abstained on `58%` of answerable questions (`answerable_f1` dropped from `0.2113` to `0.1207`) and still had `80%` unsupported outputs among answered queries (`19` unanswerables + `13` answerables).
- **Full analysis, tables & plots:** See [research/report.md](research/report.md), tracked summary tables ([comparison_table.csv](research/tables/comparison_table.csv), [ablation_table.csv](research/tables/ablation_table.csv)), and figures under `research/figures/`:
  - [Coverage vs. Unsupported Risk](research/figures/coverage_vs_unsupported_risk.png)
  - [Ablation Comparison](research/figures/ablation_comparison.png)
  - [Retrieval Recall & Precision@k](research/figures/retrieval_recall_precision_at_k.png)

![Coverage vs. Unsupported Risk](research/figures/coverage_vs_unsupported_risk.png)

![Ablation Comparison](research/figures/ablation_comparison.png)

---

## Repository Layout

```text
src/adaptiverag/     Modular package (common, ingestion, embeddings, retrieval, generation, confidence, adaptive, evaluation)
configs/             default.yaml and experiment.yaml
scripts/             check_env.py, prepare_models.py, smoke_phase4.py, smoke_phase6.py, run_experiments.py
tests/               63 pytest unit & integration tests
research/            report.md, figures/ (tracked PNG plots), tables/ (tracked CSV/JSON summaries)
experiments/         reserved_confirmatory_holdout.json and gitignored results/
data/ & models/      Gitignored dataset cache, FAISS artifacts, and local HF weights
```

## License & Attribution
- Code in this repository is licensed under the MIT License (`LICENSE`).
- SQuAD 2.0 (Rajpurkar, Jia, and Liang, ACL 2018) is distributed under CC BY-SA 4.0; model weights retain their respective Hugging Face model licenses.
