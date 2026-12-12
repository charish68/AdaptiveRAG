# AdaptiveRAG: Confidence-Aware Evidence Gating for Selective Abstention in CPU-Local Retrieval-Augmented Generation

**Date:** 2026-12-13  
**Authoring Scope:** Phases 1–7 (Audited Confirmatory Benchmark, `confirmatory_200`)  
**Repository:** `AdaptiveRAG` (`seed=42`, offline CPU execution on `Qwen/Qwen2.5-0.5B-Instruct` + `all-MiniLM-L6-v2` + `cross-encoder/nli-deberta-v3-xsmall`)

---

## Abstract

Retrieval-Augmented Generation (RAG) reduces unsupported generation relative to question-only prompting when relevant passages are retrieved, yet conventional RAG pipelines still emit confident answers when retrieved passages do not answer the question or when a question is unanswerable. We implement and evaluate **AdaptiveRAG**, a CPU-compatible modular RAG pipeline that separates **retrieval relevance evaluation** from **answer-evidence support evaluation** to route queries into `ANSWER`, `RETRIEVE_MORE`, or `ABSTAIN`. Note the distinction from Jeong et al. (*Adaptive-RAG*, NAACL 2024), which routes by query complexity; our controller routes by **evidence sufficiency**.

On an internal article-grouped confirmatory holdout of SQuAD 2.0 (`n=100`, 50 answerable / 50 unanswerable across 11 held-out Wikipedia articles strictly disjoint from 18 validation articles and 5 exploratory articles), `AdaptiveRAG` with frozen validation-calibrated thresholds lowered overall unsupported answer rate from **`0.83` (`83/100`)** for `ConventionalRAG` to **`0.32` (`32/100`)** and raised unanswerable handling rate from **`0.04`** to **`0.62`**. However, this improvement came **strictly through selective abstention (`coverage=0.40`, `false_abstention_rate=0.58`)**: `answerable_f1` decreased from `0.2113` to `0.1207` (`selective_f1`: `0.1509` vs `0.1112`), and among non-abstained answers (`n=40`), `unsupported_rate_among_answered` remained high (`0.80` vs `0.8737`). Thus, `AdaptiveRAG` demonstrates a measurable precision–coverage trade-off for abstaining on unanswerable inputs rather than universal superiority over `ConventionalRAG` or elimination of hallucinations among answered outputs.

---

## 1. Research Objective & System Architecture

### 1.1 Hypothesis & Scope
We investigate whether an explicit two-stage evidence gate (`EvidenceEvaluator`) around a small local CPU LLM (`Qwen/Qwen2.5-0.5B-Instruct`, `float32`) can reduce overall unsupported answers on mixed answerable/unanswerable QA by selectively requesting expanded retrieval (`RETRIEVE_MORE`) or abstaining (`ABSTAIN`).

### 1.2 Pipeline Components
1. **Document Ingestion & Chunking (`src/adaptiverag/ingestion/`):** PDF/TXT extraction, text normalization, and overlapping word-window chunking with metadata preservation.
2. **Dense Embeddings & FAISS Retrieval (`src/adaptiverag/embeddings/`, `src/adaptiverag/retrieval/`):** Lazy-loaded `sentence-transformers/all-MiniLM-L6-v2` (`90.87 MB`, L2-normalized CPU embeddings) indexed with `faiss.IndexFlatIP`. Supports `top_k=5` initial retrieval and `retrieve_more_k=10` expansion.
3. **Local CPU Baselines (`src/adaptiverag/generation/`):**
   - `DirectLLM`: Question-only generation (`evidence_source="none"`).
   - `BaselineRAG` (`ConventionalRAG`): Top-`k` retrieval followed by evidence-grounded prompting.
   - All arms lock `Qwen/Qwen2.5-0.5B-Instruct` (`988.10 MB`, `dtype="float32"`, `temperature=0.0`, `do_sample=false`, `max_new_tokens=128`, `max_input_tokens=1280`, `seed=42`).
4. **Confidence Signals & Adaptive Controller (`src/adaptiverag/confidence/`, `src/adaptiverag/adaptive/`):**
   - **Pre-generation relevance (`evaluate_relevance`):** Combines `top1_similarity`, `mean_similarity`, `score_margin`, and `question_term_coverage` into a bounded score in `[0, 1]`.
   - **Post-generation support (`evaluate_support`):** Combines `novel_answer_support`, `answer_term_coverage`, `numeric_consistency`, self-abstention phrase detection (`contains_abstention_phrase`), and lexical polarity/numeric contradiction checking (`_detect_lexical_contradiction`).
   - **Decision policy:**
     - If `relevance < relevance_abstain_threshold` → `ABSTAIN`.
     - If `relevance_abstain_threshold <= relevance < relevance_answer_threshold` → `RETRIEVE_MORE` (up to `max_retrieve_rounds=1`) else `ABSTAIN`.
     - After generation, if `contradiction_detected` or `answer_claims_insufficient` or `support < support_answer_threshold` → `RETRIEVE_MORE` (if budget remains) else `ABSTAIN`; otherwise `ANSWER`.

---

## 2. Experimental Setup & Split Integrity

### 2.1 SQuAD 2.0 Article-Grouped Partitioning
All experiments use the official SQuAD 2.0 development set (`data/raw/dev-v2.0.json`, `11,873` QAs across `35` Wikipedia articles, balanced 50% answerable / 50% `is_impossible=True`). Because the official CodaLab test set is private, we constructed a strict **three-way article-disjoint partition** (`seed=42`, `val_fraction=0.5`):
- **Validation split (`18` articles):** `100` balanced QAs (`50` answerable, `50` impossible); validation corpus (`article_index`) contains `638` chunks.
- **Exploratory dev-test split (`5` articles sampled in `smoke_20_verified` from `6` quarantined articles):** Excluded from confirmatory evaluation.
- **Reserved confirmatory holdout (`11` articles, `3,661` total QAs):** `100` balanced QAs (`50` answerable, `50` impossible); confirmatory corpus (`article_index`) contains `372` chunks.
- **Verified zero leakage:** `validation ∩ confirmatory = ∅`, `exploratory ∩ confirmatory = ∅`, `0` overlapping `question_id`s, and identical `100` confirmatory `question_id`s across `direct_llm`, `conventional_rag`, `adaptiverag`, and `sensitivity_gold_plus_distractors`.

### 2.2 Evaluation Metrics & Judge Protocol
- **Exact Match (`EM`) & Token `F1`:** Standard SQuAD normalization. On `is_impossible=True`, `EM = F1 = 1.0` iff `abstained=True` (or abstention phrase); on `is_impossible=False`, abstention scores `0.0`.
- **Coverage & Abstention:** `coverage = answered / N`, `answerable_coverage = answerable_answered / N_answerable`, `false_abstention_rate = 1 - answerable_coverage`, `unanswerable_handling_rate = unanswerable_abstained / N_unanswerable`.
- **Selective F1:** Mean token F1 over non-abstained responses (`answered_count`).
- **External NLI Judge (`cross-encoder/nli-deberta-v3-xsmall`, `283.35 MB`):** Loaded sequentially **after** unloading `EmbeddingEncoder` and `LocalLLM` (`gc.collect()`). Evaluates `(premise=passage, hypothesis=answer)` **solely against the passages actually retrieved and supplied to generation** for `ConventionalRAG` and `AdaptiveRAG`. `DirectLLM` (`evidence_source="none"`) is never judged against oracle gold passages (`unsupported=None`). Reported NLI scores are uncalibrated softmax outputs.

---

## 3. Validation Threshold Calibration

Using trace-independent offline policy replay over cached round-0 (`top_k=5`) and round-1 (`retrieve_more_k=10`) validation traces (`calibration/validation_traces.jsonl`), we maximized:

$$\text{Objective} = \text{unanswerable\_handling\_rate} + \text{answerable\_f1} - \text{unsupported\_rate\_overall}$$

subject to `coverage >= 0.45`, breaking ties by higher `answerable_coverage`, higher `selective_f1`, and lower `unsupported_rate_among_answered`.

- **Status:** `constrained_optimum` (`constraint_satisfied=true`, `max_grid_coverage=0.77`).
- **Frozen Thresholds:** `relevance_abstain_threshold = 0.15`, `relevance_answer_threshold = 0.55`, `support_answer_threshold = 0.80` (best unconstrained point `0.15 / 0.65 / 0.80` had `coverage=0.33 < 0.45` and was rejected).
- **Validation Rejection Breakdown (`n=100`):** `answered=50`, `abstained=50` (`self_abstention=3`, `heuristic_contradiction_rejection=14`, `threshold_relevance_rejection=17`, `threshold_support_rejection=16`).
- **Offline Replay Limitations:** Replay evaluates deterministic (`temperature=0.0`) pre-cached round-0/round-1 responses and sums per-round latencies rather than re-running live wall-clock inference across the grid; live validation and confirmatory arms were subsequently executed end-to-end with frozen thresholds.

---

## 4. Audited Confirmatory Results (`confirmatory_200`)

All metrics below were independently verified against per-question `records.jsonl` across all 13 arms (`0` discrepancies, `0` runtime errors, `14/14` LLM loads confirmed `dtype=float32`, peak RSS `3442.9 MB`). Tracked machine-readable tables are archived in [comparison_table.csv](tables/comparison_table.csv) ([JSON](tables/comparison_table.json)) and [ablation_table.csv](tables/ablation_table.csv) ([JSON](tables/ablation_table.json)).

### 4.1 Main Comparison (`article_index`, `n=100` per split)

| Split | Arm | Coverage (`Ans Cov`) | False Abstain | Answerable F1 | Selective F1 | Unanswerable Handling | Unsupported Overall (`Among Answered`) | Recall@5 | Mean Latency | Median Latency |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Validation | `direct_llm` | 1.00 (1.00) | 0.00 | 0.0662 | 0.0331 | 0.00 | N/A (`none`) | 0.00 | 5.16s | 3.90s |
| Validation | `conventional_rag` | 0.96 (1.00) | 0.00 | 0.2351 | 0.1224 | 0.08 | 0.87 (`0.9062`) | 0.92 | 5.32s | 4.75s |
| Validation | `adaptiverag` | 0.50 (0.56) | 0.44 | 0.1454 | 0.1454 | 0.56 | 0.45 (`0.9000`) | 0.92 | 5.78s | 4.69s |
| **Confirmatory** | `direct_llm` | 1.00 (1.00) | 0.00 | 0.0552 | 0.0276 | 0.00 | N/A (`none`) | 0.00 | 4.88s | 3.80s |
| **Confirmatory** | `conventional_rag` | 0.95 (0.94) | 0.06 | 0.2113 | 0.1112 | 0.04 | 0.83 (`0.8737`) | 0.94 | 159.75s* | 5.31s |
| **Confirmatory** | `adaptiverag` | 0.40 (0.42) | 0.58 | 0.1207 | 0.1509 | 0.62 | 0.32 (`0.8000`) | 0.94 | 15.06s | 11.80s |

*\*`confirmatory/conventional_rag` mean (`159.75s`) was inflated by a ~4.07 hr Windows host sleep/hibernation pause (`14,652.03s` on query `5a3e5014378766001a00257a`) plus two thermal/throttle spikes (`289.70s`, `111.93s`); median query latency was `5.31s` (mean excluding `>30s` outliers: `8.99s`).*

### 4.2 Sensitivity Analysis (`gold_plus_distractors`, `n=100`, `194` chunks)

| Confirmatory Sensitivity Arm | Coverage (`Ans Cov`) | False Abstain | Answerable F1 | Selective F1 | Unanswerable Handling | Unsupported Overall (`Among Answered`) | Recall@5 | Mean Latency | Median Latency |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `conventional_rag` | 0.94 (0.96) | 0.04 | 0.2740 | 0.1457 | 0.08 | 0.85 (`0.9043`) | 0.98 | 19.91s | 18.58s |
| `adaptiverag` | 0.39 (0.50) | 0.50 | 0.1602 | 0.2054 | 0.72 | 0.32 (`0.8205`) | 0.98 | 6.94s | 4.23s |

The `gold_plus_distractors` sensitivity check reproduces the same qualitative pattern as `article_index`: higher unanswerable abstention (`0.72` vs `0.08`) and lower overall unsupported rate (`0.32` vs `0.85`), paired with `0.50` false abstention on answerable questions and high unsupported rate among answered items (`0.8205`).

### 4.3 Validation Ablation Study (`article_index`, `n=100`)

| Ablation Arm | Coverage (`Ans Cov`) | False Abstain | Answerable F1 | Unanswerable Handling | Unsupported Overall (`Answered`) | Mean LLM Calls | Mean Latency | Median Latency |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `adaptiverag` (full frozen heuristic) | 0.50 (0.56) | 0.44 | 0.1454 | 0.56 | 0.45 (`0.9000`) | 1.05 | 5.78s | 4.69s |
| `ablation_no_relevance_gate` | 0.60 (0.64) | 0.36 | 0.1688 | 0.44 | 0.54 (`0.9000`) | 1.32 | 62.60s* | 4.97s |
| `ablation_no_support_gate` | 0.66 (0.78) | 0.22 | 0.1883 | 0.46 | 0.59 (`0.8939`) | 0.85 | 3.82s | 3.56s |
| `ablation_no_retrieve_more` | 0.41 (0.50) | 0.50 | 0.1180 | 0.68 | 0.36 (`0.8780`) | 0.77 | 3.52s | 3.33s |
| `ablation_no_abstention` | 1.00 (1.00) | 0.00 | 0.2351 | 0.00 | 0.92 (`0.9200`) | 1.36 | 6.48s | 5.08s |
| `ablation_nli_gate` *(exploratory)* | 0.01 (0.02) | 0.98 | 0.0000 | 1.00 | 0.01 (`1.0000`) | 1.41 | 7.04s | 6.62s |

*\*`ablation_no_relevance_gate` mean (`62.60s`) includes one ~93.7-minute host sleep pause (`5,623.21s` on `5a58dd513e1742001a15ce61`); median latency was `4.97s`.*

### 4.4 Publication Figures
- ![Coverage vs. Unsupported Risk](figures/coverage_vs_unsupported_risk.png)
- ![Ablation Comparison](figures/ablation_comparison.png)
- ![Retrieval Recall & Precision@k](figures/retrieval_recall_precision_at_k.png)

---

## 5. Controller Weaknesses & Error Analysis

Inspection of confirmatory `adaptiverag` (`n=100` error analysis) identifies two primary controller limitations:
1. **High False Abstention Rate (`29/50 = 58%` of answerable questions):** `25/29` (`86.2%`) abstained after two rounds (`['RETRIEVE_MORE', 'ABSTAIN']`) and `4/29` on round 0 (`['ABSTAIN']`). Frozen `support_answer_threshold=0.80` combined with `relevance_answer_threshold=0.55` frequently rejected valid or slightly paraphrased `Qwen2.5-0.5B-Instruct` answers (e.g., `57338007d058e614000b5bdb`, Warsaw 1901 population `711,988`, which `ConventionalRAG` answered accurately).
2. **High Unsupported Rate Among Answered Items (`32/40 = 80%`):** Of the `40` emitted answers, `19` (`47.5%`) were `is_impossible=True` questions where the generator synthesized plausible prose reusing passage entities/nouns—scoring high on lexical overlap (`>= 0.80`) despite the passage lacking the asked predicate—and `13` (`32.5%`) were `is_impossible=False` answers that failed `ExternalNLIJudge` entailment. Lexical overlap alone cannot distinguish valid factual grounding from fluent topic-consistent hallucination.
3. **Threshold Mismatch in `ablation_nli_gate` (`coverage=0.01`):** Replacing `0.35` of heuristic support weight with raw `nli_entailment` while retaining `support_answer_threshold=0.80` (calibrated on heuristic scores) made the gate nearly unreachable. Additionally, `ablation_nli_gate` shares `cross-encoder/nli-deberta-v3-xsmall` with `ExternalNLIJudge` (judge-controller circularity).

---

## 6. Limitations & Conclusions

### Limitations
- **Internal Holdout:** Confirmatory results come from an internal article-grouped partition of official SQuAD 2.0 `dev-v2.0.json`, not the private CodaLab test set.
- **Small Generator Capacity:** `Qwen/Qwen2.5-0.5B-Instruct` on CPU frequently hallucinates extractive-sounding prose on unanswerable SQuAD 2.0 questions and achieves low exact-match against short SQuAD spans.
- **Uncalibrated NLI Judge:** `cross-encoder/nli-deberta-v3-xsmall` softmax scores are uncalibrated, and all `is_impossible=True` non-abstained answers are conservatively counted as unsupported.
- **Host Sleep Timing Artifact:** `time.perf_counter()` recorded host sleep/hibernation intervals in two arms; median latency provides the representative per-query runtime (`3.80s`–`11.80s` on `article_index`).

### Conclusions
1. **Confidence-aware gating cleanly controls the abstention–coverage frontier:** Across both `article_index` and `gold_plus_distractors`, `AdaptiveRAG` substantially increased unanswerable abstention (`0.62` vs `0.04` on primary confirmatory; `0.72` vs `0.08` on sensitivity) and reduced overall unsupported output rate (`0.32` vs `0.83`–`0.85`).
2. **AdaptiveRAG does not dominate ConventionalRAG overall:** Because lexical heuristics cannot reliably separate topic-grounded hallucinations from entailed answers, `unsupported_rate_among_answered` remained high (`0.80`) while `answerable_f1` dropped (`0.1207` vs `0.2113`). Future work should calibrate dedicated, judge-independent entailment/premise-verification gates rather than relying solely on lexical overlap.
