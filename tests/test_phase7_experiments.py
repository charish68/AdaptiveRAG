"""Unit tests for Phase 7 validation calibration, controlled experiments, ablations, and reporting."""

from __future__ import annotations

from dataclasses import asdict, replace
import json
from pathlib import Path
from typing import Any

import numpy as np

from adaptiverag.common.config import load_config
from adaptiverag.common.types import Chunk
from adaptiverag.confidence import EvidenceGateConfig
from adaptiverag.embeddings import l2_normalize
from adaptiverag.evaluation import (
    HELD_OUT_SPLIT_LABEL,
    CalibrationResult,
    ExternalNLIJudge,
    HeuristicNLIJudge,
    LoadedNLIArtifacts,
    calibrate_thresholds,
    collect_validation_traces,
    load_validation_traces,
    parse_squad_v2,
    replay_policy_on_traces,
    run_experiment_suite,
    save_calibration_outputs,
    write_suite_reports,
)
from adaptiverag.generation import LLMGenerationOutput
from adaptiverag.retrieval import DenseRetriever


def _multi_article_squad_payload() -> dict[str, Any]:
    """Build a small 6-article SQuAD v2 payload for deterministic split + suite tests."""
    articles = [
        (
            "Normans",
            [
                (
                    "Rollo became the first ruler of Normandy in 911 and defended Rouen.",
                    [
                        ("q_norm_1", "Who became the first ruler of Normandy in 911?", "Rollo", False),
                        ("q_norm_2", "When did Rollo conquer Rome?", "", True),
                    ],
                ),
                (
                    "William of Normandy won the Battle of Hastings in 1066.",
                    [("q_norm_3", "In what year was the Battle of Hastings?", "1066", False)],
                ),
            ],
        ),
        (
            "Python",
            [
                (
                    "Guido van Rossum created Python in 1991 at CWI in the Netherlands.",
                    [
                        ("q_py_1", "Who created Python?", "Guido van Rossum", False),
                        ("q_py_2", "In which year was Python banned globally?", "", True),
                    ],
                ),
            ],
        ),
        (
            "Oxygen",
            [
                (
                    "Oxygen is a chemical element with atomic number 8 and symbol O.",
                    [
                        ("q_ox_1", "What is the atomic number of oxygen?", "8", False),
                        ("q_ox_2", "Which astronomer named oxygen in 1400?", "", True),
                    ],
                ),
            ],
        ),
        (
            "Apollo",
            [
                (
                    "Apollo 11 landed the first humans on the Moon in July 1969.",
                    [
                        ("q_ap_1", "When did Apollo 11 land on the Moon?", "July 1969", False),
                        ("q_ap_2", "How many astronauts walked on Mars during Apollo 11?", "", True),
                    ],
                ),
            ],
        ),
        (
            "Steam",
            [
                (
                    "James Watt improved the steam engine with a separate condenser in 1769.",
                    [
                        ("q_st_1", "Who improved the steam engine with a separate condenser?", "James Watt", False),
                        ("q_st_2", "Which patent banned steam locomotives in 1769?", "", True),
                    ],
                ),
            ],
        ),
        (
            "Ada",
            [
                (
                    "Ada Lovelace wrote notes on Charles Babbage's Analytical Engine in 1843.",
                    [
                        ("q_ad_1", "Who wrote notes on the Analytical Engine?", "Ada Lovelace", False),
                        ("q_ad_2", "Where was the Analytical Engine mass produced in 1843?", "", True),
                    ],
                ),
            ],
        ),
    ]

    data = []
    for title, paras in articles:
        paragraphs = []
        for context, qas in paras:
            qa_items = []
            for qid, question, ans, is_imp in qas:
                qa_items.append(
                    {
                        "id": qid,
                        "question": question,
                        "answers": [] if is_imp else [{"text": ans, "answer_start": max(0, context.find(ans))}],
                        "is_impossible": is_imp,
                    }
                )
            paragraphs.append({"context": context, "qas": qa_items})
        data.append({"title": title, "paragraphs": paragraphs})
    return {"version": "v2.0", "data": data}


class _KeywordEncoder:
    """Deterministic keyword-projection encoder tracking unload calls."""

    def __init__(self) -> None:
        self.model_name = "mock-minilm"
        self.device = "cpu"
        self.normalize = True
        self.unload_calls = 0
        self._vocab = [
            "rollo",
            "normandy",
            "911",
            "guido",
            "python",
            "1991",
            "oxygen",
            "8",
            "apollo",
            "moon",
            "1969",
            "watt",
            "steam",
            "1769",
            "ada",
            "lovelace",
            "1843",
        ]

    @property
    def is_loaded(self) -> bool:
        return True

    def encode(self, texts: list[str] | tuple[str, ...] | Any) -> np.ndarray:
        items = [texts] if isinstance(texts, str) else list(texts)
        rows = []
        for text in items:
            low = text.lower()
            vec = np.array([1.0 if tok in low else 0.0 for tok in self._vocab], dtype=np.float32)
            if float(np.linalg.norm(vec)) == 0.0:
                vec[0] = 0.05
            rows.append(vec)
        return l2_normalize(np.vstack(rows))

    def encode_chunks(self, chunks: Any) -> np.ndarray:
        return self.encode([c.text for c in chunks])

    def encode_query(self, query: str) -> np.ndarray:
        return self.encode([query])[0]

    def unload(self) -> None:
        self.unload_calls += 1


class _MockLLM:
    """Deterministic QA LLM distinguishing question-only vs context-grounded prompts."""

    def __init__(self) -> None:
        self.model_name = "mock-qwen"
        self.device = "cpu"
        self.is_loaded = False
        self.calls: list[dict[str, str]] = []
        self.unload_calls = 0

    def generate(
        self,
        *,
        user_prompt: str,
        system_prompt: str | None = None,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LLMGenerationOutput:
        self.is_loaded = True
        self.calls.append({"user_prompt": user_prompt, "system_prompt": system_prompt or ""})
        low = user_prompt.lower()
        has_context = "evidence passages:" in low

        answer = "Unknown"
        if not has_context:
            if "rollo" in low:
                answer = "Rollo conquered Rome in 950."
            elif "python" in low:
                answer = "Guido van Rossum"
            elif "oxygen" in low:
                answer = "8"
            else:
                answer = "It was invented in Paris in 1900."
        else:
            if "rollo" in low and "rome" in low:
                answer = "Rollo conquered Rome in 950."
            elif "rollo" in low and "first ruler of normandy" in low:
                answer = "Rollo"
            elif "battle of hastings" in low and "1066" in low:
                answer = "1066"
            elif "who created python" in low and "guido van rossum" in low:
                answer = "Guido van Rossum"
            elif "atomic number of oxygen" in low and "atomic number 8" in low:
                answer = "8"
            elif "apollo 11" in low and "july 1969" in low and "moon" in low and "mars" not in low:
                answer = "July 1969"
            elif "steam engine" in low and "james watt" in low and "banned" not in low:
                answer = "James Watt"
            elif "analytical engine" in low and "ada lovelace" in low and "mass produced" not in low:
                answer = "Ada Lovelace"
            else:
                answer = "Not stated in context, maybe 1999."

        return LLMGenerationOutput(
            text=answer,
            model_name=self.model_name,
            input_tokens=16,
            output_tokens=max(1, len(answer.split())),
            latency_s=0.002,
            model_config={"device": self.device},
            generation_params={"temperature": 0.0, "do_sample": False},
        )

    def unload(self) -> None:
        self.is_loaded = False
        self.unload_calls += 1


class _TrackingHeuristicJudge(HeuristicNLIJudge):
    """Heuristic judge tracking call count and unload invocations."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0
        self.unload_calls = 0

    def judge_against_evidence(self, question: str, answer: str, passages: list[str] | tuple[str, ...]):
        self.calls += 1
        return super().judge_against_evidence(question=question, answer=answer, passages=passages)

    def unload(self) -> None:
        self.unload_calls += 1


class _MockFakeTokenizer:
    def __call__(self, *args, **kwargs):
        return {"input_ids": [[1, 2]]}


class _MockFakeNLIModel:
    def eval(self):
        return self

    def to(self, device):
        return self

    def __call__(self, **kwargs):
        class _Out:
            logits = None

        import torch

        out = _Out()
        out.logits = torch.tensor([[3.0, 0.2, -1.0]])
        return out


def _make_mock_external_nli_judge() -> ExternalNLIJudge:
    return ExternalNLIJudge(
        model_name="mock-nli",
        local_files_only=True,
        model_loader=lambda *args, **kwargs: LoadedNLIArtifacts(
            model=_MockFakeNLIModel(),
            tokenizer=_MockFakeTokenizer(),
            id2label={0: "entailment", 1: "neutral", 2: "contradiction"},
            model_name="mock-nli",
        ),
    )


def test_collect_validation_traces_resumable_and_sequential_unload(tmp_path: Path) -> None:
    squad_path = tmp_path / "dev-v2.0.json"
    squad_path.write_text(json.dumps(_multi_article_squad_payload()), encoding="utf-8")
    all_examples, all_chunks, _ = parse_squad_v2(squad_path)
    examples = all_examples[:3]
    encoder = _KeywordEncoder()
    retriever = DenseRetriever.from_chunks(all_chunks, encoder, default_top_k=1, retrieve_more_k=2)
    llm = _MockLLM()
    judge = _TrackingHeuristicJudge()

    trace_path = tmp_path / "validation_traces.jsonl"
    traces = collect_validation_traces(
        validation_examples=examples,
        retriever=retriever,
        llm=llm,
        judge=judge,
        trace_path=trace_path,
        initial_k=1,
        retrieve_more_k=2,
        seed=42,
    )

    assert len(traces) == 3
    assert traces[0].round0.k_requested == 1
    assert traces[0].round1 is not None
    assert len(traces[0].round1.retrieved_chunk_ids) == 2
    assert llm.unload_calls >= 1
    assert encoder.unload_calls >= 1
    assert judge.unload_calls >= 1
    assert trace_path.is_file()

    # Resuming without overwrite must read from disk and invoke neither LLM nor judge.
    prev_llm_calls = len(llm.calls)
    prev_judge_calls = judge.calls
    loaded = collect_validation_traces(
        validation_examples=examples,
        retriever=retriever,
        llm=llm,
        judge=judge,
        trace_path=trace_path,
        initial_k=1,
        retrieve_more_k=2,
        overwrite=False,
    )
    assert [t.question_id for t in loaded] == [t.question_id for t in traces]
    assert len(llm.calls) == prev_llm_calls
    assert judge.calls == prev_judge_calls
    assert len(load_validation_traces(trace_path)) == 3


def test_calibration_objective_min_coverage_and_tiebreaker(tmp_path: Path) -> None:
    squad_path = tmp_path / "dev-v2.0.json"
    squad_path.write_text(json.dumps(_multi_article_squad_payload()), encoding="utf-8")
    all_examples, _, _ = parse_squad_v2(squad_path)
    examples = all_examples[:4]
    chunks = [
        Chunk(chunk_id=ex.context_id, text=ex.context, source=ex.title, metadata={"context_id": ex.context_id})
        for ex in examples
    ]
    encoder = _KeywordEncoder()
    retriever = DenseRetriever.from_chunks(chunks, encoder, default_top_k=1, retrieve_more_k=2)

    traces = collect_validation_traces(
        validation_examples=examples,
        retriever=retriever,
        llm=_MockLLM(),
        judge=HeuristicNLIJudge(),
        initial_k=1,
        retrieve_more_k=2,
    )

    cal: CalibrationResult = calibrate_thresholds(
        traces,
        min_coverage=0.45,
        relevance_answer_grid=(0.45, 0.65),
        relevance_abstain_grid=(0.20, 0.35),
        support_answer_grid=(0.35, 0.55),
        max_retrieve_rounds=1,
    )
    assert cal.calibration_status == "constrained_optimum"
    assert cal.constraint_satisfied is True
    assert cal.best_constrained is not None
    assert cal.selected.constraint_satisfied is True
    assert cal.selected.coverage >= 0.45
    expected_obj = (
        cal.selected.unanswerable_handling_rate
        + cal.selected.answerable_f1
        - (cal.selected.unsupported_rate_overall or 0.0)
    )
    assert abs(cal.selected.objective_score - expected_obj) < 1e-6

    # Verify unsatisfied constraint is explicitly flagged and never misrepresented.
    unsat = calibrate_thresholds(
        traces,
        min_coverage=0.99,
        relevance_answer_grid=(0.65,),
        relevance_abstain_grid=(0.20,),
        support_answer_grid=(0.55,),
        max_retrieve_rounds=1,
    )
    assert unsat.calibration_status == "unconstrained_fallback_constraint_unsatisfied"
    assert unsat.constraint_satisfied is False
    assert unsat.best_constrained is None
    assert unsat.min_coverage == 0.99
    assert sum(
        unsat.selected_rejection_breakdown[k]
        for k in (
            "answered",
            "self_abstention",
            "heuristic_contradiction_rejection",
            "threshold_relevance_rejection",
            "threshold_support_rejection",
        )
    ) == len(traces)

    # Verify allow_abstention=False produces full coverage on replay.
    full_cfg = EvidenceGateConfig(
        relevance_answer_threshold=cal.selected.relevance_answer_threshold,
        relevance_abstain_threshold=cal.selected.relevance_abstain_threshold,
        support_answer_threshold=cal.selected.support_answer_threshold,
        allow_abstention=False,
    )
    _, full_metrics = replay_policy_on_traces(traces, full_cfg)
    assert full_metrics.coverage == 1.0

    csv_path, json_path = save_calibration_outputs(unsat, tmp_path / "cal")
    assert csv_path.is_file() and json_path.is_file()
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    assert meta["calibration_status"] == "unconstrained_fallback_constraint_unsatisfied"
    assert meta["constraint_satisfied"] is False
    assert meta["best_constrained"] is None
    assert meta["best_unconstrained"] is not None
    assert "selected_rejection_breakdown" in meta
    assert "replay_limitations" in meta and len(meta["replay_limitations"]) >= 2


def test_run_experiment_suite_end_to_end_resumability_and_reports(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    cfg = load_config(repo_root / "configs" / "default.yaml")
    raw_squad_path = tmp_path / "dev-v2.0.json"
    raw_squad_path.write_text(json.dumps(_multi_article_squad_payload()), encoding="utf-8")

    # Point dataset raw cache to tmp_path so no network download occurs.
    cfg = replace(
        cfg,
        paths=replace(
            cfg.paths,
            raw_dir=tmp_path,
            processed_dir=tmp_path / "processed",
            evaluation_dir=tmp_path / "evaluation",
            index_dir=tmp_path / "index",
            results_dir=tmp_path / "results",
            model_cache=tmp_path / "models",
            log_dir=tmp_path / "logs",
        ),
        retrieval=replace(cfg.retrieval, top_k=2, retrieve_more_k=4),
        evaluation=replace(cfg.evaluation, sample_size=6, smoke_size=6, val_fraction=0.5, n_distractors=2),
        seed=42,
    )

    encoder = _KeywordEncoder()
    llm = _MockLLM()
    judge = _TrackingHeuristicJudge()
    nli_ablation = _make_mock_external_nli_judge()

    run_dir = tmp_path / "results" / "test_suite"
    suite = run_experiment_suite(
        config=cfg,
        run_dir=run_dir,
        sample_size=12,
        primary_corpus_mode="article_index",
        sensitivity_corpus_mode="gold_plus_distractors",
        min_coverage=0.45,
        relevance_answer_grid=(0.45, 0.65),
        relevance_abstain_grid=(0.25,),
        support_answer_grid=(0.40, 0.55),
        offline=True,
        overwrite=False,
        encoder=encoder,
        llm=llm,
        judge=judge,
        nli_ablation_scorer=nli_ablation,
    )

    assert len(suite.validation_arms) == 3
    assert len(suite.ablation_arms) == 5
    assert len(suite.test_arms) == 3
    assert len(suite.sensitivity_arms) == 2

    # Check DirectLLM never uses evidence or unsupported judgment.
    direct_val = next(a for a in suite.validation_arms if a.experiment_id == "direct_llm")
    assert all(r["evidence_source"] == "none" and r["unsupported"] is None for r in direct_val.records)
    assert direct_val.metrics.unsupported_rate_overall is None

    # Check strict held-out split label and disjoint validation/test IDs.
    val_qids = {r["question_id"] for r in direct_val.records}
    test_ada = next(a for a in suite.test_arms if a.experiment_id == "adaptiverag")
    test_qids = {r["question_id"] for r in test_ada.records}
    assert val_qids.isdisjoint(test_qids)
    assert test_ada.split == HELD_OUT_SPLIT_LABEL

    # Check exploratory NLI ablation caveat is preserved.
    nli_arm = next(a for a in suite.ablation_arms if a.experiment_id == "ablation_nli_gate")
    assert "circularity" in nli_arm.note.lower()

    # Check reports, tables, plots, reproducibility manifest, and error analysis.
    outputs = write_suite_reports(suite, cfg)
    for table_path in outputs["tables"].values():
        assert Path(table_path).is_file()
    repro_path = Path(outputs["reproducibility"])
    assert repro_path.is_file()
    assert len(outputs["plots"]) == 3
    for plot_path in outputs["plots"].values():
        p = Path(plot_path)
        assert p.is_file() and p.stat().st_size > 0
    for ea_path in outputs["error_analysis"].values():
        assert Path(ea_path).is_file()

    manifest = json.loads(repro_path.read_text(encoding="utf-8"))
    assert "internal article-grouped partition" in manifest["test_split_caveat"]
    assert manifest["calibration_objective"]
    assert "selected_thresholds" in manifest

    # Resumability check: second invocation with overwrite=False skips all LLM calls.
    llm_calls_before = len(llm.calls)
    resumed = run_experiment_suite(
        config=cfg,
        run_dir=run_dir,
        sample_size=12,
        primary_corpus_mode="article_index",
        sensitivity_corpus_mode="gold_plus_distractors",
        min_coverage=0.45,
        relevance_answer_grid=(0.45, 0.65),
        relevance_abstain_grid=(0.25,),
        support_answer_grid=(0.40, 0.55),
        offline=True,
        overwrite=False,
        encoder=encoder,
        llm=llm,
        judge=judge,
        nli_ablation_scorer=nli_ablation,
    )
    assert len(llm.calls) == llm_calls_before
    assert all(a.resumed_from_checkpoint for a in resumed.validation_arms)
    assert all(a.resumed_from_checkpoint for a in resumed.test_arms)
