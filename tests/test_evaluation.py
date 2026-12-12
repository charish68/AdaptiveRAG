"""Unit tests for Phase 6 dataset splitting, metrics, NLI judge, and runner."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from adaptiverag.adaptive import AdaptiveRAG
from adaptiverag.common.hf_cache import ModelCacheError
from adaptiverag.common.types import Chunk
from adaptiverag.confidence import EvidenceEvaluator, EvidenceGateConfig
from adaptiverag.embeddings import EmbeddingEncoder, l2_normalize
from adaptiverag.evaluation import (
    ExternalNLIJudge,
    HeuristicNLIJudge,
    LoadedNLIArtifacts,
    aggregate_records,
    build_evaluation_splits,
    compute_exact_match,
    compute_token_f1,
    download_squad_v2,
    evaluate_system,
    load_dataset_bundle,
    normalize_answer,
    parse_squad_v2,
    precision_at_k,
    recall_at_k,
    save_dataset_bundle,
    save_records_csv,
    save_records_jsonl,
    save_summary_json,
)
from adaptiverag.generation import BaselineRAG, DirectLLM, LoadedLLMArtifacts, LocalLLM
from adaptiverag.retrieval import DenseRetriever


def _sample_squad_payload() -> dict[str, Any]:
    return {
        "version": "v2.0",
        "data": [
            {
                "title": "Normans",
                "paragraphs": [
                    {
                        "context": "Rollo became the first ruler of Normandy in 911.",
                        "qas": [
                            {
                                "id": "q1",
                                "question": "Who became the first ruler of Normandy in 911?",
                                "answers": [{"text": "Rollo", "answer_start": 0}],
                                "is_impossible": False,
                            },
                            {
                                "id": "q2",
                                "question": "When did Rollo conquer Rome?",
                                "answers": [],
                                "is_impossible": True,
                            },
                        ],
                    }
                ],
            },
            {
                "title": "Python",
                "paragraphs": [
                    {
                        "context": "Guido van Rossum created Python in 1991.",
                        "qas": [
                            {
                                "id": "q3",
                                "question": "Who created Python?",
                                "answers": [{"text": "Guido van Rossum", "answer_start": 0}],
                                "is_impossible": False,
                            },
                            {
                                "id": "q4",
                                "question": "What year was Python banned in Europe?",
                                "answers": [],
                                "is_impossible": True,
                            },
                        ],
                    }
                ],
            },
            {
                "title": "FAISS",
                "paragraphs": [
                    {
                        "context": "FAISS is an open-source library for dense vector similarity search.",
                        "qas": [
                            {
                                "id": "q5",
                                "question": "What is FAISS used for?",
                                "answers": [{"text": "dense vector similarity search", "answer_start": 38}],
                                "is_impossible": False,
                            },
                        ],
                    }
                ],
            },
            {
                "title": "Mars",
                "paragraphs": [
                    {
                        "context": "Mars has two small moons named Phobos and Deimos.",
                        "qas": [
                            {
                                "id": "q6",
                                "question": "What are the moons of Mars?",
                                "answers": [{"text": "Phobos and Deimos", "answer_start": 31}],
                                "is_impossible": False,
                            },
                        ],
                    }
                ],
            },
        ],
    }


def test_hand_verified_qa_and_retrieval_metrics() -> None:
    assert normalize_answer("The  Rollo, Esq.!") == "rollo esq"
    assert compute_exact_match("the Rollo", ["Rollo"]) == 1.0
    assert compute_exact_match("Charles Martel", ["Rollo"]) == 0.0

    # Hand-verified token F1:
    # pred="rollo of normandy" (3 tokens), gold="rollo normandy" (2 tokens) -> overlap=2
    # P = 2/3, R = 2/2 = 1.0 -> F1 = 2*(2/3)*1 / (5/3) = 4/5 = 0.8
    assert compute_token_f1("Rollo of Normandy", ["Rollo Normandy"]) == pytest.approx(0.8, abs=1e-6)

    # Unanswerable: abstention gets 1.0; non-abstained claim gets 0.0.
    assert compute_exact_match("Insufficient evidence in the provided passages.", [], is_impossible=True) == 1.0
    assert compute_exact_match("Abstained", [], is_impossible=True, abstained=True) == 1.0
    assert compute_exact_match("Rollo", [], is_impossible=True, abstained=False) == 0.0
    assert compute_token_f1("Rollo", [], is_impossible=True, abstained=False) == 0.0

    # Retrieval metrics: gold={"c2"}, retrieved=["c0", "c2", "c1"]
    assert recall_at_k(["c0", "c2", "c1"], {"c2"}, k=1) == 0.0
    assert recall_at_k(["c0", "c2", "c1"], {"c2"}, k=2) == 1.0
    assert precision_at_k(["c0", "c2", "c1"], {"c2"}, k=1) == 0.0
    assert precision_at_k(["c0", "c2", "c1"], {"c2"}, k=2) == pytest.approx(0.5)
    assert precision_at_k(["c0", "c2", "c1"], {"c2"}, k=3) == pytest.approx(1.0 / 3.0)


def test_squad_parse_article_grouped_splits_and_cache(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    json_path = raw_dir / "dev-v2.0.json"
    json_path.write_text(json.dumps(_sample_squad_payload()), encoding="utf-8")

    # Existing raw file is reused offline without network calls.
    resolved = download_squad_v2(raw_dir, split="dev", local_files_only=True)
    assert resolved == json_path.resolve()

    with pytest.raises(FileNotFoundError, match="Offline mode"):
        download_squad_v2(tmp_path / "empty_raw", split="dev", local_files_only=True)

    examples, chunks, version = parse_squad_v2(resolved)
    assert version == "v2.0"
    assert len(examples) == 6
    assert len(chunks) == 4

    bundle = build_evaluation_splits(
        examples,
        chunks,
        raw_file=str(resolved),
        seed=42,
        val_fraction=0.5,
        sample_size=6,
        corpus_mode="gold_plus_distractors",
        n_distractors=2,
    )
    val_titles = {ex.title for ex in bundle.validation}
    test_titles = {ex.title for ex in bundle.test}
    # Disjoint article titles guarantee no context leakage between val and test.
    assert val_titles.isdisjoint(test_titles)
    assert bundle.metadata.validation_count + bundle.metadata.test_count == 6
    assert {c.metadata["title"] for c in bundle.validation_corpus_chunks}.isdisjoint(test_titles)
    assert {c.metadata["title"] for c in bundle.test_corpus_chunks}.isdisjoint(val_titles)

    manifest = save_dataset_bundle(bundle, tmp_path / "processed")
    reloaded = load_dataset_bundle(manifest)
    assert reloaded == bundle


def test_nli_judge_offline_cache_dynamic_labels_and_unload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    missing_judge = ExternalNLIJudge(model_name="cross-encoder/nli-deberta-v3-xsmall", cache_dir=tmp_path)
    with pytest.raises(ModelCacheError, match="Offline mode enabled"):
        missing_judge.load()
    assert missing_judge.is_loaded is False

    # Inject mock NLI model with custom id2label ordering:
    # 0=entailment, 1=neutral, 2=contradiction
    class _FakeNLITok:
        def __call__(self, premise: str, hypothesis: str, **kwargs: Any) -> dict[str, torch.Tensor]:
            del kwargs
            return {"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.tensor([[1, 1]])}

    class _FakeNLIModel:
        def __call__(self, **kwargs: Any) -> Any:
            del kwargs

            class _Out:
                # High entailment at index 0
                logits = torch.tensor([[4.0, 0.5, -1.0]])

            return _Out()

    judge = ExternalNLIJudge(
        model_name="cross-encoder/nli-deberta-v3-xsmall",
        model_loader=lambda name: LoadedNLIArtifacts(
            model=_FakeNLIModel(),
            tokenizer=_FakeNLITok(),
            id2label={0: "entailment", 1: "neutral", 2: "contradiction"},
            model_name=name,
        ),
    )
    assert judge.is_loaded is False
    verdict = judge.judge_against_evidence(
        "Who ruled Normandy?",
        "Rollo ruled Normandy.",
        ["Rollo became the first ruler of Normandy in 911."],
    )
    assert judge.is_loaded is True
    assert verdict.supported is True
    assert verdict.entailment > 0.9
    assert verdict.judge_type == "nli_cross_encoder"

    judge.unload()
    assert judge.is_loaded is False

    # Multi-passage simplex check: even when passage 0 entails and passage 1 contradicts,
    # reported (entailment, contradiction, neutral) must come from one passage and sum to 1.0.
    class _MultiPassageNLIModel:
        def __init__(self) -> None:
            self.call_idx = 0

        def __call__(self, **kwargs: Any) -> Any:
            del kwargs
            idx = self.call_idx
            self.call_idx += 1

            class _Out:
                # 0=entailment, 1=neutral, 2=contradiction
                logits = (
                    torch.tensor([[4.0, 0.0, -2.0]])
                    if idx == 0
                    else torch.tensor([[-2.0, 0.0, 4.5]])
                )

            return _Out()

    multi_judge = ExternalNLIJudge(
        model_name="cross-encoder/nli-deberta-v3-xsmall",
        model_loader=lambda name: LoadedNLIArtifacts(
            model=_MultiPassageNLIModel(),
            tokenizer=_FakeNLITok(),
            id2label={0: "entailment", 1: "neutral", 2: "contradiction"},
            model_name=name,
        ),
    )
    multi_verdict = multi_judge.judge_against_evidence(
        "Who ruled Normandy?",
        "Rollo ruled Normandy.",
        ["Rollo ruled Normandy.", "Rollo never ruled Normandy."],
    )
    assert multi_verdict.supported is False
    assert multi_verdict.contradiction > 0.9
    assert (
        multi_verdict.entailment + multi_verdict.contradiction + multi_verdict.neutral
    ) == pytest.approx(1.0, abs=1e-5)

    # Heuristic fallback works without any ML model.
    heur = HeuristicNLIJudge()
    h_verdict = heur.judge_against_evidence(
        "Who ruled Normandy?",
        "Charles Martel ruled in 892.",
        ["Rollo became the first ruler of Normandy in 911."],
    )
    assert h_verdict.supported is False
    assert h_verdict.judge_type == "heuristic_fallback"


def test_unified_runner_evaluates_three_arms_logs_errors_and_serializes(tmp_path: Path) -> None:
    examples, chunks, _ = parse_squad_v2(
        (lambda p: (p.write_text(json.dumps(_sample_squad_payload()), encoding="utf-8"), p)[1])(
            tmp_path / "dev-v2.0.json"
        )
    )
    subset = examples[:3]  # q1 (Normans ans), q2 (Normans imp), q3 (Python ans)

    class _KeywordEmbed:
        def encode(self, sentences: list[str], **kwargs: Any) -> np.ndarray:
            del kwargs
            rows = []
            for s in sentences:
                low = s.lower()
                rows.append(
                    [
                        float(low.count("rollo") + low.count("normandy") + low.count("911")),
                        float(low.count("python") + low.count("guido") + low.count("1991")),
                        float(low.count("faiss") + low.count("mars")),
                        0.05,
                    ]
                )
            return l2_normalize(np.asarray(rows, dtype=np.float32))

    class _FakeTok:
        pad_token_id = 0
        eos_token_id = 2
        chat_template = None

        def __init__(self) -> None:
            self._map: dict[int, str] = {}
            self._next = 200

        def __call__(self, text: str, return_tensors: str | None = None, **kwargs: Any) -> dict[str, Any]:
            del kwargs
            if "CRASH_ME" in text:
                reply = "__CRASH__"
            elif "Conquer Rome" in text or "conquer Rome" in text:
                reply = "Rollo conquered Rome in 950."
            elif "Who created Python" in text:
                reply = "Guido van Rossum"
            else:
                reply = "Rollo"
            tok = self._next
            self._next += 1
            self._map[tok] = reply
            if return_tensors == "pt":
                t = torch.tensor([[1, tok]], dtype=torch.long)
                return {"input_ids": t, "attention_mask": torch.ones_like(t)}
            return {"input_ids": [1, tok]}

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            del skip_special_tokens
            return self._map.get(int(ids[-1]), "Rollo")

    class _FakeCausal:
        def generate(self, **kwargs: Any) -> torch.Tensor:
            ids = kwargs["input_ids"]
            return torch.cat([ids, ids[:, -1:]], dim=1)

    tok = _FakeTok()
    llm = LocalLLM(
        model_name="Qwen/Qwen2.5-0.5B-Instruct",
        device="cpu",
        seed=42,
        model_loader=lambda name: LoadedLLMArtifacts(model=_FakeCausal(), tokenizer=tok, model_name=name),
    )
    encoder = EmbeddingEncoder(model_loader=_KeywordEmbed)
    retriever = DenseRetriever.from_chunks(chunks=chunks, encoder=encoder, default_top_k=2, retrieve_more_k=4)
    encoder.unload()

    direct = DirectLLM(llm=llm, seed=42)
    rag = BaselineRAG(retriever=retriever, llm=llm, top_k=2, seed=42)
    adaptive = AdaptiveRAG(
        retriever=retriever,
        llm=llm,
        evaluator=EvidenceEvaluator(EvidenceGateConfig(support_answer_threshold=0.5)),
        initial_k=2,
        retrieve_more_k=4,
        max_retrieve_rounds=1,
        seed=42,
    )

    judge = HeuristicNLIJudge()
    summaries = []
    all_records = []
    for arm_id, arm in (("direct_llm", direct), ("conventional_rag", rag), ("adaptiverag", adaptive)):
        recs, metrics = evaluate_system(
            experiment_id=arm_id,
            split="validation",
            examples=subset,
            system=arm,
            judge=judge,
            k_values=(1, 3),
            seed=42,
        )
        assert len(recs) == 3
        assert metrics.ok_examples == 3
        assert llm.is_loaded is False
        assert encoder.is_loaded is False
        summaries.append(metrics)
        all_records.extend(recs)

    # AdaptiveRAG should abstain on q2 (hallucinated 950 Rome claim unsupported by Normans chunk)
    adaptive_q2 = [r for r in all_records if r["experiment_id"] == "adaptiverag" and r["question_id"] == "q2"][0]
    assert adaptive_q2["abstained"] is True
    assert adaptive_q2["exact_match"] == 1.0
    assert adaptive_q2["evidence_source"] == "retrieved_evidence"
    assert all("judge_latency_s" in r for r in all_records)

    # DirectLLM has no retrieved evidence: unsupported/nli_* must stay None (no silent oracle usage).
    direct_rows = [r for r in all_records if r["experiment_id"] == "direct_llm"]
    assert all(r["evidence_source"] == "none" for r in direct_rows)
    assert all(r["unsupported"] is None and r["nli_entailment"] is None for r in direct_rows)
    assert all(r["oracle_unsupported"] is None for r in direct_rows)
    direct_summary = [m for m in summaries if m.experiment_id == "direct_llm"][0]
    assert direct_summary.unsupported_rate_among_answered is None
    assert direct_summary.unsupported_rate_overall is None
    assert direct_summary.oracle_unsupported_rate_overall is None

    # Explicit oracle diagnostic populates oracle_* fields only, keeping unsupported=None for DirectLLM.
    oracle_recs, oracle_metrics = evaluate_system(
        experiment_id="direct_llm_oracle_diag",
        split="validation",
        examples=subset,
        system=direct,
        judge=judge,
        k_values=(1, 3),
        seed=42,
        include_oracle_diagnostic=True,
    )
    assert all(r["unsupported"] is None for r in oracle_recs)
    assert all(r["oracle_evidence_source"] == "oracle_gold_context" for r in oracle_recs)
    assert oracle_metrics.unsupported_rate_overall is None
    assert oracle_metrics.oracle_unsupported_rate_overall is not None

    # Serialization round-trip checks:
    jsonl_path = save_records_jsonl(all_records, tmp_path / "out" / "records.jsonl")
    csv_path = save_records_csv(all_records, tmp_path / "out" / "records.csv")
    summary_path = save_summary_json(summaries, tmp_path / "out" / "summary.json")

    assert len(jsonl_path.read_text(encoding="utf-8").splitlines()) == 9
    with csv_path.open("r", encoding="utf-8") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert len(csv_rows) == 9
    summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert [entry["experiment_id"] for entry in summary_data] == [
        "direct_llm",
        "conventional_rag",
        "adaptiverag",
    ]

    # Verify per-sample error recording instead of dropping failed examples:
    class _FailingSystem(DirectLLM):
        def answer(self, question: str) -> Any:
            if "Rome" in question:
                raise RuntimeError("Simulated inference error")
            return super().answer(question)

    err_recs, err_metrics = evaluate_system(
        experiment_id="failing_arm",
        split="validation",
        examples=subset,
        system=_FailingSystem(llm=llm, seed=42),
        judge=judge,
        k_values=(1, 3),
    )
    assert len(err_recs) == 3
    assert err_metrics.error_count == 1
    assert err_metrics.ok_examples == 2
    assert any(r["status"] == "error" and "Simulated inference error" in str(r["error_message"]) for r in err_recs)
