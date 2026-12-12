"""Unit tests for Phase 5 confidence evaluation and AdaptiveRAG control flow."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pytest
import torch

from adaptiverag.adaptive import ABSTAIN_MESSAGE, AdaptiveRAG, AdaptiveResult
from adaptiverag.common.config import load_config
from adaptiverag.common.types import Chunk, Decision
from adaptiverag.confidence import (
    EvidenceEvaluator,
    EvidenceGateConfig,
    NLIScores,
    RelevanceWeights,
    SupportWeights,
    evaluate_relevance,
    evaluate_support,
)
from adaptiverag.embeddings import EmbeddingEncoder, l2_normalize
from adaptiverag.generation import LoadedLLMArtifacts, LocalLLM
from adaptiverag.retrieval import DenseRetriever, FaissIndex, RetrievedChunk


class _KeywordEmbedder:
    """Deterministic orthogonal-ish keyword embedder for controlled retrieval tests."""

    def encode(
        self,
        sentences: list[str],
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        del batch_size, convert_to_numpy, show_progress_bar
        rows = []
        for text in sentences:
            low = text.lower()
            rows.append(
                [
                    float(low.count("normandy") + low.count("rollo") + low.count("911")),
                    float(low.count("python") + low.count("typing")),
                    float(low.count("mars") + low.count("rover")),
                    0.05,
                ]
            )
        arr = np.asarray(rows, dtype=np.float32)
        return l2_normalize(arr) if normalize_embeddings else arr


class _FakeAdaptiveTokenizer:
    pad_token_id = 0
    eos_token_id = 2
    chat_template = None

    def __init__(self, response_map: dict[str, str], default_response: str) -> None:
        self._responses = response_map
        self._default = default_response
        self._id_to_text: dict[int, str] = {}
        self._next_id = 100

    def __call__(
        self,
        text: str,
        return_tensors: str | None = None,
        truncation: bool = True,
        max_length: int = 1024,
        add_special_tokens: bool = True,
    ) -> dict[str, Any]:
        del truncation, max_length, add_special_tokens
        chosen = self._default
        for marker, reply in self._responses.items():
            if marker in text:
                chosen = reply
                break
        tok_id = self._next_id
        self._next_id += 1
        self._id_to_text[tok_id] = chosen
        if return_tensors == "pt":
            t = torch.tensor([[10, tok_id]], dtype=torch.long)
            return {"input_ids": t, "attention_mask": torch.ones_like(t)}
        return {"input_ids": [10, tok_id]}

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        if not token_ids:
            return ""
        return self._id_to_text.get(int(token_ids[-1]), self._default)


class _FakeAdaptiveCausalModel:
    def __init__(self) -> None:
        self.generate_calls = 0

    def generate(self, **kwargs: Any) -> torch.Tensor:
        self.generate_calls += 1
        input_ids = kwargs["input_ids"]
        # Echo the encoded response marker id as the generated token.
        tok = input_ids[:, -1:]
        return torch.cat([input_ids, tok], dim=1)


def _make_mock_llm(
    response_map: dict[str, str] | None = None,
    default_response: str = "Rollo became the first ruler of Normandy in 911.",
) -> tuple[LocalLLM, _FakeAdaptiveCausalModel]:
    model = _FakeAdaptiveCausalModel()
    tokenizer = _FakeAdaptiveTokenizer(response_map or {}, default_response)

    def _loader(name: str) -> LoadedLLMArtifacts:
        return LoadedLLMArtifacts(
            model=model,
            tokenizer=tokenizer,
            is_encoder_decoder=False,
            model_name=name,
        )

    llm = LocalLLM(
        model_name="Qwen/Qwen2.5-0.5B-Instruct",
        device="cpu",
        seed=42,
        model_loader=_loader,
    )
    return llm, model


def test_relevance_and_support_are_distinct_signals() -> None:
    question = "Who became the first ruler of Normandy in 911?"
    relevant_chunks = [
        RetrievedChunk(
            chunk=Chunk(
                chunk_id="c0",
                text="Rollo became the first ruler of Normandy in 911.",
                source="normans.txt",
            ),
            score=0.85,
            rank=1,
        )
    ]
    rel = evaluate_relevance(question, relevant_chunks)
    assert rel.score > 0.75
    assert rel.top1_similarity == pytest.approx(0.85)
    assert rel.question_term_coverage > 0.8

    # High relevance does NOT guarantee support if the answer hallucinates entities/dates.
    grounded = evaluate_support(
        question,
        "Rollo became the first ruler of Normandy in 911.",
        relevant_chunks,
    )
    hallucinated = evaluate_support(
        question,
        "Charles Martel reigned in 892 as king.",
        relevant_chunks,
    )
    assert grounded.score > 0.85
    assert hallucinated.score < 0.25
    assert hallucinated.novel_answer_support == 0.0
    assert hallucinated.numeric_consistency == 0.0


def test_support_detects_missing_and_contradictory_evidence() -> None:
    question = "Was Rollo the first ruler of Normandy in 911?"
    empty_support = evaluate_support(question, "Rollo ruled Normandy.", [])
    assert empty_support.score == 0.0

    # Polarity contradiction: evidence explicitly negates the claim.
    negated_evidence = [
        RetrievedChunk(
            chunk=Chunk(
                chunk_id="neg_0",
                text="Rollo was not the ruler of Normandy in 911.",
                source="contra.txt",
            ),
            score=0.90,
            rank=1,
        )
    ]
    contra = evaluate_support(
        question,
        "Rollo was the ruler of Normandy in 911.",
        negated_evidence,
    )
    assert contra.contradiction_detected is True
    assert contra.contradiction_score >= 0.50
    assert contra.score == 0.0
    assert contra.contradiction_reason is not None

    # Numeric contradiction: conflicting year on matching entity sentence.
    year_evidence = [
        RetrievedChunk(
            chunk=Chunk(
                chunk_id="num_0",
                text="Rollo became ruler of Normandy in 911.",
                source="dates.txt",
            ),
            score=0.88,
            rank=1,
        )
    ]
    num_contra = evaluate_support(
        question,
        "Rollo became ruler of Normandy in 1066.",
        year_evidence,
    )
    assert num_contra.contradiction_detected is True
    assert num_contra.score == 0.0

    # Generator self-abstention phrase maps to zero support.
    refusal = evaluate_support(
        question,
        "Insufficient evidence in the provided passages.",
        year_evidence,
    )
    assert refusal.answer_claims_insufficient is True
    assert refusal.score == 0.0


def test_evidence_evaluator_emits_all_three_decisions() -> None:
    evaluator = EvidenceEvaluator(
        EvidenceGateConfig(
            relevance_answer_threshold=0.60,
            relevance_abstain_threshold=0.25,
            support_answer_threshold=0.60,
            support_abstain_threshold=0.25,
        )
    )
    question = "Who ruled Normandy in 911?"

    # 1) ANSWER
    strong = [
        RetrievedChunk(
            chunk=Chunk(
                chunk_id="strong",
                text="Rollo became the first ruler of Normandy in 911.",
                source="s.txt",
            ),
            score=0.90,
            rank=1,
        )
    ]
    pre_ok = evaluator.decide_pre_generation(question, strong, can_retrieve_more=True)
    assert pre_ok.decision == Decision.ANSWER
    post_ok = evaluator.decide_post_generation(
        question,
        "Rollo ruled Normandy in 911.",
        strong,
        relevance=pre_ok.relevance,
        can_retrieve_more=True,
    )
    assert post_ok.decision == Decision.ANSWER

    # 2) RETRIEVE_MORE (borderline relevance in [0.25, 0.60) with budget left)
    borderline = [
        RetrievedChunk(
            chunk=Chunk(
                chunk_id="mid",
                text="Normandy is a coastal region in northern France.",
                source="m.txt",
            ),
            score=0.50,
            rank=1,
        )
    ]
    pre_more = evaluator.decide_pre_generation(question, borderline, can_retrieve_more=True)
    assert pre_more.decision == Decision.RETRIEVE_MORE

    # 3) ABSTAIN (very weak/irrelevant below abstain_threshold, or exhausted budget)
    irrelevant = [
        RetrievedChunk(
            chunk=Chunk(
                chunk_id="bad",
                text="Mars rovers collect soil samples.",
                source="mars.txt",
            ),
            score=0.10,
            rank=1,
        )
    ]
    pre_abstain = evaluator.decide_pre_generation(question, irrelevant, can_retrieve_more=True)
    assert pre_abstain.decision == Decision.ABSTAIN
    pre_exhausted = evaluator.decide_pre_generation(question, borderline, can_retrieve_more=False)
    assert pre_exhausted.decision == Decision.ABSTAIN


def test_adaptive_rag_answer_and_retrieve_more_expansion_with_provenance(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Build a corpus where initial top_k=1 retrieves a weak/borderline chunk or
    # where post-generation support improves when expanded top_k=3 brings in the answer chunk.
    chunks = [
        Chunk(
            chunk_id="c_borderline",
            text="Normandy is a region in France with rich history.",
            source="docs/region.txt",
            metadata={"section": "intro"},
        ),
        Chunk(
            chunk_id="c_python",
            text="Python typing improves static code checks.",
            source="docs/python.txt",
            metadata={"section": "dev"},
        ),
        Chunk(
            chunk_id="c_gold",
            text="Rollo became the first ruler of Normandy in 911.",
            source="docs/normans.txt",
            metadata={"section": "rulers", "page": "2"},
        ),
    ]

    # Custom deterministic index returning c_borderline at k=1, then adding c_gold at k=3.
    class _StagedIndex(FaissIndex):
        def __init__(self) -> None:
            super().__init__(index=None, chunks=chunks, dimension=4)

        def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[RetrievedChunk]:
            del query_embedding
            ordered = [
                RetrievedChunk(chunk=chunks[0], score=0.72, rank=1),
                RetrievedChunk(chunk=chunks[1], score=0.35, rank=2),
                RetrievedChunk(chunk=chunks[2], score=0.68, rank=3),
            ]
            return ordered[:top_k]

    encoder = EmbeddingEncoder(model_loader=_KeywordEmbedder)
    retriever = DenseRetriever(
        encoder=encoder,
        index=_StagedIndex(),
        default_top_k=1,
        retrieve_more_k=3,
    )
    # Round 0 only has c_borderline (does not mention Rollo -> low novel_answer_support),
    # whereas Round 1 retrieves c_gold (contains Rollo -> high support).
    llm, model = _make_mock_llm(
        default_response="Rollo became the first ruler of Normandy in 911.",
    )
    evaluator = EvidenceEvaluator(
        EvidenceGateConfig(
            relevance_answer_threshold=0.40,
            relevance_abstain_threshold=0.15,
            support_answer_threshold=0.75,
            support_abstain_threshold=0.40,
        )
    )
    adaptive = AdaptiveRAG(
        retriever=retriever,
        llm=llm,
        evaluator=evaluator,
        initial_k=1,
        retrieve_more_k=3,
        max_retrieve_rounds=1,
        unload_encoder_before_generation=True,
        seed=42,
    )

    with caplog.at_level(logging.INFO, logger="adaptiverag"):
        result = adaptive.answer("Who became the first ruler of Normandy in 911?")

    assert isinstance(result, AdaptiveResult)
    assert result.decision == Decision.ANSWER
    assert result.abstained is False
    assert result.answer == "Rollo became the first ruler of Normandy in 911."
    assert result.decision_history == (Decision.RETRIEVE_MORE, Decision.ANSWER)
    assert result.retrieval_rounds_used == 2
    assert len(result.round_traces) == 2
    assert result.round_traces[0].decision == Decision.RETRIEVE_MORE
    assert result.round_traces[1].decision == Decision.ANSWER
    assert model.generate_calls == 2
    assert "docs/normans.txt" in result.sources
    assert result.source_metadata[2]["page"] == "2"
    assert encoder.is_loaded is False
    assert "adaptive_rag decision=ANSWER" in caplog.text


def test_adaptive_rag_avoids_infinite_loop_and_abstains_on_exhaustion_or_missing() -> None:
    chunks = [
        Chunk(chunk_id="d0", text="Python typing guide.", source="p.txt"),
        Chunk(chunk_id="d1", text="Mars rover mission overview.", source="m.txt"),
    ]
    config = load_config()
    encoder = EmbeddingEncoder.from_config(config, model_loader=_KeywordEmbedder)
    retriever = DenseRetriever.from_chunks(
        chunks=chunks,
        encoder=encoder,
        default_top_k=1,
        retrieve_more_k=5,
    )
    llm, model = _make_mock_llm(default_response="Rollo ruled Normandy in 911.")
    evaluator = EvidenceEvaluator(
        EvidenceGateConfig(
            relevance_answer_threshold=0.60,
            relevance_abstain_threshold=0.10,
            support_answer_threshold=0.60,
            support_abstain_threshold=0.25,
        )
    )

    # Even with max_retrieve_rounds=5, loop terminates cleanly once corpus/budget exhausts.
    adaptive = AdaptiveRAG(
        retriever=retriever,
        llm=llm,
        evaluator=evaluator,
        initial_k=1,
        retrieve_more_k=5,
        max_retrieve_rounds=5,
        seed=42,
    )
    result = adaptive.answer("Who became ruler of Normandy in 911?")
    assert result.decision == Decision.ABSTAIN
    assert result.abstained is True
    assert result.answer == ABSTAIN_MESSAGE
    assert result.retrieval_rounds_used <= 2  # Corpus only has 2 chunks -> stops expanding.
    assert model.generate_calls == 0  # Pre-generation gate skipped unnecessary LLM calls.

    # Empty corpus abstains immediately without calling LLM.
    class _EmptyIndex(FaissIndex):
        def __init__(self) -> None:
            super().__init__(index=None, chunks=[], dimension=4)

        def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[RetrievedChunk]:
            del query_embedding, top_k
            return []

    empty_retriever = DenseRetriever(encoder=encoder, index=_EmptyIndex(), default_top_k=1, retrieve_more_k=3)
    empty_adaptive = AdaptiveRAG(retriever=empty_retriever, llm=llm, evaluator=evaluator, max_retrieve_rounds=2)
    empty_res = empty_adaptive.answer("Any question?")
    assert empty_res.decision == Decision.ABSTAIN
    assert empty_res.retrieval_rounds_used == 1
    assert model.generate_calls == 0


def test_adaptive_rag_contradiction_abstains_even_with_high_relevance() -> None:
    chunks = [
        Chunk(
            chunk_id="c_contra",
            text="Rollo was not the ruler of Normandy in 911.",
            source="contra.txt",
        )
    ]
    config = load_config()
    encoder = EmbeddingEncoder.from_config(config, model_loader=_KeywordEmbedder)
    retriever = DenseRetriever.from_chunks(chunks=chunks, encoder=encoder, default_top_k=1, retrieve_more_k=2)
    llm, _ = _make_mock_llm(default_response="Rollo was the ruler of Normandy in 911.")
    adaptive = AdaptiveRAG(retriever=retriever, llm=llm, max_retrieve_rounds=1, seed=42)

    result = adaptive.answer("Who was ruler of Normandy in 911?")
    assert result.decision == Decision.ABSTAIN
    assert result.abstained is True
    assert result.support is not None
    assert result.support.contradiction_detected is True


def test_ablation_switches_and_optional_scorers() -> None:
    question = "Who ruled Normandy in 911?"
    chunks = [
        RetrievedChunk(
            chunk=Chunk(chunk_id="c0", text="Rollo ruled Normandy in 911.", source="s.txt"),
            score=0.80,
            rank=1,
        )
    ]

    class _FakeRelScorer:
        def score_pairs(self, query: str, passages: list[str]) -> list[float]:
            del query, passages
            return [2.0]  # sigmoid(2.0) ~= 0.8808

    class _FakeNLIScorer:
        def score_pair(self, premise: str, hypothesis: str) -> NLIScores:
            del premise, hypothesis
            return NLIScores(entailment=0.90, contradiction=0.05, neutral=0.05)

    # Ablate retrieval score off while keeping lexical coverage + cross-encoder.
    ablation_cfg = EvidenceGateConfig(
        use_retrieval_score=False,
        use_numeric_consistency=False,
        use_contradiction_check=False,
        relevance_weights=RelevanceWeights(
            top1_similarity=0.45,
            mean_similarity=0.15,
            question_coverage=0.50,
            cross_encoder=0.50,
        ),
        support_weights=SupportWeights(
            novel_answer_support=0.50,
            answer_term_coverage=0.20,
            numeric_consistency=0.0,
            nli_entailment=0.30,
        ),
    )
    evaluator = EvidenceEvaluator(
        config=ablation_cfg,
        relevance_scorer=_FakeRelScorer(),
        nli_scorer=_FakeNLIScorer(),
    )
    rel = evaluator.evaluate_relevance(question, chunks)
    assert "top1_similarity" not in rel.active_signals
    assert "question_term_coverage" in rel.active_signals
    assert rel.cross_encoder_score == pytest.approx(1.0 / (1.0 + np.exp(-2.0)), abs=1e-4)

    sup = evaluator.evaluate_support(question, "Rollo ruled Normandy in 911.", chunks)
    assert "numeric_consistency" not in sup.active_signals
    assert "contradiction_score" not in sup.active_signals
    assert sup.nli_entailment == pytest.approx(0.90)

    # Disabling both gates lets AdaptiveRAG pass through like conventional RAG.
    passthrough_eval = EvidenceEvaluator(
        EvidenceGateConfig(use_relevance_signal=False, use_support_signal=False)
    )
    pre = passthrough_eval.decide_pre_generation(question, chunks, can_retrieve_more=True)
    post = passthrough_eval.decide_post_generation(
        question, "Unsupported guess.", chunks, relevance=pre.relevance, can_retrieve_more=True
    )
    assert pre.decision == Decision.ANSWER
    assert post.decision == Decision.ANSWER


def test_adaptive_rag_is_deterministic_with_fixed_seed() -> None:
    chunks = [
        Chunk(chunk_id="c0", text="Rollo became ruler of Normandy in 911.", source="n.txt"),
        Chunk(chunk_id="c1", text="Python runs on CPU.", source="p.txt"),
    ]
    config = load_config()

    def _run_once() -> AdaptiveResult:
        encoder = EmbeddingEncoder.from_config(config, model_loader=_KeywordEmbedder)
        retriever = DenseRetriever.from_chunks(chunks=chunks, encoder=encoder, default_top_k=1, retrieve_more_k=2)
        llm, _ = _make_mock_llm(default_response="Rollo became ruler of Normandy in 911.")
        adaptive = AdaptiveRAG.from_config(config=config, retriever=retriever, llm=llm)
        return adaptive.answer("Who became ruler of Normandy in 911?")

    first = _run_once()
    second = _run_once()
    assert first.decision == second.decision
    assert first.answer == second.answer
    assert first.decision_history == second.decision_history
    assert first.relevance == second.relevance
    assert first.support == second.support
    assert [c.chunk.chunk_id for c in first.retrieved_chunks] == [
        c.chunk.chunk_id for c in second.retrieved_chunks
    ]


def test_rhine_and_southern_california_false_contradiction_regressions() -> None:
    # Regression 1: Rhine (57300911947a6a140053cfb6) — background negated sentence
    # sharing generic terms ("rhine", "century", "period") must not override verbatim support.
    rhine_hits = [
        RetrievedChunk(
            chunk=Chunk(
                chunk_id="squad_rhine_p0035_9ac35fc3",
                text=(
                    "The Rhine was not known to Herodotus and first enters the historical "
                    "period in the 1st century BC in Roman-era geography."
                ),
                source="squad_v2/Rhine",
            ),
            score=0.68,
            rank=1,
        ),
        RetrievedChunk(
            chunk=Chunk(
                chunk_id="squad_rhine_p0038_3ce89a83",
                text=(
                    "Germanic tribes crossed the Rhine in the Migration period, by the 5th "
                    "century establishing the kingdoms of Francia on the Lower Rhine, "
                    "Burgundy on the Upper Rhine and Alemannia on the High Rhine."
                ),
                source="squad_v2/Rhine",
            ),
            score=0.65,
            rank=2,
        ),
    ]
    rhine_support = evaluate_support(
        "When did Germanic tribes cross the Rhine to migrate?",
        (
            "The Germanic tribes crossed the Rhine in the Migration period, by the 5th "
            "century establishing the kingdoms of Francia on the Lower Rhine, Burgundy "
            "on the Upper Rhine, and Alemannia on the High Rhine."
        ),
        rhine_hits,
    )
    assert rhine_support.contradiction_detected is False
    assert rhine_support.contradiction_score == 0.0
    assert rhine_support.score >= 0.95

    # Regression 2: Southern_California (5705e33f52bb891400689650) — unrelated negated
    # county definition sentence must not veto supported border description.
    socal_hits = [
        RetrievedChunk(
            chunk=Chunk(
                chunk_id="squad_southern_california_p0001_d37c3d36",
                text=(
                    "The 8- and 10-county definitions are not used for the greater Southern "
                    "California Megaregion, one of the 11 megaregions of the United States."
                ),
                source="squad_v2/Southern_California",
            ),
            score=0.50,
            rank=1,
        ),
        RetrievedChunk(
            chunk=Chunk(
                chunk_id="squad_southern_california_p0003_053c56cc",
                text=(
                    "To the east is the Colorado Desert and the Colorado River at the border "
                    "with Arizona, and the Mojave Desert at the border with the state of Nevada. "
                    "To the south is the Mexico–United States border."
                ),
                source="squad_v2/Southern_California",
            ),
            score=0.45,
            rank=2,
        ),
    ]
    socal_support = evaluate_support(
        "What is the name of the area past the border that the megaregion extends into?",
        (
            "The megaregion extends into the Colorado Desert and the Colorado River at "
            "the border with Arizona, as well as the Mexico–United States border."
        ),
        socal_hits,
    )
    assert socal_support.contradiction_detected is False
    assert socal_support.contradiction_score == 0.0
    assert socal_support.score >= 0.85


def test_genuine_contradictions_negation_dates_numbers_entities() -> None:
    # 1) Negation contradiction on matching claim
    neg_ev = [
        RetrievedChunk(
            chunk=Chunk(
                chunk_id="neg",
                text="Rollo did not conquer Rome and never entered Italy.",
                source="s.txt",
            ),
            score=0.85,
            rank=1,
        )
    ]
    neg_sup = evaluate_support(
        "Did Rollo conquer Rome?",
        "Rollo conquered Rome and entered Italy.",
        neg_ev,
    )
    assert neg_sup.contradiction_detected is True
    assert neg_sup.contradiction_score >= 0.50
    assert neg_sup.score == 0.0

    # 2) Conflicting date
    date_ev = [
        RetrievedChunk(
            chunk=Chunk(
                chunk_id="date",
                text="Guido van Rossum created Python in 1991 at CWI.",
                source="s.txt",
            ),
            score=0.90,
            rank=1,
        )
    ]
    date_sup = evaluate_support("When was Python created?", "Python was created in 1998.", date_ev)
    assert date_sup.contradiction_detected is True
    assert date_sup.contradiction_score >= 0.50
    assert date_sup.score == 0.0

    # 3) Conflicting number / count
    num_ev = [
        RetrievedChunk(
            chunk=Chunk(
                chunk_id="num",
                text="Oxygen is a chemical element with atomic number 8.",
                source="s.txt",
            ),
            score=0.90,
            rank=1,
        )
    ]
    num_sup = evaluate_support(
        "What is the atomic number of oxygen?",
        "Oxygen has atomic number 12.",
        num_ev,
    )
    assert num_sup.contradiction_detected is True
    assert num_sup.contradiction_score >= 0.50
    assert num_sup.score == 0.0

    # 4) Conflicting entity (explicit refutation + unsupported novel entity)
    ent_ev = [
        RetrievedChunk(
            chunk=Chunk(
                chunk_id="ent",
                text="The Fogg Museum of Art was not designed by Le Corbusier; it was designed by Coolidge.",
                source="s.txt",
            ),
            score=0.88,
            rank=1,
        )
    ]
    ent_sup = evaluate_support(
        "Who designed the Fogg Museum of Art?",
        "The Fogg Museum of Art was designed by Le Corbusier.",
        ent_ev,
    )
    assert ent_sup.contradiction_detected is True
    assert ent_sup.contradiction_score >= 0.50
    assert ent_sup.score == 0.0
