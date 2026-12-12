"""Real CPU smoke test for Phase 4 (DirectLLM + BaselineRAG).

Checks available RAM and disk space before downloading or loading weights,
never keeps the embedding model and LLM loaded simultaneously, and prints
measured latencies, token counts, and RSS memory usage.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from adaptiverag.common.config import load_config
from adaptiverag.common.logging_utils import configure_logging
from adaptiverag.common.memory import get_process_memory_mb
from adaptiverag.common.types import Chunk
from adaptiverag.embeddings import EmbeddingEncoder
from adaptiverag.generation import BaselineRAG, DirectLLM, LocalLLM
from adaptiverag.retrieval import DenseRetriever


_process_rss_mb = get_process_memory_mb


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Real CPU smoke test for Phase 4.")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Require cached local model files only (sets HF_HUB_OFFLINE=1).",
    )
    args = parser.parse_args(argv)
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"

    config = load_config()
    configure_logging(level="INFO")

    chunks = [
        Chunk(
            chunk_id="squad_demo_0",
            text=(
                "The Normans were the people who in the 10th and 11th centuries gave "
                "their name to Normandy, a region in France. Their leader Rollo became "
                "the first ruler of Normandy in 911 under King Charles the Simple."
            ),
            source="demo/normans.txt",
            metadata={"topic": "Normans"},
        ),
        Chunk(
            chunk_id="squad_demo_1",
            text=(
                "Python 3.12 was released in October 2023 with improved error messages "
                "and performance enhancements."
            ),
            source="demo/python.txt",
            metadata={"topic": "Python"},
        ),
        Chunk(
            chunk_id="squad_demo_2",
            text=(
                "FAISS (Facebook AI Similarity Search) is a library for efficient "
                "similarity search and clustering of dense vectors."
            ),
            source="demo/faiss.txt",
            metadata={"topic": "FAISS"},
        ),
    ]

    # Step 1: Encode corpus with EmbeddingEncoder, build FAISS index.
    encoder = EmbeddingEncoder.from_config(config, local_files_only=args.offline)
    retriever = DenseRetriever.from_chunks(
        chunks=chunks,
        encoder=encoder,
        index_type=config.retrieval.index_type,
        default_top_k=2,
        retrieve_more_k=3,
    )
    rss_after_embed, peak_after_embed = _process_rss_mb()

    # Step 2: Run BaselineRAG with unload_encoder_before_generation=True so encoder
    # is unloaded before LocalLLM loads weights.
    llm = LocalLLM.from_config(
        config,
        max_input_tokens=512,
        dtype="auto",
        timeout_seconds=90.0,
        allow_fallback=False,
        local_files_only=args.offline,
    )
    rag = BaselineRAG.from_config(
        config=config,
        retriever=retriever,
        llm=llm,
        unload_encoder_before_generation=True,
    )

    question = "Who became the first ruler of Normandy in 911?"
    rag_result = rag.answer(question, top_k=2)
    encoder_unloaded_before_llm = not encoder.is_loaded
    llm_loaded_after_rag = llm.is_loaded
    rss_after_rag, peak_after_rag = _process_rss_mb()

    direct = DirectLLM.from_config(config, llm=llm)
    direct_result = direct.answer(question)
    rss_after_direct, peak_after_direct = _process_rss_mb()

    llm.unload()
    llm_unloaded_at_end = not llm.is_loaded
    rss_after_unload, peak_after_unload = _process_rss_mb()

    summary = {
        "offline": args.offline,
        "question": question,
        "unload_checks": {
            "encoder_unloaded_after_retrieval": encoder_unloaded_before_llm,
            "llm_loaded_after_rag": llm_loaded_after_rag,
            "llm_unloaded_at_end": llm_unloaded_at_end,
        },
        "direct_llm": {
            "model_name": direct_result.model_name,
            "answer": direct_result.answer,
            "input_tokens": direct_result.input_tokens,
            "output_tokens": direct_result.output_tokens,
            "generation_latency_s": round(direct_result.generation_latency_s, 3),
            "total_latency_s": round(direct_result.total_latency_s, 3),
        },
        "baseline_rag": {
            "model_name": rag_result.model_name,
            "answer": rag_result.answer,
            "sources": list(rag_result.sources),
            "retrieved": [
                {
                    "rank": item.rank,
                    "chunk_id": item.chunk.chunk_id,
                    "source": item.chunk.source,
                    "score": round(item.score, 4),
                    "text": item.chunk.text,
                }
                for item in rag_result.retrieved_chunks
            ],
            "input_tokens": rag_result.input_tokens,
            "output_tokens": rag_result.output_tokens,
            "retrieval_latency_s": round(rag_result.retrieval_latency_s, 3),
            "generation_latency_s": round(rag_result.generation_latency_s, 3),
            "total_latency_s": round(rag_result.total_latency_s, 3),
        },
        "memory_mb": {
            "after_embedding_rss": round(rss_after_embed, 1),
            "after_embedding_peak": round(peak_after_embed, 1),
            "after_rag_rss": round(rss_after_rag, 1),
            "after_rag_peak": round(peak_after_rag, 1),
            "after_direct_rss": round(rss_after_direct, 1),
            "after_direct_peak": round(peak_after_direct, 1),
            "after_unload_rss": round(rss_after_unload, 1),
            "after_unload_peak": round(peak_after_unload, 1),
        },
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
