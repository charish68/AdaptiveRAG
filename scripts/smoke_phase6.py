"""Small CPU validation-only smoke test for Phase 6 (dataset, metrics, NLI judge).

Keeps the held-out test split untouched and runs models sequentially to stay
within 16 GB RAM (~4 GB free) limits on Windows CPU.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import sys

from adaptiverag.adaptive import AdaptiveRAG
from adaptiverag.common.config import load_config
from adaptiverag.common.hf_cache import inspect_local_model_cache
from adaptiverag.common.logging_utils import configure_logging
from adaptiverag.common.memory import get_process_memory_mb
from adaptiverag.common.seed import set_global_seed
from adaptiverag.embeddings import EmbeddingEncoder
from adaptiverag.evaluation import (
    ExternalNLIJudge,
    HeuristicNLIJudge,
    build_evaluation_splits,
    download_squad_v2,
    evaluate_system,
    load_dataset_bundle,
    parse_squad_v2,
    save_dataset_bundle,
    save_records_csv,
    save_records_jsonl,
    save_summary_json,
)
from adaptiverag.generation import BaselineRAG, DirectLLM, LocalLLM
from adaptiverag.retrieval import DenseRetriever


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 6 validation-only smoke verification.")
    parser.add_argument("--val-limit", type=int, default=4, help="Validation examples to run.")
    parser.add_argument("--offline", action="store_true", help="Require local cached files only.")
    args = parser.parse_args(argv)

    config = load_config()
    configure_logging(level="INFO")
    set_global_seed(config.seed)

    smoke_dir = config.paths.processed_dir / "smoke"
    manifest = smoke_dir / "squad_v2_bundle.json"
    if manifest.is_file():
        bundle = load_dataset_bundle(manifest)
    else:
        bundle = None

    if bundle is None or not bundle.validation_corpus_chunks:
        raw_path = download_squad_v2(
            config.paths.raw_dir,
            split="dev",
            local_files_only=args.offline,
        )
        examples, chunks, version = parse_squad_v2(raw_path)
        bundle = build_evaluation_splits(
            examples,
            chunks,
            raw_file=str(raw_path),
            version=version,
            seed=config.seed,
            val_fraction=config.evaluation.val_fraction,
            sample_size=config.evaluation.smoke_size,
            corpus_mode=config.evaluation.corpus_mode,
            n_distractors=config.evaluation.n_distractors,
        )
        save_dataset_bundle(bundle, smoke_dir)

    # Select balanced validation slice while leaving bundle.test completely untouched.
    val_ans = [ex for ex in bundle.validation if not ex.is_impossible]
    val_imp = [ex for ex in bundle.validation if ex.is_impossible]
    half = max(1, args.val_limit // 2)
    val_slice = tuple((val_ans[:half] + val_imp[: args.val_limit - half])[: args.val_limit])

    encoder = EmbeddingEncoder.from_config(config, local_files_only=args.offline)
    retriever = DenseRetriever.from_config(
        chunks=bundle.validation_corpus_chunks or bundle.corpus_chunks,
        config=config,
        encoder=encoder,
    )
    encoder.unload()

    llm = LocalLLM.from_config(
        config,
        max_input_tokens=1280,
        dtype="auto",
        timeout_seconds=90.0,
        allow_fallback=False,
        local_files_only=args.offline,
    )

    nli_cache = inspect_local_model_cache(
        config.confidence.nli_model,
        cache_dir=config.paths.model_cache,
    )
    if nli_cache.status == "complete":
        judge = ExternalNLIJudge.from_config(config, local_files_only=True)
    else:
        judge = HeuristicNLIJudge()

    arms = (
        ("direct_llm", DirectLLM.from_config(config, llm=llm)),
        (
            "conventional_rag",
            BaselineRAG.from_config(
                config,
                retriever=retriever,
                llm=llm,
                max_context_chars=2500,
                unload_encoder_before_generation=False,
            ),
        ),
        (
            "adaptiverag",
            AdaptiveRAG.from_config(
                config,
                retriever=retriever,
                llm=llm,
                max_context_chars=2500,
                unload_encoder_before_generation=False,
            ),
        ),
    )

    out_dir = config.paths.evaluation_dir / "smoke_phase6"
    all_summaries = []
    all_records = []
    for arm_id, system in arms:
        records, metrics = evaluate_system(
            experiment_id=arm_id,
            split="validation_smoke",
            examples=val_slice,
            system=system,
            judge=judge,
            k_values=config.evaluation.k_values,
            seed=config.seed,
            unload_before_judge=True,
        )
        all_records.extend(records)
        all_summaries.append(metrics)

    jsonl_path = save_records_jsonl(all_records, out_dir / "records.jsonl")
    csv_path = save_records_csv(all_records, out_dir / "records.csv")
    summary_path = save_summary_json(all_summaries, out_dir / "summary.json")
    rss_now, peak_rss = get_process_memory_mb()

    print(
        json.dumps(
            {
                "dataset_metadata": asdict(bundle.metadata),
                "validation_smoke_count": len(val_slice),
                "judge_type": (
                    "ExternalNLIJudge"
                    if isinstance(judge, ExternalNLIJudge)
                    else "HeuristicNLIJudge"
                ),
                "nli_cache_status": nli_cache.status,
                "artifacts": {
                    "jsonl": str(jsonl_path),
                    "csv": str(csv_path),
                    "summary": str(summary_path),
                },
                "memory_mb": {"rss_end": round(rss_now, 1), "peak_rss": round(peak_rss, 1)},
                "summaries": [asdict(m) for m in all_summaries],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
