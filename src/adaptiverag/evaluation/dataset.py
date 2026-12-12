"""Official SQuAD 2.0 dataset downloading, parsing, and leak-free splitting."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
import hashlib
import json
import logging
from pathlib import Path
import random
import re
from typing import Any

from adaptiverag.common.hf_cache import is_offline_env
from adaptiverag.common.types import Chunk

logger = logging.getLogger(__name__)

SQUAD_V2_DEV_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"
SQUAD_V2_TRAIN_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v2.0.json"
_SLUG_RE = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True)
class SquadExample:
    """One SQuAD 2.0 question paired with its gold context and answer labels."""

    question_id: str
    title: str
    context_id: str
    context: str
    question: str
    answers: tuple[str, ...]
    is_impossible: bool


@dataclass(frozen=True)
class DatasetSplitMetadata:
    """Provenance and split counts for a prepared SQuAD 2.0 evaluation bundle."""

    dataset_name: str
    version: str
    source_url: str
    raw_file: str
    corpus_mode: str
    n_distractors: int
    preprocessing: str
    total_articles: int
    total_examples: int
    validation_count: int
    test_count: int
    validation_impossible_count: int
    test_impossible_count: int
    corpus_chunk_count: int
    seed: int
    val_fraction: float


@dataclass(frozen=True)
class SquadDatasetBundle:
    """Prepared validation/test splits and retrieval corpora."""

    validation: tuple[SquadExample, ...]
    test: tuple[SquadExample, ...]
    corpus_chunks: tuple[Chunk, ...]
    metadata: DatasetSplitMetadata
    validation_corpus_chunks: tuple[Chunk, ...] = ()
    test_corpus_chunks: tuple[Chunk, ...] = ()


def _slugify(value: str) -> str:
    slug = _SLUG_RE.sub("_", value.lower()).strip("_")
    return slug[:40] or "article"


def _make_context_id(title: str, para_index: int, context: str) -> str:
    digest = hashlib.sha1(f"{title}\n{context}".encode("utf-8")).hexdigest()[:8]
    return f"squad_{_slugify(title)}_p{para_index:04d}_{digest}"


def download_squad_v2(
    raw_dir: Path,
    split: str = "dev",
    *,
    force: bool = False,
    local_files_only: bool = False,
    timeout_seconds: float = 60.0,
) -> Path:
    """Download SQuAD 2.0 JSON into ``raw_dir`` if not already cached locally."""
    if split not in {"dev", "train"}:
        raise ValueError(f"split must be 'dev' or 'train'; got '{split}'.")

    url = SQUAD_V2_DEV_URL if split == "dev" else SQUAD_V2_TRAIN_URL
    filename = "dev-v2.0.json" if split == "dev" else "train-v2.0.json"
    target_dir = raw_dir.resolve()
    target_path = target_dir / filename

    if not force and target_path.is_file() and target_path.stat().st_size > 0:
        logger.info("Using cached SQuAD 2.0 file: %s", target_path)
        return target_path

    if local_files_only or is_offline_env():
        raise FileNotFoundError(
            f"Offline mode enabled and SQuAD 2.0 file is missing: {target_path}"
        )

    import httpx2

    target_dir.mkdir(parents=True, exist_ok=True)
    temp_path = target_path.with_suffix(".json.part")
    logger.info("Downloading SQuAD 2.0 (%s) from %s -> %s", split, url, target_path)
    with httpx2.stream("GET", url, follow_redirects=True, timeout=timeout_seconds) as resp:
        resp.raise_for_status()
        with temp_path.open("wb") as handle:
            for chunk in resp.iter_bytes(65536):
                handle.write(chunk)

    # Validate JSON structure before finalizing target file.
    parsed = json.loads(temp_path.read_text(encoding="utf-8"))
    if not isinstance(parsed, dict) or "data" not in parsed:
        raise ValueError(f"Invalid SQuAD 2.0 JSON structure downloaded from {url}.")

    temp_path.replace(target_path)
    return target_path


def parse_squad_v2(json_path: Path) -> tuple[list[SquadExample], list[Chunk], str]:
    """Parse a local SQuAD 2.0 JSON file into examples and unique paragraph chunks."""
    resolved = json_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"SQuAD 2.0 JSON file not found: {resolved}")

    payload = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise ValueError(f"Malformed SQuAD 2.0 file: {resolved}")

    version = str(payload.get("version", "v2.0"))
    examples: list[SquadExample] = []
    chunks: list[Chunk] = []

    for article in payload["data"]:
        title = str(article.get("title", "untitled"))
        for para_idx, paragraph in enumerate(article.get("paragraphs", [])):
            context = str(paragraph.get("context", "")).strip()
            if not context:
                continue
            context_id = _make_context_id(title, para_idx, context)
            chunks.append(
                Chunk(
                    chunk_id=context_id,
                    text=context,
                    source=f"squad_v2/{title}",
                    metadata={
                        "dataset": "squad_v2",
                        "title": title,
                        "context_id": context_id,
                        "paragraph_index": str(para_idx),
                    },
                )
            )
            for qa in paragraph.get("qas", []):
                question_id = str(qa["id"])
                question = str(qa["question"]).strip()
                is_impossible = bool(qa.get("is_impossible", False))
                raw_answers = qa.get("answers", []) or []
                seen_ans: set[str] = set()
                dedup_answers: list[str] = []
                for ans in raw_answers:
                    text = str(ans.get("text", "")).strip()
                    if text and text not in seen_ans:
                        seen_ans.add(text)
                        dedup_answers.append(text)
                examples.append(
                    SquadExample(
                        question_id=question_id,
                        title=title,
                        context_id=context_id,
                        context=context,
                        question=question,
                        answers=tuple(dedup_answers),
                        is_impossible=is_impossible,
                    )
                )

    return examples, chunks, version


def _sample_examples(
    pool: list[SquadExample],
    limit: int,
    rng: random.Random,
) -> list[SquadExample]:
    """Deterministically sample up to ``limit`` examples, balancing impossible status."""
    if limit <= 0 or not pool:
        return []
    if len(pool) <= limit:
        ordered = list(pool)
        rng.shuffle(ordered)
        return ordered

    answerable = [ex for ex in pool if not ex.is_impossible]
    impossible = [ex for ex in pool if ex.is_impossible]
    rng.shuffle(answerable)
    rng.shuffle(impossible)

    target_imp = min(len(impossible), limit // 2)
    target_ans = min(len(answerable), limit - target_imp)
    chosen = answerable[:target_ans] + impossible[:target_imp]
    if len(chosen) < limit:
        remaining = answerable[target_ans:] + impossible[target_imp:]
        chosen.extend(remaining[: limit - len(chosen)])
    rng.shuffle(chosen)
    return chosen


def build_evaluation_splits(
    examples: list[SquadExample],
    chunks: list[Chunk],
    *,
    raw_file: str = "",
    version: str = "v2.0",
    source_url: str = SQUAD_V2_DEV_URL,
    seed: int = 42,
    val_fraction: float = 0.5,
    sample_size: int = 200,
    corpus_mode: str = "gold_plus_distractors",
    n_distractors: int = 20,
    allowed_test_titles: set[str] | frozenset[str] | None = None,
) -> SquadDatasetBundle:
    """Split SQuAD 2.0 deterministically by article to prevent context leakage.

    Validation and test splits receive disjoint article titles so no passage or
    document overlaps between threshold fitting (validation) and final testing.
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be strictly between 0 and 1.")
    if sample_size <= 0:
        raise ValueError("sample_size must be positive.")
    if corpus_mode not in {"gold_plus_distractors", "article_index"}:
        raise ValueError(f"Unsupported corpus_mode: {corpus_mode}")
    if n_distractors < 0:
        raise ValueError("n_distractors must be non-negative.")

    by_title: dict[str, list[SquadExample]] = defaultdict(list)
    for ex in examples:
        by_title[ex.title].append(ex)

    titles = sorted(by_title)
    if len(titles) < 2:
        raise ValueError("At least 2 distinct article titles are required for a leak-free split.")

    rng = random.Random(seed)
    rng.shuffle(titles)

    n_val_titles = max(1, min(len(titles) - 1, round(len(titles) * val_fraction)))
    val_titles = set(titles[:n_val_titles])
    test_titles = set(titles[n_val_titles:])
    if allowed_test_titles is not None:
        test_titles = test_titles & set(allowed_test_titles)
        if not test_titles:
            raise ValueError("allowed_test_titles has zero overlap with the test-side article split.")

    val_pool = [ex for t in sorted(val_titles) for ex in by_title[t]]
    test_pool = [ex for t in sorted(test_titles) for ex in by_title[t]]

    val_target = max(1, min(len(val_pool), round(sample_size * val_fraction)))
    test_target = max(1, min(len(test_pool), sample_size - val_target))

    val_examples = _sample_examples(val_pool, val_target, rng)
    test_examples = _sample_examples(test_pool, test_target, rng)

    chunk_by_id = {c.chunk_id: c for c in chunks}
    if corpus_mode == "article_index":
        val_allowed = {ex.title for ex in val_examples}
        test_allowed = {ex.title for ex in test_examples}
        val_corpus = [c for c in chunks if c.metadata.get("title") in val_allowed]
        test_corpus = [c for c in chunks if c.metadata.get("title") in test_allowed]
        allowed_titles = val_allowed | test_allowed
        selected_chunks = [c for c in chunks if c.metadata.get("title") in allowed_titles]
    else:
        val_gold_ids = {ex.context_id for ex in val_examples}
        test_gold_ids = {ex.context_id for ex in test_examples}

        val_distractors = [c for c in chunks if c.metadata.get("title") not in test_titles and c.chunk_id not in val_gold_ids]
        rng.shuffle(val_distractors)
        val_corpus = [chunk_by_id[cid] for cid in sorted(val_gold_ids) if cid in chunk_by_id] + val_distractors[:n_distractors]

        test_distractors = [c for c in chunks if c.metadata.get("title") not in val_titles and c.chunk_id not in test_gold_ids]
        rng.shuffle(test_distractors)
        test_corpus = [chunk_by_id[cid] for cid in sorted(test_gold_ids) if cid in chunk_by_id] + test_distractors[:n_distractors]

        gold_ids = val_gold_ids | test_gold_ids
        selected_chunks = [chunk_by_id[cid] for cid in sorted(gold_ids) if cid in chunk_by_id]
        distractor_pool = [c for c in chunks if c.chunk_id not in gold_ids]
        rng.shuffle(distractor_pool)
        selected_chunks.extend(distractor_pool[:n_distractors])

    metadata = DatasetSplitMetadata(
        dataset_name="squad_v2",
        version=version,
        source_url=source_url,
        raw_file=raw_file,
        corpus_mode=corpus_mode,
        n_distractors=n_distractors,
        preprocessing=(
            "Article-grouped deterministic split preventing context overlap between "
            "validation and test; balanced answerable/unanswerable sampling per split; "
            "split-isolated validation/test corpora also provided."
        ),
        total_articles=len(titles),
        total_examples=len(examples),
        validation_count=len(val_examples),
        test_count=len(test_examples),
        validation_impossible_count=sum(1 for ex in val_examples if ex.is_impossible),
        test_impossible_count=sum(1 for ex in test_examples if ex.is_impossible),
        corpus_chunk_count=len(selected_chunks),
        seed=seed,
        val_fraction=val_fraction,
    )
    return SquadDatasetBundle(
        validation=tuple(val_examples),
        test=tuple(test_examples),
        corpus_chunks=tuple(selected_chunks),
        metadata=metadata,
        validation_corpus_chunks=tuple(val_corpus),
        test_corpus_chunks=tuple(test_corpus),
    )


def _serialize_chunks(chunks: Sequence[Chunk]) -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": c.chunk_id,
            "text": c.text,
            "source": c.source,
            "metadata": dict(c.metadata),
        }
        for c in chunks
    ]


def _deserialize_chunks(raw: Sequence[dict[str, Any]]) -> tuple[Chunk, ...]:
    return tuple(
        Chunk(
            chunk_id=c["chunk_id"],
            text=c["text"],
            source=c["source"],
            metadata=dict(c.get("metadata", {})),
        )
        for c in raw
    )


def save_dataset_bundle(bundle: SquadDatasetBundle, directory: Path) -> Path:
    """Persist prepared validation/test splits, corpus chunks, and metadata as JSON."""
    out_dir = directory.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "metadata": asdict(bundle.metadata),
        "validation": [asdict(ex) for ex in bundle.validation],
        "test": [asdict(ex) for ex in bundle.test],
        "corpus_chunks": _serialize_chunks(bundle.corpus_chunks),
        "validation_corpus_chunks": _serialize_chunks(bundle.validation_corpus_chunks),
        "test_corpus_chunks": _serialize_chunks(bundle.test_corpus_chunks),
    }
    manifest_path = out_dir / "squad_v2_bundle.json"
    manifest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest_path


def load_dataset_bundle(manifest_path: Path) -> SquadDatasetBundle:
    """Reload a persisted ``SquadDatasetBundle`` from JSON."""
    payload = json.loads(manifest_path.resolve().read_text(encoding="utf-8"))
    meta = DatasetSplitMetadata(**payload["metadata"])
    validation = tuple(
        SquadExample(**{**item, "answers": tuple(item["answers"])})
        for item in payload["validation"]
    )
    test = tuple(
        SquadExample(**{**item, "answers": tuple(item["answers"])})
        for item in payload["test"]
    )
    chunks = _deserialize_chunks(payload["corpus_chunks"])
    val_chunks = _deserialize_chunks(payload.get("validation_corpus_chunks", []))
    test_chunks = _deserialize_chunks(payload.get("test_corpus_chunks", []))
    return SquadDatasetBundle(
        validation=validation,
        test=test,
        corpus_chunks=chunks,
        metadata=meta,
        validation_corpus_chunks=val_chunks,
        test_corpus_chunks=test_chunks,
    )
