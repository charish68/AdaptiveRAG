"""Load and validate YAML configuration.

Paths in the YAML files are relative to the repository root. The loader
resolves them to absolute paths so later modules do not depend on the
process working directory.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml

from adaptiverag.common.types import ExperimentSpec


class ConfigError(ValueError):
    """Raised when a configuration file is missing or inconsistent."""


def project_root() -> Path:
    """Return the repository root that contains ``pyproject.toml``."""
    return Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class PathConfig:
    raw_dir: Path
    processed_dir: Path
    evaluation_dir: Path
    index_dir: Path
    results_dir: Path
    model_cache: Path
    log_dir: Path


@dataclass(frozen=True)
class IngestionConfig:
    chunk_size_words: int
    chunk_overlap_words: int
    min_chunk_words: int


@dataclass(frozen=True)
class EmbeddingConfig:
    model_name: str
    normalize: bool
    batch_size: int


@dataclass(frozen=True)
class RetrievalConfig:
    top_k: int
    retrieve_more_k: int
    index_type: str


@dataclass(frozen=True)
class GenerationConfig:
    model_name: str
    fallback_model_name: str
    max_new_tokens: int
    temperature: float
    device: str


@dataclass(frozen=True)
class ConfidenceConfig:
    relevance_model: str
    nli_model: str
    answer_threshold: float | None
    abstain_threshold: float | None


@dataclass(frozen=True)
class AdaptiveConfig:
    max_retrieve_rounds: int


@dataclass(frozen=True)
class EvaluationConfig:
    dataset: str
    corpus_mode: str
    n_distractors: int
    sample_size: int
    smoke_size: int
    submission_size: int
    val_fraction: float
    k_values: tuple[int, ...]


ExperimentConfig = ExperimentSpec


@dataclass(frozen=True)
class AppConfig:
    seed: int
    project_name: str
    paths: PathConfig
    ingestion: IngestionConfig
    embedding: EmbeddingConfig
    retrieval: RetrievalConfig
    generation: GenerationConfig
    confidence: ConfidenceConfig
    adaptive: AdaptiveConfig
    evaluation: EvaluationConfig
    experiments: tuple[ExperimentSpec, ...]


_PATH_KEYS = {f.name for f in fields(PathConfig)}
_CORPUS_MODES = {"gold_plus_distractors", "article_index"}
_INDEX_TYPES = {"IndexFlatIP"}
_DEVICES = {"cpu"}
_DATASETS = {"squad_v2"}


def load_config(
    config_path: Path | None = None,
    override_path: Path | None = None,
    root: Path | None = None,
) -> AppConfig:
    """Load ``default.yaml``, then apply an optional override file.

    Args:
        config_path: Base YAML file. Defaults to ``configs/default.yaml``.
        override_path: Optional YAML whose values replace the base file.
        root: Repository root used to resolve relative paths.

    Returns:
        A validated configuration.

    Raises:
        ConfigError: The file is missing, malformed, or fails a constraint.
    """
    repo = (root or project_root()).resolve()
    base_path = config_path or (repo / "configs" / "default.yaml")
    merged = _read_yaml(base_path)
    if override_path is not None:
        merged = _deep_merge(merged, _read_yaml(override_path))
    return _build_app_config(merged, repo)


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {path}: {exc}") from exc
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ConfigError(f"Config root must be a mapping: {path}")
    return loaded


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        current = merged.get(key)
        if isinstance(current, dict) and isinstance(value, dict):
            merged[key] = _deep_merge(current, value)
        else:
            merged[key] = value
    return merged


def _require_mapping(data: dict[str, Any], key: str) -> dict[str, Any]:
    value = data.get(key)
    if not isinstance(value, dict):
        raise ConfigError(f"Missing or invalid section: {key}")
    return value


def _take_fields(section: dict[str, Any], cls: type, label: str) -> dict[str, Any]:
    known = {item.name for item in fields(cls)}
    unknown = sorted(set(section) - known)
    if unknown:
        raise ConfigError(f"Unknown keys in {label}: {unknown}")
    missing = sorted(known - set(section))
    if missing:
        raise ConfigError(f"Missing keys in {label}: {missing}")
    return section


def _resolve_paths(section: dict[str, Any], root: Path) -> dict[str, Any]:
    resolved: dict[str, Any] = {}
    for key, value in section.items():
        if not isinstance(value, str) or not value.strip():
            raise ConfigError(f"Path '{key}' must be a non-empty string.")
        path = Path(value)
        resolved[key] = path if path.is_absolute() else (root / path).resolve()
    return resolved


def _build_app_config(data: dict[str, Any], root: Path) -> AppConfig:
    top_known = {
        "seed",
        "project_name",
        "paths",
        "ingestion",
        "embedding",
        "retrieval",
        "generation",
        "confidence",
        "adaptive",
        "evaluation",
        "experiments",
    }
    unknown = sorted(set(data) - top_known)
    if unknown:
        raise ConfigError(f"Unknown top-level keys: {unknown}")
    for key in top_known - {"experiments"}:
        if key not in data:
            raise ConfigError(f"Missing top-level key: {key}")

    paths_raw = _take_fields(_require_mapping(data, "paths"), PathConfig, "paths")
    if set(paths_raw) != _PATH_KEYS:
        raise ConfigError("Path section does not match PathConfig.")
    paths = PathConfig(**_resolve_paths(paths_raw, root))

    ingestion = IngestionConfig(
        **_take_fields(_require_mapping(data, "ingestion"), IngestionConfig, "ingestion")
    )
    embedding = EmbeddingConfig(
        **_take_fields(_require_mapping(data, "embedding"), EmbeddingConfig, "embedding")
    )
    retrieval = RetrievalConfig(
        **_take_fields(_require_mapping(data, "retrieval"), RetrievalConfig, "retrieval")
    )
    generation = GenerationConfig(
        **_take_fields(_require_mapping(data, "generation"), GenerationConfig, "generation")
    )
    confidence_raw = _take_fields(
        _require_mapping(data, "confidence"), ConfidenceConfig, "confidence"
    )
    confidence = ConfidenceConfig(**confidence_raw)
    adaptive = AdaptiveConfig(
        **_take_fields(_require_mapping(data, "adaptive"), AdaptiveConfig, "adaptive")
    )
    evaluation_raw = _take_fields(
        _require_mapping(data, "evaluation"), EvaluationConfig, "evaluation"
    )
    k_values = evaluation_raw["k_values"]
    if (
        not isinstance(k_values, list)
        or not k_values
        or not all(isinstance(k, int) and not isinstance(k, bool) and k > 0 for k in k_values)
    ):
        raise ConfigError("evaluation.k_values must be a non-empty list of positive integers.")
    evaluation = EvaluationConfig(**{**evaluation_raw, "k_values": tuple(k_values)})

    raw_seed = data["seed"]
    if isinstance(raw_seed, bool) or not isinstance(raw_seed, int):
        raise ConfigError("seed must be an integer.")

    experiments = _parse_experiments(data.get("experiments", []))
    config = AppConfig(
        seed=raw_seed,
        project_name=str(data["project_name"]),
        paths=paths,
        ingestion=ingestion,
        embedding=embedding,
        retrieval=retrieval,
        generation=generation,
        confidence=confidence,
        adaptive=adaptive,
        evaluation=evaluation,
        experiments=experiments,
    )
    _validate(config)
    return config


def _parse_experiments(raw: Any) -> tuple[ExperimentSpec, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ConfigError("experiments must be a list.")
    parsed: list[ExperimentSpec] = []
    seen: set[str] = set()
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ConfigError(f"experiments[{index}] must be a mapping.")
        fields_for_item = _take_fields(item, ExperimentSpec, f"experiments[{index}]")
        spec = ExperimentSpec(**fields_for_item)
        if spec.id in seen:
            raise ConfigError(f"Duplicate experiment id: {spec.id}")
        seen.add(spec.id)
        parsed.append(spec)
    return tuple(parsed)


def _validate(config: AppConfig) -> None:
    if config.seed < 0:
        raise ConfigError("seed must be non-negative.")
    if config.ingestion.chunk_size_words <= 0:
        raise ConfigError("chunk_size_words must be positive.")
    if config.ingestion.chunk_overlap_words < 0:
        raise ConfigError("chunk_overlap_words must be non-negative.")
    if config.ingestion.chunk_overlap_words >= config.ingestion.chunk_size_words:
        raise ConfigError("chunk_overlap_words must be smaller than chunk_size_words.")
    if config.ingestion.min_chunk_words <= 0:
        raise ConfigError("min_chunk_words must be positive.")
    if config.embedding.batch_size <= 0:
        raise ConfigError("batch_size must be positive.")
    if config.retrieval.top_k <= 0 or config.retrieval.retrieve_more_k < config.retrieval.top_k:
        raise ConfigError("retrieve_more_k must be greater than or equal to a positive top_k.")
    if config.retrieval.index_type not in _INDEX_TYPES:
        raise ConfigError(
            f"index_type must be one of {sorted(_INDEX_TYPES)}; got {config.retrieval.index_type}."
        )
    if config.generation.device not in _DEVICES:
        raise ConfigError(f"device must be one of {sorted(_DEVICES)}.")
    if config.generation.temperature < 0:
        raise ConfigError("temperature must be non-negative.")
    if config.generation.max_new_tokens <= 0:
        raise ConfigError("max_new_tokens must be positive.")
    if config.evaluation.dataset not in _DATASETS:
        raise ConfigError(f"dataset must be one of {sorted(_DATASETS)}.")
    if config.evaluation.corpus_mode not in _CORPUS_MODES:
        raise ConfigError(f"corpus_mode must be one of {sorted(_CORPUS_MODES)}.")
    if not 0 < config.evaluation.val_fraction < 1:
        raise ConfigError("val_fraction must be between 0 and 1.")
    if config.evaluation.n_distractors <= 0:
        raise ConfigError("n_distractors must be positive.")
    if (
        config.evaluation.sample_size <= 0
        or config.evaluation.smoke_size <= 0
        or config.evaluation.submission_size <= 0
    ):
        raise ConfigError("Evaluation sample sizes must be positive.")
    if config.adaptive.max_retrieve_rounds < 0:
        raise ConfigError("max_retrieve_rounds must be non-negative.")
    answer = config.confidence.answer_threshold
    abstain = config.confidence.abstain_threshold
    for name, threshold in (("answer_threshold", answer), ("abstain_threshold", abstain)):
        if threshold is not None and (
            isinstance(threshold, bool) or not isinstance(threshold, (int, float))
        ):
            raise ConfigError(f"{name} must be numeric or null.")
    if answer is not None and abstain is not None and abstain > answer:
        raise ConfigError("abstain_threshold cannot be greater than answer_threshold.")
    for spec in config.experiments:
        if spec.adaptive and not spec.retrieval:
            raise ConfigError(f"Experiment '{spec.id}' cannot be adaptive without retrieval.")
