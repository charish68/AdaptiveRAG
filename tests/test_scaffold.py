"""Phase 1 checks: imports, configuration, seeding, and logging."""

from __future__ import annotations

import logging
import random
from pathlib import Path

import pytest
import yaml

from adaptiverag import __version__
from adaptiverag.common.config import ConfigError, load_config, project_root
from adaptiverag.common.logging_utils import configure_logging
from adaptiverag.common.seed import set_global_seed
from adaptiverag.common.types import Decision, ExperimentSpec


def test_package_imports() -> None:
    import adaptiverag.adaptive
    import adaptiverag.confidence
    import adaptiverag.embeddings
    import adaptiverag.evaluation
    import adaptiverag.generation
    import adaptiverag.ingestion
    import adaptiverag.retrieval

    assert __version__ == "0.1.0"
    assert adaptiverag.ingestion.__doc__


def test_decisions_are_the_three_agreed_actions() -> None:
    assert {item.value for item in Decision} == {"ANSWER", "RETRIEVE_MORE", "ABSTAIN"}


def test_default_config_matches_the_confirmed_plan() -> None:
    config = load_config()
    root = project_root()

    assert config.seed == 42
    assert config.generation.model_name == "Qwen/Qwen2.5-0.5B-Instruct"
    assert config.generation.fallback_model_name == "google/flan-t5-base"
    assert config.generation.device == "cpu"
    assert config.embedding.model_name == "sentence-transformers/all-MiniLM-L6-v2"
    assert config.confidence.relevance_model == "cross-encoder/ms-marco-MiniLM-L-6-v2"
    assert config.confidence.nli_model == "cross-encoder/nli-deberta-v3-xsmall"
    assert config.confidence.answer_threshold is None
    assert config.confidence.abstain_threshold is None
    assert config.evaluation.dataset == "squad_v2"
    assert config.evaluation.corpus_mode == "gold_plus_distractors"
    assert config.evaluation.k_values == (1, 3, 5)
    assert config.paths.raw_dir == (root / "data" / "raw").resolve()
    assert config.experiments == ()


def test_experiment_override_defines_three_arms(tmp_path: Path) -> None:
    del tmp_path
    config = load_config(override_path=project_root() / "configs" / "experiment.yaml")

    assert config.evaluation.sample_size == 200
    assert config.evaluation.smoke_size == 20
    assert [item.id for item in config.experiments] == [
        "direct_llm",
        "conventional_rag",
        "adaptiverag",
    ]
    adaptive = config.experiments[2]
    assert adaptive.retrieval is True
    assert adaptive.adaptive is True
    assert config.experiments[0].retrieval is False


def test_missing_config_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(config_path=tmp_path / "missing.yaml")


def test_invalid_overlap_raises(tmp_path: Path) -> None:
    source = yaml.safe_load(
        (project_root() / "configs" / "default.yaml").read_text(encoding="utf-8")
    )
    source["ingestion"]["chunk_overlap_words"] = source["ingestion"]["chunk_size_words"]
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(source), encoding="utf-8")

    with pytest.raises(ConfigError, match="chunk_overlap_words"):
        load_config(config_path=path)


def test_adaptive_without_retrieval_raises(tmp_path: Path) -> None:
    source = yaml.safe_load(
        (project_root() / "configs" / "default.yaml").read_text(encoding="utf-8")
    )
    source["experiments"] = [{"id": "bad", "retrieval": False, "adaptive": True}]
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(source), encoding="utf-8")

    with pytest.raises(ConfigError, match="without retrieval"):
        load_config(config_path=path)


def test_seed_repeats_the_python_rng() -> None:
    set_global_seed(42)
    first = random.random()
    set_global_seed(42)
    second = random.random()
    assert first == second


def test_negative_seed_raises() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        set_global_seed(-1)


def test_logging_writes_utf8_file(tmp_path: Path) -> None:
    log_path = tmp_path / "nested" / "run.log"
    logger = configure_logging(level="INFO", log_file=log_path)
    logger.info("phase-1 ready")

    text = log_path.read_text(encoding="utf-8")
    assert "phase-1 ready" in text
    assert logging.getLogger("adaptiverag").handlers


def test_unknown_log_level_raises() -> None:
    with pytest.raises(ValueError, match="Unknown log level"):
        configure_logging(level="LOUD")


def test_experiment_override_uses_experiment_spec() -> None:
    config = load_config(override_path=project_root() / "configs" / "experiment.yaml")
    assert all(isinstance(spec, ExperimentSpec) for spec in config.experiments)


def test_negative_seed_in_config_raises(tmp_path: Path) -> None:
    source = yaml.safe_load(
        (project_root() / "configs" / "default.yaml").read_text(encoding="utf-8")
    )
    source["seed"] = -5
    path = tmp_path / "bad_seed.yaml"
    path.write_text(yaml.safe_dump(source), encoding="utf-8")

    with pytest.raises(ConfigError, match="seed must be non-negative"):
        load_config(config_path=path)


def test_bool_k_values_in_config_raises(tmp_path: Path) -> None:
    source = yaml.safe_load(
        (project_root() / "configs" / "default.yaml").read_text(encoding="utf-8")
    )
    source["evaluation"]["k_values"] = [True, 3]
    path = tmp_path / "bad_k.yaml"
    path.write_text(yaml.safe_dump(source), encoding="utf-8")

    with pytest.raises(ConfigError, match="positive integers"):
        load_config(config_path=path)


def test_non_positive_batch_size_raises(tmp_path: Path) -> None:
    source = yaml.safe_load(
        (project_root() / "configs" / "default.yaml").read_text(encoding="utf-8")
    )
    source["embedding"]["batch_size"] = 0
    path = tmp_path / "bad_batch.yaml"
    path.write_text(yaml.safe_dump(source), encoding="utf-8")

    with pytest.raises(ConfigError, match="batch_size must be positive"):
        load_config(config_path=path)
