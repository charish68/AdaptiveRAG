"""Unit tests for Hugging Face local cache inspection and offline model loading."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from adaptiverag.common.hf_cache import (
    ModelCacheError,
    inspect_local_model_cache,
    is_offline_env,
)
from adaptiverag.embeddings import EmbeddingEncoder
from adaptiverag.generation import GenerationError, LocalLLM


def _create_fake_hf_snapshot(
    cache_root: Path,
    model_name: str,
    *,
    complete: bool = True,
    with_incomplete_blob: bool = False,
    zero_byte_file: str | None = None,
    sharded: bool = False,
    missing_shard: bool = False,
) -> Path:
    repo_dir = cache_root / f"models--{model_name.replace('/', '--')}"
    rev = "abc12345"
    snap_dir = repo_dir / "snapshots" / rev
    blobs_dir = repo_dir / "blobs"
    refs_dir = repo_dir / "refs"
    snap_dir.mkdir(parents=True, exist_ok=True)
    blobs_dir.mkdir(parents=True, exist_ok=True)
    refs_dir.mkdir(parents=True, exist_ok=True)
    (refs_dir / "main").write_text(rev, encoding="utf-8")

    (snap_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen2", "is_encoder_decoder": False}),
        encoding="utf-8",
    )
    (snap_dir / "tokenizer.json").write_text('{"version": "1.0"}', encoding="utf-8")
    (snap_dir / "modules.json").write_text('[{"idx": 0}]', encoding="utf-8")

    if sharded:
        index_payload = {
            "weight_map": {
                "layer0.weight": "model-00001-of-00002.safetensors",
                "layer1.weight": "model-00002-of-00002.safetensors",
            }
        }
        (snap_dir / "model.safetensors.index.json").write_text(
            json.dumps(index_payload),
            encoding="utf-8",
        )
        (snap_dir / "model-00001-of-00002.safetensors").write_bytes(b"weights1")
        if not missing_shard:
            (snap_dir / "model-00002-of-00002.safetensors").write_bytes(b"weights2")
    elif complete:
        (snap_dir / "model.safetensors").write_bytes(b"safetensors-weights")

    if with_incomplete_blob:
        (blobs_dir / "deadbeef.etag.incomplete").write_bytes(b"partial-bytes")

    if zero_byte_file is not None:
        (snap_dir / zero_byte_file).write_bytes(b"")

    return repo_dir


def test_is_offline_env_respects_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    assert is_offline_env() is False

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert is_offline_env() is True


def test_inspect_local_model_cache_complete_incomplete_and_missing(tmp_path: Path) -> None:
    missing = inspect_local_model_cache("org/never-downloaded", cache_dir=tmp_path)
    assert missing.status == "missing"
    assert missing.local_path is None

    _create_fake_hf_snapshot(tmp_path, "org/complete-model", complete=True)
    complete = inspect_local_model_cache("org/complete-model", cache_dir=tmp_path)
    assert complete.status == "complete"
    assert complete.local_path is not None

    _create_fake_hf_snapshot(tmp_path, "org/sharded-ok", sharded=True, missing_shard=False)
    assert inspect_local_model_cache("org/sharded-ok", cache_dir=tmp_path).status == "complete"

    _create_fake_hf_snapshot(tmp_path, "org/sharded-bad", sharded=True, missing_shard=True)
    sharded_bad = inspect_local_model_cache("org/sharded-bad", cache_dir=tmp_path)
    assert sharded_bad.status == "incomplete"
    assert any("model-00002-of-00002.safetensors" in item for item in sharded_bad.missing_or_empty_files)

    _create_fake_hf_snapshot(
        tmp_path,
        "org/partial-model",
        complete=False,
        with_incomplete_blob=True,
        zero_byte_file="added_tokens.json",
    )
    incomplete = inspect_local_model_cache("org/partial-model", cache_dir=tmp_path)
    assert incomplete.status == "incomplete"
    assert incomplete.incomplete_blobs == ("deadbeef.etag.incomplete",)
    assert any("added_tokens.json" in item for item in incomplete.missing_or_empty_files)


def test_encoder_loads_cached_model_offline_and_supports_lazy_unload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _create_fake_hf_snapshot(tmp_path, "org/cached-embedder", complete=True)
    recorded_calls: list[dict[str, Any]] = []

    class _MockST:
        def __init__(self, model_name_or_path: str, **kwargs: Any) -> None:
            recorded_calls.append({"name": model_name_or_path, **kwargs})

        def encode(self, sentences: list[str], **kwargs: Any) -> np.ndarray:
            del kwargs
            return np.ones((len(sentences), 4), dtype=np.float32)

    import sentence_transformers

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", _MockST)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    encoder = EmbeddingEncoder(model_name="org/cached-embedder", cache_dir=tmp_path)
    assert encoder.is_loaded is False

    vecs = encoder.encode_texts(["offline query"])
    assert encoder.is_loaded is True
    assert vecs.shape == (1, 4)
    assert len(recorded_calls) == 1
    assert recorded_calls[0]["local_files_only"] is True

    encoder.unload()
    assert encoder.is_loaded is False


def test_encoder_auto_detects_complete_cache_without_offline_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _create_fake_hf_snapshot(tmp_path, "org/cached-embedder", complete=True)
    recorded_calls: list[dict[str, Any]] = []

    class _MockST:
        def __init__(self, model_name_or_path: str, **kwargs: Any) -> None:
            recorded_calls.append({"name": model_name_or_path, **kwargs})

    import sentence_transformers

    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", _MockST)

    encoder = EmbeddingEncoder(model_name="org/cached-embedder", cache_dir=tmp_path)
    encoder.load()
    assert recorded_calls[0]["local_files_only"] is True


def test_encoder_missing_and_incomplete_in_offline_mode_preserve_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    missing_encoder = EmbeddingEncoder(model_name="org/missing-embedder", cache_dir=tmp_path)
    with pytest.raises(ModelCacheError, match="missing"):
        missing_encoder.load()
    assert missing_encoder.is_loaded is False

    repo_dir = _create_fake_hf_snapshot(
        tmp_path,
        "org/incomplete-embedder",
        complete=False,
        with_incomplete_blob=True,
    )
    incomplete_blob = repo_dir / "blobs" / "deadbeef.etag.incomplete"
    incomplete_encoder = EmbeddingEncoder(
        model_name="org/incomplete-embedder",
        cache_dir=tmp_path,
        local_files_only=True,
    )
    with pytest.raises(ModelCacheError, match="incomplete"):
        incomplete_encoder.load()
    assert incomplete_encoder.is_loaded is False
    # Partial download files must never be deleted automatically.
    assert incomplete_blob.is_file()
    assert incomplete_blob.read_bytes() == b"partial-bytes"


def test_llm_cached_missing_and_incomplete_offline_handling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1) Missing primary + fallback in offline mode raises clearly without network calls.
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    missing_llm = LocalLLM(
        model_name="org/missing-llm",
        fallback_model_name="org/missing-fallback",
        cache_dir=tmp_path,
    )
    with pytest.raises(GenerationError, match="Offline mode enabled"):
        missing_llm.load()
    assert missing_llm.is_loaded is False

    # 2) Incomplete cache preserves .incomplete blob and raises clearly.
    repo_dir = _create_fake_hf_snapshot(
        tmp_path,
        "org/incomplete-llm",
        complete=False,
        with_incomplete_blob=True,
        zero_byte_file="special_tokens_map.json",
    )
    incomplete_blob = repo_dir / "blobs" / "deadbeef.etag.incomplete"
    incomplete_llm = LocalLLM(
        model_name="org/incomplete-llm",
        fallback_model_name=None,
        cache_dir=tmp_path,
        local_files_only=True,
    )
    with pytest.raises(GenerationError, match="incomplete"):
        incomplete_llm.load()
    assert incomplete_blob.is_file()

    # 3) Complete cached model loads with local_files_only=True even when offline env is unset.
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    _create_fake_hf_snapshot(tmp_path, "org/complete-llm", complete=True)
    seen_local_flags: list[bool] = []

    class _FakeHFConfig:
        is_encoder_decoder = False

    class _FakeTok:
        pad_token_id = 0
        eos_token_id = 2
        chat_template = None

    class _FakeModel:
        def to(self, device: str) -> _FakeModel:
            assert device == "cpu"
            return self

        def eval(self) -> _FakeModel:
            return self

        def generate(self, **kwargs: Any) -> torch.Tensor:
            return kwargs["input_ids"]

    import transformers

    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        lambda name, **kw: (seen_local_flags.append(bool(kw.get("local_files_only"))), _FakeHFConfig())[1],
    )
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        lambda name, **kw: (seen_local_flags.append(bool(kw.get("local_files_only"))), _FakeTok())[1],
    )
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM,
        "from_pretrained",
        lambda name, **kw: (seen_local_flags.append(bool(kw.get("local_files_only"))), _FakeModel())[1],
    )

    cached_llm = LocalLLM(
        model_name="org/complete-llm",
        fallback_model_name=None,
        cache_dir=tmp_path,
    )
    assert cached_llm.is_loaded is False
    cached_llm.load()
    assert cached_llm.is_loaded is True
    assert seen_local_flags == [True, True, True]

    cached_llm.unload()
    assert cached_llm.is_loaded is False


def test_prepare_models_skips_complete_and_aborts_on_poor_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib.util
    import sys

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "prepare_models.py"
    spec = importlib.util.spec_from_file_location("prepare_models", script_path)
    assert spec is not None and spec.loader is not None
    prepare_models = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = prepare_models
    spec.loader.exec_module(prepare_models)

    _create_fake_hf_snapshot(tmp_path, "org/already-cached", complete=True)
    probe_called = False

    def _fail_if_probed(*args: Any, **kwargs: Any) -> Any:
        nonlocal probe_called
        probe_called = True
        raise AssertionError("Should not probe network for complete cached model.")

    monkeypatch.setattr(prepare_models, "probe_hf_throughput", _fail_if_probed)
    res_complete = prepare_models.ensure_model_cached(
        model_name="org/already-cached",
        cache_dir=tmp_path,
        require_sentence_transformer=True,
    )
    assert res_complete["action"] == "skipped_already_cached"
    assert res_complete["status"] == "complete"
    assert probe_called is False

    repo_dir = _create_fake_hf_snapshot(
        tmp_path,
        "org/partial-qwen",
        complete=False,
        with_incomplete_blob=True,
    )
    monkeypatch.setattr(
        prepare_models,
        "probe_hf_throughput",
        lambda *a, **kw: prepare_models.ThroughputProbe(
            ok=True,
            speed_kbps=95.0,
            bytes_read=500000,
            elapsed_s=5.0,
        ),
    )
    res_poor = prepare_models.ensure_model_cached(
        model_name="org/partial-qwen",
        cache_dir=tmp_path,
        min_kbps=250.0,
    )
    assert res_poor["action"] == "aborted_poor_network"
    assert res_poor["status"] == "incomplete"
    assert res_poor["probe_speed_kbps"] == 95.0
    assert (repo_dir / "blobs" / "deadbeef.etag.incomplete").is_file()


def test_completed_snapshot_with_stale_incomplete_blob_is_complete(tmp_path: Path) -> None:
    repo_dir = _create_fake_hf_snapshot(
        tmp_path,
        "org/resumed-complete",
        complete=True,
        with_incomplete_blob=True,
    )
    result = inspect_local_model_cache("org/resumed-complete", cache_dir=tmp_path)
    assert result.status == "complete"
    assert result.incomplete_blobs == ("deadbeef.etag.incomplete",)
    # Stale incomplete blob is preserved, not deleted.
    assert (repo_dir / "blobs" / "deadbeef.etag.incomplete").is_file()
