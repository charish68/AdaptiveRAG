"""Hugging Face local cache inspection and offline-mode detection."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Literal

CacheStatus = Literal["complete", "incomplete", "missing"]

_WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")
_SHARD_INDEX_FILES = ("model.safetensors.index.json", "pytorch_model.bin.index.json")
_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
    "vocab.json",
    "spiece.model",
    "sentencepiece.bpe.model",
    "tokenizer.model",
)
_TRUTHY_ENV = {"1", "true", "yes", "on"}


class ModelCacheError(RuntimeError):
    """Raised when a model is missing or incomplete in local cache during offline load."""


@dataclass(frozen=True)
class CacheInspectionResult:
    """Result of inspecting local cache state for a Hugging Face model."""

    model_name: str
    status: CacheStatus
    local_path: Path | None
    reason: str
    missing_or_empty_files: tuple[str, ...] = ()
    incomplete_blobs: tuple[str, ...] = ()


def is_offline_env() -> bool:
    """Return ``True`` if Hugging Face offline environment variables are set."""
    for var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        if os.environ.get(var, "").strip().lower() in _TRUTHY_ENV:
            return True
    return False


def _default_hf_hub_cache() -> Path:
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return Path(hf_home) / "hub"
    hf_hub_cache = os.environ.get("HF_HUB_CACHE")
    if hf_hub_cache:
        return Path(hf_hub_cache)
    return Path.home() / ".cache" / "huggingface" / "hub"


def _repo_cache_dir(model_name: str, cache_dir: Path | None) -> Path:
    hub_root = cache_dir if cache_dir is not None else _default_hf_hub_cache()
    folder_name = f"models--{model_name.replace('/', '--')}"
    direct_repo = hub_root / folder_name
    if direct_repo.exists():
        return direct_repo
    # Some setups pass the HF hub root inside cache_dir/hub.
    nested_repo = hub_root / "hub" / folder_name
    if nested_repo.exists():
        return nested_repo
    return direct_repo


def _resolve_snapshot_dir(repo_dir: Path) -> Path | None:
    snapshots_dir = repo_dir / "snapshots"
    if not snapshots_dir.is_dir():
        return None
    main_ref = repo_dir / "refs" / "main"
    if main_ref.is_file():
        revision = main_ref.read_text(encoding="utf-8").strip()
        if revision:
            candidate = snapshots_dir / revision
            if candidate.is_dir():
                return candidate
    subdirs = [p for p in snapshots_dir.iterdir() if p.is_dir()]
    if not subdirs:
        return None
    return max(subdirs, key=lambda p: p.stat().st_mtime)


def _check_weight_completeness(model_dir: Path) -> tuple[bool, list[str]]:
    issues: list[str] = []
    for index_name in _SHARD_INDEX_FILES:
        index_path = model_dir / index_name
        if index_path.exists():
            if index_path.stat().st_size == 0:
                issues.append(f"{index_name} (empty)")
                return False, issues
            try:
                data = json.loads(index_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                issues.append(f"{index_name} (invalid JSON)")
                return False, issues
            weight_map = data.get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                issues.append(f"{index_name} (empty weight_map)")
                return False, issues
            for shard in sorted(set(str(v) for v in weight_map.values())):
                shard_path = model_dir / shard
                if not shard_path.exists():
                    issues.append(f"{shard} (missing)")
                elif shard_path.stat().st_size == 0:
                    issues.append(f"{shard} (empty)")
            return len(issues) == 0, issues

    for weight_name in _WEIGHT_FILES:
        weight_path = model_dir / weight_name
        if weight_path.exists():
            if weight_path.stat().st_size == 0:
                issues.append(f"{weight_name} (empty)")
                return False, issues
            return True, []

    issues.append("model weights (model.safetensors or pytorch_model.bin missing)")
    return False, issues


def _inspect_model_directory(
    model_name: str,
    model_dir: Path,
    incomplete_blobs: tuple[str, ...],
    require_sentence_transformer: bool,
) -> CacheInspectionResult:
    issues: list[str] = []

    config_path = model_dir / "config.json"
    if not config_path.exists():
        issues.append("config.json (missing)")
    elif config_path.stat().st_size == 0:
        issues.append("config.json (empty)")
    else:
        try:
            json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            issues.append("config.json (invalid JSON)")

    _, weight_issues = _check_weight_completeness(model_dir)
    issues.extend(weight_issues)

    has_tokenizer = any(
        (model_dir / name).exists() and (model_dir / name).stat().st_size > 0
        for name in _TOKENIZER_FILES
    )
    if not has_tokenizer:
        issues.append("tokenizer files (missing or empty)")

    if require_sentence_transformer:
        modules_path = model_dir / "modules.json"
        if modules_path.exists() and modules_path.stat().st_size == 0:
            issues.append("modules.json (empty)")

    # Any zero-byte file directly inside the model snapshot/dir indicates a truncated write.
    for entry in sorted(model_dir.iterdir()):
        if entry.is_file() and entry.stat().st_size == 0:
            label = f"{entry.name} (0 bytes)"
            if label not in issues and f"{entry.name} (empty)" not in issues:
                issues.append(label)

    if issues:
        parts: list[str] = ["issues: " + ", ".join(issues)]
        if incomplete_blobs:
            parts.append("incomplete blobs: " + ", ".join(incomplete_blobs))
        return CacheInspectionResult(
            model_name=model_name,
            status="incomplete",
            local_path=model_dir,
            reason=f"Incomplete local files for '{model_name}' ({'; '.join(parts)}).",
            missing_or_empty_files=tuple(issues),
            incomplete_blobs=incomplete_blobs,
        )

    return CacheInspectionResult(
        model_name=model_name,
        status="complete",
        local_path=model_dir,
        reason=f"Model '{model_name}' is completely cached at {model_dir}.",
        incomplete_blobs=incomplete_blobs,
    )


def inspect_local_model_cache(
    model_name: str,
    cache_dir: Path | None = None,
    require_sentence_transformer: bool = False,
) -> CacheInspectionResult:
    """Inspect whether ``model_name`` is complete, incomplete, or missing locally.

    Never deletes or modifies ``.incomplete`` files or partial snapshots.
    """
    direct_path = Path(model_name)
    if direct_path.is_dir():
        return _inspect_model_directory(
            model_name=model_name,
            model_dir=direct_path.resolve(),
            incomplete_blobs=(),
            require_sentence_transformer=require_sentence_transformer,
        )

    repo_dir = _repo_cache_dir(model_name, cache_dir=cache_dir)
    if not repo_dir.is_dir():
        return CacheInspectionResult(
            model_name=model_name,
            status="missing",
            local_path=None,
            reason=f"No local cache found for '{model_name}' under {repo_dir.parent}.",
        )

    blobs_dir = repo_dir / "blobs"
    incomplete_blobs = (
        tuple(sorted(p.name for p in blobs_dir.glob("*.incomplete") if p.is_file()))
        if blobs_dir.is_dir()
        else ()
    )

    snapshot_dir = _resolve_snapshot_dir(repo_dir)
    if snapshot_dir is None:
        if incomplete_blobs:
            return CacheInspectionResult(
                model_name=model_name,
                status="incomplete",
                local_path=repo_dir,
                reason=(
                    f"Incomplete download for '{model_name}' in {repo_dir} "
                    f"(incomplete blobs: {', '.join(incomplete_blobs)})."
                ),
                incomplete_blobs=incomplete_blobs,
            )
        return CacheInspectionResult(
            model_name=model_name,
            status="missing",
            local_path=None,
            reason=f"No snapshots found for '{model_name}' in {repo_dir}.",
        )

    return _inspect_model_directory(
        model_name=model_name,
        model_dir=snapshot_dir,
        incomplete_blobs=incomplete_blobs,
        require_sentence_transformer=require_sentence_transformer,
    )
