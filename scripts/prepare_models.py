"""Verify local model cache state and safely resume Hugging Face downloads.

Checks ``models/`` cache completeness before any network call. When a model is
missing or incomplete, probes CDN throughput briefly and aborts cleanly if the
link is too slow instead of retrying large downloads repeatedly.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
import time

from adaptiverag.common.config import load_config
from adaptiverag.common.hf_cache import CacheInspectionResult, inspect_local_model_cache

DEFAULT_MIN_KBPS = 250.0
DEFAULT_PROBE_SECONDS = 6.0


@dataclass(frozen=True)
class ThroughputProbe:
    """Result of a short HTTP stream throughput check."""

    ok: bool
    speed_kbps: float
    bytes_read: int
    elapsed_s: float
    error: str | None = None


def probe_hf_throughput(
    model_name: str,
    filename: str = "model.safetensors",
    probe_seconds: float = DEFAULT_PROBE_SECONDS,
    timeout_seconds: float = 20.0,
) -> ThroughputProbe:
    """Stream a small sample of ``filename`` to measure current CDN throughput."""
    import httpx2

    url = f"https://huggingface.co/{model_name}/resolve/main/{filename}"
    total_bytes = 0
    t_start = time.perf_counter()
    try:
        with httpx2.stream("GET", url, follow_redirects=True, timeout=timeout_seconds) as resp:
            resp.raise_for_status()
            t_stream = time.perf_counter()
            for chunk in resp.iter_bytes(131072):
                total_bytes += len(chunk)
                if time.perf_counter() - t_stream >= probe_seconds:
                    break
            elapsed = max(time.perf_counter() - t_stream, 1e-3)
            speed_kbps = (total_bytes / 1024.0) / elapsed
            return ThroughputProbe(
                ok=total_bytes > 0,
                speed_kbps=speed_kbps,
                bytes_read=total_bytes,
                elapsed_s=elapsed,
            )
    except Exception as exc:
        elapsed = max(time.perf_counter() - t_start, 1e-3)
        return ThroughputProbe(
            ok=False,
            speed_kbps=0.0,
            bytes_read=total_bytes,
            elapsed_s=elapsed,
            error=str(exc),
        )


def ensure_model_cached(
    model_name: str,
    cache_dir: Path,
    *,
    require_sentence_transformer: bool = False,
    min_kbps: float = DEFAULT_MIN_KBPS,
    probe_seconds: float = DEFAULT_PROBE_SECONDS,
    check_only: bool = False,
    disable_xet: bool = True,
) -> dict[str, object]:
    """Check cache status and optionally resume download if throughput is adequate."""
    initial: CacheInspectionResult = inspect_local_model_cache(
        model_name,
        cache_dir=cache_dir,
        require_sentence_transformer=require_sentence_transformer,
    )
    if initial.status == "complete":
        return {
            "model_name": model_name,
            "action": "skipped_already_cached",
            "status": initial.status,
            "local_path": str(initial.local_path),
        }

    if check_only:
        return {
            "model_name": model_name,
            "action": "check_only",
            "status": initial.status,
            "reason": initial.reason,
            "incomplete_blobs": list(initial.incomplete_blobs),
        }

    probe = probe_hf_throughput(model_name, probe_seconds=probe_seconds)
    if not probe.ok or probe.speed_kbps < min_kbps:
        return {
            "model_name": model_name,
            "action": "aborted_poor_network",
            "status": initial.status,
            "reason": initial.reason,
            "incomplete_blobs": list(initial.incomplete_blobs),
            "probe_ok": probe.ok,
            "probe_speed_kbps": round(probe.speed_kbps, 1),
            "min_kbps_required": min_kbps,
            "probe_error": probe.error,
        }

    if disable_xet:
        os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    from huggingface_hub import HfApi, snapshot_download

    ignore_patterns = [
        "onnx/*",
        "openvino/*",
        "*.onnx",
        "*.onnx_data",
        "*.h5",
        "*.msgpack",
    ]
    try:
        siblings = {s.rfilename for s in HfApi().model_info(model_name).siblings}
        if any(name.endswith(".safetensors") for name in siblings):
            ignore_patterns.append("*.bin")
    except Exception:
        pass

    cache_dir.mkdir(parents=True, exist_ok=True)
    snapshot_path = snapshot_download(
        repo_id=model_name,
        cache_dir=str(cache_dir),
        local_files_only=False,
        ignore_patterns=ignore_patterns,
    )
    final = inspect_local_model_cache(
        model_name,
        cache_dir=cache_dir,
        require_sentence_transformer=require_sentence_transformer,
    )
    return {
        "model_name": model_name,
        "action": "resumed_download",
        "initial_status": initial.status,
        "status": final.status,
        "local_path": snapshot_path,
        "probe_speed_kbps": round(probe.speed_kbps, 1),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify local HF model cache and resume safely.")
    parser.add_argument("--check-only", action="store_true", help="Inspect cache without network access.")
    parser.add_argument(
        "--min-kbps",
        type=float,
        default=DEFAULT_MIN_KBPS,
        help="Minimum CDN speed in KB/s required before resuming large downloads.",
    )
    parser.add_argument(
        "--include-fallback",
        action="store_true",
        help="Also check/prepare the configured fallback LLM.",
    )
    args = parser.parse_args(argv)

    config = load_config()
    targets: list[tuple[str, bool]] = [
        (config.embedding.model_name, True),
        (config.generation.model_name, False),
    ]
    if args.include_fallback:
        targets.append((config.generation.fallback_model_name, False))

    results = [
        ensure_model_cached(
            model_name=name,
            cache_dir=config.paths.model_cache,
            require_sentence_transformer=is_st,
            min_kbps=args.min_kbps,
            check_only=args.check_only,
        )
        for name, is_st in targets
    ]
    print(json.dumps(results, indent=2))
    all_complete = all(item.get("status") == "complete" for item in results)
    return 0 if all_complete else 1


if __name__ == "__main__":
    sys.exit(main())
