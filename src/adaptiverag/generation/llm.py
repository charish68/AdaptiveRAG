"""Lazy-loaded local CPU language model wrapper for Hugging Face models."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import gc
import logging
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any

from adaptiverag.common.hf_cache import (
    ModelCacheError,
    inspect_local_model_cache,
    is_offline_env,
)
from adaptiverag.common.seed import set_global_seed
from adaptiverag.generation.results import GenerationError, LLMGenerationOutput

if TYPE_CHECKING:
    from adaptiverag.common.config import AppConfig

logger = logging.getLogger(__name__)

_SUPPORTED_DTYPES = {"float32", "bfloat16", "auto"}


@dataclass(frozen=True)
class LoadedLLMArtifacts:
    """Container returned by custom/injected LLM loaders."""

    model: Any
    tokenizer: Any
    is_encoder_decoder: bool = False
    model_name: str | None = None


def _resolve_torch_dtype(dtype_name: str) -> tuple[Any, str]:
    import torch

    if dtype_name == "float32":
        return torch.float32, "float32"
    if dtype_name == "bfloat16":
        return torch.bfloat16, "bfloat16"
    # "auto": prefer float32 on x86 CPU for speed unless free RAM is very tight (< 2.5 GB).
    free_gb = _get_free_ram_gb()
    if free_gb is not None and free_gb < 2.5:
        return torch.bfloat16, "bfloat16"
    return torch.float32, "float32"


def _get_free_ram_gb() -> float | None:
    """Return available physical RAM in GB on Windows, or ``None`` if unavailable."""
    try:
        import ctypes

        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):  # type: ignore[attr-defined]
            return float(status.ullAvailPhys) / (1024**3)
    except Exception:
        return None
    return None


class LocalLLM:
    """CPU-only local LLM wrapper with lazy load, truncation, timeout, and unload."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
        fallback_model_name: str | None = "google/flan-t5-base",
        max_new_tokens: int = 128,
        max_input_tokens: int = 1024,
        temperature: float = 0.0,
        device: str = "cpu",
        dtype: str = "float32",
        timeout_seconds: float = 60.0,
        cache_dir: Path | None = None,
        seed: int | None = 42,
        allow_fallback: bool = True,
        local_files_only: bool = False,
        model_loader: Callable[[str], LoadedLLMArtifacts] | None = None,
    ) -> None:
        if device != "cpu":
            raise ValueError(f"LocalLLM supports CPU-only inference; got device='{device}'.")
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive.")
        if max_input_tokens <= 0:
            raise ValueError("max_input_tokens must be positive.")
        if temperature < 0.0:
            raise ValueError("temperature must be non-negative.")
        if dtype not in _SUPPORTED_DTYPES:
            raise ValueError(f"dtype must be one of {sorted(_SUPPORTED_DTYPES)}; got '{dtype}'.")
        if timeout_seconds <= 0.0:
            raise ValueError("timeout_seconds must be positive.")

        self.model_name = model_name
        self.fallback_model_name = fallback_model_name
        self.max_new_tokens = max_new_tokens
        self.max_input_tokens = max_input_tokens
        self.temperature = temperature
        self.device = device
        self.dtype = dtype
        self.timeout_seconds = timeout_seconds
        self.cache_dir = cache_dir
        self.seed = seed
        self.allow_fallback = allow_fallback
        self.local_files_only = local_files_only
        self._model_loader = model_loader

        self._model: Any = None
        self._tokenizer: Any = None
        self._is_encoder_decoder: bool = False
        self._active_model_name: str | None = None
        self._resolved_dtype_name: str = dtype

    @classmethod
    def from_config(
        cls,
        config: AppConfig,
        max_input_tokens: int = 1024,
        dtype: str = "float32",
        timeout_seconds: float = 60.0,
        allow_fallback: bool = True,
        local_files_only: bool = False,
        model_loader: Callable[[str], LoadedLLMArtifacts] | None = None,
    ) -> LocalLLM:
        """Construct ``LocalLLM`` from ``AppConfig`` without loading weights."""
        return cls(
            model_name=config.generation.model_name,
            fallback_model_name=config.generation.fallback_model_name,
            max_new_tokens=config.generation.max_new_tokens,
            max_input_tokens=max_input_tokens,
            temperature=config.generation.temperature,
            device=config.generation.device,
            dtype=dtype,
            timeout_seconds=timeout_seconds,
            cache_dir=config.paths.model_cache,
            seed=config.seed,
            allow_fallback=allow_fallback,
            local_files_only=local_files_only,
            model_loader=model_loader,
        )

    @property
    def is_loaded(self) -> bool:
        """Return ``True`` when model and tokenizer are currently resident in memory."""
        return self._model is not None and self._tokenizer is not None

    @property
    def active_model_name(self) -> str:
        """Return the loaded model name, or configured primary name if unloaded."""
        return self._active_model_name or self.model_name

    def model_config_dict(self) -> dict[str, Any]:
        """Return structured model configuration metadata for experimental logs."""
        return {
            "configured_model": self.model_name,
            "active_model": self.active_model_name,
            "fallback_model": self.fallback_model_name,
            "device": self.device,
            "dtype": self._resolved_dtype_name,
            "max_input_tokens": self.max_input_tokens,
            "is_encoder_decoder": self._is_encoder_decoder,
        }

    def generation_params_dict(self) -> dict[str, Any]:
        """Return structured decoding parameters for experimental logs."""
        return {
            "max_new_tokens": self.max_new_tokens,
            "temperature": self.temperature,
            "do_sample": self.temperature > 0.0,
            "timeout_seconds": self.timeout_seconds,
            "seed": self.seed,
        }

    def _load_single_model(self, target_name: str) -> LoadedLLMArtifacts:
        if self._model_loader is not None:
            return self._model_loader(target_name)

        offline = self.local_files_only or is_offline_env()
        inspection = inspect_local_model_cache(
            target_name,
            cache_dir=self.cache_dir,
            require_sentence_transformer=False,
        )
        if inspection.status != "complete":
            if offline:
                raise ModelCacheError(
                    f"Offline mode enabled and model '{target_name}' is "
                    f"{inspection.status}: {inspection.reason} "
                    "Incomplete downloads were preserved and not deleted."
                )
            if inspection.status == "incomplete":
                logger.warning(
                    "Detected incomplete local cache for '%s'; attempting online resume "
                    "without deleting partial files (%s).",
                    target_name,
                    inspection.reason,
                )

        use_local_only = offline or inspection.status == "complete"

        from transformers import (
            AutoConfig,
            AutoModelForCausalLM,
            AutoModelForSeq2SeqLM,
            AutoTokenizer,
        )

        torch_dtype, resolved_name = _resolve_torch_dtype(self.dtype)
        self._resolved_dtype_name = resolved_name

        cache_str: str | None = None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            cache_str = str(self.cache_dir)

        logger.info(
            "Loading local LLM model=%s device=%s dtype=%s cache=%s local_files_only=%s",
            target_name,
            self.device,
            resolved_name,
            cache_str,
            use_local_only,
        )
        hf_config = AutoConfig.from_pretrained(
            target_name,
            cache_dir=cache_str,
            local_files_only=use_local_only,
        )
        is_enc_dec = bool(getattr(hf_config, "is_encoder_decoder", False))
        tokenizer = AutoTokenizer.from_pretrained(
            target_name,
            cache_dir=cache_str,
            local_files_only=use_local_only,
        )
        model_cls = AutoModelForSeq2SeqLM if is_enc_dec else AutoModelForCausalLM
        model = model_cls.from_pretrained(
            target_name,
            cache_dir=cache_str,
            dtype=torch_dtype,
            low_cpu_mem_usage=True,
            local_files_only=use_local_only,
        )
        model.to("cpu")
        model.eval()
        if not is_enc_dec and tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token_id = tokenizer.eos_token_id

        return LoadedLLMArtifacts(
            model=model,
            tokenizer=tokenizer,
            is_encoder_decoder=is_enc_dec,
            model_name=target_name,
        )

    def load(self) -> None:
        """Load the model and tokenizer lazily, falling back if configured and needed."""
        if self.is_loaded:
            return

        try:
            artifacts = self._load_single_model(self.model_name)
        except Exception as primary_exc:
            self.unload()
            can_fallback = (
                self.allow_fallback
                and self.fallback_model_name
                and self.fallback_model_name != self.model_name
            )
            if not can_fallback:
                raise GenerationError(
                    f"Failed to load primary model '{self.model_name}': {primary_exc}"
                ) from primary_exc

            logger.warning(
                "Primary model '%s' failed to load (%s); trying fallback '%s'.",
                self.model_name,
                primary_exc,
                self.fallback_model_name,
            )
            try:
                artifacts = self._load_single_model(self.fallback_model_name)  # type: ignore[arg-type]
            except Exception as fallback_exc:
                self.unload()
                raise GenerationError(
                    f"Failed to load primary '{self.model_name}' ({primary_exc}) "
                    f"and fallback '{self.fallback_model_name}' ({fallback_exc})."
                ) from fallback_exc

        self._model = artifacts.model
        self._tokenizer = artifacts.tokenizer
        self._is_encoder_decoder = artifacts.is_encoder_decoder
        self._active_model_name = artifacts.model_name or self.model_name

    def unload(self) -> None:
        """Release model and tokenizer references and run garbage collection."""
        had_state = self._model is not None or self._tokenizer is not None
        self._model = None
        self._tokenizer = None
        self._is_encoder_decoder = False
        self._active_model_name = None
        if had_state:
            logger.info("Unloaded local LLM: %s", self.model_name)
            gc.collect()

    def format_prompt(self, user_prompt: str, system_prompt: str = "") -> str:
        """Format system and user instructions for the loaded tokenizer."""
        self.load()
        tokenizer = self._tokenizer
        if getattr(tokenizer, "chat_template", None) and hasattr(tokenizer, "apply_chat_template"):
            messages: list[dict[str, str]] = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": user_prompt})
            return str(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        if system_prompt:
            return f"{system_prompt}\n\n{user_prompt}"
        return user_prompt

    def generate(self, user_prompt: str, system_prompt: str = "") -> LLMGenerationOutput:
        """Generate text on CPU with deterministic seeding, truncation, and timeout."""
        if not isinstance(user_prompt, str) or not user_prompt.strip():
            raise ValueError("user_prompt must be a non-empty string.")

        self.load()
        if self.seed is not None:
            set_global_seed(self.seed)

        import torch

        formatted = self.format_prompt(user_prompt=user_prompt, system_prompt=system_prompt)
        tokenizer = self._tokenizer

        try:
            encoded = tokenizer(
                formatted,
                return_tensors="pt",
                truncation=True,
                max_length=self.max_input_tokens + 1,
                add_special_tokens=True,
            )
        except Exception as exc:
            raise GenerationError(f"Tokenization failed for '{self.active_model_name}': {exc}") from exc

        raw_len = int(encoded["input_ids"].shape[-1])
        truncated = raw_len > self.max_input_tokens
        encoded_cpu = {}
        for key, value in encoded.items():
            sliced = value[:, : self.max_input_tokens] if truncated and hasattr(value, "__getitem__") else value
            encoded_cpu[key] = sliced.to("cpu") if hasattr(sliced, "to") else sliced
        input_tokens = int(encoded_cpu["input_ids"].shape[-1])

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "max_time": self.timeout_seconds,
            "do_sample": self.temperature > 0.0,
        }
        if self.temperature > 0.0:
            gen_kwargs["temperature"] = self.temperature
        pad_id = getattr(tokenizer, "pad_token_id", None)
        eos_id = getattr(tokenizer, "eos_token_id", None)
        if pad_id is not None:
            gen_kwargs["pad_token_id"] = pad_id
        elif eos_id is not None:
            gen_kwargs["pad_token_id"] = eos_id

        t0 = time.perf_counter()
        try:
            with torch.inference_mode():
                output_sequences = self._model.generate(**encoded_cpu, **gen_kwargs)
        except TimeoutError as exc:
            raise GenerationError(
                f"Generation timed out after {self.timeout_seconds:.2f}s "
                f"for model '{self.active_model_name}'."
            ) from exc
        except Exception as exc:
            raise GenerationError(
                f"Generation failed for model '{self.active_model_name}': {exc}"
            ) from exc
        latency_s = time.perf_counter() - t0

        sequence = output_sequences[0]
        if self._is_encoder_decoder:
            generated_ids = sequence
        else:
            generated_ids = sequence[input_tokens:]

        if hasattr(generated_ids, "tolist"):
            generated_list = generated_ids.tolist()
        else:
            generated_list = list(generated_ids)

        # Strip trailing pad tokens from output count when present.
        if pad_id is not None and not self._is_encoder_decoder:
            while generated_list and generated_list[-1] == pad_id and pad_id != eos_id:
                generated_list.pop()

        output_tokens = len(generated_list)
        if latency_s >= self.timeout_seconds and output_tokens == 0:
            raise GenerationError(
                f"Generation exceeded timeout ({self.timeout_seconds:.2f}s) "
                f"without producing tokens for '{self.active_model_name}'."
            )

        decoded = str(tokenizer.decode(generated_list, skip_special_tokens=True)).strip()
        logger.info(
            "llm_generate model=%s input_tokens=%d output_tokens=%d truncated=%s latency_s=%.3f",
            self.active_model_name,
            input_tokens,
            output_tokens,
            truncated,
            latency_s,
        )
        return LLMGenerationOutput(
            text=decoded,
            model_name=self.active_model_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_s=latency_s,
            truncated=truncated,
            model_config=self.model_config_dict(),
            generation_params=self.generation_params_dict(),
        )
