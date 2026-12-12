"""Lazy-loaded sentence-transformer embedding encoder."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import gc
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from adaptiverag.common.hf_cache import (
    ModelCacheError,
    inspect_local_model_cache,
    is_offline_env,
)
from adaptiverag.common.types import Chunk

if TYPE_CHECKING:
    from adaptiverag.common.config import AppConfig

logger = logging.getLogger(__name__)


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize a 2D array row-wise while leaving zero-norm rows as zero."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 0.0 else arr.copy()
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D embedding array, got shape {arr.shape}.")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    return (arr / safe_norms).astype(np.float32, copy=False)


class EmbeddingEncoder:
    """Wrapper around ``SentenceTransformer`` with lazy load and explicit unload."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        normalize: bool = True,
        batch_size: int = 32,
        device: str = "cpu",
        cache_dir: Path | None = None,
        local_files_only: bool = False,
        model_loader: Callable[[], Any] | None = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        self.model_name = model_name
        self.normalize = normalize
        self.batch_size = batch_size
        self.device = device
        self.cache_dir = cache_dir
        self.local_files_only = local_files_only
        self._model_loader = model_loader
        self._model: Any = None

    @classmethod
    def from_config(
        cls,
        config: AppConfig,
        local_files_only: bool = False,
        model_loader: Callable[[], Any] | None = None,
    ) -> EmbeddingEncoder:
        """Construct an encoder from ``AppConfig`` without loading weights yet."""
        return cls(
            model_name=config.embedding.model_name,
            normalize=config.embedding.normalize,
            batch_size=config.embedding.batch_size,
            device=config.generation.device,
            cache_dir=config.paths.model_cache,
            local_files_only=local_files_only,
            model_loader=model_loader,
        )

    @property
    def is_loaded(self) -> bool:
        """Return ``True`` when the underlying model is currently in memory."""
        return self._model is not None

    def load(self) -> Any:
        """Load the embedding model into memory if it is not already loaded."""
        if self._model is not None:
            return self._model

        if self._model_loader is not None:
            logger.info("Loading embedding model via injected loader: %s", self.model_name)
            self._model = self._model_loader()
            return self._model

        offline = self.local_files_only or is_offline_env()
        inspection = inspect_local_model_cache(
            self.model_name,
            cache_dir=self.cache_dir,
            require_sentence_transformer=True,
        )
        if inspection.status != "complete":
            if offline:
                raise ModelCacheError(
                    f"Offline mode enabled and embedding model '{self.model_name}' is "
                    f"{inspection.status}: {inspection.reason} "
                    "Incomplete downloads were preserved and not deleted."
                )
            if inspection.status == "incomplete":
                logger.warning(
                    "Detected incomplete local cache for '%s'; attempting online resume "
                    "without deleting partial files (%s).",
                    self.model_name,
                    inspection.reason,
                )

        use_local_only = offline or inspection.status == "complete"

        from sentence_transformers import SentenceTransformer

        cache_folder: str | None = None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            cache_folder = str(self.cache_dir)

        logger.info(
            "Loading SentenceTransformer model=%s device=%s cache=%s local_files_only=%s",
            self.model_name,
            self.device,
            cache_folder,
            use_local_only,
        )
        try:
            self._model = SentenceTransformer(
                self.model_name,
                device=self.device,
                cache_folder=cache_folder,
                local_files_only=use_local_only,
            )
        except Exception as exc:
            raise ModelCacheError(
                f"Failed to load embedding model '{self.model_name}' "
                f"(cache_status={inspection.status}, local_files_only={use_local_only}): {exc}"
            ) from exc
        return self._model

    def unload(self) -> None:
        """Release the loaded model reference to free RAM."""
        if self._model is not None:
            logger.info("Unloading embedding model: %s", self.model_name)
            self._model = None
            gc.collect()

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Encode a sequence of texts into a float32 2D numpy array."""
        items = list(texts)
        if not items:
            return np.empty((0, 0), dtype=np.float32)

        model = self.load()
        raw = model.encode(
            items,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        embeddings = np.asarray(raw, dtype=np.float32)
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)
        if embeddings.shape[0] != len(items):
            raise ValueError(
                f"Expected {len(items)} embeddings, got shape {embeddings.shape}."
            )
        if self.normalize:
            embeddings = l2_normalize(embeddings)
        return embeddings

    def encode_chunks(self, chunks: Sequence[Chunk]) -> np.ndarray:
        """Encode ``Chunk`` texts in order."""
        return self.encode_texts([chunk.text for chunk in chunks])

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single non-empty query into a 1D float32 vector."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")
        return self.encode_texts([query.strip()])[0]
