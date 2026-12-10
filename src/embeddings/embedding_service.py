"""
Embedding service using SentenceTransformers.

Features:
  - Singleton model — loaded once at startup, reused across all requests
  - Batched encoding (configurable batch_size from config.yaml)
  - L2 normalisation (for cosine similarity via inner product on FAISS)
  - Runs in a thread pool so the async event loop is never blocked

Thread safety: SentenceTransformers encode() is thread-safe after the
model is loaded. The model loading itself is protected by a lock.
"""

from __future__ import annotations

import asyncio
import threading
from typing import Any

import numpy as np

from src.cache.embedding_cache import get_embeddings_batch, set_embeddings_batch
from src.core.config import get_settings
from src.core.exceptions import EmbeddingDimensionMismatchError, EmbeddingError
from src.utils.logger import get_logger

logger = get_logger(__name__)

_lock = threading.Lock()
_model: Any = None  # SentenceTransformer instance


def _load_model():
    global _model
    if _model is not None:
        return _model
    with _lock:
        if _model is not None:
            return _model
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbeddingError(
                "sentence-transformers is not installed."
            ) from exc

        cfg = get_settings().embedding
        logger.info("embedding_model_loading", model=cfg.model, device=cfg.device)
        _model = SentenceTransformer(cfg.model, device=cfg.device)
        logger.info("embedding_model_loaded", model=cfg.model)
    return _model


def _encode_sync(texts: list[str]) -> np.ndarray:
    """Encode texts synchronously (called inside a thread pool)."""
    cfg = get_settings().embedding
    model = _load_model()
    embeddings = model.encode(
        texts,
        batch_size=cfg.batch_size,
        normalize_embeddings=cfg.normalize,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    embeddings = np.array(embeddings, dtype=np.float32)
    _validate_dimensions(embeddings, len(texts), cfg.dimension)
    return embeddings


def _validate_dimensions(embeddings: np.ndarray, expected_count: int, expected_dim: int) -> None:
    if embeddings.shape[0] != expected_count:
        raise EmbeddingError(
            f"Expected {expected_count} embeddings, got {embeddings.shape[0]}."
        )
    if embeddings.shape[1] != expected_dim:
        raise EmbeddingDimensionMismatchError(
            f"Embedding dimension {embeddings.shape[1]} does not match "
            f"configured dimension {expected_dim}."
        )


async def embed_texts(texts: list[str]) -> np.ndarray:
    """
    Encode a list of texts asynchronously.
    Returns float32 numpy array of shape (len(texts), dimension).
    Checks the embedding cache first; only encodes texts with cache misses.
    """
    if not texts:
        raise EmbeddingError("Cannot embed an empty list of texts.")

    dim = get_settings().embedding.dimension
    cached = await get_embeddings_batch(texts, dim)

    misses = [t for t in texts if t not in cached]
    if misses:
        new_vecs = await asyncio.to_thread(_encode_sync, misses)
        await set_embeddings_batch(misses, new_vecs)
        for text, vec in zip(misses, new_vecs):
            cached[text] = vec

    return np.array([cached[t] for t in texts], dtype=np.float32)


async def embed_query(query: str) -> np.ndarray:
    """Encode a single query string. Returns shape (dimension,)."""
    result = await embed_texts([query])
    return result[0]


def get_embedding_dimension() -> int:
    return get_settings().embedding.dimension
