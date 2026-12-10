"""
Layer 3 — Embedding cache.

Key:   raglab:cache:embedding:{sha256(text)}
Value: raw float32 numpy bytes (shape flattened, dim=384)
TTL:   embedding_ttl_seconds (default 24 hours)

Embeddings are deterministic for a given model — same text always produces
the same vector. Caching avoids redundant CPU/GPU work for repeated phrases.

Stored as raw bytes (numpy .tobytes()) — no JSON overhead on a hot path.
"""

from __future__ import annotations

import hashlib

import numpy as np

from src.cache.redis_client import get_redis
from src.core.config import get_settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

_PREFIX = "raglab:cache:embedding"


def _key(text: str) -> str:
    h = hashlib.sha256(text.encode()).hexdigest()
    return f"{_PREFIX}:{h}"


async def get_embedding(text: str, dim: int) -> np.ndarray | None:
    cfg = get_settings().cache
    if not cfg.enabled or not cfg.embedding_enabled:
        return None
    try:
        raw = await get_redis().get(_key(text))
        if raw is None:
            logger.debug("embedding_cache_miss", text_preview=text[:60])
            return None
        vec = np.frombuffer(raw, dtype=np.float32)
        if vec.shape[0] != dim:
            return None  # stale entry from a different model
        logger.debug("embedding_cache_hit", text_preview=text[:60])
        return vec
    except Exception as exc:
        logger.warning("embedding_cache_get_error", error=str(exc))
        return None


async def set_embedding(text: str, embedding: np.ndarray) -> None:
    cfg = get_settings().cache
    if not cfg.enabled or not cfg.embedding_enabled:
        return
    try:
        await get_redis().setex(
            _key(text),
            cfg.embedding_ttl_seconds,
            embedding.astype(np.float32).tobytes(),
        )
    except Exception as exc:
        logger.warning("embedding_cache_set_error", error=str(exc))


async def get_embeddings_batch(texts: list[str], dim: int) -> dict[str, np.ndarray]:
    """Return cached embeddings for a batch. Missing texts not in result."""
    cfg = get_settings().cache
    if not cfg.enabled or not cfg.embedding_enabled or not texts:
        return {}
    try:
        keys = [_key(t) for t in texts]
        values = await get_redis().mget(keys)
        result: dict[str, np.ndarray] = {}
        hits, misses = 0, 0
        for text, raw in zip(texts, values):
            if raw is None:
                misses += 1
                continue
            vec = np.frombuffer(raw, dtype=np.float32)
            if vec.shape[0] == dim:
                result[text] = vec
                hits += 1
        logger.info("embedding_cache_batch", hits=hits, misses=misses, total=len(texts))
        return result
    except Exception as exc:
        logger.warning("embedding_cache_batch_error", error=str(exc))
        return {}


async def set_embeddings_batch(texts: list[str], embeddings: np.ndarray) -> None:
    """Cache a batch of embeddings (texts[i] → embeddings[i])."""
    cfg = get_settings().cache
    if not cfg.enabled or not cfg.embedding_enabled:
        return
    try:
        pipe = get_redis().pipeline()
        for text, vec in zip(texts, embeddings):
            pipe.setex(_key(text), cfg.embedding_ttl_seconds, vec.astype(np.float32).tobytes())
        await pipe.execute()
    except Exception as exc:
        logger.warning("embedding_cache_batch_set_error", error=str(exc))
