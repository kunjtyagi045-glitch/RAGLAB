"""
Cross-encoder reranker using sentence-transformers CrossEncoder.

Model: cross-encoder/ms-marco-MiniLM-L-6-v2
  - Trained on MS MARCO passage ranking
  - Input: (query, passage) pairs
  - Output: relevance logit (higher = more relevant)
  - ~90 MB download

The reranker takes the top-N candidates from RRF and re-scores each
(query, chunk_text) pair. This is slower than bi-encoder search
(O(N) forward passes instead of O(1)) but significantly more accurate.

It runs in a thread pool to avoid blocking the event loop.
Singleton model loading with a threading lock.
"""

from __future__ import annotations

import asyncio
import threading
from typing import Any

from src.core.config import get_settings
from src.core.exceptions import RetrievalError
from src.utils.logger import get_logger

logger = get_logger(__name__)

_lock = threading.Lock()
_cross_encoder: Any = None


def _load_cross_encoder():
    global _cross_encoder
    if _cross_encoder is not None:
        return _cross_encoder
    with _lock:
        if _cross_encoder is not None:
            return _cross_encoder
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RetrievalError(
                "sentence-transformers is not installed (required for reranking)."
            ) from exc
        cfg = get_settings().reranking
        logger.info("reranker_loading", model=cfg.model)
        _cross_encoder = CrossEncoder(cfg.model)
        logger.info("reranker_loaded", model=cfg.model)
    return _cross_encoder


def _rerank_sync(query: str, candidates: list[dict]) -> list[dict]:
    """Rerank candidates in-place. Each dict must have 'text' key."""
    if not candidates:
        return candidates

    model = _load_cross_encoder()
    cfg = get_settings().reranking

    pairs = [(query, c["text"]) for c in candidates]
    scores = model.predict(pairs, batch_size=cfg.batch_size)

    for c, score in zip(candidates, scores):
        c["rerank_score"] = float(score)

    return sorted(candidates, key=lambda c: c["rerank_score"], reverse=True)


async def rerank(query: str, candidates: list[dict]) -> list[dict]:
    """
    Async reranking — runs the cross-encoder in a thread pool.
    candidates: list of dicts with at least 'chunk_id' and 'text' keys.
    Returns the same list sorted by rerank_score descending.
    """
    if not candidates:
        return candidates
    return await asyncio.to_thread(_rerank_sync, query, candidates)
