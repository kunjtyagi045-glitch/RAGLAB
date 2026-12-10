"""
Layer 2 — Semantic cache.

Stores previous answers indexed by their query embedding.
On lookup: embed the new query, compare cosine similarity against all
stored query embeddings, return the cached answer if best match ≥ threshold.

Storage layout (per workspace):
  raglab:cache:semantic:{workspace_id}:index     → Redis List of entry_ids (oldest first)
  raglab:cache:semantic:{workspace_id}:entry:{id} → JSON {embedding_b64, answer, citations}

Why a List for the index:
  - RPUSH new, LTRIM to max_entries → O(1) insert + automatic LRU eviction
  - LRANGE to scan all entries → O(N), acceptable for N ≤ 1000

Semantic cache is intentionally workspace-scoped — different workspaces have
different document sets and the same phrasing may have different valid answers.
"""

from __future__ import annotations

import base64
import hashlib
import json
import uuid

import numpy as np

from src.cache.redis_client import get_redis
from src.core.config import get_settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

_INDEX_PREFIX = "raglab:cache:semantic"


def _index_key(workspace_id: str) -> str:
    return f"{_INDEX_PREFIX}:{workspace_id}:index"


def _entry_key(workspace_id: str, entry_id: str) -> str:
    return f"{_INDEX_PREFIX}:{workspace_id}:entry:{entry_id}"


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


async def get_semantic(
    workspace_id: str,
    query_embedding: np.ndarray,
) -> dict | None:
    cfg = get_settings().cache
    if not cfg.enabled or not cfg.semantic_enabled:
        return None

    threshold = cfg.semantic_threshold
    try:
        redis = get_redis()
        entry_ids = await redis.lrange(_index_key(workspace_id), 0, -1)
        if not entry_ids:
            return None

        best_score = -1.0
        best_entry = None

        for eid in entry_ids:
            raw = await redis.get(_entry_key(workspace_id, eid.decode()))
            if raw is None:
                continue
            data = json.loads(raw)
            cached_vec = np.frombuffer(
                base64.b64decode(data["embedding_b64"]), dtype=np.float32
            )
            score = _cosine(query_embedding, cached_vec)
            if score > best_score:
                best_score = score
                best_entry = data

        if best_entry and best_score >= threshold:
            logger.info(
                "semantic_cache_hit",
                workspace_id=workspace_id,
                score=round(best_score, 4),
            )
            return {"answer": best_entry["answer"], "citations": best_entry["citations"]}

        return None

    except Exception as exc:
        logger.warning("semantic_cache_get_error", error=str(exc))
        return None


async def set_semantic(
    workspace_id: str,
    query_embedding: np.ndarray,
    answer: str,
    citations: list,
) -> None:
    cfg = get_settings().cache
    if not cfg.enabled or not cfg.semantic_enabled:
        return
    try:
        redis = get_redis()
        entry_id = str(uuid.uuid4())
        payload = json.dumps({
            "embedding_b64": base64.b64encode(
                query_embedding.astype(np.float32).tobytes()
            ).decode(),
            "answer": answer,
            "citations": citations,
        })

        ttl = cfg.semantic_ttl_seconds
        await redis.setex(_entry_key(workspace_id, entry_id), ttl, payload)

        # Add to index list, trim to max entries
        idx_key = _index_key(workspace_id)
        await redis.rpush(idx_key, entry_id)
        await redis.ltrim(idx_key, -cfg.max_semantic_entries, -1)
        await redis.expire(idx_key, ttl)

        logger.info("semantic_cache_set", workspace_id=workspace_id)
    except Exception as exc:
        logger.warning("semantic_cache_set_error", error=str(exc))


async def invalidate_workspace(workspace_id: str) -> int:
    try:
        redis = get_redis()
        entry_ids = await redis.lrange(_index_key(workspace_id), 0, -1)
        keys = [_entry_key(workspace_id, eid.decode()) for eid in entry_ids]
        keys.append(_index_key(workspace_id))
        return await redis.delete(*keys) if keys else 0
    except Exception as exc:
        logger.warning("semantic_cache_invalidate_error", error=str(exc))
        return 0
