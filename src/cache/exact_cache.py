"""
Layer 1 — Exact cache.

Key:   raglab:cache:exact:{workspace_id}:{sha256(normalised_query)}
Value: JSON blob  {answer: str, citations: list, cached_at: iso}
TTL:   exact_ttl_seconds (default 1 hour)

A cache hit returns the full RAG answer without any retrieval or LLM call.
Normalisation: lowercase + strip whitespace so "What is Redis?" and
"what is redis?" hit the same entry.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

from src.cache.redis_client import get_redis
from src.core.config import get_settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

_PREFIX = "raglab:cache:exact"


def _key(workspace_id: str, query: str) -> str:
    normalised = query.lower().strip()
    h = hashlib.sha256(normalised.encode()).hexdigest()
    return f"{_PREFIX}:{workspace_id}:{h}"


async def get_exact(workspace_id: str, query: str) -> dict | None:
    cfg = get_settings().cache
    if not cfg.enabled or not cfg.exact_enabled:
        return None
    try:
        raw = await get_redis().get(_key(workspace_id, query))
        if raw is None:
            return None
        data = json.loads(raw)
        logger.info("exact_cache_hit", workspace_id=workspace_id)
        return data
    except Exception as exc:
        logger.warning("exact_cache_get_error", error=str(exc))
        return None


async def set_exact(workspace_id: str, query: str, answer: str, citations: list) -> None:
    cfg = get_settings().cache
    if not cfg.enabled or not cfg.exact_enabled:
        return
    try:
        payload = json.dumps({
            "answer": answer,
            "citations": citations,
            "cached_at": datetime.now(timezone.utc).isoformat(),
        })
        await get_redis().setex(_key(workspace_id, query), cfg.exact_ttl_seconds, payload)
        logger.info("exact_cache_set", workspace_id=workspace_id)
    except Exception as exc:
        logger.warning("exact_cache_set_error", error=str(exc))


async def invalidate_workspace(workspace_id: str) -> int:
    """Delete all exact cache entries for a workspace."""
    try:
        pattern = f"{_PREFIX}:{workspace_id}:*"
        keys = await get_redis().keys(pattern)
        if keys:
            return await get_redis().delete(*keys)
        return 0
    except Exception as exc:
        logger.warning("exact_cache_invalidate_error", error=str(exc))
        return 0
