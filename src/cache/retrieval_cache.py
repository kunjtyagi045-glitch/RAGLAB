"""
Layer 4 — Retrieval cache.

Key:   raglab:cache:retrieval:{workspace_id}:{sha256(strategy+query)}
Value: JSON-serialised list[RetrievalResult]
TTL:   retrieval_ttl_seconds (default 30 minutes)

Caches the full ranked list of chunks returned by hybrid retrieval so
identical queries in the same workspace skip BM25 + FAISS + reranking.

RetrievalResult is serialised as a plain dict (Pydantic .model_dump() with
UUID → str conversion) to keep JSON clean.
"""

from __future__ import annotations

import hashlib
import json

from src.cache.redis_client import get_redis
from src.core.config import get_settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

_PREFIX = "raglab:cache:retrieval"


def _key(workspace_id: str, query: str, strategy: str) -> str:
    h = hashlib.sha256(f"{strategy}:{query.lower().strip()}".encode()).hexdigest()
    return f"{_PREFIX}:{workspace_id}:{h}"


def _serialise(results: list) -> str:
    rows = []
    for r in results:
        d = r.model_dump()
        # Convert UUID fields to str so JSON can serialise them
        for field in ("chunk_id", "document_id", "workspace_id"):
            if field in d and d[field] is not None:
                d[field] = str(d[field])
        rows.append(d)
    return json.dumps(rows)


def _deserialise(raw: bytes) -> list[dict]:
    return json.loads(raw)


async def get_retrieval(
    workspace_id: str, query: str, strategy: str
) -> list[dict] | None:
    cfg = get_settings().cache
    if not cfg.enabled or not cfg.retrieval_enabled:
        return None
    try:
        raw = await get_redis().get(_key(workspace_id, query, strategy))
        if raw is None:
            return None
        data = _deserialise(raw)
        logger.info("retrieval_cache_hit", workspace_id=workspace_id, results=len(data))
        return data
    except Exception as exc:
        logger.warning("retrieval_cache_get_error", error=str(exc))
        return None


async def set_retrieval(
    workspace_id: str, query: str, strategy: str, results: list
) -> None:
    cfg = get_settings().cache
    if not cfg.enabled or not cfg.retrieval_enabled or not results:
        return
    try:
        payload = _serialise(results)
        await get_redis().setex(
            _key(workspace_id, query, strategy),
            cfg.retrieval_ttl_seconds,
            payload,
        )
        logger.info("retrieval_cache_set", workspace_id=workspace_id, results=len(results))
    except Exception as exc:
        logger.warning("retrieval_cache_set_error", error=str(exc))


async def invalidate_workspace(workspace_id: str) -> int:
    try:
        pattern = f"{_PREFIX}:{workspace_id}:*"
        keys = await get_redis().keys(pattern)
        if keys:
            return await get_redis().delete(*keys)
        return 0
    except Exception as exc:
        logger.warning("retrieval_cache_invalidate_error", error=str(exc))
        return 0
