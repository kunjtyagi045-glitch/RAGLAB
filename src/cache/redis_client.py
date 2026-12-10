"""
Async Redis client singleton.

Uses redis[asyncio] ≥ 5.0. One connection pool per process, shared across
all cache layers. Lazy-initialised on first use.

The connection pool is configured with decode_responses=False so raw bytes
(embeddings, pickled objects) can be stored without encoding issues.
"""

from __future__ import annotations

import threading
from typing import Optional

import redis.asyncio as aioredis

from src.core.config import get_settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

_pool: Optional[aioredis.ConnectionPool] = None
_lock = threading.Lock()


def get_redis_pool() -> aioredis.ConnectionPool:
    global _pool
    if _pool is None:
        with _lock:
            if _pool is None:
                url = get_settings().redis_url
                _pool = aioredis.ConnectionPool.from_url(
                    url,
                    decode_responses=False,
                    max_connections=20,
                )
                logger.info("redis_pool_created", url=url)
    return _pool


def get_redis() -> aioredis.Redis:
    return aioredis.Redis(connection_pool=get_redis_pool())


async def ping() -> bool:
    try:
        client = get_redis()
        return await client.ping()
    except Exception:
        return False
