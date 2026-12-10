"""
Redis sliding-window rate limiter middleware.

Each request costs 1 unit. The window is a Redis sorted set:
  key   = raglab:ratelimit:{window_name}:{identifier}
  score = Unix timestamp (float)
  member = UUID per request (unique)

On each request:
  1. Remove entries older than window_seconds.
  2. Count remaining entries.
  3. If count >= limit → 429.
  4. Otherwise add this request and set TTL.

Identifier is resolved from:
  - X-Forwarded-For header (first IP, stripped)
  - Request client.host (fallback)

Rate limit windows (applied in order, first match wins):
  POST /api/v1/auth/login     → 10 req / 60 s  (brute-force protection)
  POST /api/v1/auth/register  → 5  req / 300 s
  /api/v1/*/query             → 60 req / 60 s
  default                     → 300 req / 60 s
"""

from __future__ import annotations

import time
import uuid

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from src.utils.logger import get_logger

logger = get_logger(__name__)

# (path_prefix, method_or_None, limit, window_seconds, window_name)
_RULES: list[tuple[str, str | None, int, int, str]] = [
    ("/api/v1/auth/login", "POST", 10, 60, "auth_login"),
    ("/api/v1/auth/register", "POST", 5, 300, "auth_register"),
    ("/query", None, 60, 60, "query"),
    ("", None, 300, 60, "default"),
]


def _get_identifier(request: Request) -> str:
    forwarded_for = request.headers.get("X-Forwarded-For")
    if forwarded_for:
        return forwarded_for.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _match_rule(path: str, method: str) -> tuple[int, int, str]:
    for prefix, rule_method, limit, window, name in _RULES:
        if prefix and prefix not in path:
            continue
        if rule_method and rule_method != method:
            continue
        return limit, window, name
    return 300, 60, "default"


class RateLimiterMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, *, enabled: bool = True) -> None:
        super().__init__(app)
        self._enabled = enabled

    async def dispatch(self, request: Request, call_next) -> Response:
        if not self._enabled:
            return await call_next(request)

        # Health check exempt
        if request.url.path in {"/health", "/healthz"}:
            return await call_next(request)

        limit, window_seconds, window_name = _match_rule(
            request.url.path, request.method
        )
        identifier = _get_identifier(request)
        key = f"raglab:ratelimit:{window_name}:{identifier}"

        try:
            from src.cache.redis_client import get_redis
            redis = await get_redis()

            now = time.time()
            cutoff = now - window_seconds
            member = str(uuid.uuid4())

            pipe = redis.pipeline()
            pipe.zremrangebyscore(key, 0, cutoff)
            pipe.zcard(key)
            pipe.zadd(key, {member: now})
            pipe.expire(key, window_seconds + 1)
            results = await pipe.execute()

            current_count = results[1]

            if current_count >= limit:
                retry_after = window_seconds
                logger.warning(
                    "rate_limit.exceeded",
                    identifier=identifier,
                    path=request.url.path,
                    window=window_name,
                    count=current_count,
                    limit=limit,
                )
                return JSONResponse(
                    status_code=429,
                    content={"error": "Too many requests. Please slow down."},
                    headers={"Retry-After": str(retry_after)},
                )

        except Exception as exc:
            # Redis unavailable → fail open (don't block legitimate traffic)
            logger.warning("rate_limiter.redis_unavailable", error=str(exc))

        return await call_next(request)
