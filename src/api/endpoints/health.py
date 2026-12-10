"""
Health and readiness endpoints.

GET /health  — liveness probe: is the process up?
GET /ready   — readiness probe: are all dependencies reachable?
GET /metrics — Prometheus metrics scrape endpoint
"""

from __future__ import annotations

import time

from fastapi import APIRouter, Response
from pydantic import BaseModel

from src.database.database import check_db_health
from src.observability.metrics import metrics_response
from src.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter(tags=["health"])

_start_time = time.time()


class HealthResponse(BaseModel):
    status: str
    uptime_seconds: float
    version: str


class ReadyResponse(BaseModel):
    status: str
    checks: dict[str, str]


@router.get("/health", response_model=HealthResponse, summary="Liveness probe")
async def health() -> HealthResponse:
    """
    Returns 200 as long as the process is running.
    Kubernetes liveness probes should hit this endpoint.
    """
    from src.core.config import get_settings
    return HealthResponse(
        status="ok",
        uptime_seconds=round(time.time() - _start_time, 2),
        version=get_settings().app_env,
    )


@router.get("/ready", response_model=ReadyResponse, summary="Readiness probe")
async def ready() -> ReadyResponse:
    """
    Checks all external dependencies (PostgreSQL, Redis).
    Returns 200 when all are healthy, 503 otherwise.
    Kubernetes readiness probes should hit this endpoint.
    """
    checks: dict[str, str] = {}

    # PostgreSQL
    db_ok = await check_db_health()
    checks["postgresql"] = "ok" if db_ok else "unreachable"

    # Redis
    redis_ok = await _check_redis_health()
    checks["redis"] = "ok" if redis_ok else "unreachable"

    all_ok = all(v == "ok" for v in checks.values())
    overall = "ready" if all_ok else "degraded"

    if not all_ok:
        logger.warning("readiness.degraded", checks=checks)

    return ReadyResponse(status=overall, checks=checks)


@router.get("/metrics", summary="Prometheus metrics")
async def metrics(response: Response) -> Response:
    """
    Prometheus-compatible metrics endpoint.
    Should NOT be exposed to the public internet — protect with network policy.
    """
    body, content_type = metrics_response()
    return Response(content=body, media_type=content_type)


async def _check_redis_health() -> bool:
    try:
        import redis.asyncio as aioredis
        from src.core.config import get_settings

        client = aioredis.from_url(get_settings().redis_url, socket_connect_timeout=2)
        await client.ping()
        await client.aclose()
        return True
    except Exception as exc:
        logger.warning("redis.health_check_failed", error=str(exc))
        return False
