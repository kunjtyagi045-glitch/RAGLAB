"""
Login brute-force guard.

Tracks failed login attempts per email in Redis.
After MAX_ATTEMPTS consecutive failures, locks the account for LOCKOUT_SECONDS.

Keys:
  raglab:loginfail:{sha256(email)}  → counter (TTL = LOCKOUT_SECONDS)

On success: key is deleted.
On failure: key is incremented; TTL reset only on first failure.

Callers must call check_login_allowed() BEFORE authenticating and
record_login_success() / record_login_failure() AFTER.
"""

from __future__ import annotations

import hashlib

from src.core.exceptions import AuthenticationError
from src.utils.logger import get_logger

logger = get_logger(__name__)

MAX_ATTEMPTS = 10
LOCKOUT_SECONDS = 300  # 5 minutes


def _key(email: str) -> str:
    h = hashlib.sha256(email.lower().encode()).hexdigest()
    return f"raglab:loginfail:{h}"


async def check_login_allowed(email: str) -> None:
    """
    Raise AuthenticationError if the account is locked out.
    Fails open if Redis is unavailable.
    """
    try:
        from src.cache.redis_client import get_redis
        redis = await get_redis()
        raw = await redis.get(_key(email))
        if raw and int(raw) >= MAX_ATTEMPTS:
            logger.warning("login_guard.locked_out", email_hash=_key(email)[-8:])
            raise AuthenticationError(
                "Account temporarily locked due to too many failed attempts. "
                "Try again in a few minutes."
            )
    except AuthenticationError:
        raise
    except Exception as exc:
        logger.warning("login_guard.redis_unavailable", error=str(exc))


async def record_login_failure(email: str) -> None:
    """Increment failure counter. Lock for LOCKOUT_SECONDS after MAX_ATTEMPTS."""
    try:
        from src.cache.redis_client import get_redis
        redis = await get_redis()
        key = _key(email)
        count = await redis.incr(key)
        if count == 1:
            # First failure — set TTL (rolling window from first failure)
            await redis.expire(key, LOCKOUT_SECONDS)
        logger.info("login_guard.failure_recorded", count=count, max=MAX_ATTEMPTS)
    except Exception as exc:
        logger.warning("login_guard.redis_unavailable", error=str(exc))


async def record_login_success(email: str) -> None:
    """Clear failure counter on successful login."""
    try:
        from src.cache.redis_client import get_redis
        redis = await get_redis()
        await redis.delete(_key(email))
    except Exception as exc:
        logger.warning("login_guard.redis_unavailable", error=str(exc))
