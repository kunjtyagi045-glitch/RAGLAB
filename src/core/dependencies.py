"""
FastAPI dependency injection helpers.

get_current_user() is the primary auth dependency — inject it into any
route that requires an authenticated user.

get_current_user_context() additionally resolves workspace-scoped
permissions from PostgreSQL on every request.
"""

from __future__ import annotations

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.exceptions import AuthenticationError
from src.core.schemas import UserContext
from src.database.database import get_db

_bearer = HTTPBearer(auto_error=False)


async def get_session(db: AsyncSession = Depends(get_db)) -> AsyncSession:
    """Alias for get_db — use whichever reads better in context."""
    return db


async def get_current_user_context(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
    db: AsyncSession = Depends(get_db),
) -> UserContext:
    """
    Validate the Bearer access token and return a fully resolved UserContext.
    Permissions are re-fetched from PostgreSQL on every request — not cached
    in the token — so revocations take effect immediately.

    Raises AuthenticationError (→ 401) if no or invalid token is provided.
    """
    from src.auth.authentication import get_current_user_context as _resolve

    if not credentials:
        raise AuthenticationError("Authentication required.")

    return await _resolve(credentials.credentials, db)


async def get_optional_user_context(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
    db: AsyncSession = Depends(get_db),
) -> UserContext | None:
    """Like get_current_user_context but returns None instead of raising for unauthenticated requests."""
    if not credentials:
        return None
    try:
        from src.auth.authentication import get_current_user_context as _resolve
        return await _resolve(credentials.credentials, db)
    except Exception:
        return None
