"""
HTTP-only cookie management for refresh tokens.

Why HTTP-only cookies instead of localStorage?
- JavaScript cannot read HTTP-only cookies — XSS attacks cannot steal the token.
- Secure flag: only sent over HTTPS in production.
- SameSite=Lax: blocks CSRF from cross-site requests while allowing top-level navigations.
- In development (HTTP), Secure is omitted so the cookie works over localhost.

The access token is returned in the JSON response body and stored in memory
(React state / TanStack Query cache) — never in localStorage.
"""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import Request, Response

from src.core.config import get_settings

_COOKIE_NAME = "raglab_refresh"


def set_refresh_cookie(response: Response, raw_token: str, expires_at: datetime) -> None:
    """Write the refresh token into a secure HTTP-only cookie."""
    s = get_settings()
    max_age = int((expires_at - datetime.now(tz=timezone.utc)).total_seconds())

    response.set_cookie(
        key=_COOKIE_NAME,
        value=raw_token,
        max_age=max_age,
        httponly=True,
        secure=s.is_production,       # True in prod (HTTPS only), False in dev
        samesite="lax",
        path="/api/v1/auth",          # Scoped to auth endpoints only
    )


def clear_refresh_cookie(response: Response) -> None:
    """Expire the refresh token cookie on logout."""
    response.delete_cookie(
        key=_COOKIE_NAME,
        path="/api/v1/auth",
        httponly=True,
        samesite="lax",
    )


def get_refresh_token_from_cookie(request: Request) -> str | None:
    """Extract the raw refresh token from the incoming request cookie."""
    return request.cookies.get(_COOKIE_NAME)
