"""
JWT access token and refresh token management.

Design decisions:
- Access tokens: short-lived (15 min), signed HS256, carry user_id + workspace_id + roles.
- Refresh tokens: long-lived (7 days), opaque random bytes stored as SHA-256 hash in DB.
  The raw token goes in an HTTP-only cookie — the hash lives in the DB for revocation.
- Token families: each login starts a new family UUID. If a refresh token is reused
  after rotation, the whole family is revoked (detects token theft).
- Claims validated: signature, exp, iss, aud, token_type.
  Never trust claims without full validation.

Time complexity: O(1) for HMAC-SHA256 signing/verification.
"""

from __future__ import annotations

import hashlib
import secrets
import uuid
from datetime import datetime, timedelta, timezone

import jwt

from src.core.config import get_settings
from src.core.exceptions import TokenExpiredError, TokenInvalidError

_ALG = "HS256"


def _settings():
    return get_settings()


# ── Access tokens ─────────────────────────────────────────────────────────────

def create_access_token(
    user_id: str,
    workspace_id: str,
    roles: list[str],
    permissions: list[str],
) -> str:
    """
    Create a signed JWT access token.

    Payload claims:
        sub   — user ID (subject)
        wid   — workspace ID
        roles — list of role names in this workspace
        perms — list of resolved permission names
        type  — "access" (prevents refresh tokens from being used as access tokens)
        iss   — issuer
        aud   — audience
        exp   — expiration
        iat   — issued at
        jti   — unique token ID (for future revocation if needed)
    """
    s = _settings()
    now = datetime.now(tz=timezone.utc)
    exp = now + timedelta(minutes=s.security.access_token_expire_minutes)

    payload = {
        "sub": user_id,
        "wid": workspace_id,
        "roles": roles,
        "perms": permissions,
        "type": "access",
        "iss": s.jwt_issuer,
        "aud": s.jwt_audience,
        "exp": exp,
        "iat": now,
        "jti": str(uuid.uuid4()),
    }
    return jwt.encode(payload, s.jwt_secret_key, algorithm=_ALG)


def decode_access_token(token: str) -> dict:
    """
    Decode and fully validate an access token.
    Raises TokenExpiredError or TokenInvalidError — never returns partial claims.
    """
    s = _settings()
    try:
        payload = jwt.decode(
            token,
            s.jwt_secret_key,
            algorithms=[_ALG],
            issuer=s.jwt_issuer,
            audience=s.jwt_audience,
            options={"require": ["sub", "exp", "iat", "iss", "aud", "type", "jti"]},
        )
    except jwt.ExpiredSignatureError:
        raise TokenExpiredError("Access token has expired.")
    except jwt.InvalidTokenError as exc:
        raise TokenInvalidError(f"Access token is invalid: {exc}")

    if payload.get("type") != "access":
        raise TokenInvalidError("Token type must be 'access'.")

    return payload


# ── Refresh tokens ────────────────────────────────────────────────────────────

def generate_refresh_token() -> tuple[str, str]:
    """
    Generate a cryptographically random refresh token.
    Returns (raw_token, token_hash).
    - raw_token: sent to client in HTTP-only cookie (never stored in DB)
    - token_hash: SHA-256 hex digest stored in DB for revocation checks
    """
    raw = secrets.token_urlsafe(64)
    token_hash = _hash_token(raw)
    return raw, token_hash


def hash_refresh_token(raw_token: str) -> str:
    """Hash a raw refresh token for DB lookup."""
    return _hash_token(raw_token)


def new_token_family() -> str:
    """Generate a new token family UUID for a fresh login session."""
    return str(uuid.uuid4())


def _hash_token(raw: str) -> str:
    return hashlib.sha256(raw.encode()).hexdigest()


def refresh_token_expiry() -> datetime:
    s = _settings()
    return datetime.now(tz=timezone.utc) + timedelta(days=s.security.refresh_token_expire_days)
