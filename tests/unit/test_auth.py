"""
Unit tests for authentication utilities (no DB required).
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone, timedelta

import pytest

from src.auth.jwt_handler import (
    create_access_token,
    decode_access_token,
    generate_refresh_token,
    hash_refresh_token,
    new_token_family,
)
from src.auth.password_handler import hash_password, verify_password
from src.core.exceptions import AuthenticationError


def test_refresh_token_raw_and_hash_differ():
    raw, hashed = generate_refresh_token()
    assert raw != hashed
    assert len(hashed) == 64  # SHA-256 hex = 64 chars


def test_refresh_token_hash_is_deterministic():
    raw, _ = generate_refresh_token()
    h1 = hash_refresh_token(raw)
    h2 = hash_refresh_token(raw)
    assert h1 == h2


def test_two_refresh_tokens_are_unique():
    raw1, _ = generate_refresh_token()
    raw2, _ = generate_refresh_token()
    assert raw1 != raw2


def test_token_family_is_valid_uuid():
    family = new_token_family()
    parsed = uuid.UUID(family)
    assert str(parsed) == family


def test_access_token_contains_all_required_claims():
    uid = str(uuid.uuid4())
    wid = str(uuid.uuid4())
    token = create_access_token(uid, wid, ["manager"], ["documents:create"])
    payload = decode_access_token(token)

    assert payload["sub"] == uid
    assert payload["wid"] == wid
    assert payload["type"] == "access"
    assert "manager" in payload["roles"]
    assert "documents:create" in payload["perms"]
    assert "jti" in payload
    assert "exp" in payload
    assert "iat" in payload


def test_password_hash_uses_argon2id():
    h = hash_password("Test1234")
    assert "$argon2id$" in h


def test_verify_password_timing_safe_on_wrong_password():
    """Wrong password raises AuthenticationError — doesn't return False."""
    h = hash_password("CorrectHorse1")
    with pytest.raises(AuthenticationError):
        verify_password("WrongHorse1", h)
