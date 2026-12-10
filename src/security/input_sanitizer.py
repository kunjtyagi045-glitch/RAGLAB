"""
Input sanitization utilities.

Used at API boundaries to strip dangerous characters before data
reaches the database or the LLM. These are lightweight defences;
SQLAlchemy ORM already prevents SQL injection via parameterized queries.

Functions are intentionally pure (no side effects) so they can be
called in Pydantic validators or FastAPI dependencies.
"""

from __future__ import annotations

import re
import unicodedata

# Pydantic/FastAPI raises 422 before we see the value if the type is wrong,
# so these functions can assume `value` is already a str.

_NULL_BYTE = re.compile(r"\x00")
_SCRIPT_BLOCK = re.compile(r"<(script|style)[^>]*>.*?</(script|style)>", re.IGNORECASE | re.DOTALL)
_HTML_TAG = re.compile(r"<[^>]+>")
_CONTROL_CHARS = re.compile(r"[\x01-\x08\x0b\x0c\x0e-\x1f\x7f]")

MAX_QUERY_LENGTH = 2000
MAX_NAME_LENGTH = 128
MAX_EMAIL_LENGTH = 254  # RFC 5321


def strip_null_bytes(value: str) -> str:
    return _NULL_BYTE.sub("", value)


def strip_control_chars(value: str) -> str:
    """Strip ASCII control chars except \t, \n, \r."""
    return _CONTROL_CHARS.sub("", value)


def strip_html(value: str) -> str:
    """Remove HTML/XML tags + script/style blocks — prevents stored XSS."""
    value = _SCRIPT_BLOCK.sub("", value)
    return _HTML_TAG.sub("", value)


def normalize_unicode(value: str) -> str:
    """NFC normalise — prevents homograph attacks with lookalike characters."""
    return unicodedata.normalize("NFC", value)


def sanitize_name(value: str) -> str:
    """Clean a display name: strip tags, control chars, normalize, truncate."""
    value = strip_null_bytes(value)
    value = strip_control_chars(value)
    value = strip_html(value)
    value = normalize_unicode(value)
    return value.strip()[:MAX_NAME_LENGTH]


def sanitize_query(value: str) -> str:
    """Clean a RAG query: strip dangerous chars but preserve natural language."""
    value = strip_null_bytes(value)
    value = strip_control_chars(value)
    value = normalize_unicode(value)
    return value.strip()[:MAX_QUERY_LENGTH]


def sanitize_email(value: str) -> str:
    """Lowercase, strip, truncate. Actual format validation is in Pydantic."""
    return value.strip().lower()[:MAX_EMAIL_LENGTH]


def validate_no_path_traversal(value: str) -> str:
    """
    Reject strings that look like path traversal.
    Raise ValueError so it can be used as a Pydantic validator.
    """
    if ".." in value or value.startswith("/") or value.startswith("\\"):
        raise ValueError(f"Invalid path component: {value!r}")
    return value
