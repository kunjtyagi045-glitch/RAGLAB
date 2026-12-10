"""
Content-level deduplication using SHA-256.

Deduplication scope is per-workspace — the same document uploaded to two
different workspaces is NOT considered a duplicate.

The hash is computed over the preprocessed text (not the raw bytes) so
that re-uploads with identical content but different formatting/encoding
are caught. The raw file hash is stored separately for binary dedup checks.
"""

from __future__ import annotations

import hashlib


def sha256_text(text: str) -> str:
    """Return lowercase hex SHA-256 of UTF-8 encoded text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    """Return lowercase hex SHA-256 of raw bytes (for binary dedup)."""
    return hashlib.sha256(data).hexdigest()


def is_duplicate(
    content_hash: str,
    existing_hashes: set[str],
) -> bool:
    """Return True if content_hash already exists in the workspace."""
    return content_hash in existing_hashes
