"""
Text preprocessor: cleans and normalises extracted text before chunking.

Operations (in order):
1. Unicode normalisation (NFC — compose canonical equivalents)
2. Strip null bytes and control characters (keep tab + newline)
3. Collapse runs of whitespace while preserving paragraph breaks
4. Strip BOM / zero-width chars
5. Truncate to max_chars (configurable, default 2 MiB of text)
"""

from __future__ import annotations

import re
import unicodedata

_MAX_TEXT_CHARS = 2_000_000
_CTRL_RE = re.compile(r"[^\x09\x0A\x0D\x20-퟿-�\U00010000-\U0010FFFF]")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_MULTI_NL_RE = re.compile(r"\n{3,}")
_ZERO_WIDTH_RE = re.compile(r"[​‌‍﻿­]")


def preprocess(text: str, max_chars: int = _MAX_TEXT_CHARS) -> str:
    """
    Clean and normalise text for downstream chunking.
    Returns the cleaned string.
    """
    text = unicodedata.normalize("NFC", text)
    text = _ZERO_WIDTH_RE.sub("", text)
    text = _CTRL_RE.sub("", text)
    text = _MULTI_SPACE_RE.sub(" ", text)
    text = _MULTI_NL_RE.sub("\n\n", text)
    text = text.strip()

    if len(text) > max_chars:
        text = text[:max_chars]

    return text


def word_count(text: str) -> int:
    return len(text.split())


def char_count(text: str) -> int:
    return len(text)
