"""
Chunking service — picks the right strategy from config and runs it.

Strategy is set per workspace/request; defaults to config.yaml value.
"""

from __future__ import annotations

from src.chunking.base import BaseChunker, ChunkData
from src.core.config import get_settings
from src.core.exceptions import ConfigurationError

_STRATEGY_MAP: dict[str, type[BaseChunker]] = {}


def _get_map() -> dict[str, type[BaseChunker]]:
    global _STRATEGY_MAP
    if not _STRATEGY_MAP:
        from src.chunking.fixed_chunker import FixedChunker
        from src.chunking.recursive_chunker import RecursiveChunker
        from src.chunking.semantic_chunker import SemanticChunker
        _STRATEGY_MAP = {
            "fixed": FixedChunker,
            "recursive": RecursiveChunker,
            "semantic": SemanticChunker,
        }
    return _STRATEGY_MAP


def get_chunker(strategy: str | None = None) -> BaseChunker:
    settings = get_settings()
    cfg = settings.chunking
    chosen = strategy or cfg.strategy

    strategies = _get_map()
    cls = strategies.get(chosen)
    if cls is None:
        raise ConfigurationError(
            f"Unknown chunking strategy '{chosen}'. "
            f"Valid options: {', '.join(strategies)}"
        )

    if chosen == "fixed":
        return cls(chunk_size=cfg.chunk_size, chunk_overlap=cfg.chunk_overlap)
    elif chosen == "recursive":
        return cls(chunk_size=cfg.chunk_size, chunk_overlap=cfg.chunk_overlap)
    else:
        return cls(
            max_chunk_size=cfg.chunk_size,
            min_chunk_size=cfg.min_chunk_size,
        )


def chunk_text(text: str, strategy: str | None = None) -> list[ChunkData]:
    return get_chunker(strategy).chunk(text)
