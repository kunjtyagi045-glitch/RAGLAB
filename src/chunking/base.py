"""
Base types for the chunking layer.

ChunkData is the intermediate representation produced by any chunker.
It carries the text and positional metadata but NOT an embedding —
that happens later in the embedding service.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ChunkData:
    text: str
    chunk_index: int
    char_start: int
    char_end: int
    page_number: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseChunker(ABC):
    @abstractmethod
    def chunk(self, text: str, **kwargs) -> list[ChunkData]:
        """
        Split text into chunks.
        Returns ChunkData objects in order.
        """
