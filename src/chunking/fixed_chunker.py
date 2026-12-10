"""
Fixed-size character chunker with configurable overlap.

Simple and fast. Best for structured text (code, tables) where
semantic boundaries don't map to natural paragraphs.
"""

from __future__ import annotations

from src.chunking.base import BaseChunker, ChunkData


class FixedChunker(BaseChunker):
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size.")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk(self, text: str, **kwargs) -> list[ChunkData]:
        chunks: list[ChunkData] = []
        step = self.chunk_size - self.chunk_overlap
        idx = 0
        chunk_index = 0

        while idx < len(text):
            end = min(idx + self.chunk_size, len(text))
            chunk_text = text[idx:end].strip()
            if chunk_text:
                chunks.append(ChunkData(
                    text=chunk_text,
                    chunk_index=chunk_index,
                    char_start=idx,
                    char_end=end,
                ))
                chunk_index += 1
            idx += step

        return chunks
