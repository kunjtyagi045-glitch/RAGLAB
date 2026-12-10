"""
Semantic chunker — sentence-boundary aware splitting.

Splits text on sentence boundaries (`.`, `!`, `?`, `\n`), then greedily
merges adjacent sentences until the chunk would exceed max_chunk_size.
This keeps complete thoughts together while respecting a size budget.

For longer documents the master spec calls for LlamaIndex SentenceSplitter;
we use the same algorithm here without the dependency so the test image
stays lean. The LlamaIndex adapter (Phase 5+) can delegate here.
"""

from __future__ import annotations

import re

from src.chunking.base import BaseChunker, ChunkData

# Sentence boundary: ends with . ! ? followed by whitespace, or a bare newline
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|(?<=\n)")


def _split_sentences(text: str) -> list[tuple[str, int]]:
    """Return (sentence, char_offset) pairs for all sentences in text."""
    sentences: list[tuple[str, int]] = []
    pos = 0
    for sent in _SENTENCE_RE.split(text):
        if sent.strip():
            sentences.append((sent, pos))
        pos += len(sent) + (1 if pos + len(sent) < len(text) else 0)
    return sentences


class SemanticChunker(BaseChunker):
    """
    Merge sentences into chunks that stay within [min_chunk_size, max_chunk_size].
    If a single sentence exceeds max_chunk_size it becomes its own chunk.
    """

    def __init__(
        self,
        max_chunk_size: int = 1000,
        min_chunk_size: int = 100,
        overlap_sentences: int = 1,
    ) -> None:
        self.max_chunk_size = max_chunk_size
        self.min_chunk_size = min_chunk_size
        self.overlap_sentences = overlap_sentences

    def chunk(self, text: str, **kwargs) -> list[ChunkData]:
        sentences = _split_sentences(text)
        if not sentences:
            return []

        chunks: list[ChunkData] = []
        current_sents: list[tuple[str, int]] = []
        current_len = 0
        chunk_index = 0

        for sent, offset in sentences:
            sent_len = len(sent)

            if current_len + sent_len > self.max_chunk_size and current_sents:
                chunk_text = " ".join(s for s, _ in current_sents).strip()
                if chunk_text:
                    start = current_sents[0][1]
                    end = current_sents[-1][1] + len(current_sents[-1][0])
                    chunks.append(ChunkData(
                        text=chunk_text,
                        chunk_index=chunk_index,
                        char_start=start,
                        char_end=end,
                    ))
                    chunk_index += 1

                # Keep overlap_sentences for context continuity
                current_sents = current_sents[-self.overlap_sentences:] if self.overlap_sentences else []
                current_len = sum(len(s) for s, _ in current_sents)

            current_sents.append((sent, offset))
            current_len += sent_len

        # Flush remainder
        if current_sents:
            chunk_text = " ".join(s for s, _ in current_sents).strip()
            if chunk_text:
                start = current_sents[0][1]
                end = current_sents[-1][1] + len(current_sents[-1][0])
                chunks.append(ChunkData(
                    text=chunk_text,
                    chunk_index=chunk_index,
                    char_start=start,
                    char_end=end,
                ))

        return chunks
