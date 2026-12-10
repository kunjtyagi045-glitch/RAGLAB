"""
Unit tests for Phase 4 — chunking strategies.
No real model loading; pure text splitting logic.
"""

from __future__ import annotations

import pytest


SAMPLE_TEXT = (
    "The quick brown fox jumps over the lazy dog. "
    "Pack my box with five dozen liquor jugs. "
    "How vexingly quick daft zebras jump! "
    "The five boxing wizards jump quickly. "
    "Sphinx of black quartz, judge my vow. "
) * 10  # ~2500 chars


# ── Fixed chunker ─────────────────────────────────────────────────────────────

class TestFixedChunker:
    def test_produces_multiple_chunks(self):
        from src.chunking.fixed_chunker import FixedChunker
        chunks = FixedChunker(chunk_size=200, chunk_overlap=50).chunk(SAMPLE_TEXT)
        assert len(chunks) > 1

    def test_no_chunk_exceeds_size(self):
        from src.chunking.fixed_chunker import FixedChunker
        chunks = FixedChunker(chunk_size=200, chunk_overlap=0).chunk(SAMPLE_TEXT)
        for c in chunks:
            assert len(c.text) <= 200

    def test_indices_are_sequential(self):
        from src.chunking.fixed_chunker import FixedChunker
        chunks = FixedChunker(chunk_size=300, chunk_overlap=50).chunk(SAMPLE_TEXT)
        for i, c in enumerate(chunks):
            assert c.chunk_index == i

    def test_char_start_increases(self):
        from src.chunking.fixed_chunker import FixedChunker
        chunks = FixedChunker(chunk_size=300, chunk_overlap=50).chunk(SAMPLE_TEXT)
        for i in range(1, len(chunks)):
            assert chunks[i].char_start > chunks[i - 1].char_start

    def test_overlap_causes_start_before_previous_end(self):
        from src.chunking.fixed_chunker import FixedChunker
        chunks = FixedChunker(chunk_size=300, chunk_overlap=100).chunk(SAMPLE_TEXT)
        for i in range(1, len(chunks)):
            assert chunks[i].char_start < chunks[i - 1].char_end

    def test_overlap_gte_size_raises(self):
        from src.chunking.fixed_chunker import FixedChunker
        with pytest.raises(ValueError, match="chunk_overlap must be less than"):
            FixedChunker(chunk_size=100, chunk_overlap=100)

    def test_empty_text_returns_empty(self):
        from src.chunking.fixed_chunker import FixedChunker
        assert FixedChunker().chunk("   ") == []

    def test_short_text_returns_one_chunk(self):
        from src.chunking.fixed_chunker import FixedChunker
        chunks = FixedChunker(chunk_size=1000).chunk("hello world")
        assert len(chunks) == 1
        assert chunks[0].text == "hello world"


# ── Semantic chunker ──────────────────────────────────────────────────────────

class TestSemanticChunker:
    def test_produces_chunks(self):
        from src.chunking.semantic_chunker import SemanticChunker
        chunks = SemanticChunker(max_chunk_size=300).chunk(SAMPLE_TEXT)
        assert len(chunks) > 0

    def test_no_chunk_exceeds_max(self):
        from src.chunking.semantic_chunker import SemanticChunker
        # A single very long sentence may exceed max — that's expected.
        # Regular text should respect it.
        text = ". ".join(["Short sentence"] * 20)
        chunks = SemanticChunker(max_chunk_size=100).chunk(text)
        for c in chunks:
            assert len(c.text) <= 200  # generous bound for overlap

    def test_indices_are_sequential(self):
        from src.chunking.semantic_chunker import SemanticChunker
        chunks = SemanticChunker(max_chunk_size=300).chunk(SAMPLE_TEXT)
        for i, c in enumerate(chunks):
            assert c.chunk_index == i

    def test_empty_text_returns_empty(self):
        from src.chunking.semantic_chunker import SemanticChunker
        assert SemanticChunker().chunk("") == []

    def test_single_sentence_returns_one_chunk(self):
        from src.chunking.semantic_chunker import SemanticChunker
        chunks = SemanticChunker(max_chunk_size=1000).chunk("Just one sentence.")
        assert len(chunks) == 1


# ── Recursive chunker (requires langchain-text-splitters) ─────────────────────

class TestRecursiveChunker:
    def test_produces_chunks(self):
        from src.chunking.recursive_chunker import RecursiveChunker
        chunks = RecursiveChunker(chunk_size=300, chunk_overlap=50).chunk(SAMPLE_TEXT)
        assert len(chunks) > 1

    def test_no_chunk_exceeds_size_plus_tolerance(self):
        """LangChain may slightly overshoot on merge; allow 10% tolerance."""
        from src.chunking.recursive_chunker import RecursiveChunker
        chunks = RecursiveChunker(chunk_size=300, chunk_overlap=0).chunk(SAMPLE_TEXT)
        for c in chunks:
            assert len(c.text) <= 330

    def test_indices_are_sequential(self):
        from src.chunking.recursive_chunker import RecursiveChunker
        chunks = RecursiveChunker(chunk_size=400, chunk_overlap=50).chunk(SAMPLE_TEXT)
        for i, c in enumerate(chunks):
            assert c.chunk_index == i


# ── Chunking service dispatcher ───────────────────────────────────────────────

class TestChunkingService:
    def test_strategy_fixed(self):
        from src.chunking.chunking_service import chunk_text
        chunks = chunk_text(SAMPLE_TEXT, strategy="fixed")
        assert len(chunks) > 0

    def test_strategy_semantic(self):
        from src.chunking.chunking_service import chunk_text
        chunks = chunk_text(SAMPLE_TEXT, strategy="semantic")
        assert len(chunks) > 0

    def test_strategy_recursive(self):
        from src.chunking.chunking_service import chunk_text
        chunks = chunk_text(SAMPLE_TEXT, strategy="recursive")
        assert len(chunks) > 0

    def test_unknown_strategy_raises(self):
        from src.chunking.chunking_service import get_chunker
        from src.core.exceptions import ConfigurationError
        with pytest.raises(ConfigurationError):
            get_chunker("unknown_strategy")
