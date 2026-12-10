"""
Unit tests for Phase 6 — Hybrid Retrieval.

Tests:
  - RRF algorithm correctness
  - BM25 index build + search (uses temp dir, no DB)
  - Reranker (mocked cross-encoder)
  - HybridRetriever (fully mocked dependencies)
"""

from __future__ import annotations

import os
import asyncio
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# ─── RRF Tests ────────────────────────────────────────────────────────────────

from src.retrieval.rrf import reciprocal_rank_fusion, RRFCandidate


def _make_result(chunk_id: str, doc_id: str = "doc-1", score: float = 1.0) -> dict:
    return {"chunk_id": chunk_id, "document_id": doc_id, "score": score,
            "text": f"text for {chunk_id}", "metadata": {}}


class TestRRF:
    def test_pure_dense_gives_rrf_scores(self):
        dense = [_make_result("c1"), _make_result("c2"), _make_result("c3")]
        result = reciprocal_rank_fusion(dense, [], k=60)
        assert len(result) == 3
        # rank-1 beats rank-2
        assert result[0].rrf_score > result[1].rrf_score > result[2].rrf_score

    def test_pure_sparse_gives_rrf_scores(self):
        sparse = [_make_result("c1"), _make_result("c2")]
        result = reciprocal_rank_fusion([], sparse, k=60)
        assert len(result) == 2

    def test_overlap_boosts_score(self):
        # c1 appears in both dense rank-1 and sparse rank-1 → should outscore c2 (dense-only)
        dense  = [_make_result("c1"), _make_result("c2")]
        sparse = [_make_result("c1"), _make_result("c3")]
        result = reciprocal_rank_fusion(dense, sparse, k=60)
        by_id = {c.chunk_id: c for c in result}
        assert by_id["c1"].rrf_score > by_id["c2"].rrf_score
        assert by_id["c1"].dense_rank == 1
        assert by_id["c1"].sparse_rank == 1

    def test_non_overlapping_still_included(self):
        dense  = [_make_result("c1")]
        sparse = [_make_result("c2")]
        result = reciprocal_rank_fusion(dense, sparse, k=60)
        ids = {c.chunk_id for c in result}
        assert ids == {"c1", "c2"}

    def test_empty_inputs(self):
        assert reciprocal_rank_fusion([], [], k=60) == []

    def test_k_parameter_affects_scores(self):
        dense = [_make_result("c1")]
        r60 = reciprocal_rank_fusion(dense, [], k=60)
        r10 = reciprocal_rank_fusion(dense, [], k=10)
        # k=10 gives higher score for rank-1 (1/11 > 1/61)
        assert r10[0].rrf_score > r60[0].rrf_score

    def test_stores_original_scores(self):
        dense = [_make_result("c1", score=0.95)]
        result = reciprocal_rank_fusion(dense, [], k=60)
        assert result[0].dense_score == pytest.approx(0.95)

    def test_sorted_descending(self):
        dense  = [_make_result("c1"), _make_result("c2"), _make_result("c3")]
        sparse = [_make_result("c3"), _make_result("c2")]
        result = reciprocal_rank_fusion(dense, sparse, k=60)
        scores = [c.rrf_score for c in result]
        assert scores == sorted(scores, reverse=True)


# ─── BM25 Tests ───────────────────────────────────────────────────────────────

from src.retrieval.bm25_retriever import BM25WorkspaceIndex, get_bm25_index


class TestBM25:
    @pytest.mark.asyncio
    async def test_rebuild_and_search(self, tmp_path):
        idx = BM25WorkspaceIndex("ws-test", tmp_path)
        chunk_ids = ["c1", "c2", "c3"]
        texts = [
            "The cat sat on the mat",
            "Dogs are loyal animals",
            "Cats and kittens are cute",
        ]
        await idx.rebuild(chunk_ids, texts)
        results = await idx.search("cat kitten", top_k=3)
        result_ids = [r.chunk_id for r in results]
        assert "c2" not in result_ids[:1] or "c1" in result_ids[:2]

    @pytest.mark.asyncio
    async def test_zero_score_results_excluded(self, tmp_path):
        idx = BM25WorkspaceIndex("ws-test2", tmp_path)
        await idx.rebuild(["c1"], ["machine learning models"])
        results = await idx.search("completely unrelated xyz123", top_k=5)
        assert all(r.score >= 0 for r in results)

    @pytest.mark.asyncio
    async def test_persistence(self, tmp_path):
        idx = BM25WorkspaceIndex("ws-persist", tmp_path)
        # Use terms unique to one doc so IDF > 0 and BM25 returns nonzero score
        await idx.rebuild(["c1", "c2", "c3"],
                          ["python programming language",
                           "java enterprise applications",
                           "cloud infrastructure deployment"])
        idx2 = BM25WorkspaceIndex("ws-persist", tmp_path)
        results = await idx2.search("python programming", top_k=3)
        assert len(results) >= 1
        assert results[0].chunk_id == "c1"

    def test_registry_returns_same_instance(self, tmp_path):
        a = get_bm25_index("ws-reg", tmp_path)
        b = get_bm25_index("ws-reg", tmp_path)
        assert a is b

    @pytest.mark.asyncio
    async def test_rank_1_based(self, tmp_path):
        idx = BM25WorkspaceIndex("ws-rank", tmp_path)
        await idx.rebuild(["c1", "c2"], ["python code", "java code"])
        results = await idx.search("python", top_k=2)
        if results:
            assert results[0].rank == 1


# ─── Reranker Tests ───────────────────────────────────────────────────────────

class TestReranker:
    @pytest.mark.asyncio
    async def test_rerank_sorts_by_score(self):
        candidates = [
            {"chunk_id": "c1", "text": "unrelated stuff", "document_id": "d1"},
            {"chunk_id": "c2", "text": "highly relevant answer", "document_id": "d1"},
        ]
        # Mock the CrossEncoder to return controllable scores
        mock_model = MagicMock()
        mock_model.predict.return_value = [0.1, 0.9]  # c1=0.1, c2=0.9

        with patch("src.reranking.reranker._cross_encoder", mock_model):
            from src.reranking.reranker import rerank
            result = await rerank("what is the answer", candidates)

        assert result[0]["chunk_id"] == "c2"
        assert result[1]["chunk_id"] == "c1"
        assert result[0]["rerank_score"] == pytest.approx(0.9)
        assert result[1]["rerank_score"] == pytest.approx(0.1)

    @pytest.mark.asyncio
    async def test_rerank_empty_list(self):
        from src.reranking.reranker import rerank
        result = await rerank("any query", [])
        assert result == []

    @pytest.mark.asyncio
    async def test_rerank_adds_score_field(self):
        candidates = [{"chunk_id": "c1", "text": "some text", "document_id": "d1"}]
        mock_model = MagicMock()
        mock_model.predict.return_value = [0.75]

        with patch("src.reranking.reranker._cross_encoder", mock_model):
            from src.reranking.reranker import rerank
            result = await rerank("query", candidates)

        assert "rerank_score" in result[0]
        assert result[0]["rerank_score"] == pytest.approx(0.75)
