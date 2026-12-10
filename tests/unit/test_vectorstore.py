"""
Unit tests for Phase 5 — FAISS store, ChromaDB store, vector store service.
FAISS and ChromaDB are mocked so tests run without real indices.
"""

from __future__ import annotations

import numpy as np
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
import uuid


def _rand_vecs(n: int, dim: int = 384) -> np.ndarray:
    vecs = np.random.rand(n, dim).astype(np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / norms


# ── FAISS store ───────────────────────────────────────────────────────────────

class TestFAISSWorkspaceIndex:
    """Uses real faiss in memory (no disk I/O)."""

    def _make_index(self, tmp_path, dim=4):
        from src.vectorstore.faiss_store import FAISSWorkspaceIndex
        return FAISSWorkspaceIndex("ws-test", dim, tmp_path)

    @pytest.mark.asyncio
    async def test_add_and_search(self, tmp_path):
        idx = self._make_index(tmp_path)
        vecs = _rand_vecs(5, dim=4)
        ids = [str(uuid.uuid4()) for _ in range(5)]

        positions = await idx.add(ids, vecs)
        assert len(positions) == 5
        assert positions == [0, 1, 2, 3, 4]

        query = vecs[0]
        results = await idx.search(query, top_k=3)
        assert len(results) == 3
        # First result should be the query itself (highest score)
        assert results[0].chunk_id == ids[0]
        assert results[0].score > 0.99

    @pytest.mark.asyncio
    async def test_search_empty_index_returns_empty(self, tmp_path):
        idx = self._make_index(tmp_path)
        results = await idx.search(_rand_vecs(1, dim=4)[0], top_k=5)
        assert results == []

    @pytest.mark.asyncio
    async def test_add_persists_to_disk(self, tmp_path):
        idx = self._make_index(tmp_path)
        vecs = _rand_vecs(3, dim=4)
        ids = [str(uuid.uuid4()) for _ in range(3)]
        await idx.add(ids, vecs)

        assert (tmp_path / "ws-test.index").exists()
        assert (tmp_path / "ws-test_mapping.json").exists()

    @pytest.mark.asyncio
    async def test_index_loads_from_disk(self, tmp_path):
        from src.vectorstore.faiss_store import FAISSWorkspaceIndex
        vecs = _rand_vecs(3, dim=4)
        ids = [str(uuid.uuid4()) for _ in range(3)]

        # Write via first instance
        idx1 = FAISSWorkspaceIndex("ws-disk", 4, tmp_path)
        await idx1.add(ids, vecs)

        # Load via second instance
        idx2 = FAISSWorkspaceIndex("ws-disk", 4, tmp_path)
        results = await idx2.search(vecs[0], top_k=1)
        assert results[0].chunk_id == ids[0]

    @pytest.mark.asyncio
    async def test_total_vectors_increases_on_add(self, tmp_path):
        idx = self._make_index(tmp_path)
        assert idx.total_vectors == 0
        await idx.add(["c1", "c2"], _rand_vecs(2, dim=4))
        assert idx.total_vectors == 2

    @pytest.mark.asyncio
    async def test_rebuild_replaces_index(self, tmp_path):
        idx = self._make_index(tmp_path)
        await idx.add(["old1", "old2"], _rand_vecs(2, dim=4))

        new_vecs = _rand_vecs(1, dim=4)
        await idx.rebuild(["new1"], new_vecs)
        assert idx.total_vectors == 1


# ── ACL enforcement in search ─────────────────────────────────────────────────

class TestVectorStoreServiceACL:
    @pytest.mark.asyncio
    async def test_allowed_docs_filter_works(self, tmp_path):
        from src.vectorstore.vector_store_service import search_similar
        from src.core.schemas import UserContext

        dim = 4
        vecs = _rand_vecs(4, dim=dim)
        ws_id = str(uuid.uuid4())
        doc_a = str(uuid.uuid4())
        doc_b = str(uuid.uuid4())
        chunk_ids = [str(uuid.uuid4()) for _ in range(4)]
        # chunks 0,1 → doc_a; chunks 2,3 → doc_b

        # Mock FAISS returning all 4 results
        mock_faiss_results = [
            MagicMock(chunk_id=chunk_ids[0], score=0.95, position=0),
            MagicMock(chunk_id=chunk_ids[1], score=0.90, position=1),
            MagicMock(chunk_id=chunk_ids[2], score=0.85, position=2),
            MagicMock(chunk_id=chunk_ids[3], score=0.80, position=3),
        ]

        mock_index = MagicMock()
        mock_index.total_vectors = 4
        mock_index.search = AsyncMock(return_value=mock_faiss_results)

        # Mapping: chunk → document
        mock_mapping = [
            MagicMock(chunk_id=chunk_ids[0], document_id=doc_a),
            MagicMock(chunk_id=chunk_ids[1], document_id=doc_a),
            MagicMock(chunk_id=chunk_ids[2], document_id=doc_b),
            MagicMock(chunk_id=chunk_ids[3], document_id=doc_b),
        ]
        mock_vec_repo = MagicMock()
        mock_vec_repo.get_by_chunk_ids = AsyncMock(return_value=mock_mapping)

        mock_chunks = [
            MagicMock(id=chunk_ids[0], text="chunk 0 text", chunk_index=0,
                      page_number=1, char_start=0, char_end=100),
            MagicMock(id=chunk_ids[1], text="chunk 1 text", chunk_index=1,
                      page_number=1, char_start=100, char_end=200),
        ]
        mock_chunk_repo = MagicMock()
        mock_chunk_repo.get_by_ids = AsyncMock(return_value=mock_chunks)

        # UserContext: only allow doc_a
        user_ctx = UserContext(
            user_id=uuid.uuid4(),
            workspace_id=uuid.uuid4(),
            roles=["employee"],
            permissions={"documents:read"},
            allowed_document_ids={uuid.UUID(doc_a)},
            permission_version=1,
        )

        with (
            patch("src.vectorstore.vector_store_service.get_faiss_index", return_value=mock_index),
            patch("src.vectorstore.vector_store_service.VectorRepository", return_value=mock_vec_repo),
            patch("src.vectorstore.vector_store_service.ChunkRepository", return_value=mock_chunk_repo),
        ):
            results = await search_similar(
                workspace_id=ws_id,
                query_embedding=vecs[0],
                top_k=10,
                user_ctx=user_ctx,
                db=AsyncMock(),
            )

        # Only doc_a chunks should be returned
        assert len(results) == 2
        for r in results:
            assert str(r.document_id) == doc_a

    @pytest.mark.asyncio
    async def test_no_acl_returns_all(self, tmp_path):
        from src.vectorstore.vector_store_service import search_similar

        dim = 4
        vecs = _rand_vecs(2, dim=dim)
        ws_id = str(uuid.uuid4())
        doc_id = str(uuid.uuid4())
        chunk_ids = [str(uuid.uuid4()) for _ in range(2)]

        mock_faiss_results = [
            MagicMock(chunk_id=chunk_ids[0], score=0.95, position=0),
            MagicMock(chunk_id=chunk_ids[1], score=0.90, position=1),
        ]
        mock_index = MagicMock()
        mock_index.total_vectors = 2
        mock_index.search = AsyncMock(return_value=mock_faiss_results)

        mock_mapping = [
            MagicMock(chunk_id=chunk_ids[0], document_id=doc_id),
            MagicMock(chunk_id=chunk_ids[1], document_id=doc_id),
        ]
        mock_vec_repo = MagicMock()
        mock_vec_repo.get_by_chunk_ids = AsyncMock(return_value=mock_mapping)

        mock_chunks = [
            MagicMock(id=chunk_ids[0], text="text0", chunk_index=0,
                      page_number=None, char_start=0, char_end=50),
            MagicMock(id=chunk_ids[1], text="text1", chunk_index=1,
                      page_number=None, char_start=50, char_end=100),
        ]
        mock_chunk_repo = MagicMock()
        mock_chunk_repo.get_by_ids = AsyncMock(return_value=mock_chunks)

        with (
            patch("src.vectorstore.vector_store_service.get_faiss_index", return_value=mock_index),
            patch("src.vectorstore.vector_store_service.VectorRepository", return_value=mock_vec_repo),
            patch("src.vectorstore.vector_store_service.ChunkRepository", return_value=mock_chunk_repo),
        ):
            results = await search_similar(
                workspace_id=ws_id,
                query_embedding=vecs[0],
                top_k=10,
                user_ctx=None,  # no ACL
                db=AsyncMock(),
            )

        assert len(results) == 2

    @pytest.mark.asyncio
    async def test_empty_faiss_returns_empty(self):
        from src.vectorstore.vector_store_service import search_similar

        mock_index = MagicMock()
        mock_index.total_vectors = 0

        with patch("src.vectorstore.vector_store_service.get_faiss_index", return_value=mock_index):
            results = await search_similar(
                workspace_id="ws-empty",
                query_embedding=_rand_vecs(1, dim=4)[0],
                top_k=5,
                user_ctx=None,
                db=AsyncMock(),
            )
        assert results == []
