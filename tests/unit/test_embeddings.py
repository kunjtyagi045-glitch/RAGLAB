"""
Unit tests for Phase 4 — embedding service.
The actual SentenceTransformer model is mocked so tests run without
downloading weights (~80 MB) in CI.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest


def _make_mock_model(dim: int = 384):
    """Return a mock SentenceTransformer that returns random float32 arrays."""
    mock = MagicMock()
    mock.encode.side_effect = lambda texts, **kwargs: np.random.rand(len(texts), dim).astype(np.float32)
    return mock


class TestEmbeddingService:
    @pytest.mark.asyncio
    async def test_embed_texts_returns_correct_shape(self):
        from src.embeddings import embedding_service

        mock_model = _make_mock_model(dim=384)
        with (
            patch.object(embedding_service, "_model", mock_model),
            patch.object(embedding_service, "_load_model", return_value=mock_model),
        ):
            result = await embedding_service.embed_texts(["text a", "text b", "text c"])
        assert result.shape == (3, 384)
        assert result.dtype == np.float32

    @pytest.mark.asyncio
    async def test_embed_query_returns_1d(self):
        from src.embeddings import embedding_service

        mock_model = _make_mock_model(dim=384)
        with (
            patch.object(embedding_service, "_model", mock_model),
            patch.object(embedding_service, "_load_model", return_value=mock_model),
        ):
            result = await embedding_service.embed_query("what is the capital of France?")
        assert result.shape == (384,)

    @pytest.mark.asyncio
    async def test_embed_empty_list_raises(self):
        from src.core.exceptions import EmbeddingError
        from src.embeddings import embedding_service

        with pytest.raises(EmbeddingError, match="empty"):
            await embedding_service.embed_texts([])

    @pytest.mark.asyncio
    async def test_dimension_mismatch_raises(self):
        from src.core.exceptions import EmbeddingDimensionMismatchError
        from src.embeddings import embedding_service

        # Model returns dim=512 but config expects 384
        mock_model = _make_mock_model(dim=512)
        with (
            patch.object(embedding_service, "_model", mock_model),
            patch.object(embedding_service, "_load_model", return_value=mock_model),
        ):
            with pytest.raises(EmbeddingDimensionMismatchError):
                await embedding_service.embed_texts(["hello"])

    def test_get_embedding_dimension_from_config(self):
        from src.embeddings.embedding_service import get_embedding_dimension
        dim = get_embedding_dimension()
        assert dim == 384


# ── LangChain adapter ─────────────────────────────────────────────────────────

class TestLangChainAdapter:
    @pytest.mark.asyncio
    async def test_aembed_documents_returns_list_of_lists(self):
        from src.embeddings import embedding_service
        from src.embeddings.langchain_adapter import RAGLabEmbeddings

        mock_model = _make_mock_model(dim=384)
        with (
            patch.object(embedding_service, "_model", mock_model),
            patch.object(embedding_service, "_load_model", return_value=mock_model),
        ):
            adapter = RAGLabEmbeddings()
            result = await adapter.aembed_documents(["doc1", "doc2"])
        assert len(result) == 2
        assert len(result[0]) == 384
        assert isinstance(result[0][0], float)

    @pytest.mark.asyncio
    async def test_aembed_query_returns_list(self):
        from src.embeddings import embedding_service
        from src.embeddings.langchain_adapter import RAGLabEmbeddings

        mock_model = _make_mock_model(dim=384)
        with (
            patch.object(embedding_service, "_model", mock_model),
            patch.object(embedding_service, "_load_model", return_value=mock_model),
        ):
            adapter = RAGLabEmbeddings()
            result = await adapter.aembed_query("test query")
        assert len(result) == 384


# ── Indexing pipeline ─────────────────────────────────────────────────────────

class TestIndexingPipeline:
    @pytest.mark.asyncio
    async def test_pipeline_runs_end_to_end(self):
        from src.embeddings import embedding_service
        from src.ingestion.indexing_pipeline import run_indexing_pipeline

        mock_doc = MagicMock()
        mock_doc.id = "doc-1"
        mock_doc.raw_text = "This is a test document. It has multiple sentences. Each sentence is meaningful."
        mock_doc.current_version = 1
        mock_doc.source_type = "text"

        mock_chunks = [MagicMock(id=f"chunk-{i}") for i in range(3)]

        mock_doc_repo = MagicMock()
        mock_doc_repo.get_by_id = MagicMock(return_value=mock_doc)
        mock_doc_repo.update_job_status = MagicMock(return_value=None)

        mock_chunk_repo = MagicMock()
        mock_chunk_repo.bulk_create = MagicMock(return_value=mock_chunks)

        mock_model = _make_mock_model(dim=384)

        from unittest.mock import AsyncMock
        mock_doc_repo.get_by_id = AsyncMock(return_value=mock_doc)
        mock_doc_repo.update_job_status = AsyncMock(return_value=None)
        mock_chunk_repo.bulk_create = AsyncMock(return_value=mock_chunks)

        mock_db = AsyncMock()
        mock_db.execute = AsyncMock()

        mock_chunk_repo.get_all_indexed_texts = AsyncMock(return_value=[])

        mock_bm25_idx = MagicMock()
        mock_bm25_idx.rebuild = AsyncMock()

        with (
            patch("src.ingestion.indexing_pipeline.DocumentRepository", return_value=mock_doc_repo),
            patch("src.ingestion.indexing_pipeline.ChunkRepository", return_value=mock_chunk_repo),
            patch("src.ingestion.indexing_pipeline.add_chunks_to_index", new_callable=AsyncMock),
            patch("src.ingestion.indexing_pipeline.get_bm25_index", return_value=mock_bm25_idx),
            patch.object(embedding_service, "_model", mock_model),
            patch.object(embedding_service, "_load_model", return_value=mock_model),
        ):
            result = await run_indexing_pipeline(
                document_id="doc-1",
                workspace_id="ws-1",
                job_id="job-1",
                db=mock_db,
            )
        assert result == 3

    @pytest.mark.asyncio
    async def test_pipeline_marks_job_failed_on_error(self):
        from src.ingestion.indexing_pipeline import run_indexing_pipeline
        from unittest.mock import AsyncMock

        mock_doc_repo = MagicMock()
        mock_doc_repo.get_by_id = AsyncMock(return_value=None)  # doc not found
        mock_doc_repo.update_job_status = AsyncMock()

        mock_chunk_repo = MagicMock()

        with (
            patch("src.ingestion.indexing_pipeline.DocumentRepository", return_value=mock_doc_repo),
            patch("src.ingestion.indexing_pipeline.ChunkRepository", return_value=mock_chunk_repo),
        ):
            mock_db = AsyncMock()
            mock_db.execute = AsyncMock()

            from src.core.exceptions import DocumentProcessingError
            with pytest.raises(DocumentProcessingError):
                await run_indexing_pipeline(
                    document_id="missing-doc",
                    workspace_id="ws-1",
                    job_id="job-1",
                    db=mock_db,
                )

        calls = mock_doc_repo.update_job_status.call_args_list
        assert calls[0] == (("job-1",), {"status": "processing"})
        assert calls[1].kwargs["status"] == "failed"
