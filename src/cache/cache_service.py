"""
Unified cache facade.

Wraps all 5 cache layers behind a single interface so callers
don't need to import individual cache modules.

Layer order on a query:
  1. Exact cache  → cache hit: return immediately (no embedding needed)
  2. Semantic cache → near-duplicate query: return immediately
  3. Embedding cache → skip embed_query call if vector is cached
  4. Retrieval cache → skip BM25+FAISS+rerank if results are cached
  5. Sub-query cache → skip per sub-question LLM+retrieval calls

Invalidation helpers let the ingestion pipeline bust stale entries
when new documents are indexed into a workspace.
"""

from __future__ import annotations

import numpy as np

from src.cache.exact_cache import get_exact, invalidate_workspace as _inv_exact, set_exact
from src.cache.embedding_cache import (
    get_embedding,
    get_embeddings_batch,
    set_embedding,
    set_embeddings_batch,
)
from src.cache.retrieval_cache import (
    get_retrieval,
    invalidate_workspace as _inv_retrieval,
    set_retrieval,
)
from src.cache.semantic_cache import (
    get_semantic,
    invalidate_workspace as _inv_semantic,
    set_semantic,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

__all__ = [
    "CacheService",
    "cache_service",
]


class CacheService:
    # --- Layer 1: Exact ---

    async def get_exact_answer(self, workspace_id: str, query: str) -> dict | None:
        return await get_exact(workspace_id, query)

    async def set_exact_answer(
        self, workspace_id: str, query: str, answer: str, citations: list
    ) -> None:
        await set_exact(workspace_id, query, answer, citations)

    # --- Layer 2: Semantic ---

    async def get_semantic_answer(
        self, workspace_id: str, query_embedding: np.ndarray
    ) -> dict | None:
        return await get_semantic(workspace_id, query_embedding)

    async def set_semantic_answer(
        self,
        workspace_id: str,
        query_embedding: np.ndarray,
        answer: str,
        citations: list,
    ) -> None:
        await set_semantic(workspace_id, query_embedding, answer, citations)

    # --- Layer 3: Embedding ---

    async def get_embedding(self, text: str, dim: int) -> np.ndarray | None:
        return await get_embedding(text, dim)

    async def set_embedding(self, text: str, embedding: np.ndarray) -> None:
        await set_embedding(text, embedding)

    async def get_embeddings_batch(
        self, texts: list[str], dim: int
    ) -> dict[str, np.ndarray]:
        return await get_embeddings_batch(texts, dim)

    async def set_embeddings_batch(
        self, texts: list[str], embeddings: np.ndarray
    ) -> None:
        await set_embeddings_batch(texts, embeddings)

    # --- Layer 4: Retrieval ---

    async def get_retrieval_results(
        self, workspace_id: str, query: str, strategy: str
    ) -> list[dict] | None:
        return await get_retrieval(workspace_id, query, strategy)

    async def set_retrieval_results(
        self, workspace_id: str, query: str, strategy: str, results: list
    ) -> None:
        await set_retrieval(workspace_id, query, strategy, results)

    # --- Invalidation ---

    async def invalidate_workspace(self, workspace_id: str) -> None:
        """Bust all cache entries scoped to a workspace (call after indexing)."""
        n_exact = await _inv_exact(workspace_id)
        n_sem = await _inv_semantic(workspace_id)
        n_ret = await _inv_retrieval(workspace_id)
        logger.info(
            "cache_invalidated",
            workspace_id=workspace_id,
            exact=n_exact,
            semantic=n_sem,
            retrieval=n_ret,
        )


cache_service = CacheService()
