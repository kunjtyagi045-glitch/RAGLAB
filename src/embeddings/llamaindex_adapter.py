"""
LlamaIndex BaseEmbedding adapter.

Wraps our EmbeddingService so LlamaIndex components (node parsers,
retrievers, query engines) can use our model.

Requires: llama-index-core (added in Phase 5+).
If the package is not installed, importing this module raises ImportError
at the call site — not at import time.
"""

from __future__ import annotations

import asyncio
from typing import Any

from src.embeddings.embedding_service import embed_query, embed_texts


def get_llamaindex_embedding() -> Any:
    """
    Return a LlamaIndex BaseEmbedding-compatible object backed by our model.
    Raises ImportError if llama-index-core is not installed.
    """
    try:
        from llama_index.core.embeddings import BaseEmbedding
    except ImportError as exc:
        raise ImportError(
            "llama-index-core is required for the LlamaIndex adapter. "
            "Add it to requirements.txt."
        ) from exc

    class _RAGLabLlamaEmbedding(BaseEmbedding):
        def _get_query_embedding(self, query: str) -> list[float]:
            arr = asyncio.get_event_loop().run_until_complete(embed_query(query))
            return arr.tolist()

        def _get_text_embedding(self, text: str) -> list[float]:
            return self._get_query_embedding(text)

        async def _aget_query_embedding(self, query: str) -> list[float]:
            arr = await embed_query(query)
            return arr.tolist()

        async def _aget_text_embedding(self, text: str) -> list[float]:
            return await self._aget_query_embedding(text)

    return _RAGLabLlamaEmbedding()
