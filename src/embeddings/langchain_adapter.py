"""
LangChain Embeddings adapter.

Wraps our EmbeddingService so LangChain components (loaders, retrievers,
vector stores) can use our model without knowing the implementation.

Usage:
    from src.embeddings.langchain_adapter import RAGLabEmbeddings
    embeddings = RAGLabEmbeddings()
    vectors = embeddings.embed_documents(["text 1", "text 2"])
    query_vec = embeddings.embed_query("what is X?")
"""

from __future__ import annotations

import asyncio
from typing import Any

from src.embeddings.embedding_service import embed_query, embed_texts


class RAGLabEmbeddings:
    """
    Implements the LangChain Embeddings interface without inheriting from it,
    so langchain-core is not a required import at startup.
    """

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(asyncio.run, embed_texts(texts))
                arr = future.result()
        else:
            arr = loop.run_until_complete(embed_texts(texts))
        return arr.tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        arr = await embed_texts(texts)
        return arr.tolist()

    async def aembed_query(self, text: str) -> list[float]:
        arr = await embed_query(text)
        return arr.tolist()
