"""
HyDE — Hypothetical Document Embeddings.

Traditional RAG: embed(query) → search
HyDE:           embed(hypothetical_answer) → search

Why: a query like "What is the capital of France?" has a very different
embedding space from actual answer passages. A hypothetical answer
("Paris is the capital of France, located in...") lives in the same
embedding space as real document passages, so it retrieves better.

Trade-off: one extra LLM call before retrieval.
Best for: factual, precise questions where the answer form is predictable.
Not useful for: vague or open-ended questions where the hypothetical answer
                would be too generic to anchor retrieval.
"""

from __future__ import annotations

import numpy as np
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.schemas import RetrievalResult, UserContext
from src.embeddings.embedding_service import embed_query
from src.llm.llm_client import chat_complete
from src.vectorstore.vector_store_service import search_similar
from src.utils.logger import get_logger

logger = get_logger(__name__)

_HYDE_SYSTEM = """\
You are a document search assistant.
Write a short, factual passage (2-4 sentences) that would directly answer the user's question.
Write as if you are the document that contains the answer — use precise, information-dense language.
Do NOT include any citation markers or source references.
"""


async def _generate_hypothetical_passage(query: str) -> str:
    """Generate a hypothetical answer passage. Falls back to empty string on failure."""
    try:
        passage = await chat_complete(
            [
                {"role": "system", "content": _HYDE_SYSTEM},
                {"role": "user", "content": query},
            ],
            temperature=0.3,
            max_tokens=200,
        )
        return passage.strip()
    except Exception as exc:
        logger.warning("hyde_generation_failed", error=str(exc))
        return ""


async def hyde_retrieve(
    *,
    query: str,
    workspace_id: str,
    user_ctx: UserContext,
    db: AsyncSession,
    top_k: int = 5,
) -> list[RetrievalResult]:
    """
    HyDE retrieval:
    1. Generate hypothetical passage via LLM.
    2. Embed the hypothetical passage (not the original query).
    3. FAISS search with the hypothetical embedding.
    4. Fall back to standard query embedding if generation fails.
    """
    passage = await _generate_hypothetical_passage(query)

    if passage:
        logger.info("hyde_passage_generated", length=len(passage))
        search_text = passage
    else:
        logger.info("hyde_fallback_to_query")
        search_text = query

    query_embedding = await embed_query(search_text)

    return await search_similar(
        workspace_id=workspace_id,
        query_embedding=query_embedding,
        top_k=top_k,
        user_ctx=user_ctx,
        db=db,
    )
