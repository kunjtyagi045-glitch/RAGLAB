"""
Multi-query expansion.

Generates N reformulations of the original query, retrieves for each,
then merges all result lists via RRF.

Why: different phrasings activate different documents in both dense
(different embedding neighborhoods) and sparse (different BM25 term matches)
search. Merging via RRF reliably improves recall at the cost of N×retrieval
latency — mitigated by running queries concurrently.
"""

from __future__ import annotations

import asyncio
import json

from sqlalchemy.ext.asyncio import AsyncSession

from src.core.config import get_settings
from src.core.schemas import RetrievalResult, UserContext
from src.llm.llm_client import chat_complete
from src.retrieval.hybrid_retriever import retrieve
from src.retrieval.rrf import reciprocal_rank_fusion
from src.utils.logger import get_logger

logger = get_logger(__name__)

_MULTI_QUERY_SYSTEM = """\
You are a search query expansion assistant.
Generate {n} different reformulations of the user's query.
Each reformulation should approach the question from a different angle or use different terminology.
Output ONLY a JSON array of strings, e.g.: ["query 1", "query 2", "query 3"]
No explanation, no markdown, just the JSON array.
"""


async def _generate_query_variations(query: str, n: int) -> list[str]:
    """Ask LLM to generate n variations. Falls back to [query] on failure."""
    try:
        response = await chat_complete(
            [
                {"role": "system",
                 "content": _MULTI_QUERY_SYSTEM.format(n=n)},
                {"role": "user", "content": query},
            ],
            temperature=0.7,
            max_tokens=300,
        )
        variations = json.loads(response.strip())
        if isinstance(variations, list) and all(isinstance(v, str) for v in variations):
            return [query] + [v for v in variations if v.strip()][:n]
    except Exception as exc:
        logger.warning("multi_query_expansion_failed", error=str(exc))
    return [query]


async def multi_query_retrieve(
    *,
    query: str,
    workspace_id: str,
    user_ctx: UserContext,
    db: AsyncSession,
    top_k: int | None = None,
    strategy: str | None = None,
) -> list[RetrievalResult]:
    """
    1. Generate N query variations via LLM.
    2. Retrieve for each variation concurrently.
    3. Merge all result sets via RRF.
    4. Return top-K merged results.
    """
    cfg = get_settings()
    n = cfg.query.max_query_variations
    top_k = top_k or cfg.reranking.top_k

    variations = await _generate_query_variations(query, n)
    logger.info("multi_query_variations", count=len(variations), queries=variations)

    # Retrieve for all variations concurrently
    tasks = [
        retrieve(
            query=v,
            workspace_id=workspace_id,
            user_ctx=user_ctx,
            db=db,
            strategy=strategy,
            top_k=top_k * 2,  # broader initial retrieval per variation
        )
        for v in variations
    ]
    all_result_lists: list[list[RetrievalResult]] = await asyncio.gather(*tasks)

    # Flatten each result list into RRF-compatible dicts
    # Use the index of the variation as the "source" label
    all_dense: list[dict] = []
    all_sparse: list[dict] = []

    for variation_rank, results in enumerate(all_result_lists):
        for rank, r in enumerate(results):
            cid = str(r.chunk_id)
            entry = {
                "chunk_id": cid,
                "document_id": str(r.document_id),
                "score": r.rrf_score or r.dense_score or 0.0,
                "text": r.text,
                "metadata": r.metadata,
            }
            if variation_rank == 0:
                all_dense.append(entry)
            else:
                all_sparse.append(entry)

    merged = reciprocal_rank_fusion(all_dense, all_sparse, k=60)

    # Build back into RetrievalResult — use original objects where possible
    chunk_to_result: dict[str, RetrievalResult] = {}
    for results in all_result_lists:
        for r in results:
            chunk_to_result[str(r.chunk_id)] = r

    final: list[RetrievalResult] = []
    for candidate in merged[:top_k]:
        orig = chunk_to_result.get(candidate.chunk_id)
        if orig:
            # Overwrite rrf_score with the new merged score
            final.append(orig.model_copy(update={"rrf_score": candidate.rrf_score}))

    logger.info("multi_query_merged", results=len(final))
    return final
