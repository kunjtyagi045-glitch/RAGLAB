"""
Query executor — dispatches to the right retrieval strategy based on the QueryPlan.

This is the bridge between the planner (what to do) and the retrieval layer (how to do it).

Execution modes:
  DIRECT      → hybrid retrieve on the (possibly rewritten) query
  MULTI_QUERY → generate variations, retrieve for each, RRF-merge
  DECOMPOSED  → break into sub-questions, retrieve and answer each in dependency order
  MULTI_HOP   → iterative retrieval, each hop informed by the previous evidence

Also applies HyDE when the query type is SIMPLE and config allows it
(currently disabled by default — HyDE adds latency and needs a good LLM).
"""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession

from src.core.config import get_settings
from src.core.schemas import (
    QueryExecutionMode,
    QueryPlan,
    QueryType,
    RetrievalResult,
    SubQuestion,
    UserContext,
)
from src.query.decomposer import decomposed_retrieve
from src.query.multi_query import multi_query_retrieve
from src.retrieval.hybrid_retriever import retrieve
from src.utils.logger import get_logger

logger = get_logger(__name__)


async def execute_plan(
    plan: QueryPlan,
    *,
    workspace_id: str,
    db: AsyncSession,
    top_k: int | None = None,
    strategy: str | None = None,
) -> tuple[list[RetrievalResult], list[SubQuestion]]:
    """
    Execute the query plan and return (retrieval_results, answered_subquestions).

    subquestions is non-empty only for DECOMPOSED mode.
    """
    cfg = get_settings()
    top_k = top_k or cfg.reranking.top_k
    effective_query = plan.rewritten_query or plan.original_query
    user_ctx = plan.user_context

    mode = plan.execution_mode

    if mode == QueryExecutionMode.DECOMPOSED:
        results, subquestions = await decomposed_retrieve(
            query=effective_query,
            workspace_id=workspace_id,
            user_ctx=user_ctx,
            db=db,
            top_k=top_k,
            strategy=strategy,
        )
        return results, subquestions

    if mode == QueryExecutionMode.MULTI_QUERY:
        results = await multi_query_retrieve(
            query=effective_query,
            workspace_id=workspace_id,
            user_ctx=user_ctx,
            db=db,
            top_k=top_k,
            strategy=strategy,
        )
        return results, []

    if mode == QueryExecutionMode.MULTI_HOP:
        results = await _multi_hop_retrieve(
            query=effective_query,
            workspace_id=workspace_id,
            user_ctx=user_ctx,
            db=db,
            top_k=top_k,
            strategy=strategy,
        )
        return results, []

    # Default: DIRECT
    results = await retrieve(
        query=effective_query,
        workspace_id=workspace_id,
        user_ctx=user_ctx,
        db=db,
        top_k=top_k,
        strategy=strategy,
    )
    return results, []


async def _multi_hop_retrieve(
    *,
    query: str,
    workspace_id: str,
    user_ctx: UserContext,
    db: AsyncSession,
    top_k: int,
    strategy: str | None,
) -> list[RetrievalResult]:
    """
    Iterative multi-hop retrieval.

    Each hop:
      1. Retrieve with the current query.
      2. Ask LLM: "What information is still missing? Formulate a follow-up query."
      3. If follow-up exists and differs from previous, run another hop.
      4. Merge all hop results, deduplicated by chunk_id.
    """
    from src.llm.llm_client import chat_complete

    cfg = get_settings()
    max_hops = cfg.query.max_hops

    all_results: dict[str, RetrievalResult] = {}
    current_query = query
    seen_queries: set[str] = {query}

    for hop in range(max_hops):
        hop_results = await retrieve(
            query=current_query,
            workspace_id=workspace_id,
            user_ctx=user_ctx,
            db=db,
            top_k=top_k,
            strategy=strategy,
        )

        for r in hop_results:
            cid = str(r.chunk_id)
            if cid not in all_results:
                all_results[cid] = r

        if not hop_results:
            break

        # Ask LLM if more evidence is needed
        evidence_text = "\n\n".join(r.text[:200] for r in hop_results[:3])
        try:
            follow_up_response = await chat_complete(
                [
                    {"role": "system",
                     "content": (
                         "You are helping retrieve information step by step. "
                         "Given the original question and the evidence found so far, "
                         "determine if more information is needed. "
                         "If yes, output ONLY a follow-up search query (one sentence). "
                         "If the evidence is sufficient to answer, output: DONE"
                     )},
                    {"role": "user",
                     "content": (
                         f"Original question: {query}\n\n"
                         f"Evidence found (hop {hop + 1}):\n{evidence_text}\n\n"
                         "Follow-up query or DONE:"
                     )},
                ],
                temperature=0.0,
                max_tokens=100,
            )
            follow_up = follow_up_response.strip()
        except Exception:
            break

        if follow_up.upper() == "DONE" or follow_up in seen_queries:
            break

        seen_queries.add(follow_up)
        current_query = follow_up
        logger.info("multi_hop", hop=hop + 1, follow_up=follow_up)

    final = list(all_results.values())[:top_k * 2]
    logger.info("multi_hop_complete", hops=hop + 1, total_chunks=len(final))
    return final
