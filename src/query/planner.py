"""
Query planner — classifies the query and decides the execution strategy.

In "automatic" mode (the default), the planner uses a lightweight LLM call
to classify the query type and select the best execution mode.

Classification:
  SIMPLE        → direct retrieval (most queries)
  COMPOUND      → decomposed (multiple distinct questions in one)
  COMPARISON    → multi_query (compare X and Y → query for X, query for Y)
  MULTI_HOP     → multi_hop (answer depends on chaining evidence)
  SUMMARIZATION → direct (summarize = retrieve broad context, let LLM summarize)

The planner never calls retrieval itself — it only decides HOW retrieval should run.
"""

from __future__ import annotations

import json

from src.core.config import get_settings
from src.core.schemas import (
    QueryExecutionMode,
    QueryPlan,
    QueryType,
    UserContext,
)
from src.llm.llm_client import chat_complete
from src.utils.logger import get_logger

logger = get_logger(__name__)

_CLASSIFY_SYSTEM = """\
You are a query classifier for a document retrieval system.
Classify the query and decide the best retrieval strategy.

Output ONLY valid JSON (no markdown):
{
  "query_type": "<simple|compound|comparison|multi_hop|summarization|multi_document>",
  "execution_mode": "<direct|multi_query|decomposed|multi_hop>",
  "rewritten_query": "<improved version of the query for retrieval>"
}

Guidelines:
- simple: one clear question → direct
- compound: "What is X AND how does Y work?" → decomposed
- comparison: "Compare X and Y" or "differences between X and Y" → multi_query
- multi_hop: requires chaining evidence ("Who wrote the book that inspired X?") → multi_hop
- summarization: "Summarize X" or "Explain all aspects of X" → direct
"""


async def plan_query(
    query: str,
    user_ctx: UserContext,
    conversation_history: list[dict] | None = None,
) -> QueryPlan:
    """
    Classify the query and return a QueryPlan.
    Falls back to direct execution on any error.
    """
    cfg = get_settings()
    query_cfg = cfg.query

    # If not automatic, use the configured mode directly
    if query_cfg.execution_mode != "automatic":
        return QueryPlan(
            original_query=query,
            query_type=QueryType.SIMPLE,
            execution_mode=QueryExecutionMode(query_cfg.execution_mode),
            user_context=user_ctx,
        )

    # Build context snippet from last 2 turns
    history_snippet = ""
    if conversation_history:
        for turn in conversation_history[-4:]:
            role = turn.get("role", "")
            content = turn.get("content", "")[:150]
            history_snippet += f"{role}: {content}\n"

    user_message = f"Query: {query}"
    if history_snippet:
        user_message = f"Recent conversation:\n{history_snippet}\n{user_message}"

    try:
        response = await chat_complete(
            [
                {"role": "system", "content": _CLASSIFY_SYSTEM},
                {"role": "user", "content": user_message},
            ],
            temperature=0.0,
            max_tokens=200,
        )
        data = json.loads(response.strip())

        query_type = QueryType(data.get("query_type", "simple"))
        execution_mode = QueryExecutionMode(data.get("execution_mode", "direct"))
        rewritten = data.get("rewritten_query", query).strip() or query

        # Respect feature flags
        if execution_mode == QueryExecutionMode.DECOMPOSED and not query_cfg.decomposition_enabled:
            execution_mode = QueryExecutionMode.DIRECT
        if execution_mode == QueryExecutionMode.MULTI_QUERY and not query_cfg.multi_query_enabled:
            execution_mode = QueryExecutionMode.DIRECT
        if execution_mode == QueryExecutionMode.MULTI_HOP and not query_cfg.multi_hop_enabled:
            execution_mode = QueryExecutionMode.DIRECT

        plan = QueryPlan(
            original_query=query,
            rewritten_query=rewritten,
            query_type=query_type,
            execution_mode=execution_mode,
            user_context=user_ctx,
        )
        logger.info(
            "query_plan_created",
            query_type=query_type.value,
            execution_mode=execution_mode.value,
        )
        return plan

    except Exception as exc:
        logger.warning("query_planning_failed", error=str(exc))
        return QueryPlan(
            original_query=query,
            rewritten_query=query,
            query_type=QueryType.SIMPLE,
            execution_mode=QueryExecutionMode.DIRECT,
            user_context=user_ctx,
        )
