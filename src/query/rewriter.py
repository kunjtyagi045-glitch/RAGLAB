"""
Query rewriter — improves a raw user query for retrieval.

Problem: users write conversational queries ("what does it do?") that are
poor for embedding-based search because they lack specific terms.
Rewriting converts them to explicit, self-contained queries.

The rewriter is called in DIRECT and MULTI_QUERY modes before retrieval.
In automatic mode it always runs (it's cheap and rarely hurts).
"""

from __future__ import annotations

from src.llm.llm_client import chat_complete
from src.utils.logger import get_logger

logger = get_logger(__name__)

_REWRITE_SYSTEM = """\
You are a search query optimizer for a document retrieval system.
Your task: rewrite the user's question into a precise, self-contained search query.

Rules:
- Remove conversational filler ("can you tell me", "I want to know", etc.)
- Expand pronouns/references ("it", "that feature") using conversation context if available
- Keep the meaning intact — do not change what is being asked
- Output ONLY the rewritten query, nothing else
"""


async def rewrite_query(
    query: str,
    conversation_history: list[dict] | None = None,
) -> str:
    """
    Returns a rewritten version of the query optimized for retrieval.
    Falls back to the original query on any LLM error.
    """
    history_text = ""
    if conversation_history:
        # Include last 2 turns for context resolution
        for turn in conversation_history[-4:]:
            role = turn.get("role", "")
            content = turn.get("content", "")[:200]
            history_text += f"{role}: {content}\n"

    user_content = f"Previous conversation:\n{history_text}\n" if history_text else ""
    user_content += f"Original query: {query}"

    try:
        rewritten = await chat_complete(
            [
                {"role": "system", "content": _REWRITE_SYSTEM},
                {"role": "user", "content": user_content},
            ],
            temperature=0.0,
            max_tokens=200,
        )
        rewritten = rewritten.strip()
        if not rewritten:
            return query
        logger.info("query_rewritten", original=query, rewritten=rewritten)
        return rewritten
    except Exception as exc:
        logger.warning("query_rewrite_failed", error=str(exc))
        return query
