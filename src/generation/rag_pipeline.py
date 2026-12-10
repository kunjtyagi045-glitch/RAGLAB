"""
RAG generation pipeline.

This is the main entry point: takes a query + UserContext, runs retrieval,
builds the prompt, calls the LLM, and returns a structured answer with citations.

Two modes:
  - generate()        → returns full RAGAnswer (waits for LLM to finish)
  - generate_stream() → async-yields str chunks for SSE, then yields a final
                        sentinel JSON line {"done": true, "citations": [...]}

LCEL-style chain (conceptual):
  query → retrieve → build_prompt → llm → build_citations → RAGAnswer
"""

from __future__ import annotations

import json
from typing import AsyncIterator

from sqlalchemy.ext.asyncio import AsyncSession

from src.cache.cache_service import cache_service
from src.core.config import get_settings
from src.core.schemas import Citation, RetrievalResult, UserContext
from src.citations.citation_builder import build_citations
from src.embeddings.embedding_service import embed_query
from src.llm.llm_client import chat_complete, chat_stream
from src.prompts.prompts import build_rag_messages
from src.retrieval.hybrid_retriever import retrieve
from src.utils.logger import get_logger

logger = get_logger(__name__)


class RAGAnswer:
    """The result of a full (non-streaming) RAG query."""

    def __init__(
        self,
        query: str,
        answer: str,
        citations: list[Citation],
        retrieval_results: list[RetrievalResult],
    ) -> None:
        self.query = query
        self.answer = answer
        self.citations = citations
        self.retrieval_results = retrieval_results

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "answer": self.answer,
            "citations": [
                {
                    "source_id": c.source_id,
                    "chunk_id": str(c.chunk_id),
                    "document_id": str(c.document_id),
                    "document_version": c.document_version,
                    "filename": c.filename,
                    "page_number": c.page_number,
                    "excerpt": c.excerpt,
                    "retrieval_score": c.retrieval_score,
                    "rerank_score": c.rerank_score,
                }
                for c in self.citations
            ],
        }


async def generate(
    *,
    query: str,
    workspace_id: str,
    user_ctx: UserContext,
    db: AsyncSession,
    strategy: str | None = None,
    top_k: int | None = None,
    conversation_history: list[dict] | None = None,
    filenames: dict[str, str] | None = None,
    use_planner: bool = False,
) -> RAGAnswer:
    """
    Full (non-streaming) RAG generation.

    1. Retrieve relevant chunks via hybrid retrieval.
    2. Build prompt with retrieved sources.
    3. Call LLM and collect full response.
    4. Build citations from referenced sources.
    5. Return RAGAnswer.
    """
    cfg = get_settings()
    top_k = top_k or cfg.reranking.top_k

    # Layer 1: exact cache
    exact_hit = await cache_service.get_exact_answer(workspace_id, query)
    if exact_hit:
        return RAGAnswer(
            query=query,
            answer=exact_hit["answer"],
            citations=[],
            retrieval_results=[],
        )

    # Layer 2: semantic cache (embed first, reuse vector later)
    query_embedding = await embed_query(query)
    semantic_hit = await cache_service.get_semantic_answer(workspace_id, query_embedding)
    if semantic_hit:
        return RAGAnswer(
            query=query,
            answer=semantic_hit["answer"],
            citations=[],
            retrieval_results=[],
        )

    # 1. Retrieve (with optional query planning)
    if use_planner:
        from src.query.planner import plan_query
        from src.query.executor import execute_plan
        plan = await plan_query(query, user_ctx, conversation_history)
        results, _ = await execute_plan(
            plan,
            workspace_id=workspace_id,
            db=db,
            top_k=top_k,
            strategy=strategy,
        )
    else:
        results = await retrieve(
            query=query,
            workspace_id=workspace_id,
            user_ctx=user_ctx,
            db=db,
            strategy=strategy,
            top_k=top_k,
        )

    if not results:
        logger.info("no_retrieval_results", query=query, workspace_id=workspace_id)
        return RAGAnswer(
            query=query,
            answer="I could not find sufficient information in the provided documents to answer this question.",
            citations=[],
            retrieval_results=[],
        )

    # 2. Build sources + prompt
    sources, _ = build_citations(results, "", filenames=filenames)
    messages = build_rag_messages(query, sources, conversation_history, roles=list(user_ctx.roles))

    # 3. LLM call
    answer_text = await chat_complete(messages)

    # 4. Citations (only referenced ones)
    _, citations = build_citations(results, answer_text, filenames=filenames)

    logger.info(
        "rag_generation_complete",
        query=query,
        workspace_id=workspace_id,
        retrieved=len(results),
        cited=len(citations),
    )

    # Populate exact + semantic caches for future queries
    citations_dicts = [c.model_dump(mode="json") for c in citations]
    await cache_service.set_exact_answer(workspace_id, query, answer_text, citations_dicts)
    await cache_service.set_semantic_answer(workspace_id, query_embedding, answer_text, citations_dicts)

    return RAGAnswer(
        query=query,
        answer=answer_text,
        citations=citations,
        retrieval_results=results,
    )


async def generate_stream(
    *,
    query: str,
    workspace_id: str,
    user_ctx: UserContext,
    db: AsyncSession,
    strategy: str | None = None,
    top_k: int | None = None,
    conversation_history: list[dict] | None = None,
    filenames: dict[str, str] | None = None,
) -> AsyncIterator[str]:
    """
    Streaming RAG generation for SSE.

    Yields:
      - Text delta strings while the LLM is generating
      - A final JSON sentinel: {"event": "done", "citations": [...]}

    Consumers should:
      - Stream deltas to the client as SSE "data:" lines
      - On the sentinel, parse citations and attach them to the message
    """
    cfg = get_settings()
    top_k = top_k or cfg.reranking.top_k

    # 1. Retrieve (not streamed — happens before first token)
    results = await retrieve(
        query=query,
        workspace_id=workspace_id,
        user_ctx=user_ctx,
        db=db,
        strategy=strategy,
        top_k=top_k,
    )

    if not results:
        yield "I could not find sufficient information in the provided documents to answer this question."
        yield json.dumps({"event": "done", "citations": []})
        return

    # 2. Build prompt
    sources, _ = build_citations(results, "", filenames=filenames)
    messages = build_rag_messages(query, sources, conversation_history, roles=list(user_ctx.roles))

    # 3. Stream LLM response, accumulate for citation extraction
    import re as _re
    _citation_pattern = _re.compile(r'\[S\d*\]|\bSources?:\s*(\[S\d*\],?\s*)+', _re.IGNORECASE)

    full_answer = ""
    async for delta in chat_stream(messages):
        full_answer += delta
        yield _citation_pattern.sub('', delta)

    # 4. Build citations from accumulated answer (use raw for citation matching)
    _, citations = build_citations(results, full_answer, filenames=filenames)

    sentinel = json.dumps({
        "event": "done",
        "citations": [
            {
                "source_id": c.source_id,
                "chunk_id": str(c.chunk_id),
                "document_id": str(c.document_id),
                "document_version": c.document_version,
                "filename": c.filename,
                "page_number": c.page_number,
                "excerpt": c.excerpt,
            }
            for c in citations
        ],
    })
    yield sentinel
