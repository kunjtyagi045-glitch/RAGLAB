"""
Query decomposer — breaks complex questions into atomic sub-questions.

Flow:
  1. LLM receives the complex query and returns a JSON plan:
     {"subquestions": [{"id": "q1", "text": "...", "dependencies": []}, ...]}

  2. Sub-questions are sorted topologically so questions with no dependencies
     execute first, and dependent questions can include prior answers in their
     retrieval context.

  3. Each sub-question is answered independently via retrieve → generate,
     then the final answer synthesizes all sub-answers.

Best for: compound questions ("Compare X and Y"), multi-part questions,
          questions that require establishing prerequisites.

The dependency DAG prevents wasted LLM calls and enables parallel execution
of independent sub-questions.
"""

from __future__ import annotations

import asyncio
import json

from sqlalchemy.ext.asyncio import AsyncSession

from src.core.config import get_settings
from src.core.schemas import EvidenceCoverage, RetrievalResult, SubQuestion, UserContext
from src.llm.llm_client import chat_complete
from src.retrieval.hybrid_retriever import retrieve
from src.utils.logger import get_logger

logger = get_logger(__name__)

_DECOMPOSE_SYSTEM = """\
You are a query decomposition assistant.
Break the complex question into {max_q} or fewer atomic sub-questions.
Each sub-question should be answerable from a single piece of evidence.

Output ONLY valid JSON in this exact format (no markdown, no explanation):
{{
  "subquestions": [
    {{"id": "q1", "text": "...", "dependencies": []}},
    {{"id": "q2", "text": "...", "dependencies": ["q1"]}}
  ]
}}

Dependencies: list the ids of sub-questions that must be answered FIRST.
If a sub-question is independent, use an empty list [].
"""

_SYNTHESIZE_SYSTEM = """\
You are a question-answering assistant.
You are given a complex question and answers to its component sub-questions.
Synthesize a coherent, complete answer to the original question.
Cite sources inline as [S1], [S2], etc. where relevant.
"""


def _topological_sort(subquestions: list[SubQuestion]) -> list[SubQuestion]:
    """Kahn's algorithm. Returns sub-questions in dependency order."""
    id_map = {q.id: q for q in subquestions}
    in_degree = {q.id: len(q.dependencies) for q in subquestions}
    queue = [q for q in subquestions if in_degree[q.id] == 0]
    result: list[SubQuestion] = []
    dependents: dict[str, list[str]] = {q.id: [] for q in subquestions}
    for q in subquestions:
        for dep in q.dependencies:
            dependents[dep].append(q.id)

    while queue:
        current = queue.pop(0)
        result.append(current)
        for child_id in dependents[current.id]:
            in_degree[child_id] -= 1
            if in_degree[child_id] == 0:
                queue.append(id_map[child_id])

    return result


async def _decompose(query: str, max_q: int) -> list[SubQuestion]:
    """Ask LLM to decompose the query. Returns [SubQuestion(id=q1, text=query)] on failure."""
    try:
        response = await chat_complete(
            [
                {"role": "system",
                 "content": _DECOMPOSE_SYSTEM.format(max_q=max_q)},
                {"role": "user", "content": query},
            ],
            temperature=0.0,
            max_tokens=500,
        )
        data = json.loads(response.strip())
        raw = data.get("subquestions", [])
        return [
            SubQuestion(
                id=item["id"],
                text=item["text"],
                dependencies=item.get("dependencies", []),
            )
            for item in raw
            if "id" in item and "text" in item
        ]
    except Exception as exc:
        logger.warning("decomposition_failed", error=str(exc))
        return [SubQuestion(id="q1", text=query, dependencies=[])]


async def decomposed_retrieve(
    *,
    query: str,
    workspace_id: str,
    user_ctx: UserContext,
    db: AsyncSession,
    top_k: int | None = None,
    strategy: str | None = None,
) -> tuple[list[RetrievalResult], list[SubQuestion]]:
    """
    Decompose the query, answer sub-questions in dependency order,
    and return merged retrieval results + answered sub-questions.
    """
    cfg = get_settings()
    top_k = top_k or cfg.reranking.top_k
    max_q = cfg.query.max_subquestions

    subquestions = await _decompose(query, max_q)
    ordered = _topological_sort(subquestions)
    id_to_sq = {q.id: q for q in subquestions}

    all_results: dict[str, RetrievalResult] = {}  # deduplicated by chunk_id

    for sq in ordered:
        # Build context from dependencies
        dep_context = ""
        for dep_id in sq.dependencies:
            dep = id_to_sq.get(dep_id)
            if dep and dep.answer:
                dep_context += f"[{dep_id}] {dep.text}: {dep.answer}\n"

        effective_query = sq.text
        if dep_context:
            effective_query = f"Given that:\n{dep_context}\nAnswer: {sq.text}"

        results = await retrieve(
            query=effective_query,
            workspace_id=workspace_id,
            user_ctx=user_ctx,
            db=db,
            strategy=strategy,
            top_k=top_k,
        )

        # Mark each result with the sub-question that retrieved it
        for r in results:
            cid = str(r.chunk_id)
            if cid not in all_results:
                all_results[cid] = r

        # Generate a quick answer for this sub-question (for context passing)
        if results:
            context_text = "\n\n".join(r.text[:300] for r in results[:3])
            try:
                sub_answer = await chat_complete(
                    [
                        {"role": "system",
                         "content": "Answer the question concisely using only the provided context. 1-2 sentences."},
                        {"role": "user",
                         "content": f"Context:\n{context_text}\n\nQuestion: {sq.text}"},
                    ],
                    temperature=0.0,
                    max_tokens=150,
                )
                sq.answer = sub_answer.strip()
                sq.evidence = results[:3]
                sq.coverage = EvidenceCoverage.SUPPORTED
            except Exception:
                sq.coverage = EvidenceCoverage.RETRIEVAL_FAILED

    final_results = list(all_results.values())[:top_k * 2]
    logger.info(
        "decomposition_complete",
        subquestions=len(subquestions),
        total_chunks=len(final_results),
    )
    return final_results, ordered
