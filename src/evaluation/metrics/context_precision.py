"""
Context Precision metric.

Measures what fraction of retrieved chunks are actually relevant to the question.

Algorithm:
  For each retrieved chunk (in rank order), ask the LLM:
  "Is this chunk useful for answering the question?"
  Then compute precision@k using the standard formula:

      Context Precision = Σ (precision@k × relevance@k) / number_of_relevant_chunks

  This is equivalent to Average Precision (AP), which rewards ranking
  relevant chunks higher. It collapses to simple precision if order doesn't matter.

Score range: [0, 1].
"""

from __future__ import annotations

import asyncio
import json

from src.llm.llm_client import chat_complete
from src.utils.logger import get_logger

logger = get_logger(__name__)

_SYSTEM = """\
You are a relevance judge. Given a question and a context passage, decide whether
the passage contains information that is useful for answering the question.
Respond with a JSON object: {"relevant": true} or {"relevant": false}
Return only the JSON object, nothing else.
"""


async def _is_relevant(question: str, context: str) -> bool:
    messages = [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": f"Question: {question}\n\nContext:\n{context}"},
    ]
    raw = await chat_complete(messages, temperature=0.0)
    try:
        return json.loads(raw).get("relevant", False)
    except Exception:
        return False


async def context_precision(question: str, contexts: list[str]) -> float:
    """
    Returns context precision (average precision) in [0, 1].
    Returns 0.0 if no contexts provided.
    Returns 1.0 vacuously if contexts is empty list passed as default.
    """
    if not contexts:
        return 0.0

    # Judge all contexts concurrently
    relevance_flags = await asyncio.gather(
        *[_is_relevant(question, ctx) for ctx in contexts]
    )

    # Average Precision computation
    num_relevant = 0
    precision_sum = 0.0
    for k, is_rel in enumerate(relevance_flags, start=1):
        if is_rel:
            num_relevant += 1
            precision_sum += num_relevant / k

    if num_relevant == 0:
        score = 0.0
    else:
        score = precision_sum / num_relevant

    logger.info(
        "metric.context_precision",
        total=len(contexts),
        relevant=num_relevant,
        score=round(score, 4),
    )
    return score
