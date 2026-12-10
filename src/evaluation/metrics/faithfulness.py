"""
Faithfulness metric.

Measures whether every claim in the answer is grounded in the retrieved context.

Algorithm (RAGAS-style):
  1. Ask the LLM to decompose the answer into atomic factual statements.
  2. For each statement, ask the LLM whether it is supported by the contexts.
  3. faithfulness = supported_statements / total_statements

Score range: [0, 1]. 1 = fully grounded, 0 = hallucinated.
"""

from __future__ import annotations

import json

from src.llm.llm_client import chat_complete
from src.utils.logger import get_logger

logger = get_logger(__name__)

_DECOMPOSE_SYSTEM = """\
You are an expert at breaking down text into atomic, self-contained factual statements.
Given an answer, extract each distinct factual claim as a separate statement.
Return a JSON array of strings. Example: ["The sky is blue.", "Water boils at 100°C."]
Return only the JSON array, nothing else.
"""

_VERIFY_SYSTEM = """\
You are a fact-checking assistant. Given a list of statements and a set of context passages,
determine which statements are directly supported by the contexts.
Return a JSON object: {"supported": [<indices of supported statements, 0-based>]}
Return only the JSON object, nothing else.
"""


async def _decompose_statements(answer: str) -> list[str]:
    messages = [
        {"role": "system", "content": _DECOMPOSE_SYSTEM},
        {"role": "user", "content": f"Answer:\n{answer}"},
    ]
    raw = await chat_complete(messages, temperature=0.0)
    try:
        return json.loads(raw)
    except Exception:
        # Fallback: split on periods
        return [s.strip() + "." for s in answer.split(".") if s.strip()]


async def _verify_statements(statements: list[str], contexts: list[str]) -> list[int]:
    context_text = "\n\n".join(f"[Context {i+1}]\n{c}" for i, c in enumerate(contexts))
    stmt_text = "\n".join(f"{i}. {s}" for i, s in enumerate(statements))
    messages = [
        {"role": "system", "content": _VERIFY_SYSTEM},
        {
            "role": "user",
            "content": f"Statements:\n{stmt_text}\n\nContexts:\n{context_text}",
        },
    ]
    raw = await chat_complete(messages, temperature=0.0)
    try:
        data = json.loads(raw)
        return data.get("supported", [])
    except Exception:
        return []


async def faithfulness(answer: str, contexts: list[str]) -> float:
    """
    Returns faithfulness score in [0, 1].
    Returns 1.0 if answer is empty (vacuously faithful).
    Returns 0.0 if no contexts provided.
    """
    if not answer.strip():
        return 1.0
    if not contexts:
        return 0.0

    statements = await _decompose_statements(answer)
    if not statements:
        return 1.0

    supported_indices = await _verify_statements(statements, contexts)
    score = len(supported_indices) / len(statements)

    logger.info(
        "metric.faithfulness",
        total_statements=len(statements),
        supported=len(supported_indices),
        score=round(score, 4),
    )
    return score
