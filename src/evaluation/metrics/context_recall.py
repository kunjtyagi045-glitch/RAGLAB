"""
Context Recall metric.

Measures what fraction of information in the ground truth answer
can be attributed to the retrieved contexts.

Requires a ground_truth reference answer.

Algorithm (RAGAS-style):
  1. Decompose the ground truth into atomic statements.
  2. For each statement, ask the LLM whether it can be attributed to any retrieved context.
  3. context_recall = attributed_statements / total_statements

Score range: [0, 1]. 1 = all ground-truth info was retrieved.

Returns None when no ground_truth is provided — the evaluator skips it.
"""

from __future__ import annotations

import json

from src.llm.llm_client import chat_complete
from src.utils.logger import get_logger

logger = get_logger(__name__)

_DECOMPOSE_SYSTEM = """\
Break the following reference answer into atomic, self-contained factual statements.
Return a JSON array of statement strings.
Return only the JSON array, nothing else.
"""

_ATTRIBUTE_SYSTEM = """\
You are given a list of statements and a set of context passages.
For each statement, determine if it can be directly inferred from any of the contexts.
Return a JSON object: {"attributed": [<0-based indices of attributed statements>]}
Return only the JSON object, nothing else.
"""


async def _decompose(text: str) -> list[str]:
    messages = [
        {"role": "system", "content": _DECOMPOSE_SYSTEM},
        {"role": "user", "content": text},
    ]
    raw = await chat_complete(messages, temperature=0.0)
    try:
        return json.loads(raw)
    except Exception:
        return [s.strip() + "." for s in text.split(".") if s.strip()]


async def _attribute(statements: list[str], contexts: list[str]) -> list[int]:
    ctx_text = "\n\n".join(f"[Context {i+1}]\n{c}" for i, c in enumerate(contexts))
    stmt_text = "\n".join(f"{i}. {s}" for i, s in enumerate(statements))
    messages = [
        {"role": "system", "content": _ATTRIBUTE_SYSTEM},
        {"role": "user", "content": f"Statements:\n{stmt_text}\n\nContexts:\n{ctx_text}"},
    ]
    raw = await chat_complete(messages, temperature=0.0)
    try:
        return json.loads(raw).get("attributed", [])
    except Exception:
        return []


async def context_recall(
    ground_truth: str | None,
    contexts: list[str],
) -> float | None:
    """
    Returns context recall in [0, 1], or None if no ground_truth provided.
    """
    if not ground_truth or not ground_truth.strip():
        return None
    if not contexts:
        return 0.0

    statements = await _decompose(ground_truth)
    if not statements:
        return 1.0

    attributed = await _attribute(statements, contexts)
    score = len(attributed) / len(statements)

    logger.info(
        "metric.context_recall",
        total_statements=len(statements),
        attributed=len(attributed),
        score=round(score, 4),
    )
    return score
