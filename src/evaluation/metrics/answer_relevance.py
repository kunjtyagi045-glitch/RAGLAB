"""
Answer Relevance metric.

Measures whether the answer directly addresses the question.

Algorithm (RAGAS-style):
  1. Ask the LLM to generate N questions that could be answered by the given answer.
  2. Embed each generated question and the original question.
  3. Score = mean cosine similarity between generated questions and original question.

High score → the answer is tightly focused on the original question.
Low score → the answer is off-topic or overly broad.

Score range: [0, 1].
"""

from __future__ import annotations

import asyncio
import json

import numpy as np

from src.embeddings.embedding_service import embed_query, embed_texts
from src.llm.llm_client import chat_complete
from src.utils.logger import get_logger

logger = get_logger(__name__)

_N_QUESTIONS = 3

_SYSTEM = f"""\
You are a question-generation assistant. Given an answer text, generate {_N_QUESTIONS} different
questions that this answer would directly answer.
Return a JSON array of {_N_QUESTIONS} question strings.
Return only the JSON array, nothing else.
"""


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


async def answer_relevance(question: str, answer: str) -> float:
    """
    Returns answer relevance score in [0, 1].
    Returns 0.0 if answer is empty.
    """
    if not answer.strip():
        return 0.0

    messages = [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": f"Answer:\n{answer}"},
    ]
    raw = await chat_complete(messages, temperature=0.3)

    try:
        generated_questions: list[str] = json.loads(raw)
    except Exception:
        generated_questions = [answer[:200]]

    generated_questions = [q for q in generated_questions if isinstance(q, str) and q.strip()]
    if not generated_questions:
        return 0.0

    # Embed original question + generated questions concurrently
    orig_vec, gen_vecs = await asyncio.gather(
        embed_query(question),
        embed_texts(generated_questions),
    )

    scores = [_cosine(orig_vec, gen_vecs[i]) for i in range(len(generated_questions))]
    score = float(np.mean(scores))

    logger.info(
        "metric.answer_relevance",
        generated=len(generated_questions),
        score=round(score, 4),
    )
    return max(0.0, min(1.0, score))
