"""
Answer Correctness metric.

Measures semantic + factual similarity between the generated answer
and the ground truth reference. Requires ground_truth.

Composite score:
  correctness = α × factual_similarity + (1-α) × semantic_similarity

  factual_similarity:  F1 of overlapping atomic statements (LLM-judged)
  semantic_similarity: cosine similarity of answer embeddings

Default α = 0.5 (equal weight).

Score range: [0, 1].
Returns None when no ground_truth is provided.
"""

from __future__ import annotations

import json

import numpy as np

from src.embeddings.embedding_service import embed_texts
from src.llm.llm_client import chat_complete
from src.utils.logger import get_logger

logger = get_logger(__name__)

_ALPHA = 0.5

_SYSTEM = """\
You are given a generated answer and a reference (ground truth) answer.
Extract the atomic factual statements from each.
Return a JSON object with two keys:
  "generated_statements": [list of statements from the generated answer]
  "reference_statements": [list of statements from the reference answer]
Return only the JSON object, nothing else.
"""

_OVERLAP_SYSTEM = """\
You are given two lists of statements: generated and reference.
For each generated statement, determine if it is semantically equivalent to or entailed by any reference statement.
For each reference statement, determine if it is covered by any generated statement.
Return JSON: {"tp": <count of generated stmts entailed by reference>, "fp": <count not entailed>, "fn": <count of reference stmts not covered>}
Return only the JSON object, nothing else.
"""


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


async def answer_correctness(
    answer: str,
    ground_truth: str | None,
    alpha: float = _ALPHA,
) -> float | None:
    """
    Returns answer correctness in [0, 1], or None if no ground_truth.
    """
    if not ground_truth or not ground_truth.strip():
        return None
    if not answer.strip():
        return 0.0

    # 1. Semantic similarity
    vecs = await embed_texts([answer, ground_truth])
    sem_sim = _cosine(vecs[0], vecs[1])

    # 2. Factual F1
    extract_msgs = [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": f"Generated:\n{answer}\n\nReference:\n{ground_truth}"},
    ]
    raw = await chat_complete(extract_msgs, temperature=0.0)
    try:
        stmts = json.loads(raw)
        gen_stmts = stmts.get("generated_statements", [])
        ref_stmts = stmts.get("reference_statements", [])
    except Exception:
        gen_stmts, ref_stmts = [], []

    factual_f1 = 0.0
    if gen_stmts and ref_stmts:
        overlap_msgs = [
            {"role": "system", "content": _OVERLAP_SYSTEM},
            {"role": "user", "content": (
                f"Generated statements:\n" + "\n".join(f"- {s}" for s in gen_stmts) +
                f"\n\nReference statements:\n" + "\n".join(f"- {s}" for s in ref_stmts)
            )},
        ]
        raw2 = await chat_complete(overlap_msgs, temperature=0.0)
        try:
            counts = json.loads(raw2)
            tp = max(0, int(counts.get("tp", 0)))
            fp = max(0, int(counts.get("fp", 0)))
            fn = max(0, int(counts.get("fn", 0)))
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            factual_f1 = (
                2 * precision * recall / (precision + recall)
                if (precision + recall) > 0
                else 0.0
            )
        except Exception:
            factual_f1 = 0.0

    score = alpha * factual_f1 + (1 - alpha) * sem_sim
    logger.info(
        "metric.answer_correctness",
        factual_f1=round(factual_f1, 4),
        semantic_sim=round(sem_sim, 4),
        score=round(score, 4),
    )
    return max(0.0, min(1.0, score))
