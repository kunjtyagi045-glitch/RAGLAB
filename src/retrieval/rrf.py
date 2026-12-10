"""
Reciprocal Rank Fusion (RRF).

Standard formula: score(d) = Σ_r  1 / (k + rank_r(d))

Where:
  - r iterates over all retrieval sources (dense, sparse, ...)
  - rank_r(d) is the 1-based rank of document d in source r
  - k = 60 (empirically optimal, from Cormack et al. 2009)

Documents that only appear in one source still get a score
(1 / (k + rank)), which is better than simply dropping them.
Documents not present in a source are given rank = infinity → score 0
from that source.

Returns results sorted by descending RRF score.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RRFCandidate:
    chunk_id: str
    document_id: str
    rrf_score: float = 0.0
    dense_rank: int | None = None
    dense_score: float | None = None
    sparse_rank: int | None = None
    sparse_score: float | None = None
    text: str = ""
    metadata: dict = field(default_factory=dict)


def reciprocal_rank_fusion(
    dense_results: list[dict],
    sparse_results: list[dict],
    k: int = 60,
) -> list[RRFCandidate]:
    """
    Merge dense and sparse result lists via RRF.

    Each result dict must have: chunk_id, document_id, score, text, metadata.
    Rank is implicit (position in list, 0-indexed → 1-based rank).

    Returns candidates sorted by rrf_score descending.
    """
    candidates: dict[str, RRFCandidate] = {}

    for rank_0, r in enumerate(dense_results):
        cid = r["chunk_id"]
        rank = rank_0 + 1
        if cid not in candidates:
            candidates[cid] = RRFCandidate(
                chunk_id=cid,
                document_id=r.get("document_id", ""),
                text=r.get("text", ""),
                metadata=r.get("metadata", {}),
            )
        c = candidates[cid]
        c.dense_rank = rank
        c.dense_score = r.get("score")
        c.rrf_score += 1.0 / (k + rank)

    for rank_0, r in enumerate(sparse_results):
        cid = r["chunk_id"]
        rank = rank_0 + 1
        if cid not in candidates:
            candidates[cid] = RRFCandidate(
                chunk_id=cid,
                document_id=r.get("document_id", ""),
                text=r.get("text", ""),
                metadata=r.get("metadata", {}),
            )
        c = candidates[cid]
        c.sparse_rank = rank
        c.sparse_score = r.get("score")
        c.rrf_score += 1.0 / (k + rank)

    return sorted(candidates.values(), key=lambda c: c.rrf_score, reverse=True)
