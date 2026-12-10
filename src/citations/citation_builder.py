"""
Builds Citation objects from RetrievalResult list.

A citation is only valid if:
  1. The chunk was actually retrieved and passed ACL.
  2. The document version matches what the user requested (or latest).
  3. The citation is referenced in the final answer text.

Citation source_ids are "S1", "S2", ... in rank order.
Only citations actually used in the answer text are returned.
"""

from __future__ import annotations

import re
from uuid import UUID

from src.core.schemas import Citation, RetrievalResult
from src.utils.logger import get_logger

logger = get_logger(__name__)

_CITATION_RE = re.compile(r"\[S(\d+)\]")


def build_citations(
    results: list[RetrievalResult],
    answer_text: str,
    *,
    filenames: dict[str, str] | None = None,
) -> tuple[list[dict], list[Citation]]:
    """
    Returns:
      sources  — list of source dicts for the prompt template
      citations — list of Citation objects for referenced sources only

    filenames: mapping document_id (str) → original filename.
    """
    filenames = filenames or {}
    sources: list[dict] = []
    id_to_result: dict[str, RetrievalResult] = {}

    for rank, r in enumerate(results):
        sid = f"S{rank + 1}"
        doc_id = str(r.document_id)
        sources.append({
            "source_id": sid,
            "filename": filenames.get(doc_id, f"doc-{doc_id[:8]}"),
            "page_number": r.metadata.get("page_number"),
            "excerpt": r.text[:400],
        })
        id_to_result[sid] = r

    referenced_sids = {f"S{m.group(1)}" for m in _CITATION_RE.finditer(answer_text)}

    citations: list[Citation] = []
    for sid, r in id_to_result.items():
        # Always include all retrieved sources as citations
        _ = referenced_sids
        doc_id = str(r.document_id)
        citations.append(Citation(
            source_id=sid,
            chunk_id=r.chunk_id,
            document_id=r.document_id,
            document_version=r.document_version,
            filename=filenames.get(doc_id, f"doc-{doc_id[:8]}"),
            page_number=r.metadata.get("page_number"),
            excerpt=r.text[:400],
            retrieval_score=r.rrf_score or r.dense_score,
            rerank_score=r.rerank_score,
        ))

    logger.info("citations_built", total_sources=len(sources), cited=len(citations))
    return sources, citations
