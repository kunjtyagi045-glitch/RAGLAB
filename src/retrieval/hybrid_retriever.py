"""
Hybrid retrieval orchestrator.

Flow:
  1. Embed query  (dense)
  2. FAISS search → dense candidates
  3. BM25 search  → sparse candidates
  4. ACL filter both lists to documents the user can access
  5. RRF fusion → ranked merged list
  6. Cross-encoder rerank (optional, controlled by config)
  7. Return top-K as list[RetrievalResult]

Strategy can be overridden per-call:
  "hybrid"  → dense + sparse + RRF + optional rerank  (default)
  "dense"   → FAISS only
  "sparse"  → BM25 only
"""

from __future__ import annotations

from pathlib import Path
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from src.core.config import get_settings
from src.core.schemas import RetrievalResult, UserContext
from src.database.repositories.chunk_repository import ChunkRepository
from src.embeddings.embedding_service import embed_query
from src.retrieval.bm25_retriever import get_bm25_index
from src.reranking.reranker import rerank
from src.retrieval.rrf import reciprocal_rank_fusion
from src.vectorstore.faiss_store import get_faiss_index
from src.utils.logger import get_logger

logger = get_logger(__name__)


async def retrieve(
    *,
    query: str,
    workspace_id: str,
    user_ctx: UserContext,
    db: AsyncSession,
    top_k: int | None = None,
    strategy: str | None = None,
) -> list[RetrievalResult]:
    """
    Entry point for hybrid retrieval.

    Returns list[RetrievalResult] sorted by relevance (rerank > rrf > dense).
    """
    cfg = get_settings()
    ret_cfg = cfg.retrieval
    rerank_cfg = cfg.reranking
    vec_cfg = cfg.vector_store
    bm25_cfg = cfg.bm25

    strategy = strategy or ret_cfg.strategy
    final_top_k = top_k or rerank_cfg.top_k

    # Users with manage_all bypass per-document ACL — they see everything in the workspace.
    has_manage_all = "documents:manage_all" in user_ctx.permissions
    allowed_doc_ids: set[str] = {str(d) for d in user_ctx.allowed_document_ids}

    def _acl_ok(doc_id: str) -> bool:
        return has_manage_all or doc_id in allowed_doc_ids

    dense_dicts: list[dict] = []
    sparse_dicts: list[dict] = []

    # ── Dense retrieval (FAISS) ──────────────────────────────────────────
    if strategy in ("hybrid", "dense"):
        query_vec = await embed_query(query)
        dim = query_vec.shape[0]
        faiss_idx = get_faiss_index(workspace_id, dim,
                                    Path(cfg.faiss.index_directory))
        faiss_results = await faiss_idx.search(query_vec, ret_cfg.dense_top_k)

        from src.database.repositories.vector_repository import VectorRepository
        vec_repo = VectorRepository(db)
        chunk_ids = [str(r.chunk_id) for r in faiss_results]
        if chunk_ids:
            mappings = {m.chunk_id: m for m in await vec_repo.get_by_chunk_ids(chunk_ids)}
        else:
            mappings = {}

        for r in faiss_results:
            cid = str(r.chunk_id)
            mapping = mappings.get(cid)
            if mapping is None:
                continue
            doc_id = str(mapping.document_id)
            if not _acl_ok(doc_id):
                continue
            dense_dicts.append({
                "chunk_id": cid,
                "document_id": doc_id,
                "score": r.score,
                "text": "",          # filled in below
                "metadata": {},
            })

    # ── Sparse retrieval (BM25) ──────────────────────────────────────────
    if strategy in ("hybrid", "sparse"):
        bm25_idx = get_bm25_index(workspace_id, Path(bm25_cfg.index_directory))
        bm25_results = await bm25_idx.search(query, ret_cfg.sparse_top_k)

        from src.database.repositories.vector_repository import VectorRepository as VR
        all_cids = [r.chunk_id for r in bm25_results]
        if all_cids:
            vr = VR(db)
            vm = {m.chunk_id: m for m in await vr.get_by_chunk_ids(all_cids)}
            for r in bm25_results:
                mapping = vm.get(r.chunk_id)
                if mapping is None:
                    continue
                doc_id = str(mapping.document_id)
                if not _acl_ok(doc_id):
                    continue
                sparse_dicts.append({
                    "chunk_id": r.chunk_id,
                    "document_id": doc_id,
                    "score": r.score,
                    "text": "",
                    "metadata": {},
                })

    # ── Merge & rank ─────────────────────────────────────────────────────
    if strategy == "dense":
        candidates = dense_dicts
    elif strategy == "sparse":
        candidates = sparse_dicts
    else:
        rrf_candidates = reciprocal_rank_fusion(
            dense_dicts, sparse_dicts, k=ret_cfg.rrf_k
        )
        candidates = [
            {
                "chunk_id": c.chunk_id,
                "document_id": c.document_id,
                "score": c.rrf_score,
                "dense_rank": c.dense_rank,
                "dense_score": c.dense_score,
                "sparse_rank": c.sparse_rank,
                "sparse_score": c.sparse_score,
                "rrf_score": c.rrf_score,
                "text": "",
                "metadata": {},
            }
            for c in rrf_candidates
        ]

    if not candidates:
        logger.info("hybrid_retrieval_complete", workspace_id=workspace_id, strategy=strategy, candidates_before_rerank=0, final_results=0)
        return []

    # ── Fetch chunk texts from DB ─────────────────────────────────────────
    chunk_repo = ChunkRepository(db)
    all_chunk_ids = [c["chunk_id"] for c in candidates]
    chunks = await chunk_repo.get_by_ids(all_chunk_ids)
    chunk_map = {str(c.id): c for c in chunks}

    for c in candidates:
        chunk = chunk_map.get(c["chunk_id"])
        if chunk:
            c["text"] = chunk.text or ""
            c["metadata"] = {
                "chunk_index": chunk.chunk_index,
                "page_number": chunk.page_number,
                "char_start": chunk.char_start,
                "char_end": chunk.char_end,
            }

    # Remove candidates with no text (chunk not found / soft-deleted)
    candidates = [c for c in candidates if c["text"]]

    # ── Rerank ───────────────────────────────────────────────────────────
    if rerank_cfg.enabled and strategy != "sparse":
        candidates = await rerank(query, candidates)

    # ── Build RetrievalResult list ────────────────────────────────────────
    from src.database.repositories.vector_repository import VectorRepository
    vr = VectorRepository(db)
    final_ids = [c["chunk_id"] for c in candidates[:final_top_k]]
    mappings_final = {m.chunk_id: m for m in await vr.get_by_chunk_ids(final_ids)}

    results: list[RetrievalResult] = []
    for rank_0, c in enumerate(candidates[:final_top_k]):
        mapping = mappings_final.get(c["chunk_id"])
        if mapping is None:
            continue
        results.append(RetrievalResult(
            chunk_id=UUID(c["chunk_id"]),
            document_id=UUID(c["document_id"]),
            workspace_id=UUID(workspace_id),
            document_version=mapping.document_version,
            text=c["text"],
            dense_rank=c.get("dense_rank"),
            sparse_rank=c.get("sparse_rank"),
            rrf_score=c.get("rrf_score"),
            dense_score=c.get("dense_score"),
            sparse_score=c.get("sparse_score"),
            rerank_score=c.get("rerank_score"),
            metadata=c.get("metadata", {}),
        ))

    logger.info(
        "hybrid_retrieval_complete",
        workspace_id=workspace_id,
        strategy=strategy,
        candidates_before_rerank=len(candidates),
        final_results=len(results),
    )
    return results
