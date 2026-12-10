"""
Unified vector store service.

Writes: dual-write to FAISS (search) and ChromaDB (persistence + filtered search).
Reads: FAISS primary path → ACL filter → enrich with chunk text from DB.

ACL enforcement (deny-wins, default-deny):
  - UserContext.allowed_document_ids: set of document UUIDs the user can access.
  - After FAISS search, filter out any result whose document_id is NOT in the set.
  - If allowed_document_ids is None → no ACL restriction (workspace admin).
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.config import get_settings
from src.core.exceptions import RetrievalError
from src.core.schemas import RetrievalResult, UserContext
from src.database.repositories.chunk_repository import ChunkRepository
from src.database.repositories.vector_repository import VectorRepository
from src.utils.logger import get_logger
from src.vectorstore.chroma_store import get_chroma_collection
from src.vectorstore.faiss_store import get_faiss_index

logger = get_logger(__name__)


def _faiss_dir() -> Path:
    return Path(get_settings().faiss.index_directory)


def _chroma_dir() -> Path:
    return Path(get_settings().vector_store.persist_directory)


# ── Write ──────────────────────────────────────────────────────────────────────

async def add_chunks_to_index(
    *,
    workspace_id: str,
    document_id: str,
    document_version: int,
    chunk_ids: list[str],
    embeddings: np.ndarray,
    texts: list[str],
    metadatas: list[dict[str, Any]],
    db: AsyncSession,
) -> None:
    """
    Dual-write chunks to FAISS + ChromaDB and persist the mapping to DB.
    """
    cfg = get_settings().embedding
    index = get_faiss_index(workspace_id, cfg.dimension, _faiss_dir())

    # 1. Add to FAISS — returns list of int positions
    faiss_positions = await index.add(chunk_ids, embeddings)

    # 2. Persist mapping to DB
    vec_repo = VectorRepository(db)
    await vec_repo.bulk_create(
        workspace_id=workspace_id,
        document_id=document_id,
        document_version=document_version,
        index_generation=1,
        chunk_faiss_pairs=list(zip(chunk_ids, faiss_positions)),
    )

    # 3. Add to ChromaDB (async — wrap sync call in thread)
    chroma = get_chroma_collection(workspace_id, _chroma_dir())
    await asyncio.to_thread(
        chroma.add,
        chunk_ids,
        embeddings,
        texts,
        metadatas,
    )

    logger.info(
        "vectors_added",
        workspace_id=workspace_id,
        document_id=document_id,
        count=len(chunk_ids),
    )


# ── Read ───────────────────────────────────────────────────────────────────────

async def search_similar(
    *,
    workspace_id: str,
    query_embedding: np.ndarray,
    top_k: int = 20,
    user_ctx: UserContext | None = None,
    db: AsyncSession,
) -> list[RetrievalResult]:
    """
    Dense vector search with ACL enforcement.

    1. FAISS search → (position, score, chunk_id)
    2. ACL filter: keep only chunks from documents the user can access
    3. Fetch chunk text + metadata from DB
    4. Return RetrievalResult list sorted by score descending
    """
    cfg = get_settings().embedding
    index = get_faiss_index(workspace_id, cfg.dimension, _faiss_dir())

    if index.total_vectors == 0:
        return []

    # 1. FAISS search — fetch more than top_k to allow for ACL filtering
    search_k = min(top_k * 3, max(top_k, index.total_vectors))
    faiss_results = await index.search(query_embedding, top_k=search_k)

    if not faiss_results:
        return []

    # 2. ACL filter — normalise to set[str] for comparison against DB string IDs
    allowed: set[str] | None = None
    if user_ctx is not None:
        allowed = {str(d) for d in user_ctx.allowed_document_ids}

    # Fetch chunk → document mapping from DB
    candidate_chunk_ids = [r.chunk_id for r in faiss_results]
    vec_repo = VectorRepository(db)
    mappings = await vec_repo.get_by_chunk_ids(candidate_chunk_ids)
    chunk_to_doc: dict[str, str] = {m.chunk_id: m.document_id for m in mappings}

    filtered = []
    for fr in faiss_results:
        doc_id = chunk_to_doc.get(fr.chunk_id)
        if doc_id is None:
            continue  # deleted or unmapped — skip
        if allowed is not None and doc_id not in allowed:
            continue  # ACL deny
        filtered.append((fr, doc_id))
        if len(filtered) >= top_k:
            break

    if not filtered:
        return []

    # 3. Fetch chunk text from DB
    chunk_repo = ChunkRepository(db)
    filtered_chunk_ids = [fr.chunk_id for fr, _ in filtered]
    chunks = await chunk_repo.get_by_ids(filtered_chunk_ids)
    chunk_map = {c.id: c for c in chunks}

    # Build chunk_id → mapping lookup for workspace_id / document_version
    mapping_map = {m.chunk_id: m for m in mappings}

    # 4. Build RetrievalResult list
    results: list[RetrievalResult] = []
    for rank, (fr, doc_id) in enumerate(filtered):
        chunk = chunk_map.get(fr.chunk_id)
        if chunk is None:
            continue
        mapping = mapping_map.get(fr.chunk_id)
        results.append(RetrievalResult(
            chunk_id=fr.chunk_id,
            document_id=doc_id,
            workspace_id=workspace_id,
            document_version=mapping.document_version if mapping else chunk.document_version,
            dense_rank=rank + 1,
            dense_score=fr.score,
            rrf_score=fr.score,
            text=chunk.text or "",
            metadata={
                "chunk_index": chunk.chunk_index,
                "page_number": chunk.page_number,
                "char_start": chunk.char_start,
                "char_end": chunk.char_end,
            },
        ))

    return results


async def delete_document_vectors(
    *,
    workspace_id: str,
    document_id: str,
    chunk_ids: list[str],
    db: AsyncSession,
) -> None:
    """
    Remove document vectors from ChromaDB and VectorIDMapping.
    FAISS vectors are soft-deleted (filtered at search time); a full
    rebuild is triggered when the deleted ratio exceeds threshold.
    """
    vec_repo = VectorRepository(db)
    await vec_repo.delete_by_document(document_id)

    chroma = get_chroma_collection(workspace_id, _chroma_dir())
    await asyncio.to_thread(chroma.delete, chunk_ids)
