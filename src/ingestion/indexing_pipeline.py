"""
Indexing pipeline — runs after ingest_document() to chunk, embed, and index a document.

Steps:
  1. Load raw_text from the Document record
  2. Chunk the text
  3. Persist Chunk records to DB
  4. Embed all chunks
  5. Add vectors to FAISS + ChromaDB
  6. Rebuild BM25 sparse index for the workspace
  7. Mark Document.is_indexed = True, IngestionJob.status = "completed"
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession

from src.chunking.chunking_service import chunk_text
from src.database.models import Document
from src.database.repositories.chunk_repository import ChunkRepository
from src.database.repositories.document_repository import DocumentRepository
from src.embeddings.embedding_service import embed_texts
from src.retrieval.bm25_retriever import get_bm25_index
from src.vectorstore.vector_store_service import add_chunks_to_index
from src.core.config import get_settings
from src.utils.logger import get_logger

logger = get_logger(__name__)


async def run_indexing_pipeline(
    *,
    document_id: str,
    job_id: str,
    workspace_id: str,
    db: AsyncSession,  # kept for API compatibility but not used directly
) -> int:
    """
    Chunk, embed, and index a document that was already saved by ingest_document().
    Uses its own DB session so it doesn't interfere with the request session.
    Returns the number of chunks created.
    """
    from src.database.database import _session_factory
    from sqlalchemy import select

    if _session_factory is None:
        raise RuntimeError("Database not initialized")

    async with _session_factory() as own_db:
        repo = DocumentRepository(own_db)

        await repo.update_job_status(job_id, status="processing")
        await own_db.commit()

        try:
            result = await own_db.execute(
                select(Document).where(Document.id == document_id)
            )
            doc = result.scalar_one_or_none()
            if doc is None:
                raise ValueError(f"Document {document_id} not found")

            raw_text: str = doc.raw_text or ""
            if not raw_text.strip():
                raise ValueError("Document has no text content to index")

            cfg = get_settings()
            chunk_data = chunk_text(raw_text)
            if not chunk_data:
                raise ValueError("Chunking produced no chunks")

            chunk_repo = ChunkRepository(own_db)
            chunk_dicts = [
                {
                    "text": c.text,
                    "chunk_index": c.chunk_index,
                    "char_start": c.char_start,
                    "char_end": c.char_end,
                    "page_number": c.page_number,
                }
                for c in chunk_data
            ]
            orm_chunks = await chunk_repo.bulk_create(
                document_id=document_id,
                workspace_id=workspace_id,
                document_version=doc.current_version,
                chunking_strategy=cfg.chunking.strategy,
                chunks=chunk_dicts,
            )
            await own_db.flush()

            chunk_ids = [c.id for c in orm_chunks]
            texts = [c.text for c in orm_chunks]

            embeddings: np.ndarray = await embed_texts(texts)

            metadatas = [
                {
                    "document_id": document_id,
                    "workspace_id": workspace_id,
                    "chunk_index": c.chunk_index,
                }
                for c in orm_chunks
            ]
            await add_chunks_to_index(
                workspace_id=workspace_id,
                document_id=document_id,
                document_version=doc.current_version,
                chunk_ids=chunk_ids,
                embeddings=embeddings,
                texts=texts,
                metadatas=metadatas,
                db=own_db,
            )

            all_chunks = await chunk_repo.get_by_document(document_id, workspace_id)
            bm25_dir = Path(cfg.bm25.index_directory)
            bm25_idx = get_bm25_index(workspace_id, bm25_dir)
            await bm25_idx.rebuild(
                chunk_ids=[c.id for c in all_chunks],
                texts=[c.text for c in all_chunks],
            )

            await own_db.execute(
                update(Document)
                .where(Document.id == document_id)
                .values(is_indexed=True)
            )
            await repo.update_job_status(
                job_id,
                status="completed",
                chunks_created=len(chunk_ids),
            )
            await own_db.commit()

            logger.info(
                "indexing_complete",
                document_id=document_id,
                workspace_id=workspace_id,
                chunks=len(chunk_ids),
            )
            return len(chunk_ids)

        except Exception as exc:
            await own_db.rollback()
            try:
                await repo.update_job_status(job_id, status="failed", error_message=str(exc))
                await own_db.commit()
            except Exception:
                pass
            logger.error("indexing_failed", document_id=document_id, error=str(exc))
            raise
