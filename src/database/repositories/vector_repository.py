"""
VectorIDMapping repository.

Tracks the mapping between FAISS int positions and chunk UUIDs.
This is the authoritative store — the FAISS companion JSON is a cache.

Key operations:
  - bulk_create: insert mapping rows after adding to FAISS
  - get_by_chunk_ids: for retrieval result enrichment
  - delete_by_document: clean up when a document is deleted
  - get_active_chunk_ids: used to check if a FAISS position is still active
"""

from __future__ import annotations

import uuid

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.database.models import VectorIDMapping


class VectorRepository:
    def __init__(self, db: AsyncSession) -> None:
        self._db = db

    async def bulk_create(
        self,
        *,
        workspace_id: str,
        document_id: str,
        document_version: int,
        index_generation: int,
        chunk_faiss_pairs: list[tuple[str, int]],  # (chunk_id, faiss_position)
    ) -> None:
        for chunk_id, faiss_id in chunk_faiss_pairs:
            mapping = VectorIDMapping(
                id=str(uuid.uuid4()),
                faiss_id=faiss_id,
                chunk_id=chunk_id,
                document_id=document_id,
                document_version=document_version,
                workspace_id=workspace_id,
                index_generation=index_generation,
            )
            self._db.add(mapping)
        await self._db.flush()

    async def get_by_chunk_ids(
        self,
        chunk_ids: list[str],
    ) -> list[VectorIDMapping]:
        result = await self._db.execute(
            select(VectorIDMapping).where(VectorIDMapping.chunk_id.in_(chunk_ids))
        )
        return list(result.scalars().all())

    async def delete_by_document(self, document_id: str) -> int:
        result = await self._db.execute(
            delete(VectorIDMapping).where(VectorIDMapping.document_id == document_id)
        )
        return result.rowcount

    async def get_active_chunk_ids_for_workspace(
        self,
        workspace_id: str,
    ) -> set[str]:
        """Return all active chunk_ids in this workspace (for ACL filtering)."""
        result = await self._db.execute(
            select(VectorIDMapping.chunk_id).where(
                VectorIDMapping.workspace_id == workspace_id
            )
        )
        return {row[0] for row in result.fetchall()}
