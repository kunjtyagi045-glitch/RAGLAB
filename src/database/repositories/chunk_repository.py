"""
Chunk repository — stores and retrieves text chunks.
"""

from __future__ import annotations

import hashlib
import uuid

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.database.models import Chunk


class ChunkRepository:
    def __init__(self, db: AsyncSession) -> None:
        self._db = db

    async def bulk_create(
        self,
        *,
        document_id: str,
        workspace_id: str,
        document_version: int,
        chunking_strategy: str,
        chunks: list[dict],
    ) -> list[Chunk]:
        """
        chunks: list of dicts with keys: text, chunk_index, char_start, char_end, page_number
        Returns the created Chunk ORM objects.
        """
        orm_chunks: list[Chunk] = []
        for c in chunks:
            text = c["text"]
            content_hash = hashlib.sha256(text.encode()).hexdigest()
            orm = Chunk(
                id=str(uuid.uuid4()),
                document_id=document_id,
                workspace_id=workspace_id,
                document_version=document_version,
                chunk_index=c["chunk_index"],
                text=text,
                content_hash=content_hash,
                chunking_strategy=chunking_strategy,
                page_number=c.get("page_number"),
                char_start=c.get("char_start"),
                char_end=c.get("char_end"),
            )
            self._db.add(orm)
            orm_chunks.append(orm)

        await self._db.flush()
        return orm_chunks

    async def get_by_document(
        self,
        document_id: str,
        workspace_id: str,
    ) -> list[Chunk]:
        result = await self._db.execute(
            select(Chunk)
            .where(
                Chunk.document_id == document_id,
                Chunk.workspace_id == workspace_id,
            )
            .order_by(Chunk.chunk_index)
        )
        return list(result.scalars().all())

    async def delete_by_document(self, document_id: str) -> int:
        result = await self._db.execute(
            delete(Chunk).where(Chunk.document_id == document_id)
        )
        return result.rowcount

    async def get_by_ids(self, chunk_ids: list[str]) -> list[Chunk]:
        result = await self._db.execute(
            select(Chunk).where(Chunk.id.in_(chunk_ids))
        )
        return list(result.scalars().all())

    async def get_all_indexed_texts(self, workspace_id: str) -> list[dict]:
        """
        Returns [{"chunk_id": str, "text": str}] for all chunks in the workspace.
        Used by BM25 rebuild after each indexing run.
        """
        result = await self._db.execute(
            select(Chunk.id, Chunk.text)
            .where(Chunk.workspace_id == workspace_id)
            .order_by(Chunk.document_id, Chunk.chunk_index)
        )
        return [{"chunk_id": row.id, "text": row.text or ""} for row in result]
