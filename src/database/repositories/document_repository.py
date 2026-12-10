"""
Document repository — all DB operations for documents and ingestion jobs.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from src.database.models import Document, IngestionJob


class DocumentRepository:
    def __init__(self, db: AsyncSession) -> None:
        self._db = db

    # ── Documents ─────────────────────────────────────────────────────────────

    async def get_content_hashes(self, workspace_id: str) -> set[str]:
        """Return all content_hash values for active documents in this workspace."""
        result = await self._db.execute(
            select(Document.content_hash).where(
                Document.workspace_id == workspace_id,
                Document.is_deleted.is_(False),
            )
        )
        return {row[0] for row in result.fetchall() if row[0]}

    async def create(
        self,
        *,
        workspace_id: str,
        owner_id: str,
        filename: str,
        source_type: str,
        content_hash: str,
        file_size_bytes: int,
        raw_text: str,
        source_url: str | None = None,
        doc_metadata: dict[str, Any] | None = None,
    ) -> Document:
        doc = Document(
            id=str(uuid.uuid4()),
            workspace_id=workspace_id,
            owner_id=owner_id,
            filename=filename,
            source_type=source_type,
            content_hash=content_hash,
            file_size_bytes=file_size_bytes,
            raw_text=raw_text,
            source_url=source_url,
            doc_metadata=doc_metadata or {},
            current_version=1,
            is_indexed=False,
            is_deleted=False,
            visibility="private",
        )
        self._db.add(doc)
        await self._db.flush()
        return doc

    async def get_by_id(self, document_id: str, workspace_id: str) -> Document | None:
        result = await self._db.execute(
            select(Document).where(
                Document.id == document_id,
                Document.workspace_id == workspace_id,
                Document.is_deleted.is_(False),
            )
        )
        return result.scalar_one_or_none()

    async def list_by_workspace(
        self,
        workspace_id: str,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Document]:
        result = await self._db.execute(
            select(Document)
            .where(
                Document.workspace_id == workspace_id,
                Document.is_deleted.is_(False),
            )
            .order_by(Document.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        return list(result.scalars().all())

    async def soft_delete(self, document_id: str, workspace_id: str) -> bool:
        result = await self._db.execute(
            update(Document)
            .where(
                Document.id == document_id,
                Document.workspace_id == workspace_id,
                Document.is_deleted.is_(False),
            )
            .values(is_deleted=True)
        )
        return result.rowcount > 0

    # ── Ingestion jobs ─────────────────────────────────────────────────────────

    async def create_job(
        self,
        *,
        document_id: str,
        workspace_id: str,
        initiated_by: str,
    ) -> IngestionJob:
        job = IngestionJob(
            id=str(uuid.uuid4()),
            document_id=document_id,
            workspace_id=workspace_id,
            initiated_by=initiated_by,
            status="pending",
            chunks_created=0,
        )
        self._db.add(job)
        await self._db.flush()
        return job

    async def get_job(self, job_id: str, workspace_id: str) -> IngestionJob | None:
        result = await self._db.execute(
            select(IngestionJob).where(
                IngestionJob.id == job_id,
                IngestionJob.workspace_id == workspace_id,
            )
        )
        return result.scalar_one_or_none()

    async def update_job_status(
        self,
        job_id: str,
        *,
        status: str,
        error_message: str | None = None,
        chunks_created: int | None = None,
    ) -> None:
        values: dict[str, Any] = {"status": status}
        if error_message is not None:
            values["error_message"] = error_message
        if chunks_created is not None:
            values["chunks_created"] = chunks_created
        if status == "processing":
            values["started_at"] = datetime.now(tz=timezone.utc)
        if status == "completed":
            values["completed_at"] = datetime.now(tz=timezone.utc)

        await self._db.execute(
            update(IngestionJob)
            .where(IngestionJob.id == job_id)
            .values(**values)
        )
