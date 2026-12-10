"""
Ingestion service: orchestrates the full document ingestion pipeline.

Flow:
  1. Load file / URL → list[RawDocument]
  2. Merge pages into single text
  3. Preprocess (clean/normalise)
  4. Compute SHA-256 of preprocessed text
  5. Check for workspace-scoped duplicate
  6. Persist Document + IngestionJob
  7. Return ingestion result (job_id, document_id, duplicate flag)

Actual chunking + embedding happens in Phase 4 — the job stays
in "pending" status until that pipeline processes it.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncSession

from src.core.exceptions import (
    DocumentAlreadyExistsError,
    DocumentProcessingError,
    PermissionDeniedError,
)
from src.database.repositories.document_repository import DocumentRepository
from src.ingestion.deduplicator import is_duplicate, sha256_text
from src.ingestion.loader import RawDocument, get_loader
from src.ingestion.preprocessor import preprocess
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class IngestionResult:
    document_id: str
    job_id: str
    filename: str
    source_type: str
    char_count: int
    is_duplicate: bool


async def ingest_document(
    *,
    source: str | Path,
    workspace_id: str,
    owner_id: str,
    db: AsyncSession,
    allow_duplicate: bool = False,
) -> IngestionResult:
    """
    Ingest a document from a file path or URL.

    Raises:
        DocumentProcessingError — loader/preprocessing failure
        DocumentAlreadyExistsError — duplicate within workspace (unless allow_duplicate=True)
        UnsupportedFileTypeError — unrecognised file extension
    """
    repo = DocumentRepository(db)
    source_str = str(source)

    # 1. Load
    loader = get_loader(source_str)
    raw_docs: list[RawDocument] = await asyncio.to_thread(loader.load, source_str)

    # 2. Merge pages into one text block
    full_text = "\n\n".join(doc.text for doc in raw_docs)
    primary = raw_docs[0]

    # 3. Preprocess
    clean_text = preprocess(full_text)
    if not clean_text:
        raise DocumentProcessingError(
            f"No usable text extracted from '{primary.filename}'."
        )

    # 4. Hash
    content_hash = sha256_text(clean_text)

    # 5. Dedup check
    existing_hashes = await repo.get_content_hashes(workspace_id)
    duplicate = is_duplicate(content_hash, existing_hashes)
    if duplicate and not allow_duplicate:
        raise DocumentAlreadyExistsError(
            f"A document with identical content already exists in this workspace.",
            detail={"content_hash": content_hash},
        )

    # 6. Persist
    file_size = Path(source_str).stat().st_size if Path(source_str).exists() else len(clean_text.encode())
    merged_metadata: dict = {}
    for rd in raw_docs:
        merged_metadata.update(rd.metadata)
    merged_metadata["page_count"] = len(raw_docs)

    doc = await repo.create(
        workspace_id=workspace_id,
        owner_id=owner_id,
        filename=primary.filename,
        source_type=primary.source_type,
        content_hash=content_hash,
        file_size_bytes=file_size,
        raw_text=clean_text,
        source_url=primary.source_url,
        doc_metadata=merged_metadata,
    )

    job = await repo.create_job(
        document_id=doc.id,
        workspace_id=workspace_id,
        initiated_by=owner_id,
    )

    logger.info(
        "document_ingested",
        document_id=doc.id,
        job_id=job.id,
        source_type=primary.source_type,
        char_count=len(clean_text),
        is_duplicate=duplicate,
    )

    return IngestionResult(
        document_id=doc.id,
        job_id=job.id,
        filename=primary.filename,
        source_type=primary.source_type,
        char_count=len(clean_text),
        is_duplicate=duplicate,
    )
