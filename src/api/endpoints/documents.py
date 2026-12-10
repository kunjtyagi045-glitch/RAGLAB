"""
Document management endpoints.

POST   /api/v1/workspaces/{workspace_id}/documents         — upload file
POST   /api/v1/workspaces/{workspace_id}/documents/url     — ingest from URL
GET    /api/v1/workspaces/{workspace_id}/documents         — list documents
GET    /api/v1/workspaces/{workspace_id}/documents/{doc_id} — get document
DELETE /api/v1/workspaces/{workspace_id}/documents/{doc_id} — soft delete
GET    /api/v1/workspaces/{workspace_id}/jobs/{job_id}      — get ingestion job status
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from fastapi.responses import Response
from pydantic import BaseModel, HttpUrl
from sqlalchemy.ext.asyncio import AsyncSession

from src.authorization.permission_checker import require_permission, require_workspace_member
from src.core.dependencies import get_current_user_context
from src.core.exceptions import (
    DocumentAlreadyExistsError,
    DocumentNotFoundError,
    DocumentProcessingError,
    SSRFBlockedError,
    UnsupportedFileTypeError,
)
from src.core.schemas import UserContext
from src.database.database import get_db
from src.database.repositories.document_repository import DocumentRepository
from src.ingestion.ingestion_service import IngestionResult, ingest_document
from src.ingestion.indexing_pipeline import run_indexing_pipeline

router = APIRouter(prefix="/workspaces/{workspace_id}/documents", tags=["documents"])

# Max upload size: 50 MiB
_MAX_UPLOAD_BYTES = 50 * 1024 * 1024

_ALLOWED_EXTENSIONS = {".pdf", ".docx", ".csv", ".txt", ".md"}

_UPLOAD_DIR = Path(os.environ.get("UPLOAD_DIR", "/tmp/raglab_uploads"))


# ── Request / Response models ─────────────────────────────────────────────────

class URLIngestRequest(BaseModel):
    url: HttpUrl
    allow_duplicate: bool = False


class DocumentResponse(BaseModel):
    id: str
    filename: str
    source_type: str
    content_hash: str
    file_size_bytes: int | None
    is_indexed: bool
    current_version: int
    created_at: str

    model_config = {"from_attributes": True}


class IngestionJobResponse(BaseModel):
    job_id: str
    document_id: str
    status: str
    filename: str
    source_type: str
    char_count: int
    is_duplicate: bool


class JobStatusResponse(BaseModel):
    id: str
    document_id: str
    status: str
    chunks_created: int
    error_message: str | None
    created_at: str

    model_config = {"from_attributes": True}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _validate_extension(filename: str) -> str:
    ext = Path(filename).suffix.lower()
    if ext not in _ALLOWED_EXTENSIONS:
        raise UnsupportedFileTypeError(
            f"File type '{ext}' is not supported.",
            detail=f"Supported: {', '.join(sorted(_ALLOWED_EXTENSIONS))}",
        )
    return ext


async def _save_upload(upload: UploadFile, dest: Path) -> None:
    _UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    total = 0
    with dest.open("wb") as f:
        while chunk := await upload.read(65536):
            total += len(chunk)
            if total > _MAX_UPLOAD_BYTES:
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail="File exceeds 50 MiB limit.",
                )
            f.write(chunk)


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.post("", status_code=status.HTTP_202_ACCEPTED, response_model=IngestionJobResponse)
async def upload_document(
    workspace_id: str,
    file: UploadFile = File(...),
    allow_duplicate: bool = Query(default=False),
    ctx: UserContext = Depends(get_current_user_context),
    db: AsyncSession = Depends(get_db),
) -> IngestionJobResponse:
    """Upload a file document for ingestion."""
    await require_workspace_member(str(ctx.user_id), workspace_id, db)
    require_permission(ctx, "documents:create")

    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required.")

    _validate_extension(file.filename)

    safe_name = f"{uuid.uuid4().hex}_{Path(file.filename).name}"
    tmp_path = _UPLOAD_DIR / safe_name

    try:
        await _save_upload(file, tmp_path)
        result: IngestionResult = await ingest_document(
            source=tmp_path,
            workspace_id=workspace_id,
            owner_id=str(ctx.user_id),
            db=db,
            allow_duplicate=allow_duplicate,
        )
    except (DocumentProcessingError, UnsupportedFileTypeError) as exc:
        raise HTTPException(status_code=422, detail=exc.message) from exc
    except DocumentAlreadyExistsError as exc:
        raise HTTPException(status_code=409, detail=exc.message) from exc
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    # Commit so the pipeline's own session can see the new document
    await db.commit()

    # Chunk, embed, and index the document before responding
    await run_indexing_pipeline(
        document_id=result.document_id,
        job_id=result.job_id,
        workspace_id=workspace_id,
        db=db,
    )

    return IngestionJobResponse(
        job_id=result.job_id,
        document_id=result.document_id,
        status="completed",
        filename=result.filename,
        source_type=result.source_type,
        char_count=result.char_count,
        is_duplicate=result.is_duplicate,
    )


@router.post("/url", status_code=status.HTTP_202_ACCEPTED, response_model=IngestionJobResponse)
async def ingest_from_url(
    workspace_id: str,
    body: URLIngestRequest,
    ctx: UserContext = Depends(get_current_user_context),
    db: AsyncSession = Depends(get_db),
) -> IngestionJobResponse:
    """Ingest a web page by URL."""
    await require_workspace_member(str(ctx.user_id), workspace_id, db)
    require_permission(ctx, "documents:create")

    try:
        result: IngestionResult = await ingest_document(
            source=str(body.url),
            workspace_id=workspace_id,
            owner_id=str(ctx.user_id),
            db=db,
            allow_duplicate=body.allow_duplicate,
        )
    except SSRFBlockedError as exc:
        raise HTTPException(status_code=400, detail=exc.message) from exc
    except (DocumentProcessingError, UnsupportedFileTypeError) as exc:
        raise HTTPException(status_code=422, detail=exc.message) from exc
    except DocumentAlreadyExistsError as exc:
        raise HTTPException(status_code=409, detail=exc.message) from exc

    await db.commit()

    await run_indexing_pipeline(
        document_id=result.document_id,
        job_id=result.job_id,
        workspace_id=workspace_id,
        db=db,
    )

    return IngestionJobResponse(
        job_id=result.job_id,
        document_id=result.document_id,
        status="completed",
        filename=result.filename,
        source_type=result.source_type,
        char_count=result.char_count,
        is_duplicate=result.is_duplicate,
    )


@router.get("", response_model=list[DocumentResponse])
async def list_documents(
    workspace_id: str,
    limit: int = Query(default=50, le=200),
    offset: int = Query(default=0, ge=0),
    ctx: UserContext = Depends(get_current_user_context),
    db: AsyncSession = Depends(get_db),
) -> list[DocumentResponse]:
    await require_workspace_member(str(ctx.user_id), workspace_id, db)
    require_permission(ctx, "documents:read")

    repo = DocumentRepository(db)
    docs = await repo.list_by_workspace(workspace_id, limit=limit, offset=offset)
    return [
        DocumentResponse(
            id=str(d.id),
            filename=d.filename,
            source_type=d.source_type,
            content_hash=d.content_hash,
            file_size_bytes=d.file_size_bytes,
            is_indexed=d.is_indexed,
            current_version=d.current_version,
            created_at=d.created_at.isoformat(),
        )
        for d in docs
    ]


@router.get("/{document_id}", response_model=DocumentResponse)
async def get_document(
    workspace_id: str,
    document_id: str,
    ctx: UserContext = Depends(get_current_user_context),
    db: AsyncSession = Depends(get_db),
) -> DocumentResponse:
    await require_workspace_member(str(ctx.user_id), workspace_id, db)
    require_permission(ctx, "documents:read")

    repo = DocumentRepository(db)
    doc = await repo.get_by_id(document_id, workspace_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    return DocumentResponse(
        id=str(doc.id),
        filename=doc.filename,
        source_type=doc.source_type,
        content_hash=doc.content_hash,
        file_size_bytes=doc.file_size_bytes,
        is_indexed=doc.is_indexed,
        current_version=doc.current_version,
        created_at=doc.created_at.isoformat(),
    )


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT, response_class=Response)
async def delete_document(
    workspace_id: str,
    document_id: str,
    ctx: UserContext = Depends(get_current_user_context),
    db: AsyncSession = Depends(get_db),
) -> Response:
    await require_workspace_member(str(ctx.user_id), workspace_id, db)
    require_permission(ctx, "documents:delete")

    repo = DocumentRepository(db)
    deleted = await repo.soft_delete(document_id, workspace_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found.")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# ── Ingestion job status (separate prefix) ────────────────────────────────────

jobs_router = APIRouter(prefix="/workspaces/{workspace_id}/jobs", tags=["documents"])


@jobs_router.get("/{job_id}", response_model=JobStatusResponse)
async def get_job_status(
    workspace_id: str,
    job_id: str,
    ctx: UserContext = Depends(get_current_user_context),
    db: AsyncSession = Depends(get_db),
) -> JobStatusResponse:
    await require_workspace_member(str(ctx.user_id), workspace_id, db)

    repo = DocumentRepository(db)
    job = await repo.get_job(job_id, workspace_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Ingestion job not found.")

    return JobStatusResponse(
        id=str(job.id),
        document_id=str(job.document_id),
        status=job.status,
        chunks_created=job.chunks_created,
        error_message=job.error_message,
        created_at=job.created_at.isoformat(),
    )
