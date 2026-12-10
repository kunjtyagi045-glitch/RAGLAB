"""
RAG Query endpoints.

POST  /api/v1/workspaces/{workspace_id}/query         — full response (JSON)
POST  /api/v1/workspaces/{workspace_id}/query/stream  — streaming SSE response
"""

from __future__ import annotations

import asyncio
import json

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from src.authorization.permission_checker import require_permission, require_workspace_member
from src.core.dependencies import get_current_user_context, get_db
from src.core.exceptions import LLMError, RetrievalError
from src.core.schemas import UserContext
from src.generation.rag_pipeline import generate, generate_stream
from src.utils.logger import get_logger

router = APIRouter()
logger = get_logger(__name__)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    strategy: str | None = Field(default=None, description="hybrid | dense | sparse")
    conversation_history: list[dict] | None = None


@router.post("/{workspace_id}/query")
async def query_workspace(
    workspace_id: str,
    body: QueryRequest,
    user_ctx: UserContext = Depends(get_current_user_context),
    db: AsyncSession = Depends(get_db),
):
    """
    Full RAG query — waits for the complete answer before returning.
    Use /query/stream for a streaming response.
    """
    await require_workspace_member(str(user_ctx.user_id), workspace_id, db)
    require_permission(user_ctx, "documents:read")

    try:
        answer = await generate(
            query=body.query,
            workspace_id=workspace_id,
            user_ctx=user_ctx,
            db=db,
            strategy=body.strategy,
            top_k=body.top_k,
            conversation_history=body.conversation_history,
        )
    except LLMError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"LLM service error: {exc}",
        )
    except RetrievalError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Retrieval error: {exc}",
        )

    return answer.to_dict()


@router.post("/{workspace_id}/query/stream")
async def query_workspace_stream(
    workspace_id: str,
    body: QueryRequest,
    user_ctx: UserContext = Depends(get_current_user_context),
    db: AsyncSession = Depends(get_db),
):
    """
    Streaming RAG query via Server-Sent Events (SSE).

    The response is a stream of SSE lines:
      data: <text delta>\\n\\n       — answer text as it's generated
      data: {"event":"done",...}\\n\\n — final sentinel with citations

    Clients should read until the sentinel is received.
    """
    await require_workspace_member(str(user_ctx.user_id), workspace_id, db)
    require_permission(user_ctx, "documents:read")

    async def _event_generator():
        try:
            async for chunk in generate_stream(
                query=body.query,
                workspace_id=workspace_id,
                user_ctx=user_ctx,
                db=db,
                strategy=body.strategy,
                top_k=body.top_k,
                conversation_history=body.conversation_history,
            ):
                # chunk is either a plain text delta or an already-JSON sentinel string
                yield f"data: {chunk}\n\n"
        except LLMError as exc:
            error_payload = json.dumps({"event": "error", "message": str(exc)})
            yield f"data: {error_payload}\n\n"
        except Exception as exc:
            logger.error("stream_error", error=str(exc))
            error_payload = json.dumps({"event": "error", "message": "Internal server error"})
            yield f"data: {error_payload}\n\n"

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
