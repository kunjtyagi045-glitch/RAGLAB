"""
Canonical internal schemas for RAGLab.

These are the shared data contracts used across all modules.
LangChain and LlamaIndex objects are adapted INTO these types — never the reverse.
This keeps framework-specific types at the boundary layers only.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


# ── Enums ─────────────────────────────────────────────────────────────────────

class ChunkingStrategy(str, Enum):
    FIXED = "fixed"
    RECURSIVE = "recursive"
    SEMANTIC = "semantic"


class RetrievalStrategy(str, Enum):
    DENSE = "dense"
    SPARSE = "sparse"
    HYBRID = "hybrid"


class QueryExecutionMode(str, Enum):
    AUTOMATIC = "automatic"
    DIRECT = "direct"
    MULTI_QUERY = "multi_query"
    DECOMPOSED = "decomposed"
    MULTI_HOP = "multi_hop"


class QueryType(str, Enum):
    SIMPLE = "simple"
    CONVERSATIONAL = "conversational"
    COMPOUND = "compound"
    COMPARISON = "comparison"
    MULTI_DOCUMENT = "multi_document"
    MULTI_HOP = "multi_hop"
    SUMMARIZATION = "summarization"


class EvidenceCoverage(str, Enum):
    SUPPORTED = "supported"
    PARTIALLY_SUPPORTED = "partially_supported"
    UNSUPPORTED = "unsupported"
    CONFLICTING = "conflicting"
    RETRIEVAL_FAILED = "retrieval_failed"


class DocumentVisibility(str, Enum):
    PRIVATE = "private"
    WORKSPACE = "workspace"
    RESTRICTED = "restricted"


class IngestionJobStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


# ── Core data models ───────────────────────────────────────────────────────────

class Document(BaseModel):
    """Canonical document representation after loading and before chunking."""

    id: UUID = Field(default_factory=uuid4)
    workspace_id: UUID
    owner_id: UUID
    filename: str
    source_type: str                    # pdf | docx | csv | txt | url
    source_url: str | None = None
    content: str
    content_hash: str                   # SHA-256 of raw extracted text
    metadata: dict[str, Any] = Field(default_factory=dict)
    version: int = 1
    created_at: datetime = Field(default_factory=datetime.utcnow)


class Chunk(BaseModel):
    """
    A single piece of a document after chunking.

    chunk_index is the 0-based position within the document.
    char_start / char_end are byte offsets in the original extracted text.
    """

    id: UUID = Field(default_factory=uuid4)
    document_id: UUID
    workspace_id: UUID
    owner_id: UUID
    document_version: int
    chunk_index: int
    text: str
    content_hash: str                   # SHA-256 of chunk text
    char_start: int | None = None
    char_end: int | None = None
    page_number: int | None = None
    heading: str | None = None
    source_url: str | None = None
    chunking_strategy: ChunkingStrategy = ChunkingStrategy.RECURSIVE
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievalResult(BaseModel):
    """
    One candidate retrieved from FAISS, BM25, or ChromaDB.
    Scores are always in [higher = more relevant] convention after normalization.
    """

    chunk_id: UUID
    document_id: UUID
    workspace_id: UUID
    document_version: int
    text: str
    dense_rank: int | None = None       # rank in FAISS results (1-based)
    sparse_rank: int | None = None      # rank in BM25 results (1-based)
    rrf_score: float | None = None      # Reciprocal Rank Fusion score
    dense_score: float | None = None    # raw FAISS similarity score
    sparse_score: float | None = None   # raw BM25 score
    rerank_score: float | None = None   # cross-encoder score
    metadata: dict[str, Any] = Field(default_factory=dict)


class Citation(BaseModel):
    """
    A source citation attached to an answer.
    Every citation must map to an authorized, version-validated chunk.
    """

    source_id: str                      # e.g. "S1", "S2"
    chunk_id: UUID
    document_id: UUID
    document_version: int
    filename: str
    page_number: int | None = None
    source_url: str | None = None
    excerpt: str                        # the supporting text snippet
    retrieval_score: float | None = None
    rerank_score: float | None = None


class UserContext(BaseModel):
    """
    Security context resolved for every request.
    Built server-side from the JWT + PostgreSQL permission state.
    Never trusted from the client.
    """

    user_id: UUID
    workspace_id: UUID
    roles: list[str] = Field(default_factory=list)
    permissions: set[str] = Field(default_factory=set)
    allowed_document_ids: set[UUID] = Field(default_factory=set)
    permission_version: int = 0         # incremented on any permission change


class SubQuestion(BaseModel):
    """One atomic question derived from query decomposition."""

    id: str                             # e.g. "q1", "q2"
    text: str
    dependencies: list[str] = Field(default_factory=list)   # ids of prerequisite subquestions
    answer: str | None = None
    evidence: list[RetrievalResult] = Field(default_factory=list)
    coverage: EvidenceCoverage = EvidenceCoverage.UNSUPPORTED


class QueryPlan(BaseModel):
    """
    Execution plan built by the query planner before retrieval begins.
    Validated with Pydantic before any downstream work starts.
    """

    original_query: str
    rewritten_query: str | None = None
    query_type: QueryType = QueryType.SIMPLE
    execution_mode: QueryExecutionMode = QueryExecutionMode.DIRECT
    subquestions: list[SubQuestion] = Field(default_factory=list)
    max_hops: int = 3
    user_context: UserContext


class ConversationMessage(BaseModel):
    """One turn in a conversation session."""

    role: str                           # "user" | "assistant" | "system"
    content: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    source_document_ids: list[UUID] = Field(default_factory=list)   # for assistant turns
