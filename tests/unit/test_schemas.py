"""
Unit tests for canonical internal schemas.
"""

import uuid

import pytest

from src.core.schemas import (
    Chunk,
    ChunkingStrategy,
    Citation,
    ConversationMessage,
    Document,
    EvidenceCoverage,
    QueryPlan,
    QueryType,
    RetrievalResult,
    SubQuestion,
    UserContext,
)


def _make_user_context() -> UserContext:
    return UserContext(
        user_id=uuid.uuid4(),
        workspace_id=uuid.uuid4(),
        roles=["employee"],
        permissions={"documents:read", "chat:query"},
        allowed_document_ids=set(),
        permission_version=1,
    )


def test_document_defaults():
    doc = Document(
        workspace_id=uuid.uuid4(),
        owner_id=uuid.uuid4(),
        filename="test.pdf",
        source_type="pdf",
        content="Hello world",
        content_hash="abc123",
    )
    assert doc.version == 1
    assert doc.id is not None
    assert doc.source_url is None


def test_chunk_defaults():
    chunk = Chunk(
        document_id=uuid.uuid4(),
        workspace_id=uuid.uuid4(),
        owner_id=uuid.uuid4(),
        document_version=1,
        chunk_index=0,
        text="Some chunk text",
        content_hash="def456",
    )
    assert chunk.chunking_strategy == ChunkingStrategy.RECURSIVE
    assert chunk.page_number is None


def test_retrieval_result_scores_optional():
    result = RetrievalResult(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        workspace_id=uuid.uuid4(),
        document_version=1,
        text="relevant text",
    )
    assert result.rrf_score is None
    assert result.rerank_score is None


def test_user_context_permission_check():
    ctx = _make_user_context()
    assert "documents:read" in ctx.permissions
    assert "documents:delete" not in ctx.permissions


def test_query_plan_defaults():
    ctx = _make_user_context()
    plan = QueryPlan(
        original_query="What is RAG?",
        query_type=QueryType.SIMPLE,
        user_context=ctx,
    )
    assert plan.execution_mode.value == "direct"
    assert plan.subquestions == []
    assert plan.max_hops == 3


def test_subquestion_dependencies():
    q = SubQuestion(id="q2", text="Follow up", dependencies=["q1"])
    assert "q1" in q.dependencies
    assert q.answer is None
    assert q.coverage == EvidenceCoverage.UNSUPPORTED


def test_citation_fields():
    c = Citation(
        source_id="S1",
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        document_version=1,
        filename="redis.pdf",
        excerpt="Redis stores data in memory.",
    )
    assert c.source_id == "S1"
    assert c.page_number is None


def test_conversation_message_role():
    msg = ConversationMessage(role="user", content="Hello")
    assert msg.role == "user"
    assert msg.source_document_ids == []
