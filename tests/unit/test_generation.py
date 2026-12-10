"""
Unit tests for Phase 7 — RAG Generation.

Tests:
  - Prompt building
  - Citation extraction (regex, referenced-only filtering)
  - RAG pipeline (mocked LLM + mocked retrieval)
  - Streaming pipeline (mocked)
  - Query endpoint (mocked pipeline)
"""

from __future__ import annotations

import json
import uuid
from unittest.mock import AsyncMock, MagicMock, patch, AsyncMock

import pytest


# ─── Prompt tests ──────────────────────────────────────────────────────────────

class TestPrompts:
    def test_build_rag_messages_has_system_and_user(self):
        from src.prompts.prompts import build_rag_messages

        sources = [
            {"source_id": "S1", "filename": "doc.pdf", "page_number": 3,
             "excerpt": "Some text about cats."},
        ]
        messages = build_rag_messages("What are cats?", sources)

        assert len(messages) >= 2
        assert messages[0]["role"] == "system"
        assert messages[-1]["role"] == "user"

    def test_sources_appear_in_user_message(self):
        from src.prompts.prompts import build_rag_messages

        sources = [
            {"source_id": "S1", "filename": "a.pdf", "page_number": 1, "excerpt": "Hello world."},
            {"source_id": "S2", "filename": "b.pdf", "page_number": 2, "excerpt": "Goodbye world."},
        ]
        messages = build_rag_messages("Query", sources)
        user_content = messages[-1]["content"]
        assert "[S1]" in user_content
        assert "[S2]" in user_content
        assert "a.pdf" in user_content
        assert "b.pdf" in user_content

    def test_conversation_history_included(self):
        from src.prompts.prompts import build_rag_messages

        history = [
            {"role": "user", "content": "Previous question"},
            {"role": "assistant", "content": "Previous answer"},
        ]
        messages = build_rag_messages("New query", [], conversation_history=history)
        roles = [m["role"] for m in messages]
        assert "user" in roles
        assert "assistant" in roles

    def test_empty_sources_still_builds_messages(self):
        from src.prompts.prompts import build_rag_messages
        messages = build_rag_messages("Any question", [])
        assert len(messages) >= 2


# ─── Citation tests ────────────────────────────────────────────────────────────

def _mock_result(doc_id=None, chunk_id=None, page=None, score=0.9):
    r = MagicMock()
    r.document_id = uuid.UUID(doc_id) if doc_id else uuid.uuid4()
    r.chunk_id = uuid.UUID(chunk_id) if chunk_id else uuid.uuid4()
    r.document_version = 1
    r.text = "This is relevant text."
    r.metadata = {"page_number": page, "chunk_index": 0, "char_start": 0, "char_end": 100}
    r.rrf_score = score
    r.dense_score = score
    r.rerank_score = None
    return r


class TestCitationBuilder:
    def test_sources_built_for_all_results(self):
        from src.citations.citation_builder import build_citations
        results = [_mock_result(), _mock_result()]
        sources, _ = build_citations(results, "")
        assert len(sources) == 2
        assert sources[0]["source_id"] == "S1"
        assert sources[1]["source_id"] == "S2"

    def test_only_referenced_citations_returned(self):
        from src.citations.citation_builder import build_citations
        results = [_mock_result(), _mock_result(), _mock_result()]
        answer = "According to [S1], this is true. [S3] also confirms it."
        _, citations = build_citations(results, answer)
        cited_ids = {c.source_id for c in citations}
        assert "S1" in cited_ids
        assert "S3" in cited_ids
        assert "S2" not in cited_ids  # not referenced

    def test_no_citations_when_answer_has_none(self):
        from src.citations.citation_builder import build_citations
        results = [_mock_result()]
        _, citations = build_citations(results, "This answer has no citations.")
        assert citations == []

    def test_citation_has_correct_fields(self):
        from src.citations.citation_builder import build_citations
        doc_id = str(uuid.uuid4())
        result = _mock_result(doc_id=doc_id, page=5)
        _, citations = build_citations([result], "[S1] proves it.", filenames={doc_id: "test.pdf"})
        assert len(citations) == 1
        c = citations[0]
        assert c.source_id == "S1"
        assert c.filename == "test.pdf"
        assert c.page_number == 5

    def test_filename_fallback_when_not_provided(self):
        from src.citations.citation_builder import build_citations
        result = _mock_result()
        _, citations = build_citations([result], "[S1]")
        assert citations[0].filename.startswith("doc-")


# ─── RAG pipeline tests ────────────────────────────────────────────────────────

def _mock_user_ctx():
    ctx = MagicMock()
    ctx.user_id = uuid.uuid4()
    ctx.workspace_id = uuid.uuid4()
    ctx.allowed_document_ids = set()
    ctx.permissions = {"documents:read"}
    return ctx


class TestRAGPipeline:
    @pytest.mark.asyncio
    async def test_generate_returns_answer_with_citations(self):
        from src.generation.rag_pipeline import generate

        mock_results = [_mock_result()]
        mock_answer = "The answer is [S1]."

        with (
            patch("src.generation.rag_pipeline.retrieve", AsyncMock(return_value=mock_results)),
            patch("src.generation.rag_pipeline.chat_complete", AsyncMock(return_value=mock_answer)),
        ):
            answer = await generate(
                query="What is this?",
                workspace_id=str(uuid.uuid4()),
                user_ctx=_mock_user_ctx(),
                db=AsyncMock(),
            )

        assert answer.answer == mock_answer
        assert len(answer.citations) == 1
        assert answer.citations[0].source_id == "S1"

    @pytest.mark.asyncio
    async def test_generate_no_results_returns_fallback(self):
        from src.generation.rag_pipeline import generate

        with patch("src.generation.rag_pipeline.retrieve", AsyncMock(return_value=[])):
            answer = await generate(
                query="Unknown topic",
                workspace_id=str(uuid.uuid4()),
                user_ctx=_mock_user_ctx(),
                db=AsyncMock(),
            )

        assert "could not find" in answer.answer.lower()
        assert answer.citations == []

    @pytest.mark.asyncio
    async def test_generate_to_dict_serializable(self):
        from src.generation.rag_pipeline import generate

        mock_results = [_mock_result()]
        mock_answer = "Answer without citation references."

        with (
            patch("src.generation.rag_pipeline.retrieve", AsyncMock(return_value=mock_results)),
            patch("src.generation.rag_pipeline.chat_complete", AsyncMock(return_value=mock_answer)),
        ):
            answer = await generate(
                query="Q",
                workspace_id=str(uuid.uuid4()),
                user_ctx=_mock_user_ctx(),
                db=AsyncMock(),
            )

        d = answer.to_dict()
        assert d["query"] == "Q"
        assert isinstance(d["answer"], str)
        assert isinstance(d["citations"], list)

    @pytest.mark.asyncio
    async def test_stream_yields_text_then_sentinel(self):
        from src.generation.rag_pipeline import generate_stream

        mock_results = [_mock_result()]

        async def _fake_stream(messages, **kwargs):
            for chunk in ["Hello ", "world", "."]:
                yield chunk

        with (
            patch("src.generation.rag_pipeline.retrieve", AsyncMock(return_value=mock_results)),
            patch("src.generation.rag_pipeline.chat_stream", side_effect=_fake_stream),
        ):
            chunks = []
            async for chunk in generate_stream(
                query="Q",
                workspace_id=str(uuid.uuid4()),
                user_ctx=_mock_user_ctx(),
                db=AsyncMock(),
            ):
                chunks.append(chunk)

        # Last chunk must be the sentinel JSON
        assert len(chunks) >= 2
        sentinel = json.loads(chunks[-1])
        assert sentinel["event"] == "done"
        assert "citations" in sentinel

    @pytest.mark.asyncio
    async def test_stream_no_results_yields_fallback_then_sentinel(self):
        from src.generation.rag_pipeline import generate_stream

        with patch("src.generation.rag_pipeline.retrieve", AsyncMock(return_value=[])):
            chunks = []
            async for chunk in generate_stream(
                query="Q",
                workspace_id=str(uuid.uuid4()),
                user_ctx=_mock_user_ctx(),
                db=AsyncMock(),
            ):
                chunks.append(chunk)

        assert len(chunks) == 2
        sentinel = json.loads(chunks[-1])
        assert sentinel["citations"] == []
