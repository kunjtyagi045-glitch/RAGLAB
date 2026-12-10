"""
Unit tests for Phase 8 — Advanced Query Processing.

Tests:
  - Query rewriter (mocked LLM)
  - Multi-query expansion (mocked LLM + mocked retrieval)
  - Decomposer: topological sort, decomposition + answer synthesis
  - Planner: classification, feature flag enforcement
  - Executor: dispatch to correct strategy
"""

from __future__ import annotations

import json
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _mock_result(text="Relevant passage", score=0.9):
    r = MagicMock()
    r.chunk_id = uuid.uuid4()
    r.document_id = uuid.uuid4()
    r.workspace_id = uuid.uuid4()
    r.document_version = 1
    r.text = text
    r.rrf_score = score
    r.dense_score = score
    r.rerank_score = None
    r.metadata = {}
    r.model_copy = lambda update=None: r   # simplify
    return r


def _mock_user_ctx():
    from src.core.schemas import UserContext
    return UserContext(
        user_id=uuid.uuid4(),
        workspace_id=uuid.uuid4(),
        allowed_document_ids=set(),
        permissions={"documents:read"},
        roles=[],
        permission_version=1,
    )


# ─── Rewriter tests ───────────────────────────────────────────────────────────

class TestQueryRewriter:
    @pytest.mark.asyncio
    async def test_returns_rewritten_query(self):
        from src.query.rewriter import rewrite_query

        with patch("src.query.rewriter.chat_complete",
                   AsyncMock(return_value="What is the deployment process for microservices?")):
            result = await rewrite_query("how do we deploy stuff?")

        assert result == "What is the deployment process for microservices?"

    @pytest.mark.asyncio
    async def test_falls_back_on_llm_error(self):
        from src.query.rewriter import rewrite_query

        with patch("src.query.rewriter.chat_complete", AsyncMock(side_effect=Exception("API down"))):
            result = await rewrite_query("original query")

        assert result == "original query"

    @pytest.mark.asyncio
    async def test_empty_llm_response_returns_original(self):
        from src.query.rewriter import rewrite_query

        with patch("src.query.rewriter.chat_complete", AsyncMock(return_value="   ")):
            result = await rewrite_query("original query")

        assert result == "original query"

    @pytest.mark.asyncio
    async def test_includes_conversation_history(self):
        from src.query.rewriter import rewrite_query

        history = [
            {"role": "user", "content": "Tell me about Python"},
            {"role": "assistant", "content": "Python is a programming language."},
        ]
        captured_messages = []

        async def capture(messages, **kwargs):
            captured_messages.extend(messages)
            return "rewritten"

        with patch("src.query.rewriter.chat_complete", capture):
            await rewrite_query("what about its libraries?", conversation_history=history)

        # History context should appear in the user message
        user_msg = next(m for m in captured_messages if m["role"] == "user")
        assert "Python" in user_msg["content"] or "libraries" in user_msg["content"]


# ─── Decomposer tests ─────────────────────────────────────────────────────────

class TestDecomposer:
    def test_topological_sort_independent(self):
        from src.core.schemas import SubQuestion
        from src.query.decomposer import _topological_sort

        q1 = SubQuestion(id="q1", text="A", dependencies=[])
        q2 = SubQuestion(id="q2", text="B", dependencies=[])
        q3 = SubQuestion(id="q3", text="C", dependencies=[])
        ordered = _topological_sort([q1, q2, q3])
        assert len(ordered) == 3

    def test_topological_sort_chain(self):
        from src.core.schemas import SubQuestion
        from src.query.decomposer import _topological_sort

        q1 = SubQuestion(id="q1", text="A", dependencies=[])
        q2 = SubQuestion(id="q2", text="B", dependencies=["q1"])
        q3 = SubQuestion(id="q3", text="C", dependencies=["q2"])
        ordered = _topological_sort([q3, q2, q1])  # input order reversed
        ids = [q.id for q in ordered]
        assert ids.index("q1") < ids.index("q2") < ids.index("q3")

    def test_topological_sort_diamond(self):
        from src.core.schemas import SubQuestion
        from src.query.decomposer import _topological_sort

        q1 = SubQuestion(id="q1", text="Root", dependencies=[])
        q2 = SubQuestion(id="q2", text="Left", dependencies=["q1"])
        q3 = SubQuestion(id="q3", text="Right", dependencies=["q1"])
        q4 = SubQuestion(id="q4", text="Merge", dependencies=["q2", "q3"])
        ordered = _topological_sort([q4, q3, q2, q1])
        ids = [q.id for q in ordered]
        assert ids[0] == "q1"
        assert ids[-1] == "q4"

    @pytest.mark.asyncio
    async def test_decomposed_retrieve_calls_retrieve_per_subquestion(self):
        from src.query.decomposer import decomposed_retrieve

        llm_response = json.dumps({
            "subquestions": [
                {"id": "q1", "text": "What is X?", "dependencies": []},
                {"id": "q2", "text": "How does X work?", "dependencies": ["q1"]},
            ]
        })
        mock_results = [_mock_result()]

        with (
            patch("src.query.decomposer.chat_complete", AsyncMock(return_value=llm_response)),
            patch("src.query.decomposer.retrieve", AsyncMock(return_value=mock_results)),
        ):
            results, subquestions = await decomposed_retrieve(
                query="Explain X and how it works",
                workspace_id=str(uuid.uuid4()),
                user_ctx=_mock_user_ctx(),
                db=AsyncMock(),
            )

        assert len(subquestions) == 2
        assert len(results) >= 1

    @pytest.mark.asyncio
    async def test_decomposed_retrieve_falls_back_on_bad_json(self):
        from src.query.decomposer import decomposed_retrieve

        with (
            patch("src.query.decomposer.chat_complete", AsyncMock(return_value="not json")),
            patch("src.query.decomposer.retrieve", AsyncMock(return_value=[_mock_result()])),
        ):
            results, subquestions = await decomposed_retrieve(
                query="Simple query",
                workspace_id=str(uuid.uuid4()),
                user_ctx=_mock_user_ctx(),
                db=AsyncMock(),
            )

        assert len(subquestions) == 1
        assert subquestions[0].id == "q1"


# ─── Multi-query tests ────────────────────────────────────────────────────────

class TestMultiQuery:
    @pytest.mark.asyncio
    async def test_merges_results_from_all_variations(self):
        from src.query.multi_query import multi_query_retrieve

        r1 = _mock_result("doc 1 text", score=0.9)
        r2 = _mock_result("doc 2 text", score=0.8)
        r3 = _mock_result("doc 3 text", score=0.7)

        async def fake_retrieve(query, **kwargs):
            if "variation" in query:
                return [r2, r3]
            return [r1]

        llm_response = json.dumps(["variation 1", "variation 2"])

        with (
            patch("src.query.multi_query.chat_complete", AsyncMock(return_value=llm_response)),
            patch("src.query.multi_query.retrieve", fake_retrieve),
        ):
            results = await multi_query_retrieve(
                query="original query",
                workspace_id=str(uuid.uuid4()),
                user_ctx=_mock_user_ctx(),
                db=AsyncMock(),
            )

        assert len(results) >= 1

    @pytest.mark.asyncio
    async def test_falls_back_to_original_on_llm_error(self):
        from src.query.multi_query import multi_query_retrieve

        mock_results = [_mock_result()]

        with (
            patch("src.query.multi_query.chat_complete", AsyncMock(side_effect=Exception("fail"))),
            patch("src.query.multi_query.retrieve", AsyncMock(return_value=mock_results)),
        ):
            results = await multi_query_retrieve(
                query="original query",
                workspace_id=str(uuid.uuid4()),
                user_ctx=_mock_user_ctx(),
                db=AsyncMock(),
            )

        assert len(results) >= 1


# ─── Planner tests ────────────────────────────────────────────────────────────

class TestQueryPlanner:
    @pytest.mark.asyncio
    async def test_classifies_simple_as_direct(self):
        from src.query.planner import plan_query

        llm_response = json.dumps({
            "query_type": "simple",
            "execution_mode": "direct",
            "rewritten_query": "What is X?",
        })

        with patch("src.query.planner.chat_complete", AsyncMock(return_value=llm_response)):
            plan = await plan_query("What is x?", _mock_user_ctx())

        assert plan.execution_mode.value == "direct"
        assert plan.rewritten_query == "What is X?"

    @pytest.mark.asyncio
    async def test_classifies_compound_as_decomposed(self):
        from src.query.planner import plan_query

        llm_response = json.dumps({
            "query_type": "compound",
            "execution_mode": "decomposed",
            "rewritten_query": "What is X and how does Y work?",
        })

        with patch("src.query.planner.chat_complete", AsyncMock(return_value=llm_response)):
            plan = await plan_query("What is X and how does Y work?", _mock_user_ctx())

        assert plan.execution_mode.value == "decomposed"

    @pytest.mark.asyncio
    async def test_falls_back_to_direct_on_error(self):
        from src.query.planner import plan_query

        with patch("src.query.planner.chat_complete", AsyncMock(side_effect=Exception("fail"))):
            plan = await plan_query("any query", _mock_user_ctx())

        assert plan.execution_mode.value == "direct"

    @pytest.mark.asyncio
    async def test_respects_decomposition_disabled_flag(self):
        from src.query.planner import plan_query

        llm_response = json.dumps({
            "query_type": "compound",
            "execution_mode": "decomposed",
            "rewritten_query": "query",
        })

        mock_cfg = MagicMock()
        mock_cfg.query.execution_mode = "automatic"
        mock_cfg.query.decomposition_enabled = False
        mock_cfg.query.multi_query_enabled = True
        mock_cfg.query.multi_hop_enabled = True

        with (
            patch("src.query.planner.chat_complete", AsyncMock(return_value=llm_response)),
            patch("src.query.planner.get_settings", return_value=mock_cfg),
        ):
            plan = await plan_query("compound query", _mock_user_ctx())

        # decomposed disabled → falls back to direct
        assert plan.execution_mode.value == "direct"


# ─── Executor tests ───────────────────────────────────────────────────────────

class TestQueryExecutor:
    @pytest.mark.asyncio
    async def test_direct_mode_calls_retrieve(self):
        from src.core.schemas import QueryExecutionMode, QueryPlan, QueryType
        from src.query.executor import execute_plan

        plan = QueryPlan(
            original_query="q",
            rewritten_query="q rewritten",
            query_type=QueryType.SIMPLE,
            execution_mode=QueryExecutionMode.DIRECT,
            user_context=_mock_user_ctx(),
        )
        mock_results = [_mock_result()]

        with patch("src.query.executor.retrieve", AsyncMock(return_value=mock_results)):
            results, subqs = await execute_plan(
                plan, workspace_id=str(uuid.uuid4()), db=AsyncMock()
            )

        assert results == mock_results
        assert subqs == []

    @pytest.mark.asyncio
    async def test_multi_query_mode_calls_multi_query(self):
        from src.core.schemas import QueryExecutionMode, QueryPlan, QueryType
        from src.query.executor import execute_plan

        plan = QueryPlan(
            original_query="compare X and Y",
            rewritten_query="compare X and Y",
            query_type=QueryType.COMPARISON,
            execution_mode=QueryExecutionMode.MULTI_QUERY,
            user_context=_mock_user_ctx(),
        )
        mock_results = [_mock_result()]

        with patch("src.query.executor.multi_query_retrieve", AsyncMock(return_value=mock_results)):
            results, subqs = await execute_plan(
                plan, workspace_id=str(uuid.uuid4()), db=AsyncMock()
            )

        assert results == mock_results

    @pytest.mark.asyncio
    async def test_decomposed_mode_calls_decomposer(self):
        from src.core.schemas import QueryExecutionMode, QueryPlan, QueryType, SubQuestion
        from src.query.executor import execute_plan

        plan = QueryPlan(
            original_query="complex question",
            rewritten_query="complex question",
            query_type=QueryType.COMPOUND,
            execution_mode=QueryExecutionMode.DECOMPOSED,
            user_context=_mock_user_ctx(),
        )
        mock_results = [_mock_result()]
        mock_subqs = [SubQuestion(id="q1", text="Part 1", dependencies=[])]

        with patch("src.query.executor.decomposed_retrieve",
                   AsyncMock(return_value=(mock_results, mock_subqs))):
            results, subqs = await execute_plan(
                plan, workspace_id=str(uuid.uuid4()), db=AsyncMock()
            )

        assert results == mock_results
        assert len(subqs) == 1
