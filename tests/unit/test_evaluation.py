"""
Unit tests for the evaluation framework.

All LLM calls and embedding calls are mocked — no real API keys needed.
Tests verify:
  - Score computation logic for each metric
  - Correct handling of edge cases (empty answer, no contexts, no ground truth)
  - EvalDataset serialisation round-trip
  - EvalReport aggregation and summary
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, patch

import numpy as np
import pytest

from src.evaluation.dataset import EvalDataset, EvalSample


# ── Dataset ───────────────────────────────────────────────────────────────────

class TestEvalDataset:
    def test_add_and_len(self):
        ds = EvalDataset()
        ds.add(EvalSample(question="Q1", answer="A1", contexts=["C1"]))
        ds.add(EvalSample(question="Q2", answer="A2", contexts=["C2"]))
        assert len(ds) == 2

    def test_jsonl_round_trip(self, tmp_path):
        ds = EvalDataset()
        ds.add(EvalSample(
            question="What is RAG?",
            answer="RAG stands for Retrieval-Augmented Generation.",
            contexts=["RAG is a technique that combines retrieval with generation."],
            ground_truth="Retrieval-Augmented Generation.",
        ))
        path = tmp_path / "eval.jsonl"
        ds.to_jsonl(path)
        loaded = EvalDataset.from_jsonl(path)
        assert len(loaded) == 1
        s = loaded.samples[0]
        assert s.question == "What is RAG?"
        assert s.ground_truth == "Retrieval-Augmented Generation."

    def test_from_questions(self):
        ds = EvalDataset.from_questions(["Q1", "Q2", "Q3"])
        assert len(ds) == 3
        assert all(s.answer == "" for s in ds)


# ── Faithfulness ──────────────────────────────────────────────────────────────

class TestFaithfulness:
    @pytest.mark.asyncio
    async def test_fully_supported_returns_1(self):
        with patch("src.evaluation.metrics.faithfulness.chat_complete", new_callable=AsyncMock) as mock_llm:
            # First call: decompose → 2 statements
            # Second call: verify → both supported
            mock_llm.side_effect = [
                '["The sky is blue.", "Water is wet."]',
                '{"supported": [0, 1]}',
            ]
            from src.evaluation.metrics.faithfulness import faithfulness
            score = await faithfulness("The sky is blue. Water is wet.", ["Context about sky."])
        assert score == 1.0

    @pytest.mark.asyncio
    async def test_none_supported_returns_0(self):
        with patch("src.evaluation.metrics.faithfulness.chat_complete", new_callable=AsyncMock) as mock_llm:
            mock_llm.side_effect = [
                '["Claim 1.", "Claim 2."]',
                '{"supported": []}',
            ]
            from src.evaluation.metrics.faithfulness import faithfulness
            score = await faithfulness("Claim 1. Claim 2.", ["Unrelated context."])
        assert score == 0.0

    @pytest.mark.asyncio
    async def test_partial_supported_returns_fraction(self):
        with patch("src.evaluation.metrics.faithfulness.chat_complete", new_callable=AsyncMock) as mock_llm:
            mock_llm.side_effect = [
                '["S1.", "S2.", "S3.", "S4."]',
                '{"supported": [0, 2]}',  # 2 of 4 supported
            ]
            from src.evaluation.metrics.faithfulness import faithfulness
            score = await faithfulness("S1. S2. S3. S4.", ["Context."])
        assert score == pytest.approx(0.5)

    @pytest.mark.asyncio
    async def test_empty_answer_returns_1(self):
        from src.evaluation.metrics.faithfulness import faithfulness
        score = await faithfulness("", ["Some context."])
        assert score == 1.0

    @pytest.mark.asyncio
    async def test_no_contexts_returns_0(self):
        from src.evaluation.metrics.faithfulness import faithfulness
        score = await faithfulness("Some answer.", [])
        assert score == 0.0


# ── Answer Relevance ──────────────────────────────────────────────────────────

class TestAnswerRelevance:
    @pytest.mark.asyncio
    async def test_high_similarity_returns_high_score(self):
        # Generated question is identical to original → cosine = 1.0
        vec = np.array([0.6, 0.8], dtype=np.float32)  # unit vector

        with (
            patch("src.evaluation.metrics.answer_relevance.chat_complete",
                  new_callable=AsyncMock,
                  return_value='["What is RAG?", "Define RAG.", "Explain RAG."]'),
            patch("src.evaluation.metrics.answer_relevance.embed_query",
                  new_callable=AsyncMock, return_value=vec),
            patch("src.evaluation.metrics.answer_relevance.embed_texts",
                  new_callable=AsyncMock,
                  return_value=np.stack([vec, vec, vec])),
        ):
            from src.evaluation.metrics.answer_relevance import answer_relevance
            score = await answer_relevance("What is RAG?", "RAG means Retrieval-Augmented Generation.")

        assert score == pytest.approx(1.0, abs=0.01)

    @pytest.mark.asyncio
    async def test_empty_answer_returns_0(self):
        from src.evaluation.metrics.answer_relevance import answer_relevance
        score = await answer_relevance("What is RAG?", "")
        assert score == 0.0

    @pytest.mark.asyncio
    async def test_orthogonal_vectors_return_low_score(self):
        orig = np.array([1.0, 0.0], dtype=np.float32)
        gen = np.array([0.0, 1.0], dtype=np.float32)  # orthogonal → cosine=0

        with (
            patch("src.evaluation.metrics.answer_relevance.chat_complete",
                  new_callable=AsyncMock, return_value='["Unrelated question?"]'),
            patch("src.evaluation.metrics.answer_relevance.embed_query",
                  new_callable=AsyncMock, return_value=orig),
            patch("src.evaluation.metrics.answer_relevance.embed_texts",
                  new_callable=AsyncMock, return_value=gen.reshape(1, -1)),
        ):
            from src.evaluation.metrics.answer_relevance import answer_relevance
            score = await answer_relevance("What is RAG?", "Some answer.")

        assert score == pytest.approx(0.0, abs=0.01)


# ── Context Precision ─────────────────────────────────────────────────────────

class TestContextPrecision:
    @pytest.mark.asyncio
    async def test_all_relevant_returns_1(self):
        with patch("src.evaluation.metrics.context_precision.chat_complete",
                   new_callable=AsyncMock,
                   return_value='{"relevant": true}'):
            from src.evaluation.metrics.context_precision import context_precision
            score = await context_precision("Q?", ["C1", "C2", "C3"])
        assert score == pytest.approx(1.0)

    @pytest.mark.asyncio
    async def test_none_relevant_returns_0(self):
        with patch("src.evaluation.metrics.context_precision.chat_complete",
                   new_callable=AsyncMock,
                   return_value='{"relevant": false}'):
            from src.evaluation.metrics.context_precision import context_precision
            score = await context_precision("Q?", ["C1", "C2"])
        assert score == 0.0

    @pytest.mark.asyncio
    async def test_empty_contexts_returns_0(self):
        from src.evaluation.metrics.context_precision import context_precision
        score = await context_precision("Q?", [])
        assert score == 0.0

    @pytest.mark.asyncio
    async def test_ap_rewards_early_relevant(self):
        # C1=relevant, C2=not, C3=relevant → AP = (1/1 + 2/3) / 2 = 0.833
        responses = ['{"relevant": true}', '{"relevant": false}', '{"relevant": true}']
        with patch("src.evaluation.metrics.context_precision.chat_complete",
                   new_callable=AsyncMock,
                   side_effect=responses):
            from src.evaluation.metrics.context_precision import context_precision
            score = await context_precision("Q?", ["C1", "C2", "C3"])
        expected = (1.0 + 2/3) / 2
        assert score == pytest.approx(expected, abs=0.01)


# ── Context Recall ────────────────────────────────────────────────────────────

class TestContextRecall:
    @pytest.mark.asyncio
    async def test_all_attributed_returns_1(self):
        with patch("src.evaluation.metrics.context_recall.chat_complete",
                   new_callable=AsyncMock,
                   side_effect=[
                       '["Fact 1.", "Fact 2."]',
                       '{"attributed": [0, 1]}',
                   ]):
            from src.evaluation.metrics.context_recall import context_recall
            score = await context_recall("Fact 1. Fact 2.", ["Context with facts."])
        assert score == 1.0

    @pytest.mark.asyncio
    async def test_none_attributed_returns_0(self):
        with patch("src.evaluation.metrics.context_recall.chat_complete",
                   new_callable=AsyncMock,
                   side_effect=[
                       '["Fact 1.", "Fact 2."]',
                       '{"attributed": []}',
                   ]):
            from src.evaluation.metrics.context_recall import context_recall
            score = await context_recall("Fact 1. Fact 2.", ["Unrelated context."])
        assert score == 0.0

    @pytest.mark.asyncio
    async def test_no_ground_truth_returns_none(self):
        from src.evaluation.metrics.context_recall import context_recall
        score = await context_recall(None, ["Some context."])
        assert score is None

    @pytest.mark.asyncio
    async def test_no_contexts_returns_0(self):
        from src.evaluation.metrics.context_recall import context_recall
        score = await context_recall("Some ground truth.", [])
        assert score == 0.0


# ── EvalReport ────────────────────────────────────────────────────────────────

class TestEvalReport:
    def _make_report(self):
        from src.evaluation.evaluator import EvalReport, SampleResult
        samples = [
            SampleResult(
                sample=EvalSample(question="Q1", answer="A1", contexts=[]),
                scores={"faithfulness": 0.8, "answer_relevance": 0.9},
            ),
            SampleResult(
                sample=EvalSample(question="Q2", answer="A2", contexts=[]),
                scores={"faithfulness": 0.6, "answer_relevance": None},
            ),
        ]
        return EvalReport(
            metric_names=["faithfulness", "answer_relevance"],
            results=samples,
            elapsed_seconds=5.0,
        )

    def test_aggregate_means_ignoring_none(self):
        report = self._make_report()
        agg = report.aggregate()
        assert agg["faithfulness"] == pytest.approx(0.7)  # (0.8+0.6)/2
        assert agg["answer_relevance"] == pytest.approx(0.9)  # only one non-None

    def test_summary_contains_metrics(self):
        report = self._make_report()
        summary = report.summary()
        assert "faithfulness" in summary
        assert "answer_relevance" in summary

    def test_save_and_load(self, tmp_path):
        report = self._make_report()
        path = str(tmp_path / "report.json")
        report.save(path)
        import json
        with open(path) as f:
            data = json.load(f)
        assert "aggregate" in data
        assert "results" in data
        assert len(data["results"]) == 2
