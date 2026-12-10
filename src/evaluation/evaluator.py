"""
RAG Evaluator — orchestrates all metrics on a dataset.

Usage:
    evaluator = RAGEvaluator(metrics=["faithfulness", "answer_relevance", "context_precision"])
    report = await evaluator.evaluate(dataset)
    print(report.summary())
    report.save("eval_results.json")

Metrics run concurrently per sample; samples run sequentially to avoid
hammering the LLM rate limits.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Literal

from src.evaluation.dataset import EvalDataset, EvalSample
from src.utils.logger import get_logger

logger = get_logger(__name__)

MetricName = Literal[
    "faithfulness",
    "answer_relevance",
    "context_precision",
    "context_recall",
    "answer_correctness",
]

ALL_METRICS: list[MetricName] = [
    "faithfulness",
    "answer_relevance",
    "context_precision",
    "context_recall",
    "answer_correctness",
]


@dataclass
class SampleResult:
    sample: EvalSample
    scores: dict[str, float | None] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict:
        return {
            "question": self.sample.question,
            "answer": self.sample.answer,
            "scores": self.scores,
            "error": self.error,
        }


@dataclass
class EvalReport:
    metric_names: list[str]
    results: list[SampleResult]
    elapsed_seconds: float = 0.0

    def aggregate(self) -> dict[str, float | None]:
        """Mean score per metric across all samples (excluding None)."""
        agg: dict[str, list[float]] = {m: [] for m in self.metric_names}
        for r in self.results:
            for m in self.metric_names:
                v = r.scores.get(m)
                if v is not None:
                    agg[m].append(v)
        return {
            m: (sum(vals) / len(vals) if vals else None)
            for m, vals in agg.items()
        }

    def summary(self) -> str:
        agg = self.aggregate()
        lines = [
            f"{'Metric':<24} {'Score':>7}",
            "-" * 32,
        ]
        for m, v in agg.items():
            val = f"{v:.4f}" if v is not None else "  n/a "
            lines.append(f"{m:<24} {val:>7}")
        lines.append("-" * 32)
        lines.append(f"Samples: {len(self.results)} | Time: {self.elapsed_seconds:.1f}s")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "aggregate": self.aggregate(),
            "results": [r.to_dict() for r in self.results],
            "elapsed_seconds": self.elapsed_seconds,
        }

    def save(self, path: str) -> None:
        import json
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        logger.info("eval_report_saved", path=path)


class RAGEvaluator:
    def __init__(self, metrics: list[MetricName] | None = None) -> None:
        self.metrics: list[MetricName] = metrics or ALL_METRICS

    async def _score_sample(self, sample: EvalSample) -> SampleResult:
        from src.evaluation.metrics.faithfulness import faithfulness
        from src.evaluation.metrics.answer_relevance import answer_relevance
        from src.evaluation.metrics.context_precision import context_precision
        from src.evaluation.metrics.context_recall import context_recall
        from src.evaluation.metrics.answer_correctness import answer_correctness

        metric_fns = {
            "faithfulness": lambda: faithfulness(sample.answer, sample.contexts),
            "answer_relevance": lambda: answer_relevance(sample.question, sample.answer),
            "context_precision": lambda: context_precision(sample.question, sample.contexts),
            "context_recall": lambda: context_recall(sample.ground_truth, sample.contexts),
            "answer_correctness": lambda: answer_correctness(sample.answer, sample.ground_truth),
        }

        tasks = {m: metric_fns[m]() for m in self.metrics if m in metric_fns}
        results_raw = await asyncio.gather(*tasks.values(), return_exceptions=True)

        scores: dict[str, float | None] = {}
        for metric_name, result in zip(tasks.keys(), results_raw):
            if isinstance(result, Exception):
                logger.warning("metric_error", metric=metric_name, error=str(result))
                scores[metric_name] = None
            else:
                scores[metric_name] = result  # type: ignore[assignment]

        return SampleResult(sample=sample, scores=scores)

    async def evaluate(self, dataset: EvalDataset) -> EvalReport:
        logger.info(
            "eval_start",
            samples=len(dataset),
            metrics=self.metrics,
        )
        t0 = time.monotonic()
        results: list[SampleResult] = []

        for i, sample in enumerate(dataset):
            logger.info("eval_sample", index=i + 1, total=len(dataset))
            result = await self._score_sample(sample)
            results.append(result)

        elapsed = time.monotonic() - t0
        report = EvalReport(
            metric_names=list(self.metrics),
            results=results,
            elapsed_seconds=elapsed,
        )
        logger.info("eval_complete", elapsed=round(elapsed, 1))
        return report
