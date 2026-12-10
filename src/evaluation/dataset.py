"""
Evaluation dataset types.

EvalSample — one question/answer/context tuple ready for scoring.
EvalDataset — a list of samples with I/O helpers.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class EvalSample:
    question: str
    answer: str
    contexts: list[str]           # retrieved chunk texts in rank order
    ground_truth: str | None = None  # reference answer (for recall / correctness)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.answer,
            "contexts": self.contexts,
            "ground_truth": self.ground_truth,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "EvalSample":
        return cls(
            question=d["question"],
            answer=d["answer"],
            contexts=d.get("contexts", []),
            ground_truth=d.get("ground_truth"),
            metadata=d.get("metadata", {}),
        )


@dataclass
class EvalDataset:
    samples: list[EvalSample] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.samples)

    def __iter__(self):
        return iter(self.samples)

    def add(self, sample: EvalSample) -> None:
        self.samples.append(sample)

    def to_jsonl(self, path: str | Path) -> None:
        with open(path, "w") as f:
            for s in self.samples:
                f.write(json.dumps(s.to_dict()) + "\n")

    @classmethod
    def from_jsonl(cls, path: str | Path) -> "EvalDataset":
        ds = cls()
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    ds.add(EvalSample.from_dict(json.loads(line)))
        return ds

    @classmethod
    def from_questions(cls, questions: list[str]) -> "EvalDataset":
        """Create a skeleton dataset from bare questions (fill answer/contexts later)."""
        ds = cls()
        for q in questions:
            ds.add(EvalSample(question=q, answer="", contexts=[]))
        return ds
