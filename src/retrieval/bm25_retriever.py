"""
Per-workspace BM25 sparse retrieval index.

Design:
  - One BM25Okapi index per workspace, persisted as a pickle file at
    {bm25_dir}/{workspace_id}.pkl
  - The companion {workspace_id}_ids.json stores the ordered chunk_id list
    so position → chunk_id lookups are fast.
  - Index is rebuilt synchronously (in a thread pool) after any document
    is indexed — called by the indexing pipeline.
  - BM25 search is CPU-bound and runs via asyncio.to_thread.

Tokenization: lowercase + whitespace split.
For Phase 6 this is sufficient; Phase 8+ can swap in a proper tokenizer.
"""

from __future__ import annotations

import asyncio
import json
import pickle
import threading
from pathlib import Path
from typing import NamedTuple

from src.core.exceptions import IndexingError
from src.utils.logger import get_logger

logger = get_logger(__name__)

_registry: dict[str, "BM25WorkspaceIndex"] = {}
_registry_lock = threading.Lock()


def _tokenize(text: str) -> list[str]:
    return text.lower().split()


class BM25SearchResult(NamedTuple):
    chunk_id: str
    score: float
    rank: int


class BM25WorkspaceIndex:
    def __init__(self, workspace_id: str, index_dir: Path) -> None:
        self.workspace_id = workspace_id
        self.index_dir = index_dir
        self._lock = asyncio.Lock()
        self._bm25 = None
        self._chunk_ids: list[str] = []

    @property
    def _index_path(self) -> Path:
        return self.index_dir / f"{self.workspace_id}.pkl"

    @property
    def _ids_path(self) -> Path:
        return self.index_dir / f"{self.workspace_id}_ids.json"

    def _load(self) -> None:
        if self._bm25 is not None:
            return
        if self._index_path.exists() and self._ids_path.exists():
            with self._index_path.open("rb") as f:
                self._bm25 = pickle.load(f)
            with self._ids_path.open() as f:
                self._chunk_ids = json.load(f)
            logger.info("bm25_index_loaded", workspace_id=self.workspace_id,
                        docs=len(self._chunk_ids))

    def _save(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        with self._index_path.open("wb") as f:
            pickle.dump(self._bm25, f)
        with self._ids_path.open("w") as f:
            json.dump(self._chunk_ids, f)

    def _rebuild_sync(self, chunk_ids: list[str], texts: list[str]) -> None:
        try:
            from rank_bm25 import BM25Okapi
        except ImportError as exc:
            raise IndexingError("rank-bm25 is not installed.") from exc

        tokenized = [_tokenize(t) for t in texts]
        self._bm25 = BM25Okapi(tokenized)
        self._chunk_ids = list(chunk_ids)
        self._save()
        logger.info("bm25_index_rebuilt", workspace_id=self.workspace_id,
                    docs=len(chunk_ids))

    def _search_sync(self, query: str, top_k: int) -> list[BM25SearchResult]:
        self._load()
        if self._bm25 is None or not self._chunk_ids:
            return []

        scores = self._bm25.get_scores(_tokenize(query))
        # Get top_k indices sorted by descending score
        indexed = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        results: list[BM25SearchResult] = []
        for rank, (pos, score) in enumerate(indexed[:top_k]):
            if score <= 0:
                break
            if pos < len(self._chunk_ids):
                results.append(BM25SearchResult(
                    chunk_id=self._chunk_ids[pos],
                    score=float(score),
                    rank=rank + 1,
                ))
        return results

    async def rebuild(self, chunk_ids: list[str], texts: list[str]) -> None:
        async with self._lock:
            await asyncio.to_thread(self._rebuild_sync, chunk_ids, texts)

    async def search(self, query: str, top_k: int = 20) -> list[BM25SearchResult]:
        return await asyncio.to_thread(self._search_sync, query, top_k)

    @property
    def total_docs(self) -> int:
        self._load()
        return len(self._chunk_ids)


def get_bm25_index(workspace_id: str, index_dir: Path) -> BM25WorkspaceIndex:
    with _registry_lock:
        if workspace_id not in _registry:
            _registry[workspace_id] = BM25WorkspaceIndex(workspace_id, index_dir)
        return _registry[workspace_id]


def evict_bm25_index(workspace_id: str) -> None:
    with _registry_lock:
        _registry.pop(workspace_id, None)
