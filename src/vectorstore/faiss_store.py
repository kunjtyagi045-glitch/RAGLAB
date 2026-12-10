"""
Per-workspace FAISS index.

Design:
  - One IndexFlatIP (exact cosine via inner product on L2-normalised vectors)
    per workspace, stored at {index_dir}/{workspace_id}.index
  - A companion JSON mapping file {workspace_id}_mapping.json stores the
    ordered list of chunk UUIDs so we can convert FAISS int positions back
    to chunk IDs without a DB round-trip on every search.
  - All mutations (add) are protected by a per-workspace asyncio.Lock.
  - CPU-bound FAISS calls run in a thread pool via asyncio.to_thread.

FAISS does not support in-place deletion. When a document is soft-deleted,
its vectors remain in the index but the VectorIDMapping rows are removed,
so search results for those positions are filtered out in vector_store_service.
A full rebuild is triggered by the index manager when the deleted ratio
exceeds a configurable threshold (Phase 8+).
"""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from typing import NamedTuple

import numpy as np

from src.core.exceptions import IndexingError
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Global registry: workspace_id → FAISSWorkspaceIndex
_registry: dict[str, "FAISSWorkspaceIndex"] = {}
_registry_lock = threading.Lock()


class SearchResult(NamedTuple):
    position: int      # FAISS int position (index in the flat vector list)
    score: float       # inner-product score (cosine similarity for normalised vecs)
    chunk_id: str      # resolved from mapping file


class FAISSWorkspaceIndex:
    """Thread-safe FAISS index for one workspace."""

    def __init__(self, workspace_id: str, dimension: int, index_dir: Path) -> None:
        self.workspace_id = workspace_id
        self.dimension = dimension
        self.index_dir = index_dir
        self._lock = asyncio.Lock()
        self._index = None           # faiss.Index, loaded lazily
        self._chunk_ids: list[str] = []  # position → chunk_uuid

    # ── Paths ──────────────────────────────────────────────────────────────────

    @property
    def _index_path(self) -> Path:
        return self.index_dir / f"{self.workspace_id}.index"

    @property
    def _mapping_path(self) -> Path:
        return self.index_dir / f"{self.workspace_id}_mapping.json"

    # ── Load / create ──────────────────────────────────────────────────────────

    def _ensure_loaded(self) -> None:
        """Load index + mapping from disk, or create a new flat index."""
        if self._index is not None:
            return
        try:
            import faiss
        except ImportError as exc:
            raise IndexingError("faiss-cpu is not installed.") from exc

        if self._index_path.exists() and self._mapping_path.exists():
            self._index = faiss.read_index(str(self._index_path))
            with self._mapping_path.open() as f:
                self._chunk_ids = json.load(f)
            logger.info(
                "faiss_index_loaded",
                workspace_id=self.workspace_id,
                vectors=self._index.ntotal,
            )
        else:
            self._index = faiss.IndexFlatIP(self.dimension)
            self._chunk_ids = []
            logger.info(
                "faiss_index_created",
                workspace_id=self.workspace_id,
                dimension=self.dimension,
            )

    def _save(self) -> None:
        import faiss
        self.index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(self._index_path))
        with self._mapping_path.open("w") as f:
            json.dump(self._chunk_ids, f)

    # ── Public API (async wrappers) ────────────────────────────────────────────

    async def add(self, chunk_ids: list[str], embeddings: np.ndarray) -> list[int]:
        """
        Add vectors to the index.
        Returns the list of FAISS positions (int) assigned to each chunk.
        embeddings must be float32, L2-normalised, shape (n, dimension).
        """
        async with self._lock:
            return await asyncio.to_thread(self._add_sync, chunk_ids, embeddings)

    def _add_sync(self, chunk_ids: list[str], embeddings: np.ndarray) -> list[int]:
        self._ensure_loaded()
        if embeddings.dtype != np.float32:
            embeddings = embeddings.astype(np.float32)
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)

        start_pos = self._index.ntotal
        self._index.add(embeddings)
        positions = list(range(start_pos, start_pos + len(chunk_ids)))
        self._chunk_ids.extend(chunk_ids)
        self._save()
        return positions

    async def search(
        self,
        query: np.ndarray,
        top_k: int = 10,
    ) -> list[SearchResult]:
        """
        Search for top_k nearest vectors.
        Returns SearchResult list sorted by descending score.
        """
        return await asyncio.to_thread(self._search_sync, query, top_k)

    def _search_sync(self, query: np.ndarray, top_k: int) -> list[SearchResult]:
        self._ensure_loaded()
        if self._index.ntotal == 0:
            return []

        q = query.astype(np.float32).reshape(1, -1)
        k = min(top_k, self._index.ntotal)
        scores, positions = self._index.search(q, k)

        results: list[SearchResult] = []
        for pos, score in zip(positions[0], scores[0]):
            if pos < 0 or pos >= len(self._chunk_ids):
                continue
            results.append(SearchResult(
                position=int(pos),
                score=float(score),
                chunk_id=self._chunk_ids[int(pos)],
            ))
        return results

    async def rebuild(self, chunk_ids: list[str], embeddings: np.ndarray) -> None:
        """Replace the entire index (used after bulk deletion)."""
        async with self._lock:
            await asyncio.to_thread(self._rebuild_sync, chunk_ids, embeddings)

    def _rebuild_sync(self, chunk_ids: list[str], embeddings: np.ndarray) -> None:
        import faiss
        self._index = faiss.IndexFlatIP(self.dimension)
        self._chunk_ids = []
        if len(chunk_ids) > 0:
            self._add_sync(chunk_ids, embeddings)
        else:
            self._save()
        logger.info(
            "faiss_index_rebuilt",
            workspace_id=self.workspace_id,
            vectors=len(chunk_ids),
        )

    @property
    def total_vectors(self) -> int:
        self._ensure_loaded()
        return self._index.ntotal if self._index else 0


# ── Registry ──────────────────────────────────────────────────────────────────

def get_faiss_index(workspace_id: str, dimension: int, index_dir: Path) -> FAISSWorkspaceIndex:
    """Return (or create) the cached FAISS index for this workspace."""
    with _registry_lock:
        if workspace_id not in _registry:
            _registry[workspace_id] = FAISSWorkspaceIndex(workspace_id, dimension, index_dir)
        return _registry[workspace_id]


def evict_faiss_index(workspace_id: str) -> None:
    """Remove a workspace index from the in-memory registry (e.g. after rebuild)."""
    with _registry_lock:
        _registry.pop(workspace_id, None)
