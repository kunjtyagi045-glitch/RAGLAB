"""
Per-workspace ChromaDB collection.

Role in the system:
  - Persistent storage of vectors + metadata (survives restarts)
  - Metadata-filtered retrieval (by document_id, source_type, etc.)
  - Secondary search path when FAISS is unavailable or rebuilding

Each workspace gets one collection named "ws_{workspace_id}".
ChromaDB client is a singleton — one persistent client for the whole app.

Tokenizers constraint: chromadb 0.5.x caps tokenizers<=0.20.3,
which is why requirements pin transformers<4.46.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np

from src.core.exceptions import IndexingError
from src.utils.logger import get_logger

logger = get_logger(__name__)

_client_lock = threading.Lock()
_chroma_client: Any = None  # chromadb.PersistentClient


def _get_client(persist_dir: Path) -> Any:
    global _chroma_client
    if _chroma_client is not None:
        return _chroma_client
    with _client_lock:
        if _chroma_client is not None:
            return _chroma_client
        try:
            import chromadb
        except ImportError as exc:
            raise IndexingError("chromadb is not installed.") from exc
        persist_dir.mkdir(parents=True, exist_ok=True)
        _chroma_client = chromadb.PersistentClient(path=str(persist_dir))
        logger.info("chromadb_client_created", persist_dir=str(persist_dir))
    return _chroma_client


class ChromaWorkspaceCollection:
    """Wrapper around one ChromaDB collection for a workspace."""

    def __init__(self, workspace_id: str, persist_dir: Path) -> None:
        self.workspace_id = workspace_id
        self.persist_dir = persist_dir
        self._collection_name = f"ws_{workspace_id.replace('-', '_')}"

    def _collection(self):
        client = _get_client(self.persist_dir)
        return client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add(
        self,
        chunk_ids: list[str],
        embeddings: np.ndarray,
        texts: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        """Add chunks to the collection (upsert — safe to call twice)."""
        col = self._collection()
        col.upsert(
            ids=chunk_ids,
            embeddings=embeddings.tolist(),
            documents=texts,
            metadatas=metadatas,
        )

    def query(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10,
        where: dict | None = None,
    ) -> list[dict[str, Any]]:
        """
        Query the collection for the top_k most similar chunks.
        Returns list of dicts with keys: id, document, metadata, distance.
        where: ChromaDB metadata filter, e.g. {"document_id": {"$in": [...]}}
        """
        col = self._collection()
        kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding.tolist()],
            "n_results": min(top_k, col.count() or 1),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        results = col.query(**kwargs)
        output: list[dict[str, Any]] = []
        for i, chunk_id in enumerate(results["ids"][0]):
            output.append({
                "id": chunk_id,
                "document": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i],
            })
        return output

    def delete(self, chunk_ids: list[str]) -> None:
        """Remove chunks from the collection."""
        if not chunk_ids:
            return
        self._collection().delete(ids=chunk_ids)

    def count(self) -> int:
        return self._collection().count()


# ── Factory ───────────────────────────────────────────────────────────────────

def get_chroma_collection(workspace_id: str, persist_dir: Path) -> ChromaWorkspaceCollection:
    return ChromaWorkspaceCollection(workspace_id, persist_dir)
