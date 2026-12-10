"""
Unit tests for the 5-layer cache.

All Redis calls are mocked — no real Redis instance required.
Tests verify:
  - Correct key construction
  - Correct serialisation/deserialisation
  - Cache hit returns expected data
  - Cache miss returns None
  - Disabled cache (cfg.enabled=False) skips Redis entirely
  - Cosine similarity threshold logic in semantic cache
"""

from __future__ import annotations

import base64
import json
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

# ── helpers ──────────────────────────────────────────────────────────────────

def _make_vec(values: list[float]) -> np.ndarray:
    return np.array(values, dtype=np.float32)


def _enc(vec: np.ndarray) -> str:
    return base64.b64encode(vec.tobytes()).decode()


# ── Exact cache ───────────────────────────────────────────────────────────────

class TestExactCache:
    @pytest.mark.asyncio
    async def test_cache_hit_returns_data(self):
        payload = json.dumps({"answer": "hello", "citations": [], "cached_at": "x"}).encode()
        mock_redis = AsyncMock()
        mock_redis.get.return_value = payload

        with patch("src.cache.exact_cache.get_redis", return_value=mock_redis):
            from src.cache.exact_cache import get_exact
            result = await get_exact("ws-1", "What is Redis?")

        assert result is not None
        assert result["answer"] == "hello"

    @pytest.mark.asyncio
    async def test_cache_miss_returns_none(self):
        mock_redis = AsyncMock()
        mock_redis.get.return_value = None

        with patch("src.cache.exact_cache.get_redis", return_value=mock_redis):
            from src.cache.exact_cache import get_exact
            result = await get_exact("ws-1", "What is Redis?")

        assert result is None

    @pytest.mark.asyncio
    async def test_set_calls_setex(self):
        mock_redis = AsyncMock()

        with patch("src.cache.exact_cache.get_redis", return_value=mock_redis):
            from src.cache.exact_cache import set_exact
            await set_exact("ws-1", "What is Redis?", "Redis is a cache.", [])

        mock_redis.setex.assert_called_once()
        args = mock_redis.setex.call_args[0]
        assert "ws-1" in args[0]  # key contains workspace_id
        assert args[1] == 3600    # default TTL

    @pytest.mark.asyncio
    async def test_normalised_query_hits_same_key(self):
        """'What is Redis?' and 'what is redis?' should hit the same key."""
        from src.cache.exact_cache import _key
        assert _key("ws", "What is Redis?") == _key("ws", "what is redis?")

    @pytest.mark.asyncio
    async def test_cache_disabled_returns_none(self):
        mock_redis = AsyncMock()

        with patch("src.cache.exact_cache.get_redis", return_value=mock_redis):
            with patch("src.cache.exact_cache.get_settings") as mock_cfg:
                mock_cfg.return_value.cache.enabled = False
                mock_cfg.return_value.cache.exact_enabled = True
                from src.cache.exact_cache import get_exact
                result = await get_exact("ws-1", "query")

        mock_redis.get.assert_not_called()
        assert result is None


# ── Embedding cache ───────────────────────────────────────────────────────────

class TestEmbeddingCache:
    @pytest.mark.asyncio
    async def test_hit_returns_array(self):
        vec = _make_vec([0.1, 0.2, 0.3])
        mock_redis = AsyncMock()
        mock_redis.get.return_value = vec.tobytes()

        with patch("src.cache.embedding_cache.get_redis", return_value=mock_redis):
            from src.cache.embedding_cache import get_embedding
            result = await get_embedding("hello world", dim=3)

        assert result is not None
        np.testing.assert_array_almost_equal(result, vec)

    @pytest.mark.asyncio
    async def test_dimension_mismatch_returns_none(self):
        vec = _make_vec([0.1, 0.2, 0.3])
        mock_redis = AsyncMock()
        mock_redis.get.return_value = vec.tobytes()

        with patch("src.cache.embedding_cache.get_redis", return_value=mock_redis):
            from src.cache.embedding_cache import get_embedding
            result = await get_embedding("hello world", dim=384)  # wrong dim

        assert result is None

    @pytest.mark.asyncio
    async def test_batch_returns_hits_only(self):
        vec_a = _make_vec([0.1] * 3)
        mock_redis = AsyncMock()
        mock_redis.mget.return_value = [vec_a.tobytes(), None]

        with patch("src.cache.embedding_cache.get_redis", return_value=mock_redis):
            from src.cache.embedding_cache import get_embeddings_batch
            result = await get_embeddings_batch(["text_a", "text_b"], dim=3)

        assert "text_a" in result
        assert "text_b" not in result

    @pytest.mark.asyncio
    async def test_batch_set_uses_pipeline(self):
        texts = ["a", "b"]
        embeddings = np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32)
        mock_pipe = AsyncMock()
        mock_redis = AsyncMock()
        # pipeline() is a sync call in redis[asyncio] — use MagicMock, not AsyncMock
        mock_redis.pipeline = MagicMock(return_value=mock_pipe)

        with patch("src.cache.embedding_cache.get_redis", return_value=mock_redis):
            from src.cache.embedding_cache import set_embeddings_batch
            await set_embeddings_batch(texts, embeddings)

        mock_pipe.execute.assert_called_once()
        assert mock_pipe.setex.call_count == 2


# ── Retrieval cache ───────────────────────────────────────────────────────────

class TestRetrievalCache:
    def _make_result(self):
        from src.core.schemas import RetrievalResult
        return RetrievalResult(
            chunk_id=uuid.uuid4(),
            document_id=uuid.uuid4(),
            workspace_id=uuid.uuid4(),
            document_version=1,
            text="sample chunk",
            dense_score=0.9,
            sparse_score=0.5,
            rrf_score=0.8,
            metadata={},
        )

    @pytest.mark.asyncio
    async def test_set_and_get_round_trip(self):
        stored = {}

        async def fake_setex(key, ttl, value):
            stored[key] = value

        async def fake_get(key):
            return stored.get(key)

        mock_redis = AsyncMock()
        mock_redis.setex.side_effect = fake_setex
        mock_redis.get.side_effect = fake_get

        with patch("src.cache.retrieval_cache.get_redis", return_value=mock_redis):
            from src.cache.retrieval_cache import get_retrieval, set_retrieval
            result = self._make_result()
            await set_retrieval("ws-1", "my query", "hybrid", [result])
            hit = await get_retrieval("ws-1", "my query", "hybrid")

        assert hit is not None
        assert len(hit) == 1
        assert hit[0]["text"] == "sample chunk"

    @pytest.mark.asyncio
    async def test_different_strategy_different_key(self):
        from src.cache.retrieval_cache import _key
        k1 = _key("ws", "query", "hybrid")
        k2 = _key("ws", "query", "dense")
        assert k1 != k2


# ── Semantic cache ────────────────────────────────────────────────────────────

class TestSemanticCache:
    def _unit_vec(self, angle_deg: float, dim: int = 4) -> np.ndarray:
        """Return a unit vector mostly pointing in `angle_deg` direction."""
        import math
        v = np.zeros(dim, dtype=np.float32)
        v[0] = math.cos(math.radians(angle_deg))
        v[1] = math.sin(math.radians(angle_deg))
        return v

    @pytest.mark.asyncio
    async def test_above_threshold_returns_hit(self):
        """Two vectors that are very close (angle 1°) should hit above 0.95."""
        vec_stored = self._unit_vec(0)
        vec_query = self._unit_vec(1)  # 1 degree apart → cosine ≈ 0.9998

        entry_id = "entry-1"
        entry_data = json.dumps({
            "embedding_b64": _enc(vec_stored),
            "answer": "cached answer",
            "citations": [],
        }).encode()

        mock_redis = AsyncMock()
        mock_redis.lrange.return_value = [entry_id.encode()]
        mock_redis.get.return_value = entry_data

        with patch("src.cache.semantic_cache.get_redis", return_value=mock_redis):
            from src.cache.semantic_cache import get_semantic
            result = await get_semantic("ws-1", vec_query)

        assert result is not None
        assert result["answer"] == "cached answer"

    @pytest.mark.asyncio
    async def test_below_threshold_returns_none(self):
        """Two vectors at 45° apart → cosine ≈ 0.707, below 0.95 threshold."""
        vec_stored = self._unit_vec(0)
        vec_query = self._unit_vec(45)

        entry_data = json.dumps({
            "embedding_b64": _enc(vec_stored),
            "answer": "cached answer",
            "citations": [],
        }).encode()

        mock_redis = AsyncMock()
        mock_redis.lrange.return_value = [b"entry-1"]
        mock_redis.get.return_value = entry_data

        with patch("src.cache.semantic_cache.get_redis", return_value=mock_redis):
            from src.cache.semantic_cache import get_semantic
            result = await get_semantic("ws-1", vec_query)

        assert result is None

    @pytest.mark.asyncio
    async def test_set_stores_entry_and_trims(self):
        mock_redis = AsyncMock()

        with patch("src.cache.semantic_cache.get_redis", return_value=mock_redis):
            from src.cache.semantic_cache import set_semantic
            await set_semantic("ws-1", self._unit_vec(0), "answer", [])

        mock_redis.setex.assert_called_once()
        mock_redis.rpush.assert_called_once()
        mock_redis.ltrim.assert_called_once()

    @pytest.mark.asyncio
    async def test_empty_index_returns_none(self):
        mock_redis = AsyncMock()
        mock_redis.lrange.return_value = []

        with patch("src.cache.semantic_cache.get_redis", return_value=mock_redis):
            from src.cache.semantic_cache import get_semantic
            result = await get_semantic("ws-1", self._unit_vec(0))

        assert result is None
