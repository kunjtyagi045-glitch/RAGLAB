"""
Unit tests for configuration management.
These tests run with no external services required.
"""

import pytest


def test_settings_loads_defaults():
    """Settings must load with sane defaults even with no .env file."""
    from src.core.config import get_settings

    s = get_settings()
    assert s.jwt_issuer == "raglab"
    assert s.jwt_audience == "raglab-api"
    assert s.redis_url.startswith("redis://")
    assert s.database_url.startswith("postgresql")


def test_yaml_embedding_config():
    """EmbeddingConfig must reflect config.yaml values."""
    from src.core.config import get_settings

    s = get_settings()
    assert s.embedding.model == "sentence-transformers/all-MiniLM-L6-v2"
    assert s.embedding.dimension == 384
    assert s.embedding.device == "cpu"


def test_yaml_chunking_config():
    from src.core.config import get_settings

    s = get_settings()
    assert s.chunking.strategy == "semantic"
    assert s.chunking.chunk_size_tokens == 200
    assert s.chunking.overlap_tokens == 30


def test_yaml_security_config():
    from src.core.config import get_settings

    s = get_settings()
    assert s.security.default_deny is True
    assert s.security.access_token_expire_minutes == 15


def test_yaml_retrieval_config():
    from src.core.config import get_settings

    s = get_settings()
    assert s.retrieval.strategy == "hybrid"
    assert s.retrieval.rrf_k == 60
    assert s.retrieval.dense_top_k == 20


def test_env_override(monkeypatch):
    """Environment variables must override config.yaml and defaults."""
    monkeypatch.setenv("REDIS_URL", "redis://custom-host:6380/1")
    # Clear lru_cache so a fresh Settings is created
    from src.core.config import get_settings
    get_settings.cache_clear()

    s = get_settings()
    assert s.redis_url == "redis://custom-host:6380/1"

    # Restore cache for subsequent tests
    get_settings.cache_clear()


def test_app_env_flag(monkeypatch):
    """is_development and is_production must reflect APP_ENV correctly."""
    from src.core.config import get_settings

    # Test with development
    monkeypatch.setenv("APP_ENV", "development")
    get_settings.cache_clear()
    s = get_settings()
    assert s.is_development is True
    assert s.is_production is False

    # Test with production
    monkeypatch.setenv("APP_ENV", "production")
    get_settings.cache_clear()
    s = get_settings()
    assert s.is_development is False
    assert s.is_production is True

    get_settings.cache_clear()
