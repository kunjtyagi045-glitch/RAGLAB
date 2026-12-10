"""
Centralized configuration management.

Loading order (later overrides earlier):
  1. config.yaml  — non-secret defaults
  2. .env / environment variables — secrets and env-specific overrides

We use Pydantic Settings for env-var parsing and plain PyYAML for config.yaml.
The two are merged into a single Settings object at startup.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


# ── Path helpers ──────────────────────────────────────────────────────────────

_ROOT = Path(__file__).resolve().parents[2]  # project root


def _load_yaml() -> dict:
    yaml_path = _ROOT / "config.yaml"
    if not yaml_path.exists():
        return {}
    with open(yaml_path) as f:
        return yaml.safe_load(f) or {}


# ── Sub-configs (plain dataclasses-style, used for structured access) ─────────

class EmbeddingConfig:
    def __init__(self, d: dict) -> None:
        self.model: str = d.get("model", "sentence-transformers/all-MiniLM-L6-v2")
        self.device: str = d.get("device", "cpu")
        self.batch_size: int = d.get("batch_size", 32)
        self.dimension: int = d.get("dimension", 384)
        self.normalize: bool = d.get("normalize", True)


class ChunkingConfig:
    def __init__(self, d: dict) -> None:
        self.strategy: str = d.get("strategy", "recursive")
        self.chunk_size_tokens: int = d.get("chunk_size_tokens", 200)
        self.overlap_tokens: int = d.get("overlap_tokens", 30)
        self.semantic_breakpoint_percentile: int = d.get("semantic_breakpoint_percentile", 95)
        # Character-based sizes used by chunkers (1 token ≈ 4 chars)
        self.chunk_size: int = d.get("chunk_size", 1000)
        self.chunk_overlap: int = d.get("chunk_overlap", 200)
        self.min_chunk_size: int = d.get("min_chunk_size", 100)


class VectorStoreConfig:
    def __init__(self, d: dict) -> None:
        self.provider: str = d.get("provider", "chromadb")
        self.persist_directory: str = d.get("persist_directory", "./data/chroma")


class FAISSConfig:
    def __init__(self, d: dict) -> None:
        self.index_type: str = d.get("index_type", "flat")
        self.metric: str = d.get("metric", "cosine")
        self.index_directory: str = d.get("index_directory", "./data/faiss")
        self.ivf_nlist: int = d.get("ivf_nlist", 100)
        self.hnsw_m: int = d.get("hnsw_m", 16)


class BM25Config:
    def __init__(self, d: dict) -> None:
        self.k1: float = d.get("k1", 1.5)
        self.b: float = d.get("b", 0.75)
        self.index_directory: str = d.get("index_directory", "./data/bm25")


class RetrievalConfig:
    def __init__(self, d: dict) -> None:
        self.strategy: str = d.get("strategy", "hybrid")
        self.dense_top_k: int = d.get("dense_top_k", 20)
        self.sparse_top_k: int = d.get("sparse_top_k", 20)
        self.rrf_k: int = d.get("rrf_k", 60)


class RerankingConfig:
    def __init__(self, d: dict) -> None:
        self.enabled: bool = d.get("enabled", True)
        self.model: str = d.get("model", "cross-encoder/ms-marco-MiniLM-L6-v2")
        self.top_k: int = d.get("top_k", 5)
        self.batch_size: int = d.get("batch_size", 16)


class QueryConfig:
    def __init__(self, d: dict) -> None:
        self.execution_mode: str = d.get("execution_mode", "automatic")
        self.rewriting_enabled: bool = d.get("rewriting_enabled", True)
        self.decomposition_enabled: bool = d.get("decomposition_enabled", True)
        self.multi_query_enabled: bool = d.get("multi_query_enabled", True)
        self.multi_hop_enabled: bool = d.get("multi_hop_enabled", True)
        self.max_subquestions: int = d.get("max_subquestions", 6)
        self.max_query_variations: int = d.get("max_query_variations", 3)
        self.max_hops: int = d.get("max_hops", 3)
        self.max_retrieval_retries: int = d.get("max_retrieval_retries", 2)
        self.max_concurrency: int = d.get("max_concurrency", 4)


class LLMConfig:
    def __init__(self, d: dict) -> None:
        self.provider: str = d.get("provider", "deepseek")
        self.temperature: float = d.get("temperature", 0.1)
        self.max_output_tokens: int = d.get("max_output_tokens", 2048)
        self.timeout_seconds: int = d.get("timeout_seconds", 60)
        self.max_retries: int = d.get("max_retries", 2)


class CacheConfig:
    def __init__(self, d: dict) -> None:
        self.enabled: bool = d.get("enabled", True)
        self.exact_enabled: bool = d.get("exact_enabled", True)
        self.semantic_enabled: bool = d.get("semantic_enabled", True)
        self.embedding_enabled: bool = d.get("embedding_enabled", True)
        self.retrieval_enabled: bool = d.get("retrieval_enabled", True)
        self.subquery_enabled: bool = d.get("subquery_enabled", True)
        self.semantic_threshold: float = d.get("semantic_threshold", 0.95)
        self.exact_ttl_seconds: int = d.get("exact_ttl_seconds", 3600)
        self.semantic_ttl_seconds: int = d.get("semantic_ttl_seconds", 3600)
        self.embedding_ttl_seconds: int = d.get("embedding_ttl_seconds", 86400)
        self.retrieval_ttl_seconds: int = d.get("retrieval_ttl_seconds", 1800)
        self.subquery_ttl_seconds: int = d.get("subquery_ttl_seconds", 1800)
        self.max_semantic_entries: int = d.get("max_semantic_entries", 1000)


class MemoryConfig:
    def __init__(self, d: dict) -> None:
        self.enabled: bool = d.get("enabled", True)
        self.max_messages: int = d.get("max_messages", 10)
        self.ttl_seconds: int = d.get("ttl_seconds", 86400)


class SecurityConfig:
    def __init__(self, d: dict) -> None:
        self.default_deny: bool = d.get("default_deny", True)
        self.workspace_isolation: bool = d.get("workspace_isolation", True)
        self.strict_retrieval_filtering: bool = d.get("strict_retrieval_filtering", True)
        self.max_upload_size_mb: int = d.get("max_upload_size_mb", 25)
        self.access_token_expire_minutes: int = d.get("access_token_expire_minutes", 15)
        self.refresh_token_expire_days: int = d.get("refresh_token_expire_days", 7)
        self.max_login_attempts: int = d.get("max_login_attempts", 5)
        self.login_lockout_seconds: int = d.get("login_lockout_seconds", 300)


class LoggingConfig:
    def __init__(self, d: dict) -> None:
        self.level: str = d.get("level", "INFO")
        self.format: str = d.get("format", "json")


# ── Main settings (Pydantic + env vars) ───────────────────────────────────────

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # App
    app_env: Literal["development", "production", "test"] = "development"

    # Database
    database_url: str = Field(
        default="postgresql+asyncpg://raglab:raglab_password@localhost:5432/raglab",
    )

    # Redis
    redis_url: str = Field(default="redis://localhost:6379/0")

    # JWT
    jwt_secret_key: str = Field(default="CHANGE_ME_BEFORE_PRODUCTION")
    jwt_issuer: str = "raglab"
    jwt_audience: str = "raglab-api"

    # LLM
    llm_provider: str = "deepseek"
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-chat"
    openai_api_key: str = ""
    google_api_key: str = ""
    anthropic_api_key: str = ""
    ollama_base_url: str = "http://localhost:11434"

    # Storage
    chroma_persist_directory: str = "./data/chroma"
    faiss_index_directory: str = "./data/faiss"
    bm25_index_directory: str = "./data/bm25"
    upload_directory: str = "./data/raw"

    @field_validator("jwt_secret_key")
    @classmethod
    def warn_weak_secret(cls, v: str) -> str:
        if v == "CHANGE_ME_BEFORE_PRODUCTION":
            import warnings
            warnings.warn(
                "JWT_SECRET_KEY is using the insecure default. Set a strong secret in .env.",
                stacklevel=2,
            )
        return v

    # ── Structured sub-configs loaded from config.yaml ────────────────────────

    @property
    def embedding(self) -> EmbeddingConfig:
        return EmbeddingConfig(_yaml_data().get("embedding", {}))

    @property
    def chunking(self) -> ChunkingConfig:
        return ChunkingConfig(_yaml_data().get("chunking", {}))

    @property
    def vector_store(self) -> VectorStoreConfig:
        return VectorStoreConfig(_yaml_data().get("vector_store", {}))

    @property
    def faiss(self) -> FAISSConfig:
        return FAISSConfig(_yaml_data().get("faiss", {}))

    @property
    def bm25(self) -> BM25Config:
        return BM25Config(_yaml_data().get("bm25", {}))

    @property
    def retrieval(self) -> RetrievalConfig:
        return RetrievalConfig(_yaml_data().get("retrieval", {}))

    @property
    def reranking(self) -> RerankingConfig:
        return RerankingConfig(_yaml_data().get("reranking", {}))

    @property
    def query(self) -> QueryConfig:
        return QueryConfig(_yaml_data().get("query", {}))

    @property
    def llm(self) -> LLMConfig:
        return LLMConfig(_yaml_data().get("llm", {}))

    @property
    def cache(self) -> CacheConfig:
        return CacheConfig(_yaml_data().get("cache", {}))

    @property
    def memory(self) -> MemoryConfig:
        return MemoryConfig(_yaml_data().get("memory", {}))

    @property
    def security(self) -> SecurityConfig:
        return SecurityConfig(_yaml_data().get("security", {}))

    @property
    def logging(self) -> LoggingConfig:
        return LoggingConfig(_yaml_data().get("logging", {}))

    @property
    def is_development(self) -> bool:
        return self.app_env == "development"

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"

    @property
    def is_testing(self) -> bool:
        return self.app_env == "test"


@lru_cache
def _yaml_data() -> dict:
    """Load config.yaml once and cache it for the process lifetime."""
    return _load_yaml()


@lru_cache
def get_settings() -> Settings:
    """Return the singleton Settings instance. Import this everywhere."""
    return Settings()
