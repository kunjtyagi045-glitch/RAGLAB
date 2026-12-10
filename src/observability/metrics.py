"""
Prometheus-compatible metrics for RAGLab.

All counters, histograms, and gauges are defined here as module-level
singletons so they are registered once and reused everywhere.

Exposed at GET /metrics via prometheus_client's WSGI app adapter.
"""

from __future__ import annotations

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

# ── HTTP ──────────────────────────────────────────────────────────────────────

http_requests_total = Counter(
    "raglab_http_requests_total",
    "Total HTTP requests",
    ["method", "endpoint", "status_code"],
)

http_request_duration_seconds = Histogram(
    "raglab_http_request_duration_seconds",
    "HTTP request latency in seconds",
    ["method", "endpoint"],
    buckets=[0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0],
)

# ── Retrieval ─────────────────────────────────────────────────────────────────

retrieval_latency_seconds = Histogram(
    "raglab_retrieval_latency_seconds",
    "End-to-end retrieval latency (FAISS + BM25 + RRF + reranking)",
    ["strategy"],
    buckets=[0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0],
)

faiss_search_latency_seconds = Histogram(
    "raglab_faiss_search_latency_seconds",
    "FAISS dense search latency",
    buckets=[0.005, 0.01, 0.025, 0.05, 0.1, 0.25],
)

bm25_search_latency_seconds = Histogram(
    "raglab_bm25_search_latency_seconds",
    "BM25 sparse search latency",
    buckets=[0.005, 0.01, 0.025, 0.05, 0.1, 0.25],
)

reranking_latency_seconds = Histogram(
    "raglab_reranking_latency_seconds",
    "Cross-encoder reranking latency",
    buckets=[0.05, 0.1, 0.25, 0.5, 1.0],
)

# ── LLM ───────────────────────────────────────────────────────────────────────

llm_requests_total = Counter(
    "raglab_llm_requests_total",
    "Total LLM API calls",
    ["provider", "status"],
)

llm_tokens_used_total = Counter(
    "raglab_llm_tokens_used_total",
    "Total tokens consumed from LLM providers",
    ["provider", "direction"],   # direction: input | output
)

llm_latency_seconds = Histogram(
    "raglab_llm_latency_seconds",
    "LLM request latency including time-to-first-token",
    ["provider"],
    buckets=[0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0],
)

# ── Cache ─────────────────────────────────────────────────────────────────────

cache_hits_total = Counter(
    "raglab_cache_hits_total",
    "Cache hits",
    ["layer"],   # exact | semantic | embedding | retrieval | subquery
)

cache_misses_total = Counter(
    "raglab_cache_misses_total",
    "Cache misses",
    ["layer"],
)

# ── Ingestion ─────────────────────────────────────────────────────────────────

documents_ingested_total = Counter(
    "raglab_documents_ingested_total",
    "Total documents successfully ingested",
    ["source_type"],
)

ingestion_errors_total = Counter(
    "raglab_ingestion_errors_total",
    "Total ingestion failures",
    ["reason"],
)

# ── Active state ──────────────────────────────────────────────────────────────

active_conversations = Gauge(
    "raglab_active_conversations",
    "Number of active conversation sessions",
)

indexed_chunks_total = Gauge(
    "raglab_indexed_chunks_total",
    "Total number of chunks in the active FAISS index",
    ["workspace_id"],
)


# ── Endpoint ──────────────────────────────────────────────────────────────────

def metrics_response() -> tuple[bytes, str]:
    """Return (body, content_type) for the /metrics endpoint."""
    return generate_latest(), CONTENT_TYPE_LATEST
