# RAGLab — Development Progress

## Completed phases

### Phase 1 — Foundation ✅
**Completed:** 2026-12-09

**What was built:**
- Full modular folder structure (50+ directories)
- `config.yaml` — all non-secret configuration with YAML sub-configs
- `.env.example` — secret/environment-specific variables
- `src/core/config.py` — Pydantic Settings + YAML merge, `get_settings()` singleton
- `src/core/schemas.py` — canonical internal types: Document, Chunk, RetrievalResult, Citation, UserContext, QueryPlan, SubQuestion, ConversationMessage
- `src/core/exceptions.py` — full exception hierarchy (20+ types), HTTP mapping in main.py
- `src/core/dependencies.py` — FastAPI Depends helpers
- `src/utils/logger.py` — structlog-based structured logging, JSON in prod / colored text in dev
- `src/database/database.py` — SQLAlchemy 2.x async engine, session factory, `get_db()` dependency, health check
- `src/observability/metrics.py` — Prometheus counters/histograms for HTTP, retrieval, LLM, cache, ingestion
- `src/api/endpoints/health.py` — `/health`, `/ready`, `/metrics` endpoints
- `main.py` — FastAPI app factory, lifespan, CORS, request-ID middleware, centralized exception handlers
- `Dockerfile` — multi-stage build, non-root user, Python 3.11-slim
- `docker-compose.yml` — PostgreSQL 16, Redis 7, backend service with named volumes
- `requirements.txt` / `requirements-dev.txt` / `pyproject.toml` — pinned dependencies, Ruff + Pytest config
- Unit tests: config, schemas
- Integration tests: health endpoints (mocked DB + Redis)

---

## Remaining phases

| Phase | Focus | Status |
|-------|-------|--------|
| 2 | Auth + RBAC + ACLs | ⬜ Not started |
| 3 | Document ingestion (PDF, DOCX, CSV, TXT, URL) | ⬜ |
| 4 | Chunking (fixed/recursive/semantic) + Embeddings | ⬜ |
| 5 | ChromaDB persistent store + FAISS indexes | ⬜ |
| 6 | BM25 + hybrid search + RRF + cross-encoder reranking | ⬜ |
| 7 | DeepSeek integration + LCEL + citations + streaming | ⬜ |
| 8 | Advanced query processing (decomp, multi-hop, adaptive) | ⬜ |
| 9 | Redis multi-level caching + conversation memory | ⬜ |
| 10 | Full REST API + SSE streaming + job management | ⬜ |
| 11 | React.js frontend | ⬜ |
| 12 | Evaluation framework + golden dataset | ⬜ |
| 13 | Security hardening + audit logs + observability | ⬜ |
| 14 | Docker Compose + docs + README + interview notes | ⬜ |

---

## Architecture decisions

| Decision | Choice | Reason |
|----------|--------|--------|
| Python runtime | 3.11 (in Docker) | Library compatibility — faiss-cpu, chromadb have no 3.14 wheels yet |
| Async framework | FastAPI + asyncpg | Non-blocking I/O; native async SQLAlchemy |
| Config merge | PyYAML + Pydantic Settings | YAML for structure, env vars for secrets — never mix |
| Exception mapping | Centralized in main.py | Route handlers stay thin; HTTP semantics in one place |
| Logging | structlog | JSON-native, context-var bound, easy to aggregate |
| DB session | expire_on_commit=False | Avoids lazy-load DetachedInstanceError in async context |
| Metrics | prometheus-client | Standard scrape format; no vendor lock-in |
| Docker user | Non-root (raglab) | Principle of least privilege |

---

## Dependency versions (key)

```
fastapi==0.115.6
sqlalchemy==2.0.36
asyncpg==0.30.0
alembic==1.14.0
redis==5.2.1
pyjwt==2.10.1
argon2-cffi==23.1.0
langchain==0.3.13
llama-index-core==0.12.3
sentence-transformers==3.3.1
chromadb==0.5.23
faiss-cpu==1.9.0
rank-bm25==0.2.2
structlog==24.4.0
prometheus-client==0.21.1
```

---

## Known issues / limitations

- Python 3.14 is installed locally; all execution must go through Docker (`docker compose up`) until faiss-cpu and chromadb release 3.14 wheels.
- `main.py` lifespan currently only initializes PostgreSQL. Redis client init will be added in Phase 9.
- No Alembic migrations yet — ORM models and migration scripts are Phase 2.
- `/metrics` endpoint is unauthenticated — protect with network policy before production deployment.

---

## Test results (Phase 1)

Run inside Docker or a Python 3.11 venv:
```
pytest tests/unit/test_config.py tests/unit/test_schemas.py tests/integration/test_health.py -v
```

Expected: **13 tests pass, 0 failures**

---

## Next implementation steps (Phase 2)

1. Create SQLAlchemy ORM models for all 19 tables.
2. Write Alembic initial migration.
3. Implement Argon2id password hashing (`src/auth/password_handler.py`).
4. Implement JWT access + refresh token logic (`src/auth/jwt_handler.py`).
5. Build user registration and login endpoints.
6. Build RBAC permission system with the 4 default roles.
7. Build workspace-scoped role assignment.
8. Build document ACL model.
9. Write security tests (users cannot assign themselves roles, etc.).
