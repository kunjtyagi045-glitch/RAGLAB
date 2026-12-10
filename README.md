# RAGLab

> A production-grade **Retrieval-Augmented Generation (RAG)** platform built from scratch — featuring hybrid retrieval, role-based access control, real-time streaming, and multi-workspace support.

---

## What is RAGLab?

RAGLab lets teams upload their documents (PDFs, Word files, URLs, CSVs) and ask natural language questions against them. Every answer is grounded in the actual documents with source references — no hallucinations, no guessing.

Each user gets a **role-aware AI assistant** that adapts its response format and depth based on their role in the workspace.

---

## Tech Stack

| Layer | Technologies |
|---|---|
| **Backend** | Python 3.11, FastAPI, PostgreSQL, Redis |
| **AI / ML** | DeepSeek API, Sentence Transformers (`all-MiniLM-L6-v2`) |
| **Vector Search** | FAISS (dense), BM25 (sparse), RRF Fusion |
| **Frontend** | React 18, TypeScript, Vite, TailwindCSS |
| **Infrastructure** | Docker, Docker Compose, Alembic |

---

## Key Features

### RAG Pipeline (Built from Scratch — No LangChain)
- **Hybrid Retrieval** — FAISS dense search + BM25 keyword search, fused via Reciprocal Rank Fusion (RRF)
- **Cross-Encoder Reranking** — Optional `cross-encoder/ms-marco-MiniLM-L-6-v2` reranker for precision
- **Redis Embedding Cache** — Avoid redundant model inference; cached by SHA-256 hash of text
- **SSE Streaming** — Real-time token-by-token streaming via Server-Sent Events
- **Source Citations** — Every response shows the exact document chunks used

### Authentication & Security
- **Two-Step JWT Auth** — Login → pre-auth token → workspace selection → scoped token
- **Token Rotation** — Refresh token families; full family revoked on reuse detection
- **SSRF Protection** — Blocks private IPs, AWS metadata endpoints on URL ingestion
- **Rate Limiting** — Per-IP login attempt throttling
- **Audit Logging** — Security events logged to `audit_logs` table

### Role-Based Access Control (RBAC)
- Four roles per workspace: **Admin**, **Manager**, **Employee**, **Guest**
- Granular permission system (20+ permission flags)
- **Role-Based LLM Personas** — Each role gets a different response format from the AI:
  - `Admin` → Comprehensive sections with technical details
  - `Manager` → Structured overview + action items
  - `Employee` → Short practical bullet points
  - `Guest` → 1-2 sentence summaries only
- **Permission versioning** — Token invalidated automatically on role change

### Document Ingestion
- **Supported formats** — PDF, DOCX, TXT, CSV, Markdown, Web URLs
- **Web Loader** — `trafilatura` for content extraction (handles news, blogs, documentation)
- **Deduplication** — SHA-256 content hashing prevents duplicate indexing
- **Chunking strategies** — Fixed, Recursive, Semantic chunkers (configurable via `config.yaml`)
- **ACL (Access Control List)** — Document-level access per user, enforced at retrieval time

### Multi-Workspace
- Users can belong to multiple workspaces with different roles in each
- Each workspace has isolated FAISS + BM25 indexes
- Workspace-scoped token ensures cross-workspace data isolation

---

## Architecture

### Document Ingestion Pipeline

```
  Document Input (PDF · DOCX · TXT · CSV · URL · Markdown)
        │
        ▼
  ┌─────────────┐    ┌──────────────┐
  │  SSRF Guard │    │ Deduplicator │   ← blocks private IPs / SHA-256 hash check
  └─────────────┘    └──────────────┘
        │
        ▼
  Loader  (trafilatura for URLs · PyPDF · python-docx · csv)
        │
        ▼
  Preprocessor  (clean · normalize · strip noise)
        │
        ▼
  Chunker  (Fixed | Recursive | Semantic — set in config.yaml)
        │
        ▼
  Embedding Model  (all-MiniLM-L6-v2 · 384-dim vectors)
        │
        ├──── Cache HIT? ──→  Redis Embedding Cache  ──→ skip compute
        │
        ▼
  ┌──────────────────┐    ┌──────────────────┐    ┌────────────────────┐
  │   FAISS Index    │    │   BM25 Index     │    │    PostgreSQL      │
  │  (dense vectors) │    │  (sparse tokens) │    │  documents/chunks  │
  │  per workspace   │    │  per workspace   │    │  vector_id_mapping │
  └──────────────────┘    └──────────────────┘    └────────────────────┘
        │
        ▼
  IngestionJob → status: completed
```

---

### Query & Retrieval Pipeline

```
  User Query  (JWT scoped token · workspace_id · role)
        │
        ▼
  Auth & RBAC Check  (permissions · allowed_document_ids via ACL)
        │
        ├──── Exact Cache HIT? ──→  Redis  ──→ return cached response instantly
        │
        ├──── Semantic Cache HIT? ──→  Redis  ──→ return similar cached response
        │
        ▼
  Query Rewriter  (rephrase for better retrieval)
        │
        ▼
  Query Embedding  (all-MiniLM-L6-v2)
        │
        ├──── Embedding Cache HIT? ──→  Redis  ──→ skip model inference
        │
        ▼
        │
        ├──────────────────────────┐
        │                          │
        ▼                          ▼
  FAISS Dense Search         BM25 Sparse Search
  (semantic similarity)      (keyword matching)
        │                          │
        └──────────┬───────────────┘
                   │
                   ▼
            RRF Fusion
       (Reciprocal Rank Fusion — merge + re-score)
                   │
                   ▼
        ACL Filter  (remove chunks user cannot access)
                   │
                   ▼
        Cross-Encoder Reranker  (optional · ms-marco-MiniLM-L-6-v2)
                   │
                   ▼
        Role-Based Prompt Builder
        ┌──────────┬──────────┬──────────┬──────────┐
        │  Admin   │ Manager  │ Employee │  Guest   │
        │ detailed │structured│  short  │ 1-2 sent │
        └──────────┴──────────┴──────────┴──────────┘
                   │
                   ▼
        DeepSeek LLM  (real-time SSE streaming)
                   │
                   ▼
        Response + Source Citations Panel
```

---

### Auth Flow

```
  Step 1: Login               Step 2: Select Workspace       Step 3: Use App
  ─────────────────           ────────────────────────       ──────────────────
  email + password      →     pre-auth token          →      scoped JWT token
                              + workspace_id                  role + permissions
                                                              resolved per request
```

---

### Storage Layer

```
  ┌──────────────────────────────────────────────────────────────────────┐
  │                         Storage Overview                             │
  ├──────────────┬───────────────┬───────────────┬────────────────────── ┤
  │  PostgreSQL  │     FAISS     │     BM25      │        Redis          │
  ├──────────────┼───────────────┼───────────────┼───────────────────────┤
  │ users        │ dense vectors │ sparse tokens │ embedding cache       │
  │ workspaces   │ per workspace │ per workspace │ exact query cache     │
  │ roles        │ Docker volume │ Docker volume │ semantic query cache  │
  │ documents    │ persisted     │ pickled files │ retrieval cache       │
  │ chunks       │               │               │                       │
  │ refresh_tokens│              │               │                       │
  │ audit_logs   │               │               │                       │
  └──────────────┴───────────────┴───────────────┴───────────────────────┘
```

---

## Getting Started

### Prerequisites

- Docker & Docker Compose
- DeepSeek API key (free tier available at [platform.deepseek.com](https://platform.deepseek.com))

### Setup

**1. Clone the repository**
```bash
git clone https://github.com/kunjtyagi045-glitch/RAGLAB.git
cd RAGLAB
```

**2. Create `.env` file**
```env
SECRET_KEY=your-secret-key-here
DEEPSEEK_API_KEY=your-deepseek-api-key
UPLOAD_DIR=/app/data/raw
```

> Generate a strong secret key: `python -c "import secrets; print(secrets.token_hex(32))"`

**3. Start all services**
```bash
docker compose up --build
```

**4. Seed initial admin user**
```bash
docker compose exec backend python scripts/seed_admin.py
```

**5. Access the app**

| Service | URL |
|---|---|
| Frontend | http://localhost:3000 |
| Backend API | http://localhost:8000 |
| API Docs (Swagger) | http://localhost:8000/docs |
| pgAdmin | Run separately on port 5050 |

---

## RBAC Permission Matrix

| Feature | Admin | Manager | Employee | Guest |
|---|:---:|:---:|:---:|:---:|
| Upload Documents | ✅ | ✅ | ✅ | ❌ |
| View Documents | ✅ | ✅ | ✅ | ✅ |
| Delete Documents | ✅ | ❌ | ❌ | ❌ |
| Chat / Query | ✅ | ✅ | ✅ | ✅ |
| Invite Members | ✅ | ❌ | ❌ | ❌ |
| Assign / Change Roles | ✅ | ❌ | ❌ | ❌ |
| View All Members | ✅ | ✅ | ✅ | ❌ |

---

## Configuration

Key settings are in `config.yaml`:

```yaml
chunking:
  strategy: recursive        # fixed | recursive | semantic
  chunk_size: 512
  chunk_overlap: 64

retrieval:
  top_k: 10
  strategy: hybrid           # dense | sparse | hybrid

reranking:
  enabled: false             # set true to enable cross-encoder reranking
  model: cross-encoder/ms-marco-MiniLM-L6-v2
  top_k: 5

query:
  execution_mode: automatic  # automatic | direct | multi_query | decomposed
  rewriting_enabled: true
```

---

## Project Structure

```
RAGLAB/
├── src/
│   ├── api/endpoints/        # FastAPI route handlers
│   ├── auth/                 # JWT authentication & token rotation
│   ├── authorization/        # RBAC permission checker
│   ├── cache/                # Redis: embedding, exact & semantic cache
│   ├── chunking/             # Fixed, Recursive, Semantic chunkers
│   ├── citations/            # Source citation builder
│   ├── database/             # SQLAlchemy models & repositories
│   ├── embeddings/           # Sentence transformer embeddings
│   ├── generation/           # RAG pipeline & streaming LLM client
│   ├── ingestion/            # PDF, DOCX, URL, CSV loaders
│   ├── prompts/              # Role-based system prompts
│   ├── retrieval/            # FAISS + BM25 + RRF hybrid retriever
│   ├── reranking/            # Cross-encoder reranker
│   ├── security/             # Rate limiting, SSRF guard, audit logs
│   ├── users/                # User, workspace & role services
│   └── vectorstore/          # FAISS index persistence
├── frontend/                 # React 18 + Vite + TailwindCSS
├── migrations/               # Alembic DB migrations
├── scripts/                  # Seed scripts
├── tests/                    # Unit & integration tests
├── config.yaml               # App configuration
├── docker-compose.yml
└── .env.example
```

---

## Environment Variables

| Variable | Required | Description |
|---|:---:|---|
| `SECRET_KEY` | ✅ | JWT signing secret (min 32 chars) |
| `DEEPSEEK_API_KEY` | ✅ | DeepSeek API key for LLM generation |
| `DATABASE_URL` | ✅ | PostgreSQL connection string |
| `REDIS_URL` | ✅ | Redis connection string |
| `UPLOAD_DIR` | ✅ | File upload directory path |

---

## Why No LangChain?

This project intentionally avoids LangChain. Every component is implemented from scratch:

- **FAISS** — direct index management with workspace-scoped persistence
- **BM25** — `rank_bm25` with per-workspace corpus rebuilds
- **RRF Fusion** — custom implementation combining dense + sparse scores
- **Embeddings** — `sentence-transformers` with Redis caching layer
- **LLM calls** — direct DeepSeek API with async SSE streaming

This gives full control over the pipeline, easier debugging, and better performance than abstraction layers.

---

## License

MIT
