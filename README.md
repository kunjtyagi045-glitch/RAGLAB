# RAGLab

A production-grade **Retrieval-Augmented Generation (RAG)** platform with role-based access control, hybrid retrieval, and real-time streaming responses.

## Tech Stack

**Backend** — Python 3.11, FastAPI, PostgreSQL, Redis, FAISS, BM25  
**Frontend** — React 18, TypeScript, Vite, TailwindCSS  
**AI** — DeepSeek API, Sentence Transformers (`all-MiniLM-L6-v2`)  
**Infrastructure** — Docker, Docker Compose, Alembic

## Features

- **Hybrid Retrieval** — FAISS (dense) + BM25 (sparse) with Reciprocal Rank Fusion
- **Role-Based Access Control** — Admin / Manager / Employee / Guest roles with granular permissions
- **Role-Based LLM Personas** — Each role gets a different AI assistant style
- **SSE Streaming** — Real-time token streaming with source citations
- **Multi-Workspace** — Users can belong to multiple workspaces with different roles
- **Members Management** — Admins can invite users and assign roles
- **Redis Caching** — Embedding cache + exact/semantic query cache
- **JWT Auth** — Two-step login: credentials → workspace selection → scoped token
- **Document Support** — PDF, DOCX, TXT, CSV, Markdown, Web URLs

## Architecture

```
User Query
    │
    ▼
Query Embedding (Sentence Transformers)
    │
    ├── FAISS Dense Retrieval
    └── BM25 Sparse Retrieval
            │
            ▼
    RRF Fusion + Reranking
            │
            ▼
    Context Assembly + Citations
            │
            ▼
    DeepSeek LLM (role-based persona)
            │
            ▼
    SSE Streaming Response
```

## Getting Started

### Prerequisites

- Docker & Docker Compose
- DeepSeek API key

### Setup

1. **Clone the repo**
   ```bash
   git clone https://github.com/kunjtyagi045-glitch/RAGLAB.git
   cd RAGLAB
   ```

2. **Create `.env` file**
   ```env
   SECRET_KEY=your-secret-key-here
   DEEPSEEK_API_KEY=your-deepseek-api-key
   UPLOAD_DIR=/app/data/raw
   ```

3. **Start all services**
   ```bash
   docker compose up --build
   ```

4. **Access the app**
   - Frontend: http://localhost:3000
   - Backend API: http://localhost:8000
   - API Docs: http://localhost:8000/docs

## RBAC Permissions

| Feature | Admin | Manager | Employee | Guest |
|---|:---:|:---:|:---:|:---:|
| Upload Documents | ✅ | ✅ | ✅ | ❌ |
| View Documents | ✅ | ✅ | ✅ | ✅ |
| Chat / Query | ✅ | ✅ | ✅ | ✅ |
| Manage Members | ✅ | ❌ | ❌ | ❌ |
| Assign Roles | ✅ | ❌ | ❌ | ❌ |

## Project Structure

```
├── src/
│   ├── api/endpoints/      # FastAPI route handlers
│   ├── auth/               # JWT authentication
│   ├── authorization/      # RBAC permission checker
│   ├── cache/              # Redis embedding & query cache
│   ├── chunking/           # Document chunking strategies
│   ├── database/           # SQLAlchemy models & repositories
│   ├── embeddings/         # Sentence transformer embeddings
│   ├── generation/         # RAG pipeline & LLM client
│   ├── ingestion/          # Document loaders (PDF, DOCX, etc.)
│   ├── prompts/            # Role-based system prompts
│   ├── retrieval/          # Hybrid retriever (FAISS + BM25 + RRF)
│   ├── users/              # User, workspace & role services
│   └── vectorstore/        # FAISS index management
├── frontend/               # React 18 + Vite frontend
├── migrations/             # Alembic DB migrations
├── scripts/                # Seed scripts
└── tests/                  # Unit & integration tests
```

## Environment Variables

| Variable | Description |
|---|---|
| `SECRET_KEY` | JWT signing secret |
| `DEEPSEEK_API_KEY` | DeepSeek API key for LLM |
| `DATABASE_URL` | PostgreSQL connection string |
| `REDIS_URL` | Redis connection string |
| `UPLOAD_DIR` | File upload directory |
