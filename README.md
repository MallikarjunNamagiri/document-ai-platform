# Document AI — Enterprise RAG Platform

> **An enterprise-grade, zero-disk Retrieval-Augmented Generation (RAG) platform** engineered for rapid, grounded question-answering across complex documents with sub-second retrieval, persistent semantic caching, and optional automated quality evaluation.

---

## Executive Summary

Standard RAG architectures often suffer from cold-start latency, unbounded LLM token costs, and silent hallucinations. **Document AI** addresses these challenges through an end-to-end decoupled architecture designed for low-latency retrieval, controlled inference costs, strict document isolation, and continuous quality governance.

### Key Highlights

- **Zero-Disk In-Memory Ingestion**: Files are processed directly in memory; chunk vectors and contextual metadata are persisted securely in a managed vector database (Qdrant Cloud), with zero persistent local disk footprint.
- **Sub-20ms Semantic Caching**: Upstash Serverless Redis caches query embeddings, allowing recurring answers to be returned instantly at **$0.00 marginal inference cost**.
- **Strict Document Isolation**: Metadata payload filtering enforces multi-tenant data boundaries and prevents cross-document vector leakage.
- **Two-Stage Retrieval**: A wide vector search (top 10) is re-read by a cross-encoder reranker that keeps the best 3 passages. It is optional (needs `sentence-transformers`) and falls back to plain vector search when it is not installed.
- **Whole-Document Questions**: Questions such as "What is the objective of this document?" are answered from the document's opening chunks (title, contents, executive summary), because no single chunk matches them in a similarity search.
- **Optional Quality Evaluation**: Where the evaluation packages are installed (the local Docker setup), **RAGAS** scores each new answer for Faithfulness and Context Relevancy. Answer Correctness is scored only when a reference answer is supplied.

---

## System Architecture & Workflow

```text
[ User Query / Document ]
           │
           ▼
┌────────────────────────────────────────────────────────┐
│             Next.js 14 Web Interface                  │
│       (Streaming SSE, Markdown Tables, Citations)      │
└──────────────────────────┬─────────────────────────────┘
                           │ HTTPS / SSE
                           ▼
┌────────────────────────────────────────────────────────┐
│                 FastAPI Gateway Layer                  │
│        (Routing, Telemetry, Async Task Workers)        │
└──────────┬───────────────────┬─────────────────────────┘
           │                   │
           │ 1. Semantic Check │ 2. Vector Retrieval
           ▼                   ▼
┌─────────────────────┐ ┌────────────────────────────────┐
│ Upstash Redis Cache │ │         Qdrant Cloud           │
│  (Cosine Sim ≥ 88%) │ │   (Vector + Metadata Payloads) │
└──────────┬──────────┘ └──────────────┬─────────────────┘
           │ [Cache Hit]               │ [Cache Miss]
           │ (14ms response)           │ Top-K Chunks + Metadata
           │                           ▼
           │            ┌────────────────────────────────┐
           │            │      Relevance Guardrail       │
           │            │ (Drops passages scoring < 0.25)│
           │            └──────────────┬─────────────────┘
           │                           ▼
           │            ┌────────────────────────────────┐
           │            │   Cross-Encoder Reranker       │
           │            │ (top 10 → best 3, if installed)│
           │            └──────────────┬─────────────────┘
           │                           │ Relevant Context
           │                           ▼
           │            ┌────────────────────────────────┐
           │            │       Groq Inference LPU       │
           │            │      (openai/gpt-oss-20b)      │
           │            └──────────────┬─────────────────┘
           │                           │
           └───────────────────────────┴────────► [ Client UI ]
                                                        │
                                     After the answer   ▼
                                        ┌────────────────┐
                                        │ RAGAS (if      │
                                        │ installed)     │
                                        │                │
                                        └────────────────┘
```

Questions about the whole document ("what is its objective?") skip the vector search and read the document's first chunks instead (see stage 3).

### End-to-End Processing Stages

#### 1. Ingestion & Metadata Layering

- PDFs are parsed in memory using character-recursive chunking with context overlap.
- Chunks, SHA-256 document signatures, token estimates, and page references are upserted into Qdrant Cloud vector payloads.

#### 2. Intent Routing & Semantic Cache Lookup

- Conversational queries are contextualized through query reformulation.
- Inbound query embeddings are compared against cached semantic representations in Upstash Redis.
- When cosine similarity meets the configured threshold (**≥ 88%**), cached answers can stream back immediately.

#### 3. Targeted Retrieval & Guardrail Filtering

- On cache misses, Qdrant executes vector search filtered strictly by the active `doc_hash`. With the reranker on, it fetches the top 10 candidates; otherwise the top 4.
- **Relevance floor:** candidates whose vector score is below `MIN_RELEVANCE_SCORE` (0.25) are dropped, which reduces hallucination risk. If nothing survives, the reply is a fixed "could not find relevant context" message and the model is not called.
- **Cross-encoder reranker (optional):** `cross-encoder/ms-marco-MiniLM-L-6-v2` re-reads each surviving passage together with the question and keeps the best `RERANK_TOP_K` (3) above `GUARDRAIL_CONFIDENCE_THRESHOLD` (-6.0, a raw model score, not 0 to 1). If the model fails to load or run, the chat uses the vector order instead. If it keeps nothing, the top 4 vector passages are used (`RERANK_FALLBACK_TO_VECTOR`).
- **Whole-document questions:** "objective / purpose / aim / goals of this document", "what is this document about?" and "summarize this document" are detected and answered from the first `INTRO_CHUNKS` (10) chunks, read directly by id. Questions about a topic inside the document still go through search. If the opening cannot be read, the normal search runs. The sources shown are de-duplicated to one entry per page.

#### 4. Token Streaming & Telemetry

- High-throughput inference streams directly to the frontend via Server-Sent Events (SSE).
- Exact page citations and context metadata accompany every completion.

#### 5. Quality Triad Evaluation

When evaluation is enabled, the web app calls `POST /api/evaluate` after each new answer and shows the RAGAS scores beneath it. Cached answers and answers without retrieved passages are not scored. Hosted builds that omit `requirements-eval.txt` show "Not enabled".

- **Faithfulness**: Verifies that generated claims are grounded in the retrieved context.
- **Context Relevancy**: Measures the signal-to-noise ratio of the retrieved context.
- **Answer Correctness**: Assesses alignment with a reference answer. It is only computed when one is supplied, and the web app does not send one.

---

### Known Limits & Planned Work

- **Hybrid search (BM25 + vector) and MMR (planned, not active)**: code exists in `backend/src/services/rag.py`, but the chat flow does not call it.
- **Reranker cutoff is loosely tuned:** it was set from a handful of hand-made questions. It sends fewer, better-ordered passages on specific questions, but a vague question can score low on every passage and trigger the vector fallback. Re-tune `GUARDRAIL_CONFIDENCE_THRESHOLD` on your own documents.
- **Documents with no stated objective:** the opening-chunks path gives the model the title, contents and summary, but it can only restate what the document says. A PDF without an explicit objective statement gets an answer built from whatever purpose-like text is near the start (for example an "About" page).
- **Semantic cache keeps old answers for 7 days:** if retrieval behaviour changes, an answer cached before the change is still replayed for a similar question until it expires or is deleted.

---

## Core Enterprise Capabilities

| Capability                | Technical Mechanism                                                                        | Business Impact                                                       |
| ------------------------- | ------------------------------------------------------------------------------------------ | --------------------------------------------------------------------- |
| **Cost Optimization**     | Upstash Redis semantic caching                                                             | Up to **60–80% cost reduction** on redundant organizational queries   |
| **Hallucination Control** | Relevance score floor (0.25) and a context-only prompt; a cross-encoder reranker re-sorts the top 10 vector hits and keeps the best 3 (needs `sentence-transformers`; without it chat uses plain vector search) | Keeps responses tied to retrieved source chunks                       |
| **Whole-Document Questions** | Objective, purpose or "what is this about" questions are answered from the document's first chunks, not from a similarity search | Gives a real answer to broad questions that no single chunk matches  |
| **Stateless Scalability** | Zero local disk dependencies, managed cloud layers                                         | Supports auto-scaling, cold reboots, and multi-region deployment      |
| **Auditability**          | Interactive page-level citations & payload inspection                                      | Improves compliance visibility for Legal, Security, and Finance teams |

---

## Tech Stack Overview

| Layer                    | Technology                                                        |
| ------------------------ | ----------------------------------------------------------------- |
| **Frontend**             | Next.js 14 (App Router), Tailwind CSS, React-Markdown, Remark-GFM |
| **Backend API**          | FastAPI, Pydantic v2, Python 3.11, Uvicorn                        |
| **LLM Engine**           | Groq Cloud (default `openai/gpt-oss-20b`, set with `GROQ_MODEL`)  |
| **Vector Store**         | Qdrant Cloud (Managed Vector DB with Payload Layering)            |
| **Reranker (optional)**  | `sentence-transformers` cross-encoder (`ms-marco-MiniLM-L-6-v2`)  |
| **Semantic Cache**       | Upstash Serverless Redis (REST API)                               |
| **Evaluation Framework** | RAGAS (Retrieval Augmented Generation Assessment)                 |
| **Deployment Target**    | Vercel (Frontend Edge) & Render / Docker (Stateless Backend)      |

---

## Project Structure

A recommended repository layout is:

```text
document-ai/
├── backend/
│   ├── src/
│   │   └── main.py
│   ├── requirements.txt
│   └── .env
├── frontend/
│   ├── app/
│   ├── public/
│   ├── package.json
│   └── ...
├── README.md
└── ...
```

> Adjust the structure above to match the actual repository implementation.

---

## Quickstart & Verification

### 1. Environment Configuration

Create a `.env` file in `backend/`:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b

QDRANT_URL=https://your-cluster.qdrant.io:6333
QDRANT_API_KEY=your_qdrant_api_key

UPSTASH_REDIS_REST_URL=https://your-db.upstash.io
UPSTASH_REDIS_REST_TOKEN=your_upstash_token
```

Optional retrieval settings (defaults shown; see `backend/.env.example`):

```env
MIN_RELEVANCE_SCORE=0.25            # vector-score floor
RERANK_ENABLED=true                 # only takes effect if sentence-transformers is installed
RERANK_CANDIDATES=10                # passages fetched before reranking
RERANK_TOP_K=3                      # passages kept by the reranker
GUARDRAIL_CONFIDENCE_THRESHOLD=-6.0 # raw cross-encoder score, not 0..1
RERANK_FALLBACK_TO_VECTOR=true      # use the top vector passages when the reranker keeps nothing
INTRO_QUESTIONS_ENABLED=true        # answer "objective of this document" questions from the opening chunks
INTRO_CHUNKS=10                     # how many opening chunks to read
```

### 2. Run with Docker

Docker Compose builds and runs both the backend and the frontend. You need Docker Desktop running and `backend/.env` filled in (step 1). Qdrant Cloud, Groq and Upstash are still hosted services, so an internet connection is required.

Run these commands from the project folder (the one containing `docker-compose.yml`).

**Start**

```powershell
docker compose -f .\docker-compose.yml up -d
```

**Stop**

```powershell
docker compose -f .\docker-compose.yml down
```

The first `up` builds the images, which takes several minutes. Later starts reuse them, so **after changing code or dependencies, rebuild**:

```powershell
docker compose -f .\docker-compose.yml up -d --build
```

| Service              | URL                              |
| -------------------- | -------------------------------- |
| Frontend             | http://localhost:3000            |
| Backend health check | http://localhost:8000/health     |
| Backend status       | http://localhost:8000/api/status |

**Check containers**

```powershell
docker compose -f .\docker-compose.yml ps
```

**Follow logs** (use `frontend` for the web app)

```powershell
docker compose -f .\docker-compose.yml logs -f backend
```

**Apply changes made to `backend/.env`** (a plain restart does not reload it)

```powershell
docker compose -f .\docker-compose.yml up -d --force-recreate backend
```

#### Notes

- **Ports:** 3000 and 8000 must be free. Stop any local `npm run dev` or `uvicorn` process first.
- **Evaluation:** Compose sets `INSTALL_EVAL: "true"`, which adds the RAGAS packages to the backend image and makes it noticeably larger. Each evaluation also uses Groq quota.
- **Reranker:** Compose sets `INSTALL_RERANK: "true"`, which adds `sentence-transformers` (PyTorch) and makes the backend image much larger. Hosted deploys use `requirements.txt` only, so the reranker stays off there and `/api/status` shows plain vector search. Its cutoff `GUARDRAIL_CONFIDENCE_THRESHOLD` is a raw cross-encoder score (default -6.0), not a 0 to 1 value; it was set from a few hand-made questions, so re-tune it on your documents. If the reranker keeps nothing (a vague question can score low on every passage), the chat falls back to the top 4 vector passages; set `RERANK_FALLBACK_TO_VECTOR=false` to answer "not found" instead.
- **Stale cache after a retrieval change:** answers cached before a change keep being replayed for similar questions (7-day expiry). Delete the entry from the `cache:<doc_hash>` hash in Upstash if an old answer is wrong.
- **Whole-document questions:** "What is the objective / purpose / aim of this document?" or "What is this document about?" match no single chunk, so a search returns unrelated text. These questions are answered from the document's first `INTRO_CHUNKS` chunks (default 10: title, contents, executive summary). A question about a topic inside the document ("the purpose of the expense policy") still uses search. Set `INTRO_QUESTIONS_ENABLED=false` to turn this off. If the opening cannot be read, the normal search runs.
- **Backend URL:** `NEXT_PUBLIC_API_URL` is built into the frontend. To change it, edit the build argument in `docker-compose.yml` and rebuild.
- **Semantic cache shows `Unavailable`:** the backend cannot use Upstash. Check `UPSTASH_REDIS_REST_URL` and `UPSTASH_REDIS_REST_TOKEN`, then recreate the backend.
- **Shared data:** if `backend/.env` points at the same Qdrant or Upstash instance as a deployed site, local changes affect it too.

### 3. Run Backend without Docker

```bash
cd backend
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn src.main:app --reload --port 8000
```

### 4. Run Frontend without Docker

```bash
cd frontend
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000) to interact with the platform.

---

## Verification Checklist

Use the following checks to verify the local deployment:

- [ ] Backend starts successfully on port `8000`.
- [ ] Frontend starts successfully on port `3000`.
- [ ] Groq API credentials are loaded correctly.
- [ ] Qdrant Cloud is reachable and accepts vector upserts/searches.
- [ ] Upstash Redis is reachable and semantic cache lookups succeed.
- [ ] Document ingestion stores `doc_hash`, page references, and chunk metadata.
- [ ] Retrieval is restricted to the active document through metadata filtering.
- [ ] Cache hits return without invoking the LLM unnecessarily.
- [ ] Cache misses perform vector retrieval and guardrail filtering.
- [ ] Responses include page-level citations.
- [ ] `/api/status` shows "Vector (top 10) + reranker (keep 3)" when the reranker is installed, or "Vector (top 4)" when it is not.
- [ ] Asking "What is the objective of this document?" reads the opening chunks (sources are the first pages), not scattered pages.
- [ ] Backend tests pass: `cd backend && python -m pytest --deselect tests/test_rag_eval.py` (`test_rag_eval.py` needs an OpenAI key).
- [ ] Where evaluation is enabled, RAGAS scores appear after each new answer.

---

## Production Design Principles

### Stateless Application Tier

The FastAPI layer is designed to remain stateless so application instances can be replicated horizontally without relying on local persistent storage.

### Managed Persistence

Vector data and semantic cache state are delegated to managed cloud services, reducing operational overhead associated with local databases and persistent application volumes.

### Grounded Generation

The retrieval pipeline combines document-level filtering, relevance checks, and source citations to keep generated responses tied to retrieved evidence.

### Observable Quality

Where enabled, RAGAS scores give per-answer feedback on response quality. Scores are shown in the web app and are not stored, so tracking trends over time would need to be added.

---

## Deployment Architecture

### Frontend

Deploy the Next.js application to **Vercel** or another edge-compatible hosting platform.

### Backend

Deploy the FastAPI service to **Render**, Docker-based infrastructure, or an equivalent stateless container platform.

### Data Services

Use managed **Qdrant Cloud** for vector storage and **Upstash Redis** for semantic caching.

### Enterprise Variants

The same architecture can be adapted for:

- Private VPC deployments on AWS, GCP, or Azure
- Self-hosted or on-premise Qdrant / Milvus clusters
- Air-gapped environments using open-source LLMs
- Organization- and tenant-scoped document access controls
- Custom data connectors and enterprise authentication layers

---

## Security & Governance Considerations

For enterprise deployments, extend the baseline architecture with the following controls as required by the target environment:

- Authentication and role-based access control (RBAC)
- Tenant-aware authorization at the API and retrieval layers
- Encryption in transit and at rest
- Secret management through a managed secret store
- Audit logging for document ingestion, retrieval, and response events
- Document retention and deletion policies
- PII / sensitive-data detection and redaction
- Rate limiting and abuse protection
- Model and prompt version tracking
- Evaluation thresholds and release gates for production changes

> The controls above are deployment considerations and should be mapped to the organization's security, privacy, and compliance requirements.

---

## Performance & Cost Strategy

The platform is designed around three primary optimization levers:

1. **Semantic caching** reduces repeated LLM inference for semantically similar queries.
2. **Targeted retrieval** with a relevance floor and an optional reranker (top 10 candidates, best 3 kept) reduces the amount of low-value context passed to the model. The reranker adds a model load on first use and extra CPU per question, and it makes the backend image much larger.
3. **Streaming inference** improves perceived response latency by returning generated tokens as they become available.

The stated latency and cost figures are architecture targets or observed implementation characteristics and should be validated under the workload, model, region, and service configuration used in production.

---

## Commercial Licensing & Enterprise Deployment

This architecture can be customized and deployed into private VPCs (AWS, GCP, Azure), with on-premise vector clusters such as Milvus or Qdrant and air-gapped open models.

For technical audits, custom connectors, or enterprise pilots, engage through your client engagement channel.

---

## License

```text
This project is a Proof of Concept (POC) and is licensed under the [MIT License](LICENSE).
```
