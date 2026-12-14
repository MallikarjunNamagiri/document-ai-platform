# Document AI — RAG Platform (POC)

> **A Retrieval-Augmented Generation (RAG) proof of concept** for grounded question-answering over PDF documents: in-memory ingestion, vector retrieval with an optional cross-encoder reranker, a semantic answer cache, streamed answers with page citations, and optional RAGAS quality scoring. It is a **single-user demo with no authentication** (see [Current Security Limitations](#current-security-limitations-read-before-deploying)).

---

## Executive Summary

RAG systems commonly struggle with repeated LLM spend, answers that drift from the source, and no visibility into answer quality. **Document AI** is a small, decoupled implementation of the pieces that address these: managed vector retrieval filtered to one document, a semantic cache for repeated questions, relevance guardrails, page citations, and optional per-answer RAGAS scores. Latency and cost have **not** been benchmarked here; see [Performance & Cost Strategy](#performance--cost-strategy).

### Key Highlights

- **In-Memory PDF Ingestion**: Uploads are read and parsed in memory (size-bounded, no PDF is written by the application); chunk text, vectors and metadata are persisted in Qdrant Cloud. The multipart parser may spool a large upload to a temporary file while receiving it, and the Docker image caches downloaded models on its own filesystem.
- **Semantic Caching**: Upstash Redis stores question embeddings and answers, so a similar repeated question can skip retrieval and answer generation. Entries are versioned by model, prompt and retrieval settings, expire after 7 days, and are not free of model calls in every case (see [Semantic cache](#semantic-cache)).
- **Per-Document Retrieval Filter**: Qdrant searches are filtered to the selected document's `doc_hash`. This scopes a search to one document; it is **not** access control or multi-tenant isolation.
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
│             Next.js 16 Web Interface                  │
│       (Streaming SSE, Markdown Tables, Citations)      │
└──────────────────────────┬─────────────────────────────┘
                           │ HTTPS / SSE
                           ▼
┌────────────────────────────────────────────────────────┐
│                 FastAPI Gateway Layer                  │
│  (Routing, Validation, Async SSE, Status, Evaluation)  │
└──────────┬───────────────────┬─────────────────────────┘
           │                   │
           │ 1. Semantic Check │ 2. Vector Retrieval
           ▼                   ▼
┌─────────────────────┐ ┌────────────────────────────────┐
│ Upstash Redis Cache │ │         Qdrant Cloud           │
│ (versioned; cosine  │ │   (Vector + Metadata Payloads) │
│  ≥ 88% + wording    │ │                                │
│  checks)            │ │                                │
└──────────┬──────────┘ └──────────────┬─────────────────┘
           │ [Cache Hit]               │ [Cache Miss]
           │ (no retrieval or          │ Top-K Chunks + Metadata
           │  generation call)
           │                           ▼
           │            ┌────────────────────────────────┐
           │            │      Relevance Guardrail       │
           │            │ (Drops vector scores < 0.25)   │
           │            └──────────────┬─────────────────┘
           │                           ▼
           │            ┌────────────────────────────────┐
           │            │ Cross-Encoder Reranker (opt.)  │
           │            │ top 10 → best 3; on failure or │
           │            │ no keepers: top 4 vector hits  │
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

Questions about the whole document ("what is its objective?") skip the vector search and read the document's first chunks instead (see stage 3). When the chat has history, the question is first rewritten into a standalone one by an LLM call, **before** the cache lookup. A cache hit therefore saves retrieval and answer generation, but not that rewrite call.

### End-to-End Processing Stages

#### 1. Ingestion & Metadata Layering

- PDFs with an extractable text layer are parsed in memory (`pypdf`) using recursive character chunking (700 characters, 120 overlap). Scanned/image-only and password-protected PDFs are rejected. Uploads over `MAX_UPLOAD_MB` (default 25) get HTTP 413 after reading at most one byte past the limit.
- Chunks, the SHA-256 document hash, word-count estimates, and page references are upserted into Qdrant Cloud payloads. The hash identifies the document; it is not a credential.

#### 2. Intent Routing & Semantic Cache Lookup

- Greetings are answered locally. With chat history, the LLM rewrites the question into a standalone one (one model call).
- The rewritten question's embedding is compared against cached entries for the active document in Upstash Redis (see [Semantic cache](#semantic-cache)).
- On a hit (cosine similarity ≥ **88%**, no differing numbers/negation/exclusion wording) the stored answer is returned.

#### 3. Targeted Retrieval & Guardrail Filtering

- The selected hash must exist in Qdrant (otherwise HTTP 404). On cache misses, Qdrant executes vector search filtered by the active `doc_hash`. With the reranker on, it fetches the top 10 candidates; otherwise the top 4.
- **Relevance floor:** candidates whose vector score is below `MIN_RELEVANCE_SCORE` (0.25) are dropped, which removes clearly unrelated text. A score above the floor means similar wording, **not** that a passage answers the question. If nothing survives, the reply is a fixed "could not find relevant context" message, the model is not called, and nothing is cached.
- **Cross-encoder reranker (optional):** `cross-encoder/ms-marco-MiniLM-L-6-v2` re-reads each surviving passage together with the question and keeps the best `RERANK_TOP_K` (3) above `GUARDRAIL_CONFIDENCE_THRESHOLD` (-6.0, a raw model score, not 0 to 1). If the model fails to load or run, the chat uses the vector order instead. If it keeps nothing, the top 4 vector passages are used (`RERANK_FALLBACK_TO_VECTOR`).
- **Whole-document questions:** "objective / purpose / aim / goals of this document", "what is this document about?" and "summarize this document" are detected and answered from the first `INTRO_CHUNKS` (10) chunks, read directly by id. Questions about a topic inside the document still go through search. If the opening cannot be read, the normal search runs. The sources shown are de-duplicated to one entry per page.

#### 4. Token Streaming & Telemetry

- The answer prompt tells the model to use only the supplied excerpts and to say so when the answer is not present. The server does not verify the answer; it relays the model's output (RAGAS, below, can score it afterwards).
- Tokens stream to the frontend via Server-Sent Events (SSE) using the async LangChain/Groq client, so a long answer does not block other requests. The frontend buffers partial events, handles CRLF, and supports cancellation. If the model fails mid-answer, an in-band `error` event is sent and the partial answer is not cached.
- Page citations (page numbers from the PDF) and the retrieved passages accompany each completion.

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
- **Semantic cache limits:** see [Semantic cache](#semantic-cache). It stores model output, including "not present" answers, for up to 7 days.
- **Evaluation scores are not persisted:** RAGAS results are shown in the page and discarded.

---

### Semantic cache

- **Key:** `cache:<version>:<doc_hash>`, a Redis hash of question → `{answer, sources, embedding}`, 7-day TTL. `<version>` is a 10-character fingerprint of the embedding model, LLM model, prompt version (`src/core/prompts.py`), and the retrieval settings (top-k values, reranker on/off and model, score thresholds, fallback and intro flags). Change any of them and old entries stop being served.
- **Match rule:** cosine similarity ≥ `SEMANTIC_SIMILARITY_THRESHOLD` (0.88) **and** the same numbers (clause 6.2 vs 6.3), the same negation, and the same exclusion wording. High similarity means similar wording, not that the answers agree; these checks are heuristics, not a guarantee.
- **What a hit saves:** retrieval and answer generation. It does **not** skip the question-rewrite LLM call when chat history exists, and it always costs one embedding.
- **Limits:** it caches model output, including "not present in the document" answers; a wrong answer persists until it expires or is deleted. Lookups scan every entry for the document. Failures to read or write Redis are logged and treated as a miss.

### API

All routes are under `/api` except `/health`.

| Method & path | Purpose | Notable errors |
| --- | --- | --- |
| `GET /health` | Liveness only | |
| `GET /api/status` | Configuration + cached connectivity probes, retrieval/eval labels | |
| `GET /api/documents` | All indexed documents (paginated from Qdrant) | 502 DB unreachable, 503 not configured |
| `POST /api/documents/select` | Look up by `filename` or `doc_hash` | 404 unknown, 400 empty |
| `POST /api/upload` | Multipart PDF | 400 not a readable PDF, 413 too large, 422 no text, 502/503 DB |
| `POST /api/chat/stream` | SSE: `token`, `meta`, `error` events, then `[DONE]` | 400 bad question, 404 unknown document, 422 oversized body, 502/503 |
| `POST /api/evaluate` | RAGAS scores for one answer | 422 over limits, 503 RAGAS not installed |

### Evaluation

- **RAGAS (runtime):** `/api/evaluate` scores Faithfulness and Context Relevancy for an answer using the Groq model as judge; Answer Correctness only when a `ground_truth` is sent. It needs `requirements-eval.txt` (pinned `ragas==0.4.3`). Results are returned to the page and **not persisted**. Inputs are size-limited because each call spends Groq quota.
- **DeepEval (offline):** `backend/tests/test_rag_eval.py` runs three metrics on one hand-written sample with a live LLM judge (OpenAI by default). It is skipped unless `deepeval` is installed (not in any requirements file) and `OPENAI_API_KEY` is set. It does not exercise the app's own pipeline.

### Supported inputs

Text-based PDFs only (extractable text layer), up to `MAX_UPLOAD_MB`. No OCR, no password-protected files, no other formats.

### Testing & CI

```bash
cd backend && pip install -r requirements-dev.txt && python -m pytest
cd frontend && npm ci && npm run lint && npm test && npx tsc --noEmit && npm run build
```

Backend tests fake Qdrant, Groq, Redis and the reranker; they make no network calls. `.github/workflows/ci.yml` runs both suites on pushes to `main` and on pull requests.

---

## Core Capabilities

| Capability                | Technical Mechanism                                                                        | Business Impact                                                       |
| ------------------------- | ------------------------------------------------------------------------------------------ | --------------------------------------------------------------------- |
| **Cost Optimization**     | Upstash Redis semantic caching                                                             | Skips retrieval and generation on repeated similar questions (savings depend on your traffic; not measured here) |
| **Grounding Controls**    | Relevance score floor (0.25) and a context-only prompt; a cross-encoder reranker re-sorts the top 10 vector hits and keeps the best 3 (needs `sentence-transformers`; without it chat uses plain vector search) | Reduces (does not eliminate) answers unsupported by the source        |
| **Whole-Document Questions** | Objective, purpose or "what is this about" questions are answered from the document's first chunks, not from a similarity search | Gives a real answer to broad questions that no single chunk matches  |
| **Stateless App Tier**    | No application state on local disk; Qdrant and Upstash hold the data                        | Instances can be restarted or replicated (scaling not load-tested)    |
| **Traceability**          | Page-level citations and the retrieved passages shown with each answer                      | Lets a reader check an answer against its source text                 |

---

## Tech Stack Overview

| Layer                    | Technology                                                        |
| ------------------------ | ----------------------------------------------------------------- |
| **Frontend**             | Next.js 16.3 (App Router), React 19.2, Tailwind CSS 4, React-Markdown, Remark-GFM, Vitest |
| **Backend API**          | FastAPI, Pydantic v2, Python 3.11, Uvicorn                        |
| **LLM Engine**           | Groq Cloud (default `openai/gpt-oss-20b`, set with `GROQ_MODEL`)  |
| **Vector Store**         | Qdrant Cloud (Managed Vector DB with Payload Layering)            |
| **Reranker (optional)**  | `sentence-transformers` cross-encoder (`ms-marco-MiniLM-L-6-v2`)  |
| **Semantic Cache**       | Upstash Serverless Redis (REST API)                               |
| **Evaluation Framework** | RAGAS 0.4.3 at runtime (optional); DeepEval for offline checks    |
| **Embeddings**           | FastEmbed (ONNX) `sentence-transformers/all-MiniLM-L6-v2`, 384-d |
| **Deployment Target**    | Vercel (Frontend Edge) & Render / Docker (Stateless Backend)      |

---

## Project Structure

```text
document-ai-platform/
├── backend/
│   ├── src/
│   │   ├── main.py            # FastAPI app; routes mounted under /api, plus /health
│   │   ├── config.py          # environment-driven settings
│   │   ├── api/               # endpoints.py, schemas.py (validation limits)
│   │   ├── core/              # cache.py, guardrails.py, models.py, prompts.py
│   │   └── services/          # ingestion, qdrant_ops, router, evaluator, health, rag (unused)
│   ├── tests/                 # pytest suite
│   ├── requirements*.txt      # base / -eval (RAGAS) / -rerank / -dev
│   └── Dockerfile
├── frontend/                  # Next.js app (src/app, src/lib incl. SSE parser + Vitest tests)
├── .github/workflows/ci.yml   # backend pytest; frontend lint, test, typecheck, build
├── docker-compose.yml
└── vercel.json
```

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

Other settings (defaults shown; see `backend/.env.example`):

```env
MAX_UPLOAD_MB=25                    # upload limit, enforced while reading (HTTP 413)
MAX_QUESTION_CHARS=1000             # longer questions are refused (HTTP 400)
EVAL_MAX_CONTEXTS=20                # /api/evaluate limits: contexts, characters per context, total characters
EVAL_MAX_CONTEXT_CHARS=8000
EVAL_MAX_TOTAL_CONTEXT_CHARS=40000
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
- **Cache after a change:** the cache key includes a fingerprint of the embedding model, LLM model, prompt version and retrieval settings, so changing any of them starts a fresh namespace. Entries written before versioning existed (`cache:<doc_hash>`) are never read and expire on their own. A wrong answer cached under the *current* settings stays until its 7-day expiry; delete it from the `cache:<version>:<doc_hash>` hash in Upstash.
- **Model caches:** both models are downloaded when the image is built (`FASTEMBED_CACHE_PATH` and `HF_HOME` under `/app/cache`), so containers start without downloading and no volume is needed. Rebuild the image to pick up a different `EMBEDDING_MODEL` or `RERANKER_MODEL` default.
- **Whole-document questions:** "What is the objective / purpose / aim of this document?" or "What is this document about?" match no single chunk, so a search returns unrelated text. These questions are answered from the document's first `INTRO_CHUNKS` chunks (default 10: title, contents, executive summary). A question about a topic inside the document ("the purpose of the expense policy") still uses search. Set `INTRO_QUESTIONS_ENABLED=false` to turn this off. If the opening cannot be read, the normal search runs.
- **Backend URL:** `NEXT_PUBLIC_API_URL` is built into the frontend (it is public; never put secrets in `NEXT_PUBLIC_*`). To change it, edit the build argument in `docker-compose.yml` and rebuild.
- **Semantic cache shows `Unavailable`:** the backend cannot use Upstash. Check `UPSTASH_REDIS_REST_URL` and `UPSTASH_REDIS_REST_TOKEN`, then recreate the backend.
- **Local data:** `backend/data/` is not used by the application and is excluded from the image and git.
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

Create `frontend/.env.local` with `NEXT_PUBLIC_API_URL=http://localhost:8000` (production builds on Vercel fail if it is missing). Node.js 20+ is required.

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
- [ ] Retrieval is filtered to the active document's `doc_hash`, and an unknown hash returns 404.
- [ ] Cache hits skip retrieval and generation (a rewrite call still happens when chat history is present).
- [ ] Cache misses perform vector retrieval and guardrail filtering.
- [ ] Responses include page-level citations.
- [ ] `/api/status` shows "Vector (top 10) + reranker (keep 3)" when the reranker is installed, or "Vector (top 4)" when it is not.
- [ ] Asking "What is the objective of this document?" reads the opening chunks (sources are the first pages), not scattered pages.
- [ ] Backend tests pass: `cd backend && pip install -r requirements-dev.txt && python -m pytest` (`test_rag_eval.py` skips itself unless `deepeval` is installed and `OPENAI_API_KEY` is set).
- [ ] Frontend checks pass: `cd frontend && npm run lint && npm test && npx tsc --noEmit && npm run build`.
- [ ] `/health` returns `{"status":"ok"}` (liveness only); `/api/status` shows `llm_connected` / `vector_status` from real, cached probes.
- [ ] Where evaluation is enabled, RAGAS scores appear after each new answer.

---

## Production Design Principles

### Stateless Application Tier

The FastAPI layer keeps no state on disk or in process memory that matters across requests (the status-probe cache is per-process and only an optimization), so instances can be restarted or replicated. This has not been load-tested.

### Managed Persistence

Vector data and semantic cache state live in managed cloud services (Qdrant Cloud, Upstash Redis), so the application needs no database or persistent volume of its own. The services are external dependencies: if Qdrant is down, listing/upload/chat return 502 (and `/api/status` reports `Unavailable`); if Upstash is down, caching is skipped and the cache count shows `Unavailable`.

### Grounded Generation

The pipeline combines per-document filtering, a relevance floor, a context-only prompt, and source citations to keep answers tied to retrieved text. These reduce, but do not eliminate, unsupported answers; RAGAS faithfulness scoring helps spot them.

### Observable Quality

Where enabled, RAGAS scores give per-answer feedback. Scores are shown in the web app and are **not stored**; tracking trends would need persistence added. `backend/tests/test_rag_eval.py` holds separate DeepEval checks that call a live OpenAI judge; they are opt-in, not part of CI, and not connected to the app.

---

## Deployment Architecture

### Frontend

Deploy the Next.js application to **Vercel** or another edge-compatible hosting platform.

### Backend

Deploy the FastAPI service as a container (`backend/Dockerfile`; Render/Railway-style hosts inject `$PORT`) or on Vercel (`vercel.json` routes `/api/*` to the backend service). Hosted builds use `requirements.txt` only, so the reranker and RAGAS are off unless the build installs the extras. Required backend environment: `GROQ_API_KEY`, `QDRANT_URL`, `QDRANT_API_KEY`; `UPSTASH_REDIS_REST_URL` and `UPSTASH_REDIS_REST_TOKEN` are optional (without them there is no cache). CORS currently allows `*.vercel.app` and `localhost` origins only.

### Data Services

Use managed **Qdrant Cloud** for vector storage and **Upstash Redis** for semantic caching.

### Possible Variants

The architecture could be adapted for the items below. **None of this is implemented**:

- Private VPC deployments on AWS, GCP, or Azure
- Self-hosted or on-premise Qdrant / Milvus clusters
- Air-gapped environments using open-source LLMs
- Organization- and tenant-scoped document access controls
- Custom data connectors and enterprise authentication layers

---

## Current Security Limitations (read before deploying)

This is a **single-user personal/demo POC**. The following are **not implemented**:

- Authentication (no login, API key or token on any route)
- Per-user document ownership (indexed documents are not associated with any user)
- Tenant-level or role-based authorization

What this means in practice:

- **`doc_hash` is an identifier, not an authorization mechanism.** It is the SHA-256 of the uploaded file. The backend uses it to filter Qdrant retrieval to one document, which scopes a search; it does not decide who may read that document.
- **Anyone who can reach the API can list, select and query every indexed document**, and can upload new ones. `GET /api/documents` returns all documents with their hashes, and `/api/chat/stream` accepts any hash that is indexed.
- **The existence check is not access control.** Selecting or chatting with a hash or name that is not indexed returns 404 (nothing is fabricated). That only rejects documents that do not exist; for a document that does exist, any caller is allowed.
- The same applies to `/api/evaluate`, which is unauthenticated and spends Groq quota (its inputs are size-limited, but it is not rate-limited per user).

Recommendations:

- Keep the deployment **access-restricted** (private network, VPN, or an access-control layer in front of both frontend and backend). Do not expose it publicly.
- **Do not upload confidential or regulated documents**, and do not point a shared instance at a Qdrant collection or Upstash database that holds data you would not show to every user of the app.
- Treat authentication and ownership-based authorization (documents bound to an authenticated user or tenant, enforced on listing, selection, retrieval, cache and evaluation) as **prerequisites for any multi-user or production deployment**.

Related:

- Shared server secrets (`GROQ_API_KEY`, `QDRANT_API_KEY`, Upstash tokens) belong only in backend environment variables. Never put them in `NEXT_PUBLIC_*` variables: those are inlined into the browser bundle. The only public variable is `NEXT_PUBLIC_API_URL`.
- Other behaviour that does exist: uploads are size-bounded (HTTP 413) and parsed in memory, and request sizes are limited on chat and evaluation. These are abuse guards, not authorization.

### Health and status

- `GET /health`: liveness only (the process is up).
- `GET /api/status`: configuration (`llm_configured`, `vector_configured`) plus real connectivity (`llm_connected`, `vector_status`: `Ready` / `Unavailable` / `Not configured`). Provider probes are cheap (list models, list collections), have a 3 s timeout and are cached for 60 s. Errors are logged on the server and never returned to the browser.

---

## Security & Governance Considerations

Not implemented in this POC; required before any multi-user or production use:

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

The design intends three levers; **none has been benchmarked in this repository**, so no latency, throughput or savings figures are claimed:

1. **Semantic caching** can avoid retrieval and generation for similar repeated questions. Savings depend on how often questions repeat, and every lookup costs an embedding plus a Redis read (and one LLM rewrite call when chat history is present).
2. **Targeted retrieval** with a relevance floor and an optional reranker (top 10 candidates, best 3 kept) reduces low-value context sent to the model. The reranker adds a model load on first use, extra CPU per question, and a much larger backend image.
3. **Streaming inference** improves perceived response time by returning tokens as they arrive.

Measure latency and cost on your own workload, model, region and service tiers before relying on any number.

---

## Licensing & Deployment Scope

This is a personal proof of concept. Private-VPC, on-premise or air-gapped deployments would require work that is not part of this repository (authentication, authorization, audit logging; see above).

---

## License

```text
This project is a Proof of Concept (POC) and is released under the MIT License. (No `LICENSE` file is committed yet; add one before redistributing.)
```
