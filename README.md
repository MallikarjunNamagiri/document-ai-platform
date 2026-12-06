# Document AI — Enterprise RAG Platform

> **An enterprise-grade, zero-disk Retrieval-Augmented Generation (RAG) platform** engineered for rapid, grounded question-answering across complex documents with sub-second retrieval, persistent semantic caching, and optional automated quality evaluation.

---

## Executive Summary

Standard RAG architectures often suffer from cold-start latency, unbounded LLM token costs, and silent hallucinations. **Document AI** addresses these challenges through an end-to-end decoupled architecture designed for low-latency retrieval, controlled inference costs, strict document isolation, and continuous quality governance.

### Key Highlights

- **Zero-Disk In-Memory Ingestion**: Files are processed directly in memory; chunk vectors and contextual metadata are persisted securely in a managed vector database (Qdrant Cloud), with zero persistent local disk footprint.
- **Sub-20ms Semantic Caching**: Upstash Serverless Redis caches query embeddings, allowing recurring answers to be returned instantly at **$0.00 marginal inference cost**.
- **Strict Document Isolation**: Metadata payload filtering enforces multi-tenant data boundaries and prevents cross-document vector leakage.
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

### End-to-End Processing Stages

#### 1. Ingestion & Metadata Layering

- PDFs are parsed in memory using character-recursive chunking with context overlap.
- Chunks, SHA-256 document signatures, token estimates, and page references are upserted into Qdrant Cloud vector payloads.

#### 2. Intent Routing & Semantic Cache Lookup

- Conversational queries are contextualized through query reformulation.
- Inbound query embeddings are compared against cached semantic representations in Upstash Redis.
- When cosine similarity meets the configured threshold (**≥ 88%**), cached answers can stream back immediately.

#### 3. Targeted Retrieval & Guardrail Filtering

- On cache misses, Qdrant executes vector search filtered strictly by the active `doc_hash`.
- Retrieved chunks pass through a confidence threshold cutoff to eliminate irrelevant context and reduce hallucination risk.

#### 4. Token Streaming & Telemetry

- High-throughput inference streams directly to the frontend via Server-Sent Events (SSE).
- Exact page citations and context metadata accompany every completion.

#### 5. Quality Triad Evaluation

When evaluation is enabled, the web app calls `POST /api/evaluate` after each new answer and shows the RAGAS scores beneath it. Cached answers and answers without retrieved passages are not scored. Hosted builds that omit `requirements-eval.txt` show "Not enabled".

- **Faithfulness**: Verifies that generated claims are grounded in the retrieved context.
- **Context Relevancy**: Measures the signal-to-noise ratio of the retrieved context.
- **Answer Correctness**: Assesses alignment with a reference answer. It is only computed when one is supplied, and the web app does not send one.

---

### Planned, Not Yet Active

- **Cross-encoder reranking**: a module exists in `backend/src/core/guardrails.py`, but the chat flow does not call it and its dependency (`sentence-transformers`) is not installed.

---

## Core Enterprise Capabilities

| Capability                | Technical Mechanism                                                                        | Business Impact                                                       |
| ------------------------- | ------------------------------------------------------------------------------------------ | --------------------------------------------------------------------- |
| **Cost Optimization**     | Upstash Redis semantic caching                                                             | Up to **60–80% cost reduction** on redundant organizational queries   |
| **Hallucination Control** | Relevance score floor (0.25) and a context-only prompt; cross-encoder reranking is planned | Keeps responses tied to retrieved source chunks                       |
| **Stateless Scalability** | Zero local disk dependencies, managed cloud layers                                         | Supports auto-scaling, cold reboots, and multi-region deployment      |
| **Auditability**          | Interactive page-level citations & payload inspection                                      | Improves compliance visibility for Legal, Security, and Finance teams |

---

## Tech Stack Overview

| Layer                    | Technology                                                        |
| ------------------------ | ----------------------------------------------------------------- |
| **Frontend**             | Next.js 14 (App Router), Tailwind CSS, React-Markdown, Remark-GFM |
| **Backend API**          | FastAPI, Pydantic v2, Python 3.11, Uvicorn                        |
| **LLM Engine**           | Groq Cloud (`llama-3.3-70b-versatile`)                            |
| **Vector Store**         | Qdrant Cloud (Managed Vector DB with Payload Layering)            |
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
GROQ_MODEL=llama-3.3-70b-versatile

QDRANT_URL=https://your-cluster.qdrant.io:6333
QDRANT_API_KEY=your_qdrant_api_key

UPSTASH_REDIS_REST_URL=https://your-db.upstash.io
UPSTASH_REDIS_REST_TOKEN=your_upstash_token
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
2. **Targeted retrieval** with a relevance floor reduces the amount of low-value context passed to the model.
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
