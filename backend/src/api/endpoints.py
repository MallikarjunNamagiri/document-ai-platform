import json
import asyncio
import logging
from typing import List, Optional
from pydantic import BaseModel, Field, model_validator
from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse

from src.api.schemas import QueryRequest
from src.core.models import get_llm
from src.core.guardrails import question_problem, drop_weak_passages, reranker_enabled, rerank_passages
from src.core.cache import check_semantic_cache, store_semantic_cache, get_cached_queries_count
from src.services.router import is_greeting_query, is_document_intro_query, contextualize_question
from src.services.evaluator import run_ragas_evaluation, is_evaluation_available, EvaluationUnavailable
from src.services.ingestion import process_pdf_in_memory, index_chunks_to_qdrant, QdrantNotConfigured
from src.services.qdrant_ops import (
    get_registered_documents_from_qdrant, search_qdrant_with_doc_filter, fetch_document_opening,
    document_exists, DocumentStoreUnavailable,
)
from src.services import health
from src.config import (
    MAX_UPLOAD_BYTES, GROQ_MODEL, EVAL_MAX_CONTEXTS, EVAL_MAX_CONTEXT_CHARS, EVAL_MAX_TOTAL_CONTEXT_CHARS, SEMANTIC_SIMILARITY_THRESHOLD, MIN_RELEVANCE_SCORE,
    RETRIEVAL_TOP_K, RERANK_CANDIDATES, RERANK_TOP_K, INTRO_QUESTIONS_ENABLED, INTRO_CHUNKS,
)
from langchain_core.prompts import ChatPromptTemplate
from src.core.prompts import RAG_SYSTEM_PROMPT

router = APIRouter()
logger = logging.getLogger(__name__)


class SelectDocRequest(BaseModel):
    filename: Optional[str] = Field(default=None, max_length=512)
    doc_hash: Optional[str] = Field(default=None, max_length=128)
    doc_name: Optional[str] = Field(default=None, max_length=512)


class EvalRequest(BaseModel):
    # Every field is sent to the judge LLM, so bound them: this endpoint spends provider quota.
    question: str = Field(max_length=2000)
    answer: str = Field(max_length=20000)
    contexts: List[str] = Field(max_length=EVAL_MAX_CONTEXTS)
    ground_truth: Optional[str] = Field(default="", max_length=20000)

    @model_validator(mode="after")
    def _bounded_contexts(self):
        if any(len(c) > EVAL_MAX_CONTEXT_CHARS for c in self.contexts):
            raise ValueError(f"each context must be at most {EVAL_MAX_CONTEXT_CHARS} characters")
        if sum(len(c) for c in self.contexts) > EVAL_MAX_TOTAL_CONTEXT_CHARS:
            raise ValueError(f"contexts together must be at most {EVAL_MAX_TOTAL_CONTEXT_CHARS} characters")
        return self


def _vector_db_error(exc: Exception) -> HTTPException:
    """Maps a vector-store failure to a client-safe error. Details stay in the server log."""
    if isinstance(exc, QdrantNotConfigured):
        return HTTPException(status_code=503, detail=f"Vector database is not configured. {exc}")
    return HTTPException(status_code=502, detail="Vector database is unavailable. Please try again shortly.")

# 1. Zero-Disk Document List
@router.get("/documents")
async def list_documents():
    # An empty list means "nothing indexed"; an unreachable database is an error, never an empty list.
    try:
        docs = await asyncio.get_running_loop().run_in_executor(None, get_registered_documents_from_qdrant)
    except (QdrantNotConfigured, DocumentStoreUnavailable) as exc:
        raise _vector_db_error(exc)
    return {
        "files": [d["name"] for d in docs],
        "documents": docs
    }

# 2. In-Memory Upload -> Qdrant Metadata Layer
@router.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF documents are supported.")

    # Read at most one byte past the limit: enough to know it is too big without loading the whole file.
    try:
        file_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    finally:
        await file.close()
    if len(file_bytes) > MAX_UPLOAD_BYTES:
        limit_mb = MAX_UPLOAD_BYTES // (1024 * 1024)
        raise HTTPException(status_code=413, detail=f"File is too large (limit {limit_mb} MB).")

    try:
        chunks, doc_hash = process_pdf_in_memory(file_bytes, file.filename)
    except Exception:
        logger.exception("PDF parsing failed for %s", file.filename)
        raise HTTPException(
            status_code=400,
            detail="Could not read this PDF. It may be corrupted or password-protected.",
        )

    if not chunks:
        raise HTTPException(
            status_code=422,
            detail="No extractable text found. Scanned or image-only PDFs are not supported.",
        )

    try:
        indexed_count = index_chunks_to_qdrant(chunks, doc_hash, file.filename)
    except QdrantNotConfigured as exc:
        raise HTTPException(status_code=503, detail=f"Vector database is not configured. {exc}")
    except Exception:
        logger.exception("Indexing failed for %s", file.filename)
        raise HTTPException(
            status_code=502,
            detail="Vector database is unavailable. Please try again shortly.",
        )

    return {
        "name": file.filename,
        "hash": doc_hash,
        "chunks": indexed_count
    }

# 3. Stateless Streaming with Qdrant Metadata Retrieval
@router.post("/chat/stream")
async def chat_stream(payload: QueryRequest):
    question = payload.question.strip()
    doc_hash = payload.document_hash

    # Input guardrail: refuse before any model, cache or database work
    problem = question_problem(question)
    if problem:
        raise HTTPException(status_code=400, detail=problem)

    # Greeting Interceptor
    if is_greeting_query(question):
        async def greeting_generator():
            yield f"data: {json.dumps({'type': 'token', 'content': 'Hello! Ready to analyze your document. What would you like to know?'})}\n\n"
            yield f"data: {json.dumps({'type': 'meta', 'cached': False, 'sources': []})}\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(greeting_generator(), media_type="text/event-stream")

    if not doc_hash:
        raise HTTPException(status_code=400, detail="No active document selected. Please select or upload a document.")

    # A hash is an identifier, not a credential: only accept ones that name an indexed document.
    try:
        known = await asyncio.get_running_loop().run_in_executor(None, document_exists, doc_hash)
    except (QdrantNotConfigured, DocumentStoreUnavailable) as exc:
        raise _vector_db_error(exc)
    if not known:
        raise HTTPException(status_code=404, detail="Document not found. Please select or upload a document.")

    llm = get_llm()
    if llm is None:
        raise HTTPException(status_code=503, detail="LLM is not configured. Set GROQ_API_KEY in the backend environment.")
    # NOTE: with chat history, the question is first rewritten by the LLM (one model call), and that rewritten
    # question is what the cache is keyed on. So a cache hit saves retrieval and answer generation, but is NOT
    # free of model inference whenever history is present. It does not call the LLM when there is no history.
    # Blocking calls (LLM rewrite, embeddings + Redis) run in worker threads to keep the event loop free.
    loop = asyncio.get_running_loop()
    history = [t.model_dump() for t in payload.chat_history]
    search_query = await loop.run_in_executor(None, contextualize_question, question, history, llm)

    # Check Upstash Semantic Cache
    cache_hit = await loop.run_in_executor(None, check_semantic_cache, search_query, doc_hash, SEMANTIC_SIMILARITY_THRESHOLD)
    if cache_hit:
        async def cache_generator():
            yield f"data: {json.dumps({'type': 'token', 'content': cache_hit['response']})}\n\n"
            yield f"data: {json.dumps({'type': 'meta', 'cached': True, 'score': cache_hit.get('similarity_score', 1.0), 'sources': cache_hit.get('sources', [])})}\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(cache_generator(), media_type="text/event-stream")

    # Questions about the document as a whole ("what is its objective?") match no single chunk, so a search finds
    # only unrelated text. Read the document's opening (title, contents, summary) instead; if that fails, search.
    docs = []
    from_opening = False
    if INTRO_QUESTIONS_ENABLED and is_document_intro_query(search_query):
        docs = await loop.run_in_executor(None, fetch_document_opening, doc_hash, INTRO_CHUNKS)
        from_opening = bool(docs)

    if not from_opening:
        # Fetch relevant chunks directly from Qdrant metadata. With the reranker on, search wide and let it pick.
        reranking = reranker_enabled()
        try:
            docs = await loop.run_in_executor(
                None,
                lambda: search_qdrant_with_doc_filter(
                    search_query, doc_hash, top_k=RERANK_CANDIDATES if reranking else RETRIEVAL_TOP_K
                ),
            )
        except QdrantNotConfigured as exc:
            raise HTTPException(status_code=503, detail=f"Vector database is not configured. {exc}")
        except Exception:
            logger.exception("Document search failed")
            raise HTTPException(status_code=502, detail="Document search failed. Please try again shortly.")

        # Relevance guardrail: very weak passages are not used as evidence
        docs = drop_weak_passages(docs)

        # Reranker: a cross-encoder re-reads each surviving passage with the question and keeps the best few.
        # It runs after the floor above because that floor reads the vector score; the model is loaded on first use,
        # so run it in a worker thread instead of blocking the event loop.
        if reranking and docs:
            docs = await loop.run_in_executor(None, rerank_passages, search_query, docs)

    if not docs:
        async def empty_generator():
            fallback = "I could not find relevant context in the selected document."
            yield f"data: {json.dumps({'type': 'token', 'content': fallback})}\n\n"
            yield f"data: {json.dumps({'type': 'meta', 'cached': False, 'sources': []})}\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(empty_generator(), media_type="text/event-stream")

    prompt_tmpl = ChatPromptTemplate.from_messages([
        ("system", RAG_SYSTEM_PROMPT),
        ("human", "{input}")
    ])

    context_str = "\n\n".join(d.page_content for d in docs)
    messages = prompt_tmpl.format_messages(context=context_str, input=search_query)

    async def event_generator():
        full_text = ""
        try:
            # astream yields tokens without blocking the event loop (llm.stream would hold it for the whole answer)
            async for chunk in llm.astream(messages):
                if chunk.content:
                    full_text += chunk.content
                    yield f"data: {json.dumps({'type': 'token', 'content': chunk.content})}\n\n"
        except Exception:
            # Headers are already sent, so report the failure in-band. A partial answer is never cached.
            logger.exception("LLM streaming failed")
            yield f"data: {json.dumps({'type': 'error', 'message': 'The answer could not be completed. Please try again.'})}\n\n"
            yield "data: [DONE]\n\n"
            return

        sources = [{"source": d.metadata.get("source"), "page": d.metadata.get("page_number", 1)} for d in docs]
        if from_opening:  # ten chunks from four pages: one chip per page, not one per chunk
            sources = [dict(t) for t in dict.fromkeys(tuple(x.items()) for x in sources)]
        await loop.run_in_executor(None, store_semantic_cache, search_query, full_text, sources, doc_hash)

        context_texts = [d.page_content for d in docs]
        yield f"data: {json.dumps({'type': 'meta', 'cached': False, 'sources': sources, 'contexts': context_texts})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")

@router.get("/status")
async def get_system_status():
    loop = asyncio.get_running_loop()
    services = await loop.run_in_executor(None, health.service_status)
    cached_count = await loop.run_in_executor(None, get_cached_queries_count)
    return {
        "llm_provider": "Groq",
        "llm_configured": services["llm_configured"],
        "llm_connected": services["llm_connected"],  # a recent probe succeeded, not just "a key is set"
        "model": GROQ_MODEL,
        "vector_db": "Qdrant Cloud",
        "vector_configured": services["vector_configured"],
        "vector_status": services["vector_status"],  # Ready | Unavailable | Not configured
        "retrieval": (
            f"Vector (top {RERANK_CANDIDATES}) + reranker (keep {RERANK_TOP_K})"
            if reranker_enabled() else f"Vector (top {RETRIEVAL_TOP_K})"
        ),
        "guardrail": f"Basic (min {MIN_RELEVANCE_SCORE:.2f})",
        "evaluation": "RAGAS" if is_evaluation_available() else "Not enabled",
        "semantic_cache_count": "Unavailable" if cached_count is None else f"{cached_count} cached",
        "match_threshold": f"{int(SEMANTIC_SIMILARITY_THRESHOLD * 100)}%"
    }

@router.post("/evaluate")
async def evaluate_rag_turn(payload: EvalRequest):
    loop = asyncio.get_event_loop()
    try:
        return await loop.run_in_executor(
            None, run_ragas_evaluation, payload.question, payload.answer, payload.contexts, payload.ground_truth
        )
    except EvaluationUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc))

@router.post("/documents/select")
async def select_document(payload: SelectDocRequest):
    # Look up by hash (exact) or by filename. Only documents that are actually indexed can be selected.
    name = payload.filename or payload.doc_name
    if not (name or payload.doc_hash):
        raise HTTPException(status_code=400, detail="Provide a document name or hash.")
    try:
        registered = await asyncio.get_running_loop().run_in_executor(None, get_registered_documents_from_qdrant)
    except (QdrantNotConfigured, DocumentStoreUnavailable) as exc:
        raise _vector_db_error(exc)

    if payload.doc_hash:
        matched = next((d for d in registered if d["hash"] == payload.doc_hash), None)
    else:
        matched = next((d for d in registered if d["name"] == name), None)
    if not matched:
        raise HTTPException(status_code=404, detail="Document not found.")

    return {"name": matched["name"], "hash": matched["hash"], "chunks": matched["chunks"]}
