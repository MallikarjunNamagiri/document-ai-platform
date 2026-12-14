import importlib.util
import logging
from typing import Optional

from src.core.models import get_reranker
from src.config import (
    GUARDRAIL_CONFIDENCE_THRESHOLD,
    MAX_QUESTION_CHARS,
    MIN_RELEVANCE_SCORE,
    RERANK_ENABLED,
    RERANK_FALLBACK_TO_VECTOR,
    RERANK_TOP_K,
    RETRIEVAL_TOP_K,
)

logger = logging.getLogger(__name__)


def question_problem(question: str) -> Optional[str]:
    """Why a (trimmed) question must be refused before any model call, or None if it is acceptable."""
    if not question:
        return "Please enter a question."
    if len(question) > MAX_QUESTION_CHARS:
        return f"Your question is too long (limit {MAX_QUESTION_CHARS} characters)."
    return None


def drop_weak_passages(docs: list) -> list:
    """Keeps passages whose vector similarity reaches MIN_RELEVANCE_SCORE. This removes only clearly
    unrelated text: it does not prove a passage answers the question, or check the model's answer."""
    kept = []
    for doc in docs:
        score = doc.metadata.get("score", 0.0)
        if score >= MIN_RELEVANCE_SCORE:
            kept.append(doc)
        else:
            logger.warning(
                "Guardrail dropped a passage: score %.3f below %.2f (page %s)",
                score, MIN_RELEVANCE_SCORE, doc.metadata.get("page_number"),
            )
    return kept


def reranker_enabled() -> bool:
    """On when switched on in the settings AND sentence-transformers is installed (checked without importing it)."""
    return RERANK_ENABLED and importlib.util.find_spec("sentence_transformers") is not None


def rerank_documents_with_guardrail(
    query: str,
    docs: list,
    top_k: int = 3,
    threshold: float = GUARDRAIL_CONFIDENCE_THRESHOLD
) -> list:
    """Reranks candidates and discards chunks scoring below the threshold.
    Scores are the cross-encoder's raw output (not 0..1); each kept passage records it as metadata["rerank_score"]."""
    if not docs:
        return []

    reranker = get_reranker()
    pairs = [[query, doc.page_content] for doc in docs]
    scores = reranker.predict(pairs)

    scored_docs = list(zip(docs, scores))
    scored_docs.sort(key=lambda x: x[1], reverse=True)

    filtered_docs = []
    for doc, score in scored_docs:
        if score >= threshold:
            doc.metadata["rerank_score"] = float(score)
            filtered_docs.append(doc)
    return filtered_docs[:top_k]


def rerank_passages(query: str, docs: list) -> list:
    """The chat flow's reranking step. Chat keeps working on the vector order if the model cannot load or run,
    and (unless switched off) when the reranker keeps nothing: a vague question can score low on every passage."""
    try:
        kept = rerank_documents_with_guardrail(query, docs, top_k=RERANK_TOP_K)
    except Exception:
        logger.exception("Reranker failed; using the vector search order instead")
        return docs[:RETRIEVAL_TOP_K]
    if not kept and docs and RERANK_FALLBACK_TO_VECTOR:
        logger.warning("Reranker kept nothing; falling back to the top %d vector passages", RETRIEVAL_TOP_K)
        return docs[:RETRIEVAL_TOP_K]
    return kept
