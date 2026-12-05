import logging
from typing import Optional

from src.core.models import get_reranker
from src.config import GUARDRAIL_CONFIDENCE_THRESHOLD, MAX_QUESTION_CHARS, MIN_RELEVANCE_SCORE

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


# Not wired into the chat flow yet: the reranker guardrail planned as the next step.

def rerank_documents_with_guardrail(
    query: str, 
    docs: list, 
    top_k: int = 3, 
    threshold: float = GUARDRAIL_CONFIDENCE_THRESHOLD
) -> list:
    """Reranks candidates and discards chunks falling below the logit confidence threshold."""
    if not docs:
        return []
    
    reranker = get_reranker()
    pairs = [[query, doc.page_content] for doc in docs]
    scores = reranker.predict(pairs)
    
    scored_docs = list(zip(docs, scores))
    scored_docs.sort(key=lambda x: x[1], reverse=True)
    
    filtered_docs = [doc for doc, score in scored_docs if score >= threshold]
    return filtered_docs[:top_k]