"""The cross-encoder reranker is part of the chat flow: wide vector search, weak-passage floor, then rerank."""
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from src.api import endpoints
from src.core import guardrails
from src.main import app


def passage(text: str, score: float) -> Document:
    return Document(page_content=text, metadata={"source": "s.pdf", "page_number": 1, "score": score})


class FakeReranker:
    """Scores a pair by looking its chunk text up in a table (raw logits, like the real cross-encoder)."""

    def __init__(self, table):
        self.table = table
        self.seen = []

    def predict(self, pairs):
        self.seen.append([p[1] for p in pairs])
        return [self.table[p[1]] for p in pairs]


# ---------- rerank_documents_with_guardrail ----------

def test_rerank_sorts_by_score_keeps_top_k_and_records_the_score(monkeypatch):
    fake = FakeReranker({"a": -2.0, "b": 5.0, "c": 1.0, "d": 3.0})
    monkeypatch.setattr(guardrails, "get_reranker", lambda: fake)
    docs = [passage(t, 0.5) for t in "abcd"]

    kept = guardrails.rerank_documents_with_guardrail("q", docs, top_k=2, threshold=-6.0)

    assert [d.page_content for d in kept] == ["b", "d"]
    assert [d.metadata["rerank_score"] for d in kept] == [5.0, 3.0]


def test_rerank_drops_passages_below_the_threshold_on_the_raw_score_scale(monkeypatch):
    fake = FakeReranker({"right": -3.19, "wrong": -7.72})
    monkeypatch.setattr(guardrails, "get_reranker", lambda: fake)

    kept = guardrails.rerank_documents_with_guardrail(
        "q", [passage("wrong", 0.5), passage("right", 0.5)], threshold=-6.0
    )

    assert [d.page_content for d in kept] == ["right"]


def test_the_default_threshold_keeps_a_negative_but_relevant_score():
    """The old default (0.45) assumed a 0..1 scale; this model returns logits (about -11 to +7)."""
    from src.config import GUARDRAIL_CONFIDENCE_THRESHOLD

    assert GUARDRAIL_CONFIDENCE_THRESHOLD < -3.19


def test_rerank_of_nothing_never_loads_the_model(monkeypatch):
    def boom():
        raise AssertionError("model must not load")

    monkeypatch.setattr(guardrails, "get_reranker", boom)
    assert guardrails.rerank_documents_with_guardrail("q", []) == []


# ---------- reranker_enabled ----------

def test_reranker_is_off_when_switched_off_even_if_installed(monkeypatch):
    monkeypatch.setattr(guardrails, "RERANK_ENABLED", False)
    assert guardrails.reranker_enabled() is False


def test_reranker_is_off_when_sentence_transformers_is_not_installed(monkeypatch):
    import importlib.util

    real = importlib.util.find_spec
    monkeypatch.setattr(guardrails, "RERANK_ENABLED", True)
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name, *a: None if name == "sentence_transformers" else real(name, *a)
    )
    assert guardrails.reranker_enabled() is False


# ---------- chat flow ----------

@pytest.fixture
def chat(monkeypatch):
    seen = SimpleNamespace(prompts=[], cached=[], search_k=None, reranked_input=None)

    class FakeLLM:
        async def astream(self, messages):
            seen.prompts.append("\n".join(m.content for m in messages))
            yield SimpleNamespace(content="model answer")

    monkeypatch.setattr(endpoints, "get_llm", lambda: FakeLLM())
    monkeypatch.setattr(endpoints, "contextualize_question", lambda q, h, llm: q)
    monkeypatch.setattr(endpoints, "check_semantic_cache", lambda *a: None)
    monkeypatch.setattr(endpoints, "store_semantic_cache", lambda *a: seen.cached.append(a))

    def post(candidates, rerank_result=None, rerank_raises=False, enabled=True):
        def search(query, doc_hash, top_k):
            seen.search_k = top_k
            return candidates

        def rerank(query, docs):
            seen.reranked_input = [d.page_content for d in docs]
            if rerank_raises:
                raise RuntimeError("model download failed")
            return rerank_result

        monkeypatch.setattr(endpoints, "search_qdrant_with_doc_filter", search)
        monkeypatch.setattr(endpoints, "reranker_enabled", lambda: enabled)
        monkeypatch.setattr(endpoints, "rerank_passages", rerank)
        response = TestClient(app).post("/api/chat/stream", json={"question": "who approves?", "document_hash": "abc"})
        events = [json.loads(l[6:]) for l in response.text.splitlines() if l.startswith("data: {")]
        return SimpleNamespace(
            status=response.status_code,
            answer="".join(e["content"] for e in events if e["type"] == "token"),
            meta=next((e for e in events if e["type"] == "meta"), None),
            seen=seen,
        )

    return post


def test_with_the_reranker_on_search_is_wide_and_the_prompt_uses_the_reranked_passages(chat):
    from src.config import RERANK_CANDIDATES

    cands = [passage("first by vector", 0.6), passage("best by reranker", 0.5), passage("also fine", 0.4)]
    r = chat(cands, rerank_result=[cands[1], cands[2]])

    assert r.seen.search_k == RERANK_CANDIDATES
    assert "best by reranker" in r.seen.prompts[0] and "also fine" in r.seen.prompts[0]
    assert "first by vector" not in r.seen.prompts[0]
    assert r.meta["contexts"] == ["best by reranker", "also fine"]


def test_weak_passages_are_dropped_before_the_reranker_sees_them(chat):
    cands = [passage("good", 0.6), passage("cover page", 0.1)]
    r = chat(cands, rerank_result=[cands[0]])

    assert r.seen.reranked_input == ["good"]


def test_if_the_reranker_keeps_nothing_the_model_is_not_asked_and_nothing_is_cached(chat):
    r = chat([passage("x", 0.6)], rerank_result=[])

    assert r.answer == "I could not find relevant context in the selected document."
    assert (r.seen.prompts, r.seen.cached) == ([], [])


def test_with_the_reranker_off_the_old_flow_is_unchanged(chat):
    from src.api.endpoints import RETRIEVAL_TOP_K

    r = chat([passage("only", 0.6)], enabled=False)

    assert r.seen.search_k == RETRIEVAL_TOP_K
    assert r.seen.reranked_input is None
    assert r.answer == "model answer"


def test_when_every_candidate_is_weak_the_reranker_is_not_called(chat):
    r = chat([passage("cover", 0.1)])

    assert r.seen.reranked_input is None
    assert r.answer == "I could not find relevant context in the selected document."


# ---------- rerank_passages (failure handling) ----------

def test_a_reranker_failure_falls_back_to_the_vector_order(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("model download failed")

    monkeypatch.setattr(guardrails, "rerank_documents_with_guardrail", boom)
    docs = [passage(str(i), 0.9 - i / 100) for i in range(8)]

    out = guardrails.rerank_passages("q", docs)

    assert [d.page_content for d in out] == ["0", "1", "2", "3"]  # RETRIEVAL_TOP_K, original vector order


def test_rerank_passages_uses_the_configured_final_count(monkeypatch):
    from src.config import RERANK_TOP_K

    captured = {}

    def fake(query, docs, top_k, threshold=None):
        captured["top_k"] = top_k
        return docs[:top_k]

    monkeypatch.setattr(guardrails, "rerank_documents_with_guardrail", fake)
    guardrails.rerank_passages("q", [passage("a", 0.5)])
    assert captured["top_k"] == RERANK_TOP_K


def test_when_the_reranker_keeps_nothing_the_vector_passages_are_used(monkeypatch):
    monkeypatch.setattr(guardrails, "rerank_documents_with_guardrail", lambda *a, **k: [])
    docs = [passage(str(i), 0.9 - i / 100) for i in range(6)]

    out = guardrails.rerank_passages("q", docs)

    assert [d.page_content for d in out] == ["0", "1", "2", "3"]
    assert "rerank_score" not in out[0].metadata


def test_the_fallback_can_be_switched_off(monkeypatch):
    monkeypatch.setattr(guardrails, "RERANK_FALLBACK_TO_VECTOR", False)
    monkeypatch.setattr(guardrails, "rerank_documents_with_guardrail", lambda *a, **k: [])

    assert guardrails.rerank_passages("q", [passage("a", 0.9)]) == []


def test_a_real_rerank_result_is_never_replaced_by_the_fallback(monkeypatch):
    best = passage("best", 0.5)
    monkeypatch.setattr(guardrails, "rerank_documents_with_guardrail", lambda *a, **k: [best])

    assert guardrails.rerank_passages("q", [passage("a", 0.9), best]) == [best]
