"""P1: cache versioning, RAG fallback/guardrail regressions, request validation, async streaming."""
import asyncio
import json
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from src import config
from src.api import endpoints
from src.core import cache, guardrails
from src.main import app


def passage(text, score=0.6):
    return Document(page_content=text, metadata={"source": "s.pdf", "page_number": 1, "score": score})


# ---------------------------------------------------------------- cache versioning

class Redis:
    def __init__(self):
        self.data = {}

    def hset(self, k, f, v):
        self.data.setdefault(k, {})[f] = v

    def hgetall(self, k):
        return dict(self.data.get(k, {}))

    def hlen(self, k):
        return len(self.data.get(k, {}))

    def keys(self, pattern):
        prefix = pattern.rstrip("*")
        return [k for k in self.data if k.startswith(prefix)]

    def expire(self, *a):
        pass


class Emb:
    def embed_query(self, text):
        return [1.0, 0.0]


@pytest.fixture
def redis(monkeypatch):
    r = Redis()
    monkeypatch.setattr(cache, "redis_client", r)
    monkeypatch.setattr(cache, "get_embeddings", lambda: Emb())
    return r


@pytest.mark.parametrize(
    "name, value",
    [
        ("EMBEDDING_MODEL", "other/embedder"),
        ("GROQ_MODEL", "other-llm"),
        ("RETRIEVAL_TOP_K", 9),
        ("RERANK_TOP_K", 7),
        ("RERANK_CANDIDATES", 30),
        ("GUARDRAIL_CONFIDENCE_THRESHOLD", -1.0),
        ("MIN_RELEVANCE_SCORE", 0.5),
    ],
)
def test_changing_a_setting_changes_the_cache_version(monkeypatch, name, value):
    before = cache.cache_version()
    monkeypatch.setattr(config, name, value)
    assert cache.cache_version() != before


def test_changing_the_prompt_version_changes_the_cache_version(monkeypatch):
    before = cache.cache_version()
    monkeypatch.setattr(cache, "PROMPT_VERSION", "v2")
    assert cache.cache_version() != before


def test_an_answer_cached_under_an_old_configuration_is_not_served(redis, monkeypatch):
    cache.store_semantic_cache("What is the limit?", "old answer", [], "doc")
    assert cache.check_semantic_cache("What is the limit?", "doc")["response"] == "old answer"

    monkeypatch.setattr(config, "GROQ_MODEL", "a-different-model")
    assert cache.check_semantic_cache("What is the limit?", "doc") is None
    assert cache.get_cached_queries_count() == 0  # the dashboard counts only the current namespace


def test_unversioned_legacy_entries_are_never_read(redis):
    entry = {"query": "What is the limit?", "answer": "legacy", "vector": [1.0, 0.0], "sources": []}
    redis.hset("cache:doc", "What is the limit?", json.dumps(entry))
    assert cache.check_semantic_cache("What is the limit?", "doc") is None


def test_the_number_negation_and_exclusion_safeguards_still_apply_when_versioned(redis):
    cache.store_semantic_cache("What does clause 6.2 require?", "answer", [], "doc")
    assert cache.check_semantic_cache("What does clause 6.3 require?", "doc") is None
    assert cache.check_semantic_cache("What does clause 6.2 require?", "doc") is not None


# ---------------------------------------------------------------- chat flow helpers

@pytest.fixture
def chat(monkeypatch):
    seen = SimpleNamespace(prompts=[], cached=[], rewrites=0)

    class LLM:
        def __init__(self, answer="model answer"):
            self.answer = answer

        async def astream(self, messages):
            seen.prompts.append(messages)
            yield SimpleNamespace(content=self.answer)

    monkeypatch.setattr(endpoints, "check_semantic_cache", lambda *a: None)
    monkeypatch.setattr(endpoints, "store_semantic_cache", lambda *a: seen.cached.append(a))
    monkeypatch.setattr(endpoints, "contextualize_question", lambda q, h, llm: q)

    def post(candidates, rerank=None, llm=None, history=None, reranking=True):
        monkeypatch.setattr(endpoints, "get_llm", lambda: llm or LLM())
        monkeypatch.setattr(endpoints, "search_qdrant_with_doc_filter", lambda q, h, top_k: candidates)
        monkeypatch.setattr(endpoints, "reranker_enabled", lambda: reranking)
        if rerank is not None:
            monkeypatch.setattr(endpoints, "rerank_passages", rerank)
        body = {"question": "who approves?", "document_hash": "abc"}
        if history is not None:
            body["chat_history"] = history
        r = TestClient(app).post("/api/chat/stream", json=body)
        events = [json.loads(l[6:]) for l in r.text.splitlines() if l.startswith("data: {")]
        return SimpleNamespace(
            status=r.status_code,
            answer="".join(e.get("content", "") for e in events if e["type"] == "token"),
            events=events,
            seen=seen,
        )

    post.LLM = LLM
    return post


NOT_FOUND = "I could not find relevant context in the selected document."


# ---------------------------------------------------------------- RAG guardrails

def test_all_passages_below_the_vector_floor_means_no_model_call_and_no_cache(chat):
    r = chat([passage("a", 0.05), passage("b", 0.2)])
    assert r.answer == NOT_FOUND
    assert r.seen.prompts == [] and r.seen.cached == []


def test_a_passage_at_exactly_the_floor_is_kept():
    kept = guardrails.drop_weak_passages([passage("edge", config.MIN_RELEVANCE_SCORE), passage("low", 0.0)])
    assert [d.page_content for d in kept] == ["edge"]


def test_the_correct_passage_is_retained_and_reaches_the_prompt(chat):
    good, noise = passage("Finance director approves"), passage("unrelated", 0.3)
    r = chat([good, noise], rerank=lambda q, docs: [good])
    prompt = "\n".join(m.content for m in r.seen.prompts[0])
    assert "Finance director approves" in prompt and "unrelated" not in prompt
    assert r.answer == "model answer"


def test_a_reranker_crash_still_answers_from_vector_order(chat, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("model missing")

    monkeypatch.setattr(guardrails, "rerank_documents_with_guardrail", boom)
    cands = [passage(str(i), 0.9 - i / 100) for i in range(8)]
    r = chat(cands, rerank=guardrails.rerank_passages)
    prompt = "\n".join(m.content for m in r.seen.prompts[0])
    assert r.answer == "model answer"
    assert "0" in prompt and "\n\n3" in prompt and "\n\n4" not in prompt  # top RETRIEVAL_TOP_K, vector order


def test_reranker_rejecting_everything_falls_back_to_vector_passages_by_default(chat, monkeypatch):
    monkeypatch.setattr(guardrails, "rerank_documents_with_guardrail", lambda *a, **k: [])
    r = chat([passage("vec-1"), passage("vec-2")], rerank=guardrails.rerank_passages)
    assert r.answer == "model answer"
    assert "vec-1" in "\n".join(m.content for m in r.seen.prompts[0])


def test_reranker_rejecting_everything_says_not_found_when_the_fallback_is_off(chat, monkeypatch):
    monkeypatch.setattr(guardrails, "RERANK_FALLBACK_TO_VECTOR", False)
    monkeypatch.setattr(guardrails, "rerank_documents_with_guardrail", lambda *a, **k: [])
    r = chat([passage("vec-1")], rerank=guardrails.rerank_passages)
    assert r.answer == NOT_FOUND and r.seen.prompts == []


def test_no_context_answer_has_empty_sources_and_is_not_cached(chat):
    r = chat([])
    meta = next(e for e in r.events if e["type"] == "meta")
    assert r.answer == NOT_FOUND and meta["sources"] == [] and meta["cached"] is False
    assert r.seen.cached == []


def test_the_prompt_restricts_the_model_to_the_excerpts_and_asks_it_to_admit_gaps(chat):
    r = chat([passage("Only this is known")], reranking=False)
    system, human = r.seen.prompts[0]
    assert "ONLY the provided document excerpts" in system.content
    assert "If not present, state so clearly" in system.content
    assert "Only this is known" in system.content
    assert human.content == "who approves?"


def test_an_answer_the_model_says_is_unsupported_is_passed_through_not_rewritten(chat):
    """The server cannot verify an answer; it relays what the model says. RAGAS scores exist for that."""
    llm = chat.LLM("The excerpts do not say.")
    r = chat([passage("x")], llm=llm, reranking=False)
    assert r.answer == "The excerpts do not say."


# ---------------------------------------------------------------- history / rewriting

def test_long_history_is_trimmed_not_rejected(chat):
    history = [{"role": "user" if i % 2 == 0 else "assistant", "content": "x" * 9000} for i in range(60)]
    r = chat([passage("x")], history=history, reranking=False)
    assert r.status == 200


def test_the_rewrite_runs_with_history_and_before_the_cache(monkeypatch, chat):
    order = []
    monkeypatch.setattr(endpoints, "contextualize_question", lambda q, h, llm: order.append(("rewrite", len(h))) or q)
    monkeypatch.setattr(endpoints, "check_semantic_cache", lambda *a: order.append(("cache",)) or {"response": "hit", "sources": []})
    monkeypatch.setattr(endpoints, "get_llm", lambda: chat.LLM())
    TestClient(app).post("/api/chat/stream", json={
        "question": "and clause 3?", "document_hash": "abc",
        "chat_history": [{"role": "user", "content": "about clause 2"}],
    })
    assert order == [("rewrite", 1), ("cache",)]  # a cache hit with history still paid for one rewrite call


# ---------------------------------------------------------------- validation

def test_evaluate_limits():
    c = TestClient(app)
    ok = {"question": "q", "answer": "a", "contexts": ["c"]}
    cases = {
        "too many contexts": {**ok, "contexts": ["c"] * (config.EVAL_MAX_CONTEXTS + 1)},
        "one context too long": {**ok, "contexts": ["c" * (config.EVAL_MAX_CONTEXT_CHARS + 1)]},
        "total too long": {**ok, "contexts": ["c" * config.EVAL_MAX_CONTEXT_CHARS] * (config.EVAL_MAX_TOTAL_CONTEXT_CHARS // config.EVAL_MAX_CONTEXT_CHARS + 1)},
        "answer too long": {**ok, "answer": "a" * 20001},
        "question too long": {**ok, "question": "q" * 2001},
    }
    for label, body in cases.items():
        assert c.post("/api/evaluate", json=body).status_code == 422, label


def test_evaluate_accepts_a_normal_request(monkeypatch):
    monkeypatch.setattr(endpoints, "run_ragas_evaluation", lambda *a: {"faithfulness": 1.0, "status": "ok"})
    r = TestClient(app).post("/api/evaluate", json={"question": "q", "answer": "a", "contexts": ["c"]})
    assert r.status_code == 200 and r.json()["faithfulness"] == 1.0


@pytest.mark.parametrize("body", [
    {"question": "q" * 10001, "document_hash": "h"},
    {"question": "q", "document_hash": "h" * 129},
    {"question": "q", "document_hash": ""},
])
def test_chat_payload_limits(body):
    assert TestClient(app).post("/api/chat/stream", json=body).status_code == 422


# ---------------------------------------------------------------- async streaming

def test_streaming_does_not_block_the_event_loop(chat, monkeypatch):
    """While the model is mid-answer the loop must stay free for other requests (the old sync loop held it)."""
    ticks = []

    class SlowLLM:
        async def astream(self, messages):
            for _ in range(5):
                await asyncio.sleep(0.05)
                yield SimpleNamespace(content="t")

    async def run():
        monkeypatch.setattr(endpoints, "get_llm", lambda: SlowLLM())
        monkeypatch.setattr(endpoints, "search_qdrant_with_doc_filter", lambda q, h, top_k: [passage("x")])
        monkeypatch.setattr(endpoints, "reranker_enabled", lambda: False)
        response = await endpoints.chat_stream(
            endpoints.QueryRequest(question="who approves?", document_hash="abc")
        )

        async def ticker():
            while True:
                ticks.append(time.monotonic())
                await asyncio.sleep(0.01)

        t = asyncio.create_task(ticker())
        body = [c async for c in response.body_iterator]
        t.cancel()
        return body

    body = asyncio.run(run())
    assert sum('"type": "token"' in b for b in body) == 5
    assert len(ticks) > 10  # the ticker kept running during a ~0.25s stream


def test_a_mid_stream_failure_is_reported_in_band_and_not_cached(chat):
    class Broken:
        async def astream(self, messages):
            yield SimpleNamespace(content="partial")
            raise RuntimeError("provider exploded: key=gsk_secret")

    r = chat([passage("x")], llm=Broken(), reranking=False)
    assert r.status == 200
    err = next(e for e in r.events if e["type"] == "error")
    assert "gsk_secret" not in json.dumps(err)
    assert r.seen.cached == []
    assert not any(e["type"] == "meta" for e in r.events)


def test_sources_and_cache_write_still_happen_after_a_successful_stream(chat):
    r = chat([passage("x")], reranking=False)
    meta = next(e for e in r.events if e["type"] == "meta")
    assert meta["sources"] == [{"source": "s.pdf", "page": 1}] and meta["contexts"] == ["x"]
    assert len(r.seen.cached) == 1 and r.seen.cached[0][1] == "model answer"
