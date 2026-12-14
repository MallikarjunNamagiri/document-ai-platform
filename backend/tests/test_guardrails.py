"""Basic guardrails: junk questions never reach the model, and very weak passages are never used as evidence."""
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from src.api import endpoints
from src.main import app


def passage(text: str, score: float) -> Document:
    return Document(page_content=text, metadata={"source": "s.pdf", "page_number": len(text), "score": score})


@pytest.fixture
def chat(monkeypatch):
    """Posts a question with the cloud services faked, and records what reached the model and the cache."""
    seen = SimpleNamespace(prompts=[], cached=[], rewrites=0, passages=[])

    class FakeLLM:
        async def astream(self, messages):
            seen.prompts.append("\n".join(m.content for m in messages))
            yield SimpleNamespace(content="model answer")

    def rewrite(question, history, llm):
        seen.rewrites += 1
        return question

    monkeypatch.setattr(endpoints, "get_llm", lambda: FakeLLM())
    monkeypatch.setattr(endpoints, "contextualize_question", rewrite)
    monkeypatch.setattr(endpoints, "check_semantic_cache", lambda *a: None)
    monkeypatch.setattr(endpoints, "store_semantic_cache", lambda *a: seen.cached.append(a))
    monkeypatch.setattr(endpoints, "search_qdrant_with_doc_filter", lambda *a, **k: seen.passages)

    def post(question: str, passages=None):
        seen.passages = [passage("relevant text", 0.6)] if passages is None else passages
        response = TestClient(app).post("/api/chat/stream", json={"question": question, "document_hash": "abc"})
        events = [
            json.loads(line[len("data: "):])
            for line in response.text.splitlines()
            if line.startswith("data: {")
        ]
        answer = "".join(e["content"] for e in events if e["type"] == "token")
        meta = next((e for e in events if e["type"] == "meta"), None)
        return SimpleNamespace(status=response.status_code, body=response.text, answer=answer, meta=meta, seen=seen)

    return post


@pytest.mark.parametrize("question", ["", "   \n  "])
def test_an_empty_question_is_rejected_before_any_model_call(chat, question):
    r = chat(question)

    assert r.status == 400
    assert "Please enter a question." in r.body
    assert (r.seen.rewrites, r.seen.prompts, r.seen.cached) == (0, [], [])


def test_an_over_long_question_is_rejected_and_the_limit_is_named(chat):
    r = chat("a" * 1001)

    assert r.status == 400
    assert "1000" in r.body
    assert (r.seen.rewrites, r.seen.prompts, r.seen.cached) == (0, [], [])


def test_a_question_at_the_length_limit_is_accepted(chat):
    assert chat("a" * 1000).answer == "model answer"


def test_weak_passages_never_reach_the_prompt_or_the_sources(chat):
    r = chat("who approves?", [passage("owners approve", 0.52), passage("unrelated cover page", 0.2499)])

    assert "owners approve" in r.seen.prompts[0]
    assert "unrelated cover page" not in r.seen.prompts[0]
    assert r.meta["sources"] == [{"source": "s.pdf", "page": len("owners approve")}]
    assert r.meta["contexts"] == ["owners approve"]


def test_a_passage_exactly_at_the_minimum_score_is_kept(chat):
    r = chat("who approves?", [passage("borderline text", 0.25)])

    assert "borderline text" in r.seen.prompts[0]


def test_when_every_passage_is_weak_the_model_is_not_asked_and_nothing_is_cached(chat):
    r = chat("tell me a joke", [passage("cover page", 0.17), passage("contents", 0.12)])

    assert r.answer == "I could not find relevant context in the selected document."
    assert r.meta["sources"] == []
    assert (r.seen.prompts, r.seen.cached) == ([], [])
