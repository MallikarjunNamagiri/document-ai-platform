"""'What is the objective of this document?' cannot be found by similarity search: no chunk is about 'the objective'.
Such questions are answered from the document's opening chunks (title, contents, executive summary) instead."""
import hashlib
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from src.api import endpoints
from src.main import app
from src.services import qdrant_ops
from src.services.router import is_document_intro_query


# ---------- detecting the question ----------

@pytest.mark.parametrize("question", [
    "what is the objective of the given knowledge source?",
    "What is the purpose of this document?",
    "what is the aim of this report",
    "What is this document about?",
    "what's this pdf about",
    "what are the goals of the study?",
    "Give me a summary of the document",
])
def test_questions_about_the_document_as_a_whole_are_detected(question):
    assert is_document_intro_query(question) is True


@pytest.mark.parametrize("question", [
    "What is the purpose of the expense policy?",   # a topic inside the document
    "who approves remote work?",
    "what is the objective of the VPN rule",
    "summarize the leave policy",                    # a summary of one topic still needs search
    "how many days of leave do I get",
])
def test_specific_questions_still_go_through_search(question):
    assert is_document_intro_query(question) is False


# ---------- fetching the opening chunks ----------

class FakeClient:
    def __init__(self, payloads):
        self.payloads = payloads
        self.asked = None

    def retrieve(self, collection_name, ids, with_payload=True, **kw):
        self.asked = list(ids)
        return [SimpleNamespace(id=i, payload=self.payloads[i]) for i in ids if i in self.payloads]


def chunk_id(doc_hash, idx):
    return hashlib.md5(f"{doc_hash}_{idx}".encode()).hexdigest()


def test_the_opening_chunks_are_fetched_by_their_ids_and_returned_in_document_order(monkeypatch):
    payloads = {
        chunk_id("h", i): {"page_content": f"chunk {i}", "doc_name": "d.pdf", "page_number": i + 1, "chunk_index": i}
        for i in range(3)
    }
    fake = FakeClient(payloads)
    monkeypatch.setattr(qdrant_ops, "get_qdrant_client", lambda: fake)

    docs = qdrant_ops.fetch_document_opening("h", 5)

    assert fake.asked == [chunk_id("h", i) for i in range(5)]
    assert [d.page_content for d in docs] == ["chunk 0", "chunk 1", "chunk 2"]
    assert [d.metadata["page_number"] for d in docs] == [1, 2, 3]
    assert docs[0].metadata["source"] == "d.pdf"


def test_a_failed_fetch_returns_nothing_so_the_normal_search_can_take_over(monkeypatch):
    class Boom:
        def retrieve(self, *a, **k):
            raise RuntimeError("qdrant down")

    monkeypatch.setattr(qdrant_ops, "get_qdrant_client", lambda: Boom())

    assert qdrant_ops.fetch_document_opening("h", 5) == []


# ---------- chat flow ----------

def opening(text: str, page: int = 1) -> Document:
    return Document(page_content=text, metadata={"source": "s.pdf", "page_number": page})


@pytest.fixture
def chat(monkeypatch):
    seen = SimpleNamespace(prompts=[], searched=False, fetched=None)

    class FakeLLM:
        async def astream(self, messages):
            seen.prompts.append("\n".join(m.content for m in messages))
            yield SimpleNamespace(content="model answer")

    def search(query, doc_hash, top_k):
        seen.searched = True
        return [Document(page_content="from search", metadata={"source": "s.pdf", "page_number": 9, "score": 0.9})]

    monkeypatch.setattr(endpoints, "get_llm", lambda: FakeLLM())
    monkeypatch.setattr(endpoints, "contextualize_question", lambda q, h, llm: q)
    monkeypatch.setattr(endpoints, "check_semantic_cache", lambda *a: None)
    monkeypatch.setattr(endpoints, "store_semantic_cache", lambda *a: None)
    monkeypatch.setattr(endpoints, "search_qdrant_with_doc_filter", search)

    def post(question, opening_docs):
        def fetch(doc_hash, n):
            seen.fetched = n
            return opening_docs

        monkeypatch.setattr(endpoints, "fetch_document_opening", fetch)
        response = TestClient(app).post("/api/chat/stream", json={"question": question, "document_hash": "abc"})
        events = [json.loads(l[6:]) for l in response.text.splitlines() if l.startswith("data: {")]
        return SimpleNamespace(
            meta=next(e for e in events if e["type"] == "meta"),
            seen=seen,
        )

    return post


def test_an_objective_question_is_answered_from_the_opening_chunks_not_from_search(chat):
    from src.config import INTRO_CHUNKS

    r = chat("what is the objective of the given knowledge source?", [opening("Executive summary text", 4)])

    assert r.seen.fetched == INTRO_CHUNKS
    assert r.seen.searched is False
    assert "Executive summary text" in r.seen.prompts[0]
    assert r.meta["sources"] == [{"source": "s.pdf", "page": 4}]


def test_a_specific_question_still_uses_search(chat):
    r = chat("who approves remote work?", [opening("Executive summary text")])

    assert r.seen.fetched is None
    assert r.seen.searched is True


def test_if_the_opening_cannot_be_fetched_the_normal_search_runs(chat):
    r = chat("what is the objective of this document?", [])

    assert r.seen.searched is True
    assert "from search" in r.seen.prompts[0]


def test_the_feature_can_be_switched_off(chat, monkeypatch):
    monkeypatch.setattr(endpoints, "INTRO_QUESTIONS_ENABLED", False)

    r = chat("what is the objective of this document?", [opening("Executive summary text")])

    assert r.seen.fetched is None
    assert r.seen.searched is True
