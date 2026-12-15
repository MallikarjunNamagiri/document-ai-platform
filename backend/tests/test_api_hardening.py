"""P0 hardening: route registration, bounded uploads, document existence, honest listing and status."""
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from src.main import app
from tests.pdf_fixtures import make_pdf

client = TestClient(app, raise_server_exceptions=False)


# ---- routes -----------------------------------------------------------------------------------------------------

def test_api_routes_exist_only_under_the_api_prefix():
    paths = set(app.openapi()["paths"])
    assert {
        "/health", "/api/documents", "/api/documents/select", "/api/upload",
        "/api/chat/stream", "/api/status", "/api/evaluate",
    } <= paths
    unprefixed = {p for p in paths if not p.startswith("/api") and p != "/health"}
    assert unprefixed == set()


@pytest.mark.parametrize("path", ["/documents", "/upload", "/status", "/chat/stream", "/evaluate"])
def test_unprefixed_duplicates_are_gone(path):
    assert client.get(path).status_code == 404
    assert client.post(path).status_code == 404


# ---- upload -----------------------------------------------------------------------------------------------------

def test_upload_reads_at_most_limit_plus_one_byte(monkeypatch):
    import src.api.endpoints as ep
    from fastapi import UploadFile
    import io

    monkeypatch.setattr(ep, "MAX_UPLOAD_BYTES", 10)
    seen = {}

    class Spy(UploadFile):
        async def read(self, size=-1):
            seen["size"] = size
            return await super().read(size)

        async def close(self):
            seen["closed"] = True
            await super().close()

    import asyncio
    from fastapi import HTTPException

    upload = Spy(file=io.BytesIO(b"x" * 1000), filename="big.pdf")
    with pytest.raises(HTTPException) as exc:
        asyncio.run(ep.upload_document(upload))
    assert exc.value.status_code == 413
    assert seen == {"size": 11, "closed": True}


def test_exactly_at_the_limit_is_accepted(monkeypatch):
    import src.api.endpoints as ep

    pdf = make_pdf(["Some content here"])
    monkeypatch.setattr(ep, "MAX_UPLOAD_BYTES", len(pdf))
    monkeypatch.setattr(ep, "index_chunks_to_qdrant", lambda chunks, h, f: len(chunks))
    r = client.post("/api/upload", files={"file": ("a.pdf", pdf, "application/pdf")})
    assert r.status_code == 200

    monkeypatch.setattr(ep, "MAX_UPLOAD_BYTES", len(pdf) - 1)
    r = client.post("/api/upload", files={"file": ("a.pdf", pdf, "application/pdf")})
    assert r.status_code == 413


# ---- Qdrant listing / existence ---------------------------------------------------------------------------------

def _point(h, n):
    return SimpleNamespace(payload={"doc_hash": h, "doc_name": n})


class PagedQdrant:
    def __init__(self, pages, collections=("enterprise_documents",), fail=False):
        self.pages, self.collections, self.fail, self.offsets = pages, list(collections), fail, []

    def get_collections(self):
        if self.fail:
            raise ConnectionError("secret-host.example unreachable")
        return SimpleNamespace(collections=[SimpleNamespace(name=n) for n in self.collections])

    def scroll(self, collection_name, limit, offset=None, **kw):
        self.offsets.append(offset)
        i = 0 if offset is None else offset
        nxt = i + 1 if i + 1 < len(self.pages) else None
        return self.pages[i], nxt

    def count(self, collection_name, count_filter, exact):
        return SimpleNamespace(count=3)

    def create_payload_index(self, **kw):
        pass


def _use(monkeypatch, fake):
    import src.services.qdrant_ops as ops

    monkeypatch.setattr(ops, "get_qdrant_client", lambda: fake)


def test_listing_pages_through_every_scroll_result(monkeypatch):
    from src.services.qdrant_ops import get_registered_documents_from_qdrant

    fake = PagedQdrant([[_point("h1", "a.pdf"), _point("h1", "a.pdf")], [_point("h2", "b.pdf")], [_point("h1", "a.pdf")]])
    _use(monkeypatch, fake)
    docs = get_registered_documents_from_qdrant()
    assert fake.offsets == [None, 1, 2]
    assert docs == [{"name": "a.pdf", "hash": "h1", "chunks": 3}, {"name": "b.pdf", "hash": "h2", "chunks": 1}]


def test_missing_collection_is_an_empty_list_not_an_error(monkeypatch):
    from src.services.qdrant_ops import get_registered_documents_from_qdrant

    _use(monkeypatch, PagedQdrant([[]], collections=()))
    assert get_registered_documents_from_qdrant() == []


def test_unreachable_database_is_an_error_not_an_empty_list(monkeypatch):
    _use(monkeypatch, PagedQdrant([[]], fail=True))
    r = client.get("/api/documents")
    assert r.status_code == 502
    assert "secret-host" not in r.text


def test_empty_database_lists_no_documents(monkeypatch):
    _use(monkeypatch, PagedQdrant([[]]))
    r = client.get("/api/documents")
    assert r.status_code == 200
    assert r.json() == {"files": [], "documents": []}


def test_unconfigured_database_is_503(monkeypatch):
    monkeypatch.delenv("QDRANT_URL", raising=False)
    assert client.get("/api/documents").status_code == 503


# ---- select -----------------------------------------------------------------------------------------------------

@pytest.fixture
def two_docs(monkeypatch):
    _use(monkeypatch, PagedQdrant([[_point("h1", "a.pdf"), _point("h2", "b.pdf")]]))


def test_select_by_name_and_by_hash(two_docs):
    assert client.post("/api/documents/select", json={"filename": "b.pdf"}).json() == {"name": "b.pdf", "hash": "h2", "chunks": 1}
    assert client.post("/api/documents/select", json={"doc_hash": "h1"}).json()["name"] == "a.pdf"


@pytest.mark.parametrize("body", [{"filename": "nope.pdf"}, {"doc_hash": "made-up"}])
def test_selecting_an_unknown_document_is_404_with_no_fabricated_metadata(two_docs, body):
    r = client.post("/api/documents/select", json=body)
    assert r.status_code == 404
    assert "hash" not in r.json()


def test_select_needs_a_name_or_hash(two_docs):
    assert client.post("/api/documents/select", json={}).status_code == 400


# ---- chat -------------------------------------------------------------------------------------------------------

def test_chat_with_an_unknown_hash_is_404_before_any_llm_work(monkeypatch):
    import src.api.endpoints as ep

    monkeypatch.setattr(ep, "document_exists", lambda h: False)
    monkeypatch.setattr(ep, "get_llm", lambda: pytest.fail("LLM must not be touched"))
    r = client.post("/api/chat/stream", json={"question": "What is the deadline?", "document_hash": "nope"})
    assert r.status_code == 404


def test_chat_when_database_is_down_is_502(monkeypatch):
    import src.api.endpoints as ep
    from src.services.qdrant_ops import DocumentStoreUnavailable

    def down(h):
        raise DocumentStoreUnavailable("x")

    monkeypatch.setattr(ep, "document_exists", down)
    r = client.post("/api/chat/stream", json={"question": "What is the deadline?", "document_hash": "h"})
    assert r.status_code == 502


# ---- evaluate ---------------------------------------------------------------------------------------------------

def test_evaluate_rejects_oversized_input():
    r = client.post("/api/evaluate", json={"question": "q", "answer": "a", "contexts": ["c"] * 21})
    assert r.status_code == 422


# ---- status -----------------------------------------------------------------------------------------------------

def test_health_is_liveness_only():
    assert client.get("/health").json() == {"status": "ok"}


def _configure(monkeypatch, llm=True, qdrant=True):
    from src import config

    monkeypatch.setattr(config, "GROQ_API_KEY", "gsk_secret" if llm else "")
    monkeypatch.setattr(config, "QDRANT_URL", "https://secret-host.example" if qdrant else "")


def test_status_not_configured_is_not_reported_as_ready(monkeypatch):
    _configure(monkeypatch, llm=False, qdrant=False)
    body = client.get("/api/status").json()
    assert body["llm_configured"] is False and body["llm_connected"] is False
    assert body["vector_status"] == "Not configured"


def test_status_reports_failed_probes_without_leaking_details(monkeypatch):
    from src.services import health

    _configure(monkeypatch)

    def boom():
        raise ConnectionError("gsk_secret secret-host.example refused")

    monkeypatch.setattr(health, "probe_llm", boom)
    monkeypatch.setattr(health, "probe_qdrant", boom)
    r = client.get("/api/status")
    body = r.json()
    assert body["llm_configured"] is True and body["llm_connected"] is False
    assert body["vector_status"] == "Unavailable"
    assert "gsk_secret" not in r.text and "secret-host" not in r.text


def test_status_ready_when_probes_succeed(monkeypatch):
    _configure(monkeypatch)
    body = client.get("/api/status").json()
    assert body["llm_connected"] is True and body["vector_status"] == "Ready"


def test_probes_are_cached_between_status_requests(monkeypatch):
    from src.services import health

    _configure(monkeypatch)
    calls = []
    monkeypatch.setattr(health, "probe_llm", lambda: calls.append(1) or True)
    for _ in range(3):
        client.get("/api/status")
    assert len(calls) == 1


def test_llm_probe_sends_a_user_agent_and_the_bearer_key(monkeypatch, real_probe_llm):
    """Groq answers 403 to urllib's default User-Agent, which made a healthy provider look disconnected."""
    import urllib.request
    from src import config
    from src.services import health

    monkeypatch.setattr(config, "GROQ_API_KEY", "gsk_test")
    seen = {}

    class Resp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(request, timeout):
        seen["headers"] = {k.lower(): v for k, v in request.header_items()}
        seen["timeout"] = timeout
        return Resp()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    assert real_probe_llm() is True
    assert seen["headers"]["authorization"] == "Bearer gsk_test"
    assert seen["headers"]["user-agent"] and "urllib" not in seen["headers"]["user-agent"].lower()
    assert seen["timeout"] == health.PROBE_TIMEOUT_SECONDS
