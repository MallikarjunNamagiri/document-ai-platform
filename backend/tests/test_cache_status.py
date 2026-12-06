"""The engine card must not report "0 cached" when Redis cannot be reached: that hides a broken cache."""
import pytest
from fastapi.testclient import TestClient

from src.api import endpoints
from src.core import cache
from src.main import app


class UnreachableRedis:
    def keys(self, pattern):
        raise OSError("Name or service not known")


class InMemoryRedis:
    def __init__(self):
        self.data = {}

    def hset(self, key, field, value):
        self.data.setdefault(key, {})[field] = value

    def hgetall(self, key):
        return dict(self.data.get(key, {}))

    def hlen(self, key):
        return len(self.data.get(key, {}))

    def keys(self, pattern):
        return list(self.data)

    def expire(self, key, seconds):
        pass


class SameVectorEmbeddings:
    def embed_query(self, text):
        return [1.0, 0.0]


def _label():
    return TestClient(app).get("/api/status").json()["semantic_cache_count"]


@pytest.mark.parametrize("client", [UnreachableRedis(), None], ids=["unreachable", "not-configured"])
def test_status_says_unavailable_when_the_cache_cannot_be_used(monkeypatch, client):
    monkeypatch.setattr(cache, "redis_client", client)

    assert _label() == "Unavailable"


def test_a_stored_answer_is_counted_and_found_again(monkeypatch):
    monkeypatch.setattr(cache, "redis_client", InMemoryRedis())
    monkeypatch.setattr(cache, "get_embeddings", lambda: SameVectorEmbeddings())
    assert _label() == "0 cached"

    cache.store_semantic_cache("What is it?", "An answer", [], "doc")

    assert _label() == "1 cached"
    assert cache.check_semantic_cache("What is it?", "doc")["response"] == "An answer"
