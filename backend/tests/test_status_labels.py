"""/api/status feeds the on-screen engine card, so it must only describe what actually runs."""
import importlib.util

import pytest
from fastapi.testclient import TestClient

from src.api import endpoints
from src.main import app


@pytest.fixture
def status(monkeypatch):
    monkeypatch.setattr(endpoints, "get_cached_queries_count", lambda: 0)

    real_find_spec = importlib.util.find_spec

    def fetch(installed: set):
        def find_spec(name, *args):
            if name in ("ragas", "datasets", "sentence_transformers"):
                return object() if name in installed else None
            return real_find_spec(name, *args)

        monkeypatch.setattr(importlib.util, "find_spec", find_spec)
        return TestClient(app).get("/api/status").json()

    return fetch


def test_retrieval_is_described_as_plain_vector_search_when_the_reranker_is_off(status):
    assert status(set())["retrieval"] == "Vector (top 4)"


def test_retrieval_names_the_reranker_only_when_it_actually_runs(status, monkeypatch):
    from src.core import guardrails

    monkeypatch.setattr(guardrails, "RERANK_ENABLED", True)
    label = status({"sentence_transformers"})["retrieval"]
    assert label == "Vector (top 10) + reranker (keep 3)"


def test_guardrail_label_names_the_score_cutoff_that_is_applied(status):
    assert status(set())["guardrail"] == "Basic (min 0.25)"


@pytest.mark.parametrize(
    "installed, label",
    [(set(), "Not enabled"), ({"ragas"}, "Not enabled"), ({"ragas", "datasets"}, "RAGAS")],
)
def test_evaluation_is_only_claimed_when_its_libraries_are_installed(status, installed, label):
    assert status(installed)["evaluation"] == label
