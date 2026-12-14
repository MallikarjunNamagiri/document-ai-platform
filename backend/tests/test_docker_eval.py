"""Local Docker must ship the RAGAS extras; the default image (used by hosts) must stay lean."""
from pathlib import Path

BACKEND = Path(__file__).resolve().parent.parent


def test_dockerfile_installs_eval_extras_only_when_asked():
    dockerfile = (BACKEND / "Dockerfile").read_text()
    assert "ARG INSTALL_EVAL=false" in dockerfile
    assert "requirements-eval.txt" in dockerfile


def test_compose_asks_for_the_eval_extras():
    compose = (BACKEND.parent / "docker-compose.yml").read_text()
    assert 'INSTALL_EVAL: "true"' in compose


def test_dockerfile_installs_the_reranker_only_when_asked():
    dockerfile = (BACKEND / "Dockerfile").read_text()
    assert "ARG INSTALL_RERANK=false" in dockerfile
    assert "requirements-rerank.txt" in dockerfile


def test_compose_asks_for_the_reranker():
    compose = (BACKEND.parent / "docker-compose.yml").read_text()
    assert 'INSTALL_RERANK: "true"' in compose
