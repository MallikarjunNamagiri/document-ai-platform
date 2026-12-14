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


def test_model_caches_are_baked_into_the_image_and_not_shadowed_by_volumes():
    """Models are downloaded at build time under FASTEMBED_CACHE_PATH and HF_HOME. A compose volume over either
    would hide the baked files (and go stale after a rebuild), and FAISS/data mounts are obsolete."""
    dockerfile = (BACKEND / "Dockerfile").read_text()
    compose = (BACKEND.parent / "docker-compose.yml").read_text()
    assert "FASTEMBED_CACHE_PATH=/app/cache/fastembed" in dockerfile
    assert "HF_HOME=/app/cache/huggingface" in dockerfile
    for stale in ("faiss", "hf_cache", "/app/cache", "/app/data"):
        assert stale not in compose


def test_docker_build_context_excludes_local_data_and_indexes():
    ignore = (BACKEND / ".dockerignore").read_text().split()
    for entry in ("data/", "faiss_index/", "*.pdf", "*.faiss", ".env", ".env.*"):
        assert entry in ignore
