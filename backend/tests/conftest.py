import sys
from pathlib import Path

# Make `import src...` work no matter where pytest is launched from.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


import pytest

from src.services import health as _health

_REAL_PROBE_LLM = _health.probe_llm  # captured before the autouse fixture below replaces it


@pytest.fixture
def real_probe_llm():
    return _REAL_PROBE_LLM


@pytest.fixture(autouse=True)
def reranker_off_by_default(monkeypatch):
    """The cross-encoder is a heavy model download. Tests that want it turn it on and fake the model."""
    import src.core.guardrails as guardrails

    monkeypatch.setattr(guardrails, "RERANK_ENABLED", False)


@pytest.fixture(autouse=True)
def external_services_faked(monkeypatch):
    """No test may reach Qdrant or Groq. Chat tests see every hash as an indexed document and status probes
    report healthy; tests about the unhappy paths override these."""
    import src.api.endpoints as endpoints
    from src.services import health

    monkeypatch.setattr(endpoints, "document_exists", lambda doc_hash: True)
    monkeypatch.setattr(health, "probe_llm", lambda: True)
    monkeypatch.setattr(health, "probe_qdrant", lambda: True)
    health.reset_cache()
    yield
    health.reset_cache()
