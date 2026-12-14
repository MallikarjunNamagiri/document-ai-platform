import sys
from pathlib import Path

# Make `import src...` work no matter where pytest is launched from.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


import pytest


@pytest.fixture(autouse=True)
def reranker_off_by_default(monkeypatch):
    """The cross-encoder is a heavy model download. Tests that want it turn it on and fake the model."""
    import src.core.guardrails as guardrails

    monkeypatch.setattr(guardrails, "RERANK_ENABLED", False)
