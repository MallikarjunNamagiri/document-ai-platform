"""Honest service status for the dashboard.

Three separate questions, kept apart on purpose:
  * liveness      - the process answers (the /health route; no dependencies touched)
  * configuration - are the keys/URLs set (free, always accurate)
  * connectivity  - did the provider actually answer a cheap probe recently

Probes make a real network call, so results are cached for STATUS_CACHE_SECONDS: a dashboard that polls
/api/status does not hit Groq or Qdrant on every request. Failure details are logged, never returned,
so the frontend cannot see keys, URLs or provider error text.
"""
import logging
import threading
import time
import urllib.request
from typing import Callable, Dict

from src import config
from src.services.ingestion import get_qdrant_client

logger = logging.getLogger(__name__)

STATUS_CACHE_SECONDS = 60
PROBE_TIMEOUT_SECONDS = 3

_lock = threading.Lock()
_cache: Dict[str, tuple] = {}  # name -> (checked_at, ok)


def llm_configured() -> bool:
    return bool(config.GROQ_API_KEY)


def qdrant_configured() -> bool:
    return bool(config.QDRANT_URL)


def probe_llm() -> bool:
    """Lists models on Groq: authenticated, costs no tokens."""
    request = urllib.request.Request(
        "https://api.groq.com/openai/v1/models",
        # Groq's edge rejects urllib's default "Python-urllib" User-Agent with a 403, so identify the client.
        headers={"Authorization": f"Bearer {config.GROQ_API_KEY}", "User-Agent": "document-ai-platform/1.0"},
    )
    with urllib.request.urlopen(request, timeout=PROBE_TIMEOUT_SECONDS) as response:
        return 200 <= response.status < 300


def probe_qdrant() -> bool:
    get_qdrant_client().get_collections()
    return True


def _cached_probe(name: str, probe: Callable[[], bool]) -> bool:
    with _lock:
        hit = _cache.get(name)
        if hit and time.monotonic() - hit[0] < STATUS_CACHE_SECONDS:
            return hit[1]
    try:
        ok = bool(probe())
    except Exception as exc:  # reason is logged, not exposed
        logger.warning("%s connectivity probe failed: %s", name, type(exc).__name__)
        ok = False
    with _lock:
        _cache[name] = (time.monotonic(), ok)
    return ok


def reset_cache() -> None:
    with _lock:
        _cache.clear()


def service_status() -> dict:
    """Blocking (network). Call from a worker thread."""
    llm_ok = llm_configured() and _cached_probe("llm", probe_llm)
    vector_ok = qdrant_configured() and _cached_probe("qdrant", probe_qdrant)
    return {
        "llm_configured": llm_configured(),
        "llm_connected": llm_ok,
        "vector_configured": qdrant_configured(),
        "vector_status": "Ready" if vector_ok else ("Unavailable" if qdrant_configured() else "Not configured"),
    }
