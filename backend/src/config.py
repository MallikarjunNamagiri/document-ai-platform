import os
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent


def load_env_file(path: Path) -> None:
    """Load KEY=VALUE pairs from a local .env file for development.
    Never overrides variables already set (hosting dashboards win) and is a no-op if the file is absent."""
    load_dotenv(path, override=False)


load_env_file(BACKEND_DIR / ".env")

if os.getenv("VERCEL"):
    DATA_DIR = Path("/tmp/data")
    # Only /tmp is writable on Vercel, and the embedding model download writes under HF_HOME.
    # Must run before huggingface_hub is imported, which reads this once.
    os.environ.setdefault("HF_HOME", "/tmp/huggingface")
else:
    DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
# RAGAS judge calls need room to finish: reasoning models spend completion tokens thinking.
EVAL_MAX_TOKENS = int(os.getenv("EVAL_MAX_TOKENS", "4096"))

QDRANT_URL = os.getenv("QDRANT_URL", "")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")

UPSTASH_REDIS_REST_URL = os.getenv("UPSTASH_REDIS_REST_URL", "")
UPSTASH_REDIS_REST_TOKEN = os.getenv("UPSTASH_REDIS_REST_TOKEN", "")

# Upload cap (MB). Configure via your host's environment settings, never a committed .env.
MAX_UPLOAD_BYTES = int(float(os.getenv("MAX_UPLOAD_MB", "25")) * 1024 * 1024)

# Basic guardrails applied to every question.
MAX_QUESTION_CHARS = int(os.getenv("MAX_QUESTION_CHARS", "1000"))
MIN_RELEVANCE_SCORE = float(os.getenv("MIN_RELEVANCE_SCORE", "0.25"))  # cosine similarity, 0..1

# For the reranker guardrail (not connected yet); a different scale from MIN_RELEVANCE_SCORE.
GUARDRAIL_CONFIDENCE_THRESHOLD = float(os.getenv("GUARDRAIL_CONFIDENCE_THRESHOLD", "0.45"))
SEMANTIC_SIMILARITY_THRESHOLD = float(os.getenv("SEMANTIC_SIMILARITY_THRESHOLD", "0.88"))

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

# Write only to /tmp if local caching is strictly needed
BASE_TEMP_DIR = Path("/tmp") if os.getenv("VERCEL") else Path(__file__).resolve().parent.parent / "data"
QUERY_JSON_PATH = str(BASE_TEMP_DIR / "cached_queries.json")