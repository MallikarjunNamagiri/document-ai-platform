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

# /api/evaluate spends judge-LLM quota, so its inputs are bounded.
EVAL_MAX_CONTEXTS = int(os.getenv("EVAL_MAX_CONTEXTS", "20"))
EVAL_MAX_CONTEXT_CHARS = int(os.getenv("EVAL_MAX_CONTEXT_CHARS", "8000"))
EVAL_MAX_TOTAL_CONTEXT_CHARS = int(os.getenv("EVAL_MAX_TOTAL_CONTEXT_CHARS", "40000"))

# Basic guardrails applied to every question.
MAX_QUESTION_CHARS = int(os.getenv("MAX_QUESTION_CHARS", "1000"))
MIN_RELEVANCE_SCORE = float(os.getenv("MIN_RELEVANCE_SCORE", "0.25"))  # cosine similarity, 0..1

# Passages sent to the model when the reranker is off.
RETRIEVAL_TOP_K = 4

# Cross-encoder reranker. Vector search fetches RERANK_CANDIDATES passages, the reranker keeps the best RERANK_TOP_K.
# On by default; it quietly stays off when sentence-transformers is not installed (see requirements-rerank.txt).
RERANK_ENABLED = os.getenv("RERANK_ENABLED", "true").strip().lower() not in ("0", "false", "no", "off")
RERANK_CANDIDATES = int(os.getenv("RERANK_CANDIDATES", "10"))
RERANK_TOP_K = int(os.getenv("RERANK_TOP_K", "3"))
# When the reranker keeps nothing (every score under the cutoff), send the best vector passages instead of answering
# "not found". Rescues vague questions the cross-encoder scores low on; the 0.25 floor still applies first.
# "What is the objective of this document?" has no matching chunk, so it is answered from the document's opening.
INTRO_QUESTIONS_ENABLED = os.getenv("INTRO_QUESTIONS_ENABLED", "true").strip().lower() not in ("0", "false", "no", "off")
INTRO_CHUNKS = int(os.getenv("INTRO_CHUNKS", "10"))
RERANK_FALLBACK_TO_VECTOR = os.getenv("RERANK_FALLBACK_TO_VECTOR", "true").strip().lower() not in ("0", "false", "no", "off")
# Raw cross-encoder score (a logit, roughly -11 to +7 for this model), NOT a 0..1 value like MIN_RELEVANCE_SCORE.
# -6 was picked from nine hand-made questions on one small document: the lowest score of a correct chunk was -3.19,
# but some unrelated chunks also scored above -6 (-1.83, -3.85, -4.5), so it is a loose cutoff. The reranker's main
# job is ordering; the cutoff only removes clear misses. Re-tune it on your own documents.
GUARDRAIL_CONFIDENCE_THRESHOLD = float(os.getenv("GUARDRAIL_CONFIDENCE_THRESHOLD", "-6.0"))
SEMANTIC_SIMILARITY_THRESHOLD = float(os.getenv("SEMANTIC_SIMILARITY_THRESHOLD", "0.88"))

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

# Write only to /tmp if local caching is strictly needed
BASE_TEMP_DIR = Path("/tmp") if os.getenv("VERCEL") else Path(__file__).resolve().parent.parent / "data"
QUERY_JSON_PATH = str(BASE_TEMP_DIR / "cached_queries.json")