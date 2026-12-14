"""The answer prompt. Bump PROMPT_VERSION whenever the wording changes in a way that can change answers:
it is part of the semantic-cache namespace, so cached answers written under the old prompt stop being served."""

PROMPT_VERSION = "v1"

RAG_SYSTEM_PROMPT = (
    "You are an enterprise document assistant. Answer the question using ONLY the provided document excerpts. "
    "If not present, state so clearly.\n\nContext:\n{context}"
)
