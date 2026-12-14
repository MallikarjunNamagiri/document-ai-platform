FROM python:3.11-slim

ENV PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/app/cache/fastembed \
    HF_HOME=/app/cache/huggingface

WORKDIR /app

# Runtime dependencies only by default (no PyTorch / RAGAS), so hosted images stay small.
# Build with INSTALL_EVAL=true (docker-compose does) to add the RAGAS extras for /api/evaluate.
ARG INSTALL_EVAL=false
COPY requirements.txt requirements-eval.txt requirements-rerank.txt ./
RUN if [ "$INSTALL_EVAL" = "true" ]; then pip install --no-cache-dir -r requirements-eval.txt;     else pip install --no-cache-dir -r requirements.txt; fi

# Build with INSTALL_RERANK=true (docker-compose does) to add the cross-encoder reranker (pulls in PyTorch, so large).
ARG INSTALL_RERANK=false
RUN if [ "$INSTALL_RERANK" = "true" ]; then pip install --no-cache-dir -r requirements-rerank.txt; fi

# Bake the ONNX embedding model into the image so the first upload does not download it.
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('sentence-transformers/all-MiniLM-L6-v2')"

# Bake the reranker model in too, when it is installed, so the first question does not wait for a download.
RUN if [ "$INSTALL_RERANK" = "true" ]; then python -c "from sentence_transformers import CrossEncoder; CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"; fi

COPY . .

EXPOSE 8000

# Render/Railway inject $PORT; fall back to 8000 for docker-compose/local use.
CMD ["sh", "-c", "uvicorn src.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
