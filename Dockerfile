# ── Sahayak AI — Production image ─────────────────────────────
# Bakes in the embedding model and the prebuilt vector store so the
# container starts fast with no runtime downloads or ingestion step.
FROM python:3.11-slim

# ── Environment ───────────────────────────────────────────────
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    # Cache the Hugging Face model inside the image (owned by the app user below)
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

# ── Python dependencies ───────────────────────────────────────
# Install the CPU-only build of PyTorch first, otherwise sentence-transformers
# pulls the multi-GB CUDA build we don't need for inference on a CPU host.
# (If a future dependency needs to compile from source, add build-essential
#  via: apt-get update && apt-get install -y --no-install-recommends build-essential)
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

# ── Pre-download the embedding model (fast cold start) ────────
# Must match Settings.EMBEDDING_MODEL in app/config.py.
RUN python -c "from sentence_transformers import SentenceTransformer; \
SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')"

# ── Application code + prebuilt vector store ──────────────────
COPY . .

# ── Run as a non-root user ────────────────────────────────────
RUN useradd --create-home --uid 1000 sahayak \
    && chown -R sahayak:sahayak /app
USER sahayak

EXPOSE 8000

# ── Health check (hits the app's /health endpoint) ───────────
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import os, sys, urllib.request; p = os.environ.get('PORT', '8000'); \
sys.exit(0 if urllib.request.urlopen(f'http://localhost:{p}/health').status == 200 else 1)"

# ── Run ───────────────────────────────────────────────────────
# Bind to $PORT when the host injects one (e.g. Render), else default to 8000.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
