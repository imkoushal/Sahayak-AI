# ── Sahayak AI — Production image ─────────────────────────────
# Slim, low-RAM build: runs the embedding model through onnxruntime
# (int8-quantized ONNX export) instead of PyTorch, cutting runtime RAM
# to roughly a third so the app fits Render's 512MB free tier.
# The model files and the prebuilt vector store are baked in at build
# time, so the container starts fast with no runtime downloads or
# ingestion step.
FROM python:3.11-slim

# ── Environment ───────────────────────────────────────────────
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    # Run the embedding model via onnxruntime (see app/services/embedding.py)
    EMBEDDING_BACKEND=onnx \
    # Cache the Hugging Face model inside the image (owned by the app user below)
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

# ── Python dependencies ───────────────────────────────────────
# requirements-deploy.txt swaps torch + sentence-transformers for
# onnxruntime + tokenizers — much smaller install, much lower RAM.
# (If a future dependency needs to compile from source, add build-essential
#  via: apt-get update && apt-get install -y --no-install-recommends build-essential)
COPY requirements-deploy.txt .
RUN pip install --no-cache-dir -r requirements-deploy.txt

# ── Pre-download the embedding model (fast cold start) ────────
# Only the quantized ONNX export + tokenizer — not the full torch weights.
# Falls back to the fp32 export if the repo lacks the quantized file,
# mirroring the runtime logic in app/services/embedding.py.
RUN python <<'EOF'
from huggingface_hub import hf_hub_download

repo = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
hf_hub_download(repo, "tokenizer.json")
try:
    hf_hub_download(repo, "onnx/model_quint8_avx2.onnx")
except Exception:
    hf_hub_download(repo, "onnx/model.onnx")
EOF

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
