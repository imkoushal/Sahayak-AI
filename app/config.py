"""
Sahayak AI — Configuration Module
Loads environment variables and provides centralized config access.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from project root
_project_root = Path(__file__).resolve().parent.parent
load_dotenv(_project_root / ".env")


class Settings:
    """Application settings loaded from environment variables."""

    # ── API Keys ──────────────────────────────────────────────
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")

    # ── Twilio / WhatsApp ─────────────────────────────────────
    # Credentials from the Twilio console. Only required for signature
    # validation — replying via TwiML works with the free sandbox alone.
    TWILIO_ACCOUNT_SID: str = os.getenv("TWILIO_ACCOUNT_SID", "")
    TWILIO_AUTH_TOKEN: str = os.getenv("TWILIO_AUTH_TOKEN", "")
    # Your sandbox / business WhatsApp sender, e.g. "whatsapp:+14155238886"
    TWILIO_WHATSAPP_NUMBER: str = os.getenv("TWILIO_WHATSAPP_NUMBER", "")
    # Reject incoming webhooks whose X-Twilio-Signature doesn't verify.
    # Keep off for local testing; turn on in production.
    TWILIO_VALIDATE_SIGNATURE: bool = os.getenv(
        "TWILIO_VALIDATE_SIGNATURE", "false"
    ).strip().lower() in ("1", "true", "yes", "on")
    # Public HTTPS base URL Twilio calls (e.g. your ngrok/host URL). Used to
    # reconstruct the signed URL when the app sits behind a proxy/tunnel.
    PUBLIC_BASE_URL: str = os.getenv("PUBLIC_BASE_URL", "")

    # ── Vector Store ──────────────────────────────────────────
    VECTOR_STORE_DIR: str = os.getenv(
        "VECTOR_STORE_DIR",
        str(_project_root / "vector_store"),
    )

    # ── Embedding Model ───────────────────────────────────────
    # Multilingual model — critical for Hindi / regional language queries
    EMBEDDING_MODEL: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    # Backend used to run the embedding model:
    #   "torch" — sentence-transformers + PyTorch (dev default; ~800MB+ RAM)
    #   "onnx"  — onnxruntime + int8-quantized export of the SAME model
    #             (~⅓ the RAM, same retrieval quality — used in the Docker
    #             image so the app fits Render's 512MB free tier)
    EMBEDDING_BACKEND: str = os.getenv("EMBEDDING_BACKEND", "torch").strip().lower()

    # ── Groq LLM ──────────────────────────────────────────────
    LLM_MODEL: str = "llama-3.3-70b-versatile"
    LLM_MAX_TOKENS: int = 1024

    # ── RAG Retrieval ─────────────────────────────────────────
    RETRIEVAL_TOP_K: int = 5
    # Minimum cosine similarity for a chunk to count as a match.
    # Below this, results are discarded so off-topic queries ("what's
    # the weather?") hit the honest "no matching scheme" path instead
    # of feeding irrelevant context to the LLM.
    RETRIEVAL_MIN_SCORE: float = float(os.getenv("RETRIEVAL_MIN_SCORE", "0.25"))

    # ── App Server ────────────────────────────────────────────
    APP_HOST: str = os.getenv("APP_HOST", "0.0.0.0")
    APP_PORT: int = int(os.getenv("APP_PORT", "8000"))
    APP_ENV: str = os.getenv("APP_ENV", "development")
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

    # ── Paths ─────────────────────────────────────────────────
    DATA_RAW_DIR: Path = _project_root / "app" / "data" / "schemes_raw"
    DATA_PROCESSED_DIR: Path = _project_root / "app" / "data" / "schemes_processed"


settings = Settings()
