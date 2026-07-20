"""
Sahayak AI — FastAPI Application Entry Point

Voice-First Government Scheme Navigator
Phase 4: Text + Voice + WhatsApp Integration
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.models.schemas import HealthResponse
from app.routers import chat, voice, whatsapp

# ── Logging ───────────────────────────────────────────────────
logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL, logging.INFO),
    format="%(asctime)s │ %(levelname)-7s │ %(name)s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("sahayak")

# Single source of truth for the app version (was drifting between
# the FastAPI app, /health, and the schema default).
APP_VERSION = "0.5.0"


# ── Lifespan (startup / shutdown) ─────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("╔═══════════════════════════════════════════════╗")
    logger.info("║  SAHAYAK AI — Phase 5 (Deploy + 32 Schemes)     ║")
    logger.info("║  Voice-First Government Scheme Navigator      ║")
    logger.info("╚═══════════════════════════════════════════════╝")
    logger.info(f"  Environment : {settings.APP_ENV}")
    logger.info(f"  LLM model   : {settings.LLM_MODEL}")
    logger.info(f"  Vector store: {settings.VECTOR_STORE_DIR}")
    logger.info(f"  Web demo    : http://{settings.APP_HOST}:{settings.APP_PORT}/")
    logger.info(f"  WhatsApp    : http://{settings.APP_HOST}:{settings.APP_PORT}/webhook/whatsapp")
    logger.info(f"  API docs    : http://{settings.APP_HOST}:{settings.APP_PORT}/docs")
    yield
    # Shutdown
    logger.info("Sahayak AI shutting down …")


# ── App ───────────────────────────────────────────────────────
app = FastAPI(
    title="Sahayak AI",
    description=(
        "Voice-First Government Scheme Navigator — "
        "helps Indian citizens discover welfare schemes they qualify for "
        "using natural-language conversation."
    ),
    version=APP_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# ── CORS ──────────────────────────────────────────────────────
# Wildcard origins + credentials is an invalid combination per the CORS
# spec (Starlette silently drops the credentials header). The API uses
# no cookies, so credentials stay off; restrict origins via env if needed.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],        # tighten in production
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routers ───────────────────────────────────────────────────
app.include_router(chat.router)
app.include_router(voice.router)
app.include_router(whatsapp.router)


# ── Health Check ──────────────────────────────────────────────
@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["System"],
    summary="Health check",
)
async def health() -> HealthResponse:
    return HealthResponse(status="ok", version=APP_VERSION)


# ── Frontend (Web Demo) ──────────────────────────────────────
_frontend_dir = Path(__file__).resolve().parent.parent / "frontend"


@app.get("/", include_in_schema=False)
async def serve_frontend():
    """Serve the web demo at the root URL."""
    return FileResponse(_frontend_dir / "index.html")


# ── Run directly ──────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.APP_HOST,
        port=settings.APP_PORT,
        reload=(settings.APP_ENV == "development"),
    )
