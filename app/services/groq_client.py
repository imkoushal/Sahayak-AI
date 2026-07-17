"""
Sahayak AI — Shared Groq Client

Provides a lazily-created, module-level Groq client so services don't
recreate the client (and its HTTP connection pool) on every request.
"""

from __future__ import annotations

import groq

from app.config import settings

_client: groq.Groq | None = None


def get_groq_client() -> groq.Groq:
    """Return the shared Groq client, creating it on first use."""
    global _client
    if _client is None:
        _client = groq.Groq(api_key=settings.GROQ_API_KEY)
    return _client
