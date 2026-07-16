"""
Sahayak AI — Pydantic Request / Response Schemas
"""

from pydantic import BaseModel, Field


# ── Chat Endpoint ─────────────────────────────────────────────

class ChatRequest(BaseModel):
    """Incoming user query for the /chat endpoint."""
    query: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Natural-language question about government schemes.",
        json_schema_extra={"examples": ["I am a farmer whose crop failed, what help can I get?"]},
    )
    language: str = Field(
        default="en",
        description="Language code for the response (e.g. 'en', 'hi', 'bn', 'ta'). Default: English.",
    )


class ChatResponse(BaseModel):
    """Response from the /chat endpoint."""
    answer: str = Field(
        ...,
        description="AI-generated answer explaining relevant schemes.",
    )
    matched_schemes: list[str] = Field(
        default_factory=list,
        description="Names of schemes that matched the query.",
    )
    language: str = Field(
        default="en",
        description="Language the answer was generated in.",
    )


# ── Scheme Data Model ────────────────────────────────────────

class SchemeDocument(BaseModel):
    """Structured representation of a single government scheme."""
    name: str
    category: str
    eligibility: str
    documents_needed: str
    process: str
    link: str
    state: str = "Central"  # "Central" or specific state name


# ── Health Check ──────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str = "ok"
    version: str = "0.3.0"
