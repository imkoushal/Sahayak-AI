"""
Sahayak AI — Chat Router

Provides the text-based /chat endpoint.
Phase 3: Supports multilingual queries and responses.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException
from fastapi.concurrency import run_in_threadpool

from app.models.schemas import ChatRequest, ChatResponse
from app.services.retrieval import retrieve_relevant_schemes
from app.services.answer_generation import generate_answer

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Chat"])


@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Ask about government schemes (text)",
    description=(
        "Send a natural-language question about government welfare "
        "schemes and receive an AI-generated answer citing the most "
        "relevant schemes from the knowledge base."
    ),
)
async def chat(request: ChatRequest) -> ChatResponse:
    """
    Full RAG pipeline for text queries:
    1. Retrieve relevant scheme chunks from vector store
    2. Generate answer via Groq Llama 3 (in user's language)
    3. Return answer + matched scheme names
    """
    try:
        # ── Step 1: Retrieve ──────────────────────────────────
        # Embedding + LLM calls are synchronous (CPU/network bound), so run
        # them in the threadpool to keep the event loop responsive.
        logger.info(f"Query received: {request.query[:100]}…")
        retrieved_chunks = await run_in_threadpool(
            retrieve_relevant_schemes, request.query
        )

        if not retrieved_chunks:
            return ChatResponse(
                answer=(
                    "I'm sorry, I couldn't find any government schemes "
                    "matching your question in my current database. "
                    "Please try rephrasing, or visit https://myscheme.gov.in "
                    "for a comprehensive search."
                ),
                matched_schemes=[],
            )

        # ── Step 2: Generate answer ───────────────────────────
        answer_text, matched_schemes = await run_in_threadpool(
            generate_answer,
            user_query=request.query,
            retrieved_chunks=retrieved_chunks,
            language=request.language,
        )

        logger.info(f"Matched schemes: {matched_schemes} (lang={request.language})")

        return ChatResponse(
            answer=answer_text,
            matched_schemes=matched_schemes,
            language=request.language,
        )

    except Exception as exc:
        logger.error(f"Chat endpoint error: {exc}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=(
                "Something went wrong while processing your question. "
                "Please try again in a moment."
            ),
        ) from exc
