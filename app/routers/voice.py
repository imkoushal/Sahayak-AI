"""
Sahayak AI — Voice Chat Router

Provides the /voice-chat endpoint:
  Audio file upload → Whisper transcription → RAG retrieval →
  LLM answer generation → TTS synthesis → Audio response
"""

from __future__ import annotations

import logging
from urllib.parse import quote

from fastapi import APIRouter, HTTPException, UploadFile, File
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response

from app.services.transcription import transcribe_audio
from app.services.retrieval import retrieve_relevant_schemes
from app.services.answer_generation import generate_answer
from app.services.speech_synthesis import synthesize_speech

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Voice"])


@router.post(
    "/voice-chat",
    summary="Ask about government schemes (voice)",
    description=(
        "Upload an audio file (WAV, MP3, WebM, etc.). The system "
        "transcribes it, finds matching schemes via RAG, generates "
        "an answer, and returns spoken audio + transcript."
    ),
    responses={
        200: {
            "content": {"audio/mpeg": {}},
            "description": "MP3 audio response with answer spoken aloud.",
        }
    },
)
async def voice_chat(
    audio: UploadFile = File(
        ..., description="Audio file (WAV, MP3, WebM, OGG, etc.)"
    ),
):
    """
    Full voice pipeline:
    1. Transcribe audio → text (Groq Whisper)
    2. Retrieve relevant schemes (vector search)
    3. Generate answer (Groq LLM)
    4. Synthesize answer → audio (gTTS)
    5. Return audio + headers with transcript
    """
    try:
        # ── 1. Read uploaded audio ────────────────────────────
        audio_data = await audio.read()
        if not audio_data:
            raise HTTPException(status_code=400, detail="Empty audio file.")

        logger.info(
            f"Voice chat: received {len(audio_data)} bytes, "
            f"filename={audio.filename}"
        )

        # ── 2. Transcribe ─────────────────────────────────────
        # Sync network/CPU-bound calls below run in the threadpool so a
        # slow Whisper/LLM/gTTS round-trip doesn't block the event loop.
        transcription = await run_in_threadpool(
            transcribe_audio,
            audio_data=audio_data,
            filename=audio.filename or "audio.webm",
        )
        user_text = transcription["text"]
        detected_lang = transcription["language"]

        if not user_text.strip():
            raise HTTPException(
                status_code=400,
                detail="Could not understand the audio. Please try again.",
            )

        logger.info(f"Transcribed ({detected_lang}): {user_text[:100]}...")

        # ── 3. Retrieve relevant schemes ──────────────────────
        retrieved_chunks = await run_in_threadpool(
            retrieve_relevant_schemes, user_text
        )

        if not retrieved_chunks:
            answer_text = (
                "I'm sorry, I couldn't find any government schemes "
                "matching your question in my current database. "
                "Please try rephrasing, or visit myscheme.gov.in "
                "for a comprehensive search."
            )
            matched_schemes = []
        else:
            # ── 4. Generate answer ────────────────────────────
            answer_text, matched_schemes = await run_in_threadpool(
                generate_answer,
                user_query=user_text,
                retrieved_chunks=retrieved_chunks,
                language=detected_lang,
            )

        logger.info(f"Matched schemes: {matched_schemes}")

        # ── 5. Synthesize speech ──────────────────────────────
        audio_response = await run_in_threadpool(
            synthesize_speech,
            text=answer_text,
            language=detected_lang,
        )

        # Return audio with metadata in headers.
        # HTTP headers must be latin-1, so non-ASCII text (Hindi, Tamil, …)
        # is percent-encoded; clients decode with decodeURIComponent().
        return Response(
            content=audio_response,
            media_type="audio/mpeg",
            headers={
                "X-Transcript-Input": quote(user_text[:500], safe=""),
                "X-Transcript-Output": quote(answer_text[:500], safe=""),
                "X-Detected-Language": detected_lang,
                "X-Matched-Schemes": quote(", ".join(matched_schemes), safe=""),
                "Access-Control-Expose-Headers": (
                    "X-Transcript-Input, X-Transcript-Output, "
                    "X-Detected-Language, X-Matched-Schemes"
                ),
            },
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.error(f"Voice chat error: {exc}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=(
                "Something went wrong while processing your voice query. "
                "Please try again."
            ),
        ) from exc


@router.post(
    "/voice-chat-json",
    summary="Ask about government schemes (voice) — JSON response",
    description=(
        "Same as /voice-chat but returns JSON with the answer text "
        "and transcript instead of audio. Useful for the web demo "
        "where TTS is handled by the browser."
    ),
)
async def voice_chat_json(
    audio: UploadFile = File(
        ..., description="Audio file (WAV, MP3, WebM, OGG, etc.)"
    ),
):
    """
    Voice pipeline returning JSON (browser handles TTS via Web Speech API):
    1. Transcribe audio → text
    2. Retrieve relevant schemes
    3. Generate answer
    4. Return JSON with text (no audio synthesis)
    """
    try:
        audio_data = await audio.read()
        if not audio_data:
            raise HTTPException(status_code=400, detail="Empty audio file.")

        # Transcribe
        transcription = await run_in_threadpool(
            transcribe_audio,
            audio_data=audio_data,
            filename=audio.filename or "audio.webm",
        )
        user_text = transcription["text"]
        detected_lang = transcription["language"]

        if not user_text.strip():
            raise HTTPException(
                status_code=400,
                detail="Could not understand the audio. Please try again.",
            )

        # Retrieve
        retrieved_chunks = await run_in_threadpool(
            retrieve_relevant_schemes, user_text
        )

        if not retrieved_chunks:
            return {
                "input_text": user_text,
                "language": detected_lang,
                "answer": (
                    "I'm sorry, I couldn't find any government schemes "
                    "matching your question. Please try rephrasing."
                ),
                "matched_schemes": [],
            }

        # Generate
        answer_text, matched_schemes = await run_in_threadpool(
            generate_answer,
            user_query=user_text,
            retrieved_chunks=retrieved_chunks,
            language=detected_lang,
        )

        return {
            "input_text": user_text,
            "language": detected_lang,
            "answer": answer_text,
            "matched_schemes": matched_schemes,
        }

    except HTTPException:
        raise
    except Exception as exc:
        logger.error(f"Voice chat JSON error: {exc}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="Something went wrong. Please try again.",
        ) from exc
