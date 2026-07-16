"""
Sahayak AI — Transcription Service (Speech-to-Text)

Uses Groq Whisper API to transcribe audio files to text.
Returns both the transcribed text and the detected language.
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

import groq

from app.config import settings

logger = logging.getLogger(__name__)


def transcribe_audio(
    audio_data: bytes,
    filename: str = "audio.wav",
) -> dict:
    """
    Transcribe an audio file using Groq Whisper.

    Parameters
    ----------
    audio_data : bytes
        Raw audio file bytes.
    filename : str
        Original filename (used for format detection).

    Returns
    -------
    dict with:
        - ``text``     : transcribed text
        - ``language`` : detected language code (e.g. 'en', 'hi')
    """
    client = groq.Groq(api_key=settings.GROQ_API_KEY)

    # Write to a temp file because the Groq SDK expects a file-like object
    suffix = Path(filename).suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(audio_data)
        tmp_path = tmp.name

    try:
        with open(tmp_path, "rb") as audio_file:
            response = client.audio.transcriptions.create(
                model="whisper-large-v3-turbo",
                file=audio_file,
                response_format="verbose_json",
            )

        text = response.text.strip()
        language = getattr(response, "language", "en") or "en"

        logger.info(
            f"Transcription complete: lang={language}, "
            f"length={len(text)} chars"
        )

        return {
            "text": text,
            "language": language,
        }

    finally:
        # Clean up temp file
        try:
            Path(tmp_path).unlink()
        except OSError:
            pass
