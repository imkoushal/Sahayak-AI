"""
Sahayak AI — Transcription Service (Speech-to-Text)

Uses Groq Whisper API to transcribe audio files to text.
Returns both the transcribed text and the detected language.
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

from app.services.groq_client import get_groq_client

logger = logging.getLogger(__name__)

# Whisper's verbose_json returns full language names ("hindi", "english"),
# not ISO codes. Downstream (answer generation, gTTS) expects ISO codes,
# so normalize here. Covers the languages Sahayak supports.
_WHISPER_LANG_TO_ISO = {
    "english": "en",
    "hindi": "hi",
    "bengali": "bn",
    "tamil": "ta",
    "telugu": "te",
    "marathi": "mr",
    "gujarati": "gu",
    "kannada": "kn",
    "malayalam": "ml",
    "punjabi": "pa",
    "urdu": "ur",
    "nepali": "ne",
    "sindhi": "sd",
    "assamese": "as",
}


def _normalize_language(language: str) -> str:
    """Map a Whisper language value to an ISO-639-1 code.

    Accepts either a full name ("hindi") or an already-valid code ("hi");
    falls back to 'en' for anything unrecognized.
    """
    lang = (language or "").strip().lower()
    if len(lang) == 2:
        return lang
    return _WHISPER_LANG_TO_ISO.get(lang, "en")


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
    client = get_groq_client()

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
        language = _normalize_language(getattr(response, "language", "en") or "en")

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
