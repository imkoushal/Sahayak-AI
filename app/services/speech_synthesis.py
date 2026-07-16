"""
Sahayak AI — Speech Synthesis Service (Text-to-Speech)

Uses the browser's built-in Web Speech API for TTS (free, no API key).
This module provides a fallback server-side approach using gTTS (Google
Translate TTS) which is also free and supports many Indian languages.

For the web demo, the frontend uses the browser's native SpeechSynthesis
API directly — this server-side module is used for the /voice-chat
endpoint that needs to return audio bytes.
"""

from __future__ import annotations

import io
import logging
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)

# Language code mapping for gTTS
_LANG_MAP = {
    "en": "en",
    "hi": "hi",
    "bn": "bn",     # Bengali
    "ta": "ta",     # Tamil
    "te": "te",     # Telugu
    "mr": "mr",     # Marathi
    "gu": "gu",     # Gujarati
    "kn": "kn",     # Kannada
    "ml": "ml",     # Malayalam
    "pa": "pa",     # Punjabi
    "ur": "ur",     # Urdu
}


def synthesize_speech(
    text: str,
    language: str = "en",
) -> bytes:
    """
    Convert text to speech audio (MP3 bytes).

    Uses gTTS (Google Translate TTS) — free, no API key required,
    and supports Hindi + many Indian regional languages.

    Parameters
    ----------
    text : str
        The text to convert to speech.
    language : str
        Language code (e.g. 'en', 'hi', 'bn').

    Returns
    -------
    MP3 audio as bytes.
    """
    try:
        from gtts import gTTS
    except ImportError:
        logger.error(
            "gTTS not installed. Install with: pip install gTTS"
        )
        raise

    # Map language code
    lang = _LANG_MAP.get(language, "en")

    logger.info(f"Synthesizing speech: lang={lang}, length={len(text)} chars")

    tts = gTTS(text=text, lang=lang, slow=False)

    # Write to bytes buffer
    audio_buffer = io.BytesIO()
    tts.write_to_fp(audio_buffer)
    audio_buffer.seek(0)

    audio_bytes = audio_buffer.read()
    logger.info(f"Speech synthesis complete: {len(audio_bytes)} bytes")

    return audio_bytes
