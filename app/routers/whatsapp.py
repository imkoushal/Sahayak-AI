"""
Sahayak AI — WhatsApp Router (Twilio Webhook)

Phase 4: Receives incoming WhatsApp messages from Twilio,
processes them through the RAG pipeline, and sends the
answer back as a WhatsApp reply.

Works with Twilio's FREE WhatsApp Sandbox — no payment needed.
"""

from __future__ import annotations

import logging
from collections import OrderedDict

from fastapi import APIRouter, Form, Request, Response
from fastapi.concurrency import run_in_threadpool

from app.config import settings
from app.services.retrieval import retrieve_relevant_schemes
from app.services.answer_generation import generate_answer

logger = logging.getLogger(__name__)

router = APIRouter(tags=["WhatsApp"])

# ── Per-sender answer cache (for the 'more' command) ─────────
# When a reply is truncated, the full text is kept here so the user can
# request the rest. Bounded LRU so memory can't grow unboundedly.
_MAX_CACHED_SENDERS = 500
_last_full_answer: OrderedDict[str, str] = OrderedDict()


def _cache_full_answer(sender: str, answer: str) -> None:
    _last_full_answer[sender] = answer
    _last_full_answer.move_to_end(sender)
    while len(_last_full_answer) > _MAX_CACHED_SENDERS:
        _last_full_answer.popitem(last=False)


async def _is_valid_twilio_request(request: Request) -> bool:
    """
    Verify that an incoming webhook genuinely came from Twilio by checking
    the ``X-Twilio-Signature`` header against the request.

    Returns True (allow) when validation is disabled via config, so local
    testing and simulated POSTs keep working. When enabled but misconfigured,
    it returns False (reject) rather than silently trusting the request.
    """
    if not settings.TWILIO_VALIDATE_SIGNATURE:
        return True

    if not settings.TWILIO_AUTH_TOKEN:
        logger.warning(
            "TWILIO_VALIDATE_SIGNATURE is on but TWILIO_AUTH_TOKEN is unset — "
            "rejecting webhook. Set the auth token or disable validation."
        )
        return False

    try:
        from twilio.request_validator import RequestValidator
    except ImportError:
        logger.error(
            "Signature validation is enabled but the 'twilio' package is not "
            "installed. Run 'pip install twilio' or disable validation."
        )
        return False

    signature = request.headers.get("X-Twilio-Signature", "")

    # Twilio signs the exact public URL it called. Behind a tunnel/proxy the
    # locally-seen URL (http, internal host) won't match, so allow an override.
    if settings.PUBLIC_BASE_URL:
        url = settings.PUBLIC_BASE_URL.rstrip("/") + request.url.path
        if request.url.query:
            url = f"{url}?{request.url.query}"
    else:
        url = str(request.url)

    form = await request.form()
    params = {key: value for key, value in form.items()}

    validator = RequestValidator(settings.TWILIO_AUTH_TOKEN)
    return validator.validate(url, params, signature)


def _detect_language_from_text(text: str) -> str:
    """
    Heuristic language detection based on Unicode character ranges.

    Counts characters in each Indic script block and picks the
    dominant one (must exceed 30% of alphabetic chars).  Falls back
    to 'en' when no Indic script is dominant.
    """
    # Unicode block → language code
    _SCRIPT_RANGES: list[tuple[int, int, str]] = [
        (0x0900, 0x097F, "hi"),  # Devanagari (Hindi/Marathi)
        (0x0980, 0x09FF, "bn"),  # Bengali
        (0x0A00, 0x0A7F, "pa"),  # Gurmukhi (Punjabi)
        (0x0A80, 0x0AFF, "gu"),  # Gujarati
        (0x0B80, 0x0BFF, "ta"),  # Tamil
        (0x0C00, 0x0C7F, "te"),  # Telugu
    ]

    counts: dict[str, int] = {}
    total_alpha = 0

    for ch in text:
        if not ch.isalpha():
            continue
        total_alpha += 1
        cp = ord(ch)
        for low, high, lang in _SCRIPT_RANGES:
            if low <= cp <= high:
                counts[lang] = counts.get(lang, 0) + 1
                break

    if total_alpha == 0:
        return "en"

    # Pick the script with the most characters
    if counts:
        best_lang = max(counts, key=counts.get)
        if counts[best_lang] / total_alpha > 0.3:
            return best_lang

    return "en"


def _build_twiml_response(message: str) -> str:
    """Build a TwiML XML response for Twilio."""
    # Escape XML special characters
    safe_msg = (
        message
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        "<Response>"
        f"<Message>{safe_msg}</Message>"
        "</Response>"
    )


def _truncate_for_whatsapp(text: str, max_len: int = 1500) -> tuple[str, bool]:
    """
    WhatsApp messages have a ~4096 char limit, but shorter is better
    for readability. Truncate gracefully at a sentence boundary.

    Returns (text, was_truncated) so the caller can cache the full
    answer and offer the 'more' command.
    """
    if len(text) <= max_len:
        return text, False

    # Try to cut at the last sentence boundary before max_len
    truncated = text[:max_len]
    last_period = truncated.rfind("।")  # Hindi sentence end
    if last_period < max_len // 2:
        last_period = truncated.rfind(".")  # English sentence end
    if last_period < max_len // 2:
        last_period = max_len  # Fallback: hard cut

    return (
        truncated[:last_period + 1] + "\n\n... (Reply 'more' for full details)",
        True,
    )


@router.post(
    "/webhook/whatsapp",
    summary="Twilio WhatsApp webhook",
    description=(
        "Receives incoming WhatsApp messages from Twilio's webhook. "
        "Processes the message through the RAG pipeline and replies "
        "with matching government scheme information."
    ),
    include_in_schema=True,
)
async def whatsapp_webhook(
    request: Request,
    Body: str = Form(""),
    From: str = Form(""),
    To: str = Form(""),
    ProfileName: str = Form(""),
    NumMedia: str = Form("0"),
):
    """
    Twilio sends POST form data with these fields:
    - Body: the text message from the user
    - From: sender's WhatsApp number (whatsapp:+91...)
    - To: your Twilio number
    - ProfileName: sender's WhatsApp display name
    - NumMedia: number of media attachments
    """
    # ── Verify the request really came from Twilio ────────────
    if not await _is_valid_twilio_request(request):
        logger.warning("Rejected WhatsApp webhook: invalid Twilio signature")
        return Response(status_code=403, content="Forbidden")

    try:
        user_msg = Body.strip()
        sender = From
        sender_name = ProfileName or "User"

        logger.info(
            f"WhatsApp from {sender_name} ({sender}): "
            f"{user_msg[:100]}..."
        )

        # Handle empty or media-only messages
        if not user_msg:
            reply = (
                "🙏 Namaste! I am Sahayak AI.\n\n"
                "Please send me a TEXT message describing your situation, "
                "and I will help you find government schemes you may qualify for.\n\n"
                "Example: 'I am a farmer and my crop failed due to heavy rain'"
            )
            return Response(
                content=_build_twiml_response(reply),
                media_type="application/xml",
            )

        # Handle 'more' — send the untruncated remainder of the last answer
        if user_msg.lower() in ("more", "और", "aur"):
            full = _last_full_answer.pop(sender, None)
            if full:
                # WhatsApp hard limit is ~4096 chars; stay safely under it.
                reply = full[:4000]
            else:
                reply = (
                    "There are no more details from your last question. "
                    "Please ask me a new question about your situation."
                )
            return Response(
                content=_build_twiml_response(reply),
                media_type="application/xml",
            )

        # Handle help/start commands
        if user_msg.lower() in ("hi", "hello", "help", "start", "menu", "namaste"):
            reply = (
                "🇮🇳 *Sahayak AI* — Government Scheme Navigator\n\n"
                "I can help you find government welfare schemes "
                "you may qualify for.\n\n"
                "Just tell me about your situation in your own words. "
                "You can write in *English*, *Hindi*, or your regional language.\n\n"
                "*Try asking:*\n"
                "• मैं एक किसान हूँ, फसल बारिश से खराब हो गई\n"
                "• I am a pregnant woman, what benefits can I get?\n"
                "• I need a loan to start a small business\n"
                "• I want to open a bank account but have no documents\n"
                "• My daughter is 5 years old, any savings scheme?"
            )
            return Response(
                content=_build_twiml_response(reply),
                media_type="application/xml",
            )

        # ── Detect language ───────────────────────────────────
        detected_lang = _detect_language_from_text(user_msg)
        logger.info(f"Detected language: {detected_lang}")

        # ── Retrieve relevant schemes ─────────────────────────
        retrieved_chunks = await run_in_threadpool(
            retrieve_relevant_schemes, user_msg
        )

        if not retrieved_chunks:
            if detected_lang == "hi":
                reply = (
                    "🙏 माफ करें, मुझे आपके सवाल से मिलती-जुलती "
                    "कोई सरकारी योजना नहीं मिली।\n\n"
                    "कृपया अपना सवाल दूसरे तरीके से पूछें, या "
                    "myscheme.gov.in पर जाएँ।"
                )
            else:
                reply = (
                    "🙏 Sorry, I couldn't find any matching government "
                    "schemes for your question.\n\n"
                    "Please try rephrasing, or visit myscheme.gov.in "
                    "for a comprehensive search."
                )
            return Response(
                content=_build_twiml_response(reply),
                media_type="application/xml",
            )

        # ── Generate answer ───────────────────────────────────
        answer_text, matched_schemes = await run_in_threadpool(
            generate_answer,
            user_query=user_msg,
            retrieved_chunks=retrieved_chunks,
            language=detected_lang,
        )

        # ── Format for WhatsApp ───────────────────────────────
        # Add scheme names as header
        scheme_header = " | ".join(
            s.split("(")[0].strip() for s in matched_schemes[:3]
        )
        formatted_reply = f"📋 *{scheme_header}*\n\n{answer_text}"

        # Truncate if too long; cache the full text so 'more' works
        formatted_reply, was_truncated = _truncate_for_whatsapp(formatted_reply)
        if was_truncated:
            _cache_full_answer(sender, f"📋 *{scheme_header}*\n\n{answer_text}")
        else:
            _last_full_answer.pop(sender, None)

        logger.info(
            f"WhatsApp reply to {sender_name}: "
            f"{len(formatted_reply)} chars, "
            f"schemes={matched_schemes}"
        )

        return Response(
            content=_build_twiml_response(formatted_reply),
            media_type="application/xml",
        )

    except Exception as exc:
        logger.error(f"WhatsApp webhook error: {exc}", exc_info=True)

        error_reply = (
            "⚠ Sorry, something went wrong while processing your message. "
            "Please try again in a moment."
        )
        return Response(
            content=_build_twiml_response(error_reply),
            media_type="application/xml",
        )
