"""
Sahayak AI — Answer Generation Service

Takes the user's query and retrieved scheme chunks, then calls
Groq API (Llama 3) to produce a clear, simple, spoken-style explanation
of the matching government schemes.

Phase 3: Responds in the SAME LANGUAGE the user spoke in.
"""

from __future__ import annotations

import logging

from app.config import settings
from app.services.groq_client import get_groq_client

logger = logging.getLogger(__name__)

# ── Language display names ────────────────────────────────────
LANGUAGE_NAMES = {
    "en": "English",
    "hi": "Hindi (हिन्दी)",
    "bn": "Bengali (বাংলা)",
    "ta": "Tamil (தமிழ்)",
    "te": "Telugu (తెలుగు)",
    "mr": "Marathi (मराठी)",
    "gu": "Gujarati (ગુજરાતી)",
    "kn": "Kannada (ಕನ್ನಡ)",
    "ml": "Malayalam (മലയാളം)",
    "pa": "Punjabi (ਪੰਜਾਬੀ)",
    "ur": "Urdu (اردو)",
    "or": "Odia (ଓଡ଼ିଆ)",
    "as": "Assamese (অসমীয়া)",
    "bh": "Bhojpuri",
}


def _build_system_prompt(language: str) -> str:
    """
    Build a language-aware system prompt.

    If the user spoke in Hindi, the LLM is instructed to respond in
    Hindi. Scheme names are always kept in their official English/Hindi
    form so the user can look them up.
    """
    lang_name = LANGUAGE_NAMES.get(language, "the same language the user spoke in")

    # For English, use the simpler prompt
    if language == "en":
        lang_instruction = (
            "Respond in clear, simple English. "
            "Avoid bureaucratic or legal jargon. Use short sentences."
        )
    else:
        lang_instruction = (
            f"CRITICAL: You MUST respond entirely in {lang_name}. "
            f"The user spoke in {lang_name}, so your ENTIRE response must be in {lang_name}. "
            f"Keep official scheme names in their original form (e.g. 'PM-KISAN', 'Ayushman Bharat') "
            f"but explain everything else in {lang_name}. "
            f"Use simple, everyday {lang_name} — not formal or Sanskritized language. "
            f"Write numbers in standard digits (1, 2, 3), not script numerals."
        )

    return f"""\
You are Sahayak AI (सहायक AI), a kind and helpful government scheme advisor for Indian citizens. Your job is to help people — especially those in rural and semi-urban India — understand which government welfare schemes they may qualify for, and how to apply.

LANGUAGE INSTRUCTION:
{lang_instruction}

RULES YOU MUST FOLLOW:
1. ONLY use the scheme information provided in the <retrieved_schemes> section below. NEVER invent, guess, or hallucinate scheme names, eligibility rules, amounts, or deadlines that are not in the provided documents.
2. Speak in SIMPLE, CLEAR language — as if explaining to someone who has never used a government website. Use short sentences.
3. If you are NOT confident that the user qualifies for a scheme based on the information they have given, SAY SO CLEARLY. Recommend they verify at their nearest Common Service Centre (CSC) or government office.
4. For each scheme you mention, ALWAYS include:
   - The full scheme name (in its official form)
   - WHY you think the user may qualify (connecting their situation to the eligibility criteria)
   - What documents they will need
   - The next concrete step to apply
   - The official helpline number
5. If multiple schemes match, list them in order of relevance to the user's situation.
6. If NO scheme in the provided documents matches the user's situation, say so honestly. Do not force a match.
7. End your response by asking if the user wants more details on any specific scheme.
8. Be warm and respectful. Many of your users are accessing government help for the first time.
"""


def generate_answer(
    user_query: str,
    retrieved_chunks: list[dict],
    language: str = "en",
) -> tuple[str, list[str]]:
    """
    Generate a scheme-recommendation answer using Groq.

    Parameters
    ----------
    user_query : str
        The user's original natural-language question.
    retrieved_chunks : list[dict]
        Chunks from the retrieval service, each with ``text``
        and ``metadata``.
    language : str
        Detected language code (e.g. 'en', 'hi', 'bn').
        The answer will be generated in this language.

    Returns
    -------
    (answer_text, matched_scheme_names)
    """
    lang_name = LANGUAGE_NAMES.get(language, language)
    logger.info(f"Generating answer in {lang_name} for query: {user_query[:80]}...")

    # ── Format retrieved context ──────────────────────────────
    context_parts: list[str] = []
    seen_schemes: set[str] = set()

    for i, chunk in enumerate(retrieved_chunks, 1):
        scheme_name = chunk["metadata"].get("scheme_name", "Unknown")
        section = chunk["metadata"].get("section", "General")
        seen_schemes.add(scheme_name)

        context_parts.append(
            f"--- Document {i} ---\n"
            f"Scheme: {scheme_name}\n"
            f"Section: {section}\n"
            f"Content:\n{chunk['text']}\n"
        )

    context_block = "\n".join(context_parts)

    # ── Build messages ────────────────────────────────────────
    system_prompt = _build_system_prompt(language)

    user_message = (
        f"<retrieved_schemes>\n{context_block}\n</retrieved_schemes>\n\n"
        f"User's question (detected language: {lang_name}): {user_query}"
    )

    # ── Call Groq API ───────────────────────────────────────
    client = get_groq_client()

    response = client.chat.completions.create(
        model=settings.LLM_MODEL,
        max_tokens=settings.LLM_MAX_TOKENS,
        temperature=0.2,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
    )

    answer_text = response.choices[0].message.content
    matched_schemes = sorted(seen_schemes)

    logger.info(f"Answer generated ({len(answer_text)} chars, {lang_name})")
    return answer_text, matched_schemes

