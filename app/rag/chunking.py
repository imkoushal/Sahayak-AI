"""
Sahayak AI — Document Chunking Module

Splits structured scheme JSON documents into semantically coherent
text chunks WITHOUT breaking eligibility criteria across chunks.
Each chunk retains the scheme name and category as metadata.
"""

from __future__ import annotations

from app.models.schemas import SchemeDocument


def _section_chunk(
    scheme_name: str,
    section_title: str,
    section_body: str,
) -> str:
    """Format a single section into a readable text chunk."""
    return (
        f"Scheme: {scheme_name}\n"
        f"Section: {section_title}\n\n"
        f"{section_body.strip()}"
    )


def chunk_scheme(scheme: SchemeDocument) -> list[dict]:
    """
    Split a SchemeDocument into self-contained text chunks.

    Strategy
    --------
    Each major section (eligibility, documents_needed, process) becomes
    its own chunk.  This ensures that eligibility criteria are NEVER
    split across chunk boundaries — a critical requirement because the
    RAG retrieval must surface complete eligibility blocks.

    Returns
    -------
    A list of dicts, each with:
        - ``text``     : the chunk content as a plain-text string
        - ``metadata`` : dict with ``scheme_name``, ``category``,
                         ``state``, ``section``, and ``link``
    """
    base_metadata = {
        "scheme_name": scheme.name,
        "category": scheme.category,
        "state": scheme.state,
        "link": scheme.link,
    }

    sections: list[tuple[str, str]] = [
        ("Eligibility", scheme.eligibility),
        ("Documents Needed", scheme.documents_needed),
        ("Application Process", scheme.process),
    ]

    chunks: list[dict] = []

    # ── Overview chunk (always first) ────────────────────────
    overview = (
        f"Scheme: {scheme.name}\n"
        f"Category: {scheme.category}\n"
        f"State: {scheme.state}\n"
        f"Official Link: {scheme.link}\n\n"
        f"This scheme falls under the '{scheme.category}' category "
        f"and is a {'Central Government' if scheme.state == 'Central' else scheme.state + ' State'} scheme."
    )
    chunks.append({
        "text": overview,
        "metadata": {**base_metadata, "section": "Overview"},
    })

    # ── One chunk per major section ──────────────────────────
    for title, body in sections:
        if not body or not body.strip():
            continue  # skip empty sections

        chunk_text = _section_chunk(scheme.name, title, body)

        # If a section is extremely long (> 2000 chars), we still
        # keep it as one chunk rather than risk splitting an
        # eligibility rule mid-sentence.  The vector store handles
        # large chunks fine at this scale.
        chunks.append({
            "text": chunk_text,
            "metadata": {**base_metadata, "section": title},
        })

    return chunks
