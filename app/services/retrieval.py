"""
Sahayak AI — Retrieval Service

Embeds a user query (via the backend-switchable embedding service)
and retrieves the top-K most relevant scheme chunks from the
vector store.
"""

from __future__ import annotations

import logging

from app.config import settings
from app.rag.vector_store import VectorStore
from app.services.embedding import embed_query

logger = logging.getLogger(__name__)

# ── Lazy-loaded singleton ─────────────────────────────────────
_store: VectorStore | None = None


def _get_store() -> VectorStore:
    """Lazy-load the persisted vector store."""
    global _store
    if _store is None:
        _store = VectorStore(settings.VECTOR_STORE_DIR)
        logger.info(f"Vector store loaded: {_store.count} documents")
    return _store


def retrieve_relevant_schemes(
    query: str,
    top_k: int | None = None,
    min_score: float | None = None,
) -> list[dict]:
    """
    Retrieve the most relevant scheme chunks for a user query.

    Parameters
    ----------
    query : str
        The user's natural-language question.
    top_k : int, optional
        Number of results to return (default from config).
    min_score : float, optional
        Minimum cosine similarity for a result to be kept
        (default from config). Filters out irrelevant matches so
        off-topic queries return an empty list.

    Returns
    -------
    List of dicts, each containing:
        - ``text``     : the chunk content
        - ``metadata`` : scheme_name, category, state, section, link
        - ``score``    : cosine similarity (higher = more relevant)
    """
    top_k = top_k or settings.RETRIEVAL_TOP_K
    min_score = min_score if min_score is not None else settings.RETRIEVAL_MIN_SCORE

    store = _get_store()

    # Embed the query
    query_embedding = embed_query(query)

    # Search
    results = store.query(query_embedding=query_embedding, top_k=top_k)

    # Drop weak matches so the "no matching scheme" path can trigger
    filtered = [r for r in results if r["score"] >= min_score]
    if results and not filtered:
        logger.info(
            f"All {len(results)} results below min_score={min_score} "
            f"(best={results[0]['score']:.3f}) — treating as no match"
        )

    return filtered
