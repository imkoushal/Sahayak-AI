"""
Sahayak AI — Retrieval Service

Embeds a user query using sentence-transformers and retrieves
the top-K most relevant scheme chunks from the vector store.
"""

from __future__ import annotations

import logging

from sentence_transformers import SentenceTransformer

from app.config import settings
from app.rag.vector_store import VectorStore

logger = logging.getLogger(__name__)

# ── Lazy-loaded singletons ────────────────────────────────────
_model: SentenceTransformer | None = None
_store: VectorStore | None = None


def _get_model() -> SentenceTransformer:
    """Lazy-load the embedding model (first call downloads it)."""
    global _model
    if _model is None:
        logger.info(f"Loading embedding model: {settings.EMBEDDING_MODEL}")
        _model = SentenceTransformer(settings.EMBEDDING_MODEL)
    return _model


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
) -> list[dict]:
    """
    Retrieve the most relevant scheme chunks for a user query.

    Parameters
    ----------
    query : str
        The user's natural-language question.
    top_k : int, optional
        Number of results to return (default from config).

    Returns
    -------
    List of dicts, each containing:
        - ``text``     : the chunk content
        - ``metadata`` : scheme_name, category, state, section, link
        - ``score``    : cosine similarity (higher = more relevant)
    """
    top_k = top_k or settings.RETRIEVAL_TOP_K

    model = _get_model()
    store = _get_store()

    # Embed the query
    query_embedding = model.encode(query, convert_to_numpy=True)

    # Search
    results = store.query(query_embedding=query_embedding, top_k=top_k)

    return results
