"""
Sahayak AI — Lightweight Vector Store

A self-contained vector store using numpy + sentence-transformers.
Persists embeddings as a JSON + .npy pair on disk.

This avoids the ChromaDB C++ build dependency (chroma-hnswlib)
while providing the same core functionality: embed, store, and
perform cosine-similarity retrieval over scheme document chunks.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


class VectorStore:
    """
    Minimal on-disk vector store.

    Storage format (inside ``persist_dir``):
        - ``embeddings.npy``   — (N, D) float32 array
        - ``documents.json``   — list of {text, metadata} dicts

    The embedding function is provided externally (from sentence-transformers)
    so the store itself is model-agnostic.
    """

    def __init__(self, persist_dir: str | Path) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        self._emb_path = self.persist_dir / "embeddings.npy"
        self._doc_path = self.persist_dir / "documents.json"

        self.embeddings: np.ndarray | None = None   # (N, D)
        self.documents: list[dict] = []              # [{text, metadata}]

        self._load_if_exists()

    # ── Persistence ───────────────────────────────────────────

    def _load_if_exists(self) -> None:
        """Load previously persisted data if available."""
        if self._emb_path.exists() and self._doc_path.exists():
            self.embeddings = np.load(str(self._emb_path))
            with open(self._doc_path, "r", encoding="utf-8") as f:
                self.documents = json.load(f)
            logger.info(
                f"Loaded {len(self.documents)} documents from {self.persist_dir}"
            )

    def save(self) -> None:
        """Persist current state to disk."""
        if self.embeddings is not None:
            np.save(str(self._emb_path), self.embeddings)
        with open(self._doc_path, "w", encoding="utf-8") as f:
            json.dump(self.documents, f, ensure_ascii=False, indent=2)
        logger.info(
            f"Saved {len(self.documents)} documents to {self.persist_dir}"
        )

    # ── Indexing ──────────────────────────────────────────────

    def add(
        self,
        texts: list[str],
        metadatas: list[dict],
        embeddings: np.ndarray,
    ) -> None:
        """
        Add document chunks with their pre-computed embeddings.

        Parameters
        ----------
        texts : list[str]
            The document text for each chunk.
        metadatas : list[dict]
            Metadata for each chunk.
        embeddings : np.ndarray
            Shape (len(texts), D) — pre-computed embeddings.
        """
        assert len(texts) == len(metadatas) == embeddings.shape[0]

        new_docs = [
            {"text": t, "metadata": m}
            for t, m in zip(texts, metadatas)
        ]

        if self.embeddings is None:
            self.embeddings = embeddings.astype(np.float32)
            self.documents = new_docs
        else:
            self.embeddings = np.vstack(
                [self.embeddings, embeddings.astype(np.float32)]
            )
            self.documents.extend(new_docs)

    def clear(self) -> None:
        """Remove all data."""
        self.embeddings = None
        self.documents = []
        # Remove persisted files
        if self._emb_path.exists():
            self._emb_path.unlink()
        if self._doc_path.exists():
            self._doc_path.unlink()

    # ── Retrieval ─────────────────────────────────────────────

    def query(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
    ) -> list[dict]:
        """
        Find the top-K most similar documents by cosine similarity.

        Parameters
        ----------
        query_embedding : np.ndarray
            Shape (D,) or (1, D) — the query vector.
        top_k : int
            Number of results.

        Returns
        -------
        List of dicts with ``text``, ``metadata``, and ``score``
        (cosine similarity — higher is better).
        """
        if self.embeddings is None or len(self.documents) == 0:
            return []

        # Flatten to (D,)
        q = query_embedding.flatten().astype(np.float32)

        # Cosine similarity = dot(a, b) / (||a|| * ||b||)
        norms = np.linalg.norm(self.embeddings, axis=1)
        q_norm = np.linalg.norm(q)

        # Guard against zero-norm
        safe_norms = np.where(norms == 0, 1e-10, norms)
        safe_q_norm = q_norm if q_norm > 0 else 1e-10

        similarities = self.embeddings @ q / (safe_norms * safe_q_norm)

        # Top-K indices (descending similarity)
        k = min(top_k, len(self.documents))
        top_indices = np.argsort(similarities)[::-1][:k]

        results = []
        for idx in top_indices:
            results.append({
                "text": self.documents[idx]["text"],
                "metadata": self.documents[idx]["metadata"],
                "score": float(similarities[idx]),
            })

        return results

    @property
    def count(self) -> int:
        return len(self.documents)
