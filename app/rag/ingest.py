"""
Sahayak AI — Ingestion Script

Reads all JSON files from data/schemes_processed/, chunks them,
generates embeddings via sentence-transformers (multilingual model),
and stores them in the lightweight vector store persisted to disk.

Usage
-----
    python -m app.rag.ingest          # from project root
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import settings
from app.models.schemas import SchemeDocument
from app.rag.chunking import chunk_scheme
from app.rag.vector_store import VectorStore


def load_scheme_files(data_dir: Path | None = None) -> list[SchemeDocument]:
    """Load all scheme JSON files from the processed-data directory."""
    data_dir = data_dir or settings.DATA_PROCESSED_DIR
    schemes: list[SchemeDocument] = []

    if not data_dir.exists():
        print(f"[ERROR] Data directory does not exist: {data_dir}")
        sys.exit(1)

    json_files = sorted(data_dir.glob("*.json"))
    if not json_files:
        print(f"[WARN] No JSON files found in {data_dir}")
        return schemes

    for fp in json_files:
        try:
            with open(fp, "r", encoding="utf-8") as f:
                raw = json.load(f)
            schemes.append(SchemeDocument(**raw))
            print(f"  ✓ Loaded: {fp.name}")
        except Exception as exc:
            print(f"  ✗ Failed to load {fp.name}: {exc}")

    return schemes


def ingest(data_dir: Path | None = None) -> None:
    """
    Full ingestion pipeline:
    1. Load scheme JSONs
    2. Chunk each scheme
    3. Embed with sentence-transformers (multilingual)
    4. Store in the vector store on disk
    """
    print("\n═══  Sahayak AI — Scheme Ingestion  ═══\n")

    # ── 1. Load ───────────────────────────────────────────────
    print("[1/4] Loading scheme files …")
    schemes = load_scheme_files(data_dir)
    if not schemes:
        print("[ABORT] No schemes to ingest.")
        return
    print(f"       Loaded {len(schemes)} scheme(s).\n")

    # ── 2. Chunk ──────────────────────────────────────────────
    print("[2/4] Chunking documents …")
    all_chunks: list[dict] = []
    for scheme in schemes:
        chunks = chunk_scheme(scheme)
        all_chunks.extend(chunks)
        print(f"  → {scheme.name}: {len(chunks)} chunks")
    print(f"       Total chunks: {len(all_chunks)}\n")

    # ── 3. Embed ──────────────────────────────────────────────
    print(f"[3/4] Generating embeddings with {settings.EMBEDDING_MODEL} …")
    model = SentenceTransformer(settings.EMBEDDING_MODEL)

    texts = [c["text"] for c in all_chunks]
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    print(f"       Embedding shape: {embeddings.shape}\n")

    # ── 4. Store ──────────────────────────────────────────────
    print("[4/4] Storing in vector store …")
    store = VectorStore(settings.VECTOR_STORE_DIR)
    store.clear()  # fresh start

    metadatas = [c["metadata"] for c in all_chunks]
    store.add(texts=texts, metadatas=metadatas, embeddings=embeddings)
    store.save()

    print(f"       ✓ Stored {store.count} chunks")
    print(f"       ✓ Persisted to: {settings.VECTOR_STORE_DIR}")
    print("\n═══  Ingestion Complete  ═══\n")


if __name__ == "__main__":
    ingest()
