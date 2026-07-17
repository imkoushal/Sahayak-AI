"""
One-off verification for the ONNX embedding backend (Task: Render free-tier fit).

Run from the project root:
    venv/Scripts/python scripts/verify_onnx_backend.py

Checks:
  1. The HF repo has the quantized ONNX export + tokenizer.json
     (the files the Dockerfile pre-downloads).
  2. ONNX embeddings ≈ torch embeddings (cosine similarity per text).
  3. End-to-end /chat retrieval works with EMBEDDING_BACKEND=onnx
     against the existing prebuilt vector store.
"""

from __future__ import annotations

import os
import sys

# Force the onnx backend BEFORE app.config loads.
os.environ["EMBEDDING_BACKEND"] = "onnx"

# Windows consoles default to cp1252, which can't print the
# Hindi/Tamil sample queries — force UTF-8 output.
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

REPO = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

SAMPLES = [
    "I am a farmer whose crop failed due to rain, what help can I get?",
    "मेरी बेटी की पढ़ाई के लिए कौन सी योजना है?",
    "I want to start a small tailoring business, is there a loan scheme?",
    "வயதானவர்களுக்கு ஓய்வூதியம் உண்டா?",
]


def check_repo_files() -> None:
    from huggingface_hub import list_repo_files

    files = set(list_repo_files(REPO))
    onnx_files = sorted(f for f in files if f.startswith("onnx/"))
    print(f"[1] ONNX files in {REPO}:")
    for f in onnx_files:
        print(f"    {f}")
    assert "tokenizer.json" in files, "tokenizer.json missing!"
    assert any(f.endswith(".onnx") for f in onnx_files), "no ONNX export!"
    quant = "onnx/model_quint8_avx2.onnx" in files
    print(f"    tokenizer.json: OK | quantized export present: {quant}")
    if not quant:
        print("    (runtime + Dockerfile will fall back to onnx/model.onnx)")


def check_parity() -> None:
    from app.services.embedding import _OnnxBackend, _TorchBackend

    onnx_b = _OnnxBackend()
    torch_b = _TorchBackend()

    e_onnx = onnx_b.encode(SAMPLES)
    e_torch = torch_b.encode(SAMPLES)

    print("\n[2] torch vs onnx cosine similarity per sample:")
    worst = 1.0
    for i, (a, b) in enumerate(zip(e_onnx, e_torch)):
        cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
        worst = min(worst, cos)
        print(f"    sample {i}: {cos:.4f}")
    print(f"    worst: {worst:.4f}")
    assert worst > 0.98, f"Parity too low ({worst:.4f}) — investigate before deploying"


def check_end_to_end() -> None:
    from app.services.retrieval import retrieve_relevant_schemes

    print("\n[3] Retrieval via ONNX backend against the prebuilt store:")
    for q in SAMPLES[:2]:
        results = retrieve_relevant_schemes(q)
        top = results[0] if results else None
        name = top["metadata"].get("scheme_name") if top else "—"
        score = f"{top['score']:.3f}" if top else "—"
        # ASCII arrow — Windows consoles often use cp1252 and choke on '→'
        print(f"    {q[:50]!r} -> {len(results)} hits | top: {name} ({score})")
        assert results, f"No results for {q!r} with onnx backend"


if __name__ == "__main__":
    check_repo_files()
    check_parity()
    check_end_to_end()
    print("\nAll ONNX backend checks passed ✓")
