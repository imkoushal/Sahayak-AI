"""
Sahayak AI — Embedding Service

Single entry point for turning text into vectors, with two
interchangeable backends selected by ``settings.EMBEDDING_BACKEND``:

  "torch" — sentence-transformers + PyTorch. Full-fat dev default.
  "onnx"  — onnxruntime + the int8-quantized ONNX export of the SAME
            model, tokenized with the ``tokenizers`` library. Produces
            near-identical embeddings at roughly a third of the RAM,
            which is what lets the app fit Render's 512MB free tier.

Both backends replicate the model's pooling exactly (attention-masked
mean pooling over the last hidden state), so vectors from either
backend are interchangeable against the same vector store.
"""

from __future__ import annotations

import logging

import numpy as np

from app.config import settings

logger = logging.getLogger(__name__)

# Max sequence length of paraphrase-multilingual-MiniLM-L12-v2
_MAX_SEQ_LEN = 128

# Quantized export preferred for the onnx backend, with a fallback to
# the plain fp32 export if the repo lacks a quantized file.
_ONNX_QUANTIZED_FILE = "onnx/model_quint8_avx2.onnx"
_ONNX_FP32_FILE = "onnx/model.onnx"

_backend = None  # lazy singleton


# ── Backends ──────────────────────────────────────────────────

class _TorchBackend:
    """sentence-transformers (PyTorch) — used in development."""

    def __init__(self) -> None:
        from sentence_transformers import SentenceTransformer

        logger.info(f"Loading embedding model (torch): {settings.EMBEDDING_MODEL}")
        self._model = SentenceTransformer(settings.EMBEDDING_MODEL)

    def encode(self, texts: list[str], **kwargs) -> np.ndarray:
        return self._model.encode(texts, convert_to_numpy=True, **kwargs)


class _OnnxBackend:
    """onnxruntime + int8 ONNX export — used in the Docker image."""

    def __init__(self) -> None:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        repo = settings.EMBEDDING_MODEL
        logger.info(f"Loading embedding model (onnx): {repo}")

        try:
            model_path = hf_hub_download(repo, _ONNX_QUANTIZED_FILE)
        except Exception:
            logger.warning(
                f"Quantized export {_ONNX_QUANTIZED_FILE} not found — "
                f"falling back to {_ONNX_FP32_FILE}"
            )
            model_path = hf_hub_download(repo, _ONNX_FP32_FILE)

        tokenizer_path = hf_hub_download(repo, "tokenizer.json")

        self._tokenizer = Tokenizer.from_file(tokenizer_path)
        self._tokenizer.enable_truncation(max_length=_MAX_SEQ_LEN)
        self._tokenizer.enable_padding()  # pad to longest in batch

        opts = ort.SessionOptions()
        # Keep the memory footprint small on 512MB hosts.
        opts.enable_cpu_mem_arena = False
        self._session = ort.InferenceSession(
            model_path, opts, providers=["CPUExecutionProvider"]
        )
        self._input_names = {i.name for i in self._session.get_inputs()}

    def encode(self, texts: list[str], **kwargs) -> np.ndarray:
        # kwargs (e.g. show_progress_bar) accepted for API parity, unused.
        encodings = self._tokenizer.encode_batch(texts)
        input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
        attention_mask = np.array(
            [e.attention_mask for e in encodings], dtype=np.int64
        )

        feed = {"input_ids": input_ids, "attention_mask": attention_mask}
        if "token_type_ids" in self._input_names:
            feed["token_type_ids"] = np.zeros_like(input_ids)

        # (batch, seq, hidden) token embeddings
        last_hidden = self._session.run(None, feed)[0]

        # Attention-masked mean pooling — identical to the model's
        # sentence-transformers pooling config.
        mask = attention_mask[..., np.newaxis].astype(np.float32)
        summed = (last_hidden * mask).sum(axis=1)
        counts = np.clip(mask.sum(axis=1), 1e-9, None)
        return (summed / counts).astype(np.float32)


# ── Public API ────────────────────────────────────────────────

def _get_backend():
    global _backend
    if _backend is None:
        if settings.EMBEDDING_BACKEND == "onnx":
            _backend = _OnnxBackend()
        else:
            _backend = _TorchBackend()
    return _backend


def embed_texts(texts: list[str], **kwargs) -> np.ndarray:
    """Embed a batch of texts → (N, D) float32 array."""
    return _get_backend().encode(texts, **kwargs)


def embed_query(query: str) -> np.ndarray:
    """Embed a single query string → (D,) float32 vector."""
    return embed_texts([query])[0]
