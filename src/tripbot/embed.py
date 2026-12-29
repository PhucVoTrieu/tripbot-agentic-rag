"""Embedding Dense (BAAI/bge-m3 fp16 trên GPU) + Sparse (BM25 lexical cho tên riêng địa điểm).

Vì sao dùng cả Dense + Sparse?
* Dense (BGE-M3, 1024-dim): hiểu đồng nghĩa & ngữ cảnh ("chỗ uống cà phê ngắm thông" ~ "quán cafe view rừng").
* Sparse (BM25): khớp chính xác tên riêng, địa chỉ, con số ("Kokoro", "45 Đặng Thái Thân", "Linh Phước").
* Lưu cả 2 trong cùng Qdrant point (Named Vectors) => Giai đoạn 4 chạy Hybrid Search + RRF mượt mà.
"""

from __future__ import annotations

import importlib.util
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
from loguru import logger

from tripbot.config import settings
from tripbot.textutil import nfc

_TOK = re.compile(r"[0-9a-zA-ZÀ-ỹ]+", re.U)


def tokenize_bm25(text: str) -> list[str]:
    return [t.lower() for t in _TOK.findall(nfc(text)) if len(t) >= 2]


class BM25Vectorizer:
    """BM25 sparse encoder nhẹ, thuần Python, lưu vocabulary + IDF để query dùng lại chính xác."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.vocab: dict[str, int] = {}
        self.idf: dict[str, float] = {}
        self.avgdl: float = 1.0

    def fit(self, corpus: list[str], min_df: int = 2) -> BM25Vectorizer:
        n = len(corpus)
        df: Counter[str] = Counter()
        tot_len = 0
        for doc in corpus:
            toks = tokenize_bm25(doc)
            tot_len += len(toks)
            df.update(set(toks))
        self.avgdl = max(1.0, tot_len / max(1, n))
        kept = sorted(t for t, c in df.items() if c >= min_df)
        self.vocab = {t: i for i, t in enumerate(kept)}
        self.idf = {t: math.log((n - df[t] + 0.5) / (df[t] + 0.5) + 1.0) for t in kept}
        return self

    def encode_doc(self, text: str) -> tuple[list[int], list[float]]:
        toks = tokenize_bm25(text)
        dl = len(toks)
        tf = Counter(toks)
        idx: list[int] = []
        vals: list[float] = []
        for term, f in tf.items():
            tid = self.vocab.get(term)
            if tid is None:
                continue
            denom = f + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
            w = self.idf[term] * (f * (self.k1 + 1.0)) / denom
            idx.append(tid)
            vals.append(float(w))
        return idx, vals

    def encode_query(self, text: str) -> tuple[list[int], list[float]]:
        toks = tokenize_bm25(text)
        tf = Counter(toks)
        idx: list[int] = []
        vals: list[float] = []
        for term, f in tf.items():
            tid = self.vocab.get(term)
            if tid is not None:
                idx.append(tid)
                vals.append(float(self.idf[term] * min(2.0, 1.0 + math.log(f))))
        return idx, vals

    def save(self, path: Path) -> None:
        path.write_text(
            json.dumps({"k1": self.k1, "b": self.b, "avgdl": self.avgdl, "vocab": self.vocab, "idf": self.idf},
                       ensure_ascii=False),
            encoding="utf8",
        )

    @classmethod
    def load(cls, path: Path) -> BM25Vectorizer:
        d = json.loads(path.read_text(encoding="utf8"))
        v = cls(k1=d["k1"], b=d["b"])
        v.avgdl, v.vocab, v.idf = d["avgdl"], d["vocab"], d["idf"]
        return v


class DenseEmbedder:
    """BGE-M3 trên RTX 3050 (fp16) hoặc CPU fallback (cần optional extra `local-ml`)."""

    def __init__(self, model_name: str = settings.embedding_model) -> None:
        import torch
        from sentence_transformers import SentenceTransformer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        kwargs = {"torch_dtype": torch.float16} if device == "cuda" else {}
        logger.info("Nạp embedding model {} trên {} (fp16={})", model_name, device, device == "cuda")
        self.model = SentenceTransformer(model_name, device=device, model_kwargs=kwargs)
        self.model.max_seq_length = 1024

    def encode(self, texts: list[str], batch_size: int = settings.embedding_batch_size, show_progress: bool = False) -> np.ndarray:
        vecs = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        )
        return vecs.astype(np.float32)


class HFInferenceEmbedder:
    """Query embedder siêu nhẹ qua Hugging Face Inference API — không cần PyTorch/GPU local."""

    def __init__(self, model_name: str = settings.embedding_model, token: str | None = None) -> None:
        from huggingface_hub import InferenceClient

        self.model_name = model_name
        tok = token if token is not None else (settings.hf_token or None)
        self.client = InferenceClient(token=tok)
        logger.info("Dùng HF Inference API cho embedding model {}", model_name)

    def encode(self, texts: list[str], batch_size: int = 16, show_progress: bool = False) -> np.ndarray:
        _ = (batch_size, show_progress)
        rows: list[np.ndarray] = []
        for t in texts:
            raw = np.asarray(self.client.feature_extraction(t, model=self.model_name), dtype=np.float32)
            # Một số provider trả shape (seq_len, dim) hoặc (1, dim) -> gom về 1D vector (dim,)
            if raw.ndim == 2:
                raw = raw.mean(axis=0)
            elif raw.ndim > 2:
                raw = raw.reshape(-1, raw.shape[-1]).mean(axis=0)
            norm = float(np.linalg.norm(raw))
            if norm > 0:
                raw = raw / norm
            rows.append(raw)
        return np.vstack(rows).astype(np.float32) if rows else np.empty((0, settings.embedding_dim), dtype=np.float32)


def has_local_ml() -> bool:
    return (
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("sentence_transformers") is not None
    )


def create_embedder(backend: str | None = None):
    """Chọn tự động local BGE-M3 (khi có torch) hoặc HF Inference API (khi deploy container nhẹ)."""
    choice = (backend or settings.embed_backend or "auto").lower()
    if choice == "hf_api":
        return HFInferenceEmbedder()
    if choice == "local":
        return DenseEmbedder()
    return DenseEmbedder() if has_local_ml() else HFInferenceEmbedder()
