"""Truy xuất Giai đoạn 4: naive (dense) | hybrid (dense + sparse RRF) | rerank (hybrid -> CrossEncoder).

Thiết kế:
* `Retriever` giữ embedder, reranker (lazy), BM25 và một `QdrantClient` duy nhất trong suốt vòng đời
  (Qdrant Local Mode khoá thư mục dữ liệu, không mở 2 client song song).
* `rerank` dùng `BAAI/bge-reranker-v2-m3` fp16 trên GPU (tự động fallback CPU nếu không có CUDA).
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import math  # noqa: E402
import time  # noqa: E402
from typing import Any  # noqa: E402

import pandas as pd  # noqa: E402
from loguru import logger  # noqa: E402
from qdrant_client import QdrantClient, models  # noqa: E402

from tripbot.config import settings  # noqa: E402
from tripbot.embed import BM25Vectorizer, create_embedder, has_local_ml  # noqa: E402
from tripbot.schemas import RetrievedChunk  # noqa: E402


def effective_retrieval_mode(requested: str = "auto") -> str:
    """Chọn `rerank` khi có `local-ml`, ngược lại tự chuyển sang `hybrid` (nhẹ, không cần PyTorch)."""
    if requested == "auto":
        return "rerank" if has_local_ml() else "hybrid"
    if requested == "rerank" and not has_local_ml():
        logger.warning("Không có torch/sentence-transformers -> tự chuyển mode rerank sang hybrid")
        return "hybrid"
    return requested


def _clean_payload_value(v: Any) -> Any:
    if hasattr(v, "tolist"):
        return v.tolist()
    if isinstance(v, float) and math.isnan(v):
        return None
    return v


def _to_retrieved(point: Any, rank: int) -> RetrievedChunk:
    raw = {k: _clean_payload_value(v) for k, v in (point.payload or {}).items()}
    topics = raw.get("topics") or []
    if not isinstance(topics, list):
        topics = list(topics)
    pub = raw.get("published_ts")
    return RetrievedChunk(
        chunk_id=str(raw.get("chunk_id", point.id)),
        doc_id=str(raw.get("doc_id", "")),
        title=str(raw.get("title", "")),
        heading_path=str(raw.get("heading_path") or ""),
        url=str(raw.get("url", "")),
        source=str(raw.get("source", "")),
        text=str(raw.get("text", "")),
        contextual_text=str(raw.get("contextual_text") or raw.get("text", "")),
        topics=[str(t) for t in topics],
        info_freshness_risk=raw.get("info_freshness_risk"),
        published_ts=int(pub) if pub is not None else None,
        score_retrieval=float(point.score),
        score_rerank=None,
        rank=rank,
    )


class ChunkWindowExpander:
    """Small-to-Big: mở rộng mỗi chunk truy xuất ra `chunk_index ± 1` cùng `doc_id` và `heading_path`.

    Không cần re-embed lại Qdrant; chỉ tra bảng `chunks.parquet` để ghép thêm ngữ cảnh liền kề và
    khử trùng các chunk láng giềng đã cùng nằm trong `top-k`.
    """

    def __init__(self, index_map: dict[tuple[str, int], tuple[str, str]], id_to_idx: dict[str, int]) -> None:
        self._map = index_map
        self._id_to_idx = id_to_idx

    @classmethod
    def from_parquet(cls, path=None) -> ChunkWindowExpander:
        p = path or (settings.processed_dir / "chunks.parquet")
        df = pd.read_parquet(p, columns=["chunk_id", "doc_id", "chunk_index", "heading_path", "text"])
        index_map: dict[tuple[str, int], tuple[str, str]] = {}
        id_to_idx: dict[str, int] = {}
        for cid, did, cidx, hp, txt in df.itertuples(index=False):
            hp_norm = "" if (hp is None or (isinstance(hp, float) and math.isnan(hp))) else str(hp)
            txt_norm = "" if (txt is None or (isinstance(txt, float) and math.isnan(txt))) else str(txt)
            ci = int(cidx)
            index_map[(str(did), ci)] = (hp_norm, txt_norm)
            id_to_idx[str(cid)] = ci
        logger.info("ChunkWindowExpander nạp {} chunks", len(id_to_idx))
        return cls(index_map, id_to_idx)

    def expand(self, chunks: list[RetrievedChunk], window: int = 1) -> list[RetrievedChunk]:
        """Trả về bản sao `RetrievedChunk` có `text` đã mở rộng ±window cùng heading_path (không lặp)."""
        used_keys: set[tuple[str, int]] = set()
        out: list[RetrievedChunk] = []
        for c in chunks:
            center = self._id_to_idx.get(c.chunk_id)
            if center is None:
                out.append(c)
                continue
            target_hp = c.heading_path or ""
            pieces: list[str] = []
            for idx in range(center - window, center + window + 1):
                key = (c.doc_id, idx)
                if key in used_keys:
                    continue
                entry = self._map.get(key)
                if entry is None:
                    continue
                hp, txt = entry
                if hp == target_hp and txt.strip():
                    pieces.append(txt.strip())
                    used_keys.add(key)
            if not pieces:
                # Nếu toàn bộ cửa sổ đã bị chunk kề trước đó bao phủ thì bỏ bản sao để tránh trùng nội dung.
                continue
            out.append(c.model_copy(update={"text": "\n\n".join(pieces)}))
        return out


class Retriever:
    """Bộ truy xuất tái sử dụng tài nguyên (lazy-load embedder, bm25, client, reranker, expander)."""

    def __init__(self) -> None:
        self._embedder: Any = None
        self._bm25: BM25Vectorizer | None = None
        self._client: QdrantClient | None = None
        self._reranker: Any = None
        self._expander: ChunkWindowExpander | None = None

    @property
    def expander(self) -> ChunkWindowExpander:
        if self._expander is None:
            self._expander = ChunkWindowExpander.from_parquet()
        return self._expander

    @property
    def embedder(self) -> Any:
        if self._embedder is None:
            self._embedder = create_embedder()
        return self._embedder

    @property
    def bm25(self) -> BM25Vectorizer:
        if self._bm25 is None:
            self._bm25 = BM25Vectorizer.load(settings.processed_dir / "bm25_vocab.json")
        return self._bm25

    @property
    def client(self) -> QdrantClient:
        if self._client is None:
            from tripbot.qdrant_store import get_client

            self._client = get_client()
        return self._client

    @property
    def reranker(self) -> Any:
        if self._reranker is None:
            import torch
            from sentence_transformers import CrossEncoder

            device = "cuda" if torch.cuda.is_available() else "cpu"
            kwargs = {"torch_dtype": torch.float16} if device == "cuda" else {}
            logger.info("Nạp reranker {} trên {} (fp16={})", settings.reranker_model, device, device == "cuda")
            self._reranker = CrossEncoder(
                settings.reranker_model,
                device=device,
                max_length=512,
                model_kwargs=kwargs,
            )
        return self._reranker

    @staticmethod
    def _filter(topic: str | None = None, source: str | None = None) -> models.Filter | None:
        conds: list[models.Condition] = []
        if topic:
            conds.append(models.FieldCondition(key="topics", match=models.MatchValue(value=topic)))
        if source:
            conds.append(models.FieldCondition(key="source", match=models.MatchValue(value=source)))
        return models.Filter(must=conds) if conds else None

    def search(
        self,
        query: str,
        mode: str = "rerank",
        k: int = settings.rag_top_k,
        topic: str | None = None,
        source: str | None = None,
    ) -> tuple[list[RetrievedChunk], dict[str, float]]:
        """Truy xuất top-k chunk kèm timings (embed_ms, search_ms, rerank_ms).

        mode: "naive" (dense) | "sparse" (BM25) | "hybrid" (dense + sparse RRF) | "rerank" (hybrid -> CrossEncoder)
        """
        if mode not in ("naive", "sparse", "hybrid", "rerank"):
            raise ValueError(f"mode không hợp lệ: {mode}")
        mode = effective_retrieval_mode(mode)

        col = settings.qdrant_collection
        q_filter = self._filter(topic=topic, source=source)
        timings: dict[str, float] = {"embed_ms": 0.0, "search_ms": 0.0, "rerank_ms": 0.0}

        q_dense: list[float] | None = None
        if mode != "sparse":
            t0 = time.perf_counter()
            q_dense = self.embedder.encode([query])[0].tolist()
            timings["embed_ms"] = round((time.perf_counter() - t0) * 1000, 1)

        s_idx: list[int] = []
        s_val: list[float] = []
        if mode in ("sparse", "hybrid", "rerank"):
            s_idx, s_val = self.bm25.encode_query(query)

        t1 = time.perf_counter()
        if mode == "naive":
            res = self.client.query_points(col, query=q_dense, using="dense", query_filter=q_filter, limit=k)
        elif mode == "sparse":
            if not s_idx:
                return [], timings
            res = self.client.query_points(
                col,
                query=models.SparseVector(indices=s_idx, values=s_val),
                using="sparse",
                query_filter=q_filter,
                limit=k,
            )
        else:
            cand_limit = settings.rerank_candidates if mode == "rerank" else k
            branch_limit = max(cand_limit * 4, 20)
            if not s_idx:
                # Query không có từ nào trong BM25 vocab -> quay về chỉ dùng dense
                res = self.client.query_points(
                    col, query=q_dense, using="dense", query_filter=q_filter, limit=cand_limit
                )
            else:
                res = self.client.query_points(
                    col,
                    prefetch=[
                        models.Prefetch(query=q_dense, using="dense", filter=q_filter, limit=branch_limit),
                        models.Prefetch(
                            query=models.SparseVector(indices=s_idx, values=s_val),
                            using="sparse",
                            filter=q_filter,
                            limit=branch_limit,
                        ),
                    ],
                    query=models.FusionQuery(fusion=models.Fusion.RRF),
                    limit=cand_limit,
                )
        timings["search_ms"] = round((time.perf_counter() - t1) * 1000, 1)

        chunks = [_to_retrieved(p, i + 1) for i, p in enumerate(res.points)]
        if mode != "rerank" or not chunks:
            return chunks[:k], timings

        t2 = time.perf_counter()
        pairs = [(query, c.contextual_text) for c in chunks]
        scores = self.reranker.predict(pairs, batch_size=16, show_progress_bar=False)
        for c, sc in zip(chunks, scores, strict=True):
            c.score_rerank = float(sc)
        chunks.sort(key=lambda c: c.score_rerank if c.score_rerank is not None else -1e9, reverse=True)
        top = chunks[:k]
        for idx, c in enumerate(top, start=1):
            c.rank = idx
        timings["rerank_ms"] = round((time.perf_counter() - t2) * 1000, 1)
        return top, timings

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def __enter__(self) -> Retriever:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
