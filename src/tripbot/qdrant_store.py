"""Qdrant Vector DB: hỗ trợ tự động Docker server (http://localhost:6333) hoặc Qdrant Local Mode trên đĩa.

Collection dùng Named Vectors:
* `dense`: 1024-dim Cosine (BAAI/bge-m3), chuẩn bị sẵn cấu hình Scalar Quantization / HNSW.
* `sparse`: SparseVector (BM25) dùng IDF của chính corpus Đà Lạt.
"""

from __future__ import annotations

import uuid

import httpx
import pandas as pd
from loguru import logger
from qdrant_client import QdrantClient, models

from tripbot.config import settings
from tripbot.embed import BM25Vectorizer, DenseEmbedder


def get_client() -> QdrantClient:
    """Ưu tiên Qdrant Cloud/Docker nếu truy cập được; ngược lại dùng Qdrant Local Mode trên đĩa."""
    url = (settings.qdrant_url or "").strip().rstrip("/")
    api_key = settings.qdrant_api_key.strip() or None
    if url:
        try:
            if api_key or url.startswith("https://"):
                logger.info("Kết nối Qdrant remote tại {}", url)
                return QdrantClient(url=url, api_key=api_key, check_compatibility=False)
            r = httpx.get(f"{url}/healthz", timeout=1.5)
            if r.status_code == 200:
                logger.info("Kết nối Qdrant server tại {}", url)
                return QdrantClient(url=url, check_compatibility=False)
        except Exception:  # noqa: BLE001
            pass
    settings.qdrant_local_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Dùng Qdrant Local Mode tại {}", settings.qdrant_local_dir)
    return QdrantClient(path=str(settings.qdrant_local_dir))


def ensure_collection(client: QdrantClient, recreate: bool = False) -> None:
    col = settings.qdrant_collection
    exists = client.collection_exists(col)
    if exists and recreate:
        client.delete_collection(col)
        exists = False
    if not exists:
        client.create_collection(
            collection_name=col,
            vectors_config={
                "dense": models.VectorParams(
                    size=settings.embedding_dim,
                    distance=models.Distance.COSINE,
                    on_disk=False,
                )
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(index=models.SparseIndexParams(on_disk=False))
            },
            hnsw_config=models.HnswConfigDiff(m=16, ef_construct=128),
        )
        for field, schema in (
            ("source", models.PayloadSchemaType.KEYWORD),
            ("doc_type", models.PayloadSchemaType.KEYWORD),
            ("topics", models.PayloadSchemaType.KEYWORD),
            ("audience", models.PayloadSchemaType.KEYWORD),
            ("lang", models.PayloadSchemaType.KEYWORD),
            ("place_ids", models.PayloadSchemaType.KEYWORD),
            ("info_freshness_risk", models.PayloadSchemaType.KEYWORD),
        ):
            client.create_payload_index(collection_name=col, field_name=field, field_schema=schema)
        logger.info("Đã tạo collection {} + 7 payload indexes", col)


def _point_uuid(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def build_index(recreate: bool = False) -> None:
    chunks_path = settings.processed_dir / "chunks.parquet"
    if not chunks_path.exists():
        raise FileNotFoundError("Chưa có chunks.parquet. Hãy chạy `tripbot index chunk` trước.")
    df = pd.read_parquet(chunks_path)
    texts = df["contextual_text"].tolist()

    # 1) Sparse BM25
    bm25 = BM25Vectorizer().fit(texts)
    bm25_path = settings.processed_dir / "bm25_vocab.json"
    bm25.save(bm25_path)
    logger.info("BM25 vocab: {} terms, avgdl={:.1f}", len(bm25.vocab), bm25.avgdl)

    # 2) Dense BGE-M3
    embedder = DenseEmbedder()
    dense_vecs = embedder.encode(texts, show_progress=True)

    # 3) Upsert vào Qdrant theo batch
    client = get_client()
    try:
        ensure_collection(client, recreate=recreate)
        rows = df.to_dict("records")
        batch_size = 128
        for start in range(0, len(rows), batch_size):
            end = min(len(rows), start + batch_size)
            points = []
            for i in range(start, end):
                rec = rows[i]
                for k, v in list(rec.items()):
                    if hasattr(v, "tolist"):
                        rec[k] = v.tolist()
                    elif v != v:
                        rec[k] = None
                s_idx, s_val = bm25.encode_doc(rec["contextual_text"])
                points.append(
                    models.PointStruct(
                        id=_point_uuid(rec["chunk_id"]),
                        vector={
                            "dense": dense_vecs[i].tolist(),
                            "sparse": models.SparseVector(indices=s_idx, values=s_val),
                        },
                        payload=rec,
                    )
                )
            client.upsert(collection_name=settings.qdrant_collection, points=points)
        info = client.get_collection(settings.qdrant_collection)
        logger.info("Qdrant {} đã lập chỉ mục {} points", settings.qdrant_collection, info.points_count)
    finally:
        client.close()


def quick_search(query: str, limit: int = 5, mode: str = "hybrid", topic: str | None = None) -> list[dict]:
    """Tìm thử dense / sparse / hybrid (RRF) / rerank ngay từ CLI (uỷ quyền cho Retriever)."""
    from tripbot.retrieval import Retriever

    q_mode = "naive" if mode == "dense" else mode
    with Retriever() as ret:
        chunks, _timings = ret.search(query, mode=q_mode, k=limit, topic=topic)
    return [
        {
            "score": round(c.score_rerank if c.score_rerank is not None else c.score_retrieval, 4),
            "source": c.source,
            "title": c.title,
            "heading": c.heading_path,
            "topics": c.topics,
            "text": c.text[:240],
        }
        for c in chunks
    ]
