"""Cấu hình tập trung: đường dẫn, rate-limit, model, hằng số địa lý."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]

# Hộp bao (south, west, north, east) quanh Đà Lạt + Lạc Dương (Langbiang) + Đơn Dương/Đức Trọng gần kề.
DALAT_BBOX = (11.78, 108.30, 12.10, 108.62)
# Hộp rộng hơn để validate toạ độ "nằm trong Lâm Đồng cũ + vùng lân cận".
LAMDONG_BBOX = (10.9, 107.2, 12.4, 108.9)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_fallback_model: str = "gemini-3.1-flash-lite"

    user_agent: str = Field(
        default="TripBotResearchBot/0.2 (student portfolio project)"
    )
    min_interval_s: float = 1.0  # tối thiểu giữa 2 request tới cùng domain
    jitter_s: float = 0.4
    http_timeout_s: float = 30.0
    max_retries: int = 4

    prompt_version: str = "v1"
    enrich_concurrency: int = 8

    # --- Giai đoạn 3: Chunking, Embedding, Qdrant ---
    embedding_model: str = "BAAI/bge-m3"
    embedding_dim: int = 1024
    embedding_batch_size: int = 16
    embed_backend: str = "auto"  # auto | local | hf_api
    hf_token: str = ""
    chunk_max_tokens: int = 420
    chunk_overlap_tokens: int = 50
    chunk_min_tokens: int = 40
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    qdrant_collection: str = "tripbot_dalat_v1"

    # --- Giai đoạn 4: RAG (naive / hybrid / rerank + Gemini) ---
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_candidates: int = 40
    rag_top_k: int = 5
    rag_max_context_tokens: int = 3000
    rag_max_chunks_per_doc: int = 2

    # --- Giai đoạn 6–8: Agent, Observability (Langfuse) ---
    agent_retrieval_mode: str = "auto"  # auto | rerank | hybrid | naive
    corrective_score_threshold: float = 0.25
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"

    data_dir: Path = ROOT / "data"
    reports_dir: Path = ROOT / "reports"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def interim_dir(self) -> Path:
        return self.data_dir / "interim"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def manifest_path(self) -> Path:
        return self.raw_dir / "manifest.jsonl"

    @property
    def qdrant_local_dir(self) -> Path:
        return self.data_dir / "qdrant_local"

    @property
    def eval_dir(self) -> Path:
        return self.data_dir / "eval"

    @property
    def golden_eval_path(self) -> Path:
        return self.eval_dir / "golden_dalat_v1.jsonl"

    @property
    def traces_dir(self) -> Path:
        return self.data_dir / "traces"

    @property
    def chat_db_path(self) -> Path:
        return self.data_dir / "chat_history.db"

    def ensure_dirs(self) -> None:
        for d in (
            self.raw_dir,
            self.interim_dir,
            self.processed_dir,
            self.cache_dir,
            self.reports_dir,
            self.eval_dir,
            self.traces_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)


settings = Settings()
