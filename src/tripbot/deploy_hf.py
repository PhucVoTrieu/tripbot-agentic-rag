"""Deploy 1 lệnh lên Hugging Face Spaces (Docker SDK) bằng `huggingface_hub.HfApi` (không cần git)."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from loguru import logger

from tripbot.config import ROOT, settings

_SPACE_README = """---
title: TripBot — Trợ lý Du lịch Đà Lạt
emoji: 🌲
colorFrom: green
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# TripBot — Trợ lý Du lịch Đà Lạt (Agentic RAG)

Demo công khai chạy trên Hugging Face Spaces (Docker SDK):
- **Agentic RAG (LangGraph):** Router → DuckDB SQL (3.648 POI) + Qdrant Hybrid RRF (11.205 chunks) → Gemini.
- **Multi-Agent Planner + HITL:** Lập lịch trình Đà Lạt tối ưu tuyến Haversine + duyệt / góp ý chỉnh sửa trực tiếp.
- **Optimized CPU Serving:** Dùng PyTorch CPU nhẹ (~200 MB) chạy `BAAI/bge-m3` cho query + Hybrid BM25 RRF trên 16 GB RAM miễn phí (không cần GPU, không cần thẻ tín dụng cho HF Inference API).
"""


def deploy_to_hf_space(
    repo_id: str,
    private: bool = False,
    include_qdrant_local: bool = True,
) -> str:
    """Tạo Space Docker trên Hugging Face, đẩy code + dữ liệu nhẹ và gắn Space Secrets."""
    token = settings.hf_token.strip()
    if not token:
        raise ValueError(
            "Thiếu HF_TOKEN trong `.env`. Hãy tạo token có quyền Write tại "
            "https://huggingface.co/settings/tokens rồi thêm `HF_TOKEN=hf_...` vào `.env`."
        )
    if not settings.gemini_api_key.strip():
        raise ValueError("Thiếu GEMINI_API_KEY trong `.env`.")

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    who = api.whoami()
    username = who.get("name") or who.get("fullname") or "user"
    if "/" not in repo_id:
        repo_id = f"{username}/{repo_id}"

    logger.info("Tạo/kiểm tra Hugging Face Docker Space: {}", repo_id)
    api.create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk="docker",
        private=private,
        exist_ok=True,
    )

    # Gắn secrets vào Space (không đẩy file .env!)
    api.add_space_secret(repo_id=repo_id, key="GEMINI_API_KEY", value=settings.gemini_api_key)
    api.add_space_secret(repo_id=repo_id, key="HF_TOKEN", value=token)
    if settings.qdrant_api_key:
        api.add_space_secret(repo_id=repo_id, key="QDRANT_API_KEY", value=settings.qdrant_api_key)
        api.add_space_variable(repo_id=repo_id, key="QDRANT_URL", value=settings.qdrant_url)
    if settings.langfuse_public_key and settings.langfuse_secret_key:
        api.add_space_secret(repo_id=repo_id, key="LANGFUSE_PUBLIC_KEY", value=settings.langfuse_public_key)
        api.add_space_secret(repo_id=repo_id, key="LANGFUSE_SECRET_KEY", value=settings.langfuse_secret_key)
        api.add_space_variable(repo_id=repo_id, key="LANGFUSE_HOST", value=settings.langfuse_host)

    # Gom đúng các file nhẹ cần thiết vào thư mục tạm rồi upload
    with tempfile.TemporaryDirectory(prefix="tripbot_hf_") as tmp:
        stage = Path(tmp)
        (stage / "README.md").write_text(_SPACE_README, encoding="utf8")
        shutil.copy2(ROOT / "Dockerfile.hf", stage / "Dockerfile")
        shutil.copy2(ROOT / "pyproject.toml", stage / "pyproject.toml")
        shutil.copytree(
            ROOT / "src",
            stage / "src",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        proc = stage / "data" / "processed"
        proc.mkdir(parents=True, exist_ok=True)
        shutil.copy2(settings.processed_dir / "tripbot.duckdb", proc / "tripbot.duckdb")
        shutil.copy2(settings.processed_dir / "bm25_vocab.json", proc / "bm25_vocab.json")
        if include_qdrant_local and settings.qdrant_local_dir.exists():
            shutil.copytree(settings.qdrant_local_dir, stage / "data" / "qdrant_local")
        else:
            (stage / "data" / "qdrant_local").mkdir(parents=True, exist_ok=True)
            (stage / "data" / "qdrant_local" / ".gitkeep").write_text("", encoding="utf8")

        logger.info("Đang tải mã nguồn & dữ liệu lên Space {}...", repo_id)
        api.upload_folder(
            folder_path=str(stage),
            repo_id=repo_id,
            repo_type="space",
            commit_message="Deploy TripBot Docker Space (CPU BGE-M3 + Hybrid RAG + HITL)",
        )

    url = f"https://huggingface.co/spaces/{repo_id}"
    logger.info("Deploy hoàn tất! Xem tiến trình build tại: {}", url)
    return url
