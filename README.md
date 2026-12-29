# TripBot: Trợ lý du lịch Đà Lạt (Agentic RAG)

Dự án học và làm trọn lộ trình AI Engineer (**8/8 giai đoạn**): thu thập & xử lý dữ liệu thật, embedding & Qdrant Hybrid, RAG + Rerank, đánh giá & ablation, Agentic RAG (LangGraph + DuckDB SQL + Corrective RAG), Multi-Agent lập lịch trình + HITL, và FastAPI + SSE + Langfuse + Web Demo.

## Cài đặt
```powershell
python -m pip install --user uv     # một lần
cd "d:\AI Engineer\tripbot-agentic-rag"
python -m uv sync --all-extras      # tạo .venv đầy đủ (gồm PyTorch CUDA + crawler + dev)
# Hoặc chỉ cài lõi serving siêu nhẹ (không PyTorch): python -m uv sync
copy .env.example .env              # rồi điền GEMINI_API_KEY (và HF_TOKEN nếu deploy)
```

## Chạy nhanh Demo (1 lệnh)
```powershell
docker compose up -d qdrant         # Qdrant server (11.205 points, localhost:6333)
python -m uv run tripbot serve      # Mở Web Demo tại http://127.0.0.1:8000 (Swagger: /docs)
```

## Deploy lên Hugging Face Spaces (Docker nhẹ, không PyTorch)
```powershell
# Thêm HF_TOKEN (quyền Write) vào .env, sau đó chạy 1 lệnh:
python -m uv run tripbot deploy-hf tripbot-dalat
```

## Chạy từng giai đoạn qua CLI
```powershell
# Giai đoạn 2: Dữ liệu (1.519 docs, 3.648 POIs, 6.807 mentions)
python -m uv run tripbot data all

# Giai đoạn 3: Chunking, Embedding (BGE-M3 fp16 + BM25) & Qdrant (11.205 points)
python -m uv run tripbot index chunk
python -m uv run tripbot index build --recreate
python -m uv run tripbot index search "quán cà phê view rừng thông" --mode hybrid --topic ca_phe

# Giai đoạn 4: RAG (naive / hybrid / rerank + Gemini)
python -m uv run tripbot rag ask "quán cà phê view rừng thông yên tĩnh" --mode rerank --stream
python -m uv run tripbot rag ask "giá vé thác Datanla" --mode rerank --expand-window
python -m uv run tripbot rag compare --generate

# Giai đoạn 5: Đánh giá & Ablation (40 câu Golden Dataset)
python -m uv run tripbot eval build-dataset --n 35
python -m uv run tripbot eval run

# Giai đoạn 6: Agentic RAG (Router + DuckDB SQL + Corrective RAG)
python -m uv run tripbot agent ask "Tìm quán cà phê gần Hồ Xuân Hương mở cửa sau 21:00" --show-trace

# Giai đoạn 7: Multi-Agent lập lịch trình + HITL
python -m uv run tripbot plan "Lập lịch trình Đà Lạt 2 ngày cho cặp đôi thích cà phê và săn mây, 3 triệu"
```
Kiểm thử: `python -m uv run pytest -q` (34 tests) và `python -m uv run ruff check src tests`.

## Tiến độ
| Giai đoạn | Nội dung | Trạng thái |
|---|---|---|
| 1 | Nền tảng LLM, Transformer, HuggingFace ([docs/01_nen_tang_llm.md](docs/01_nen_tang_llm.md), `notebooks/01–04`) | ✅ Xong |
| 2 | Thu thập & chuẩn bị dữ liệu Đà Lạt ([docs/02_chuan_bi_du_lieu.md](docs/02_chuan_bi_du_lieu.md), [reports/data_quality.md](reports/data_quality.md)) | ✅ Xong |
| 3 | Chunking, BGE-M3 + BM25, Qdrant Vector DB ([docs/03_embedding_vectordb.md](docs/03_embedding_vectordb.md)) | ✅ Xong |
| 4 | RAG: naive, hybrid RRF, rerank + Gemini ([docs/04_rag.md](docs/04_rag.md), [reports/rag_compare.md](reports/rag_compare.md)) | ✅ Xong |
| 5 | Đánh giá (Golden Dataset, Retrieval Metrics, Judge, Ablation + Small-to-Big/Rewrite) ([docs/05_danh_gia.md](docs/05_danh_gia.md), [reports/eval_report.md](reports/eval_report.md)) | ✅ Xong |
| 6 | Agent, LangGraph, Agentic RAG (SQL DuckDB + Corrective RAG) ([docs/06_agent_langgraph.md](docs/06_agent_langgraph.md)) | ✅ Xong |
| 7 | Multi-Agent lập lịch trình + Haversine + HITL ([docs/07_multi_agent_hitl.md](docs/07_multi_agent_hitl.md)) | ✅ Xong |
| 8 | FastAPI, SSE Streaming, Langfuse, Docker & Web Demo kiểu ChatGPT (bản đồ Leaflet + lịch sử SQLite) ([docs/08_serving_demo.md](docs/08_serving_demo.md)) | ✅ Xong |
