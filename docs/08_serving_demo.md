# Giai đoạn 8: FastAPI, SSE Streaming, Docker, Langfuse & Web Demo

> Mục tiêu: đóng gói toàn bộ hệ thống TripBot (GĐ2–GĐ7) thành một **dịch vụ backend chuẩn production** có streaming SSE, observability (Langfuse + local JSONL trace), Docker Compose và giao diện **Web Demo 3 tab** chạy ngay bằng 1 lệnh.

---

## 1. Kiến trúc triển khai

```mermaid
flowchart LR
    UI["Web Demo UI<br/>(src/tripbot/web/index.html)<br/>Chat SSE | Planner HITL | DuckDB"] -->|REST / SSE| API["FastAPI + Uvicorn<br/>(lifespan: 1 Retriever chung)"]
    API --> AG["Agentic RAG (GĐ6)<br/>LangGraph StateGraph"]
    API --> PL["Multi-Agent Planner (GĐ7)<br/>HITL Checkpointer"]
    API --> DB["DuckDB (read-only)<br/>1,519 docs | 3,648 POIs"]
    AG --> QD["Qdrant Docker<br/>(11,205 points, green)"]
    PL --> QD
    AG --> GM["Gemini API<br/>(3.1-flash-lite / 3.5-flash-lite)"]
    PL --> GM
    API -.-> OBS["Observability<br/>Langfuse + data/traces/traces.jsonl"]
```

### Các thành phần đã xây dựng
- **[src/tripbot/api.py](file:///d:/AI%20Engineer/tripbot-agentic-rag/src/tripbot/api.py):**
  - `lifespan` khởi tạo **duy nhất 1 `Retriever`** dùng chung (tránh nạp trùng `BAAI/bge-m3` + `bge-reranker-v2-m3` gây OOM trên GPU **RTX 3050 4GB**).
  - Endpoints: `GET /`, `GET /health`, `GET /api/places`, `POST /api/chat`, `POST /api/chat/stream` (**SSE `text/event-stream`**), `POST /api/plan`, `POST /api/plan/{thread_id}/resume`.
- **[src/tripbot/observability.py](file:///d:/AI%20Engineer/tripbot-agentic-rag/src/tripbot/observability.py):**
  - Tự động đẩy trace lên **Langfuse** nếu `.env` có `LANGFUSE_PUBLIC_KEY` & `LANGFUSE_SECRET_KEY`; nếu chưa cấu hình thì hoạt động graceful no-op cho cloud và luôn ghi trace có cấu trúc vào `data/traces/traces.jsonl`.
- **[src/tripbot/web/index.html](file:///d:/AI%20Engineer/tripbot-agentic-rag/src/tripbot/web/index.html):**
  - Giao diện **2 cột kiểu ChatGPT** (không cần Node/build): sidebar trái quản lý **lịch sử hội thoại** (tạo mới, mở lại, đổi tên, xoá) + modal tra cứu nhanh 3.648 POI DuckDB.
  - Khung chat thống nhất **“hỏi gì làm nấy”**: tự động chuyển giữa trả lời RAG, lọc SQL, lập lịch trình Multi-Agent nhiều ngày kèm thanh **HITL duyệt / góp ý sửa / huỷ nháp** ngay dưới bản nháp, và **bản đồ Leaflet tương tác** nhúng thẳng trong bong bóng tin nhắn.

---

## 2.5. Nâng cấp Giao diện kiểu ChatGPT, Điều phối thống nhất, Bản đồ Leaflet & Lịch sử SQLite

### A. Unified Chat Orchestrator ("Hỏi gì làm nấy")
Thay vì bắt người dùng tự bấm chuyển tab giữa *Hỏi đáp* và *Lập lịch trình*, mọi tin nhắn đều đi qua **một cửa duy nhất** (`POST /api/chat` và `POST /api/chat/stream`):
1. **Đang có bản nháp HITL (`active_plan_thread_id`):**
   - Bấm nút UI (`plan_action`) đi thẳng 0ms; nếu người dùng gõ văn bản tự do (vd *"duyệt luôn đi bạn ơi"*, *"ok nhưng đổi chiều ngày 1"*, *"thôi đừng lập nữa"*), `_classify_hitl_reply()` dùng **Structured Output (`HitlIntentDecision`: `approve | revise | cancel`)** thay vì regex cứng dễ bắt nhầm.
   - Gõ câu trả lời bổ sung khi `active_plan_type == "need_info"` → `resume_plan(action="answer", answer=query)`.
   - Nếu server vừa restart làm mất `MemorySaver`, `resume_plan` trả `status="expired"` kèm thông báo lịch sự thay vì lỗi `500`.
2. **Không có bản nháp dang dở (1 cửa vào duy nhất — Tool Handoff):** đi thẳng vào ReAct Agent ([agent.py](file:///d:/AI%20Engineer/tripbot-agentic-rag/src/tripbot/agent.py)), **không gọi `classify_route()` thừa ở cửa vào**:
   - Nếu Agent gọi `tool_start_trip_planner(trip_request)` → bàn giao ngay sang Multi-Agent Planner (`start_plan`) và trả kèm `daily_clusters` + thời tiết để vẽ bản đồ OSRM!
   - Ngược lại → Agent tự gọi 0, 1 hoặc nhiều tool (`weather`, `DuckDB`, `Qdrant`, `SQL`) rồi trả lời ngay.

### B. Lưu lịch sử hội thoại bền vững bằng SQLite (`src/tripbot/chat_store.py`)
- Lưu tại `data/chat_history.db` (đã thêm `data/chat_history.db*` vào `.gitignore`).
- Bật **`PRAGMA journal_mode=WAL`** (Write-Ahead Logging — đọc/ghi đồng thời tốt hơn trên FastAPI) và **`PRAGMA foreign_keys=ON`** (xoá cuộc trò chuyện tự `ON DELETE CASCADE` toàn bộ tin nhắn).
- Hai bảng:
  - `conversations(id, title, created_at, updated_at, active_plan_thread_id, active_plan_type)`
  - `messages(id, conversation_id, role, content, meta_json, created_at)` — `meta_json` giữ nguyên `citations`, `sql_results`, `daily_clusters`, `trace_steps`, `timings_ms`, `plan_status` nên khi bấm mở lại cuộc trò chuyện cũ sẽ **vẽ lại cả bản đồ hành trình lẫn thanh HITL đang dang dở**!
- Endpoints: `GET /api/conversations`, `POST /api/conversations`, `GET /api/conversations/{id}`, `PATCH /api/conversations/{id}`, `DELETE /api/conversations/{id}`.
- *Khi lên production nhiều container:* thay `SQLite` bằng `PostgreSQL` (+ `PostgresSaver` cho LangGraph checkpointer) và `Redis` cho cache/rate-limit.

### C. Luồng vẽ bản đồ hành trình (OSM → DuckDB → Haversine → Leaflet)
```text
OSM Overpass (GĐ2) ─► places.lat / lon trong DuckDB ─► route_optimizer (Haversine, GĐ7)
  ─► daily_clusters[{day, est_distance_km, pois:[{name, lat, lon, leg_km, ...}]}]
  ─► Leaflet 1.9.4 trong index.html (L.marker số thứ tự + L.polyline nối tuyến theo màu từng ngày + nút lọc Ngày 1/2/Tất cả)
```
- Ngoài lịch trình (`daily_clusters`), các câu hỏi lọc SQL (`sql_results` có toạ độ `lat/lon`) cũng tự động hiện bản đồ ghim vị trí!

### D. Phòng chống XSS khi render Markdown
- Hàm `renderMarkdownSafe()` trong `index.html` **luôn escape HTML (`<`, `>`, `&`, `"`, `'`) trước**, rồi mới chuyển các cú pháp Markdown giới hạn (`##`, `###`, `**bold**`, `*italic*`, gạch đầu dòng, badge trích dẫn `[n]`). Tránh nguy cơ XSS nếu dữ liệu web crawl hoặc câu trả lời LLM chứa thẻ `<script>`.

### E. Kết quả kiểm chứng live (sau nâng cấp)
- `GET /health`: `ok`
- `GET /`: `200`, có `leaflet` và sidebar `convList`.
- `POST /api/chat` (*"Tìm quán cà phê gần Hồ Xuân Hương mở cửa sau 21:00"*): `route=sql`, `sql=8`, lưu SQLite thành công.
- `POST /api/chat/stream` (*"Lập lịch trình Đà Lạt 2 ngày cho cặp đôi thích cà phê và săn mây"*): `text/event-stream`, `route=plan`, `status=interrupted`, `days=2`, `has_coords=True`.
- `POST /api/chat` (`plan_action="approve"`): `status=completed`, `GET /api/conversations/{id}` xác nhận đủ **4 tin nhắn** và `active_plan_thread_id=None`.
- Kiểm thử cuối: `ruff check src tests` sạch, **`pytest -q`: 36/36 passed** (gồm [test_chat_store.py](file:///d:/AI%20Engineer/tripbot-agentic-rag/tests/test_chat_store.py) và [test_api.py](file:///d:/AI%20Engineer/tripbot-agentic-rag/tests/test_api.py)).

---

## 2.6. Định tuyến đường bộ thực tế (OSRM) & Thiết kế lại Giao diện (`frontend-design`)

### A. Định tuyến đường bộ bằng OSRM (`src/tripbot/routing.py`)
Trước đây `route_optimizer` chỉ trả đường chim bay (`Haversine`), nên trên bản đồ nối thẳng giữa 2 điểm xuyên qua hồ/núi và quãng đường ở địa hình đồi núi Đà Lạt bị lệch rất xa thực tế.

- **Module mới:** [src/tripbot/routing.py](file:///d:/AI%20Engineer/tripbot-agentic-rag/src/tripbot/routing.py)
  - Gọi OSRM public API (`https://router.project-osrm.org/route/v1/driving/...?overview=full&geometries=geojson`). Dùng `overview=full` (thay vì `overview=simplified` vì Douglas-Peucker quá mạnh sẽ cắt góc các khúc cua tay áo ở Đà Lạt khi zoom gần) kèm `smoothFactor: 0.5` trên Leaflet `L.polyline`.
  - **Đảo hệ toạ độ:** OSRM/GeoJSON trả `[lon, lat]`, trong khi Leaflet cần `[lat, lon]` → hoán đổi bắt buộc trong `fetch_osrm_route()`.
  - **RAM cache:** lưu cache theo bộ toạ độ đã làm tròn 5 chữ số thập phân (~1m) để tránh gọi lại cùng một tuyến (chỉ cache kết quả OSRM thành công, không cache lỗi).
  - **Fallback an toàn về Haversine:** khi timeout, mất mạng, rate-limit hoặc JSON lỗi, tự trả `route_source="haversine"` kèm ước tính `duration_min` (~25 km/h) và đường nối thẳng để UI không bao giờ crash.
  - **`enrich_clusters_with_osrm(clusters)`:** tạo dict mới có thêm `route_source`, `osrm_distance_km`, `osrm_duration_min`, `route_geometry` (không mutate input).
- **Tích hợp vào [src/tripbot/planner.py](file:///d:/AI%20Engineer/tripbot-agentic-rag/src/tripbot/planner.py):**
  - Giữ `optimize_routes_by_day()` thuần tuý xác định/offline để dễ unit test.
  - Gọi `enrich_clusters_with_osrm(clusters)` trong `route_optimizer_node`, ưu tiên hiển thị `osrm_distance_km` & `osrm_duration_min` trong prompt gửi LLM và trong `trace_steps`.

### B. Kết quả kiểm chứng OSRM thực tế tại Đà Lạt
Kiểm thử trên dữ liệu thật trong DuckDB (`search_places` → `optimize_routes_by_day` → `enrich_clusters_with_osrm`):
- **Ngày 1** (4 điểm): `haversine_km = 21.34 km` vs **`osrm_km = 45.6 km`** (`45 phút`, **`50` điểm polyline** bám đường thực tế).
- **Ngày 2** (4 điểm): `haversine_km = 26.87 km` vs **`osrm_km = 43.6 km`** (`41 phút`, **`124` điểm polyline** bám đường thực tế).

> Địa hình đèo dốc Đà Lạt làm quãng đường thực tế dài gấp ~1.6×–2.1× đường chim bay — đây là lý do cốt lõi phải tách riêng bước phân cụm (`Haversine` nhanh, không tốn network) và bước vẽ/tính quãng đường cuối (`OSRM`).

### C. Thiết kế lại Giao diện ([src/tripbot/web/index.html](file:///d:/AI%20Engineer/tripbot-agentic-rag/src/tripbot/web/index.html))
Áp dụng có chủ đích theo hướng dẫn `frontend-design` và bố cục mẫu người dùng chọn:
- **Bảng màu hoàng hôn Đà Lạt:** `night-fog #11131c` (nền chính), `pine-slate #181b28` (sidebar, thẻ bản đồ, ô nhập), `mist-surface #222638` (tab phụ, bong bóng người dùng), `hydrangea #6d74ff` (màu nhấn cẩm tú cầu, tab đang chọn, tuyến Ngày 1), `cloud-ink #eceff7` (chữ chính), `dusk-muted #959db8` (chữ phụ). Màu tuyến theo ngày: `#6d74ff`, `#22a6b3`, `#e5983b`, `#d96b9a`, `#52b788`.
- **Typography tiếng Việt rõ nét:** cặp font `Bricolage Grotesque` (600–700 cho tiêu đề/thương hiệu) + `Be Vietnam Pro` (400–600 cho nội dung/UI), giới hạn độ rộng dòng `max-width: 72ch`, `line-height: 1.62`.
- **Loại bỏ dấu vết giao diện mẫu (template tells):** bỏ toàn bộ nhãn `ALL-CAPS`, bỏ `→` gắn vào nút, bỏ dấu chấm giữa `A · B · C`, bỏ font monospace cho nhãn nhỏ, bỏ lưới 2×2 thẻ emoji và bỏ thuật ngữ kỹ thuật (`DuckDB`, `Qdrant`, `Hybrid RAG`, `Guardrail`, `HITL`) khỏi lời chào và nút bấm.
- **Thẻ bản đồ tâm điểm `Tuyến đường đề xuất`:**
  - Tiêu đề kèm link `OpenStreetMap`, thanh tab ngày (`Ngày 1 - Đà Lạt`, `Ngày 2 - Đà Lạt`, `Tất cả`) **mặc định mở Ngày 1**.
  - Huy hiệu nổi trên góc trái bản đồ (`Tuyến xe OSRM, X km, Y phút` hoặc `Ước tính đường chim bay, X km`).
  - Polyline dày bo tròn (`weight: 5`, `lineCap: 'round'`) bám đường thực tế từ `route_geometry` (nét đứt nếu fallback Haversine) và ghim tròn đánh số `1, 2, 3...`.
  - **Danh sách điểm dừng đánh số có thể bấm** bên dưới bản đồ (`1. Tên địa điểm - Địa chỉ`): bấm vào sẽ mượt mà `flyTo` tới marker và mở popup.
- **Fallback máy chủ tile bản đồ 3 tầng (`addResilientTileLayer`):** trên một số mạng/ISP Việt Nam, `tile.openstreetmap.org` bị lỗi phân giải DNS (`Errno 11001`) khiến nền bản đồ trống xám dù tuyến OSRM và marker vẫn hiện. Giao diện tự động dùng `tile.openstreetmap.fr/osmfr` trước, nếu ≥3 tile lỗi sẽ chuyển sang `tile.openstreetmap.de`, và cuối cùng là `Esri World_Street_Map`.
- **Hiển thị thời tiết & buổi tham quan đồng bộ 1-1:** thanh tóm tắt thời tiết ngay dưới tab từng ngày (`Thời tiết ngày 28/12: Sương mù sáng sớm, 12–23.5°C, mưa 6%`) và nhãn buổi `[Sáng]` / `[Trưa]` / `[Chiều]` / `[Tối]` trong danh sách điểm dừng dưới bản đồ để khớp tuyệt đối với văn bản.
- **Đồng bộ tham chiếu số thứ tự bản đồ, nguồn review & trích dẫn bấm được (multi-turn):**
  - `ChatStore.get_history_for_llm()` ([chat_store.py](file:///d:/AI%20Engineer/tripbot-agentic-rag/src/tripbot/chat_store.py)) gắn kèm danh sách địa điểm đã đánh số trên bản đồ (`[Danh sách địa điểm đã hiển thị đánh số trên bản đồ: 1. ... | 2. ...]`, khớp đúng `sqlPins` có toạ độ và `daily_clusters`) và `_build_initial_contents()` ([agent.py](file:///d:/AI%20Engineer/tripbot-agentic-rag/src/tripbot/agent.py)) bảo toàn khối này khi cắt gọn lịch sử dài, giúp hỏi nối tiếp *"quán số 5"* gọi đúng địa điểm số 5 thay vì đoán mò.
  - `tool_get_place_details` ([agent.py](file:///d:/AI%20Engineer/tripbot-agentic-rag/src/tripbot/agent.py)) đăng ký trực tiếp `url` của các bằng chứng `mentions` vào `all_citations` (đánh số `[n]` kèm `source` theo domain, tái sử dụng số nếu trùng URL) và gợi ý Agent gọi thêm `tool_search_guides` khi bằng chứng DuckDB còn ngắn/chỉ có địa chỉ.
  - `renderMarkdownSafe(raw, citations)` ([index.html](file:///d:/AI%20Engineer/tripbot-agentic-rag/src/tripbot/web/index.html)) biến `[n]` thành thẻ `<a class="cite-sup" href="..." target="_blank" rel="noopener">` bấm mở bài gốc trực tiếp (và hỗ trợ an toàn link Markdown `https?://` sau khi escape HTML).
- **Accessibility:** tôn trọng `prefers-reduced-motion`, viền `:focus-visible` rõ, toàn bộ nút điều khiển là `<button>` hỗ trợ bàn phím.

### D. Kiểm thử sau nâng cấp OSRM + UI
- `ruff check src tests`: `All checks passed!`
- `pytest -q`: **`40 passed, 1 warning`** (bổ sung [tests/test_routing.py](file:///d:/AI%20Engineer/tripbot-agentic-rag/tests/test_routing.py) test hoán đổi `lon/lat`, RAM cache, fallback Haversine và không mutate input; monkeypatch OSRM trong [tests/test_planner.py](file:///d:/AI%20Engineer/tripbot-agentic-rag/tests/test_planner.py) để giữ test 100% offline).
- `GET http://127.0.0.1:8000/`: `200 OK`, xác nhận đầy đủ font/thành phần mới và không còn thuật ngữ kỹ thuật bị loại bỏ.
- *Lưu ý vận hành:* vì `tripbot serve` đang chạy sẵn trên cổng `8000` (giữ lock `data/qdrant_local/` và VRAM GPU 4GB), giao diện HTML mới đã hiển thị ngay khi tải lại trang, còn thay đổi backend trong `planner.py`/`routing.py` sẽ có hiệu lực sau khi khởi động lại `tripbot serve`.

- **[Dockerfile](file:///d:/AI%20Engineer/tripbot-agentic-rag/Dockerfile) & [docker-compose.yml](file:///d:/AI%20Engineer/tripbot-agentic-rag/docker-compose.yml):**
  - `qdrant` chạy mặc định ở cổng `6333/6334` (đã đồng bộ đủ **11,205 points**, `status: green`).
  - Service `api` nằm dưới profile `app` (`docker compose --profile app up --build`), tự nối `QDRANT_URL=http://qdrant:6333`.

---

## 2. Kết quả kiểm chứng live

- `GET /health`:
  - `status`: `"ok"`
  - `duckdb`: `documents = 1,519`, `places = 3,648`
  - `qdrant`: `mode = "docker"`, `status = "green"`, `points_count = 11,205`
- `GET /`: `200 OK` (phục vụ giao diện demo Web UI).
- `GET /api/places?category=cafe&near_place=Ho Xuan Huong&limit=3`: trả về `3` quán cà phê gần Hồ Xuân Hương kèm khoảng cách.
- `POST /api/chat` (`"Phú Quốc nên ăn gì?"`): `route = "refuse"`, trả `trace_id = 34e82d26bbb744e49bc3e66670c9c04b` và ghi vào `data/traces/traces.jsonl`.
- `pytest -q`: **34/34 passed** (bao gồm `tests/test_api.py` kiểm tra cả SSE `event: step`, `event: token`, `event: done` và vòng HITL).

---

## 3. Cách chạy Demo (1 lệnh)

```powershell
# 1) Đảm bảo Qdrant Docker đang chạy
docker compose up -d qdrant

# 2) Chạy FastAPI + Web Demo UI
python -m uv run tripbot serve
# Mở trình duyệt: http://127.0.0.1:8000
# Tài liệu API tương tác (Swagger): http://127.0.0.1:8000/docs
```

---

## 4. Câu hỏi phỏng vấn AI Engineer (Giai đoạn 8)

1. **Vì sao FastAPI là lựa chọn số 1 cho serving AI/LLM?**
   *Gợi ý:* Hỗ trợ `async/await` trên ASGI (`Uvicorn`), validate input/output chặt bằng Pydantic, tự sinh Swagger `/docs` và hỗ trợ `StreamingResponse` (SSE) rất gọn.
2. **Tại sao phải khởi tạo `Retriever` (embedding/reranker) trong `lifespan` thay vì bên trong mỗi request?**
   *Gợi ý:* Nạp model `BGE-M3` + `bge-reranker-v2-m3` mất 10–15s và chiếm ~2.5GB VRAM. Nạp 1 lần lúc khởi động giúp request sau chỉ tốn ~1s và không bị OOM do nạp trùng model.
3. **SSE (`text/event-stream`) khác WebSocket ở điểm nào? Khi nào chọn cái nào?**
   *Gợi ý:* SSE là luồng 1 chiều HTTP cực nhẹ (tự reconnect, dễ đi qua proxy/CDN) → chuẩn mực cho Chatbot text và stream Agent steps. WebSocket là 2 chiều → cần cho Voice AI thời gian thực.
4. **Cần theo dõi những gì trong LLMOps / Observability (Langfuse)?**
   *Gợi ý:* Trace từng bước (router → SQL/RAG → rerank → LLM), latency p50/p95/p99, token usage & chi phí mỗi request, tỉ lệ refusal/retry, và user feedback (thumbs up/down, approve/revise).
5. **Nếu server API phải xử lý đồng thời nhiều người dùng nhưng GPU chỉ có 4GB VRAM?**
   *Gợi ý:* Tách GPU embedding/rerank sang inference server riêng có **dynamic batching** (hoặc chuyển sang API embedding/rerank), đặt giới hạn concurrency/semaphore để tránh OOM và scale ngang container FastAPI stateless.
6. **Vì sao nên giữ `session_id` / `Checkpointer` ngoài RAM khi scale nhiều container Docker?**
   *Gợi ý:* Khi có 2+ container sau Load Balancer, request sau có thể rơi vào container khác. Dùng Redis/PostgreSQL để chia sẻ session & LangGraph checkpoints.
7. **Endpoint `/health` nên kiểm tra những gì (liveness vs readiness)?**
   *Gợi ý:* *Liveness* chỉ báo process còn sống; *Readiness* (như `/health` ở đây) kiểm tra cả kết nối tới DuckDB và Qdrant để Load Balancer không đẩy traffic vào pod lỗi.
8. **Chạy app bằng Docker giúp giải quyết vấn đề gì?**
   *Gợi ý:* Đóng gói nhất quán OS, Python version, dependency (`uv`/`pyproject.toml`), dễ tái lập trên máy khác và triển khai lên cloud/Kubernetes.
9. **Làm sao bảo mật API key và chống lạm dụng khi public demo lên mạng?**
   *Gợi ý:* Không bao giờ commit `.env` (chỉ mount/inject qua secrets), đặt rate-limit theo IP (vd `slowapi`/Nginx), giới hạn độ dài `query` (`max_length=1000` trong Pydantic), thêm auth nếu cần.
10. **Cách nối Offline Eval (GĐ5) với Online Observability (GĐ8)?**
    *Gợi ý:* Lấy mẫu các trace lỗi hoặc câu user `revise`/dislike từ `traces.jsonl`/Langfuse, ẩn danh PII rồi thêm ngược vào `golden_dalat_v1.jsonl` để liên tục nâng cấp hệ thống (data flywheel).
11. **Vì sao bật `PRAGMA journal_mode=WAL` cho SQLite trong FastAPI?**
    *Gợi ý:* Mặc định SQLite khoá toàn file khi ghi, dễ gây lỗi `database is locked` khi nhiều request đọc/ghi đồng thời. Chế độ WAL cho phép **nhiều người đọc song song với 1 người ghi**, rất hợp cho app demo/nội bộ trước khi nâng lên PostgreSQL.
12. **Vì sao phải lưu `meta_json` (chứa `daily_clusters`, `citations`, `trace_steps`) thay vì chỉ lưu text tin nhắn?**
    *Gợi ý:* Để khi người dùng mở lại cuộc trò chuyện cũ (hoặc F5 trình duyệt), giao diện khôi phục được trọn vẹn **bản đồ hành trình, nguồn trích dẫn `[n]` và trạng thái HITL** chứ không bị mất ngữ cảnh trực quan.
13. **Cách xử lý lỗi khi server restart làm mất `MemorySaver` nhưng SQLite vẫn còn `active_plan_thread_id`?**
    *Gợi ý:* Không để crash `500`: `resume_plan()` kiểm tra `graph.get_state(cfg).values`; nếu rỗng thì trả `status="expired"` để API xoá `active_plan_thread_id` và nhắc người dùng gửi lại yêu cầu mới. Lên production khắc phục triệt để bằng `PostgresSaver`.
14. **Khi render Markdown do LLM sinh ra trên trình duyệt, rủi ro bảo mật lớn nhất là gì?**
    *Gợi ý:* **XSS (Cross-Site Scripting)** nếu dữ liệu nguồn/LLM chứa HTML/JS độc hại rồi nhét thẳng vào `innerHTML`. Phải escape toàn bộ ký tự đặc biệt HTML trước khi parse Markdown (hoặc dùng DOMPurify).
15. **Tại sao nên tách `optimize_routes_by_day` (Haversine) khỏi `enrich_clusters_with_osrm` (OSRM API)?**
    *Gợi ý:* Phân cụm + sắp xếp Nearest-Neighbor bằng Haversine chạy nội bộ trong <1ms và hoàn toàn xác định/dễ test. OSRM chỉ cần gọi **1 lần/ngày** cho danh sách điểm đã chốt (với `RAM cache` + fallback Haversine), vừa giảm latency và rate-limit API ngoài, vừa cho quãng đường chính xác hơn gấp ~2× trên địa hình đồi núi như Đà Lạt.
16. **Lỗi kinh điển nhất khi tích hợp OSRM / GeoJSON với Leaflet là gì?**
    *Gợi ý:* **Ngược thứ tự kinh độ/vĩ độ:** OSRM và GeoJSON dùng `[lon, lat]`, trong khi Leaflet dùng `[lat, lon]`. Không hoán đổi sẽ vẽ tuyến đường sang tận giữa đại dương hoặc nước khác.
