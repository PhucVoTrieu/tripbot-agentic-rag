# Giai đoạn 7: Multi-Agent lập lịch trình, Thời tiết, Cung đường 1 chiều & HITL

> Mục tiêu: phối hợp nhiều tác tử chuyên biệt bằng **LangGraph** để lập lịch trình Đà Lạt nhiều ngày **gọn – không đi vòng ngược**, tích hợp **thời tiết thực tế (Open-Meteo)**, **đồng bộ 1-1 giữa văn bản LLM và bản đồ OSRM (Single Source of Truth)**, kèm **điểm dừng chờ người dùng duyệt / góp ý sửa (`interrupt()` + Checkpointer)**.

---

## 1. Kiến trúc Multi-Agent + Thời tiết + Đồng bộ OSRM + HITL (`src/tripbot/planner.py`)

```mermaid
flowchart TD
    S(["START"]) --> IN["intake_gate<br/>Trích xuất TripRequirements"]
    IN -->|"thiếu số ngày"| HI1["interrupt(need_info)<br/>Hỏi lại người dùng"]
    HI1 --> IN
    IN --> WX["check_weather<br/>Open-Meteo API (RAM cache 30p)"]
    WX --> RP["research_pois<br/>DuckDB SQL (lọc riêng resort/khách sạn)"]
    RP --> RG["research_guides<br/>Qdrant Hybrid + Rerank"]
    RG --> OPT["route_optimizer<br/>5 cung đường Đà Lạt + ngày mưa trung tâm<br/>+ sắp 1 chiều Nearest-Neighbor & 2-opt"]
    OPT --> COMP["itinerary_composer<br/>Gemini Structured Output (StructuredItinerary)"]
    COMP --> SYNC["sync_route_and_render<br/>Dựng clusters từ stops -> OSRM -> Render Markdown"]
    SYNC --> VAL["itinerary_validator<br/>Đủ Ngày 1..N, khớp điểm, không trộn 2 cung"]
    VAL -->|"fail (tối đa 1 lần)"| COMP
    VAL -->|"đạt"| HITL["human_approval<br/>interrupt(approval)"]
    HITL -->|"action = revise + feedback"| COMP
    HITL -->|"action = approve"| E(["END — Lịch trình chính thức"])
```

### Tại sao bỏ cách chia góc `atan2` cũ?
Ở bản thử nghiệm đầu, `route_optimizer` sắp POI theo góc cực `atan2` rồi **cắt đôi danh sách theo số lượng** — vô tình nhét cả *Linh Ẩn Tự* (Tây Nam, Nam Ban, `18.1 km`), *Hồ Tuyền Lâm* (Nam, `5 km`), 2 resort (*Terracotta*, *Edensee*) và *Cầu Đất Farm Cafe* (Đông Nam, `14.5 km`) vào cùng Ngày 1 (`106.6 km` đường đèo). Đồng thời LLM tự viết tự do nên đảo ngược thứ tự và bỏ sót điểm so với bản đồ.

### 3 nâng cấp triệt để đã triển khai
1. **Phân cụm theo 5 cung đường thực tế + 2-opt 1 chiều (`optimize_routes_by_day`):**
   - Giới hạn bán kính `_MAX_DALAT_RADIUS_KM = 20.0 km` (loại các điểm quá xa như *Vườn quốc gia Bidoup - Núi Bà* ở `24.9 km` khiến quãng đường đội lên `71.7 km`).
   - Lọc bỏ `hotel/resort/homestay/villa` (`is_lodging_poi`) khỏi danh sách điểm dừng tham quan và đưa vào mục gợi ý lưu trú riêng.
   - Khử trùng gần (`< 150 m` cùng loại hoặc cùng từ khoá đầu).
   - Chia **5 cung đường**: `trung_tam` (≤ `4.2 km`), `dong_cau_dat`, `bac_langbiang`, `nam_tuyen_lam`, `tay_nam_ta_nung`. **Mỗi ngày tối đa 1 cung ngoại ô** (tuyệt đối không gộp 2 hướng ngược nhau), chọn 3–5 điểm theo nhịp độ.
   - Với cung ngoại ô, bắt đầu từ **điểm xa nhất** rồi chạy **Nearest-Neighbor + 2-opt đường mở** quay dần về trung tâm (không quay đầu chữ Z).
2. **Tích hợp Thời tiết thực tế ([src/tripbot/weather.py](file:///d:/AI%20Engineer/tripbot-agentic-rag/src/tripbot/weather.py)):**
   - Gọi **Open-Meteo API** (`miễn phí`, không cần API key) lấy mã WMO, nhiệt độ min/max, xác suất mưa `%` và lượng mưa `mm` cho 1–7 ngày tới; cache RAM 30 phút và fallback theo mùa nếu lỗi mạng (không cache lỗi).
   - **Ngày mưa** (`rain_prob >= 50%`, `rain_mm >= 5 mm`, hoặc mã mưa rào/dông) tự động gán vào `trung_tam` và ưu tiên điểm trong nhà/có mái che (`is_indoor_friendly`).
   - Tích hợp thêm nhánh `route="weather"` trong [src/tripbot/agent.py](file:///d:/AI%20Engineer/tripbot-agentic-rag/src/tripbot/agent.py) cho các câu hỏi thời tiết trực tiếp trong khung chat.
3. **Điểm xuất phát `S` từ DuckDB & HITL làm rõ đúng nghĩa (đã dọn sạch patch tạm):**
   - Bỏ toàn bộ bảng hardcode `_DALAT_LANDMARKS` và các regex đoán mò số ngày/giờ kết thúc trong `intake_gate`.
   - `resolve_start_point()` tra cứu thẳng từ **DuckDB (dữ liệu OSM thật)** sau khi sửa gốc `osm.py` (thêm `place="square"`, `railway="station"`, `amenity="bus_station"`, `leisure="resort" -> lodging`).
   - Khi yêu cầu thiếu hoặc mơ hồ (vd *"đi tới tối 9h rồi về"* không rõ mấy ngày, hoặc thiếu sở thích), `intake_gate` đặt `days=null` / `needs_clarification=true` và **dừng bằng HITL `interrupt(type="need_info")`** để hỏi rõ người dùng thay vì tự đoán bừa.
   - Điểm xuất phát được ghim riêng bằng ký hiệu **`S`** (`cluster["start_point"]`) tách biệt với các điểm tham quan đánh số `1, 2, 3, 4` (`cluster["pois"]`). Khi `return_to_start=True`, sắp thứ tự vòng khứ hồi ngắn nhất (hoán vị ≤6 điểm) và OSRM tính đủ vòng `[S, 1, 2, ..., k, S]`.
4. **Single Source of Truth (`StructuredItinerary` → OSRM → Markdown):**
   - `itinerary_composer` trả JSON Pydantic (`StructuredItinerary` gồm `place_id`, `time_slot`, `activity`), **không** tự bịa số km hay tên địa điểm.
   - `sync_route_and_render` dựng lại `daily_clusters` **từ chính `stops` LLM vừa chọn**, gọi **OSRM 1 lần** (`overview=full`), rồi render Markdown gắn đúng số `1. [Sáng] ...`, `2. [Trưa] ...`, số `km`/`phút` của OSRM và dòng thời tiết từng ngày. Văn bản và bản đồ **khớp 100%**.
   - **Đã vá triệt để 5 lỗ hổng thực tế sau QA:**
     1. **`revise` thêm điểm mới ngoài giỏ 24 POI:** `sync_route_and_render` tự tra live DuckDB khi gặp tên địa điểm mới (`tra động 1 điểm mới`).
     2. **`must_visit_places` & sở thích ngoại ô không bị `prefer_center_1d` đè:** ưu tiên cung ngoại ô chứa điểm bắt buộc (vd chuyến 1 ngày đi *Đồi chè Cầu Đất*).
     3. **Kiểm tra tương thích buổi / giờ mở cửa (`check_slot_suitability`):** chặn *Chợ đêm* vào buổi Sáng/Trưa và chặn *Thác / Chùa / Thiền viện / Đồi chè / Vườn hoa / Cáp treo* vào buổi Tối (hoặc sau `close_time`).
     4. **Thời tiết theo đúng ngày đi (`start_date`):** `intake_gate` nhận mốc hôm nay (UTC+7) để đổi *"ngày mai"* / *"cuối tuần này"* sang `YYYY-MM-DD`, Open-Meteo lấy đúng ngày tới 14 ngày tới (xa hơn dùng ước tính theo mùa kèm cảnh báo).
     5. **Module LLM dùng chung (`src/tripbot/llm.py`):** xoá toàn bộ import hàm private chéo module.
   - **4 nâng cấp kiến trúc sau Stress Test kịch bản lạ (3–4 ngày ăn uống/cảm giác mạnh, gia đình có người lớn tuổi, `revise` tăng ngày):**
     1. **Tách 6 cung đường theo đường bộ thực tế (QL27C vs TL722):** tách cung Bắc cũ (`35°..165°`) thành **`bac_langbiang` (`35°..120°`)** và **`tay_bac_suoi_vang` (`120°..165°`)** vì giữa *Làng Cù Lần* và *Lang Biang* bị núi chắn, không có đường cắt ngang (giảm quãng đường ngày tệ nhất của kịch bản 4 ngày từ **`76.0 km / 135 phút`** xuống **`34.0 km / 71 phút`**). Đồng thời `itinerary_validator` cảnh báo khi OSRM 1 ngày `>= 3` điểm vượt `55 km` (1 chiều) hoặc `65 km` (khứ hồi).
     2. **Ràng buộc phủ định 3 tầng (`avoid_preferences` & `max_distance_from_center_km`):** khoá `TripRequirements.interests` (thêm `"giai_tri"`) và `avoid_preferences` (`leo_nui`, `deo_xa`, `thac_nuoc`, `tro_choi_manh`, `dong_duc`) bằng `Literal[...]`, rồi chặn đồng bộ bằng `violates_avoid_preferences()` tại cả `research_pois`, `optimize_routes_by_day` lẫn `itinerary_validator` (kịch bản gia đình người lớn tuổi giảm bán kính tối đa từ *Cầu Đất `14.6 km`* xuống **`6.56 km`**, 0 *Lang Biang*, 0 *Cầu Đất*).
     3. **Cân bằng đa dạng loại hình (`preferred_categories`):** khi người dùng thích `am_thuc`, `ca_phe`, `giai_tri`, `optimize_routes_by_day` chủ động dành slot ưu tiên loại có tần suất xuất hiện thấp nhất (`restaurant`/`cafe`/`entertainment`) trong cung đường hoặc trung tâm lân cận (tránh cảnh cả 4 ngày toàn `nature`/`attraction` dù khách xin đi ăn uống).
     4. **Đồng bộ thời tiết & số ngày khi `revise` đổi độ dài chuyến đi:** `sync_route_and_render` tự gọi lại `get_dalat_weather(days=max_day_num, ...)` và cập nhật `requirements["days"]` khi người dùng tăng từ 3 ngày lên 4 ngày (Ngày 4 không còn bị `weather=None`).

### Cơ chế Human-in-the-Loop (`interrupt()` + Checkpointer)
- LangGraph lưu toàn bộ `PlannerState` vào **Checkpointer** (`MemorySaver`) gắn với `thread_id`.
- Khi chạm `interrupt(...)`, graph **đóng băng trạng thái** và trả về payload (`need_info` hoặc `approval`) cho CLI / FastAPI.
- Người dùng có thể phản hồi **một lúc sau** qua `Command(resume=...)` — luồng tự khôi phục đúng ngay điểm dừng mà không phải nghiên cứu lại POI hay Qdrant!

---

## 2. Kết quả kiểm chứng live (sau nâng cấp Cung đường + Thời tiết + Single Source of Truth)

Yêu cầu test: *"Lập lịch trình Đà Lạt 2 ngày cho gia đình thích thiên nhiên và cà phê"*.
- `check_weather (open-meteo)`: Ngày 1 *Sương mù sáng sớm* (`12.0–23.5°C`, mưa `6%`), Ngày 2 *Mưa phùn nhẹ* (`13.1–24.5°C`, mưa `27%` — gợi ý mang dù/áo mưa mỏng).
- `research_pois`: `24` điểm tham quan (đã lọc toàn bộ resort/khách sạn), tách riêng `3` gợi ý lưu trú.
- `sync_route_and_render`: **OSRM `2/2` ngày, tổng 2 ngày chỉ `~45.3 km`** (giảm mạnh so với `106.6 km` cho riêng Ngày 1 trước đây!):
  - **Ngày 1 (`nam_tuyen_lam`):** `11.0 km`, `15 phút`, `575` điểm polyline: `1. [Sáng] Thác Prenn` → `2. [Trưa] Thác Datanla` → `3. [Chiều] Hồ Tuyền Lâm` → `4. [Tối] Quán Của Thời Thanh Xuân` (`matched=True` 4/4).
  - **Ngày 2 (`bac_langbiang`):** `34.3 km`, `72 phút`, `1,182` điểm polyline: `1. [Sáng] Làng Cu Lần` → `2. [Trưa] Thung Lũng Vàng` → `3. [Chiều] Da Phu hill` → `4. [Tối] Lang Biang` (`matched=True` 4/4).
- `itinerary_validator`: **`ĐẠT`** (không trộn 2 cung ngoại ô, 0 resort trên tuyến, văn bản và bản đồ khớp 1-1).
- Kiểm thử tự động: `ruff check src tests` sạch, **`pytest -q`: `43 passed, 1 warning`** (gồm [test_weather.py](file:///d:/AI%20Engineer/tripbot-agentic-rag/tests/test_weather.py), [test_agent.py](file:///d:/AI%20Engineer/tripbot-agentic-rag/tests/test_agent.py), [test_planner.py](file:///d:/AI%20Engineer/tripbot-agentic-rag/tests/test_planner.py)).

*(Ghi chú: lượt kiểm chứng trước khi hạ `_MAX_DALAT_RADIUS_KM` từ `25.0` xuống `20.0 km` đã bắt được lỗi thực tế khi `Vườn quốc gia Bidoup - Núi Bà` ở cách `24.9 km` khiến Ngày 2 bị đội lên `71.7 km` / `142 phút`.)*

---

## 3. So sánh với đồ án KLTN cũ

| Điểm khác biệt | Đồ án KLTN cũ | TripBot GĐ7 hiện tại |
|---|---|---|
| Hạ tầng state | Nhiều dịch vụ microservices + Redis/MinIO nặng | 1 graph LangGraph gọn nhẹ, dùng chung `Retriever` & DuckDB |
| Tối ưu tuyến | Tách service `place_route_agent` phức tạp | Hàm thuần `optimize_routes_by_day()` có unit test xác định |
| HITL | Tách node `ask_approval` + `itinerary_modifier` riêng | Dùng chuẩn `interrupt()` + `Command(resume=...)` mới nhất của LangGraph |
| Tái sử dụng | Gắn chặt vào backend riêng | Cùng 2 hàm `start_plan`/`resume_plan` dùng chung cho cả CLI lẫn FastAPI Web Demo |

---

## 4. Câu hỏi phỏng vấn AI Engineer (Giai đoạn 7)

1. **Khi nào nên dùng Multi-Agent thay vì 1 Agent đơn?**
   *Gợi ý:* Khi bài toán tách thành các trách nhiệm rõ ràng, có thể kiểm thử độc lập (thu thập dữ liệu có cấu trúc, nghiên cứu RAG, tối ưu thuật toán xác định, viết bản nháp, kiểm tra & chờ người duyệt). Nếu tác vụ đơn giản 1 bước thì 1 Agent nhanh và rẻ hơn.
2. **Checkpointer `MemorySaver` vs `PostgresSaver` khác nhau gì khi lên production?**
   *Gợi ý:* `MemorySaver` lưu RAM của 1 process — restart server hoặc chạy nhiều worker (Gunicorn/K8s) sẽ mất state `thread_id`. Production phải dùng `PostgresSaver` hoặc `RedisSaver` để bền vững và chia sẻ giữa nhiều replica.
3. **Tại sao `itinerary_validator` dùng luật xác định trước thay vì LLM-as-a-judge?**
   *Gợi ý:* Kiểm tra thiếu `Ngày 1..N` hay văn bản rỗng bằng code nhanh 0ms, 100% chính xác và không tốn token. Chỉ cần LLM validator cho tiêu chí ngữ nghĩa phức tạp (mâu thuẫn ngân sách, logic giờ mở cửa).
4. **Hàm `interrupt()` của LangGraph hoạt động thế nào khi gọi `Command(resume=...)`?**
   *Gợi ý:* Khi resume, LangGraph chạy lại node chứa `interrupt()` từ đầu node đó nhưng hàm `interrupt()` trả ngay giá trị `resume` thay vì tạm dừng nữa. Vì vậy tránh đặt side-effect không idempotent (như trừ tiền, gửi email) trước `interrupt()` trong cùng node.
5. **Tại sao khi người dùng `revise`, ta nhảy thẳng về `itinerary_composer` thay vì chạy lại từ `START`?**
   *Gợi ý:* Tiết kiệm toàn bộ độ trễ và quota của `intake_gate`, `research_pois`, `research_guides` và `route_optimizer` (kết quả nghiên cứu vẫn nằm trong `PlannerState`).
6. **Vì sao không để LLM tự ước lượng quãng đường giữa các điểm du lịch?**
   *Gợi ý:* LLM không có mô-đun tính toán địa lý — rất hay bịa số km và xếp lịch chạy zigzag qua lại thành phố. Tính bằng Haversine trên toạ độ OSM thật đảm bảo chính xác tuyệt đối.
7. **Nhược điểm của thuật toán phân cụm theo góc phương vị + Nearest-Neighbor là gì?**
   *Gợi ý:* Đường chim bay Haversine ngắn hơn đường đèo thực tế ở Đà Lạt (đường núi quanh co). Lên production nên gọi OSRM/Mapbox Directions API hoặc nhân hệ số uốn khúc (~1.3–1.4x).
8. **Nếu hệ thống có 100 người dùng lập lịch trình song song, nút thắt nằm ở đâu?**
   *Gợi ý:* LLM API latency & rate-limit (RPM/TPM), cùng RAM/VRAM nếu chạy GPU embedding/rerank chung process — cần tách queue/worker (Celery/ARQ) và dùng LLM gateway có retry/fallback.
9. **Tại sao vẫn phải giới hạn số vòng sửa tự động (`revision_count <= 1`) giữa composer và validator?**
   *Gợi ý:* Ngăn vòng lặp vô hạn khi validator liên tục báo lỗi format hoặc LLM không sửa triệt để.
10. **HITL giúp giảm rủi ro gì trong ứng dụng AI thực tế?**
    *Gợi ý:* Ngăn hệ thống tự chốt hành động quan trọng (đặt tour, gửi lịch trình sai giờ/ngân sách), đồng thời thu thập được **implicit feedback** (`approve` vs `revise` + nội dung góp ý) để cải thiện prompt và đánh giá sau này.
11. **Làm sao đảm bảo câu trả lời văn bản của LLM và bản đồ OSRM luôn khớp 100% (Single Source of Truth)?**
    *Gợi ý:* Không cho LLM viết Markdown tự do tách rời danh sách toạ độ. Ép LLM trả **Structured Output (`Pydantic`)** chỉ gồm `place_id`, `time_slot`, `activity`; sau đó backend dựng `daily_clusters` **từ chính mảng `stops` đó**, gọi OSRM 1 lần lấy `km`/`phút`/polyline thật, rồi **render Markdown xác định bằng Python**.
12. **Vì sao phải thêm 2-opt và ràng buộc 1 cung ngoại ô/ngày thay vì chỉ Nearest-Neighbor?**
    *Gợi ý:* Nearest-Neighbor dễ bị kẹt cục bộ và cắt đôi góc `atan2` không chặn khoảng cách sẽ gộp 2 hướng ngược nhau (Nam Ban + Cầu Đất). Ràng buộc tối đa 1 cung ngoại ô/ngày + bắt đầu từ điểm xa nhất quay về trung tâm + **2-opt đường mở** đảm bảo đi 1 chiều mượt, không quay đầu chữ Z.
