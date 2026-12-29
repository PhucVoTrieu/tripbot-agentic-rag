# Giai đoạn 6: Agent, LangGraph & Agentic RAG (Native Tool Calling / ReAct)

> Mục tiêu: nâng cấp từ pipeline RAG cố định (`query → Qdrant → LLM`) và Router cứng (`if/elif`) sang **Agentic RAG chuẩn Native Tool Calling (ReAct)** trên **LangGraph `StateGraph`**: LLM tự đọc docstring + schema của 5 công cụ thật, tự quyết gọi **1 hay nhiều tool song song hoặc nối tiếp** (ví dụ *"Thời tiết hôm nay đi đâu chơi?"* → gọi `tool_get_weather` trước rồi mới gọi `tool_search_places` + `tool_search_guides`), đồng thời tự sửa lỗi (**Corrective RAG**) khi điểm truy xuất thấp.

---

## 1. Kiến trúc LangGraph ReAct `StateGraph` + Tool Handoff (`src/tripbot/agent.py`)

```mermaid
flowchart TD
    S(["START"]) --> R["agent_reason\nGemini Native Tool Calling\n(6 tools có docstring + type schema)"]
    R -->|"gọi tool_start_trip_planner"| HO["finalize (handoff)\nBàn giao sang Multi-Agent Planner"]
    R -->|"gọi tool khác\n(step <= 4)"| EX["execute_tools\nChạy song song/nối tiếp các tool\n& trả function_response"]
    EX --> R
    R -->|"đủ thông tin hoặc\ntừ chối ngoài phạm vi"| FIN["finalize\nTrích citations [1],[2] & tổng hợp"]
    HO --> E(["END"])
    FIN --> E
```

### 6 Công cụ (Tools) khai báo trực tiếp cho Gemini (1 cửa vào duy nhất)
1. **`tool_get_weather(days)`:** dự báo thời tiết thực tế Đà Lạt 1–7 ngày từ Open-Meteo (nhiệt độ, mưa, lời khuyên trang phục/hoạt động).
2. **`tool_search_places(query, category, max_price_vnd, open_after_hhmm, near_place, radius_km, limit)`:** lọc 3.659 địa điểm Đà Lạt có toạ độ trong DuckDB (tự động ghim bản đồ).
3. **`tool_get_place_details(name)`:** tra chi tiết + tối đa 5 đoạn review thực tế cho 1 địa điểm cụ thể.
4. **`tool_search_guides(query, topic, k)`:** tìm kiếm Hybrid + Cross-encoder Rerank trong 11.205 chunk cẩm nang trên Qdrant, đánh số trích dẫn nối tiếp `[1], [2]...`.
5. **`tool_run_readonly_sql(sql)`:** chạy SQL `SELECT`/`WITH` read-only cho câu hỏi thống kê/đếm/xếp hạng.
6. **`tool_start_trip_planner(trip_request)` (Agent Handoff):** bàn giao sang Multi-Agent Planner ([planner.py](file:///d:/AI%20Engineer/tripbot-agentic-rag/src/tripbot/planner.py)) khi người dùng yêu cầu lập lịch trình kèm bản đồ OSRM & HITL — **loại bỏ hoàn toàn bước `classify_route()` gọi LLM dư thừa ở cửa vào `api.py`**!

### Vì sao nâng cấp từ Structured Router sang Native Tool Calling?
- **Giải quyết câu hỏi đa bước phụ thuộc kết quả (multi-hop):** Ở kiến trúc Router cũ (`route: Literal["sql", "rag", "weather", ...]`), hỏi *"Thời tiết hôm nay ở Đà Lạt đi đâu chơi?"* bị kẹt vì chỉ được chọn 1 nhánh; hoặc phải điền bộ lọc quán trước khi biết trời nắng hay mưa. Với **Native Tool Calling**, Agent tự gọi `tool_get_weather` trước → thấy trời mưa hay nắng → tự quyết định gọi tiếp `tool_search_places` và `tool_search_guides` với tiêu chí phù hợp.
- **Corrective RAG tự nhiên (bài học GĐ4–GĐ5):** khi `tool_search_guides` trả về `max_rerank < 0.25`, kết quả tool kèm dòng `[CẢNH BÁO ĐỘ TIN CẬY THẤP]` để chính Agent tự suy luận, viết lại từ khoá hoặc bỏ `topic` rồi gọi lại.
- **Chặn vòng lặp & bảo mật:** giới hạn `MAX_TOOL_STEPS = 4` (nếu chạm trần, `finalize` gọi tổng hợp dứt điểm không kèm tool); DuckDB luôn mở `read_only=True` và chặn từ khoá ghi/DDL/nhiều câu lệnh `;`.
- **Tách nhánh `plan`:** `tool_start_trip_planner` bàn giao trực tiếp từ `agent_reason` sang Multi-Agent Planner ([planner.py](file:///d:/AI%20Engineer/tripbot-agentic-rag/src/tripbot/planner.py)), không cần gọi router LLM thừa ở cửa vào `api.py`.
- **Module LLM dùng chung ([src/tripbot/llm.py](file:///d:/AI%20Engineer/tripbot-agentic-rag/src/tripbot/llm.py)):** gom `call_gemini_json`, `call_gemini_text`, `call_gemini_with_tools` (fallback model + retry backoff) dùng chung cho `agent.py`, `planner.py`, `api.py` (không còn import hàm private chéo module).
- **Lịch sử đa lượt & nới lọc thông minh:** giữ **2 tin nhắn gần nhất tới `3,000` ký tự** (hỏi nối tiếp về Ngày 2 của lịch trình không bị cụt); `tool_get_weather` hỗ trợ `start_date` tối đa 14 ngày; `tool_search_places` trả gợi ý khi bộ lọc `max_price_vnd`/`open_after_hhmm` ra 0 kết quả do thiếu độ phủ giá trong DuckDB.
- **Sửa sau Stress Test khách hàng thực tế:**
  - **Parser trích dẫn gộp (`src/tripbot/generate.py`):** cập nhật `_CITE_RE` sang `r"\[(\d+(?:\s*,\s*\d+)*)\]"` để `extract_used_citations` bắt đầy đủ cả `[3, 4, 6]` chứ không bỏ sót như regex `[n]` cũ.
  - **Khử trùng địa điểm trong `search_places()` (`src/tripbot/tools.py`):** thêm `_dedupe_search_results()` bỏ các dòng trùng tên chuẩn hoá (sau khi lược bỏ tiền tố `quán/tiệm/nhà hàng/cafe/the`) khi trùng địa chỉ hoặc nằm trong bán kính `<= 250 m`, đồng thời giữ lại các chi nhánh thật khác đường/cách xa nhau (vd *Lẩu Gà Lá É Tao Ngộ* ở `5 Đường 3/4` và `99 Phù Đổng Thiên Vương`).
  - **Tách truy vấn hoạt động vs tên địa điểm:** cập nhật docstring `tool_search_places` hướng dẫn LLM không nhét động từ hoạt động (*"trượt phao"*, *"đua xe"*, *"săn mây"*) vào bộ lọc tên quán mà gọi `tool_search_guides` trước để tìm đúng tên điểm vui chơi rồi mới tra DuckDB.

---

## 2. Kết quả kiểm chứng thật (`tripbot agent ask --show-trace`)

| Câu hỏi | Nhánh router | Thời gian | Kết quả thực tế |
|---|---|---|---|
| *"Tìm quán cà phê gần Hồ Xuân Hương mở cửa sau 21:00"* | `sql` (`rewrite=False`) | **9.8s** (`tools_ms = 90.6ms`, **không cần nạp GPU**) | Trả đúng 7 quán từ DuckDB kèm địa chỉ, giờ đóng cửa (`22:00–23:00`, `24/7`) và khoảng cách Haversine (`0.95–1.13 km`) |
| *"Gợi ý quán cà phê view rừng thông yên tĩnh và cho biết địa chỉ"* | `both` (`rewrite=False`) | 39.3s (gồm cold-start nạp BGE-M3 + Reranker) | Kết hợp `sql_tool` (8 quán) + `rag_tool` (Docker Qdrant `max_rerank = 0.933`), trả về *Horizon, Túi Mơ To, Bùi Văn Ngọ, Ixora, Kokoro* kèm trích dẫn `[1][2][3][5]` |
| *"Phú Quốc nên ăn hải sản ở đâu?"* | `refuse` (`rewrite=False`) | **1.57s** (**0 GPU / 0 retrieval**) | Router chặn ngay từ đầu, từ chối lịch sự ngoài phạm vi Đà Lạt / Lâm Đồng |

> **Phát hiện nhỏ về chất lượng dữ liệu khi chạy live:** ở nhánh `sql`, quán *Len's Cafe* hiển thị `Giá: 1,000,000đ` (bị gộp nhầm từ con số lớn nào đó trong bài blog ở GĐ2). Trong production nên thêm ràng buộc kiểm tra outlier giá theo `category` (vd `cafe` hợp lý `15k–250k`).

---

## 3. So sánh hướng tiếp cận & Framework

| Khía cạnh | ReAct tự do (loop) | Plan-and-Execute | LangGraph `StateGraph` (dự án này) |
|---|---|---|---|
| Kiểm soát luồng | Thấp (LLM tự quyết vô hạn vòng) | Trung bình | **Cao** (cạnh điều kiện rõ ràng, trần retry=1) |
| Debug & Observability | Khó tái lập | Dễ hơn | Rất dễ (`trace_steps` + `stream_mode="updates"`) |
| Độ trễ & chi phí | Dễ đội lên do gọi nhiều vòng | Tốt cho tác vụ rất dài | Thấp (chỉ gọi tool cần thiết) |

**So sánh framework Agent trên thị trường:**
- **LangGraph:** mạnh nhất cho workflow có trạng thái, rẽ nhánh, retry và HITL (`interrupt()`), gần production.
- **CrewAI:** API đơn giản theo vai trò (role-based multi-agent), hợp làm prototype nhanh nhưng khó kiểm soát chi tiết luồng rẽ nhánh.
- **AutoGen:** mạnh về đối thoại giữa các agent tự do / chạy code sandbox.
- **PydanticAI:** gọn nhẹ, type-safe rất tốt cho agent đơn giản gọi structured tools.

---

## 4. Câu hỏi phỏng vấn AI Engineer (Giai đoạn 6)

1. **Agentic RAG khác Naive/Standard RAG ở điểm cốt lõi nào?**
   *Gợi ý:* Standard RAG luôn chạy cố định 1 bước truy xuất rồi sinh câu trả lời. Agentic RAG tự **định tuyến nguồn dữ liệu** (SQL vs Vector vs Refuse), **đánh giá chất lượng ngữ cảnh** (Corrective RAG), và **tự sửa/thử lại có giới hạn** trước khi trả lời.
2. **Tại sao cần `read_only=True` + allowlist/denylist khi cấp SQL Tool cho Agent?**
   *Gợi ý:* Để phòng chống prompt injection và lỗi LLM sinh câu lệnh phá hoại (`DROP`, `DELETE`, `ATTACH` đọc file hệ thống). Tốt hơn nữa là ưu tiên **parameterized tool** (`search_places`) thay vì free-form text-to-SQL khi schema hẹp.
3. **Vì sao luôn phải giới hạn `retry_count` (ở đây tối đa 1 vòng) trong Corrective RAG?**
   *Gợi ý:* Tránh vòng lặp vô hạn gây đốt token, treo request (timeout) và đội độ trễ p95.
4. **Confidence gate từ Cross-encoder khác gì việc để LLM tự từ chối?**
   *Gợi ý:* Cross-encoder chấm rẻ và nhanh (~0.8s local GPU), giúp phân biệt ngữ cảnh ngoài phạm vi sớm để kích hoạt rewrite/fallback hoặc bỏ qua lời gọi LLM tổng hợp đắt tiền.
5. **Làm sao thiết kế Agent để stream tiến trình (UX tốt hơn) ra giao diện web?**
   *Gợi ý:* Dùng `graph.stream(..., stream_mode="updates")` (như hàm `stream_agent_events()` trong `agent.py`) để đẩy từng event `step` qua SSE ngay khi mỗi node hoàn tất.
6. **Khi nào nên dùng Structured Tool (`search_places`) vs Text-to-SQL tự do?**
   *Gợi ý:* Với 80–90% câu hỏi lặp lại (lọc giá, giờ, khoảng cách, loại hình), Structured Tool an toàn, nhanh và chính xác hơn. Chỉ cần Text-to-SQL khi có câu hỏi phân tích phức tạp (GROUP BY, JOIN nhiều bảng) và phải bọc chặt bằng AST parser / quyền DB read-only.
7. **Làm sao xử lý câu hỏi hội thoại nhiều lượt (*"Nó mở cửa tới mấy giờ?"*)?**
   *Gợi ý:* Truyền `history` ngắn (6 lượt gần nhất) vào `router` và bật conditional query rewrite để biến đại từ *"nó"* thành tên địa điểm cụ thể trước khi gọi SQL/RAG.
8. **Tại sao câu hỏi *"Phú Quốc ăn gì"* nên chặn ngay ở `router` thay vì để retriever chạy?**
   *Gợi ý:* Tiết kiệm toàn bộ độ trễ/tài nguyên GPU (chỉ mất `1.57s` thay vì `3–5s`) và loại bỏ hẳn rủi ro LLM bị nhiễu bởi các bài tour liên tỉnh *Đà Lạt – Phú Quốc*.
9. **Làm sao đánh giá riêng chất lượng của `router`?**
   *Gợi ý:* Xây bộ test gắn nhãn `(query → expected_route)` (vd 30–50 câu phủ `sql`, `rag`, `both`, `refuse`) và đo **Routing Accuracy / Confusion Matrix** như một bài unit/eval test độc lập.
10. **Nếu Qdrant trả kết quả yếu (`low_confidence`) sau 1 vòng retry thì hệ thống nên làm gì?**
    *Gợi ý:* Không bịa — chèn `conf_note` ép `synthesize` chỉ trả lời phần có bằng chứng chắc chắn hoặc từ chối thẳng; trong production có thể thêm fallback nhánh `web_search` có kiểm soát.
