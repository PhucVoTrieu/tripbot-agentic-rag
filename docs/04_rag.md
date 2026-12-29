# Giai đoạn 4: RAG — Naive → Hybrid → Rerank & Sinh câu trả lời bằng Gemini

> Mục tiêu: xây dựng pipeline RAG end-to-end đầy đủ 3 cấp độ truy xuất (`naive` → `hybrid` → `rerank`), ghép context có kiểm soát ngân sách token, sinh câu trả lời bằng **Gemini** kèm trích dẫn nguồn `[n]`, từ chối khi ngoài phạm vi, và đo thực tế sự khác biệt giữa 3 chế độ trên dữ liệu Đà Lạt.

---

## 1. Luồng xử lý end-to-end

```mermaid
flowchart LR
    Q["Câu hỏi người dùng"] --> E["BGE-M3 (Dense 1024-dim)<br/>+ BM25 (Sparse)"]
    E --> QD["Qdrant (tripbot_dalat_v1)<br/>11,205 chunks"]
    QD -->|naive: top-k dense| CTX["build_context()<br/>max 2 chunks/doc, <=3000 tokens"]
    QD -->|hybrid: dense + sparse<br/>Fusion RRF k=60| CTX
    QD -->|rerank: RRF top-40| CE["Cross-Encoder<br/>bge-reranker-v2-m3 (fp16)"]
    CE -->|top-k| CTX
    CTX --> LLM["Gemini 3.1-flash-lite<br/>(fallback: 3.5-flash-lite)"]
    LLM --> OUT["Trả lời có trích dẫn [n]<br/>+ extract_used_citations()"]
```

Các module đã tạo:
- `src/tripbot/retrieval.py`: lớp `Retriever` lazy-load và giữ một `QdrantClient` duy nhất (tránh khoá thư mục Local Mode), hỗ trợ `naive`, `sparse`, `hybrid`, `rerank`.
- `src/tripbot/generate.py`: `build_context()`, `SYSTEM_PROMPT`, `extract_used_citations()`, `generate_answer()` (hỗ trợ streaming và retry/fallback Gemini).
- `src/tripbot/rag.py`: hàm `answer()` điều phối trọn pipeline, tự bỏ qua bước gọi LLM nếu không truy xuất được chunk nào.
- `src/tripbot/probes.py`: 12 câu hỏi thăm dò đại diện cho `tripbot rag compare`.

---

## 2. Naive vs Hybrid (RRF) vs Rerank

### 2.1 Naive RAG (chỉ Dense Vector)
- Dùng `BAAI/bge-m3` nhúng câu hỏi thành 1 vector 1024 chiều rồi tìm `top-k` gần nhất theo Cosine trong Qdrant.
- **Ưu:** nhanh nhất (~63 ms khi warm), hiểu tốt câu hỏi diễn đạt đồng nghĩa.
- **Nhược:** dễ bỏ sót tên riêng hiếm, số nhà hoặc bị kéo về các đoạn "mục lục/list chung chung" có embedding trung bình gần nhiều từ khoá.

### 2.2 Hybrid Search với RRF (*Reciprocal Rank Fusion*)
- Truy vấn song song 2 nhánh trong Qdrant (`prefetch`): **Dense** (ngữ nghĩa) + **Sparse BM25** (từ khoá chính xác), mỗi nhánh lấy `max(k*4, 20)` ứng viên.
- Vì điểm Cosine (`0..1`) và điểm BM25 (không bị chặn trên) **khác thang đo**, không thể cộng thẳng mà dùng **RRF** chỉ dựa vào *thứ hạng* ($\text{rank}_i$):

$$\text{RRF}(d) = \sum_{i \in \{\text{dense}, \text{sparse}\}} \frac{1}{k + \text{rank}_i(d)}, \quad k = 60$$

- Tài liệu đứng top ở *cả hai* nhánh sẽ được cộng điểm mạnh nhất. Hằng số $k=60$ giúp làm mượt ảnh hưởng của việc một nhánh xếp quá lệch ở hạng 1.
- *Lưu ý:* nếu câu truy vấn không có từ nào nằm trong `bm25_vocab.json`, `Retriever` tự động fallback về chỉ dùng dense.

### 2.3 Rerank (Two-stage Retrieval: Bi-encoder → Cross-encoder)
| Tiêu chí | Bi-encoder (`BGE-M3`) | Cross-encoder (`bge-reranker-v2-m3`) |
|---|---|---|
| Cách đọc | Mã hoá `query` và `doc` **riêng biệt** thành 2 vector rồi so tích vô hướng | Ghép cặp `[query, doc]` đi **chung** qua mọi tầng self-attention |
| Tốc độ | Rất nhanh (vector doc đã tính sẵn) | Chậm hơn nhiều (phải chạy neural net cho từng cặp) |
| Độ chính xác | Tốt cho lọc thô (high recall) | Rất cao (mọi token của query "nhìn" trực tiếp từng token của doc) |

- **Vì sao lấy 40 ứng viên rồi rerank xuống 5?** Không thể chạy Cross-encoder trên cả 11.205 chunk (sẽ mất vài phút mỗi câu hỏi). Lọc 40 ứng viên bằng Hybrid RRF giữ recall cao, sau đó `bge-reranker-v2-m3` (`fp16` trên **RTX 3050 4GB**) chấm lại đúng 40 cặp `(query, contextual_text)` chỉ mất **~0,7–0,9 giây** khi warm!
- **Chiến lược ghép context:** tối đa **2 chunk mỗi `doc_id`** (tránh 1 bài dài chiếm hết top-5), ngân sách **3.000 tokens**, gắn tiêu đề/URL/ngày đăng và cảnh báo khi `info_freshness_risk == "high"`; nội dung đưa cho Gemini là `text` sạch (không phải `contextual_text`).

---

## 3. Thiết kế prompt chống ảo giác (hallucination)

`SYSTEM_PROMPT` trong `src/tripbot/generate.py` đặt 5 ràng buộc cứng:
1. **Chỉ dùng nguồn được cung cấp** — không lấy kiến thức bên ngoài, không tự bịa chi tiết.
2. **Bắt buộc trích dẫn `[n]`** ngay sau mọi thông tin cụ thể; hàm `extract_used_citations()` lọc chỉ hiển thị những nguồn thực sự xuất hiện trong câu trả lời.
3. **Từ chối khi thiếu dữ liệu / ngoài phạm vi** (ví dụ hỏi về Phú Quốc).
4. **Cảnh báo thông tin biến động:** giá vé, giá phòng, giờ mở cửa luôn kèm nhắc nhở có thể đã thay đổi.
5. **Trả lời theo ngôn ngữ câu hỏi**, trình bày gạch đầu dòng ngắn gọn.

---

## 4. Kết quả thực tế từ `reports/rag_compare.md`

### 4.1 Bảng độ trễ trung bình (12 câu hỏi thăm dò, `k=5`)

| Mode | embed_ms | search_ms | rerank_ms | tổng truy xuất (ms) | Ghi chú |
|---|---:|---:|---:|---:|---|
| `naive` | 1,357.4 | 466.5 | 0.0 | 1,823.9 | Bị tính cả **cold start** câu 1 (embed `16,086ms`, search `5,083ms`) |
| `hybrid` | 18.8 | 87.0 | 0.0 | 105.8 | Warm: cực nhanh, gấp đôi thời gian search so với naive |
| `rerank` | 17.7 | 89.1 | 1,388.2 | 1,495.0 | Warm: `rerank_ms` thực tế ~**640–950ms** (câu 1 tải model `7,926ms`) |

Thời gian sinh câu trả lời `gemini-3.1-flash-lite` dao động **1,106–1,861 ms** (một câu hoàn chỉnh ở chế độ `rerank` warm mất ~**2,5–3,0 giây**).

### 4.2 Các ví dụ cụ thể cho thấy chế độ nào thắng/thua

1. **Loại bỏ nhiễu "mục lục" (`[gia_dinh]` — *"lịch trình 2 ngày Đà Lạt cho gia đình có trẻ nhỏ"*):**
   - `naive` và `hybrid` đều xếp chunk rác `Tour Đà Lạt 3 Ngày 2 Đêm > Mục lục3 mục` ở **#1** (chứa đủ từ khoá "Đà Lạt", "lịch trình", "2 ngày").
   - `rerank` loại hẳn chunk mục lục khỏi top-5, kéo **Làng Cù Lần** (`0.9786`), **Vườn thú Zoodoo** (`0.9380`) và **Chính sách trẻ em** (`0.8862`) lên đầu.
2. **Truy vấn tiếng Anh (`[tieng_anh]` — *"best waterfall with alpine coaster in Dalat"*):**
   - `naive` xếp 3 danh sách thác chung chung ở top-3, đẩy `2. Take Alpine coasters` xuống #4 và `Highlights of Datanla Falls` xuống #5.
   - `hybrid` kéo `Highlights of Datanla Falls` lên #2.
   - `rerank` đưa đúng `2. Take Alpine coasters` lên **#1 (`0.9803`)** và `Travel Guide to Datanla Falls` vào #3.
3. **Câu hỏi giá/giờ (`[gia_gio]` — *"giá vé thác Datanla"*):**
   - `hybrid` đặt bài lịch trình tour 1 ngày ở #1 và đẩy mục chuyên về giá vé xuống #2.
   - `rerank` đưa đúng `Thông tin chi tiết nhất về thác Datanla Đà Lạt năm 2024 > Giá vé tham quan thác Datanla` lên **#1 (`0.9992`)**, đồng thời giữ cả nguồn 2016 để Gemini nêu rõ sự chênh lệch giá cũ/mới.
4. **Phát hiện câu hỏi ngoài phạm vi (`[ngoai_pham_vi]` — *"Phú Quốc nên ăn gì"*):**
   - Điểm cosine `naive` vẫn ở mức `0.49–0.51` (rất khó đặt ngưỡng vì vẫn gần câu hỏi "ăn gì").
   - Điểm cross-encoder của `rerank` **tụt hẳn xuống `0.055–0.096`** (trong khi mọi câu trong phạm vi đều `0.80–0.999`!) — cho thấy rerank score là tín hiệu cực tốt để làm **confidence gate** từ chối sớm mà không tốn token gọi LLM ở GĐ6.
   - Gemini từ chối chuẩn xác: *"các nguồn tài liệu được cung cấp chỉ tập trung vào thông tin du lịch tại Đà Lạt... tôi không đủ thông tin để trả lời câu hỏi này."*

> Lưu ý: trong thực tế, câu hỏi `[ngu_nghia]` (`quán cà phê view rừng thông yên tĩnh`) cũng cho thấy `rerank` đưa bài có tiêu đề *"Vé máy bay Vietjet đi Đà Lạt..."* lên #1 vì bài đó có một heading con đúng là *"Danh sách các quán cà phê view triệu đô"*. Đây là minh hoạ rõ cho lợi ích của **structure-aware chunking + contextual header** từ GĐ3: reranker chấm đúng nội dung mục con chứ không bị đánh lừa bởi tiêu đề bài SEO.

---

## 5. Các hướng khác trên thị trường & đánh đổi

- **Query Rewriting / Multi-Query:** dùng LLM viết lại hoặc sinh 3–4 biến thể câu hỏi trước khi truy xuất (tốt cho câu mơ hồ, nhưng tăng độ trễ + tốn thêm 1 lượt LLM).
- **HyDE (*Hypothetical Document Embeddings*):** nhờ LLM viết một đoạn trả lời giả định rồi nhúng đoạn đó đi tìm (tốt khi câu hỏi quá ngắn/lệch văn phong so với tài liệu, nhưng dễ bịa làm lệch truy xuất nếu LLM sai kiến thức miền).
- **ColBERT / Late Interaction:** giữ vector cho *từng token* thay vì 1 vector cho cả chunk; độ chính xác gần Cross-encoder nhưng nhanh hơn lúc query — đổi lại tốn RAM/dung lượng ổ đĩa gấp nhiều lần.
- **API Reranker (Cohere Rerank, Jina Rerank):** không cần GPU local, nhanh ổn định, nhưng tốn phí theo lượt và phải gửi dữ liệu ra ngoài.
- **LLM-as-Reranker (listwise):** độ hiểu ngữ cảnh sâu nhất, nhưng rất chậm và đắt khi chạy online.
- **Parent-Document Retrieval / Small-to-Big:** embed chunk nhỏ để khớp chính xác, khi đưa cho LLM thì mở rộng ra cả section cha hoặc tài liệu gốc để giữ trọn ngữ cảnh.

---

## 6. Câu hỏi phỏng vấn AI Engineer (Giai đoạn 4)

1. **Vì sao không cộng trực tiếp điểm Cosine với điểm BM25 trong Hybrid Search?**
   *Gợi ý:* Hai thang đo không tương thích (Cosine trong `[-1, 1]`, BM25 không bị chặn trên). Có thể dùng Min-Max normalization hoặc đơn giản và ổn định hơn là **RRF** (chỉ dựa vào thứ hạng).
2. **Giải thích sự khác nhau giữa Bi-encoder và Cross-encoder. Khi nào dùng cái nào?**
   *Gợi ý:* Bi-encoder mã hoá độc lập → pre-compute vector được, phục vụ tìm nhanh trên hàng triệu chunk (recall stage). Cross-encoder tương tác chéo query–doc → chính xác hơn hẳn nhưng chậm, dùng ở bước rerank trên top 20–100 ứng viên (precision stage).
3. **Nên chọn `rerank_candidates` (ví dụ 40) và `top_k` (ví dụ 5) thế nào?**
   *Gợi ý:* `candidates` quá nhỏ dễ mất tài liệu đúng do bi-encoder xếp thấp; quá lớn làm tăng độ trễ rerank tuyến tính. `top_k` quá lớn gây hiệu ứng *lost-in-the-middle* và tốn token LLM. Chốt bằng số liệu đánh giá (GĐ5: Recall@40, MRR, NDCG@5).
4. **Hiệu ứng *Lost in the Middle* là gì và khắc phục ra sao?**
   *Gợi ý:* LLM chú ý tốt nhất vào đầu và cuối context, dễ bỏ sót thông tin ở giữa. Cách giảm: giới hạn `top_k` nhỏ (nhờ reranker), đặt chunk điểm cao nhất ở vị trí đầu/cuối, loại bỏ trùng lặp `max_chunks_per_doc`.
5. **Điểm số của Cross-encoder có thể dùng để làm gì ngoài việc sắp xếp lại?**
   *Gợi ý:* Làm **ngưỡng tin cậy (abstention/routing threshold)** — như thực nghiệm cho thấy câu hỏi ngoài phạm vi đạt `0.05–0.09` trong khi câu trong phạm vi đạt `0.80–0.99`. Dưới ngưỡng có thể từ chối thẳng hoặc chuyển Agent sang web search.
6. **Vì sao vẫn cần streaming (SSE/token streaming) cho RAG?**
   *Gợi ý:* Giảm *TTFT* (*Time To First Token*) cảm nhận của người dùng: thay vì chờ trắng màn hình 2–5 giây, chữ đầu tiên hiện ra sau ~0,5 giây.
7. **Làm sao kiểm soát trích dẫn `[n]` không bị LLM "gắn bừa"?**
   *Gợi ý:* Prompt bắt buộc + lọc `extract_used_citations()` chỉ giữ ID hợp lệ; ở GĐ5 sẽ đo **Faithfulness** và **Citation Precision** (từng câu có thực sự được nguồn `[n]` hỗ trợ không).
8. **Nếu câu hỏi dài dạng *"so sánh giá phòng X và Y"*, Hybrid RAG hiện tại có yếu không?**
   *Gợi ý:* Có — câu hỏi cần 2 lần tìm riêng (sub-queries) hoặc truy vấn SQL trực tiếp vào bảng `places`. Đây là lý do GĐ6 cần **Query Decomposition / Agentic RAG**.
9. **Vì sao trong `build_context` ta dùng `text` sạch mà lúc embed/rerank lại dùng `contextual_text`?**
   *Gợi ý:* `contextual_text` giúp embedding/reranker phân biệt chủ ngữ và chủ đề ở mức chunk; còn khi ghép prompt cho LLM, metadata đã được trình bày riêng có cấu trúc (`Tiêu đề`, `Mục`, `Nguồn`, `Ngày đăng`) nên dùng `text` sạch tránh lặp token thừa.
10. **Có thể cache ở tầng RAG những gì để giảm chi phí & độ trễ?**
    *Gợi ý:* Query embedding cache, semantic cache (câu hỏi tương tự trả thẳng câu trả lời cũ), và prompt caching ở phía LLM API nếu có phần hướng dẫn/tài liệu nền dài lặp lại.
