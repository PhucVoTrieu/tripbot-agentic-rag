# Giai đoạn 3: Chunking, Embedding & Qdrant Vector DB

> Mục tiêu: biến **1,519 tài liệu sạch** từ GĐ2 thành **11,205 vector có ngữ cảnh** lưu trong **Qdrant** (hỗ trợ cả **Dense** ngữ nghĩa + **Sparse BM25** từ khoá + **Payload Filter**), sẵn sàng cho Hybrid RAG & Reranking ở Giai đoạn 4.

---

## 1. Bức tranh tổng thể

```mermaid
flowchart LR
    D["documents.parquet<br/>(1,519 bài viết Đà Lạt)"] --> CH["chunking.py<br/>Structure-aware + Contextual Header"]
    CH --> CP["chunks.parquet<br/>(11,205 chunks, TB 262.1 tokens)"]
    CP --> DN["DenseEmbedder<br/>BAAI/bge-m3 (fp16, RTX 3050)<br/>1024-dim Cosine"]
    CP --> SP["BM25Vectorizer<br/>Sparse lexical (k1=1.5, b=0.75)"]
    DN --> QD["Qdrant (tripbot_dalat_v1)<br/>Named Vectors: dense + sparse<br/>+ 7 Payload Indexes"]
    SP --> QD
```

---

## 2. Chunking: Tại sao không cắt theo ký tự mù quáng?

### 2.1 Nhược điểm của `RecursiveCharacterTextSplitter` truyền thống
- Cắt giữa chừng một mục review hoặc bảng giá khiến một nửa thông tin mất ngữ cảnh (*"Giá vé 80k, mở cửa 7h–17h"* nhưng tên quán lại nằm ở chunk trước!).
- Đếm độ dài theo **ký tự** thay vì **token** dễ bị lệch với tiếng Việt (tiếng Việt tốn nhiều token hơn tiếng Anh trên cùng số ký tự).

### 2.2 Chiến lược đã triển khai (`src/tripbot/chunking.py`)
1. **Structure-aware Markdown Chunking:** tách theo heading (`#`, `##`, `###`...) và giữ nguyên `heading_path` (ví dụ `Kokoro Café > 1. Đường đi nước bước`). Chỉ khi một mục vượt quá `420` tokens (`cl100k_base`) mới chia tiếp theo ranh giới đoạn `\n\n` hoặc câu với `overlap = 50` tokens. Bảng Markdown không bị cắt ngang giữa dòng.
2. **Gộp chunk quá ngắn (`< 40` tokens):** các đoạn mở đầu/kết ngắn được gộp vào chunk liền kề trong cùng tài liệu để tránh vector bị loãng nghĩa.
3. **Contextual Header (không tốn thêm LLM call):**
   Gắn phần đầu ngữ cảnh vào `contextual_text` dùng để embed:
   ```text
   [Tiêu đề: Kokoro Café Đà Lạt | Mục: Trải nghiệm | Loại: review | Chủ đề: ca_phe, check_in | Nguồn: dalat_travel]
   Quán mở cửa từ 7h sáng, giá nước khoảng 40k/người...
   ```
   Trong khi payload vẫn giữ `text` gốc sạch để hiển thị/trích dẫn. Kỹ thuật này (lấy cảm hứng từ *Anthropic Contextual Retrieval*) giúp vector hiểu chunk đang nói về quán nào, chủ đề gì ngay cả khi đoạn văn dùng đại từ (*"Quán này"*, *"Ở đây"*).

**Kết quả thực tế:** `1,519` documents → **`11,205` chunks** (trung bình **262.1 tokens/chunk**).

---

## 3. Embedding: Dense vs Sparse & Phần cứng RTX 3050 4GB

### 3.1 Vì sao dùng `BAAI/bge-m3` ở chế độ `fp16`?
- **Đa ngôn ngữ mạnh (tiếng Việt + tiếng Anh):** corpus Đà Lạt có cả bài tiếng Việt và tiếng Anh (`vietnamdiscovery`, `dalattrip`); BGE-M3 xử lý tốt truy vấn chéo ngôn ngữ, context tối đa **8192 tokens**, vector **1024 chiều**.
- **Tối ưu 4GB VRAM:** bản 567M tham số ở `fp32` tốn ~2.3 GB chỉ riêng trọng số (dễ OOM khi batch lớn); chuyển sang **`fp16` (`torch.float16`)** chỉ tốn **~1.2 GB VRAM**, embed toàn bộ **11,205 chunks** trên RTX 3050 Laptop mất **4 phút 22 giây** (`batch_size=16`, ~42 chunks/giây).
- **Lựa chọn thay thế trên thị trường:**
  - *API Embedding (`text-embedding-3-small`, `gemini-embedding-001`):* không tốn VRAM máy nhưng phụ thuộc mạng/quota và tốn phí khi index lại nhiều lần.
  - *Model nhẹ hơn (`multilingual-e5-small` 384-dim, `bkai-foundation-models/vietnamese-bi-encoder`):* nhanh hơn nhưng `vietnamese-bi-encoder` yếu ở tiếng Anh và `max_length = 256` quá ngắn.

### 3.2 Vì sao lưu thêm Sparse BM25 ngay trong Qdrant?
- **Dense vector** giỏi đồng nghĩa (*"uống cà phê ngắm rừng thông"* ↔ *"cafe view đồi thông yên tĩnh"*), nhưng hay nhầm tên riêng ít gặp (*"Kokoro"*, *"Linh Phước"*, *"45 Đặng Thái Thân"*).
- **Sparse vector (BM25)** lưu trọng số TF-IDF/BM25 (`k1=1.5, b=0.75`, học từ chính 11,205 chunks vào `bm25_vocab.json`) bắt **chính xác từng từ khoá / tên riêng**.
- Qdrant hỗ trợ **Named Vectors** (`dense` + `sparse` trên cùng một point), nên chỉ cần **1 database duy nhất** cho cả Vector Search, Keyword Search và Metadata Filtering.

---

## 4. Qdrant Vector DB & Payload Indexing (`src/tripbot/qdrant_store.py`)

- **Hai chế độ chạy linh hoạt:**
  - Nếu Docker Qdrant (`docker compose up -d qdrant`) đang bật tại `http://localhost:6333`, kết nối qua HTTP/gRPC.
  - Nếu Docker chưa bật, tự động chuyển sang **Qdrant Local Mode** (`data/qdrant_local/`) trên ổ đĩa với cùng API — cực tiện để học và test trên laptop cá nhân.
- **Cấu trúc collection `tripbot_dalat_v1`:**
  - `dense`: `1024-dim`, `Distance.COSINE`, `HNSW (m=16, ef_construct=128)`.
  - `sparse`: `SparseVectorParams`.
  - **7 Payload Indexes (`KEYWORD`):** `source`, `doc_type`, `topics`, `audience`, `lang`, `place_ids`, `info_freshness_risk` — phục vụ **Pre-filtering** ở GĐ4 và truy vấn theo `place_id` của Agent ở GĐ6.
- **Lệnh CLI kiểm chứng:**
  - `python -m uv run tripbot index chunk`
  - `python -m uv run tripbot index build --recreate`
  - `python -m uv run tripbot index search "quán cà phê view rừng thông" --mode hybrid --topic ca_phe`

---

## 5. Câu hỏi phỏng vấn AI Engineer (Giai đoạn 3)

1. **Cosine Similarity, Dot Product và Euclidean (L2) khác nhau thế nào? Khi vector đã chuẩn hoá L2 (`normalize_embeddings=True`) thì sao?**
   *Gợi ý:* Khi vector có độ dài bằng 1 ($\|u\|=\|v\|=1$), Cosine Similarity $\frac{u\cdot v}{\|u\|\|v\|}$ bằng đúng Dot Product $u\cdot v$, và $L2^2 = 2(1 - \cos)$. Lúc đó dùng Dot Product nhanh hơn Cosine một chút vì không cần chia độ dài.
2. **HNSW hoạt động thế nào? Ý nghĩa của `m` và `ef_construct`?**
   *Gợi ý:* HNSW (*Hierarchical Navigable Small World*) xây đồ thị nhiều tầng kiểu skip-list: tầng trên thưa để nhảy bước dài, tầng dưới dày để tìm chính xác. `m` là số cạnh tối đa mỗi nút (tăng `m` → recall cao hơn nhưng tốn RAM hơn); `ef_construct` là kích thước danh sách ứng viên khi dựng index (tăng → index chuẩn hơn nhưng build chậm hơn).
3. **Làm sao giảm RAM khi Vector DB phình to lên hàng chục triệu vector?**
   *Gợi ý:* Dùng **Quantization** (Scalar Quantization `float32 → int8` giảm 4x RAM; Binary Quantization giảm 32x RAM rồi rescore top-k bằng vector gốc) hoặc đẩy vector/payload ít dùng ra đĩa (`on_disk=True` trong Qdrant).
4. **Pre-filtering vs Post-filtering trong Vector DB?**
   *Gợi ý:* *Post-filtering* tìm top-k vector trước rồi mới lọc metadata → dễ bị rỗng kết quả nếu điều kiện lọc hiếm (ví dụ tìm `topic='san_may'` trong top 10 chung). *Pre-filtering* (như Qdrant Filterable HNSW) lọc trong lúc duyệt đồ thị nên luôn trả đủ `k` kết quả thoả điều kiện.
5. **Tại sao cần `Contextual Header` khi chunking?**
   *Gợi ý:* Tránh mất chủ ngữ/đối tượng ở các chunk giữa bài (*"Vé vào cửa 50k..."* không biết của địa điểm nào). Gắn tiêu đề/mục/chủ đề vào đầu chuỗi embed giúp cả Dense lẫn BM25 bắt trúng ngữ cảnh mà không cần gọi LLM tốn tiền cho từng chunk.
