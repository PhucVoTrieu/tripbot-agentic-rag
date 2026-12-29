# Giai đoạn 2: Thu thập, xử lý & thiết kế tầng dữ liệu (Đà Lạt)

> Mục tiêu: xây dựng tầng dữ liệu thật, sạch, có cấu trúc và truy vết được (provenance) cho hệ thống **Agentic RAG** — đồng thời hiểu sâu bản chất để trả lời phỏng vấn AI Engineer.
>
> Nguyên tắc cốt lõi: **"Garbage in, garbage out."** Một hệ RAG dùng model nhúng (embedding) hay LLM xịn đến đâu cũng thất bại nếu dữ liệu đầu vào bị nhiễu menu/quảng cáo, trùng lặp, mất cấu trúc heading hoặc thiếu metadata để lọc.

---

## 1. Bức tranh tổng thể

Hệ thống TripBot không chỉ lưu "một đống văn bản" cho vector search. Agent du lịch cần trả lời hai kiểu câu hỏi rất khác nhau:
1. **Câu hỏi ngữ nghĩa / kinh nghiệm** (*"Đi Đà Lạt mùa mưa nên chơi gì, cần lưu ý gì?"*) → cần **unstructured documents** (`documents`).
2. **Câu hỏi lọc / ràng buộc cứng** (*"Tìm quán cà phê gần Hồ Xuân Hương mở sau 22h"*) → cần **structured POI** (`places`) có toạ độ, giờ mở cửa, khoảng giá để agent truy vấn SQL.

Hai bảng được nối với nhau qua bảng trung gian `mentions` (entity linking): mỗi bài viết biết nó nhắc tới những `place_id` nào, kèm câu trích dẫn bằng chứng (`evidence_span`).

```mermaid
flowchart LR
    S["6 Nguồn Web<br/>(Sitemap + robots.txt)"] --> C["crawl.py<br/>HTML.gz + manifest"]
    O["OSM Overpass API<br/>(ODbL)"] --> OP["osm.py<br/>1,422 POI có toạ độ"]
    C --> P["parse.py<br/>Trafilatura -> Markdown"]
    P --> CL["clean.py<br/>NFC, boilerplate, PII, Đà Lạt"]
    CL --> DD["dedup.py<br/>Exact + MinHash LSH (0.8)"]
    DD --> EN["enrich.py<br/>Gemini Structured Output + Cache"]
    EN --> RS["resolve.py<br/>Entity Resolution (rapidfuzz)"]
    OP --> RS
    RS --> ST["Parquet + DuckDB<br/>(documents, places, mentions)"]
    ST --> VL["validate.py + report.py<br/>Pydantic + SQL checks + Data Card"]
```

---

## 2. So sánh với đồ án cũ (Lakehouse)

Đồ án KLTN cũ (`Xây dựng hệ thống hỏi đáp tư vấn du lịch dựa trên kiến trúc Lakehouse và Agentic RAG`) thiết kế theo tư duy **Data Engineering**: MinIO + tầng Bronze/Silver/Gold kiểu Lakehouse, kèm dịch vụ microservices nặng cho ingestion và transcription.

### Cái gì thừa với bài toán AI Engineer?
- **Spark / Delta Lake / Lakehouse engine:** ở quy mô vài nghìn bài viết và vài nghìn địa điểm (~10 MB dữ liệu văn bản), dựng hạ tầng phân tán (Spark, MinIO, orchestrator) chỉ tạo gánh nặng vận hành, tốn RAM/Docker mà không tăng chất lượng câu trả lời của AI.
- **Tách nhiều microservice cho batch pipeline:** làm phức tạp hóa debug khi cần tinh chỉnh prompt làm giàu hay luật làm sạch.

### Tinh thần nào được giữ lại?
- **Phân lớp bất biến (`raw` → `interim` → `processed`):** giữ HTML nén gốc trong `data/raw/` kèm `manifest.jsonl` giúp **tái lập (reproducible)** và parse lại không cần cào lại.
- **Data lineage & provenance:** mỗi `Place` giữ danh sách `sources` (nguồn nào đóng góp thuộc tính nào), mỗi `Document` giữ `url` và `content_hash`.

### Vì sao Parquet + DuckDB là đủ (và khi nào mới cần Lakehouse)?
- **Parquet** lưu dạng cột, nén tốt, giữ nguyên kiểu dữ liệu (list, timestamp).
- **DuckDB** chạy nhúng (in-process, không cần server), đọc thẳng Parquet với tốc độ phân tích cực nhanh và **đóng luôn vai trò backend SQL cho tool của Agent ở Giai đoạn 6**.
- **Khi nào mới cần Lakehouse/Spark?** Khi dữ liệu lên tới hàng chục triệu trang web hoặc hàng TB log/clickstream mỗi ngày, cần nhiều job ETL ghi đồng thời (ACID transactions) và phân tán trên cụm máy chủ.

---

## 3. Phân tích từng bước & lựa chọn trên thị trường

### 3.1 Thăm dò nguồn & Thu thập (`crawl.py`, `sources.py`)
- **Làm gì:** Đọc `robots.txt` và `sitemap.xml` từng site, chỉ chọn URL liên quan Đà Lạt; tải bất đồng bộ bằng `httpx` với giới hạn tốc độ theo domain (`<= 1 req/s + jitter`), retry khi gặp `429/5xx` (`tenacity`), lưu HTML nén `.html.gz` theo `sha256(url)` và ghi nhật ký `manifest.jsonl` để chạy lại không cào trùng (idempotent & resumable).
- **Kết quả thăm dò thực tế (2026-12-23):**
  - **6 nguồn dùng được:** `dalattrip` (655 URL), `vietnambooking` (668 URL thăm dò được trong đợt chạy), `mytour` (392 POI Lâm Đồng), `pystravel` (112 URL), `dalat_travel` (81 URL), `vietnamdiscovery` (12 URL tiếng Anh).
  - **Xương sống POI có toạ độ:** OpenStreetMap qua Overpass API (`1,422` POI quanh bbox Đà Lạt – Lạc Dương).
  - **Nguồn bị loại (không vượt anti-bot):** `vinpearl.com`, `foody.vn`, `ivivu.com` sitemap (trả `403 Forbidden`); `vnexpress.net`, `klook.com`, `bestprice.vn`, `vivutravel.com`, `tripadvisor.com.vn`, `vi.wikivoyage.org` (có `Disallow: /` trong `robots.txt`); `dalattourist.com`, `dulichdalat.vn`, `sodulich.lamdong.gov.vn` (lỗi kết nối/tên miền không phân giải).
- **Lựa chọn thay thế & đánh đổi:**
  - *Scrapy:* mạnh cho crawl quy mô triệu trang, nhưng nặng cấu trúc framework; `httpx` + `asyncio` gọn hơn nhiều cho vài nghìn URL.
  - *Crawl4AI / Playwright / Firecrawl / Jina Reader:* cần thiết khi trang render 100% bằng JavaScript (SPA) hoặc muốn dùng dịch vụ ngoài. Nhược điểm: Playwright tốn RAM/CPU gấp 10–20 lần; dịch vụ API tốn phí. Ở đây cả 6 nguồn đều trả HTML tĩnh đầy đủ nội dung nên `httpx` + `trafilatura` nhanh và nhẹ hơn hẳn.

### 3.2 Trích xuất nội dung (`parse.py`)
- **Làm gì:** Dùng `trafilatura` chuyển HTML → **Markdown giữ heading (`#`, `##`), danh sách và bảng**. Riêng trang địa điểm `mytour` viết parser riêng bằng `selectolax` (Lexbor) để tách sạch địa chỉ, giờ mở cửa, mô tả mà không bị nhiễu bởi khung đặt phòng.
- **Tại sao giữ Markdown?** Giai đoạn 3 sẽ dùng *structure-aware chunking* (cắt đoạn theo heading để không xé đôi một mục đánh giá quán ăn). Nếu trích xuất ra plain text mất heading, chất lượng chunking giảm rõ rệt.
- **Thay thế:** *Unstructured, Docling, LlamaParse* — rất mạnh cho PDF/DOCX/bảng phức tạp, nhưng thừa và chậm cho HTML web sạch.

### 3.3 Làm sạch & Chuẩn hoá (`clean.py`, `textutil.py`)
- **Unicode NFC (`unicodedata.normalize("NFC", text)`):**
  - *Bản chất:* Tiếng Việt có 2 cách biểu diễn cùng một chữ cái, ví dụ `"à"` có thể là 1 code point dựng sẵn (`U+00E0`) hoặc 2 code point tổ hợp (`a` + `U+0300`). Nhìn mắt thường giống hệt nhau, nhưng so sánh chuỗi `==` trả về `False`, regex mất dấu hoặc cắt sai token. Chuẩn hoá NFC ngay từ đầu tránh lỗi ngầm ở mọi tầng sau (dedup, entity resolution, BM25).
- **Loại boilerplate theo 2 tầng:**
  1. Regex chung cho CTA (*"Xem thêm"*, *"Đặt tour ngay"*, *"Hotline"*).
  2. **Data-driven boilerplate:** tự thống kê các dòng ngắn xuất hiện ở `>= 5%` số bài của cùng một nguồn (ví dụ `dalat_travel` tự phát hiện **239** dòng footer/menu lặp lại).
- **Che PII:** thay email (`[EMAIL]`), số điện thoại (`[SĐT]`), xoá URL trần trong thân bài.
- **Lọc ngôn ngữ & phạm vi:** dùng `lingua` giữ `vi`/`en`; lọc độ dài (`>= 400` ký tự cho bài viết, `>= 250` cho place page); lọc bài nhắc `< 3` lần từ khoá Đà Lạt/Lâm Đồng và không có trong tiêu đề (loại được 97 bài lạc đề, ví dụ tour Quy Nhơn/Phú Yên trên `dalat.travel`).

### 3.4 Khử trùng lặp (`dedup.py`)
- **Làm gì:**
  1. *Exact dedup:* theo `sha256` nội dung đã làm sạch.
  2. *Near-duplicate:* **MinHash + LSH** (`datasketch`, `num_perm=128`, shingle 5 từ, ngưỡng Jaccard `0.8`, kèm bước xác minh Jaccard thực để loại false positive của LSH).
- **Tại sao không dùng embedding dedup?** MinHash LSH chạy CPU vài giây cho hàng nghìn bài, không tốn VRAM/API. Semantic dedup bằng embedding hữu ích khi hai bài viết lại hoàn toàn bằng từ ngữ khác nhau (paraphrase), phù hợp để làm ở quy mô lớn khi đã có vector ở GĐ3.
- **Kết quả:** loại **15** bài trùng/gần trùng trong 1,547 bài (tỉ lệ `0.97%`), còn **1,532** bài.

### 3.5 Làm giàu bằng LLM (`enrich.py`)
- **Làm gì:** Gọi Gemini (`gemini-3.5-flash-lite`) với **`response_schema = DocEnrichment` (Pydantic structured output)** để trích xuất:
  - Cấp document: `summary` (tiếng Việt kể cả cho bài tiếng Anh), `doc_type`, `topics`, `audience`, `season_relevance`, `is_dalat_relevant`, `info_freshness_risk`.
  - Cấp entity: danh sách địa điểm được nhắc, kèm **`evidence_span` copy nguyên văn từ bài**.
- **Chống hallucination (Groundedness check):** hàm `grounded()` kiểm tra `evidence_span` có **thực sự tồn tại** trong văn bản bài viết sau chuẩn hoá không. Thực tế đã loại **542/7,640** mention không có bằng chứng hợp lệ (**groundedness = 92.91%**).
- **Tiết kiệm chi phí & tái chạy:** cache theo `(content_hash, prompt_version, model)` vào `data/cache/enrich_v1.jsonl`. Nhờ cache này, khi gặp giới hạn quota ngày (RPD) của free-tier Gemini API, chỉ cần chạy lại `tripbot data enrich` hôm sau để bù tiếp phần còn thiếu mà không tốn lại token cho các bài đã xong (`docs_missing = 0`).
- **Đánh giá độc lập bằng LLM-as-judge:** trên 120 mention ngẫu nhiên (seed 42), precision ước lượng đạt **84.2%** (`0.842`). Các lỗi còn lại chủ yếu là địa điểm ở tỉnh khác trong bài tour liên tỉnh (*Chùa Long Sơn Nha Trang, Chợ Nổi Cái Răng...*) hoặc tên đường/danh từ chung (*Ba Tháng Hai, vườn hoa Đà Lạt*).
- **Thay thế:** *NER truyền thống (spaCy, underthesea, PhoBERT NER)* — chạy nhanh trên CPU/GPU 4GB, nhưng không trích xuất được đồng thời quan hệ (giờ mở cửa, khoảng giá, phân loại du lịch, tóm tắt, mức độ lỗi thời) như LLM structured output.

### 3.6 Entity Resolution & Lưu trữ (`resolve.py`, `storage.py`)
- **Làm gì:** Hợp nhất 3 nguồn POI (`OSM` → `mytour` → `llm_extracted`) thành bảng `places` duy nhất:
  1. Chuẩn hoá tên (`normalize_name`: NFC → bỏ dấu → bỏ tiền tố *"quán/cà phê/khách sạn/thác..."* → bỏ hậu tố *"coffee/cafe/pagoda/zen monastery..."* → chuẩn hoá *"lang biang" → "langbiang"*).
  2. Khớp chính xác → nếu không có, khớp mờ bằng `rapidfuzz` (`fuzz.ratio >= 93`, kiểm tra tương thích `category` và siết chặt hơn với tên ngắn).
  3. Không ghi đè thuộc tính đã có từ nguồn tin cậy cao hơn (OSM), chỉ bổ sung phần thiếu và nối vào `sources` (provenance).
- **Kết quả:** từ 1,422 POI OSM + 358 POI mytour + mentions LLM → tổng **3,648 POI**, trong đó **2,384 POI** được nhắc trong ít nhất 1 bài viết (vượt xa mục tiêu 300).

---

## 4. Kết quả thực tế & Vòng lặp sửa lỗi chất lượng

### Số liệu cuối cùng (truy vấn trực tiếp từ `tripbot.duckdb`)
| Chỉ số | Mục tiêu | Kết quả đạt được | Ghi chú |
|---|---|---|---|
| Documents sạch | >= 1,000 | **1,519** | Từ **6** nguồn (100% đã enrich; bỏ 13 bài `is_dalat_relevant=false`) |
| Places (POI) | >= 1,500 | **3,648** | 1,422 OSM + 284 mytour + 1,942 mới từ LLM (sau gộp) |
| POI được nhắc trong bài | >= 300 | **2,384** | 6,807 mentions có bằng chứng nguyên văn |
| Groundedness (LLM) | Cao | **92.91%** | 7,098/7,640 có `evidence_span` khớp nguyên văn |
| LLM-as-judge precision | — | **84.2%** | Trên 120 mention ngẫu nhiên (seed 42) |
| Lỗi contract / validation | 0 | **0** | 14/14 kiểm tra nghiêm ngặt đều bằng 0 |

### Đã phát hiện gì khi đọc `reports/data_quality.md` — và sửa thế nào?
Sau lần chạy `report` đầu tiên, khi kiểm tra bảng **Top 20 địa điểm được nhắc nhiều nhất**, ta phát hiện 2 lỗi entity resolution rõ rệt:
1. **`LangBiang` (43) và `Lang Biang` (15)** bị tách thành 2 POI riêng chỉ vì khoảng trắng.
2. **Tên tiếng Anh chưa khớp với tiếng Việt:** `Truc Lam Zen Monastery` (14) tách khỏi `Trúc Lâm` (40); `Linh Phuoc pagoda` (12) tách khỏi `Linh Phuoc` (16), do các hậu tố `"zen monastery"`, `"pagoda"` chưa nằm trong danh sách loại bỏ của `normalize_name()`.

**Cách sửa:** Bổ sung danh sách hậu tố địa điểm tiếng Anh (`zen monastery`, `pagoda`, `church`, `waterfall`, `lake`, `park`...) và luật gom `"lang biang" -> "langbiang"` vào `src/tripbot/textutil.py`, thêm unit test tương ứng, rồi chạy lại `osm -> resolve -> validate -> report` (không tốn thêm API call nào).
**Kết quả sau sửa:**
- Số mention khớp được vào POI gốc **OSM** tăng từ **850 → 1,035** (+185 liên kết có toạ độ thực!).
- Số POI trùng lặp bị tách thừa giảm từ **2,811 → 2,736** (-75 POI rác).

---

## 5. Đạo đức & Pháp lý khi cào dữ liệu

- **Tôn trọng `robots.txt` và điều khoản:** Không giả mạo User-Agent trình duyệt, không xoay proxy, không giải/né CAPTCHA hay Cloudflare/403. Nguồn nào chặn thì ghi nhận và loại khỏi pipeline.
- **Rate-limit lịch sự:** Tối đa `<= 1 req/s/domain` có jitter, tránh gây quá tải server nguồn.
- **Bản quyền & ODbL:** Nội dung bài viết dùng cho mục đích học tập/nghiên cứu cá nhân, không phân phối lại văn bản gốc; mỗi chunk sau này luôn giữ `url` để trích dẫn nguồn. Dữ liệu bản đồ OpenStreetMap dùng theo giấy phép **ODbL** (bắt buộc ghi nhận `© OpenStreetMap contributors`).
- **Bảo vệ dữ liệu cá nhân (PII):** Che email/SĐT trong bài viết và không cào review cá nhân chứa danh tính người dùng.

---

## 6. Chuẩn bị gì cho Giai đoạn 3 (Embedding, Chunking, Qdrant)?

Tất cả trường đã thiết kế sẵn ở GĐ2 sẽ được khai thác trực tiếp ở GĐ3–GĐ6:
- `markdown` (giữ `#`, `##`, bảng): dùng cho **structure-aware chunking** (chia theo section + gắn tiêu đề cha vào đầu mỗi chunk để giữ ngữ cảnh).
- `doc_type`, `topics`, `audience`, `season_relevance`, `lang`: làm **payload filter** trong Qdrant (ví dụ lọc nhanh `topics CONTAINS 'ca_phe'` trước khi vector search).
- `place_ids`: cho phép agent kết hợp **Graph/Relational jump** — từ một địa điểm tìm được bằng SQL, lấy ngay tất cả chunk bài viết nhắc tới `place_id` đó.
- `info_freshness_risk` + `published_at`: cảnh báo người dùng hoặc hạ điểm khi thông tin giá/giờ đã cũ.
- `tripbot.duckdb` (`places` + `mentions`): làm backend trực tiếp cho **SQL Tool** của Agent ở GĐ6.

---

## 7. Câu hỏi phỏng vấn AI Engineer hay bị hỏi xoáy

1. **Làm sao xử lý dữ liệu dễ lỗi thời (giá vé, giờ mở cửa) trong RAG?**
   *Gợi ý:* Gắn `published_at` và `info_freshness_risk` ngay lúc ingest; khi truy xuất ưu tiên nguồn mới hơn (time-decay scoring), và ở tầng Agent nhắc người dùng kiểm tra lại hoặc fallback sang web search nếu risk=`high` và bài đã quá 1–2 năm.
2. **Tại sao phải chuẩn hoá Unicode NFC cho tiếng Việt?**
   *Gợi ý:* Trình bày sự khác biệt giữa NFC (dựng sẵn) và NFD (tổ hợp — rất hay gặp trên macOS hoặc copy từ PDF). Nếu không chuẩn hoá, BM25, regex, dedup và so khớp tên địa điểm sẽ bị hụt dù mắt thường nhìn giống nhau.
3. **MinHash + LSH hoạt động thế nào và chọn ngưỡng ra sao?**
   *Gợi ý:* Cắt văn bản thành tập các *k-shingles* (ở đây 5 từ). MinHash ước lượng độ tương đồng Jaccard bằng chữ ký kích thước cố định (`128` hàm băm), LSH chia chữ ký thành các band để tìm cặp ứng viên trong $O(N)$ thay vì $O(N^2)$. Ngưỡng `0.8` bắt tốt bài copy/xào lại nhưng không gộp nhầm hai bài cùng chủ đề viết độc lập; luôn có bước tính lại Jaccard thật để loại false positive.
4. **LLM trích xuất thông tin bị bịa (hallucination) thì phát hiện và giảm thế nào?**
   *Gợi ý:* Ép structured output (`response_schema`), đặt `temperature` thấp (`0.1`), và **bắt buộc trả `evidence_span` nguyên văn**. Sau đó kiểm tra bằng code (`grounded()`): nếu chuỗi bằng chứng không nằm trong văn bản gốc thì loại thẳng (trong dự án này đã chặn được 7.2% mention lỗi).
5. **Khi nào dùng Structured Retrieval (SQL) và khi nào dùng Unstructured Retrieval (RAG)?**
   *Gợi ý:* Câu hỏi có điều kiện lọc chính xác, đếm, so sánh số, khoảng cách địa lý (*"quán cà phê mở sau 22h trong bán kính 2km"*) → **SQL** (RAG rất yếu ở việc đếm và lọc điều kiện cứng). Câu hỏi về trải nghiệm, mô tả không gian, lịch trình gợi ý → **RAG**. Agentic RAG kết hợp cả hai qua `place_ids`.
6. **Nếu phải làm giàu 1 triệu document thay vì 1.500, bạn tối ưu chi phí LLM thế nào?**
   *Gợi ý:* (1) Dùng **Batch API** (rẻ hơn 50%); (2) Lọc rác + dedup triệt để *trước* khi gọi LLM; (3) Dùng model nhỏ/rẻ (`Flash-Lite`) hoặc distill sang model NER/classifier nhỏ tự host cho các trường dễ; (4) Cache theo `content_hash` để bài cập nhật nhỏ hoặc chạy lại không gọi lại toàn bộ.
7. **Làm sao cập nhật dữ liệu tăng dần (incremental) mà không phải cào/xử lý lại từ đầu?**
   *Gợi ý:* Lưu `manifest.jsonl` kèm `etag`/`last-modified` và `content_hash`. Khi crawl định kỳ, chỉ tải lại trang đổi `etag`/`last-modified` hoặc URL mới trong sitemap; chỉ `parse/enrich` những `content_hash` chưa có trong cache.
8. **Xử lý PII (thông tin cá nhân) trong pipeline dữ liệu RAG thế nào?**
   *Gợi ý:* Loại/che ngay ở bước `clean` trước khi đưa vào LLM hoặc Vector DB (tránh lọt số điện thoại cá nhân, email vào context của model hoặc bị trích xuất ngược ra câu trả lời).
9. **Làm sao đo chất lượng dữ liệu khi chưa có bộ ground-truth đầy đủ?**
   *Gợi ý:* Kết hợp 3 lớp: (1) **Data contract & invariants** (Pydantic + SQL check toạ độ, độ dài, khoá ngoại); (2) **Kiểm tra tự động tính có căn cứ** (`groundedness` của `evidence_span` + LLM-as-judge độc lập); (3) **Kiểm tay mẫu phân tầng** (`extraction_review.csv` ~30 bài).
10. **Tại sao chọn Parquet + DuckDB thay vì lưu CSV/JSONL hay PostgreSQL ngay từ đầu?**
    *Gợi ý:* JSONL/CSV đọc chậm khi lọc cột và không nén tốt; PostgreSQL cần chạy server riêng. Parquet + DuckDB không cần server, đọc cột cực nhanh, hỗ trợ kiểu `LIST` (cho `place_ids`, `topics`) tự nhiên, và dễ dàng đẩy lên Postgres/BigQuery sau này nếu cần.
11. **Entity resolution thất bại ở những trường hợp nào và xử lý ra sao?**
    *Gợi ý:* Tên ngắn dễ trùng (*"Linh Sơn"*, *"Hoa Hồng"*), tên đa ngôn ngữ (*"Truc Lam Zen Monastery"* vs *"Thiền viện Trúc Lâm"*), hoặc cùng tên nhưng khác loại hình (*"Cà phê X"* vs *"Khách sạn X"*). Cách xử lý: chuẩn hoá đa ngữ + kiểm tra tương thích `category` + nâng ngưỡng fuzzy với tên ngắn + giữ provenance để truy vết khi cần sửa.
12. **Vì sao không dùng `trafilatura` cho tất cả mọi trang mà phải viết parser riêng cho `mytour`?**
    *Gợi ý:* `trafilatura` tối ưu cho bài báo/blog (đoạn văn dài). Trang danh bạ địa điểm (`place_page`) có nhiều khối lặp ngắn (địa chỉ, giờ mở cửa, widget đặt phòng) dễ bị `trafilatura` cắt nhầm hoặc dính text của khung đặt phòng. Parser CSS/DOM riêng cho site cấu trúc rõ ràng cho độ chính xác gần như 100%.

---

## 8. Tự kiểm tra & Thực hành mở rộng

1. **Mở rộng nguồn dữ liệu:** Hãy thử viết thêm một `SourceSpec` mới trong `src/tripbot/sources.py` cho một blog du lịch hợp lệ khác (kiểm tra `robots.txt` trước), chạy `tripbot data crawl -s <tên_nguồn> --limit 10` và quan sát xem `parse` + `clean` xử lý thế nào.
2. **Đánh giá tay:** Mở `reports/extraction_review.csv`, kiểm tra ngẫu nhiên 15–30 dòng, điền cột `nguoi_review_dung_sai` để tự tính precision thực tế của Gemini trên dữ liệu Đà Lạt.
3. **Truy vấn thử DuckDB:** Chạy một đoạn Python ngắn kết nối `data/processed/tripbot.duckdb` để tìm *"Top 5 quán cà phê có giờ mở cửa và được nhắc nhiều nhất trong các bài viết"*.
4. **Hoàn thiện nốt phần chưa enrich:** Khi quota Gemini theo ngày reset, chạy `python -m uv run tripbot data enrich` rồi `resolve -> validate -> report` — quan sát xem 1,082 bài đã cache được bỏ qua ngay lập tức như thế nào.

---

## 9. Bổ sung hậu kiểm (Cải thiện nguồn OSM gốc)

Khi kiểm thử lập lịch trình thực tế, phát hiện **2 thiếu sót ngay ở tầng dữ liệu OSM (`src/tripbot/osm.py`)**:
1. **Thiếu tag cho mốc công cộng/giao thông:** truy vấn Overpass ban đầu bỏ sót `place="square"`, `railway="station"`, `amenity="bus_station"`, `aeroway="aerodrome"`, và `amenity="monastery"` khiến **Quảng trường Lâm Viên** dù được nhắc **146 lần** trong blog vẫn bị `lat/lon = NULL`.
2. **Phân loại nhầm `leisure="resort"` thành `entertainment`:** khiến các resort lớn (*Terracotta Hotel & Resort*, *Dalat Edensee Lake Resort & Spa*, *Ana Mandara Villas Dalat*) bị kéo nhầm vào nhóm điểm tham quan.

**Đã sửa tại gốc** (`fetch_osm(force=True)` → `resolve_all()` → `validate_all()`, không cần gọi lại LLM):
- OSM tăng `1,422 → 1,438` POI; tổng `places` tăng `3,648 → 3,659` (`Validation OK`, `0` lỗi).
- `Quảng trường Lâm Viên` (`osm:n4426128791`) đã có toạ độ thật **`11.9388409, 108.4450134`** và nối đủ **`146` lượt nhắc** từ blog.
- *Terracotta*, *Edensee*, *Ana Mandara* đã chuyển đúng về `category = 'lodging'`.
- Đã bổ sung *Bến Xe Liên Tỉnh* (`bus_station`), *Ga Đà Lạt* (`station`), *Ga Trại Mát* (`station`).
- **Bổ sung đợt 2 (đồng bộ tên dân gian / song ngữ & cáp treo):** thêm `aerialway="station"` vào `osm.py` (`Cáp Treo Đà Lạt` / Đồi Robin: `54` mentions), bổ sung `_SYNONYM_ALIASES` và ưu tiên vùng (`way/`/`relation/`) hơn điểm đơn (`node/`) trong `resolve.py`:
  - `Thiền Viện Trúc Lâm` (`osm:w1356287796`, `11.9041655, 108.4348512` — khu hồ Tuyền Lâm): **`154` mentions** (hết bị gán nhầm vào chùa nhỏ ở P.10).
  - `Nhà thờ Chánh tòa` (*Nhà thờ Con Gà*, `osm:w452519411`): **`74` mentions**.
  - `Dinh III Bảo Đại` (`osm:n5274759821`): **`99` mentions**.
  - `Clay Tunnels - Dalat Star` (*Đường Hầm Đất Sét*, `osm:w1237254137`): **`32` mentions**.
  - Tổng sau resolve: **`3,652` places**, `2,386` places được nhắc (`Validation OK`, `0` lỗi).
- **Hạn chế độ phủ dữ liệu ghi nhận qua QA thực tế:** trong `465` quán cà phê, `283` có toạ độ, `157` có giờ mở cửa, nhưng chỉ **`17` (`3.6%`)** có `price_min_vnd` (và `6` có đủ cả 3). Đã thêm phản hồi gợi ý dữ liệu để Agent tự nới bộ lọc giá khi 0 kết quả và báo minh bạch với người dùng.
