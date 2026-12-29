# Giai đoạn 5: Đánh giá RAG (Golden Dataset, Retrieval Metrics, Judge & Ablation)

> Mục tiêu: ngừng "đoán bằng mắt" khi chỉnh RAG. Mọi quyết định kỹ thuật (Dense vs Hybrid vs Rerank, Small-to-Big, Query Rewriting) đều phải được **đo bằng số liệu lặp lại được** ở cả tầng **Retrieval** lẫn tầng **Generation**, kèm **Error Analysis** trên các ca lỗi thật.

---

## 1. Pipeline đánh giá tổng thể

```mermaid
flowchart LR
    CP["chunks.parquet<br/>(11,205 chunks)"] -->|Stratified sampling<br/>seed=42 + Gemini QA| GD["Golden Dataset<br/>golden_dalat_v1.jsonl<br/>(35 in-domain + 5 OOS)"]
    GD --> RUN["eval_run.py<br/>5 configs retrieval × 40 câu"]
    RUN --> RM["Retrieval Metrics<br/>(Hit@5, Recall@5, MRR@5, NDCG@5<br/>+ Doc-level + Latency p50/p95)"]
    RUN -->|3 configs: naive, rerank,<br/>rerank_window| GEN["Gemini Generate<br/>(cache eval_answers_v1.jsonl)"]
    GEN --> JD["RAGAS-style Judge<br/>(Gemini Structured Output<br/>+ cache eval_judge_v1.jsonl)"]
    RM --> RPT["reports/eval_report.md<br/>+ eval_results.json<br/>+ Error Analysis"]
    JD --> RPT
```

Hai kỹ thuật mở rộng RAG được bổ sung dạng cờ tuỳ chọn (không cần re-embed lại 11.205 chunk):
- **Small-to-Big (`--expand-window`):** lớp `ChunkWindowExpander` trong `src/tripbot/retrieval.py` mở rộng mỗi chunk top-k sang `chunk_index ± 1` **cùng `doc_id` và cùng `heading_path`**, khử trùng nếu 2 chunk liền kề cùng lọt top-k.
- **Query Rewriting (`--rewrite`):** hàm `rewrite_query()` trong `src/tripbot/generate.py` viết lại câu truy vấn bằng Gemini (`temperature=0.0`, có cache `data/cache/rewrite_v1.jsonl`).

---

## 2. Công thức Retrieval Metrics & Generation Metrics

### 2.1 Retrieval Metrics (`src/tripbot/eval_metrics.py`, 100% deterministic)
Với mỗi câu hỏi có tập chunk chuẩn $G$ và danh sách top-$k$ hệ thống trả về $R_k = [r_1, \dots, r_k]$:

- **Hit@k:** có ít nhất 1 kết quả đúng nằm trong top-$k$ hay không ($0$ hoặc $1$).
- **Recall@k:** tỉ lệ kết quả đúng tìm được trong top-$k$:
  $$\text{Recall}@k = \frac{|R_k \cap G|}{|G|}$$
- **MRR@k (*Mean Reciprocal Rank*):** phạt nặng nếu kết quả đúng đầu tiên nằm sâu dưới hạng 1:
  $$\text{MRR}@k = \frac{1}{\text{rank}_1}, \quad \text{hoặc } 0 \text{ nếu không trúng}$$
- **NDCG@k (*Normalized Discounted Cumulative Gain*, binary relevance):** đo chất lượng **toàn bộ thứ tự xếp hạng** trong top-$k$:
  $$\text{DCG}@k = \sum_{i=1}^{k} \frac{\text{rel}_i}{\log_2(i + 1)}, \qquad \text{NDCG}@k = \frac{\text{DCG}@k}{\text{IDCG}@k}$$

Ta đo cả **Chunk-level** (`chunk_id`) lẫn **Doc-level** (`doc_id` đã khử trùng giữ hạng đầu tiên) tại `k=5`.

### 2.2 Generation Metrics kiểu RAGAS (`src/tripbot/eval_judge.py`)
Thay vì cài thư viện nặng và gọi nhiều prompt rời rạc, dự án dùng **1 lượt gọi Gemini Structured Output (`JudgeVerdict`) cho mỗi mẫu**, và **tính tỉ số bằng code** (tránh để LLM tự nhẩm chia):
- **Faithfulness:** $\frac{\text{supported\_claims}}{\text{total\_claims}}$ — đo tỉ lệ mệnh đề trong câu trả lời được hỗ trợ *trực tiếp* bởi ngữ cảnh (chống hallucination).
- **Answer Relevancy (0..1):** câu trả lời có đi thẳng vào đúng trọng tâm câu hỏi không.
- **Answer Correctness (0..1):** mức độ khớp về ý chính/số liệu so với `reference_answer`.
- **Context Relevance:** $\frac{\text{relevant\_contexts}}{\text{total\_contexts}}$ — đo tỉ lệ đoạn ngữ cảnh thực sự hữu ích (đánh giá độ sạch của bước truy xuất).
- **Citation Rate (deterministic):** tỉ lệ câu in-domain có ít nhất 1 trích dẫn `[n]` hợp lệ.
- **Refusal Accuracy:** tỉ lệ câu ngoài phạm vi (`is_unanswerable=True`) được hệ thống từ chối đúng.

---

## 3. Xây dựng Golden Dataset (`data/eval/golden_dalat_v1.jsonl`)

- **35 câu in-domain** lấy mẫu phân tầng (`seed=42`) từ `chunks.parquet` (lọc `token_count >= 120`, bỏ chunk `Mục lục`), phủ đều 5 nguồn (`dalattrip`: 14, `pystravel`: 7, `dalat_travel`: 7, `vietnambooking`: 6, `mytour`: 1), tối đa 1 chunk mỗi `doc_id`, có **3 câu tiếng Anh** và **32 câu tiếng Việt**.
- **5 câu out-of-scope viết tay** (*Phú Quốc, Fansipan Sapa, Mỹ Khê Đà Nẵng, Cát Bà, Hội An*) để kiểm tra khả năng từ chối.
- **Phát hiện nhiễu dữ liệu thật khi đọc mẫu Golden Dataset:**
  - `dl_009` hỏi về *VinWonders Phú Quốc* và `dl_023` hỏi về *Đồi Cát Vàng Mũi Né* — cả hai lọt vào từ các bài **tour liên tỉnh** (*Đà Lạt – Phú Quốc*, *Đà Lạt – Mũi Né*). Đây là bài học thực tế cực quan trọng: **luôn kiểm tra mẫu thật của bộ eval**, không tin mù quáng vào điểm trung bình cao.

---

## 4. Kết quả Ablation thực tế (`reports/eval_report.md`)

### 4.1 Retrieval Ablation (35 câu in-domain, `k=5`)

| Config | Chunk Hit@5 | Recall@5 | MRR@5 | NDCG@5 | Doc Hit@5 | Doc MRR@5 | Lat p50 (ms) | Lat p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `naive` | 0.886 | 0.814 | 0.691 | 0.705 | 0.886 | 0.753 | 138.6 | 162.0 |
| `hybrid` | 0.857 | 0.800 | 0.744 | 0.741 | 0.886 | **0.815** | 150.2 | 194.5 |
| `rerank` | **0.886** | **0.843** | **0.790** | **0.786** | **0.886** | 0.805 | 1,039.7 | 1,270.3 |
| `rerank_window` | **0.886** | **0.843** | **0.790** | **0.786** | **0.886** | 0.805 | 1,053.8 | 1,858.1 |
| `rerank_rewrite` | 0.857 | 0.814 | 0.777 | 0.758 | 0.857 | 0.791 | 1,837.6 | **65,328.7** |

### 4.2 End-to-End Generation Ablation (RAGAS-style Judge)

| Config | Faithfulness | Answer Relevancy | Answer Correctness | Context Relevance | Citation Rate | Refusal Acc | Total p50 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `naive` | 0.969 | 0.994 | 0.960 | 0.471 | 0.971 | 1.000 | 1,343.1 |
| `rerank` | **0.986** | **1.000** | 0.967 | **0.517** | **1.000** | 1.000 | 2,395.2 |
| `rerank_window` | 0.971 | **1.000** | **0.994** | 0.508 | 0.971 | 1.000 | 2,783.6 |

### 4.3 Rút ra kết luận gì từ số liệu?

1. **Hybrid (`RRF`) cải thiện thứ hạng rất rẻ:** chỉ tốn thêm **+11.6 ms** p50 so với `naive`, nhưng kéo `MRR@5` từ `0.691 → 0.744` (**+7.7%**) và `Doc MRR@5` từ `0.753 → 0.815` (**+8.2%**).
2. **`rerank` thắng toàn diện về chất lượng:**
   - `MRR@5`: `0.691 → 0.790` (**+0.099**), `NDCG@5`: `0.705 → 0.786` (**+0.081**), `Context Relevance`: `0.471 → 0.517`, `Faithfulness`: `0.969 → 0.986`, `Citation Rate`: `1.000`.
   - Ví dụ thật: `dl_034` (*"Quán Cầu Đất Panorama Đà Lạt mở cửa vào khung giờ nào..."*) — `naive` **MISS (`0.00`)**, `rerank` đưa lên **#1 (`1.00`)**. Các câu `dl_010` (*Rosemary Bed & Coffee House*), `dl_014` (*đặt vé máy bay Festival Hoa*), `dl_002`/`dl_003` (tiếng Anh) đều nhảy từ rank 2–3 lên **#1**.
   - Đánh đổi: độ trễ p50 tăng thêm ~0.9s (tổng end-to-end ~2.4s).
3. **Query Rewriting KHÔNG nên bật mặc định cho câu hỏi đơn rõ nghĩa:**
   - Thực tế `rerank_rewrite` làm **giảm nhẹ** `MRR@5` (`0.790 → 0.777`) và `Hit@5` (`0.886 → 0.857`), đồng thời khiến `Lat p95` vọt lên **`65.3 giây`** do retry API Gemini khi gặp 429/504!
   - Chi tiết từng câu: giúp `dl_015` (*thuê xe 9 chỗ Liên Khương*, `0.33 → 1.00`), nhưng làm hỏng `dl_013` (*bánh tráng nướng buổi tối*, `1.00 → 0.20` vì tự thêm từ SEO *"ngon và nổi tiếng"*) và `dl_021` (*gần quán Ốc Cay*, `0.33 → 0.00`).
   - **Quyết định kiến trúc cho GĐ6:** chỉ bật **conditional rewrite** khi hội thoại có nhiều lượt (cần giải đại từ) hoặc câu hỏi quá ngắn/mơ hồ.
4. **Small-to-Big (`rerank_window`) lộ ra bài học quan trọng về `max_context_tokens`:**
   - Độ trễ mở rộng cửa sổ gần như miễn phí (+14ms ở tầng retrieval).
   - **Phát hiện thực tế trên `dl_021`** (*"Giá thuê phòng tại cơ sở lưu trú gần quán Ốc Cay..."*): ở `rerank`, chunk `[5]` có mặt nhưng chỉ nhắc *"6 phòng đôi"* thiếu giá (`corr=0.00`). Sang `rerank_window`, vì 4 chunk đầu phình to gấp 2–3 lần, **chunk `[5]` bị cắt khỏi ngân sách `max_tokens=3000`** → LLM từ chối thẳng (*"không có thông tin về quán Ốc Cay"*).
   - Chưa kể một lỗi tinh tế ở judge: trên câu `dl_021` đó judge vẫn chấm `answer_correctness=1.0` & `refused_correctly=True` (góp phần kéo trung bình correctness lên `0.994` ảo), trong khi hàm `compute_faithfulness` đặt `0.0` vì `is_unanswerable=False`!
   - **Cải tiến cần làm nếu dùng Small-to-Big:** tăng `rag_max_context_tokens` (ví dụ `4500–6000`) hoặc **chỉ mở rộng `±1` cho top 1–2 chunk** thay vì cả 5 chunk.

### 4.4 Error Analysis các ca retrieval miss ở `rerank`
4 câu miss ở `rerank` (`Hit@5 = 0.886`, 31/35 trúng):
- `dl_007` (*Nhà thờ Con Gà*), `dl_011` (*địa điểm ngắm hoa mai anh đào*), `dl_026` (*tiết kiệm chi phí lưu trú*): đều là **chủ đề phổ biến có hàng chục bài blog khác nhau** cùng trả lời đúng! `doc_hit=0` vì retriever trả về bài *khác* với `doc_id` gốc (chứng minh qua `dl_011` vẫn đạt `faith=1.00, corr=0.95`!). Đây gọi là **false-negative do single-gold labeling**.
- `dl_028` (*phí phạt hủy tour trước 10 ngày*): thông tin điều khoản tour nằm ở mục chính sách, dễ lẫn với nhiều trang tour tương tự.

---

## 5. Hệ sinh thái công cụ đánh giá trên thị trường

| Công cụ | Điểm mạnh | Đánh đổi |
|---|---|---|
| **RAGAS** | Chuẩn công nghiệp cho bộ metric RAG (`faithfulness`, `context_precision`, `answer_relevancy`), cộng đồng lớn | Phụ thuộc LangChain, gọi khá nhiều LLM calls mỗi mẫu (dễ chạm quota free-tier) |
| **DeepEval** | Tích hợp tốt với `pytest` (`assert_test`), dễ đưa vào CI/CD | Nặng dependency, tốn API calls tương tự RAGAS |
| **Promptfoo** | Khai báo eval bằng YAML cực gọn, so sánh nhiều prompt/model song song rất tốt | Tập trung vào prompt/regression test hơn là tùy biến Python retrieval |
| **TruLens / Arize Phoenix** | Kết hợp tracing (observability) + eval theo thời gian thực trên dashboard | Cần dựng thêm service/UI |
| **Tự viết Pydantic Judge (dự án này)** | Siêu nhẹ, **1 lượt gọi/mẫu**, cache hash từng dòng, công thức toán học minh bạch 100% | Không có sẵn giao diện dashboard (sẽ bù bằng Langfuse ở GĐ8) |

---

## 6. Câu hỏi phỏng vấn AI Engineer (Giai đoạn 5)

1. **Tại sao cần đánh giá tách riêng Retrieval và Generation thay vì chỉ chấm câu trả lời cuối?**
   *Gợi ý:* Để khoanh vùng lỗi (*fault localization*): nếu retrieval miss (Recall@5 thấp) thì sửa LLM/prompt vô ích; nếu retrieval trúng mà Faithfulness/Correctness thấp thì mới cần sửa prompt, context budget hoặc đổi model sinh.
2. **Phân biệt Recall@k, MRR@k và NDCG@k. Khi nào quan tâm MRR nhất?**
   *Gợi ý:* Recall đo "có tìm thấy không", MRR đo "kết quả đúng đầu tiên đứng thứ mấy", NDCG đo "toàn bộ danh sách xếp hạng có chuẩn không". MRR quan trọng nhất khi người dùng/LLM chỉ cần 1 kết quả chính xác đứng đầu (ví dụ hỏi địa chỉ hoặc giờ mở cửa).
3. **LLM-as-a-Judge có những thiên lệch (bias) nào và cách giảm?**
   *Gợi ý:* (1) *Self-preference bias* (ưu tiên văn phong chính model đó sinh ra → nên dùng model khác họ hoặc chấm rubrics cứng); (2) *Position bias* (thích phương án đứng trước khi so cặp → đảo thứ tự chạy 2 lần); (3) *Verbosity bias* (thích câu dài → yêu cầu đếm claim nguyên tử `supported/total`).
4. **Vì sao trong dự án này ta tách bước đếm `supported_claims` / `total_claims` rồi chia bằng code?**
   *Gợi ý:* LLM tính số học/ước lượng điểm `0.73` trực tiếp rất thiếu ổn định (*uncalibrated*). Bắt LLM làm tác vụ phân loại/đếm rời rạc và tự tính tỉ số bằng Python cho kết quả lặp lại tốt hơn.
5. **Hiện tượng *false negative* khi dùng Golden Dataset tự sinh là gì?**
   *Gợi ý:* Khi corpus có nhiều bài trùng chủ đề (như `dl_011` *hoa mai anh đào*), retriever trả đúng thông tin từ bài B nhưng bộ eval chỉ ghi nhãn bài A là gold → báo miss giả. Cách giảm: dùng *LLM relevance grading* hoặc *pooling* nhiều nguồn để gán nhãn đa-gold.
6. **Tại sao dữ liệu test cần cả câu `out-of-scope` (`is_unanswerable=True`)?**
   *Gợi ý:* Nếu chỉ test câu in-domain, hệ thống "đoán bừa" vẫn có thể đạt điểm cao. Câu out-of-scope đo **abstention / refusal accuracy** để chống hallucination ngoài phạm vi.
7. **Làm sao phát hiện RAG bị suy giảm chất lượng (regression) trong CI/CD?**
   *Gợi ý:* Chạy bộ eval cố định (với cache / seed cố định) mỗi khi đổi chunking, embedding, prompt hoặc model; đặt ngưỡng chặn PR (ví dụ `MRR@5 >= 0.75`, `Faithfulness >= 0.95`, `Refusal Acc == 1.0`).
8. **Offline Eval khác Online Eval thế nào?**
   *Gợi ý:* Offline eval chạy trên Golden Dataset trước khi deploy (có reference answer, lặp lại được). Online eval theo dõi traffic thật (thumbs up/down, citation click-through, tỉ lệ user hỏi lại, latency p95, và lấy mẫu ngẫu nhiên chấm faithfulness bằng LLM).
9. **Vì sao nên nhìn cả Latency p95 chứ không chỉ p50 (hay trung bình)?**
   *Gợi ý:* Giá trị trung bình bị kéo bởi vài outlier; p50 cho thấy trải nghiệm phổ biến, còn **p95/p99** phơi bày trải nghiệm tệ nhất (như `rerank_rewrite` có p50 `1.8s` nhưng p95 vọt lên **`65.3s`** do API retry!).
10. **Có nên bật Query Rewriting cho mọi câu hỏi không?**
    *Gợi ý:* Không — kết quả ablation thực tế cho thấy nó làm giảm nhẹ `MRR@5` (`0.790 → 0.777`) và tăng mạnh độ trễ đuôi trên câu hỏi đơn đã rõ nghĩa. Chỉ nên bật có điều kiện cho hội thoại nhiều lượt hoặc câu hỏi mơ hồ.
11. **Small-to-Big (chunk window expansion) có rủi ro gì nếu không chỉnh `max_context_tokens`?**
    *Gợi ý:* Các chunk đầu sau khi mở rộng phình to sẽ đẩy các chunk xếp hạng sau (#4–#5) ra khỏi ngân sách token (`dl_021` là minh chứng thực tế). Cần tăng budget hoặc chỉ mở rộng cửa sổ cho top-1/top-2 chunk.
12. **Vì sao cache là bắt buộc trong pipeline đánh giá?**
    *Gợi ý:* Đảm bảo tái lập được (reproducibility), tiết kiệm chi phí/quota khi chỉ sửa một thành phần (ví dụ giữ nguyên câu trả lời cũ, chỉ chấm lại bằng judge phiên bản mới).
