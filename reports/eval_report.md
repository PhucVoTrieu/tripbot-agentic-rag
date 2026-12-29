# Báo cáo đánh giá & Ablation RAG — TripBot GĐ5

_Sinh tự động lúc 2026-12-27T10:47 UTC bằng `tripbot eval run` (k=5, 35 câu in-domain, 5 câu out-of-scope)._

## 1. Bảng Retrieval Ablation (in-domain)

| Config | Chunk Hit@5 | Recall@5 | MRR@5 | NDCG@5 | Doc Hit@5 | Doc MRR@5 | Lat p50 (ms) | Lat p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `naive` | 0.886 | 0.814 | 0.691 | 0.705 | 0.886 | 0.753 | 138.6 | 162.0 |
| `hybrid` | 0.857 | 0.800 | 0.744 | 0.741 | 0.886 | 0.815 | 150.2 | 194.5 |
| `rerank` | 0.886 | 0.843 | 0.790 | 0.786 | 0.886 | 0.805 | 1039.7 | 1270.3 |
| `rerank_window` | 0.886 | 0.843 | 0.790 | 0.786 | 0.886 | 0.805 | 1053.8 | 1858.1 |
| `rerank_rewrite` | 0.857 | 0.814 | 0.777 | 0.758 | 0.857 | 0.791 | 1837.6 | 65328.7 |

## 2. Bảng End-to-End Generation Ablation (RAGAS-style Judge)

| Config | Faithfulness | Answer Relevancy | Answer Correctness | Context Relevance | Citation Rate | Refusal Acc | Total p50 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `naive` | 0.969 | 0.994 | 0.960 | 0.471 | 0.971 | 1.000 | 1343.1 |
| `rerank` | 0.986 | 1.000 | 0.967 | 0.517 | 1.000 | 1.000 | 2395.2 |
| `rerank_window` | 0.971 | 1.000 | 0.994 | 0.508 | 0.971 | 1.000 | 2783.6 |

## 3. Error Analysis — Retrieval Miss ở `rerank` (tối đa 5 câu)

- `dl_007` **Tại sao Nhà thờ Chánh Tòa Đà Lạt lại được người dân gọi là Nhà thờ Con Gà?** (doc_hit=0, retrieved_chunks=['17fd7a84d5e5c3a2c207e9a9', '3bddd82394487348b306b8d0', '71f57e6cffb76717ccf195e6'])
- `dl_011` **Những địa điểm nào ở Đà Lạt ngắm hoa mai anh đào đẹp nhất và thời điểm nào hoa thường nở?** (doc_hit=0, retrieved_chunks=['8c7f399e8fcdd1b5cc10c00f', '0e91692d79a0cb37b5f4b153', '49859ae25724d4eb180bbab9'])
- `dl_026` **Làm thế nào để tiết kiệm chi phí lưu trú khi đi du lịch Đà Lạt?** (doc_hit=0, retrieved_chunks=['d637164621259377251b697e', '1e533e99d7a78b2cafe9373c', 'f519642aa8313d44f137fb42'])
- `dl_028` **Nếu tôi hủy tour Đà Lạt trước ngày khởi hành 10 ngày thì mức phí phạt là bao nhiêu?** (doc_hit=0, retrieved_chunks=['f1b69db1d5c9337b0ef6f910', 'f6eb10609a3a81773402e5cf', 'a9a72a047cfeab191ad925f6'])

## 4. Error Analysis — Generation điểm thấp nhất ở `rerank` (tối đa 5 câu)

- `dl_021` **Giá thuê phòng tại cơ sở lưu trú gần quán Ốc Cay Đà Lạt là bao nhiêu và có những loại phòng nào?** — faith=0.50, corr=0.00, rel=1.00 | Lý do: _Hệ thống bỏ sót thông tin về giá phòng đã được cung cấp trong ngữ cảnh [3] liên quan đến cơ sở lưu trú tại quán Ốc Cay._
- `dl_023` **Khi tham quan Đồi Cát Vàng ở Mũi Né, du khách có thể trải nghiệm những hoạt động giải trí và ẩm thực nào?** — faith=1.00, corr=0.90, rel=1.00 | Lý do: _Câu trả lời đầy đủ, chính xác và trích dẫn nguồn hợp lý, tuy nhiên thiếu thông tin về hải sản tươi sống như trong câu trả lời tham chiếu._
- `dl_011` **Những địa điểm nào ở Đà Lạt ngắm hoa mai anh đào đẹp nhất và thời điểm nào hoa thường nở?** — faith=1.00, corr=0.95, rel=1.00 | Lý do: _Hệ thống trả lời cực kỳ chi tiết, chính xác dựa trên ngữ cảnh cung cấp và bám sát câu hỏi._
- `dl_001` **What makes the bun sua (jellyfish noodles) at Mrs. Tra's eatery in Dalat special?** — faith=1.00, corr=1.00, rel=1.00 | Lý do: _Hệ thống trả lời đầy đủ, chính xác và bám sát thông tin từ ngữ cảnh được cung cấp._
- `dl_002` **What time does the Da Lat Waterfall Tour end and when will I be dropped off at my hotel?** — faith=1.00, corr=1.00, rel=1.00 | Lý do: _Hệ thống trả lời chính xác dựa trên ngữ cảnh được cung cấp, trích dẫn đúng thời gian kết thúc và thời gian trả khách._
