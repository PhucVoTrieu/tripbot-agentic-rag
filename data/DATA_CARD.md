# DATA CARD - TripBot Đà Lạt (Giai đoạn 2)

**Ngày thu thập:** 2026-12-24. **Phạm vi:** du lịch Đà Lạt (và vùng lân cận trong bbox Đà Lạt/Lạc Dương).

## Quy mô
- Documents: **1,519** từ **6** nguồn; Places: **3,648**; Mentions (liên kết bài ↔ địa điểm): **6,807**.
- Chi tiết: `reports/data_quality.md`.

## Nguồn
| Nguồn | Domain | Ghi chú |
|---|---|---|
| mytour | mytour.vn | POI pages Lâm Đồng; lọc Đà Lạt ở bước clean theo địa chỉ. |
| pystravel | pystravel.vn | Blog/cẩm nang tiếng Việt. Lọc slug có 'da-lat'. |
| dalat_travel | dalat.travel | Blog + tour Đà Lạt; một số bài ngoài Đà Lạt bị lọc ở bước clean. |
| dalattrip | www.dalattrip.com | Tour/điểm đến do công ty lữ hành địa phương viết; có cả bản tiếng Anh. |
| vietnambooking | www.vietnambooking.com | Blog du lịch + trang khách sạn; chỉ lấy URL có 'da-lat'. |
| vietnamdiscovery | vietnamdiscovery.com | Cẩm nang tiếng Anh về điểm tham quan Đà Lạt. |
| osm | overpass-api.de | POI có toạ độ từ OpenStreetMap, giấy phép **ODbL** - © OpenStreetMap contributors |

Quy tắc cào: tôn trọng robots.txt, ≤1 request/giây/domain, User-Agent định danh, không vượt anti-bot.
Đã thăm dò nhưng **không dùng**: TripAdvisor, Foody, Vinpearl, iVIVU (chặn bot/403 hoặc cấm trong robots), Google Maps (không cho phép cào), YouTube (ngoài phạm vi).

## Pháp lý & đạo đức
- Nội dung bài viết thuộc bản quyền của chủ site: bộ dữ liệu dùng cho **mục đích học tập/nghiên cứu cá nhân**; không phân phối lại văn bản gốc. Mỗi bản ghi giữ `url` để trích dẫn.
- Dữ liệu OSM: ODbL - nếu công khai dữ liệu dẫn xuất phải giữ attribution và share-alike.
- PII: email/số điện thoại trong nội dung bài được che (`[EMAIL]`, `[SĐT]`); không thu thập review của cá nhân.

## Hạn chế & thiên lệch
- Blog du lịch thương mại thiên về địa điểm/tour có hợp tác quảng cáo; thiếu góc nhìn người dùng độc lập (không cào được TripAdvisor/Foody).
- Thông tin giá, giờ mở cửa có thể **lỗi thời** (xem `info_freshness_risk`).
- POI do LLM trích xuất (`llm:`) chưa có toạ độ và độ tin cậy thấp hơn OSM.
- Phân loại địa điểm mytour dùng luật theo từ khoá nên có thể sai ở tên mơ hồ.
- Tiếng Anh chỉ chiếm phần nhỏ.

## Xử lý
raw (HTML gzip, bất biến) → parse (trafilatura→Markdown) → clean (NFC, boilerplate, PII, ngôn ngữ, liên quan Đà Lạt) → dedup (exact + MinHash LSH 0.8) → enrich (Gemini structured output, kiểm tra groundedness) → resolve (rapidfuzz + provenance) → Parquet + DuckDB.
Model làm giàu: `gemini-3.5-flash-lite`, prompt `v1`.
