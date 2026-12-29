# Báo cáo chất lượng dữ liệu - TripBot GĐ2

_Sinh tự động lúc 2026-12-24 13:30 UTC bằng `tripbot data report`._

## 1. Tổng quan

| documents | places | mentions | nguon_documents |
|---|---|---|---|
| 1519 | 3648 | 6807 | 6 |

## 2. Thu thập (crawl)

| source | urls | ok_200 | loi_khac |
|---|---|---|---|
| dalat_travel | 81 | 81 | 0 |
| dalattrip | 655 | 655 | 0 |
| mytour | 392 | 392 | 0 |
| pystravel | 112 | 112 | 0 |
| vietnambooking | 668 | 664 | 4 |
| vietnamdiscovery | 12 | 12 | 0 |

Trang bị chặn bởi robots.txt: 0; 403/401 (không né tránh): 0.

## 3. Làm sạch & khử trùng lặp

```json
{
 "clean": {
  "input": 1914,
  "kept": 1547,
  "drops": {
   "mytour_place_ngoai_da_lat": 34,
   "qua_ngan(<400)": 57,
   "place_page_qua_ngan_chi_giu_o_places": 179,
   "khong_lien_quan_da_lat": 97
  },
  "mytour_places_kept": 358
 },
 "dedup": {
  "input": 1547,
  "duplicates": 15,
  "kept": 1532,
  "dup_rate": 0.0097
 }
}
```

## 4. Documents

### Theo nguồn

| nguon | so_doc | do_dai_tb_ky_tu | pct_co_ngay_dang | pct_lien_ket_dia_diem |
|---|---|---|---|---|
| vietnambooking | 613 | 5,581 | 100 | 91.40 |
| dalattrip | 574 | 4,081 | 100 | 88.30 |
| mytour | 179 | 469 | 0 | 100 |
| pystravel | 94 | 6,078 | 100 | 96.80 |
| dalat_travel | 49 | 5,407 | 100 | 98 |
| vietnamdiscovery | 10 | 8,674 | 100 | 100 |

### Theo loại bài

| doc_type | so_doc |
|---|---|
| guide | 481 |
| place_page | 414 |
| tour | 198 |
| other | 139 |
| listicle | 121 |
| review | 98 |
| news | 51 |
| itinerary | 17 |

### Chủ đề (topics)

| topic | so_doc |
|---|---|
| tham_quan | 946 |
| kinh_nghiem | 729 |
| thien_nhien | 530 |
| luu_tru | 443 |
| tour | 314 |
| van_hoa_lich_su | 299 |
| am_thuc | 298 |
| di_chuyen | 226 |
| check_in | 212 |
| ca_phe | 113 |
| le_hoi | 60 |
| cam_trai | 47 |
| san_may | 43 |
| mua_sam | 31 |

### Đối tượng khách (audience)

| audience | so_doc |
|---|---|
| chung | 1221 |
| nhom_ban | 417 |
| gia_dinh | 310 |
| cap_doi | 303 |
| phuot | 129 |
| ngan_sach_thap | 84 |
| cao_cap | 25 |

### Nguy cơ thông tin lỗi thời

| risk | so_doc |
|---|---|
| high | 540 |
| low | 531 |
| medium | 269 |
| n/a | 179 |

### Phân phối độ dài

Ký tự: p5=371, p25=1,409, median=3,388, p75=5,819, p95=12,732; min=251, max=45,828. Tổng ≈ 6,770,529.0 ký tự ≈ 2,115,790 tokens (ước lượng ~3.2 ký tự/token cho tiếng Việt).

## 5. Places (POI)

| category | so_poi | co_trong_bai | conf_tb |
|---|---|---|---|
| attraction | 832 | 741 | 0.69 |
| lodging | 787 | 470 | 0.77 |
| restaurant | 656 | 289 | 0.79 |
| cafe | 464 | 199 | 0.81 |
| nature | 285 | 246 | 0.70 |
| other | 202 | 170 | 0.66 |
| religious | 170 | 111 | 0.79 |
| shopping | 138 | 76 | 0.72 |
| bar | 58 | 31 | 0.78 |
| entertainment | 56 | 51 | 0.68 |

### Độ phủ thuộc tính

| tong | pct_toa_do | pct_dia_chi | pct_gio_mo_cua | pct_gia | pct_sdt | pct_mo_ta |
|---|---|---|---|---|---|---|
| 3648 | 39 | 49.70 | 17.10 | 9.70 | 6.30 | 7.10 |

### Theo nguồn chính

| nguon_chinh | so_poi |
|---|---|
| llm_extracted | 1942 |
| osm | 1422 |
| mytour | 284 |

### Top 20 địa điểm được nhắc nhiều nhất

| name | category | so_bai_nhac |
|---|---|---|
| Hồ Xuân Hương | nature | 266 |
| Hồ Tuyền Lâm | attraction | 155 |
| Trúc Lâm | religious | 155 |
| Vườn hoa thành phố Đà Lạt | attraction | 155 |
| Thung Lũng Tình Yêu | attraction | 154 |
| Lang Biang | nature | 146 |
| Quảng Trường Lâm Viên | attraction | 146 |
| Thác Datanla | attraction | 125 |
| Linh Phuoc | other | 89 |
| Nhà thờ Domaine de Marie | religious | 76 |
| Dinh Bảo Đại | attraction | 75 |
| Nhà thờ con gà | religious | 64 |
| Đồi chè Cầu Đất | attraction | 58 |
| Thác Voi | nature | 49 |
| Thác Pongour | nature | 48 |
| Làng Hoa Van Thành | shopping | 46 |
| sân bay Liên Khương | attraction | 41 |
| Làng Cu Lần | attraction | 39 |
| Thung Lũng Vàng | attraction | 38 |
| Thác Cam Ly | nature | 38 |

## 6. Entity linking (mention → POI)

| match_method | so_mention | diem_tb |
|---|---|---|
| exact | 4341 | 100 |
| new | 1901 | 100 |
| fuzzy | 565 | 98.90 |

| lien_ket_vao | so_mention |
|---|---|
| llm_extracted (POI mới) | 3804 |
| OSM | 2935 |
| mytour | 68 |

## 7. Chất lượng trích xuất LLM

```json
{
 "docs_llm": 1353,
 "docs_missing": 0,
 "places_total": 7640,
 "places_grounded": 7098,
 "not_relevant": 13,
 "in_tokens": 2233695,
 "out_tokens": 1038199,
 "groundedness": 0.9291
}
```

- **Groundedness** (evidence_span có thật trong bài): **0.9291**. Địa điểm không có bằng chứng bị loại trước khi vào kho.

- **LLM-as-judge** trên 120 mention ngẫu nhiên (seed 42): precision ước lượng **0.842**.

  Ví dụ mention bị đánh sai:

  - `vườn hoa Đà Lạt`: Vườn hoa Đà Lạt là tên gọi chung cho công viên hoa, không phải tên riêng của một địa điểm cụ thể.

  - `Chùa Hang`: Chùa Hang trong trích dẫn thuộc huyện đảo Lý Sơn, không phải Đà Lạt/Lâm Đồng.

  - `Vườn hoa Đà Lạt`: Vườn hoa Đà Lạt là tên gọi chung.

  - `Nhà Yến Nha Trang`: Nhà Yến Nha Trang nằm ở Nha Trang, không phải Đà Lạt/Lâm Đồng.

  - `Làng hoa Đà Lạt`: Làng hoa Đà Lạt là tên gọi chung cho các khu vực trồng hoa.

  - `Chợ Nổi Cái Răng`: Chợ Nổi Cái Răng nằm ở Cần Thơ, không phải Đà Lạt/Lâm Đồng.

  - `Eo Gió`: Eo Gió trong ngữ cảnh này là danh từ chung chỉ địa hình trên đèo, không phải địa điểm cụ thể.

  - `Bảo Lộc`: Bảo Lộc là tên một thành phố, không phải địa điểm cụ thể trong ngữ cảnh này.

  - `Ba Tháng Hai`: Là tên đường, không phải địa điểm tham quan/kinh doanh cụ thể.

  - `Chùa Long Sơn`: Chùa Long Sơn nổi tiếng ở Nha Trang, không phải Đà Lạt.

## 8. Validation

```json
{
 "checks": {
  "docs_total": 1519,
  "places_total": 3648,
  "mentions_total": 6807,
  "doc_id_trung": 0,
  "place_id_trung": 0,
  "doc_markdown_rong": 0,
  "doc_url_khong_hop_le": 0,
  "doc_title_rong": 0,
  "doc_ngay_tuong_lai": 0,
  "doc_ngay_truoc_2000": 0,
  "place_toa_do_ngoai_lam_dong": 0,
  "place_gia_min_lon_hon_max": 0,
  "place_ten_rong": 0,
  "mention_doc_khong_ton_tai": 0,
  "mention_place_khong_ton_tai": 0,
  "mention_thieu_evidence": 0,
  "doc_place_id_mo_coi": 0,
  "doc_chua_enrich": 0,
  "gio_mo_cua_sai_dinh_dang": 0,
  "pydantic_contract_errors": 0
 },
 "failed": {},
 "passed": true
}
```
