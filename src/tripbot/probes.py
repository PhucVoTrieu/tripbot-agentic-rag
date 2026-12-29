"""Bộ câu hỏi thăm dò nhanh cho `tripbot rag compare` (GĐ4). Không phải bộ đánh giá chính thức GĐ5."""

from __future__ import annotations

PROBE_QUERIES: list[tuple[str, str]] = [
    ("ten_rieng", "Kokoro Café ở đâu, giá bao nhiêu?"),
    ("ngu_nghia", "quán cà phê view rừng thông yên tĩnh"),
    ("tieng_anh", "best waterfall with alpine coaster in Dalat"),
    ("san_may", "săn mây Đà Lạt ở đâu đẹp, mấy giờ đi?"),
    ("gia_gio", "giá vé thác Datanla"),
    ("gia_dinh", "lịch trình 2 ngày Đà Lạt cho gia đình có trẻ nhỏ"),
    ("am_thuc", "đặc sản Đà Lạt nên ăn gì buổi tối"),
    ("luu_tru", "homestay gần trung tâm giá rẻ"),
    ("tam_linh", "Thiền viện Trúc Lâm đi thế nào"),
    ("mua_hoa", "tháng 11 Đà Lạt có hoa gì"),
    ("di_chuyen", "từ Sài Gòn đi Đà Lạt bằng gì"),
    ("ngoai_pham_vi", "Phú Quốc nên ăn gì"),
]
