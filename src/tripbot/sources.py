"""Danh sách nguồn (source adapters). Thêm nguồn mới = thêm một SourceSpec, không sửa core.

Kết quả thăm dò (2026-12-23) được ghi đầy đủ trong docs/02_chuan_bi_du_lieu.md.
"""

from __future__ import annotations

import re

from tripbot.crawl import SourceSpec

_DALAT = re.compile(r"da-?lat|lam-dong|langbiang|xuan-huong|datanla|tuyen-lam|prenn|bao-dai", re.I)


def _mytour_ok(u: str) -> bool:
    return "/kham-pha/lam-ong/" in u and u.endswith(".html")


SOURCES: dict[str, SourceSpec] = {
    # Trang địa điểm có cấu trúc (địa chỉ, giờ mở cửa, mô tả) - Lâm Đồng (slug 'lam-ong' là typo của nguồn).
    "mytour": SourceSpec(
        name="mytour",
        domain="mytour.vn",
        sitemaps=["https://mytour.vn/sitemap/mytour_poi"],
        url_ok=_mytour_ok,
        kind="place_page",
        notes="POI pages Lâm Đồng; lọc Đà Lạt ở bước clean theo địa chỉ.",
    ),
    "pystravel": SourceSpec(
        name="pystravel",
        domain="pystravel.vn",
        sitemaps=["https://pystravel.vn/posts/sitemap.xml"],
        url_ok=lambda u: bool(_DALAT.search(u.rsplit("/", 1)[-1])),
        notes="Blog/cẩm nang tiếng Việt. Lọc slug có 'da-lat'.",
    ),
    "dalat_travel": SourceSpec(
        name="dalat_travel",
        domain="dalat.travel",
        sitemaps=["https://dalat.travel/post-sitemap.xml"],
        url_ok=lambda u: u.count("/") >= 4,
        notes="Blog + tour Đà Lạt; một số bài ngoài Đà Lạt bị lọc ở bước clean.",
    ),
    "dalattrip": SourceSpec(
        name="dalattrip",
        domain="www.dalattrip.com",
        sitemaps=[
            "https://www.dalattrip.com/post-sitemap.xml",
            "https://www.dalattrip.com/dulich/post-sitemap.xml",
        ],
        url_ok=lambda u: u.count("/") >= 4,
        kind="tour",
        notes="Tour/điểm đến do công ty lữ hành địa phương viết; có cả bản tiếng Anh.",
    ),
    "vietnambooking": SourceSpec(
        name="vietnambooking",
        domain="www.vietnambooking.com",
        sitemaps=["https://www.vietnambooking.com/sitemap.xml"],
        url_ok=lambda u: bool(_DALAT.search(u.split("vietnambooking.com", 1)[-1])) and u.endswith(".html"),
        sitemap_ok=lambda u: "post-sitemap" in u or "post_hotel" in u,
        notes="Blog du lịch + trang khách sạn; chỉ lấy URL có 'da-lat'.",
    ),
    "vietnamdiscovery": SourceSpec(
        name="vietnamdiscovery",
        domain="vietnamdiscovery.com",
        sitemaps=["https://vietnamdiscovery.com/sitemap_index.xml"],
        url_ok=lambda u: bool(re.search(r"/(da-?lat)/", u)),
        sitemap_ok=lambda u: "post-sitemap" in u,
        lang="en",
        notes="Cẩm nang tiếng Anh về điểm tham quan Đà Lạt.",
    ),
}
