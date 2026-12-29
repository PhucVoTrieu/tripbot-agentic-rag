"""HTML thô -> Document (Markdown + metadata) và Place có cấu trúc (mytour).

* Bài viết: trafilatura -> Markdown giữ heading/list/bảng (cần cho structure-aware chunking ở GĐ3).
* Trang địa điểm mytour: parser riêng (địa chỉ, giờ mở cửa, mô tả) vì trafilatura bị nhiễu bởi khung đặt phòng.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from urllib.parse import urlparse, urlunparse

import trafilatura
from loguru import logger
from selectolax.lexbor import LexborHTMLParser

from tripbot.config import settings
from tripbot.crawl import iter_manifest, read_raw, sha256_text, url_hash
from tripbot.schemas import Document, OpeningHours, Place, SourceRef
from tripbot.sources import SOURCES
from tripbot.textutil import guess_category, normalize_name, tidy

_TRACKING = re.compile(r"^(utm_|fbclid|gclid)")


def canonical_url(url: str) -> str:
    p = urlparse(url)
    q = "&".join(x for x in p.query.split("&") if x and not _TRACKING.match(x))
    path = p.path.rstrip("/") or "/"
    return urlunparse((p.scheme, p.netloc.lower(), path, "", q, ""))


def _dt(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        d = datetime.fromisoformat(s[:19])
        return d.replace(tzinfo=UTC)
    except ValueError:
        return None


def _hhmm(s: str | None) -> str | None:
    m = re.match(r"(\d{1,2}):(\d{2})", s or "")
    return f"{int(m.group(1)):02d}:{m.group(2)}" if m else None


# ---------------------------------------------------------------- mytour
_END_MARKERS = ("Các địa điểm khác gần", "Các khách sạn gần")


def parse_mytour(html: str, url: str, fetched_at: datetime) -> tuple[Document | None, Place | None]:
    tree = LexborHTMLParser(html)
    h1 = tree.css_first("h1")
    if not h1:
        return None, None
    name = tidy(h1.text(strip=True))
    body = tree.body.text(separator="\n", strip=True) if tree.body else ""
    start = body.find("Thông tin")
    if start < 0:
        return None, None
    seg = body[start:]
    for m in _END_MARKERS:
        i = seg.find(m)
        if i > 0:
            seg = seg[:i]
    lines = [ln.strip() for ln in seg.split("\n") if ln.strip()]

    def after(label: str) -> str | None:
        for i, ln in enumerate(lines):
            if ln.startswith(label):
                rest = ln[len(label):].strip()
                if rest:
                    return rest
                return lines[i + 1] if i + 1 < len(lines) else None
        return None

    address = after("🗺️ Địa chỉ:") or after("Địa chỉ:")
    open_t = _hhmm(after("🕒 Giờ mở cửa:"))
    close_t = _hhmm(after("🕘 Giờ đóng cửa:"))
    # mô tả = các dòng sau "Giờ đóng cửa" + giá trị của nó
    desc_lines: list[str] = []
    seen_close = False
    skip_next = False
    for ln in lines:
        if skip_next:
            skip_next = False
            continue
        if ln.startswith("🕘 Giờ đóng cửa"):
            seen_close = True
            skip_next = ln.endswith(":")
            continue
        if seen_close and not ln.startswith(("Xem bản đồ", "xem ngay")):
            desc_lines.append(ln)
    description = tidy("\n".join(desc_lines)) or None

    md_parts = [f"# {name}", ""]
    if address:
        md_parts.append(f"- Địa chỉ: {tidy(address)}")
    if open_t and close_t:
        md_parts.append(f"- Giờ mở cửa: {open_t} - {close_t}")
    if description:
        md_parts += ["", description]
    markdown = "\n".join(md_parts)

    cu = canonical_url(url)
    doc = Document(
        doc_id=url_hash(cu), source="mytour", url=cu, title=name, markdown=markdown,
        text_len=len(markdown), lang="vi", kind="place_page", crawled_at=fetched_at,
        content_hash=sha256_text(markdown),
    )
    place = Place(
        place_id="mytour:" + url_hash(cu), name=name, name_normalized=normalize_name(name),
        category=guess_category(name), address=tidy(address) if address else None,
        description=description,
        opening_hours=OpeningHours(raw=f"{open_t}-{close_t}", open_time=open_t, close_time=close_t)
        if open_t and close_t else None,
        sources=[SourceRef(source="mytour", ref=cu, fetched_at=fetched_at)], confidence=0.8,
    )
    return doc, place


# ---------------------------------------------------------------- generic articles
def parse_article(html: str, url: str, source: str, fetched_at: datetime) -> Document | None:
    spec = SOURCES[source]
    md = trafilatura.extract(
        html, url=url, output_format="markdown", include_tables=True, include_links=False,
        include_images=False, favor_recall=True, deduplicate=True,
    )
    if not md:
        return None
    meta = trafilatura.extract_metadata(html, default_url=url)
    title = (meta.title if meta and meta.title else "") or ""
    if not title:
        m = re.search(r"^#\s+(.+)$", md, re.M)
        title = m.group(1) if m else url.rsplit("/", 1)[-1]
    md = tidy(md)
    cu = canonical_url(url)
    return Document(
        doc_id=url_hash(cu), source=source, url=cu, title=tidy(title), markdown=md, text_len=len(md),
        lang=spec.lang, kind=spec.kind, author=(meta.author if meta else None),
        published_at=_dt(meta.date if meta else None), crawled_at=fetched_at,
        content_hash=sha256_text(md),
    )


def parse_all() -> None:
    settings.ensure_dirs()
    docs_out = settings.interim_dir / "documents_parsed.jsonl"
    places_out = settings.interim_dir / "mytour_places.jsonl"
    n_doc = n_fail = n_place = 0
    with docs_out.open("w", encoding="utf8") as fd, places_out.open("w", encoding="utf8") as fp:
        for rec in iter_manifest():
            src = rec["source"]
            if src not in SOURCES:
                continue
            fetched = datetime.fromisoformat(rec["fetched_at"])
            try:
                html = read_raw(rec)
                if src == "mytour":
                    doc, place = parse_mytour(html, rec["url"], fetched)
                    if place:
                        fp.write(place.model_dump_json() + "\n")
                        n_place += 1
                else:
                    doc, place = parse_article(html, rec["url"], src, fetched), None
            except Exception as e:  # noqa: BLE001
                logger.warning("parse lỗi {}: {}", rec["url"], e)
                doc = None
            if doc is None:
                n_fail += 1
                continue
            fd.write(doc.model_dump_json() + "\n")
            n_doc += 1
    logger.info("parse xong: {} documents, {} places mytour, {} thất bại", n_doc, n_place, n_fail)
    (settings.interim_dir / "parse_stats.json").write_text(
        json.dumps({"documents": n_doc, "mytour_places": n_place, "failed": n_fail}), encoding="utf8"
    )
