"""Làm sạch & chuẩn hoá: NFC, loại boilerplate (data-driven), che PII, lọc ngôn ngữ & độ liên quan Đà Lạt."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict

from loguru import logger

from tripbot.config import settings
from tripbot.schemas import Document, Place
from tripbot.textutil import nfc, tidy

_DALAT_RE = re.compile(r"đà\s*lạt|da\s*lat|dalat|lâm\s*đồng|lam\s*dong|langbiang|lang\s*biang", re.I)
_DALAT_ADDR_RE = re.compile(r"đà lạt|da lat|dalat|lạc dương", re.I)

# Mẫu boilerplate chung (CTA đặt tour, điều hướng, bài liên quan...). Phần còn lại học theo tần suất.
_BOILER_PATTERNS = [
    r"^(xem thêm|đọc thêm|bài viết liên quan|tin liên quan|có thể bạn quan tâm|đọc tiếp|xem tiếp)\b.*",
    r"^(hotline|liên hệ|đặt tour|đặt phòng|đăng ký|tư vấn|gọi ngay|inbox|zalo|fanpage|website)\b.*",
    r"^(chia sẻ|share|tags?|từ khóa|nguồn)\s*:.*",
    r"^(bình luận|để lại|trả lời|leave a reply|related posts?|read more|book now|contact us|call us).*",
    r"^©.*|^copyright.*|^all rights reserved.*",
    r"^(trang chủ|home)\s*[>»/].*",
    r"^\W*$",
]
_BOILER_RE = re.compile("|".join(f"(?:{p})" for p in _BOILER_PATTERNS), re.I)

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE = re.compile(r"(?<!\d)(?:\+?84|0)[\s.-]?\d{2,3}[\s.-]?\d{3}[\s.-]?\d{3,4}(?!\d)")
_URL = re.compile(r"https?://\S+")


def _learn_boilerplate(docs: list[Document]) -> dict[str, set[str]]:
    """Dòng ngắn xuất hiện ở >= 5% tài liệu cùng nguồn (tối thiểu 4) => footer/menu lặp lại."""
    by_src: dict[str, list[Document]] = defaultdict(list)
    for d in docs:
        by_src[d.source].append(d)
    learned: dict[str, set[str]] = {}
    for src, ds in by_src.items():
        if src == "mytour" or len(ds) < 20:
            learned[src] = set()
            continue
        cnt: Counter[str] = Counter()
        for d in ds:
            for ln in {x.strip() for x in d.markdown.split("\n") if 3 < len(x.strip()) < 220}:
                cnt[ln] += 1
        thr = max(4, int(0.05 * len(ds)))
        learned[src] = {ln for ln, c in cnt.items() if c >= thr}
        logger.info("[{}] học được {} dòng boilerplate lặp", src, len(learned[src]))
    return learned


def mask_pii(text: str) -> str:
    text = _EMAIL.sub("[EMAIL]", text)
    text = _PHONE.sub("[SĐT]", text)
    return _URL.sub("", text)


def clean_text(md: str, learned: set[str]) -> str:
    out = []
    for ln in md.split("\n"):
        s = ln.strip()
        if s and (_BOILER_RE.match(s.lstrip("#*- ").strip()) or s in learned):
            continue
        out.append(ln)
    return tidy(mask_pii("\n".join(out)))


def _lang(detector, text: str) -> str | None:
    lang = detector.detect_language_of(text[:1500])
    return lang.iso_code_639_1.name.lower() if lang else None


def clean_all() -> None:
    from lingua import Language, LanguageDetectorBuilder

    detector = LanguageDetectorBuilder.from_languages(
        Language.VIETNAMESE, Language.ENGLISH, Language.CHINESE, Language.KOREAN, Language.RUSSIAN,
        Language.JAPANESE, Language.FRENCH, Language.INDONESIAN,
    ).build()

    src = settings.interim_dir / "documents_parsed.jsonl"
    docs = [Document.model_validate_json(x) for x in src.read_text(encoding="utf8").splitlines() if x.strip()]
    learned = _learn_boilerplate(docs)
    drops: Counter[str] = Counter()
    kept: list[Document] = []

    # places mytour: giữ POI thuộc Đà Lạt (theo địa chỉ)
    pl_in = settings.interim_dir / "mytour_places.jsonl"
    places = [Place.model_validate_json(x) for x in pl_in.read_text(encoding="utf8").splitlines() if x.strip()]
    keep_places = [p for p in places if p.address and _DALAT_ADDR_RE.search(nfc(p.address))]
    keep_urls = {p.sources[0].ref for p in keep_places}
    drops["mytour_place_ngoai_da_lat"] = len(places) - len(keep_places)

    for d in docs:
        d.markdown = clean_text(d.markdown, learned.get(d.source, set()))
        d.title = tidy(d.title)
        d.text_len = len(d.markdown)
        if d.source == "mytour":
            if d.url not in keep_urls:
                continue
            if d.text_len < 250:  # chỉ có tên + địa chỉ => đã nằm trong bảng places, không đưa vào corpus RAG
                drops["place_page_qua_ngan_chi_giu_o_places"] += 1
                continue
        elif d.text_len < 400:
            drops["qua_ngan(<400)"] += 1
            continue
        lang = _lang(detector, d.markdown)
        if lang not in ("vi", "en"):
            drops[f"ngon_ngu_{lang}"] += 1
            continue
        d.lang = lang
        if d.source != "mytour":
            hits = len(_DALAT_RE.findall(d.title + "\n" + d.markdown))
            title_hit = bool(_DALAT_RE.search(d.title))
            if hits < 3 and not title_hit:
                drops["khong_lien_quan_da_lat"] += 1
                continue
        kept.append(d)

    out = settings.interim_dir / "documents_clean.jsonl"
    out.write_text("\n".join(d.model_dump_json() for d in kept) + "\n", encoding="utf8")
    (settings.interim_dir / "mytour_places_clean.jsonl").write_text(
        "\n".join(p.model_dump_json() for p in keep_places) + "\n", encoding="utf8"
    )
    stats = {"input": len(docs), "kept": len(kept), "drops": dict(drops), "mytour_places_kept": len(keep_places)}
    (settings.interim_dir / "clean_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf8")
    logger.info("clean: giữ {}/{} docs; drops={}", len(kept), len(docs), dict(drops))
