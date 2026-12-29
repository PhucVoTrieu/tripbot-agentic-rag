"""Entity resolution: nối "địa điểm LLM trích xuất từ bài viết" với "POI có cấu trúc" (OSM/mytour).

Chiến lược (rẻ -> đắt):
1. Chuẩn hoá tên (NFC, bỏ dấu, bỏ tiền tố loại hình 'quán/khách sạn/thác...').
2. Khớp chính xác theo tên/alias chuẩn hoá; nếu không, fuzzy (rapidfuzz) với ngưỡng cao + kiểm tra tương thích loại.
3. Không khớp => tạo POI mới (source=llm_extracted, confidence thấp), gộp các mention cùng tên.
Mọi bản ghi giữ provenance (sources) để truy vết nguồn gốc từng thuộc tính.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from datetime import UTC, datetime

import pandas as pd
from loguru import logger
from rapidfuzz import fuzz, process

from tripbot.config import settings
from tripbot.schemas import Document, OpeningHours, Place, PlaceCategory, PlaceMention, SourceRef
from tripbot.storage import write_duckdb, write_parquet
from tripbot.textutil import normalize_name, tidy

_NUM = r"\d{1,3}(?:[.,]\d{3})+|\d+(?:[.,]\d+)?"
_UNIT = r"(?:k|nghìn|ngàn|triệu|tr|đ|vnd|vnđ|₫)"
_PRICE = re.compile(rf"({_NUM})\s*(?:[-–]\s*({_NUM})\s*)?({_UNIT})\b", re.I)
HI, MID = 93, 88  # ngưỡng fuzzy

# Từ điển đồng nghĩa tên dân gian / song ngữ giữa blog và OSM (không hardcode toạ độ — chỉ nối tên vào bản ghi OSM thật)
_SYNONYM_ALIASES: dict[str, str] = {
    "con ga": "chanh toa",
    "nha tho con ga": "chanh toa",
    "duong ham dat set": "clay tunnels star",
    "duong ham dieu khac": "clay tunnels star",
    "dinh bao dai": "dinh iii bao dai",
    "dinh bao dai iii": "dinh iii bao dai",
    "dinh 3": "dinh iii bao dai",
    "dinh 3 bao dai": "dinh iii bao dai",
    "robin": "cap treo",
    "doi robin": "cap treo",
}


def parse_price(text: str | None) -> tuple[int | None, int | None]:
    """'50.000-80.000đ' -> (50000, 80000); '120k' -> (120000, 120000). Đơn vị ở số cuối áp cho cả khoảng."""
    if not text:
        return None, None
    vals: list[int] = []
    for a, b, unit in _PRICE.findall(text):
        unit = unit.lower()
        for num in (a, b):
            if not num:
                continue
            if unit in ("k", "nghìn", "ngàn"):
                v = float(num.replace(",", ".")) * 1000
            elif unit in ("triệu", "tr"):
                v = float(num.replace(",", ".")) * 1_000_000
            else:
                v = float(num.replace(".", "").replace(",", ""))
            if 1_000 <= v <= 100_000_000:
                vals.append(int(v))
    return (min(vals), max(vals)) if vals else (None, None)


def _compatible(a: str, b: str) -> bool:
    if PlaceCategory.other in (a, b) or a == b:
        return True
    groups = [{"restaurant", "cafe", "bar"}, {"attraction", "nature", "religious", "entertainment"}]
    return any(a in g and b in g for g in groups)


def _load(path, model):
    if not path.exists():
        return []
    return [model.model_validate_json(x) for x in path.read_text(encoding="utf8").splitlines() if x.strip()]


def merge_into(base: Place, other: Place) -> None:
    """Gộp thuộc tính, không ghi đè giá trị đã có; giữ provenance."""
    for f in ("address", "description", "phone", "website", "ward", "district", "subcategory"):
        if not getattr(base, f) and getattr(other, f):
            setattr(base, f, getattr(other, f))
    if not base.opening_hours and other.opening_hours:
        base.opening_hours = other.opening_hours
    if base.price_min_vnd is None and other.price_min_vnd is not None:
        base.price_min_vnd, base.price_max_vnd = other.price_min_vnd, other.price_max_vnd
    base.aliases = sorted(set(base.aliases) | set(other.aliases) | ({other.name} - {base.name}))
    base.tags = sorted(set(base.tags) | set(other.tags))
    base.sources += [s for s in other.sources if s not in base.sources]
    base.confidence = max(base.confidence, other.confidence)


class Index:
    def __init__(self) -> None:
        self.places: dict[str, Place] = {}
        self.keys: list[str] = []
        self.key_pid: list[str] = []
        self.exact: dict[str, list[str]] = defaultdict(list)

    def add(self, p: Place) -> None:
        self.places[p.place_id] = p
        for nm in {p.name_normalized, *(normalize_name(a) for a in p.aliases)}:
            if len(nm) >= 3:
                self.keys.append(nm)
                self.key_pid.append(p.place_id)
                self.exact[nm].append(p.place_id)

    def match(self, name_norm: str, cat: str, raw_name: str = "") -> tuple[str | None, float, str]:
        if len(name_norm) < 3:
            return None, 0.0, "none"
        lookup_norm = _SYNONYM_ALIASES.get(name_norm, name_norm)
        raw_low = raw_name.strip().lower()

        exact_cands = [pid for pid in self.exact.get(lookup_norm, []) if _compatible(self.places[pid].category, cat)]
        if exact_cands:
            # Khi nhiều bản ghi OSM trùng `name_normalized` (vd node 'Trúc Lâm' vs way 'Thiền Viện Trúc Lâm'):
            # ưu tiên khớp tên đầy đủ hơn và ưu tiên đối tượng vùng (way/relation) hơn điểm đơn (node).
            def _cand_rank(pid: str) -> tuple[int, int, int]:
                pl = self.places[pid]
                pl_low = pl.name.strip().lower()
                is_exact_raw = 0 if (raw_low and pl_low == raw_low) else 1
                is_area = 0 if (pl.osm_id and (pl.osm_id.startswith("way/") or pl.osm_id.startswith("relation/"))) else 1
                return (is_exact_raw, is_area, -len(pl.name))

            exact_cands.sort(key=_cand_rank)
            return exact_cands[0], 100.0, "exact"
        if not self.keys:
            return None, 0.0, "none"
        for _choice, score, idx in process.extract(lookup_norm, self.keys, scorer=fuzz.ratio, limit=5, score_cutoff=MID):
            pid = self.key_pid[idx]
            cp = self.places[pid]
            thr = HI if _compatible(cp.category, cat) else 97
            # tên ngắn (1-2 token) dễ khớp nhầm => đòi hỏi nghiêm hơn
            if len(lookup_norm.split()) <= 1:
                thr = max(thr, 97)
            if score >= thr:
                return pid, float(score), "fuzzy"
        return None, 0.0, "none"


def resolve_all() -> None:
    now = datetime.now(UTC)
    osm = _load(settings.interim_dir / "osm_places.jsonl", Place)
    my = _load(settings.interim_dir / "mytour_places_clean.jsonl", Place)
    docs = _load(settings.interim_dir / "documents_enriched.jsonl", Document)
    mentions_raw = [json.loads(x) for x in (settings.interim_dir / "mentions_raw.jsonl").read_text(encoding="utf8").splitlines() if x.strip()]

    idx = Index()
    for p in osm:
        idx.add(p)
    # --- 1) gộp mytour vào OSM (nếu trùng tên), còn lại thành POI mới
    my_final: dict[str, str] = {}
    merged_my = 0
    for p in my:
        pid, score, how = idx.match(p.name_normalized, p.category)
        if pid and score >= HI:
            merge_into(idx.places[pid], p)
            my_final[p.place_id] = pid
            merged_my += 1
        else:
            idx.add(p)
            my_final[p.place_id] = p.place_id
    logger.info("mytour: {} POI, {} gộp vào OSM", len(my), merged_my)

    # --- 2) mention LLM -> POI
    mentions: list[PlaceMention] = []
    stats = {"mentions_grounded": 0, "exact": 0, "fuzzy": 0, "new": 0, "ungrounded_dropped": 0}
    new_places: dict[str, Place] = {}
    for m in mentions_raw:
        if not m["grounded"]:
            stats["ungrounded_dropped"] += 1
            continue
        stats["mentions_grounded"] += 1
        name = tidy(m["name"])
        nn = normalize_name(name)
        if len(nn) < 3:
            continue
        cat = m["category"]
        pid, score, how = idx.match(nn, cat, raw_name=name)
        lo, hi = parse_price(m.get("price_text"))
        oh = OpeningHours(raw=m["opening_hours_text"]) if m.get("opening_hours_text") else None
        if pid is None:
            pid = "llm:" + hashlib.sha1(nn.encode()).hexdigest()[:14]
            if pid not in new_places:
                p = Place(
                    place_id=pid, name=name, name_normalized=nn, category=cat, address=m.get("address"),
                    opening_hours=oh, price_min_vnd=lo, price_max_vnd=hi, confidence=0.5,
                    sources=[SourceRef(source="llm_extracted", ref=m["doc_id"], fetched_at=now)],
                )
                new_places[pid] = p
                idx.add(p)  # các mention sau cùng tên sẽ khớp "exact" vào POI mới này
            how, score = "new", 100.0
            stats["new"] += 1
        else:
            stats[how] += 1
            cp = idx.places[pid]
            extra = Place(place_id=cp.place_id, name=cp.name, name_normalized=cp.name_normalized,
                          address=m.get("address"), opening_hours=oh, price_min_vnd=lo, price_max_vnd=hi,
                          sources=[SourceRef(source="llm_extracted", ref=m["doc_id"], fetched_at=now)])
            merge_into(cp, extra)
            if cp.confidence < 0.9 and cp.sources[0].source == "llm_extracted":
                cp.confidence = min(0.8, cp.confidence + 0.05)  # nhiều bài cùng nhắc => tin cậy hơn
        mentions.append(PlaceMention(
            doc_id=m["doc_id"], place_id=pid, mention_text=name, evidence_span=tidy(m["evidence_span"])[:300],
            attrs={k: str(m[k]) for k in ("price_text", "highlight") if m.get(k)}, match_score=score, match_method=how,
        ))

    # --- 3) mention_count + place_ids cho từng doc
    doc_places: dict[str, set[str]] = defaultdict(set)
    cnt: dict[str, set[str]] = defaultdict(set)
    for mn in mentions:
        doc_places[mn.doc_id].add(mn.place_id)
        cnt[mn.place_id].add(mn.doc_id)
    my_url2pid = {p.sources[0].ref: my_final[p.place_id] for p in my}
    final_docs = []
    for d in docs:
        if d.is_dalat_relevant is False:
            continue
        if d.source == "mytour" and d.url in my_url2pid:
            doc_places[d.doc_id].add(my_url2pid[d.url])
            cnt[my_url2pid[d.url]].add(d.doc_id)
        d.place_ids = sorted(doc_places.get(d.doc_id, set()))
        final_docs.append(d)
    keep_ids = {d.doc_id for d in final_docs}
    mentions = [m for m in mentions if m.doc_id in keep_ids]
    for pid, p in idx.places.items():
        p.mention_count = len(cnt.get(pid, set()))
        if p.price_min_vnd is None and p.description:
            p.price_min_vnd, p.price_max_vnd = parse_price(p.description)

    places = list(idx.places.values())
    write_parquet("documents", [d.model_dump(mode="json") for d in final_docs])
    write_parquet("places", [p.model_dump(mode="json") for p in places])
    write_parquet("mentions", [m.model_dump(mode="json") for m in mentions])
    write_duckdb()
    stats.update({"places_total": len(places), "docs_final": len(final_docs), "mentions_final": len(mentions),
                  "places_mentioned": sum(1 for p in places if p.mention_count > 0)})
    (settings.interim_dir / "resolve_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf8")
    logger.info("resolve: {}", stats)


def df_places() -> pd.DataFrame:
    return pd.read_parquet(settings.processed_dir / "places.parquet")
