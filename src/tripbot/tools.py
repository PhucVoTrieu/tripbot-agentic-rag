"""Công cụ truy vấn dữ liệu có cấu trúc (DuckDB read-only) cho Agent (GĐ6) & Multi-Agent (GĐ7).

An toàn:
* Mọi kết nối DuckDB mở ở chế độ `read_only=True`.
* `run_readonly_sql` chỉ cho phép SELECT/WITH và chặn các từ khoá ghi/DDL/admin.
* Tính khoảng cách địa lý bằng Haversine xác định (không để LLM tự đoán khoảng cách).
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

import duckdb

from tripbot.config import settings
from tripbot.textutil import normalize_name

_FORBIDDEN_SQL = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|COPY|PRAGMA|INSTALL|LOAD|EXPORT|IMPORT|CALL)\b",
    re.I,
)
_HHMM_RE = re.compile(r"(\d{1,2})\s*(?:h|:|\.)\s*(\d{2})?", re.I)
_PLACE_PREFIX_RE = re.compile(r"^(?:quan|tiem|nha hang|cafe|ca phe|the)\s+", re.I)


def _dedupe_search_results(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Khử trùng các địa điểm gần giống nhau (cùng tên chuẩn hoá sau khi bỏ tiền tố, trùng toạ độ <=250m hoặc trùng địa chỉ)."""
    kept: list[dict[str, Any]] = []
    kept_meta: list[tuple[str, str, float | None, float | None]] = []

    for r in rows:
        raw_name = str(r.get("name") or "")
        norm = normalize_name(raw_name)
        base = _PLACE_PREFIX_RE.sub("", norm).strip() or raw_name.strip().lower()
        addr_norm = normalize_name(str(r.get("address") or ""))
        r_lat = float(r["lat"]) if r.get("lat") is not None else None
        r_lon = float(r["lon"]) if r.get("lon") is not None else None

        is_dup = False
        for ex_base, ex_addr, ex_lat, ex_lon in kept_meta:
            if base != ex_base:
                continue
            both_coords = r_lat is not None and r_lon is not None and ex_lat is not None and ex_lon is not None
            if not both_coords and addr_norm == ex_addr:
                is_dup = True
                break
            if both_coords and haversine_km(r_lat, r_lon, ex_lat, ex_lon) <= 0.25:  # type: ignore[arg-type]
                is_dup = True
                break
            if addr_norm == ex_addr:
                is_dup = True
                break

        if not is_dup:
            kept.append(r)
            kept_meta.append((base, addr_norm, r_lat, r_lon))
    return kept


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Khoảng cách đường chim bay (km) giữa 2 toạ độ WGS84."""
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return round(2 * r * math.asin(math.sqrt(min(1.0, a))), 2)


def _connect_ro(con: duckdb.DuckDBPyConnection | None = None) -> tuple[duckdb.DuckDBPyConnection, bool]:
    if con is not None:
        return con, False
    db_path = settings.processed_dir / "tripbot.duckdb"
    return duckdb.connect(str(db_path), read_only=True), True


def _parse_close_hhmm(oh_json: str | None) -> str | None:
    if not oh_json:
        return None
    try:
        data = json.loads(oh_json) if isinstance(oh_json, str) else oh_json
    except Exception:  # noqa: BLE001
        return None
    if isinstance(data, dict):
        ct = data.get("close_time")
        if ct and re.match(r"^\d{2}:\d{2}$", str(ct)):
            return str(ct)
        raw = str(data.get("raw") or "")
        # "7h - 22h" hoặc "06:30 – 23:00" -> lấy mốc giờ cuối cùng làm close_time
        matches = _HHMM_RE.findall(raw)
        if len(matches) >= 2:
            h, m = int(matches[-1][0]), int(matches[-1][1] or "0")
            if 0 <= h <= 23 and 0 <= m <= 59:
                return f"{h:02d}:{m:02d}"
        if "24/7" in raw or "24h" in raw.lower():
            return "23:59"
    return None


def _oh_display(oh_json: str | None) -> str | None:
    if not oh_json:
        return None
    try:
        data = json.loads(oh_json) if isinstance(oh_json, str) else oh_json
        if isinstance(data, dict):
            return data.get("raw") or (
                f"{data.get('open_time')} - {data.get('close_time')}"
                if data.get("open_time") and data.get("close_time")
                else None
            )
    except Exception:  # noqa: BLE001
        return str(oh_json)
    return None


def _to_hhmm_minutes(hhmm: str) -> int | None:
    m = re.match(r"^(\d{1,2}):(\d{2})$", hhmm.strip())
    if not m:
        return None
    h, mi = int(m.group(1)), int(m.group(2))
    return h * 60 + mi if (0 <= h <= 23 and 0 <= mi <= 59) else None


def run_readonly_sql(
    sql: str,
    limit: int = 20,
    con: duckdb.DuckDBPyConnection | None = None,
) -> list[dict[str, Any]]:
    """Thực thi SQL SELECT/WITH an toàn (read-only), chặn mọi lệnh thay đổi dữ liệu."""
    cleaned = sql.strip().rstrip(";").strip()
    if not cleaned:
        raise ValueError("Câu SQL rỗng.")
    if not re.match(r"^(SELECT|WITH)\b", cleaned, re.I):
        raise ValueError("Chỉ cho phép truy vấn SELECT hoặc WITH.")
    if _FORBIDDEN_SQL.search(cleaned):
        raise ValueError("Phát hiện từ khoá SQL bị cấm (chỉ cho phép read-only).")
    if ";" in cleaned:
        raise ValueError("Không cho phép nhiều câu lệnh SQL cách nhau bằng dấu ';'.")

    wrapped = f"SELECT * FROM ({cleaned}) AS _q LIMIT {int(max(1, min(limit, 100)))}"
    db, owns = _connect_ro(con)
    try:
        df = db.execute(wrapped).fetchdf()
        return df.where(df.notna(), None).to_dict("records")
    finally:
        if owns:
            db.close()


def _lookup_anchor(db: duckdb.DuckDBPyConnection, name: str) -> tuple[float, float, str] | None:
    raw = name.strip().lower()
    norm = normalize_name(name)
    if not raw and not norm:
        return None
    conds = ["lower(name) = ?", "lower(name) LIKE ?"]
    params: list[Any] = [raw, f"%{raw}%"]
    order_exact = "(lower(name) = ?)"
    order_params: list[Any] = [raw]
    if norm:
        conds.extend(["name_normalized = ?", "name_normalized LIKE ?"])
        params.extend([norm, f"%{norm}%"])
        order_exact = "(lower(name) = ? OR name_normalized = ?)"
        order_params = [raw, norm]
    row = db.execute(
        f"""
        SELECT lat, lon, name FROM places
        WHERE lat IS NOT NULL AND lon IS NOT NULL
          AND ({' OR '.join(conds)})
        ORDER BY {order_exact} DESC, mention_count DESC
        LIMIT 1
        """,
        [*params, *order_params],
    ).fetchone()
    if row:
        return float(row[0]), float(row[1]), str(row[2])
    return None


def search_places(
    query: str | None = None,
    category: str | None = None,
    max_price_vnd: int | None = None,
    open_after_hhmm: str | None = None,
    near_place: str | None = None,
    radius_km: float = 5.0,
    limit: int = 10,
    require_coords: bool = False,
    con: duckdb.DuckDBPyConnection | None = None,
) -> list[dict[str, Any]]:
    """Tìm kiếm POI có cấu trúc trên bảng `places` DuckDB kèm lọc giá, giờ mở cửa và khoảng cách Haversine."""
    db, owns = _connect_ro(con)
    try:
        conds: list[str] = []
        params: list[Any] = []
        q_low = query.strip().lower() if query else ""
        norm_q = normalize_name(query) if query else ""
        if q_low:
            q_clauses = ["lower(name) LIKE ?", "lower(coalesce(address,'')) LIKE ?"]
            params.extend([f"%{q_low}%", f"%{q_low}%"])
            if norm_q:
                q_clauses.append("name_normalized LIKE ?")
                params.append(f"%{norm_q}%")
            conds.append("(" + " OR ".join(q_clauses) + ")")
        if category:
            conds.append("category = ?")
            params.append(category.strip().lower())
        if max_price_vnd is not None:
            conds.append("price_min_vnd IS NOT NULL AND price_min_vnd <= ?")
            params.append(float(max_price_vnd))
        if require_coords or near_place:
            conds.append("lat IS NOT NULL AND lon IS NOT NULL")

        where = ("WHERE " + " AND ".join(conds)) if conds else ""
        sql = f"""
            SELECT place_id, name, category, subcategory, lat, lon, address, ward,
                   opening_hours, price_min_vnd, price_max_vnd, phone, website,
                   mention_count, confidence
            FROM places
            {where}
            ORDER BY mention_count DESC, confidence DESC, name ASC
            LIMIT 250
        """
        df = db.execute(sql, params).fetchdf()

        anchor: tuple[float, float, str] | None = None
        if near_place:
            anchor = _lookup_anchor(db, near_place)

        need_close_min = _to_hhmm_minutes(open_after_hhmm) if open_after_hhmm else None
        out: list[dict[str, Any]] = []
        for rec in df.to_dict("records"):
            for k, v in list(rec.items()):
                if isinstance(v, float) and math.isnan(v):
                    rec[k] = None
            close_hhmm = _parse_close_hhmm(rec.get("opening_hours"))
            if need_close_min is not None:
                cm = _to_hhmm_minutes(close_hhmm) if close_hhmm else None
                # Chấp nhận đóng cửa sau hoặc bằng mốc yêu cầu (hoặc mở qua đêm <= 04:00)
                if cm is None or not (cm >= need_close_min or cm <= 240):
                    continue
            dist_km: float | None = None
            if anchor is not None and rec.get("lat") is not None and rec.get("lon") is not None:
                dist_km = haversine_km(anchor[0], anchor[1], float(rec["lat"]), float(rec["lon"]))
                if dist_km > radius_km:
                    continue
            out.append(
                {
                    "place_id": rec["place_id"],
                    "name": rec["name"],
                    "category": rec["category"],
                    "lat": rec["lat"],
                    "lon": rec["lon"],
                    "address": rec["address"],
                    "opening_hours": _oh_display(rec.get("opening_hours")),
                    "close_time": close_hhmm,
                    "price_min_vnd": int(rec["price_min_vnd"]) if rec.get("price_min_vnd") is not None else None,
                    "price_max_vnd": int(rec["price_max_vnd"]) if rec.get("price_max_vnd") is not None else None,
                    "phone": rec["phone"],
                    "mention_count": int(rec["mention_count"] or 0),
                    "confidence": float(rec["confidence"] or 0.0),
                    "distance_km": dist_km,
                    "anchor_name": anchor[2] if anchor else None,
                }
            )
        if anchor is not None:
            out.sort(key=lambda r: (r["distance_km"] if r["distance_km"] is not None else 999.0, -r["mention_count"]))
        elif q_low:
            def _name_rank(r: dict[str, Any]) -> int:
                rn = str(r.get("name") or "").strip().lower()
                rnn = normalize_name(rn) if norm_q else ""
                if rn == q_low or (norm_q and rnn == norm_q):
                    return 0
                if q_low in rn or (norm_q and norm_q in rnn):
                    return 1
                return 2

            out.sort(key=lambda r: (_name_rank(r), -r["mention_count"], -r["confidence"], r["name"]))
        else:
            out.sort(key=lambda r: (-r["mention_count"], -r["confidence"], r["name"]))
        out = _dedupe_search_results(out)
        return out[:limit]
    finally:
        if owns:
            db.close()


def get_place_details(name: str, con: duckdb.DuckDBPyConnection | None = None) -> dict[str, Any] | None:
    """Lấy chi tiết POI + tối đa 5 bằng chứng `mentions` từ DuckDB."""
    db, owns = _connect_ro(con)
    try:
        matches = search_places(query=name, limit=1, con=db)
        if not matches:
            return None
        place = matches[0]
        rows = db.execute(
            """
            SELECT m.doc_id, m.evidence_span, d.title, d.url
            FROM mentions m
            LEFT JOIN documents d USING (doc_id)
            WHERE m.place_id = ?
            LIMIT 5
            """,
            [place["place_id"]],
        ).fetchdf()
        place["mentions"] = rows.where(rows.notna(), None).to_dict("records")
        return place
    finally:
        if owns:
            db.close()
