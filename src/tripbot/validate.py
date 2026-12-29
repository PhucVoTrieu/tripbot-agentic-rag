"""Kiểm chứng dữ liệu: data contract (Pydantic) + ràng buộc nghiệp vụ (SQL trên DuckDB)."""

from __future__ import annotations

import json
from datetime import UTC, datetime

from loguru import logger

from tripbot.config import LAMDONG_BBOX, settings
from tripbot.schemas import Document, Place, PlaceMention
from tripbot.storage import connect

HHMM = r"^([01]\d|2[0-3]):[0-5]\d$"


def validate_all(strict: bool = True) -> dict:
    con = connect()
    s, w, n, e = LAMDONG_BBOX
    checks: dict[str, int] = {}

    def q(name: str, sql: str) -> None:
        checks[name] = con.execute(sql).fetchone()[0]

    q("docs_total", "SELECT count(*) FROM documents")
    q("places_total", "SELECT count(*) FROM places")
    q("mentions_total", "SELECT count(*) FROM mentions")
    q("doc_id_trung", "SELECT count(*) - count(DISTINCT doc_id) FROM documents")
    q("place_id_trung", "SELECT count(*) - count(DISTINCT place_id) FROM places")
    q("doc_markdown_rong", "SELECT count(*) FROM documents WHERE markdown IS NULL OR length(trim(markdown)) < 50")
    q("doc_url_khong_hop_le", "SELECT count(*) FROM documents WHERE url NOT LIKE 'http%'")
    q("doc_title_rong", "SELECT count(*) FROM documents WHERE title IS NULL OR trim(title) = ''")
    q("doc_ngay_tuong_lai", f"SELECT count(*) FROM documents WHERE published_at > TIMESTAMP '{datetime.now(UTC):%Y-%m-%d}' + INTERVAL 1 DAY")
    q("doc_ngay_truoc_2000", "SELECT count(*) FROM documents WHERE published_at < TIMESTAMP '2000-01-01'")
    q("place_toa_do_ngoai_lam_dong", f"SELECT count(*) FROM places WHERE lat IS NOT NULL AND NOT (lat BETWEEN {s} AND {n} AND lon BETWEEN {w} AND {e})")
    q("place_gia_min_lon_hon_max", "SELECT count(*) FROM places WHERE price_min_vnd > price_max_vnd")
    q("place_ten_rong", "SELECT count(*) FROM places WHERE name IS NULL OR trim(name) = ''")
    q("mention_doc_khong_ton_tai", "SELECT count(*) FROM mentions WHERE doc_id NOT IN (SELECT doc_id FROM documents)")
    q("mention_place_khong_ton_tai", "SELECT count(*) FROM mentions WHERE place_id NOT IN (SELECT place_id FROM places)")
    q("mention_thieu_evidence", "SELECT count(*) FROM mentions WHERE evidence_span IS NULL OR length(evidence_span) < 5")
    q("doc_place_id_mo_coi", "SELECT count(*) FROM (SELECT unnest(place_ids) AS pid FROM documents) WHERE pid NOT IN (SELECT place_id FROM places)")
    q("doc_chua_enrich", "SELECT count(*) FROM documents WHERE doc_type IS NULL")
    q("gio_mo_cua_sai_dinh_dang", f"SELECT count(*) FROM places WHERE opening_hours IS NOT NULL AND json_extract_string(opening_hours,'$.open_time') IS NOT NULL AND NOT regexp_matches(json_extract_string(opening_hours,'$.open_time'), '{HHMM}')")

    # --- data contract: nạp lại mọi dòng qua Pydantic
    contract_errors = 0
    for model, tbl in ((Document, "documents"), (Place, "places"), (PlaceMention, "mentions")):
        df = con.execute(f"SELECT * FROM {tbl}").fetchdf()
        for rec in df.to_dict("records"):
            try:
                for k, v in list(rec.items()):
                    if hasattr(v, "tolist"):
                        rec[k] = v.tolist()
                    elif v != v or v is None:  # NaN/NaT/None
                        rec[k] = None
                    elif hasattr(v, "isoformat"):
                        rec[k] = v.isoformat()
                for k in ("sources", "opening_hours", "attrs"):
                    if isinstance(rec.get(k), str):
                        rec[k] = json.loads(rec[k])
                model.model_validate(rec)
            except Exception as ex:  # noqa: BLE001
                contract_errors += 1
                if contract_errors <= 5:
                    logger.warning("contract lỗi ở {}: {}", tbl, str(ex)[:200])
    checks["pydantic_contract_errors"] = contract_errors
    con.close()

    critical = ("doc_id_trung", "place_id_trung", "doc_markdown_rong", "doc_url_khong_hop_le", "doc_title_rong",
                "place_toa_do_ngoai_lam_dong", "place_ten_rong", "mention_doc_khong_ton_tai",
                "mention_place_khong_ton_tai", "mention_thieu_evidence", "doc_place_id_mo_coi",
                "pydantic_contract_errors", "doc_ngay_tuong_lai", "place_gia_min_lon_hon_max")
    failed = {k: checks[k] for k in critical if checks[k] > 0}
    out = {"checks": checks, "failed": failed, "passed": not failed}
    (settings.reports_dir / "validation.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf8")
    for k, v in checks.items():
        logger.log("WARNING" if k in failed else "INFO", "{:<32} {}", k, v)
    if failed and strict:
        raise SystemExit(f"Validation FAILED: {failed}")
    logger.info("Validation OK")
    return out
