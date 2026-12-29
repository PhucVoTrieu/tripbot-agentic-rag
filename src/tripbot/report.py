"""Báo cáo chất lượng dữ liệu (sinh bằng code từ DuckDB), mẫu review, data card, data/samples."""

from __future__ import annotations

import json
from collections import Counter
from datetime import UTC, datetime

import pandas as pd
from loguru import logger
from pydantic import BaseModel

from tripbot.config import settings
from tripbot.crawl import iter_manifest
from tripbot.sources import SOURCES
from tripbot.storage import connect


def md_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_(trống)_\n"
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        cells = []
        for v in row:
            if isinstance(v, float):
                v = f"{v:,.2f}" if v != int(v) else f"{int(v):,}"
            cells.append(str(v).replace("|", "/").replace("\n", " "))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _read_json(name: str) -> dict:
    p = settings.interim_dir / name
    return json.loads(p.read_text(encoding="utf8")) if p.exists() else {}


class _Verdict(BaseModel):
    i: int
    valid: bool
    reason: str


class _Verdicts(BaseModel):
    items: list[_Verdict]


def llm_judge(con, n: int = 120) -> dict:
    """LLM-as-judge (độc lập với bước trích xuất): tên có phải địa điểm cụ thể có thật trong ngữ cảnh du lịch Đà Lạt?"""
    cache = settings.cache_dir / "judge.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf8"))
    if not settings.gemini_api_key:
        return {}
    df = con.execute(
        "SELECT m.mention_text, p.category, m.evidence_span, m.match_method FROM mentions m "
        f"JOIN places p USING(place_id) USING SAMPLE reservoir({n} ROWS) REPEATABLE (42)"
    ).fetchdf()
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=settings.gemini_api_key)
    verdicts: list[dict] = []
    for start in range(0, len(df), 40):
        chunk = df.iloc[start : start + 40]
        listing = "\n".join(
            f'{start + k}. tên="{r.mention_text}" | loại={r.category} | trích dẫn="{r.evidence_span}"'
            for k, r in enumerate(chunk.itertuples())
        )
        prompt = ("Đánh giá từng mục: `valid`=true nếu tên là TÊN RIÊNG của một địa điểm cụ thể (quán, khách sạn, điểm tham quan, "
                  "thác, hồ, chùa...) ở Đà Lạt/Lâm Đồng và trích dẫn thực sự nhắc tới nó; false nếu là danh từ chung, tên thành phố, "
                  "tên công ty/tour, hoặc trích dẫn không liên quan.\n" + listing)
        try:
            r = client.models.generate_content(
                model=settings.gemini_fallback_model, contents=prompt,
                config=types.GenerateContentConfig(response_mime_type="application/json", response_schema=_Verdicts, temperature=0),
            )
            verdicts += [v.model_dump() for v in (r.parsed.items if r.parsed else [])]
        except Exception as e:  # noqa: BLE001
            logger.warning("judge lỗi: {}", str(e)[:150])
    if not verdicts:
        return {}
    valid = sum(v["valid"] for v in verdicts)
    bad = [{"mention": df.iloc[v["i"]].mention_text, "reason": v["reason"]} for v in verdicts if not v["valid"] and v["i"] < len(df)]
    out = {"n": len(verdicts), "valid": valid, "precision": round(valid / len(verdicts), 3), "wrong_examples": bad[:15]}
    cache.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf8")
    return out


def report_all() -> None:
    con = connect()
    now = datetime.now(UTC)
    L: list[str] = [f"# Báo cáo chất lượng dữ liệu - TripBot GĐ2\n\n_Sinh tự động lúc {now:%Y-%m-%d %H:%M} UTC bằng `tripbot data report`._\n"]
    q = lambda sql: con.execute(sql).fetchdf()  # noqa: E731

    totals = q("SELECT (SELECT count(*) FROM documents) AS documents, (SELECT count(*) FROM places) AS places, "
               "(SELECT count(*) FROM mentions) AS mentions, (SELECT count(DISTINCT source) FROM documents) AS nguon_documents")
    L += ["## 1. Tổng quan\n", md_table(totals)]

    # crawl
    man = iter_manifest()
    mf = pd.DataFrame(man)
    all_mf = []
    if settings.manifest_path.exists():
        latest = {}
        for line in settings.manifest_path.read_text(encoding="utf8").splitlines():
            if line.strip():
                r = json.loads(line)
                latest[r["url"]] = r
        all_mf = list(latest.values())
    if all_mf:
        a = pd.DataFrame(all_mf)
        crawl_tbl = a.groupby("source").agg(
            urls=("url", "count"), ok_200=("status_code", lambda s: int((s == 200).sum())),
            loi_khac=("status_code", lambda s: int((s != 200).sum())),
        ).reset_index()
        L += ["## 2. Thu thập (crawl)\n", md_table(crawl_tbl),
              f"Trang bị chặn bởi robots.txt: {int((a.status_code == 999).sum())}; "
              f"403/401 (không né tránh): {int(a.status_code.isin([401, 403]).sum())}.\n"]

    cl, dd = _read_json("clean_stats.json"), _read_json("dedup_stats.json")
    L += ["## 3. Làm sạch & khử trùng lặp\n", "```json\n" + json.dumps({"clean": cl, "dedup": dd}, ensure_ascii=False, indent=1) + "\n```\n"]

    by_src = q("SELECT source AS nguon, count(*) AS so_doc, round(avg(text_len)) AS do_dai_tb_ky_tu, "
               "round(100.0*avg((published_at IS NOT NULL)::INT),1) AS pct_co_ngay_dang, "
               "round(100.0*avg((len(place_ids)>0)::INT),1) AS pct_lien_ket_dia_diem FROM documents GROUP BY 1 ORDER BY 2 DESC")
    L += ["## 4. Documents\n", "### Theo nguồn\n", md_table(by_src)]
    L += ["### Theo loại bài\n", md_table(q("SELECT coalesce(doc_type, 'chua_enrich') AS doc_type, count(*) AS so_doc FROM documents GROUP BY 1 ORDER BY 2 DESC"))]
    L += ["### Chủ đề (topics)\n", md_table(q("SELECT t AS topic, count(*) AS so_doc FROM (SELECT unnest(topics) AS t FROM documents) GROUP BY 1 ORDER BY 2 DESC"))]
    L += ["### Đối tượng khách (audience)\n", md_table(q("SELECT a AS audience, count(*) AS so_doc FROM (SELECT unnest(audience) AS a FROM documents) GROUP BY 1 ORDER BY 2 DESC"))]
    L += ["### Nguy cơ thông tin lỗi thời\n", md_table(q("SELECT coalesce(info_freshness_risk,'n/a') AS risk, count(*) AS so_doc FROM documents GROUP BY 1 ORDER BY 2 DESC"))]
    ln = q("SELECT quantile_cont(text_len,[0.05,0.25,0.5,0.75,0.95]) AS q, min(text_len) AS mn, max(text_len) AS mx, sum(text_len) AS tot FROM documents").iloc[0]
    qs = ln["q"]
    L += ["### Phân phối độ dài\n",
          f"Ký tự: p5={qs[0]:,.0f}, p25={qs[1]:,.0f}, median={qs[2]:,.0f}, p75={qs[3]:,.0f}, p95={qs[4]:,.0f}; min={ln['mn']:,}, max={ln['mx']:,}. "
          f"Tổng ≈ {ln['tot']:,} ký tự ≈ {ln['tot']/3.2:,.0f} tokens (ước lượng ~3.2 ký tự/token cho tiếng Việt).\n"]

    L += ["## 5. Places (POI)\n"]
    L += [md_table(q("SELECT category, count(*) AS so_poi, sum((mention_count>0)::INT) AS co_trong_bai, round(avg(confidence),2) AS conf_tb FROM places GROUP BY 1 ORDER BY 2 DESC"))]
    cov = q("SELECT count(*) AS tong, round(100.0*avg((lat IS NOT NULL)::INT),1) AS pct_toa_do, round(100.0*avg((address IS NOT NULL)::INT),1) AS pct_dia_chi, "
            "round(100.0*avg((opening_hours IS NOT NULL)::INT),1) AS pct_gio_mo_cua, round(100.0*avg((price_min_vnd IS NOT NULL)::INT),1) AS pct_gia, "
            "round(100.0*avg((phone IS NOT NULL)::INT),1) AS pct_sdt, round(100.0*avg((description IS NOT NULL)::INT),1) AS pct_mo_ta FROM places")
    L += ["### Độ phủ thuộc tính\n", md_table(cov)]
    src_tbl = q("SELECT json_extract_string(sources,'$[0].source') AS nguon_chinh, count(*) AS so_poi FROM places GROUP BY 1 ORDER BY 2 DESC")
    L += ["### Theo nguồn chính\n", md_table(src_tbl)]
    L += ["### Top 20 địa điểm được nhắc nhiều nhất\n", md_table(q("SELECT name, category, mention_count AS so_bai_nhac FROM places ORDER BY mention_count DESC, name LIMIT 20"))]

    L += ["## 6. Entity linking (mention → POI)\n",
          md_table(q("SELECT match_method, count(*) AS so_mention, round(avg(match_score),1) AS diem_tb FROM mentions GROUP BY 1 ORDER BY 2 DESC")),
          md_table(q("SELECT CASE WHEN place_id LIKE 'osm:%' THEN 'OSM' WHEN place_id LIKE 'mytour:%' THEN 'mytour' ELSE 'llm_extracted (POI mới)' END AS lien_ket_vao, count(*) AS so_mention FROM mentions GROUP BY 1 ORDER BY 2 DESC"))]

    en = _read_json("enrich_stats.json")
    L += ["## 7. Chất lượng trích xuất LLM\n", "```json\n" + json.dumps(en, ensure_ascii=False, indent=1) + "\n```\n",
          f"- **Groundedness** (evidence_span có thật trong bài): **{en.get('groundedness', 'n/a')}**. Địa điểm không có bằng chứng bị loại trước khi vào kho.\n"]
    j = llm_judge(con)
    if j:
        L += [f"- **LLM-as-judge** trên {j['n']} mention ngẫu nhiên (seed 42): precision ước lượng **{j['precision']}**.\n",
              "  Ví dụ mention bị đánh sai:\n"] + [f"  - `{x['mention']}`: {x['reason']}\n" for x in j["wrong_examples"][:10]]

    v = settings.reports_dir / "validation.json"
    if v.exists():
        L += ["## 8. Validation\n", "```json\n" + v.read_text(encoding="utf8") + "\n```\n"]

    (settings.reports_dir / "data_quality.md").write_text("\n".join(L), encoding="utf8")

    # ---- review sample (kiểm tay)
    sdocs = q("SELECT doc_id, source, url, title, summary, doc_type FROM documents WHERE source <> 'mytour' USING SAMPLE reservoir(30 ROWS) REPEATABLE (42)")
    ms = q("SELECT m.doc_id, string_agg(m.mention_text || ' [' || p.category || ']', ' | ') AS places, count(*) AS n FROM mentions m JOIN places p USING(place_id) GROUP BY 1")
    rv = sdocs.merge(ms, on="doc_id", how="left")
    rv["nguoi_review_dung_sai"] = ""
    rv["ghi_chu"] = ""
    rv.to_csv(settings.reports_dir / "extraction_review.csv", index=False, encoding="utf-8-sig")

    # ---- samples
    sd = settings.data_dir / "samples"
    sd.mkdir(parents=True, exist_ok=True)
    for tbl, sql in (
        ("documents", "SELECT * FROM documents USING SAMPLE reservoir(20 ROWS) REPEATABLE (7)"),
        ("places", "SELECT * FROM places WHERE mention_count > 0 USING SAMPLE reservoir(20 ROWS) REPEATABLE (7)"),
        ("mentions", "SELECT * FROM mentions USING SAMPLE reservoir(20 ROWS) REPEATABLE (7)"),
    ):
        df = q(sql)
        if "markdown" in df:
            df["markdown"] = df["markdown"].str.slice(0, 1500)
        df.to_json(sd / f"{tbl}_sample.jsonl", orient="records", lines=True, force_ascii=False, date_format="iso")

    # ---- data card
    st = totals.iloc[0]
    srcs = "\n".join(f"| {s.name} | {s.domain} | {s.notes} |" for s in SOURCES.values())
    card = f"""# DATA CARD - TripBot Đà Lạt (Giai đoạn 2)

**Ngày thu thập:** {now:%Y-%m-%d}. **Phạm vi:** du lịch Đà Lạt (và vùng lân cận trong bbox Đà Lạt/Lạc Dương).

## Quy mô
- Documents: **{st.documents:,}** từ **{st.nguon_documents}** nguồn; Places: **{st.places:,}**; Mentions (liên kết bài ↔ địa điểm): **{st.mentions:,}**.
- Chi tiết: `reports/data_quality.md`.

## Nguồn
| Nguồn | Domain | Ghi chú |
|---|---|---|
{srcs}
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
Model làm giàu: `{settings.gemini_model}`, prompt `{settings.prompt_version}`.
"""
    (settings.data_dir / "DATA_CARD.md").write_text(card, encoding="utf8")
    con.close()
    logger.info("Đã ghi reports/data_quality.md, extraction_review.csv, data/DATA_CARD.md, data/samples/")
    _ = Counter, mf
