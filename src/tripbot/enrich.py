"""Làm giàu tài liệu bằng Gemini với structured output (response_schema = Pydantic).

Điểm chính:
* Không parse JSON bằng regex: SDK ép model trả đúng schema `DocEnrichment`.
* Chống hallucination: mỗi địa điểm bắt buộc kèm `evidence_span` nguyên văn; ta kiểm tra chuỗi đó có
  THẬT SỰ nằm trong bài không (groundedness). Địa điểm không có bằng chứng bị loại.
* Cache theo (content_hash, prompt_version, model) => chạy lại không tốn thêm API call.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import threading

from loguru import logger

from tripbot.config import settings
from tripbot.schemas import AUDIENCES, TOPICS, DocEnrichment, DocType, Document
from tripbot.textutil import nfc

MAX_CHARS = 14000

SYSTEM = """Bạn là biên tập viên dữ liệu du lịch Đà Lạt. Nhiệm vụ: đọc MỘT bài viết và trích xuất metadata có cấu trúc.
Quy tắc nghiêm ngặt:
- CHỈ dùng thông tin có trong bài. Không suy đoán, không dùng kiến thức bên ngoài. Không có thì để null/rỗng.
- `places`: chỉ các địa điểm CỤ THỂ có tên riêng (quán, nhà hàng, khách sạn, homestay, thác, hồ, chùa, vườn, đồi...).
  KHÔNG liệt kê "Đà Lạt", tên thành phố/tỉnh, hay danh từ chung ("quán cà phê", "chợ").
- `evidence_span` phải COPY NGUYÊN VĂN một câu/đoạn ngắn trong bài có chứa tên địa điểm (không sửa, không dịch).
- Với bài quảng cáo tour: địa điểm là các điểm tham quan trong lịch trình, không phải tên công ty.
- `info_freshness_risk`: high nếu bài nêu nhiều giá vé/giá phòng/giờ mở cửa cụ thể; medium nếu có vài chi tiết; low nếu là kiến thức chung.
- Viết `summary` bằng tiếng Việt dù bài là tiếng Anh."""


def _key(content_hash: str, model: str) -> str:
    return hashlib.sha256(f"{content_hash}|{settings.prompt_version}|{model}".encode()).hexdigest()[:32]


def _norm(s: str) -> str:
    return re.sub(r"[\s*_#>`\-|]+", " ", nfc(s)).strip().lower()


def grounded(evidence: str, doc_text_norm: str) -> bool:
    ev = _norm(evidence)
    return len(ev) >= 8 and ev in doc_text_norm


class Cache:
    def __init__(self) -> None:
        self.path = settings.cache_dir / f"enrich_{settings.prompt_version}.jsonl"
        self.data: dict[str, dict] = {}
        self.lock = threading.Lock()
        if self.path.exists():
            for line in self.path.read_text(encoding="utf8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    self.data[r["key"]] = r

    def get(self, k: str) -> dict | None:
        return self.data.get(k)

    def put(self, k: str, rec: dict) -> None:
        with self.lock:
            self.data[k] = rec
            with self.path.open("a", encoding="utf8") as f:
                f.write(json.dumps({"key": k, **rec}, ensure_ascii=False) + "\n")


async def _call_gemini(client, text: str, title: str) -> tuple[DocEnrichment, str, dict]:
    from google.genai import errors, types

    contents = f"TIÊU ĐỀ: {title}\n\nNỘI DUNG:\n{text[:MAX_CHARS]}"
    cfg = types.GenerateContentConfig(
        system_instruction=SYSTEM, response_mime_type="application/json",
        response_schema=DocEnrichment, temperature=0.1,
    )
    last: Exception | None = None
    for model in (settings.gemini_fallback_model, settings.gemini_model):
        for attempt in range(4):
            try:
                resp = await client.aio.models.generate_content(model=model, contents=contents, config=cfg)
                parsed = resp.parsed
                if parsed is None:
                    parsed = DocEnrichment.model_validate_json(resp.text)
                usage = {}
                if resp.usage_metadata:
                    usage = {"in": resp.usage_metadata.prompt_token_count or 0,
                             "out": resp.usage_metadata.candidates_token_count or 0}
                return parsed, model, usage
            except errors.APIError as e:
                last = e
                if e.code in (429, 500, 503, 504):
                    await asyncio.sleep(min(30, 3 * (attempt + 1)))
                    continue
                if e.code == 404:  # model không tồn tại -> thử model dự phòng
                    break
                raise
            except Exception as e:  # noqa: BLE001  (JSON hỏng, validate lỗi...)
                last = e
                await asyncio.sleep(1)
    raise RuntimeError(f"Gemini thất bại: {last}")


async def _run_enrich(todo: list[Document], cache: Cache) -> None:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=settings.gemini_api_key, http_options=types.HttpOptions(timeout=60_000))
    sem = asyncio.Semaphore(settings.enrich_concurrency)
    done = tot_in = tot_out = 0

    async def work(d: Document) -> None:
        nonlocal done, tot_in, tot_out
        async with sem:
            try:
                res, model, usage = await _call_gemini(client, d.markdown, d.title)
                rec = {"model": model, "result": res.model_dump(mode="json"), "usage": usage}
                cache.put(_key(d.content_hash, settings.gemini_model), rec)
                tot_in += usage.get("in", 0)
                tot_out += usage.get("out", 0)
            except Exception as e:  # noqa: BLE001
                logger.warning("enrich lỗi {}: {}", d.url, str(e)[:200])
            finally:
                done += 1
                if done % 25 == 0 or done == len(todo):
                    logger.info("enrich {}/{} (tokens in={:,} out={:,})", done, len(todo), tot_in, tot_out)

    try:
        await asyncio.gather(*(work(d) for d in todo))
    finally:
        await client.aio.aclose()


def enrich_all(limit: int | None = None, dry_run: bool = False, merge_only: bool = False) -> None:
    src = settings.interim_dir / "documents_dedup.jsonl"
    docs = [Document.model_validate_json(x) for x in src.read_text(encoding="utf8").splitlines() if x.strip()]
    llm_docs = [d for d in docs if d.source != "mytour"]
    cache = Cache()
    todo = [d for d in llm_docs if cache.get(_key(d.content_hash, settings.gemini_model)) is None]
    est_in = sum(min(d.text_len, MAX_CHARS) for d in todo) // 3
    logger.info("enrich: {} docs cần LLM, {} đã cache; ước tính ~{:,} input tokens", len(todo), len(llm_docs) - len(todo), est_in)
    if dry_run:
        return
    if limit:
        todo = todo[:limit]
    if todo and not merge_only:
        asyncio.run(_run_enrich(todo, cache))

    # ---- hợp nhất kết quả cache vào Document + kiểm tra groundedness ----
    mentions: list[dict] = []
    out_docs: list[Document] = []
    stats = {"docs_llm": 0, "docs_missing": 0, "places_total": 0, "places_grounded": 0, "not_relevant": 0,
             "in_tokens": 0, "out_tokens": 0}
    for d in docs:
        if d.source == "mytour":
            d.doc_type = DocType.place_page
            d.is_dalat_relevant = True
            d.prompt_version = "rule"
            out_docs.append(d)
            continue
        rec = cache.get(_key(d.content_hash, settings.gemini_model))
        if rec is None:
            stats["docs_missing"] += 1
            out_docs.append(d)  # giữ lại bản sạch (chưa enrich) để không mất dữ liệu khi chạm quota
            continue
        stats["docs_llm"] += 1
        stats["in_tokens"] += rec.get("usage", {}).get("in", 0)
        stats["out_tokens"] += rec.get("usage", {}).get("out", 0)
        enr = DocEnrichment.model_validate(rec["result"])
        d.summary, d.doc_type = enr.summary, enr.doc_type
        d.topics = [t for t in enr.topics if t in TOPICS]
        d.audience = [a for a in enr.audience if a in AUDIENCES]
        d.season_relevance = enr.season_relevance
        d.is_dalat_relevant = enr.is_dalat_relevant
        d.info_freshness_risk = enr.info_freshness_risk if enr.info_freshness_risk in ("low", "medium", "high") else "medium"
        d.prompt_version, d.enrich_model = settings.prompt_version, rec["model"]
        if not enr.is_dalat_relevant:
            stats["not_relevant"] += 1
        text_norm = _norm(d.markdown)
        for p in enr.places[:25]:
            stats["places_total"] += 1
            ok = grounded(p.evidence_span, text_norm)
            stats["places_grounded"] += int(ok)
            mentions.append({"doc_id": d.doc_id, "grounded": ok, **p.model_dump(mode="json")})
        out_docs.append(d)
    (settings.interim_dir / "documents_enriched.jsonl").write_text(
        "\n".join(d.model_dump_json() for d in out_docs) + "\n", encoding="utf8")
    (settings.interim_dir / "mentions_raw.jsonl").write_text(
        "\n".join(json.dumps(m, ensure_ascii=False) for m in mentions) + "\n", encoding="utf8")
    stats["groundedness"] = round(stats["places_grounded"] / max(1, stats["places_total"]), 4)
    (settings.interim_dir / "enrich_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf8")
    logger.info("enrich stats: {}", stats)
