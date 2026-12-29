"""Ghép context có kiểm soát ngân sách token + sinh câu trả lời bằng Gemini (có trích dẫn [n])."""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime

import tiktoken
from loguru import logger

from tripbot.config import settings
from tripbot.schemas import Citation, RetrievedChunk, RewrittenQuery

_ENC = tiktoken.get_encoding("cl100k_base")
_CITE_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")

SYSTEM_PROMPT = """Bạn là trợ lý du lịch Đà Lạt (TripBot).
Quy tắc bắt buộc:
- CHỈ trả lời dựa trên các nguồn tài liệu được cung cấp bên dưới. Không dùng kiến thức bên ngoài, không tự bịa chi tiết.
- Mọi ý dựa vào thông tin cụ thể đều phải trích dẫn nguồn ngay sau ý đó theo dạng [1], [2]...
- Nếu các nguồn không đủ thông tin để trả lời, hoặc câu hỏi nằm ngoài phạm vi du lịch Đà Lạt/Lâm Đồng, hãy nói rõ là không đủ thông tin (không đoán mò).
- Với giá vé, giá phòng, giờ mở cửa, hãy nhắc ngắn gọn rằng thông tin có thể đã thay đổi theo thời gian.
- Trả lời bằng ngôn ngữ của câu hỏi (mặc định tiếng Việt), ngắn gọn, rõ ràng, ưu tiên trình bày gạch đầu dòng."""


def _token_len(text: str) -> int:
    return len(_ENC.encode(text))


def _format_date(ts: int | None) -> str | None:
    if ts is None:
        return None
    try:
        return datetime.fromtimestamp(ts, tz=UTC).strftime("%Y-%m-%d")
    except (OSError, OverflowError, ValueError):
        return None


def build_context(
    chunks: list[RetrievedChunk],
    max_tokens: int = settings.rag_max_context_tokens,
    max_per_doc: int = settings.rag_max_chunks_per_doc,
) -> tuple[str, list[Citation], list[RetrievedChunk]]:
    """Chọn & định dạng các chunk theo thứ tự điểm: tối đa `max_per_doc` chunk/doc và trong `max_tokens`."""
    blocks: list[str] = []
    citations: list[Citation] = []
    used: list[RetrievedChunk] = []
    doc_counts: Counter[str] = Counter()
    total_tokens = 0

    for c in chunks:
        if doc_counts[c.doc_id] >= max_per_doc:
            continue
        n = len(citations) + 1
        meta_lines = [f"[{n}] Tiêu đề: {c.title}"]
        if c.heading_path:
            meta_lines.append(f"Mục: {c.heading_path}")
        pub = _format_date(c.published_ts)
        src_line = f"Nguồn: {c.source} | URL: {c.url}"
        if pub:
            src_line += f" | Ngày đăng: {pub}"
        meta_lines.append(src_line)
        if c.info_freshness_risk == "high":
            meta_lines.append("Lưu ý: thông tin (giá/giờ/địa chỉ) trong nguồn này có nguy cơ lỗi thời.")
        block = "\n".join(meta_lines) + "\nNội dung:\n" + c.text.strip()
        bt = _token_len(block)
        if blocks and total_tokens + bt > max_tokens:
            continue
        blocks.append(block)
        citations.append(Citation(n=n, title=c.title, url=c.url, source=c.source))
        used.append(c)
        doc_counts[c.doc_id] += 1
        total_tokens += bt

    return "\n\n---\n\n".join(blocks), citations, used


def build_user_prompt(query: str, context: str) -> str:
    return f"CÁC NGUỒN TÀI LIỆU:\n\n{context}\n\nCÂU HỎI: {query}\n\nHãy trả lời kèm trích dẫn [n]."


def extract_used_citations(answer: str, citations: list[Citation]) -> list[Citation]:
    """Chỉ giữ lại các Citation thực sự xuất hiện dạng [n] trong câu trả lời."""
    by_n = {c.n: c for c in citations}
    seen: list[Citation] = []
    seen_ids: set[int] = set()
    for m in _CITE_RE.findall(answer):
        for part in m.split(","):
            num = int(part.strip())
            if num in by_n and num not in seen_ids:
                seen.append(by_n[num])
                seen_ids.add(num)
    return seen


def generate_answer(
    query: str,
    context: str,
    stream: bool = False,
    on_token: Callable[[str], None] | None = None,
) -> tuple[str, str, dict[str, int]]:
    """Gọi Gemini (ưu tiên 3.1-flash-lite rồi tới 3.5-flash-lite), hỗ trợ retry/fallback và streaming."""
    from google import genai
    from google.genai import errors, types

    client = genai.Client(api_key=settings.gemini_api_key, http_options=types.HttpOptions(timeout=60_000))
    cfg = types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=0.2)
    user_prompt = build_user_prompt(query, context)

    models_order = [settings.gemini_fallback_model]
    if settings.gemini_model != settings.gemini_fallback_model:
        models_order.append(settings.gemini_model)

    last: Exception | None = None
    for model in models_order:
        for attempt in range(3):
            try:
                if stream:
                    parts: list[str] = []
                    usage: dict[str, int] = {}
                    for chunk in client.models.generate_content_stream(
                        model=model, contents=user_prompt, config=cfg
                    ):
                        txt = chunk.text or ""
                        if txt:
                            parts.append(txt)
                            if on_token:
                                on_token(txt)
                        if chunk.usage_metadata:
                            usage = {
                                "in": chunk.usage_metadata.prompt_token_count or 0,
                                "out": chunk.usage_metadata.candidates_token_count or 0,
                            }
                    return "".join(parts), model, usage

                resp = client.models.generate_content(model=model, contents=user_prompt, config=cfg)
                usage = {}
                if resp.usage_metadata:
                    usage = {
                        "in": resp.usage_metadata.prompt_token_count or 0,
                        "out": resp.usage_metadata.candidates_token_count or 0,
                    }
                return (resp.text or "").strip(), model, usage
            except errors.APIError as e:
                last = e
                if e.code == 404:
                    logger.warning("Gemini model {} trả 404, chuyển sang model dự phòng", model)
                    break
                if e.code in (429, 500, 503, 504):
                    wait = 3 * (attempt + 1)
                    logger.warning("Gemini {} lỗi {}, thử lại sau {}s...", model, e.code, wait)
                    time.sleep(wait)
                    continue
                raise
            except Exception as e:  # noqa: BLE001
                last = e
                time.sleep(2)
    raise RuntimeError(f"Gemini thất bại trên mọi model: {last}")


_REWRITE_SYSTEM = """Bạn là bộ viết lại câu truy vấn cho hệ thống tìm kiếm du lịch.
Quy tắc:
- Viết lại câu hỏi ngắn/mơ hồ thành câu truy vấn rõ ràng, tự nhiên, giàu từ khoá tìm kiếm hơn.
- Giữ nguyên ngôn ngữ của câu hỏi gốc.
- KHÔNG bịa thêm địa điểm cụ thể không có trong câu hỏi.
- KHÔNG tự thêm "Đà Lạt" nếu câu hỏi đang hỏi về nơi khác (ví dụ Phú Quốc, Sapa, Đà Nẵng, Hội An, Cát Bà)."""


def _load_cache(path) -> dict[str, dict]:
    data: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf8").splitlines():
            if line.strip():
                r = json.loads(line)
                data[r["key"]] = r
    return data


def _append_cache(path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def rewrite_query(query: str) -> tuple[str, dict[str, int]]:
    """Viết lại câu hỏi ngắn/mơ hồ để cải thiện retrieval; có cache theo sha256(query)."""
    cache_path = settings.cache_dir / "rewrite_v1.jsonl"
    key = hashlib.sha256(query.strip().encode("utf8")).hexdigest()[:32]
    cache = _load_cache(cache_path)
    if key in cache:
        return cache[key]["rewritten"], cache[key].get("usage", {})

    from google import genai
    from google.genai import errors, types

    client = genai.Client(api_key=settings.gemini_api_key, http_options=types.HttpOptions(timeout=60_000))
    cfg = types.GenerateContentConfig(
        system_instruction=_REWRITE_SYSTEM,
        response_mime_type="application/json",
        response_schema=RewrittenQuery,
        temperature=0.0,
    )
    models_order = [settings.gemini_fallback_model]
    if settings.gemini_model != settings.gemini_fallback_model:
        models_order.append(settings.gemini_model)

    last: Exception | None = None
    for model in models_order:
        for attempt in range(3):
            try:
                resp = client.models.generate_content(model=model, contents=query, config=cfg)
                parsed = resp.parsed or RewrittenQuery.model_validate_json(resp.text)
                usage: dict[str, int] = {}
                if resp.usage_metadata:
                    usage = {
                        "in": resp.usage_metadata.prompt_token_count or 0,
                        "out": resp.usage_metadata.candidates_token_count or 0,
                    }
                out = parsed.rewritten.strip() or query
                _append_cache(cache_path, {"key": key, "query": query, "rewritten": out, "model": model, "usage": usage})
                return out, usage
            except errors.APIError as e:
                last = e
                if e.code == 404:
                    break
                if e.code in (429, 500, 503, 504):
                    time.sleep(3 * (attempt + 1))
                    continue
                raise
            except Exception as e:  # noqa: BLE001
                last = e
                time.sleep(2)
    raise RuntimeError(f"Query rewrite thất bại: {last}")
