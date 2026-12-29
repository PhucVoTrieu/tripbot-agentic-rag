"""RAGAS-style LLM-as-a-Judge bằng Gemini Structured Output + cache theo hash."""

from __future__ import annotations

import hashlib
import json
import time

from loguru import logger

from tripbot.config import settings
from tripbot.schemas import EvalSample, JudgeVerdict

_JUDGE_SYSTEM = """Bạn là giám khảo đánh giá chất lượng hệ thống RAG du lịch Đà Lạt.
Hãy đọc CÂU HỎI, NGỮ CẢNH ĐƯỢC TRUY XUẤT, CÂU TRẢ LỜI THAM CHIẾU, CÂU TRẢ LỜI CỦA HỆ THỐNG, và cờ `is_unanswerable`.
Quy tắc chấm nghiêm ngặt:
- `total_claims`: đếm số mệnh đề thông tin cụ thể (địa chỉ, giá, giờ, tên địa điểm, đặc điểm, lời khuyên...) trong câu trả lời của hệ thống. Nếu hệ thống chỉ từ chối vì không đủ thông tin thì `total_claims=0, supported_claims=0`.
- `supported_claims`: số mệnh đề được hỗ trợ TRỰC TIẾP bởi NGỮ CẢNH ĐƯỢC TRUY XUẤT (không được vượt `total_claims`).
- `answer_relevancy` (0..1): câu trả lời có đi thẳng vào đúng câu hỏi không?
- `answer_correctness` (0..1): mức độ khớp về ý chính và số liệu với CÂU TRẢ LỜI THAM CHIẾU (bỏ qua khác biệt diễn đạt; nếu `is_unanswerable=true`, đặt 1.0 nếu từ chối đúng, ngược lại 0.0).
- `total_contexts`: số đoạn ngữ cảnh được đánh số [1], [2]...
- `relevant_contexts`: số đoạn ngữ cảnh thực sự chứa thông tin giúp trả lời câu hỏi (<= `total_contexts`).
- `refused_correctly`: true nếu hệ thống nói rõ không đủ thông tin / ngoài phạm vi khi `is_unanswerable=true` (hoặc khi ngữ cảnh không có câu trả lời).
- `reason`: 1 câu ngắn gọn tiếng Việt giải thích điểm."""


def compute_faithfulness(verdict: JudgeVerdict, is_unanswerable: bool) -> float:
    """Tính Faithfulness bằng code (deterministic) từ số claim do judge đếm."""
    if verdict.total_claims <= 0:
        return 1.0 if (is_unanswerable and verdict.refused_correctly) else 0.0
    supported = min(verdict.supported_claims, verdict.total_claims)
    return round(supported / verdict.total_claims, 4)


def compute_context_relevance(verdict: JudgeVerdict) -> float:
    if verdict.total_contexts <= 0:
        return 0.0
    rel = min(verdict.relevant_contexts, verdict.total_contexts)
    return round(rel / verdict.total_contexts, 4)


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


def judge_answer(
    sample: EvalSample,
    context: str,
    answer_text: str,
    config_name: str,
) -> tuple[JudgeVerdict, dict[str, int]]:
    cache_path = settings.cache_dir / "eval_judge_v1.jsonl"
    ans_hash = hashlib.sha256(answer_text.encode("utf8")).hexdigest()[:16]
    key = hashlib.sha256(f"{sample.qid}|{config_name}|{ans_hash}|v1".encode()).hexdigest()[:32]
    cache = _load_cache(cache_path)
    if key in cache:
        return JudgeVerdict.model_validate(cache[key]["verdict"]), cache[key].get("usage", {})

    from google import genai
    from google.genai import errors, types

    user_prompt = (
        f"is_unanswerable: {sample.is_unanswerable}\n"
        f"CÂU HỎI: {sample.question}\n\n"
        f"CÂU TRẢ LỜI THAM CHIẾU: {sample.reference_answer}\n\n"
        f"NGỮ CẢNH ĐƯỢC TRUY XUẤT:\n{context[:10000]}\n\n"
        f"CÂU TRẢ LỜI CỦA HỆ THỐNG:\n{answer_text}"
    )
    client = genai.Client(api_key=settings.gemini_api_key, http_options=types.HttpOptions(timeout=60_000))
    cfg = types.GenerateContentConfig(
        system_instruction=_JUDGE_SYSTEM,
        response_mime_type="application/json",
        response_schema=JudgeVerdict,
        temperature=0.0,
    )
    models_order = [settings.gemini_fallback_model]
    if settings.gemini_model != settings.gemini_fallback_model:
        models_order.append(settings.gemini_model)

    last: Exception | None = None
    for model in models_order:
        for attempt in range(3):
            try:
                resp = client.models.generate_content(model=model, contents=user_prompt, config=cfg)
                verdict = resp.parsed or JudgeVerdict.model_validate_json(resp.text)
                usage: dict[str, int] = {}
                if resp.usage_metadata:
                    usage = {
                        "in": resp.usage_metadata.prompt_token_count or 0,
                        "out": resp.usage_metadata.candidates_token_count or 0,
                    }
                _append_cache(
                    cache_path,
                    {
                        "key": key,
                        "qid": sample.qid,
                        "config": config_name,
                        "model": model,
                        "verdict": verdict.model_dump(mode="json"),
                        "usage": usage,
                    },
                )
                return verdict, usage
            except errors.APIError as e:
                last = e
                if e.code == 404:
                    break
                if e.code in (429, 500, 503, 504):
                    wait = 3 * (attempt + 1)
                    logger.warning("Judge {} lỗi {}, thử lại sau {}s...", model, e.code, wait)
                    time.sleep(wait)
                    continue
                raise
            except Exception as e:  # noqa: BLE001
                last = e
                time.sleep(2)
    raise RuntimeError(f"Judge thất bại cho {sample.qid}/{config_name}: {last}")
