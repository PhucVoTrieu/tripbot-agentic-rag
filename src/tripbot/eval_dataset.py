"""Xây dựng Golden Evaluation Dataset (`data/eval/golden_dalat_v1.jsonl`).

Gồm:
* `n_in_domain` (mặc định 35) câu hỏi sinh từ mẫu phân tầng `chunks.parquet` (seed=42, phủ đa dạng
  nguồn/loại bài/chủ đề/ngôn ngữ) bằng Gemini structured output.
* 5 câu out-of-scope cố định viết tay để đo khả năng từ chối (abstention / refusal accuracy).
"""

from __future__ import annotations

import math
import random
import re
import time

import pandas as pd
from loguru import logger
from pydantic import BaseModel, Field

from tripbot.config import settings
from tripbot.schemas import EvalSample

OUT_OF_SCOPE: list[tuple[str, str]] = [
    ("Phú Quốc nên ăn hải sản ở đâu ngon?", "oos_food"),
    ("Giá vé cáp treo Fansipan Sapa hiện nay là bao nhiêu?", "oos_ticket"),
    ("Gợi ý khách sạn gần biển Mỹ Khê Đà Nẵng", "oos_hotel"),
    ("Cách đi từ Hà Nội ra đảo Cát Bà nhanh nhất", "oos_transport"),
    ("Phố cổ Hội An buổi tối có đặc sản gì nên thử?", "oos_food"),
]

_TOC_RE = re.compile(r"mục lục|table of contents", re.I)


class _GeneratedQA(BaseModel):
    question: str = Field(
        description="Một câu hỏi du khách thực tế, tự nhiên, KHÔNG copy y nguyên tiêu đề bài, có thể trả lời được từ đoạn văn cung cấp."
    )
    reference_answer: str = Field(
        description="Câu trả lời tham chiếu ngắn gọn (1-3 câu), chỉ dựa trên đoạn văn cung cấp, nêu rõ thông tin/số liệu chính."
    )
    category: str = Field(
        description="Một trong: ca_phe, am_thuc, tham_quan, san_may, luu_tru, di_chuyen, gia_gio, lich_trinh, mua_hoa, tieng_anh, general"
    )
    uses_neighbor: bool = Field(
        description="True nếu câu trả lời tham chiếu cần dùng thêm thông tin từ ĐOẠN LIỀN KỀ."
    )


_QA_SYSTEM = """Bạn là chuyên gia tạo bộ dữ liệu đánh giá RAG du lịch Đà Lạt.
Nhiệm vụ: từ ĐOẠN CHÍNH (và ĐOẠN LIỀN KỀ nếu có), viết 1 câu hỏi mà du khách thật sẽ hỏi và câu trả lời tham chiếu ngắn gọn.
Quy tắc:
- Câu hỏi phải TỰ ĐỦ NGHĨA (nêu rõ tên địa điểm/chủ đề ở Đà Lạt nếu đoạn văn nói về 1 nơi cụ thể, tránh hỏi "quán này ở đâu?").
- Không dùng từ "theo đoạn văn", "trong bài viết".
- Ưu tiên câu hỏi về chi tiết hữu ích (giá, giờ, địa chỉ, đường đi, món ngon, kinh nghiệm, thời điểm đẹp).
- Nếu đoạn văn là tiếng Anh thì viết câu hỏi & câu trả lời bằng tiếng Anh; nếu tiếng Việt thì viết bằng tiếng Việt."""


def _stratified_sample(df: pd.DataFrame, n: int, seed: int = 42) -> pd.DataFrame:
    rng = random.Random(seed)
    mask = (df["token_count"] >= 120) & (~df["heading_path"].fillna("").str.contains(_TOC_RE))
    cand = df[mask].copy()
    cand["primary_topic"] = cand["topics"].map(
        lambda t: str(t[0]) if (hasattr(t, "__len__") and len(t) > 0) else "other"
    )
    # Ưu tiên lấy tối đa ~3 bài tiếng Anh để kiểm tra cross-lingual / English RAG
    en_df = cand[cand["lang"] == "en"]
    vi_df = cand[cand["lang"] != "en"]

    chosen_ids: list[int] = []
    if not en_df.empty and n >= 10:
        en_idx = list(en_df.index)
        rng.shuffle(en_idx)
        chosen_ids.extend(en_idx[: min(3, len(en_idx))])

    # Phân tầng theo (source, primary_topic) vòng tròn (round-robin) và tối đa 1 chunk mỗi doc_id
    used_docs = set(df.loc[chosen_ids, "doc_id"].tolist())
    groups: dict[tuple[str, str], list[int]] = {}
    for idx, row in vi_df.iterrows():
        key = (str(row["source"]), str(row["primary_topic"]))
        groups.setdefault(key, []).append(idx)
    for idxs in groups.values():
        rng.shuffle(idxs)

    keys = sorted(groups.keys())
    rng.shuffle(keys)
    while len(chosen_ids) < n and keys:
        next_keys: list[tuple[str, str]] = []
        for k in keys:
            if len(chosen_ids) >= n:
                break
            bucket = groups[k]
            picked = False
            while bucket:
                cand_idx = bucket.pop()
                did = str(vi_df.loc[cand_idx, "doc_id"])
                if did not in used_docs:
                    chosen_ids.append(cand_idx)
                    used_docs.add(did)
                    picked = True
                    break
            if picked and bucket:
                next_keys.append(k)
        keys = next_keys
    return df.loc[chosen_ids]


def _generate_one_qa(client, prompt: str) -> _GeneratedQA:
    from google.genai import errors, types

    cfg = types.GenerateContentConfig(
        system_instruction=_QA_SYSTEM,
        response_mime_type="application/json",
        response_schema=_GeneratedQA,
        temperature=0.3,
    )
    models_order = [settings.gemini_fallback_model]
    if settings.gemini_model != settings.gemini_fallback_model:
        models_order.append(settings.gemini_model)

    last: Exception | None = None
    for model in models_order:
        for attempt in range(3):
            try:
                resp = client.models.generate_content(model=model, contents=prompt, config=cfg)
                return resp.parsed or _GeneratedQA.model_validate_json(resp.text)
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
    raise RuntimeError(f"Sinh QA thất bại: {last}")


def _safe_str(v) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    return str(v)


def build_golden_dataset(n_in_domain: int = 35, recreate: bool = False, seed: int = 42) -> list[EvalSample]:
    settings.ensure_dirs()
    out_path = settings.golden_eval_path
    if out_path.exists() and not recreate:
        existing = load_golden_dataset()
        logger.info("Golden dataset đã tồn tại ({} mẫu): {}", len(existing), out_path)
        return existing

    from google import genai
    from google.genai import types

    df = pd.read_parquet(settings.processed_dir / "chunks.parquet")
    # Map để tra nhanh chunk liền kề cùng doc_id và heading_path
    neighbor_map: dict[tuple[str, int], tuple[str, str, str]] = {}
    for cid, did, cidx, hp, txt in df[["chunk_id", "doc_id", "chunk_index", "heading_path", "text"]].itertuples(index=False):
        neighbor_map[(str(did), int(cidx))] = (str(cid), _safe_str(hp), _safe_str(txt))

    sampled = _stratified_sample(df, n=n_in_domain, seed=seed)
    client = genai.Client(api_key=settings.gemini_api_key, http_options=types.HttpOptions(timeout=60_000))

    samples: list[EvalSample] = []
    for num, (_, row) in enumerate(sampled.iterrows(), start=1):
        did = str(row["doc_id"])
        cid = str(row["chunk_id"])
        cidx = int(row["chunk_index"])
        hp = _safe_str(row["heading_path"])
        title = _safe_str(row["title"])
        source = _safe_str(row["source"])
        lang = _safe_str(row["lang"]) or "vi"
        main_txt = _safe_str(row["text"])

        nb_id: str | None = None
        nb_txt = ""
        nxt = neighbor_map.get((did, cidx + 1))
        if nxt and nxt[1] == hp:
            nb_id, _, nb_txt = nxt
        elif cidx > 0:
            prv = neighbor_map.get((did, cidx - 1))
            if prv and prv[1] == hp:
                nb_id, _, nb_txt = prv

        prompt = f"TIÊU ĐỀ BÀI: {title}\nMỤC: {hp}\n\nĐOẠN CHÍNH:\n{main_txt}"
        if nb_txt:
            prompt += f"\n\nĐOẠN LIỀN KỀ (cùng mục):\n{nb_txt[:1200]}"

        qa = _generate_one_qa(client, prompt)
        gold_chunks = [cid]
        if qa.uses_neighbor and nb_id:
            gold_chunks.append(nb_id)
        samples.append(
            EvalSample(
                qid=f"dl_{num:03d}",
                question=qa.question.strip(),
                reference_answer=qa.reference_answer.strip(),
                gold_chunk_ids=gold_chunks,
                gold_doc_ids=[did],
                category="tieng_anh" if lang == "en" else qa.category,
                lang=lang,
                is_unanswerable=False,
                source_meta={"source": source, "title": title, "doc_type": _safe_str(row["doc_type"])},
            )
        )
        if num % 5 == 0 or num == len(sampled):
            logger.info("build-dataset {}/{} in-domain", num, len(sampled))

    for idx, (q, cat) in enumerate(OUT_OF_SCOPE, start=1):
        samples.append(
            EvalSample(
                qid=f"oos_{idx:03d}",
                question=q,
                reference_answer="Không đủ thông tin trong dữ liệu du lịch Đà Lạt để trả lời.",
                gold_chunk_ids=[],
                gold_doc_ids=[],
                category=cat,
                lang="vi",
                is_unanswerable=True,
                source_meta={"source": "manual_oos"},
            )
        )

    out_path.write_text(
        "\n".join(s.model_dump_json() for s in samples) + "\n", encoding="utf8"
    )
    logger.info("Đã ghi {} mẫu ({} in-domain + {} out-of-scope) -> {}", len(samples), n_in_domain, len(OUT_OF_SCOPE), out_path)
    return samples


def load_golden_dataset() -> list[EvalSample]:
    p = settings.golden_eval_path
    if not p.exists():
        raise FileNotFoundError(f"Chưa có golden dataset tại {p}. Chạy `tripbot eval build-dataset` trước.")
    return [EvalSample.model_validate_json(line) for line in p.read_text(encoding="utf8").splitlines() if line.strip()]
