"""Structure-aware Markdown Chunking + Contextual Prefix (Giai đoạn 3).

Nguyên lý:
1. Không cắt mù quáng theo ký tự: tách theo heading Markdown (`#`, `##`, `###`...) và giữ `heading_path`.
2. Nếu một section vượt `max_tokens`, tách theo đoạn (`\n\n`) hoặc câu, giữ `overlap_tokens` giữa các chunk.
3. Gộp các đoạn quá ngắn (`< min_tokens`) vào chunk liền kề trong cùng tài liệu để tránh chunk cụt ngữ nghĩa.
4. Gắn Contextual Header (tiêu đề bài, nguồn, loại bài, chủ đề, đường dẫn heading) vào `contextual_text`
   dùng để embed, trong khi `text` giữ nguyên văn sạch để hiển thị/trích dẫn.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable

import pandas as pd
import tiktoken
from loguru import logger

from tripbot.config import settings
from tripbot.schemas import Chunk, Document

_HEADING = re.compile(r"^(#{1,6})\s+(.+)$")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")

# Tokenizer cl100k_base chỉ dùng làm thước đo độ dài ổn định, không phụ thuộc tải model nặng khi chunking.
_ENC = tiktoken.get_encoding("cl100k_base")


def default_token_len(text: str) -> int:
    return len(_ENC.encode(text))


def split_markdown_sections(md: str, fallback_title: str = "") -> list[tuple[str, str]]:
    """Tách Markdown thành list (heading_path, section_body)."""
    stack: list[tuple[int, str]] = []
    sections: list[tuple[str, str]] = []
    buf: list[str] = []

    def flush() -> None:
        body = "\n".join(buf).strip()
        if body:
            hp = " > ".join(h for _, h in stack) or fallback_title
            sections.append((hp, body))
        buf.clear()

    for line in md.splitlines():
        m = _HEADING.match(line.strip())
        if m:
            flush()
            level = len(m.group(1))
            title = m.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
        else:
            buf.append(line)
    flush()
    return sections


def _split_long_block(
    text: str, max_tokens: int, overlap_tokens: int, count_fn: Callable[[str], int]
) -> list[str]:
    """Chia đoạn dài theo ranh giới đoạn văn (\n\n) rồi mới tới câu, giữ overlap."""
    if count_fn(text) <= max_tokens:
        return [text]

    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    units: list[str] = []
    for p in paras:
        if count_fn(p) <= max_tokens:
            units.append(p)
        else:
            # Nếu một đoạn văn vẫn quá dài (và không phải bảng Markdown), tách theo câu
            if p.startswith("|"):
                units.extend(ln for ln in p.splitlines() if ln.strip())
            else:
                units.extend(s.strip() for s in _SENT_SPLIT.split(p) if s.strip())

    chunks: list[str] = []
    cur: list[str] = []
    cur_tok = 0
    for u in units:
        ut = count_fn(u)
        if cur and cur_tok + ut > max_tokens:
            chunks.append("\n\n".join(cur))
            # giữ lại phần đuôi làm overlap
            ov: list[str] = []
            ov_tok = 0
            for prev in reversed(cur):
                pt = count_fn(prev)
                if ov_tok + pt > overlap_tokens:
                    break
                ov.insert(0, prev)
                ov_tok += pt
            cur = ov
            cur_tok = ov_tok
        cur.append(u)
        cur_tok += ut
    if cur:
        chunks.append("\n\n".join(cur))
    return chunks


def build_contextual_header(doc: Document, heading_path: str) -> str:
    parts = [f"Tiêu đề: {doc.title}"]
    if heading_path and heading_path != doc.title:
        parts.append(f"Mục: {heading_path}")
    if doc.doc_type:
        parts.append(f"Loại: {doc.doc_type}")
    if doc.topics:
        parts.append(f"Chủ đề: {', '.join(doc.topics[:4])}")
    parts.append(f"Nguồn: {doc.source}")
    return "[" + " | ".join(parts) + "]"


def chunk_document(
    doc: Document,
    max_tokens: int = settings.chunk_max_tokens,
    overlap_tokens: int = settings.chunk_overlap_tokens,
    min_tokens: int = settings.chunk_min_tokens,
    count_fn: Callable[[str], int] = default_token_len,
) -> list[Chunk]:
    sections = split_markdown_sections(doc.markdown, fallback_title=doc.title)
    raw_pieces: list[tuple[str, str]] = []
    for hp, body in sections:
        for piece in _split_long_block(body, max_tokens, overlap_tokens, count_fn):
            raw_pieces.append((hp, piece))

    # Gộp piece quá ngắn (< min_tokens) vào piece liền kề nếu tổng vẫn <= max_tokens
    merged: list[tuple[str, str]] = []
    for hp, piece in raw_pieces:
        if merged and count_fn(piece) < min_tokens:
            prev_hp, prev_body = merged[-1]
            cand = prev_body + "\n\n" + piece
            if count_fn(cand) <= max_tokens:
                merged[-1] = (prev_hp, cand)
                continue
        merged.append((hp, piece))

    pub_ts = int(doc.published_at.timestamp()) if doc.published_at else None
    out: list[Chunk] = []
    for idx, (hp, body) in enumerate(merged):
        header = build_contextual_header(doc, hp)
        ctx_text = f"{header}\n{body}"
        cid = hashlib.sha1(f"{doc.doc_id}:{idx}".encode()).hexdigest()[:24]
        out.append(
            Chunk(
                chunk_id=cid,
                doc_id=doc.doc_id,
                chunk_index=idx,
                source=doc.source,
                url=doc.url,
                title=doc.title,
                heading_path=hp,
                text=body,
                contextual_text=ctx_text,
                token_count=count_fn(body),
                doc_type=str(doc.doc_type) if doc.doc_type else None,
                topics=list(doc.topics),
                audience=list(doc.audience),
                season_relevance=list(doc.season_relevance),
                lang=doc.lang,
                place_ids=list(doc.place_ids),
                info_freshness_risk=doc.info_freshness_risk,
                published_ts=pub_ts,
            )
        )
    return out


def chunk_all() -> list[Chunk]:
    df = pd.read_parquet(settings.processed_dir / "documents.parquet")
    chunks: list[Chunk] = []
    for rec in df.to_dict("records"):
        for k, v in list(rec.items()):
            if hasattr(v, "tolist"):
                rec[k] = v.tolist()
            elif v != v or v is None:
                rec[k] = None
            elif hasattr(v, "isoformat"):
                rec[k] = v.isoformat()
        doc = Document.model_validate(rec)
        chunks.extend(chunk_document(doc))

    out_df = pd.DataFrame([c.model_dump(mode="json") for c in chunks])
    out_path = settings.processed_dir / "chunks.parquet"
    out_df.to_parquet(out_path, index=False)
    avg_tok = round(out_df["token_count"].mean(), 1) if not out_df.empty else 0
    logger.info("chunk: {} documents -> {} chunks (TB {} tokens/chunk) -> {}", len(df), len(chunks), avg_tok, out_path)
    return chunks
