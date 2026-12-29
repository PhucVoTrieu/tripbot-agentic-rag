"""Pipeline RAG end-to-end: (tuỳ chọn rewrite) -> truy xuất -> (tuỳ chọn Small-to-Big) -> context -> Gemini."""

from __future__ import annotations

import time
from collections.abc import Callable

from tripbot.config import settings
from tripbot.generate import build_context, extract_used_citations, generate_answer, rewrite_query
from tripbot.retrieval import ChunkWindowExpander, Retriever
from tripbot.schemas import RAGAnswer

NO_INFO_MSG = "Hiện không đủ thông tin trong dữ liệu du lịch Đà Lạt để trả lời câu hỏi này."


def answer(
    query: str,
    mode: str = "rerank",
    k: int = settings.rag_top_k,
    topic: str | None = None,
    source: str | None = None,
    retriever: Retriever | None = None,
    stream: bool = False,
    on_token: Callable[[str], None] | None = None,
    expand_window: bool = False,
    rewrite: bool = False,
    expander: ChunkWindowExpander | None = None,
) -> RAGAnswer:
    t_total = time.perf_counter()
    search_query = query
    rewrite_ms = 0.0
    if rewrite:
        t_rw = time.perf_counter()
        search_query, _rw_usage = rewrite_query(query)
        rewrite_ms = round((time.perf_counter() - t_rw) * 1000, 1)

    owns = retriever is None
    ret = retriever if retriever is not None else Retriever()
    try:
        chunks, timings = ret.search(search_query, mode=mode, k=k, topic=topic, source=source)
        if expand_window and chunks:
            exp = expander if expander is not None else ret.expander
            ctx_candidates = exp.expand(chunks)
        else:
            ctx_candidates = chunks
    finally:
        if owns:
            ret.close()

    if rewrite:
        timings["rewrite_ms"] = rewrite_ms

    if not chunks:
        timings["generate_ms"] = 0.0
        timings["total_ms"] = round((time.perf_counter() - t_total) * 1000, 1)
        if stream and on_token:
            on_token(NO_INFO_MSG)
        return RAGAnswer(
            query=query,
            mode=mode,
            model="none",
            answer=NO_INFO_MSG,
            citations=[],
            retrieved=[],
            timings_ms=timings,
            usage={},
        )

    context, all_citations, used_chunks = build_context(ctx_candidates)
    if not context.strip():
        timings["generate_ms"] = 0.0
        timings["total_ms"] = round((time.perf_counter() - t_total) * 1000, 1)
        return RAGAnswer(
            query=query,
            mode=mode,
            model="none",
            answer=NO_INFO_MSG,
            citations=[],
            retrieved=used_chunks,
            timings_ms=timings,
            usage={},
        )

    t_gen = time.perf_counter()
    text, model_used, usage = generate_answer(query, context, stream=stream, on_token=on_token)
    timings["generate_ms"] = round((time.perf_counter() - t_gen) * 1000, 1)
    timings["total_ms"] = round((time.perf_counter() - t_total) * 1000, 1)

    used_citations = extract_used_citations(text, all_citations)
    return RAGAnswer(
        query=query,
        mode=mode,
        model=model_used,
        answer=text,
        citations=used_citations,
        retrieved=chunks,
        timings_ms=timings,
        usage=usage,
    )
