from tripbot import rag
from tripbot.generate import build_context, build_user_prompt, extract_used_citations
from tripbot.schemas import Citation, RetrievedChunk


def _chunk(
    cid: str,
    doc_id: str,
    text: str,
    title: str = "Bài mẫu",
    freshness: str | None = None,
    rank: int = 1,
    score: float = 0.8,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        doc_id=doc_id,
        title=title,
        heading_path="Mục 1",
        url=f"https://example.com/{doc_id}",
        source="dalat_travel",
        text=text,
        contextual_text=f"[Tiêu đề: {title}]\n{text}",
        topics=["ca_phe"],
        info_freshness_risk=freshness,
        published_ts=1735689600,
        score_retrieval=score,
        score_rerank=score,
        rank=rank,
    )


def test_build_context_respects_max_per_doc_and_freshness_warning():
    chunks = [
        _chunk("c1", "d1", "Đoạn 1 của doc 1", title="Quán A", freshness="high", rank=1),
        _chunk("c2", "d1", "Đoạn 2 của doc 1", title="Quán A", rank=2),
        _chunk("c3", "d1", "Đoạn 3 bị bỏ vì vượt max_per_doc", title="Quán A", rank=3),
        _chunk("c4", "d2", "Đoạn 1 của doc 2", title="Quán B", rank=4),
    ]
    ctx, cites, used = build_context(chunks, max_tokens=2000, max_per_doc=2)
    assert [c.chunk_id for c in used] == ["c1", "c2", "c4"]
    assert [c.n for c in cites] == [1, 2, 3]
    assert "[1] Tiêu đề: Quán A" in ctx
    assert "[3] Tiêu đề: Quán B" in ctx
    assert "nguy cơ lỗi thời" in ctx
    assert "Đoạn 3 bị bỏ" not in ctx


def test_build_context_respects_token_budget():
    long_text = " ".join(["Đà Lạt có nhiều quán cà phê view rừng thông rất đẹp."] * 40)
    chunks = [
        _chunk("c1", "d1", long_text, rank=1),
        _chunk("c2", "d2", long_text, rank=2),
        _chunk("c3", "d3", long_text, rank=3),
    ]
    ctx, cites, used = build_context(chunks, max_tokens=600, max_per_doc=2)
    assert len(used) == 1
    assert len(cites) == 1
    assert "[1]" in ctx and "[2]" not in ctx


def test_extract_used_citations_filters_and_dedupes():
    cites = [
        Citation(n=1, title="A", url="https://a", source="s1"),
        Citation(n=2, title="B", url="https://b", source="s2"),
        Citation(n=3, title="C", url="https://c", source="s3"),
        Citation(n=4, title="D", url="https://d", source="s4"),
        Citation(n=6, title="F", url="https://f", source="s6"),
    ]
    used = extract_used_citations(
        "Ý một [3], ý hai [1], gộp [3, 4, 6] và [1, 2], lặp lại [4], nguồn không tồn tại [9].",
        cites,
    )
    assert [c.n for c in used] == [3, 1, 4, 6, 2]


def test_build_user_prompt_contains_query_and_context():
    p = build_user_prompt("Kokoro ở đâu?", "[1] Kokoro ở 45 Đặng Thái Thân")
    assert "Kokoro ở đâu?" in p
    assert "[1] Kokoro ở 45 Đặng Thái Thân" in p


class _FakeRetriever:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self._chunks = chunks

    def search(self, query: str, mode: str = "rerank", k: int = 5, topic=None, source=None):
        return self._chunks[:k], {"embed_ms": 1.0, "search_ms": 2.0, "rerank_ms": 3.0}

    def close(self) -> None:
        pass


def test_rag_answer_returns_only_used_citations(monkeypatch):
    fake_chunks = [
        _chunk("c1", "d1", "Kokoro Café nằm ở 45 Đặng Thái Thân.", title="Kokoro Café", rank=1),
        _chunk("c2", "d2", "Thác Datanla có máng trượt.", title="Thác Datanla", rank=2),
    ]

    def fake_gen(query, context, stream=False, on_token=None):
        return "Kokoro Café ở 45 Đặng Thái Thân [1].", "fake-gemini", {"in": 100, "out": 20}

    monkeypatch.setattr(rag, "generate_answer", fake_gen)
    res = rag.answer("Kokoro ở đâu?", retriever=_FakeRetriever(fake_chunks))
    assert res.model == "fake-gemini"
    assert [c.n for c in res.citations] == [1]
    assert res.citations[0].title == "Kokoro Café"
    assert res.usage == {"in": 100, "out": 20}
    assert "generate_ms" in res.timings_ms and "total_ms" in res.timings_ms


def test_rag_answer_skips_generator_when_no_chunks(monkeypatch):
    called = False

    def fail_gen(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("Không được gọi generator khi không có chunk")

    monkeypatch.setattr(rag, "generate_answer", fail_gen)
    res = rag.answer("câu hỏi bất kỳ", retriever=_FakeRetriever([]))
    assert not called
    assert res.model == "none"
    assert res.citations == []
    assert "không đủ thông tin" in res.answer.lower()
