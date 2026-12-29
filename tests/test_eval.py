import math

from tripbot import rag
from tripbot.eval_judge import compute_context_relevance, compute_faithfulness
from tripbot.eval_metrics import dedupe_doc_ids, hit_at_k, mrr_at_k, ndcg_at_k, percentile, recall_at_k
from tripbot.retrieval import ChunkWindowExpander
from tripbot.schemas import JudgeVerdict, RetrievedChunk


def _chunk(cid: str, doc_id: str, hp: str, text: str, rank: int = 1) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        doc_id=doc_id,
        title="Bài mẫu",
        heading_path=hp,
        url=f"https://example.com/{doc_id}",
        source="dalat_travel",
        text=text,
        contextual_text=f"[Tiêu đề: Bài mẫu | Mục: {hp}]\n{text}",
        score_retrieval=0.8,
        score_rerank=0.8,
        rank=rank,
    )


def test_retrieval_metrics_exact_values():
    ret = ["a", "b", "c", "d", "e"]
    gold = ["b", "d"]
    assert hit_at_k(ret, gold, 5) == 1.0
    assert hit_at_k(ret, gold, 1) == 0.0
    assert recall_at_k(ret, gold, 5) == 1.0
    assert recall_at_k(ret, gold, 2) == 0.5
    assert mrr_at_k(ret, gold, 5) == 0.5  # 'b' ở rank 2
    expected_dcg = (1.0 / math.log2(3)) + (1.0 / math.log2(5))
    expected_idcg = (1.0 / math.log2(2)) + (1.0 / math.log2(3))
    assert math.isclose(ndcg_at_k(ret, gold, 5), expected_dcg / expected_idcg, rel_tol=1e-6)
    assert hit_at_k(ret, [], 5) == 0.0
    assert ndcg_at_k(ret, [], 5) == 0.0


def test_dedupe_doc_ids_and_percentile():
    assert dedupe_doc_ids(["d1", "d2", "d1", "d3", "d2"]) == ["d1", "d2", "d3"]
    assert percentile([10, 20, 30, 40], 50) == 25.0
    assert percentile([10, 20, 30, 40], 0) == 10.0
    assert percentile([10, 20, 30, 40], 100) == 40.0
    assert percentile([], 95) == 0.0


def test_chunk_window_expander_respects_heading_and_dedupes():
    idx_map = {
        ("d1", 0): ("Khác mục", "Đoạn 0 khác mục"),
        ("d1", 1): ("Mục A", "Đoạn 1"),
        ("d1", 2): ("Mục A", "Đoạn 2"),
        ("d1", 3): ("Mục A", "Đoạn 3"),
        ("d2", 0): ("Mục A", "Doc khác"),
    }
    id_to_idx = {"c1": 1, "c2": 2, "c3": 3}
    exp = ChunkWindowExpander(idx_map, id_to_idx)

    # Đơn lẻ c2 -> lấy [1, 2, 3], KHÔNG lấy đoạn 0 khác mục hay d2
    expanded_one = exp.expand([_chunk("c2", "d1", "Mục A", "Đoạn 2")])
    assert len(expanded_one) == 1
    assert expanded_one[0].text == "Đoạn 1\n\nĐoạn 2\n\nĐoạn 3"

    # Hai chunk kề nhau cùng top-k -> không lặp nội dung
    expanded_two = exp.expand([
        _chunk("c1", "d1", "Mục A", "Đoạn 1", rank=1),
        _chunk("c2", "d1", "Mục A", "Đoạn 2", rank=2),
    ])
    joined = "\n".join(c.text for c in expanded_two)
    assert joined.count("Đoạn 1") == 1
    assert joined.count("Đoạn 2") == 1
    assert joined.count("Đoạn 3") == 1
    assert "Khác mục" not in joined
    assert "Doc khác" not in joined


def test_judge_edge_cases():
    v_refuse = JudgeVerdict(
        total_claims=0,
        supported_claims=0,
        answer_relevancy=1.0,
        answer_correctness=1.0,
        total_contexts=0,
        relevant_contexts=0,
        refused_correctly=True,
        reason="Từ chối đúng.",
    )
    assert compute_faithfulness(v_refuse, is_unanswerable=True) == 1.0
    assert compute_faithfulness(v_refuse, is_unanswerable=False) == 0.0
    assert compute_context_relevance(v_refuse) == 0.0

    v_partial = JudgeVerdict(
        total_claims=4,
        supported_claims=3,
        answer_relevancy=0.9,
        answer_correctness=0.8,
        total_contexts=5,
        relevant_contexts=2,
        refused_correctly=False,
        reason="Thiếu 1 nguồn.",
    )
    assert compute_faithfulness(v_partial, is_unanswerable=False) == 0.75
    assert compute_context_relevance(v_partial) == 0.4


class _FakeRetriever:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self._chunks = chunks
        self.seen_queries: list[str] = []

    def search(self, query: str, mode: str = "rerank", k: int = 5, topic=None, source=None):
        self.seen_queries.append(query)
        return self._chunks[:k], {"embed_ms": 1.0, "search_ms": 2.0, "rerank_ms": 3.0}

    def close(self) -> None:
        pass


def test_rag_answer_with_rewrite_and_expand_window(monkeypatch):
    c1 = _chunk("c1", "d1", "Giá vé", "Vé vào cổng 30k.", rank=1)
    fake_ret = _FakeRetriever([c1])
    fake_exp = ChunkWindowExpander(
        {("d1", 0): ("Giá vé", "Vé vào cổng 30k."), ("d1", 1): ("Giá vé", "Máng trượt 80k.")},
        {"c1": 0},
    )
    seen_ctx = ""

    monkeypatch.setattr(rag, "rewrite_query", lambda q: ("giá vé thác Datanla Đà Lạt", {"in": 10, "out": 8}))

    def fake_gen(query, context, stream=False, on_token=None):
        nonlocal seen_ctx
        seen_ctx = context
        return "Vé vào cổng 30k, máng trượt 80k [1].", "fake-gemini", {"in": 50, "out": 15}

    monkeypatch.setattr(rag, "generate_answer", fake_gen)
    res = rag.answer(
        "datanla vé bao nhiêu",
        retriever=fake_ret,
        rewrite=True,
        expand_window=True,
        expander=fake_exp,
    )
    assert fake_ret.seen_queries == ["giá vé thác Datanla Đà Lạt"]
    assert "Máng trượt 80k." in seen_ctx
    assert "rewrite_ms" in res.timings_ms
    assert [c.n for c in res.citations] == [1]
    # Đảm bảo không làm đột biến chunk gốc trả về
    assert res.retrieved[0].text == "Vé vào cổng 30k."
