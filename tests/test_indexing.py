from datetime import UTC, datetime

from tripbot.chunking import build_contextual_header, chunk_document, split_markdown_sections
from tripbot.embed import BM25Vectorizer, tokenize_bm25
from tripbot.schemas import Document

NOW = datetime.now(UTC)


def _sample_doc(md: str) -> Document:
    return Document(
        doc_id="doc123",
        source="dalat_travel",
        url="https://dalat.travel/kokoro",
        title="Kokoro Café Đà Lạt",
        markdown=md,
        text_len=len(md),
        crawled_at=NOW,
        content_hash="abc",
        doc_type="review",
        topics=["ca_phe", "check_in"],
        place_ids=["osm:n1"],
    )


def test_split_markdown_sections_tracks_heading_hierarchy():
    md = "# Quán A\n\nGiới thiệu chung.\n\n## Không gian\n\nRộng rãi.\n\n## Giá cả\n\n40k."
    secs = split_markdown_sections(md)
    assert [hp for hp, _ in secs] == ["Quán A", "Quán A > Không gian", "Quán A > Giá cả"]


def test_chunk_document_adds_contextual_header_and_merges_short_chunks():
    md = "# Kokoro Café\n\nNgắn.\n\n## Trải nghiệm\n\n" + " ".join(["Cà phê ngon view rừng thông đẹp."] * 20)
    doc = _sample_doc(md)
    chunks = chunk_document(doc, max_tokens=150, overlap_tokens=20, min_tokens=40)
    assert len(chunks) >= 1
    assert chunks[0].contextual_text.startswith("[Tiêu đề: Kokoro Café Đà Lạt")
    assert "ca_phe" in chunks[0].contextual_text
    assert chunks[0].place_ids == ["osm:n1"]


def test_chunk_document_splits_long_section_with_overlap():
    long_sec = "# Lịch trình\n\n" + "\n\n".join(f"Đoạn số {i}: tham quan Đà Lạt buổi sáng rất mát." for i in range(40))
    doc = _sample_doc(long_sec)
    chunks = chunk_document(doc, max_tokens=120, overlap_tokens=25, min_tokens=30)
    assert len(chunks) >= 3
    assert all(c.token_count <= 130 for c in chunks)


def test_bm25_vectorizer_fits_and_scores_exact_terms():
    corpus = [
        "Quán cà phê Kokoro Café ở Đặng Thái Thân Đà Lạt",
        "Thác Datanla có máng trượt xuyên rừng thông",
        "Hồ Tuyền Lâm chèo thuyền kayak ngắm hoàng hôn ở Đà Lạt",
    ]
    bm25 = BM25Vectorizer().fit(corpus, min_df=1)
    assert "kokoro" in tokenize_bm25(corpus[0])
    q_idx, q_val = bm25.encode_query("Kokoro Café")
    d0_idx, d0_val = bm25.encode_doc(corpus[0])
    d1_idx, _ = bm25.encode_doc(corpus[1])
    assert set(q_idx) & set(d0_idx)
    assert not (set(q_idx) & set(d1_idx))
    assert len(q_val) == len(q_idx) and len(d0_val) == len(d0_idx)
    assert build_contextual_header(_sample_doc("x"), "Mục 1").startswith("[")


def test_hf_inference_embedder_l2_normalizes_and_fallback_mode(monkeypatch):
    import numpy as np

    from tripbot import embed, retrieval

    class _FakeHFClient:
        def feature_extraction(self, text: str, model: str):
            return [3.0, 4.0, 0.0, 0.0]

    e = embed.HFInferenceEmbedder.__new__(embed.HFInferenceEmbedder)
    e.model_name = "BAAI/bge-m3"
    e.client = _FakeHFClient()
    vecs = e.encode(["Đà Lạt"])
    assert vecs.shape == (1, 4)
    assert np.isclose(np.linalg.norm(vecs[0]), 1.0, atol=1e-5)

    monkeypatch.setattr(retrieval, "has_local_ml", lambda: False)
    assert retrieval.effective_retrieval_mode("auto") == "hybrid"
    assert retrieval.effective_retrieval_mode("rerank") == "hybrid"
