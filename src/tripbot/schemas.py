"""Data contracts (Pydantic v2) cho toàn bộ pipeline Giai đoạn 2.

Mọi bản ghi phải qua các model này TRƯỚC KHI ghi ra đĩa => lỗi dữ liệu bị chặn sớm.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class DocType(StrEnum):
    guide = "guide"
    listicle = "listicle"
    review = "review"
    itinerary = "itinerary"
    tour = "tour"
    news = "news"
    place_page = "place_page"
    other = "other"


class PlaceCategory(StrEnum):
    attraction = "attraction"
    restaurant = "restaurant"
    cafe = "cafe"
    bar = "bar"
    lodging = "lodging"
    nature = "nature"
    shopping = "shopping"
    entertainment = "entertainment"
    religious = "religious"
    other = "other"


TOPICS = [
    "am_thuc", "ca_phe", "luu_tru", "tham_quan", "san_may", "cam_trai", "le_hoi",
    "di_chuyen", "check_in", "thien_nhien", "van_hoa_lich_su", "mua_sam", "tour", "kinh_nghiem",
]
AUDIENCES = ["gia_dinh", "cap_doi", "phuot", "ngan_sach_thap", "nhom_ban", "cao_cap", "chung"]


class RawPage(BaseModel):
    url: str
    source: str
    fetched_at: datetime
    status_code: int
    content_hash: str = ""
    raw_path: str = ""
    etag: str | None = None
    last_modified: str | None = None
    error: str | None = None


class Document(BaseModel):
    model_config = ConfigDict(use_enum_values=True)

    doc_id: str
    source: str
    url: str
    title: str
    markdown: str
    text_len: int
    lang: str = "vi"
    kind: str = "article"  # article | place_page | tour
    author: str | None = None
    published_at: datetime | None = None
    updated_at: datetime | None = None
    crawled_at: datetime
    content_hash: str
    duplicate_of: str | None = None
    # --- enrichment (LLM) ---
    summary: str | None = None
    doc_type: DocType | None = None
    topics: list[str] = Field(default_factory=list)
    audience: list[str] = Field(default_factory=list)
    season_relevance: list[str] = Field(default_factory=list)
    is_dalat_relevant: bool | None = None
    info_freshness_risk: str | None = None  # low | medium | high
    place_ids: list[str] = Field(default_factory=list)
    prompt_version: str | None = None
    enrich_model: str | None = None


class OpeningHours(BaseModel):
    raw: str | None = None
    open_time: str | None = None  # HH:MM
    close_time: str | None = None


class SourceRef(BaseModel):
    source: str
    ref: str  # osm id hoặc url
    fetched_at: datetime | None = None


class Place(BaseModel):
    model_config = ConfigDict(use_enum_values=True)

    place_id: str
    name: str
    name_normalized: str
    aliases: list[str] = Field(default_factory=list)
    category: PlaceCategory = PlaceCategory.other
    subcategory: str | None = None
    lat: float | None = None
    lon: float | None = None
    address: str | None = None
    ward: str | None = None
    district: str | None = None
    description: str | None = None
    opening_hours: OpeningHours | None = None
    price_min_vnd: int | None = None
    price_max_vnd: int | None = None
    phone: str | None = None
    website: str | None = None
    tags: list[str] = Field(default_factory=list)
    sources: list[SourceRef] = Field(default_factory=list)
    osm_id: str | None = None
    mention_count: int = 0
    confidence: float = 1.0


class PlaceMention(BaseModel):
    doc_id: str
    place_id: str
    mention_text: str
    evidence_span: str
    attrs: dict[str, str] = Field(default_factory=dict)
    match_score: float = 0.0
    match_method: str = "fuzzy"


class Chunk(BaseModel):
    """Đơn vị lập chỉ mục trong Qdrant (GĐ3): giữ ngữ cảnh heading + metadata từ GĐ2."""

    chunk_id: str
    doc_id: str
    chunk_index: int
    source: str
    url: str
    title: str
    heading_path: str = ""
    text: str
    contextual_text: str
    token_count: int
    doc_type: str | None = None
    topics: list[str] = Field(default_factory=list)
    audience: list[str] = Field(default_factory=list)
    season_relevance: list[str] = Field(default_factory=list)
    lang: str = "vi"
    place_ids: list[str] = Field(default_factory=list)
    info_freshness_risk: str | None = None
    published_ts: int | None = None


class RetrievedChunk(BaseModel):
    """Một chunk sau truy xuất (naive/hybrid/rerank) kèm điểm và thứ hạng."""

    chunk_id: str
    doc_id: str
    title: str
    heading_path: str = ""
    url: str
    source: str
    text: str
    contextual_text: str
    topics: list[str] = Field(default_factory=list)
    info_freshness_risk: str | None = None
    published_ts: int | None = None
    score_retrieval: float
    score_rerank: float | None = None
    rank: int


class Citation(BaseModel):
    """Nguồn trích dẫn đánh số [n] gắn với câu trả lời RAG."""

    n: int
    title: str
    url: str
    source: str


class RAGAnswer(BaseModel):
    """Kết quả đầy đủ của một lượt hỏi-đáp RAG."""

    query: str
    mode: str
    model: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    retrieved: list[RetrievedChunk] = Field(default_factory=list)
    timings_ms: dict[str, float] = Field(default_factory=dict)
    usage: dict[str, int] = Field(default_factory=dict)


# ------------------------- Gemini structured-output schemas -------------------------


class ExtractedPlace(BaseModel):
    name: str = Field(description="Tên riêng của địa điểm đúng như trong bài (quán, khách sạn, thác, chùa...).")
    category: PlaceCategory = Field(description="Loại địa điểm.")
    address: str | None = Field(default=None, description="Địa chỉ nếu bài nêu rõ, ngược lại null.")
    price_text: str | None = Field(default=None, description="Giá/khoảng giá nếu bài nêu, ví dụ '50.000-80.000đ'.")
    opening_hours_text: str | None = Field(default=None, description="Giờ mở cửa nếu bài nêu.")
    highlight: str | None = Field(default=None, description="Điểm nổi bật ngắn gọn (<= 20 từ).")
    evidence_span: str = Field(
        description="Câu/đoạn NGUYÊN VĂN, copy y hệt từ bài, chứng minh địa điểm này được nhắc (<= 200 ký tự)."
    )


class DocEnrichment(BaseModel):
    is_dalat_relevant: bool = Field(description="Bài có chủ yếu nói về du lịch Đà Lạt/Lâm Đồng không.")
    doc_type: DocType
    summary: str = Field(description="Tóm tắt 2-3 câu tiếng Việt, chỉ dựa trên bài.")
    topics: list[str] = Field(description=f"Chọn từ: {TOPICS}")
    audience: list[str] = Field(description=f"Chọn từ: {AUDIENCES}")
    season_relevance: list[str] = Field(
        description="Mùa/tháng phù hợp nếu bài nêu (vd 'mua_kho', 'mua_mua', 'thang_12', 'quanh_nam')."
    )
    info_freshness_risk: str = Field(
        description="low | medium | high: nguy cơ thông tin (giá, giờ, địa chỉ) đã lỗi thời."
    )
    places: list[ExtractedPlace] = Field(description="Các địa điểm cụ thể được nhắc trong bài (tối đa 25).")


# ------------------------- Giai đoạn 5: Query Rewriting & Evaluation -------------------------


class RewrittenQuery(BaseModel):
    rewritten: str = Field(
        description="Câu truy vấn tìm kiếm rõ ràng, đầy đủ ý nghĩa, giữ nguyên ngôn ngữ gốc; không tự thêm 'Đà Lạt' nếu câu hỏi nói về địa điểm khác."
    )


class EvalSample(BaseModel):
    qid: str
    question: str
    reference_answer: str
    gold_chunk_ids: list[str] = Field(default_factory=list)
    gold_doc_ids: list[str] = Field(default_factory=list)
    category: str = "general"
    lang: str = "vi"
    is_unanswerable: bool = False
    source_meta: dict[str, str] = Field(default_factory=dict)


class JudgeVerdict(BaseModel):
    total_claims: int = Field(
        ge=0, description="Tổng số mệnh đề thông tin cụ thể trong câu trả lời."
    )
    supported_claims: int = Field(
        ge=0, description="Số mệnh đề được hỗ trợ trực tiếp bởi ngữ cảnh (<= total_claims)."
    )
    answer_relevancy: float = Field(
        ge=0.0, le=1.0, description="Mức độ câu trả lời đi đúng trọng tâm câu hỏi (0..1)."
    )
    answer_correctness: float = Field(
        ge=0.0, le=1.0, description="Mức độ khớp về ý chính/số liệu với câu trả lời tham chiếu (0..1)."
    )
    total_contexts: int = Field(
        ge=0, description="Tổng số đoạn ngữ cảnh được cung cấp."
    )
    relevant_contexts: int = Field(
        ge=0, description="Số đoạn ngữ cảnh thực sự hữu ích để trả lời câu hỏi (<= total_contexts)."
    )
    refused_correctly: bool = Field(
        description="True nếu câu hỏi không thể trả lời từ ngữ cảnh và hệ thống đã từ chối/nói rõ thiếu thông tin."
    )
    reason: str = Field(description="1 câu ngắn gọn tiếng Việt giải thích đánh giá.")


class EvalItemResult(BaseModel):
    qid: str
    config: str
    question: str
    is_unanswerable: bool = False
    rewritten_query: str | None = None
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    retrieved_doc_ids: list[str] = Field(default_factory=list)
    chunk_hit: float = 0.0
    chunk_recall: float = 0.0
    chunk_mrr: float = 0.0
    chunk_ndcg: float = 0.0
    doc_hit: float = 0.0
    doc_mrr: float = 0.0
    timings_ms: dict[str, float] = Field(default_factory=dict)
    answer: str | None = None
    citation_count: int = 0
    faithfulness: float | None = None
    answer_relevancy: float | None = None
    answer_correctness: float | None = None
    context_relevance: float | None = None
    refused_correctly: bool | None = None
    judge_reason: str | None = None
