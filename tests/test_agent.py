import json

import duckdb
import pytest

from tripbot import agent
from tripbot.schemas import RetrievedChunk
from tripbot.tools import get_place_details, haversine_km, run_readonly_sql, search_places


@pytest.fixture()
def mem_db():
    con = duckdb.connect(":memory:")
    con.execute(
        """
        CREATE TABLE places (
            place_id VARCHAR, name VARCHAR, name_normalized VARCHAR, category VARCHAR,
            subcategory VARCHAR, lat DOUBLE, lon DOUBLE, address VARCHAR, ward VARCHAR,
            opening_hours VARCHAR, price_min_vnd DOUBLE, price_max_vnd DOUBLE,
            phone VARCHAR, website VARCHAR, mention_count BIGINT, confidence DOUBLE
        );
        CREATE TABLE documents (doc_id VARCHAR, title VARCHAR, url VARCHAR);
        CREATE TABLE mentions (doc_id VARCHAR, place_id VARCHAR, evidence_span VARCHAR);
        """
    )
    con.execute(
        """
        INSERT INTO places VALUES
        ('p1', 'Hồ Xuân Hương', 'xuan huong', 'nature', NULL, 11.9450, 108.4454, 'Trung tâm Đà Lạt', 'P1', NULL, NULL, NULL, NULL, NULL, 100, 0.9),
        ('p2', 'Cafe Gần Hồ', 'gan', 'cafe', NULL, 11.9470, 108.4470, '10 Trần Quốc Toản', 'P1', ?, 40000, 60000, NULL, NULL, 20, 0.9),
        ('p3', 'Cafe Xa Đóng Sớm', 'xa dong som', 'cafe', NULL, 12.0100, 108.5000, 'Ngoại ô', 'P12', ?, 80000, 100000, NULL, NULL, 10, 0.8)
        """,
        [
            json.dumps({"raw": "07:00 - 22:30", "open_time": "07:00", "close_time": "22:30"}),
            json.dumps({"raw": "07:00 - 18:00", "open_time": "07:00", "close_time": "18:00"}),
        ],
    )
    con.execute("INSERT INTO documents VALUES ('d1', 'Review Cafe', 'https://x/d1')")
    con.execute("INSERT INTO mentions VALUES ('d1', 'p2', 'Cafe Gần Hồ mở cửa tới 22:30.')")
    yield con
    con.close()


def test_haversine_km_known_distance():
    # 11.945 -> 11.947 khoảng ~0.28 km
    d = haversine_km(11.9450, 108.4454, 11.9470, 108.4470)
    assert 0.1 < d < 0.5
    assert haversine_km(11.9450, 108.4454, 11.9450, 108.4454) == 0.0


def test_run_readonly_sql_allows_select_and_blocks_writes(mem_db):
    rows = run_readonly_sql("SELECT name FROM places ORDER BY mention_count DESC", limit=2, con=mem_db)
    assert len(rows) == 2
    assert rows[0]["name"] == "Hồ Xuân Hương"
    for bad in ("DROP TABLE places", "DELETE FROM places", "ATTACH 'x.db'", "SELECT 1; SELECT 2"):
        with pytest.raises(ValueError):
            run_readonly_sql(bad, con=mem_db)


def test_search_places_filters_near_hours_and_price(mem_db):
    res = search_places(
        category="cafe",
        max_price_vnd=50000,
        open_after_hhmm="21:00",
        near_place="Hồ Xuân Hương",
        radius_km=2.0,
        con=mem_db,
    )
    assert len(res) == 1
    assert res[0]["name"] == "Cafe Gần Hồ"
    assert res[0]["distance_km"] is not None and res[0]["distance_km"] < 1.0

    det = get_place_details("Cafe Gần Hồ", con=mem_db)
    assert det is not None and len(det["mentions"]) == 1


def test_search_places_ranks_exact_name_above_address_match():
    con = duckdb.connect(":memory:")
    con.execute(
        """
        CREATE TABLE places (
            place_id VARCHAR, name VARCHAR, name_normalized VARCHAR, category VARCHAR,
            subcategory VARCHAR, lat DOUBLE, lon DOUBLE, address VARCHAR, ward VARCHAR,
            opening_hours VARCHAR, price_min_vnd DOUBLE, price_max_vnd DOUBLE,
            phone VARCHAR, website VARCHAR, mention_count BIGINT, confidence DOUBLE
        );
        INSERT INTO places VALUES
        ('p_addr', 'Biệt Thự Hằng Nga', 'hang nga', 'attraction', NULL, 11.9347, 108.4309, 'Gần Ga Đà Lạt', 'P10', NULL, NULL, NULL, NULL, NULL, 90, 0.9),
        ('p_ga', 'Ga Đà Lạt', 'ga', 'other', 'station', 11.9416, 108.4545, '01 Quang Trung', 'P10', NULL, NULL, NULL, NULL, NULL, 10, 0.9),
        ('p_cho', 'Chợ Đà Lạt', '', 'shopping', 'marketplace', 11.9418, 108.4371, 'Nguyễn Thị Minh Khai', 'P1', NULL, NULL, NULL, NULL, NULL, 30, 0.9);
        """
    )
    try:
        ga_hits = search_places(query="Ga Đà Lạt", require_coords=True, limit=2, con=con)
        assert ga_hits[0]["name"] == "Ga Đà Lạt"
        cho_hits = search_places(query="Chợ Đà Lạt", require_coords=True, limit=2, con=con)
        assert len(cho_hits) == 1 and cho_hits[0]["name"] == "Chợ Đà Lạt"
    finally:
        con.close()


class _FakeRetriever:
    def __init__(self, seq_scores: list[float]) -> None:
        self._scores = list(seq_scores)
        self.calls: list[tuple[str, str | None]] = []

    def search(self, query: str, mode: str = "rerank", k: int = 5, topic=None, source=None):
        self.calls.append((query, topic))
        sc = self._scores.pop(0) if self._scores else 0.9
        c = RetrievedChunk(
            chunk_id="c1",
            doc_id="d1",
            title="Quán thông",
            heading_path="Giới thiệu",
            url="https://x/d1",
            source="pystravel",
            text="Quán cà phê view rừng thông ở 45 Đặng Thái Thân.",
            contextual_text="[Tiêu đề: Quán thông]\nQuán cà phê view rừng thông ở 45 Đặng Thái Thân.",
            score_retrieval=0.5,
            score_rerank=sc,
            rank=1,
        )
        return [c], {"embed_ms": 1.0, "search_ms": 1.0, "rerank_ms": 1.0}

    def close(self) -> None:
        pass


def test_agent_react_refuse_multi_tool_and_self_correction(monkeypatch):
    # 1) Ngoài phạm vi -> 0 tool call, trả lời từ chối ngay ở bước 1
    monkeypatch.setattr(
        agent,
        "call_gemini_with_tools",
        lambda _sys, _contents, _tools: {
            "text": "Xin lỗi, TripBot chỉ có dữ liệu chuyên sâu về Đà Lạt / Lâm Đồng nên ngoài phạm vi.",
            "tool_calls": [],
            "model_content": None,
        },
    )
    out_refuse = agent.run_agent("Phú Quốc ăn hải sản ở đâu?")
    assert out_refuse["route"] == "refuse"
    assert "đà lạt" in out_refuse["answer"].lower()
    assert out_refuse["sql_results"] == []

    # 2) Multi-step & parallel tool calling ("Thời tiết hôm nay đi đâu chơi?"):
    #    Bước 1 gọi tool_get_weather -> Bước 2 gọi song song tool_search_places + tool_search_guides -> Bước 3 tổng hợp
    monkeypatch.setattr(
        agent,
        "get_dalat_weather",
        lambda days=3, start_date=None: [
            {
                "day": 1,
                "date": "2026-12-29",
                "weather_code": 63,
                "condition": "Mưa rào vừa",
                "temp_min_c": 13.0,
                "temp_max_c": 19.0,
                "rain_prob_pct": 80,
                "rain_mm": 8.5,
                "is_rainy": True,
                "advice": "Ưu tiên điểm trong nhà.",
                "source": "open-meteo",
            }
        ],
    )
    monkeypatch.setattr(
        agent,
        "search_places",
        lambda **kw: [{"place_id": "p_cf1", "name": "Horizon Coffee", "category": "cafe", "lat": 11.93, "lon": 108.45}],
    )
    turns_multi = [
        {
            "text": "",
            "tool_calls": [{"name": "tool_get_weather", "args": {"days": 1}}],
            "model_content": None,
        },
        {
            "text": "",
            "tool_calls": [
                {"name": "tool_search_places", "args": {"category": "cafe", "limit": 5}},
                {"name": "tool_search_guides", "args": {"query": "quán cà phê ngày mưa Đà Lạt"}},
            ],
            "model_content": None,
        },
        {
            "text": "Hôm nay mưa rào 80%, bạn nên ghé Horizon Coffee và quán view rừng thông [1].",
            "tool_calls": [],
            "model_content": None,
        },
    ]
    seen_contents: list[list] = []

    def fake_multi(_sys, contents, _tools):
        seen_contents.append(list(contents))
        return turns_multi.pop(0)

    monkeypatch.setattr(agent, "call_gemini_with_tools", fake_multi)
    fake_ret = _FakeRetriever([0.91])
    out_multi = agent.run_agent("Thời tiết hôm nay đi đâu chơi?", retriever=fake_ret)
    assert out_multi["route"] == "multi_tool"
    assert len(out_multi["sql_results"]) == 1 and out_multi["sql_results"][0]["name"] == "Horizon Coffee"
    assert len(out_multi["citations"]) == 1 and out_multi["citations"][0]["n"] == 1
    assert any("tool_get_weather" in s for s in out_multi["trace_steps"])
    assert any("tool_search_places" in s for s in out_multi["trace_steps"])
    assert any("tool_search_guides" in s for s in out_multi["trace_steps"])

    # 3) Corrective RAG tự sửa lỗi qua cảnh báo độ tin cậy thấp từ tool_search_guides
    turns_corr = [
        {
            "text": "",
            "tool_calls": [{"name": "tool_search_guides", "args": {"query": "quán thông", "topic": "ca_phe"}}],
            "model_content": None,
        },
        {
            "text": "",
            "tool_calls": [{"name": "tool_search_guides", "args": {"query": "quán cà phê view rừng thông yên tĩnh"}}],
            "model_content": None,
        },
        {
            "text": "Quán view rừng thông nằm ở 45 Đặng Thái Thân [2].",
            "tool_calls": [],
            "model_content": None,
        },
    ]
    tool_feedback_seen: list[str] = []

    def fake_corr(_sys, contents, _tools):
        for c in contents:
            for p in getattr(c, "parts", []) or []:
                fr = getattr(p, "function_response", None)
                if fr and isinstance(fr.response, dict):
                    tool_feedback_seen.append(str(fr.response.get("result") or ""))
        return turns_corr.pop(0)

    monkeypatch.setattr(agent, "call_gemini_with_tools", fake_corr)
    fake_ret_corr = _FakeRetriever([0.10, 0.92])
    out_corr = agent.run_agent("quán cà phê view rừng thông", retriever=fake_ret_corr)
    assert len(fake_ret_corr.calls) == 2
    assert fake_ret_corr.calls[0][1] == "ca_phe" and fake_ret_corr.calls[1][1] is None
    assert any("CẢNH BÁO ĐỘ TIN CẬY THẤP" in txt for txt in tool_feedback_seen)
    assert out_corr["rag_max_score"] == 0.92
    assert len(out_corr["citations"]) == 1 and out_corr["citations"][0]["n"] == 2

    # 4) Chặn vòng lặp vô hạn bằng max_tool_steps -> gọi finalize tổng hợp
    monkeypatch.setattr(
        agent,
        "call_gemini_with_tools",
        lambda _sys, _contents, _tools: {
            "text": "",
            "tool_calls": [{"name": "tool_get_weather", "args": {"days": 1}}],
            "model_content": None,
        },
    )
    monkeypatch.setattr(agent, "call_gemini_text", lambda _sys, _prompt: "Tổng hợp thời tiết Đà Lạt mưa rào.")
    g_capped = agent.build_agent_graph(max_tool_steps=2)
    final_capped = g_capped.invoke({"query": "Thời tiết hôm nay?", "history": []})
    assert final_capped["step_count"] == 3
    assert "mưa rào" in final_capped["answer"].lower()

    # 5) Tool Handoff: gọi tool_start_trip_planner -> kết thúc ngay trả tín hiệu bàn giao sang Planner
    monkeypatch.setattr(
        agent,
        "call_gemini_with_tools",
        lambda _sys, _contents, _tools: {
            "text": "",
            "tool_calls": [
                {"name": "tool_start_trip_planner", "args": {"trip_request": "Lập lịch 2 ngày Đà Lạt cho cặp đôi"}}
            ],
            "model_content": None,
        },
    )
    out_handoff = agent.run_agent("Lập lịch 2 ngày Đà Lạt cho cặp đôi")
    assert out_handoff["route"] == "plan"
    assert out_handoff["handoff_plan_request"] == "Lập lịch 2 ngày Đà Lạt cho cặp đôi"
    assert any("bàn giao sang Multi-Agent Planner" in s for s in out_handoff["trace_steps"])


def test_build_initial_contents_preserves_long_recent_itinerary():
    long_msg = "Ngày 1: A. " * 120 + "NGÀY 2: ĐI ĐỒI CHÈ CẦU ĐẤT"
    assert len(long_msg) > 1200
    contents = agent._build_initial_contents(
        "Điểm ở Ngày 2 mở cửa lúc mấy giờ?",
        [
            {"role": "user", "content": "X" * 900},
            {"role": "assistant", "content": "Y" * 900},
            {"role": "user", "content": "Lập lịch 2 ngày"},
            {"role": "assistant", "content": long_msg},
        ],
    )
    # Tin nhắn cũ nhất bị rút về 600 ký tự, còn lịch trình gần nhất giữ nguyên tới 3000 ký tự
    assert len(contents[0].parts[0].text) == 600
    assert "NGÀY 2: ĐI ĐỒI CHÈ CẦU ĐẤT" in contents[3].parts[0].text


def test_search_places_deduplicates_near_identical_places():
    con = duckdb.connect(":memory:")
    con.execute(
        """
        CREATE TABLE places (
            place_id VARCHAR, name VARCHAR, name_normalized VARCHAR, category VARCHAR,
            subcategory VARCHAR, lat DOUBLE, lon DOUBLE, address VARCHAR, ward VARCHAR,
            opening_hours VARCHAR, price_min_vnd DOUBLE, price_max_vnd DOUBLE,
            phone VARCHAR, website VARCHAR, mention_count BIGINT, confidence DOUBLE
        );
        INSERT INTO places VALUES
        ('p1', 'Lẩu Gà Lá É Tao Ngộ', 'lau ga la e tao ngo', 'restaurant', NULL, 11.9370, 108.4450, '5 Đường 3/4', 'P3', NULL, NULL, NULL, NULL, NULL, 50, 0.9),
        ('p2', 'Quán lẩu gà lá é Tao ngộ', 'quan lau ga la e tao ngo', 'restaurant', NULL, 11.9372, 108.4452, '5 Đường 3/4', 'P3', NULL, NULL, NULL, NULL, NULL, 12, 0.8),
        ('p3', 'Lẩu Gà Lá É Tao Ngộ', 'lau ga la e tao ngo', 'restaurant', NULL, 11.9520, 108.4310, '27B Hai Bà Trưng', 'P6', NULL, NULL, NULL, NULL, NULL, 8, 0.8),
        ('p4', 'Banh Trang Nuong', 'banh trang nuong', 'restaurant', NULL, 11.9420, 108.4380, '', 'P1', NULL, NULL, NULL, NULL, NULL, 20, 0.8),
        ('p5', 'Banh Trang Nuong', 'banh trang nuong', 'restaurant', NULL, 11.9421, 108.4381, '', 'P1', NULL, NULL, NULL, NULL, NULL, 15, 0.8),
        ('p6', 'Banh Trang Nuong', 'banh trang nuong', 'restaurant', NULL, 11.9500, 108.4600, '', 'P9', NULL, NULL, NULL, NULL, NULL, 5, 0.7);
        """
    )
    try:
        lau_hits = search_places(query="lẩu gà lá é", limit=10, con=con)
        # Giữ bản mention cao ở Đường 3/4 VÀ chi nhánh khác ở Hai Bà Trưng (> 0.25 km, khác địa chỉ), loại bản trùng tiền tố "Quán ..."
        assert [r["place_id"] for r in lau_hits] == ["p1", "p3"]

        btn_hits = search_places(query="bánh tráng nướng", limit=10, con=con)
        # Các dòng cùng tên "Banh Trang Nuong" và cùng địa chỉ rỗng "" bị khử trùng còn 1 bản tốt nhất
        assert [r["place_id"] for r in btn_hits] == ["p4"]
    finally:
        con.close()


def test_tool_get_place_details_registers_citations_and_sparse_hint(monkeypatch):
    monkeypatch.setattr(
        agent,
        "get_place_details",
        lambda _name: {
            "place_id": "p_ghn",
            "name": "GÓC HIÊN NHÀ - ĐÀ LẠT",
            "category": "cafe",
            "lat": 11.9425,
            "lon": 108.4510,
            "address": "Phạm Hồng Thái, Đà Lạt",
            "mentions": [
                {
                    "doc_id": "d_ghn",
                    "evidence_span": "Địa chỉ: Khu Quy Hoạch Phạm Hồng Thái, Phường 10, TP. Đà Lạt",
                    "title": "Du lịch Đà Lạt tháng 8",
                    "url": "https://pystravel.vn/tin/20041-kinh-nghiem-du-lich-da-lat-thang-8.html",
                }
            ],
        },
    )
    turns = [
        {
            "text": "",
            "tool_calls": [{"name": "tool_get_place_details", "args": {"name": "GÓC HIÊN NHÀ - ĐÀ LẠT"}}],
            "model_content": None,
        },
        {
            "text": "GÓC HIÊN NHÀ - ĐÀ LẠT nằm ở Phạm Hồng Thái [1].",
            "tool_calls": [],
            "model_content": None,
        },
    ]
    tool_outputs: list[str] = []

    def fake_turn(_sys, contents, _tools):
        for c in contents:
            for p in getattr(c, "parts", []) or []:
                fr = getattr(p, "function_response", None)
                if fr and isinstance(fr.response, dict):
                    tool_outputs.append(str(fr.response.get("result") or ""))
        return turns.pop(0)

    monkeypatch.setattr(agent, "call_gemini_with_tools", fake_turn)
    out = agent.run_agent("Xin bài review của quán số 5")
    assert len(out["citations"]) == 1
    assert out["citations"][0]["n"] == 1
    assert out["citations"][0]["url"] == "https://pystravel.vn/tin/20041-kinh-nghiem-du-lich-da-lat-thang-8.html"
    assert out["citations"][0]["source"] == "pystravel.vn"
    assert any("[1]" in txt and "tool_search_guides" in txt for txt in tool_outputs)
