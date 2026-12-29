from langgraph.checkpoint.memory import MemorySaver

from tripbot import planner
from tripbot.schemas import RetrievedChunk


def _poi(pid: str, name: str, lat: float, lon: float, cat: str = "attraction", mentions: int = 10) -> dict:
    return {
        "place_id": pid,
        "name": name,
        "category": cat,
        "lat": lat,
        "lon": lon,
        "address": f"Đường {pid}",
        "opening_hours": "07:00 - 18:00",
        "price_min_vnd": 30000,
        "mention_count": mentions,
    }


def test_optimize_routes_separates_opposite_corridors_and_filters_resorts():
    pois = [
        _poi("p_linhan", "Linh Ẩn Tự", 11.8244, 108.3336, "religious", 40),
        _poi("p_caudat", "Cầu Đất Farm Cafe", 11.8847, 108.5633, "cafe", 50),
        _poi("p_linhphuoc", "Chùa Linh Phước", 11.9442, 108.4995, "religious", 89),
        _poi("p_tuyenlam", "Hồ Tuyền Lâm", 11.8996, 108.4373, "nature", 155),
        _poi("p_terracotta", "Terracotta Hotel & Resort", 11.8951, 108.4374, "entertainment", 99),
        _poi("p_xuanhuong", "Hồ Xuân Hương", 11.9450, 108.4454, "nature", 200),
        _poi("p_vuonhoa", "Vườn hoa thành phố Đà Lạt", 11.9503, 108.4499, "attraction", 150),
        _poi("p_chodem", "Chợ đêm Đà Lạt", 11.9418, 108.4371, "shopping", 60),
    ]
    clusters = planner.optimize_routes_by_day(pois, days=2, pace="vừa phải")
    assert len(clusters) == 2

    all_ids = [p["place_id"] for c in clusters for p in c["pois"]]
    # Không trùng lặp & đã lọc resort khỏi điểm tham quan
    assert len(all_ids) == len(set(all_ids))
    assert "p_terracotta" not in all_ids

    # Không bao giờ gộp 2 cung ngoại ô ngược hướng (Nam Ban vs Cầu Đất) vào cùng 1 ngày
    for c in clusters:
        day_ids = {p["place_id"] for p in c["pois"]}
        assert not ({"p_linhan", "p_caudat"}.issubset(day_ids))
        assert len(c["pois"]) <= 4
        assert c["est_distance_km"] >= 0

    # Ngày có Cầu Đất (ngoại ô xa 14.5 km) phải bắt đầu từ điểm xa nhất quay dần về trung tâm
    for c in clusters:
        ids = [p["place_id"] for p in c["pois"]]
        if "p_caudat" in ids:
            assert ids[0] == "p_caudat"


def test_optimize_routes_assigns_rainy_day_to_center_indoor():
    pois = [
        _poi("p_caudat", "Đồi chè Cầu Đất", 11.8778, 108.5603, "attraction", 80),
        _poi("p_linhphuoc", "Chùa Linh Phước", 11.9442, 108.4995, "religious", 70),
        _poi("p_cafe_c1", "Cafe Phố", 11.9440, 108.4430, "cafe", 40),
        _poi("p_cho", "Chợ Đà Lạt", 11.9418, 108.4371, "shopping", 50),
        _poi("p_domaine", "Nhà thờ Domaine de Marie", 11.9497, 108.4301, "religious", 60),
        _poi("p_xh", "Hồ Xuân Hương", 11.9450, 108.4454, "nature", 200),
    ]
    weather_days = [
        {
            "day": 1,
            "date": "2026-12-28",
            "condition": "Mưa rào vừa",
            "temp_min_c": 13.0,
            "temp_max_c": 19.0,
            "rain_prob_pct": 85,
            "rain_mm": 12.0,
            "is_rainy": True,
            "advice": "Ưu tiên trong nhà.",
        },
        {
            "day": 2,
            "date": "2026-12-29",
            "condition": "Trời quang",
            "temp_min_c": 12.0,
            "temp_max_c": 23.0,
            "rain_prob_pct": 10,
            "rain_mm": 0.0,
            "is_rainy": False,
            "advice": "Đi ngoài trời đẹp.",
        },
    ]
    clusters = planner.optimize_routes_by_day(pois, days=2, weather_days=weather_days, pace="nhẹ nhàng")
    # Ngày 1 mưa -> trung tâm & ưu tiên điểm trong nhà (cafe/religious/shopping đứng trước nature)
    assert clusters[0]["corridor"] == "trung_tam"
    assert all(planner.is_indoor_friendly(p) for p in clusters[0]["pois"])
    # Ngày 2 tạnh ráo -> cung Đông ngoại ô Cầu Đất
    assert clusters[1]["corridor"] == "dong_cau_dat"


def test_validate_itinerary_text():
    good = "## Ngày 1\n" + "Sáng đi Hồ Xuân Hương. " * 10 + "\n## Ngày 2\n" + "Sáng đi Thác Datanla. " * 10
    assert planner.validate_itinerary_text(good, days=2) == []
    assert any("Ngày 2" in x for x in planner.validate_itinerary_text("## Ngày 1\n" + "x" * 200, days=2))


class _FakeRetriever:
    def search(self, query: str, mode: str = "rerank", k: int = 5, topic=None, source=None):
        c = RetrievedChunk(
            chunk_id="c1",
            doc_id="d1",
            title="Cẩm nang Đà Lạt",
            heading_path="Lịch trình",
            url="https://x/d1",
            source="pystravel",
            text="Nên đi săn mây từ 5h sáng ở Đồi chè Cầu Đất.",
            contextual_text="[Tiêu đề: Cẩm nang]\nNên đi săn mây từ 5h sáng ở Đồi chè Cầu Đất.",
            score_retrieval=0.8,
            score_rerank=0.9,
            rank=1,
        )
        return [c], {"embed_ms": 1.0, "search_ms": 1.0, "rerank_ms": 1.0}

    def close(self) -> None:
        pass


def test_planner_hitl_revise_then_approve(monkeypatch):
    cp = MemorySaver()
    monkeypatch.setattr(
        planner,
        "get_dalat_weather",
        lambda days=3, start_date=None: [
            {
                "day": d,
                "date": f"2026-12-2{7 + d}",
                "weather_code": 0,
                "condition": "Trời quang, nắng đẹp",
                "temp_min_c": 12.0,
                "temp_max_c": 23.0,
                "rain_prob_pct": 10,
                "rain_mm": 0.0,
                "is_rainy": False,
                "advice": "Thuận lợi săn mây.",
                "source": "open-meteo",
            }
            for d in range(1, days + 1)
        ],
    )
    monkeypatch.setattr(
        planner,
        "search_places",
        lambda **kw: (
            [_poi("lod1", "Dalat Resort", 11.94, 108.44, "lodging", 20)]
            if kw.get("category") == "lodging"
            else [
                _poi("p_caudat", "Đồi chè Cầu Đất", 11.8778, 108.5603, "attraction", 90),
                _poi("p_linhphuoc", "Chùa Linh Phước", 11.9442, 108.4995, "religious", 80),
                _poi("p_hxh", "Hồ Xuân Hương", 11.9450, 108.4454, "nature", 120),
                _poi("p_horizon", "Horizon Coffee", 11.9300, 108.4500, "cafe", 70),
                _poi("p_datanla", "Thác Datanla", 11.9012, 108.4490, "attraction", 110),
                _poi("p_tuyenlam", "Hồ Tuyền Lâm", 11.8996, 108.4373, "nature", 100),
            ]
        ),
    )

    def fake_json(_sys, prompt, schema):
        if schema is planner.TripRequirements:
            return planner.TripRequirements(
                days=2,
                budget_vnd=3_000_000,
                audience="cặp đôi",
                interests=["ca_phe", "san_may"],
            )
        assert schema is planner.StructuredItinerary
        revised = "đổi buổi chiều" in prompt.lower()
        note = " (ĐÃ SỬA THEO GÓP Ý)" if revised else ""
        return planner.StructuredItinerary(
            overview=f"Lịch trình 2 ngày Đà Lạt{note}.",
            days=[
                planner.ItineraryDayPlan(
                    day=1,
                    theme=f"Săn mây Cầu Đất{note}",
                    stops=[
                        planner.ItineraryStopPlan(
                            place_id="p_caudat",
                            time_slot="Sáng",
                            activity="Săn mây sớm ở Cầu Đất [1].",
                        ),
                        planner.ItineraryStopPlan(
                            place_id="p_linhphuoc",
                            time_slot="Chiều",
                            activity="Tham quan chùa Linh Phước." if not revised else "Đổi sang uống cà phê gần chùa Linh Phước.",
                        ),
                    ],
                    dining_and_stay_note="Nghỉ tại Dalat Resort.",
                ),
                planner.ItineraryDayPlan(
                    day=2,
                    theme="Khám phá Tuyền Lâm",
                    stops=[
                        planner.ItineraryStopPlan(
                            place_id="p_datanla",
                            time_slot="Sáng",
                            activity="Chơi máng trượt thác Datanla.",
                        ),
                        planner.ItineraryStopPlan(
                            place_id="p_tuyenlam",
                            time_slot="Chiều",
                            activity="Dạo Hồ Tuyền Lâm.",
                        ),
                    ],
                ),
            ],
        )

    def fake_osrm(clusters):
        return [
            {
                **c,
                "route_source": "osrm",
                "osrm_distance_km": 18.4 if c["day"] == 1 else 7.2,
                "osrm_duration_min": 28 if c["day"] == 1 else 14,
                "route_geometry": [[p["lat"], p["lon"]] for p in c["pois"]],
            }
            for c in clusters
        ]

    monkeypatch.setattr(planner, "call_gemini_json", fake_json)
    monkeypatch.setattr(planner, "enrich_clusters_with_osrm", fake_osrm)
    ret = _FakeRetriever()

    # 1) Start -> dừng tại HITL approval với weather + OSRM + đánh số 1..2 khớp bản đồ
    r1 = planner.start_plan("Lập lịch trình Đà Lạt 2 ngày cho cặp đôi", thread_id="t1", retriever=ret, checkpointer=cp)
    assert r1["status"] == "interrupted"
    assert r1["interrupt_payload"]["type"] == "approval"
    draft1 = r1["state"]["draft_itinerary"]
    assert "Ngày 1" in draft1 and "Ngày 2" in draft1
    assert "Trời quang, nắng đẹp" in draft1
    assert "~18.4 km" in draft1 and "~28 phút" in draft1
    assert "1. [Sáng] Đồi chè Cầu Đất" in draft1
    assert "2. [Chiều] Chùa Linh Phước" in draft1
    assert [p["place_id"] for p in r1["state"]["daily_clusters"][0]["pois"]] == ["p_caudat", "p_linhphuoc"]
    assert [p["place_id"] for p in r1["state"]["daily_clusters"][1]["pois"]] == ["p_datanla", "p_tuyenlam"]

    # 2) Revise -> quay lại composer -> sync OSRM -> dừng lại tại HITL approval
    r2 = planner.resume_plan("t1", {"action": "revise", "feedback": "Hãy đổi buổi chiều ngày 1"}, retriever=ret, checkpointer=cp)
    assert r2["status"] == "interrupted"
    assert "ĐÃ SỬA THEO GÓP Ý" in r2["state"]["draft_itinerary"]

    # 3) Approve -> hoàn tất
    r3 = planner.resume_plan("t1", {"action": "approve"}, retriever=ret, checkpointer=cp)
    assert r3["status"] == "completed"
    assert r3["state"]["approved"] is True
    assert "ĐÃ SỬA THEO GÓP Ý" in r3["state"]["final_itinerary"]


def test_resolve_start_point_queries_duckdb(monkeypatch):
    seen: list[str] = []

    def fake_search(**kw):
        seen.append(kw.get("query", ""))
        return [
            {
                "place_id": "osm:n4426128791",
                "name": "Quảng trường Lâm Viên",
                "lat": 11.9388409,
                "lon": 108.4450134,
                "address": "Đà Lạt",
            }
        ]

    monkeypatch.setattr(planner, "search_places", fake_search)
    sp = planner.resolve_start_point("Quảng trường Lâm Viên")
    assert seen == ["Quảng trường Lâm Viên"]
    assert sp is not None
    assert sp["place_id"] == "osm:n4426128791"
    assert sp["is_start_point"] is True
    assert planner.resolve_start_point(None) is None


def test_optimize_routes_exact_loop_from_start_point():
    sp = {"place_id": "osm:n4426128791", "name": "Quảng trường Lâm Viên", "lat": 11.9388, "lon": 108.4450, "is_start_point": True}
    pois = [
        _poi("osm:n4426128791", "Quảng trường Lâm Viên", 11.9388, 108.4450, "attraction", 146),
        _poi("p_a", "Điểm Đông", 11.9450, 108.4550, "cafe", 40),
        _poi("p_b", "Điểm Bắc", 11.9503, 108.4499, "attraction", 45),
        _poi("p_c", "Điểm Tây", 11.9418, 108.4371, "shopping", 55),
    ]
    clusters = planner.optimize_routes_by_day(pois, days=1, start_point=sp, return_to_start=True, pace="nhẹ nhàng")
    assert len(clusters) == 1
    assert clusters[0]["return_to_start"] is True
    assert clusters[0]["corridor"] == "trung_tam"
    assert clusters[0]["start_point"]["place_id"] == "osm:n4426128791"
    ids = [p["place_id"] for p in clusters[0]["pois"]]
    assert "osm:n4426128791" not in ids
    assert len(ids) == 3

    best_d = clusters[0]["est_distance_km"]
    import itertools

    for perm in itertools.permutations(clusters[0]["pois"]):
        assert best_d <= round(planner._path_distance_with_start(sp, perm, True), 2) + 0.01


def test_intake_gate_triggers_hitl_need_info_when_ambiguous(monkeypatch):
    cp = MemorySaver()
    monkeypatch.setattr(
        planner,
        "get_dalat_weather",
        lambda days=3, start_date=None: [
            {
                "day": 1,
                "date": "2026-12-28",
                "weather_code": 1,
                "condition": "Ít mây, nắng nhẹ",
                "temp_min_c": 13.0,
                "temp_max_c": 23.0,
                "rain_prob_pct": 10,
                "rain_mm": 0.0,
                "is_rainy": False,
                "advice": "Thời tiết đẹp.",
                "source": "open-meteo",
            }
        ],
    )
    monkeypatch.setattr(
        planner,
        "search_places",
        lambda **kw: (
            [{"place_id": "osm:n4426128791", "name": "Quảng trường Lâm Viên", "lat": 11.9388, "lon": 108.4450, "address": "Đà Lạt"}]
            if kw.get("query")
            else (
                []
                if kw.get("category") == "lodging"
                else [
                    _poi("p_vh", "Vườn hoa thành phố Đà Lạt", 11.9503, 108.4499, "attraction", 120),
                    _poi("p_cho", "Chợ đêm Đà Lạt", 11.9418, 108.4371, "shopping", 90),
                    _poi("p_cf", "Cafe Phố", 11.9430, 108.4400, "cafe", 70),
                ]
            )
        ),
    )

    intake_calls = {"n": 0}

    def fake_json(_sys, prompt, schema):
        if schema is planner.TripRequirements:
            intake_calls["n"] += 1
            if "Bổ sung của người dùng:" not in prompt:
                return planner.TripRequirements(
                    days=None,
                    needs_clarification=True,
                    audience="đi một mình",
                    start_location="Quảng trường Lâm Viên",
                    return_to_start=True,
                    end_time="21:00",
                    missing_info_question="Bạn muốn đi 1 ngày hay nhiều ngày, và thích trải nghiệm gì?",
                )
            return planner.TripRequirements(
                days=1,
                needs_clarification=False,
                audience="đi một mình",
                interests=["ca_phe"],
                start_location="Quảng trường Lâm Viên",
                return_to_start=True,
                end_time="21:00",
            )
        return planner.StructuredItinerary(
            overview="Lịch trình gọn trong ngày quanh Quảng trường Lâm Viên.",
            days=[
                planner.ItineraryDayPlan(
                    day=1,
                    theme="Dạo quanh trung tâm Đà Lạt",
                    stops=[
                        planner.ItineraryStopPlan(place_id="p_vh", time_slot="Sáng", activity="Ngắm hoa."),
                        planner.ItineraryStopPlan(place_id="p_cf", time_slot="Chiều", activity="Uống cà phê."),
                        planner.ItineraryStopPlan(place_id="p_cho", time_slot="Tối", activity="Ăn tối chợ đêm."),
                    ],
                )
            ],
        )

    monkeypatch.setattr(planner, "call_gemini_json", fake_json)
    osrm_called = []

    def fake_osrm(clusters):
        osrm_called.append((bool(clusters[0].get("start_point")), bool(clusters[0].get("return_to_start"))))
        return [
            {
                **c,
                "route_source": "osrm",
                "osrm_distance_km": 6.8,
                "osrm_duration_min": 16,
                "route_geometry": [[p["lat"], p["lon"]] for p in c["pois"]],
            }
            for c in clusters
        ]

    monkeypatch.setattr(planner, "enrich_clusters_with_osrm", fake_osrm)
    ret = _FakeRetriever()

    # 1) Yêu cầu mơ hồ -> BẮT BUỘC dừng ở HITL need_info (không đoán mò!)
    r1 = planner.start_plan(
        "Lập lịch trình cho một mình tôi. Tôi ở khách sạn gần Quảng trường Lâm Viên đi tới tối 9h rồi về",
        thread_id="t-hitl-clarify",
        retriever=ret,
        checkpointer=cp,
    )
    assert r1["status"] == "interrupted"
    assert r1["interrupt_payload"]["type"] == "need_info"
    assert "mấy ngày" in r1["interrupt_payload"]["question"] or "1 ngày" in r1["interrupt_payload"]["question"]

    # 2) Người dùng bổ sung -> chạy tiếp đến HITL approval, start_point tách riêng khỏi pois 1..3
    r2 = planner.resume_plan(
        "t-hitl-clarify",
        {"action": "answer", "answer": "Đi 1 ngày thôi, thích cà phê và dạo phố"},
        retriever=ret,
        checkpointer=cp,
    )
    assert r2["status"] == "interrupted"
    assert r2["interrupt_payload"]["type"] == "approval"
    assert osrm_called == [(True, True)]
    c0 = r2["state"]["daily_clusters"][0]
    assert c0["start_point"]["name"] == "Quảng trường Lâm Viên"
    assert [p["place_id"] for p in c0["pois"]] == ["p_vh", "p_cf", "p_cho"]
    draft = r2["state"]["draft_itinerary"]
    assert "Xuất phát (S):" in draft and "Quảng trường Lâm Viên" in draft
    assert "1. [Sáng] Vườn hoa thành phố Đà Lạt" in draft
    assert "Quay về (S):" in draft and "trước 21:00" in draft


def test_must_visit_outer_corridor_not_crushed_by_1day_center_preference():
    sp = {"place_id": "osm:w1303837487", "name": "Quảng Trường Lâm Viên", "lat": 11.9388, "lon": 108.4444, "is_start_point": True}
    pois = [
        _poi("p_caudat", "Đồi chè Cầu Đất", 11.8778, 108.5603, "attraction", 58),
        _poi("p_linhphuoc", "Chùa Linh Phước", 11.9442, 108.4995, "religious", 89),
        _poi("p_hxh", "Hồ Xuân Hương", 11.9450, 108.4454, "nature", 266),
        _poi("p_vh", "Vườn hoa thành phố Đà Lạt", 11.9503, 108.4499, "attraction", 155),
        _poi("p_cho", "Chợ đêm Đà Lạt", 11.9418, 108.4371, "shopping", 60),
    ]
    clusters = planner.optimize_routes_by_day(
        pois,
        days=1,
        start_point=sp,
        return_to_start=True,
        must_visit_ids={"p_caudat"},
        outdoor_requested=True,
    )
    assert clusters[0]["corridor"] == "dong_cau_dat"
    assert "p_caudat" in [p["place_id"] for p in clusters[0]["pois"]]


def test_check_slot_suitability_blocks_wrong_time_slots():
    truc_lam = {"name": "Thiền Viện Trúc Lâm", "category": "religious", "close_time": None}
    cho_dem = {"name": "Chợ đêm Đà Lạt", "category": "shopping", "close_time": None}
    thac = {"name": "Thác Datanla", "category": "attraction", "close_time": "17:00"}
    cafe_late = {"name": "Horizon Coffee", "category": "cafe", "close_time": "22:30"}

    assert planner.check_slot_suitability(truc_lam, "Tối") is not None
    assert planner.check_slot_suitability(truc_lam, "Sáng") is None
    assert planner.check_slot_suitability(cho_dem, "Sáng") is not None
    assert planner.check_slot_suitability(cho_dem, "Tối") is None
    assert planner.check_slot_suitability(thac, "Tối") is not None
    assert planner.check_slot_suitability(cafe_late, "Tối") is None


def test_revise_resolves_new_place_dynamically_from_duckdb(monkeypatch):
    cp = MemorySaver()
    monkeypatch.setattr(
        planner,
        "get_dalat_weather",
        lambda days=3, start_date=None: [
            {
                "day": 1,
                "date": "2026-12-30",
                "weather_code": 0,
                "condition": "Trời quang",
                "temp_min_c": 12.0,
                "temp_max_c": 23.0,
                "rain_prob_pct": 5,
                "rain_mm": 0.0,
                "is_rainy": False,
                "advice": "Thời tiết đẹp.",
                "source": "open-meteo",
            }
        ],
    )

    def fake_search(**kw):
        q = str(kw.get("query") or "")
        if "Linh Phước" in q:
            return [_poi("osm:linhphuoc", "Chùa Linh Phước", 11.9442, 108.4995, "religious", 89)]
        return [_poi("p_cafe", "Cafe Phố", 11.9430, 108.4400, "cafe", 70)]

    monkeypatch.setattr(planner, "search_places", fake_search)

    def fake_json(_sys, prompt, schema):
        if schema is planner.TripRequirements:
            return planner.TripRequirements(days=1, interests=["ca_phe"])
        if "Chùa Linh Phước" in prompt:
            return planner.StructuredItinerary(
                overview="Đã thêm Chùa Linh Phước.",
                days=[
                    planner.ItineraryDayPlan(
                        day=1,
                        theme="Tham quan",
                        stops=[
                            planner.ItineraryStopPlan(place_id="Chùa Linh Phước", time_slot="Sáng", activity="Vãn cảnh chùa."),
                            planner.ItineraryStopPlan(place_id="p_cafe", time_slot="Tối", activity="Uống cà phê."),
                        ],
                    )
                ],
            )
        return planner.StructuredItinerary(
            overview="Bản đầu.",
            days=[
                planner.ItineraryDayPlan(
                    day=1,
                    theme="Dạo phố",
                    stops=[planner.ItineraryStopPlan(place_id="p_cafe", time_slot="Chiều", activity="Uống cà phê.")],
                )
            ],
        )

    monkeypatch.setattr(planner, "call_gemini_json", fake_json)
    monkeypatch.setattr(
        planner,
        "enrich_clusters_with_osrm",
        lambda clusters: [{**c, "route_source": "osrm", "osrm_distance_km": 9.0, "osrm_duration_min": 18, "route_geometry": []} for c in clusters],
    )

    ret = _FakeRetriever()
    r1 = planner.start_plan("Lập lịch 1 ngày đi cà phê Đà Lạt", thread_id="t-rev-dyn", retriever=ret, checkpointer=cp)
    assert [p["name"] for p in r1["state"]["daily_clusters"][0]["pois"]] == ["Cafe Phố"]

    r2 = planner.resume_plan("t-rev-dyn", {"action": "revise", "feedback": "Thêm Chùa Linh Phước buổi sáng"}, retriever=ret, checkpointer=cp)
    names = [p["name"] for p in r2["state"]["daily_clusters"][0]["pois"]]
    assert names == ["Chùa Linh Phước", "Cafe Phố"]
    assert "tra động 1 điểm mới" in " ".join(r2["state"]["trace_steps"])


def test_assign_corridor_splits_langbiang_and_suoi_vang():
    langbiang = _poi("p_lb", "Núi Lang Biang", 12.044, 108.438, "nature", 120)
    cu_lan = _poi("p_cl", "Làng Cù Lần", 12.008, 108.350, "attraction", 95)
    assert planner.assign_corridor(langbiang)[0] == "bac_langbiang"
    assert planner.assign_corridor(cu_lan)[0] == "tay_bac_suoi_vang"

    pois = [
        langbiang,
        cu_lan,
        _poi("p_tlty", "Thung Lũng Tình Yêu", 11.978, 108.449, "attraction", 110),
        _poi("p_tlv", "Thung Lũng Vàng", 11.997, 108.374, "nature", 80),
        _poi("p_hxh", "Hồ Xuân Hương", 11.9450, 108.4454, "nature", 200),
        _poi("p_cho", "Chợ đêm Đà Lạt", 11.9418, 108.4371, "shopping", 60),
    ]
    clusters = planner.optimize_routes_by_day(pois, days=2, pace="nhẹ nhàng")
    for c in clusters:
        day_ids = {p["place_id"] for p in c["pois"]}
        assert not ({"p_lb", "p_cl"}.issubset(day_ids))


def test_avoid_preferences_blocks_mountains_and_far_passes():
    pois = [
        _poi("p_lb", "Núi Lang Biang", 12.044, 108.438, "nature", 200),
        _poi("p_caudat", "Đồi chè Cầu Đất", 11.8778, 108.5603, "attraction", 180),
        _poi("p_datanla", "Thác Datanla", 11.9012, 108.4490, "attraction", 150),
        _poi("p_hxh", "Hồ Xuân Hương", 11.9450, 108.4454, "nature", 140),
        _poi("p_vh", "Vườn hoa thành phố Đà Lạt", 11.9503, 108.4499, "attraction", 120),
        _poi("p_cf", "Cafe Phố", 11.9430, 108.4400, "cafe", 80),
    ]
    assert planner.violates_avoid_preferences(pois[0], ["leo_nui", "deo_xa"], 8.0) is not None
    assert planner.violates_avoid_preferences(pois[1], ["leo_nui", "deo_xa"], 8.0) is not None
    assert planner.violates_avoid_preferences(pois[2], ["thac_nuoc"], None) is not None
    assert planner.violates_avoid_preferences(pois[3], ["leo_nui", "deo_xa"], 8.0) is None

    clusters = planner.optimize_routes_by_day(
        pois,
        days=1,
        pace="nhẹ nhàng",
        avoid_preferences=["leo_nui", "deo_xa"],
        max_distance_km=8.0,
    )
    picked_ids = {p["place_id"] for p in clusters[0]["pois"]}
    assert "p_lb" not in picked_ids
    assert "p_caudat" not in picked_ids
    for p in clusters[0]["pois"]:
        assert planner.haversine_km(planner.DALAT_CENTER[0], planner.DALAT_CENTER[1], p["lat"], p["lon"]) <= 8.0


def test_optimize_routes_balances_preferred_categories():
    pois = [
        _poi("p_a1", "Điểm Tham Quan 1", 11.9460, 108.4460, "attraction", 200),
        _poi("p_a2", "Điểm Tham Quan 2", 11.9470, 108.4470, "attraction", 190),
        _poi("p_a3", "Điểm Tham Quan 3", 11.9480, 108.4480, "attraction", 180),
        _poi("p_a4", "Điểm Tham Quan 4", 11.9490, 108.4490, "attraction", 170),
        _poi("p_a5", "Điểm Tham Quan 5", 11.9500, 108.4500, "attraction", 160),
        _poi("p_r1", "Quán Lẩu Gà", 11.9440, 108.4440, "restaurant", 40),
        _poi("p_c1", "Tiệm Cà Phê", 11.9430, 108.4430, "cafe", 35),
    ]
    clusters = planner.optimize_routes_by_day(
        pois,
        days=2,
        pace="nhẹ nhàng",
        preferred_categories=["attraction", "restaurant", "cafe"],
    )
    day_cats = [{p["category"] for p in c["pois"]} for c in clusters]
    all_cats = set().union(*day_cats)
    assert "restaurant" in all_cats
    assert "cafe" in all_cats


def test_revise_expanding_days_refreshes_weather_and_requirements(monkeypatch):
    cp = MemorySaver()
    weather_calls: list[int] = []

    def fake_weather(days=3, start_date=None):
        weather_calls.append(days)
        return [
            {
                "day": d,
                "date": f"2026-12-2{7 + d}",
                "weather_code": 0,
                "condition": "Trời quang",
                "temp_min_c": 12.0,
                "temp_max_c": 23.0,
                "rain_prob_pct": 5,
                "rain_mm": 0.0,
                "is_rainy": False,
                "advice": "Đẹp.",
                "source": "open-meteo",
            }
            for d in range(1, days + 1)
        ]

    monkeypatch.setattr(planner, "get_dalat_weather", fake_weather)
    monkeypatch.setattr(
        planner,
        "search_places",
        lambda **kw: (
            []
            if kw.get("category") == "lodging"
            else [
                _poi("p1", "Hồ Xuân Hương", 11.9450, 108.4454, "nature", 120),
                _poi("p2", "Cafe Phố", 11.9430, 108.4400, "cafe", 80),
                _poi("p3", "Vườn hoa thành phố Đà Lạt", 11.9503, 108.4499, "attraction", 90),
            ]
        ),
    )

    def fake_json(_sys, prompt, schema):
        if schema is planner.TripRequirements:
            return planner.TripRequirements(days=2, interests=["ca_phe", "tham_quan"])
        if "tăng thêm thành 3 ngày" in prompt.lower():
            return planner.StructuredItinerary(
                overview="Lịch trình mở rộng 3 ngày.",
                days=[
                    planner.ItineraryDayPlan(day=1, theme="Ngày một", stops=[planner.ItineraryStopPlan(place_id="p1", time_slot="Sáng", activity="Dạo hồ.")]),
                    planner.ItineraryDayPlan(day=2, theme="Ngày hai", stops=[planner.ItineraryStopPlan(place_id="p2", time_slot="Chiều", activity="Cà phê.")]),
                    planner.ItineraryDayPlan(day=3, theme="Ngày ba", stops=[planner.ItineraryStopPlan(place_id="p3", time_slot="Sáng", activity="Ngắm hoa.")]),
                ],
            )
        return planner.StructuredItinerary(
            overview="Lịch trình 2 ngày.",
            days=[
                planner.ItineraryDayPlan(day=1, theme="Ngày một", stops=[planner.ItineraryStopPlan(place_id="p1", time_slot="Sáng", activity="Dạo hồ.")]),
                planner.ItineraryDayPlan(day=2, theme="Ngày hai", stops=[planner.ItineraryStopPlan(place_id="p2", time_slot="Chiều", activity="Cà phê.")]),
            ],
        )

    monkeypatch.setattr(planner, "call_gemini_json", fake_json)
    monkeypatch.setattr(
        planner,
        "enrich_clusters_with_osrm",
        lambda clusters: [{**c, "route_source": "osrm", "osrm_distance_km": 4.0, "osrm_duration_min": 10, "route_geometry": []} for c in clusters],
    )

    ret = _FakeRetriever()
    r1 = planner.start_plan("Lập lịch 2 ngày Đà Lạt", thread_id="t-rev-days", retriever=ret, checkpointer=cp)
    assert len(r1["state"]["weather_forecast"]) == 2
    assert r1["state"]["requirements"]["days"] == 2

    r2 = planner.resume_plan("t-rev-days", {"action": "revise", "feedback": "Tăng thêm thành 3 ngày giúp mình"}, retriever=ret, checkpointer=cp)
    assert len(r2["state"]["weather_forecast"]) == 3
    assert r2["state"]["requirements"]["days"] == 3
    assert r2["state"]["daily_clusters"][2]["weather"] is not None
    assert r2["state"]["daily_clusters"][2]["weather"]["day"] == 3
    assert 3 in weather_calls
