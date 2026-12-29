from fastapi.testclient import TestClient

from tripbot import api
from tripbot.chat_store import ChatStore


def test_api_endpoints_with_mocks(monkeypatch, tmp_path):
    store = ChatStore(db_path=tmp_path / "test_chat.db")
    monkeypatch.setattr(api, "get_store", lambda: store)
    monkeypatch.setattr(
        api,
        "search_places",
        lambda **kw: [{"place_id": "p1", "name": "Horizon Coffee", "category": "cafe", "mention_count": 10}],
    )
    monkeypatch.setattr(
        api,
        "run_agent",
        lambda q, history=None, retriever=None: {
            "query": q,
            "effective_query": q,
            "route": "both",
            "handoff_plan_request": None,
            "answer": "Gợi ý Horizon Coffee [1].",
            "citations": [{"n": 1, "title": "Review", "url": "https://x/1", "source": "pystravel"}],
            "sql_results": [],
            "rag_max_score": 0.92,
            "trace_steps": ["agent_reason -> tool_search_places"],
            "timings_ms": {"total_ms": 12.3},
        },
    )

    def fake_stream(q, history=None, retriever=None):
        yield ("step", {"node": "router", "message": "router -> rag"})
        yield ("token", {"text": "Xin chào Đà Lạt!"})
        yield (
            "done",
            {
                "query": q,
                "effective_query": q,
                "route": "rag",
                "answer": "Xin chào Đà Lạt!",
                "citations": [],
                "sql_results": [],
                "rag_max_score": 0.9,
                "trace_steps": ["router -> rag"],
                "timings_ms": {"total_ms": 10.0},
            },
        )

    monkeypatch.setattr(api, "stream_agent_events", fake_stream)
    monkeypatch.setattr(
        api,
        "start_plan",
        lambda request, thread_id, retriever=None: {
            "status": "interrupted",
            "thread_id": thread_id,
            "interrupt_payload": {"type": "approval", "draft_itinerary": "## Ngày 1\nĐi dạo hồ"},
            "state": {
                "draft_itinerary": "## Ngày 1\nĐi dạo hồ",
                "daily_clusters": [{"day": 1, "est_distance_km": 5.2, "pois": [{"name": "Hồ Xuân Hương", "lat": 11.945, "lon": 108.445}]}],
                "citations": [],
                "trace_steps": ["intake_gate -> 1 ngày"],
            },
        },
    )
    monkeypatch.setattr(
        api,
        "resume_plan",
        lambda thread_id, resume_value, retriever=None: {
            "status": "completed",
            "thread_id": thread_id,
            "interrupt_payload": None,
            "state": {
                "final_itinerary": "## Ngày 1\nĐã duyệt",
                "daily_clusters": [{"day": 1, "est_distance_km": 5.2, "pois": [{"name": "Hồ Xuân Hương", "lat": 11.945, "lon": 108.445}]}],
                "approved": True,
                "trace_steps": ["human_approval -> ĐÃ DUYỆT"],
            },
        },
    )
    monkeypatch.setattr(api, "record_trace", lambda **kw: "trace-test-id")

    client = TestClient(api.app)

    home = client.get("/")
    assert home.status_code == 200 and "TripBot" in home.text and "leaflet" in home.text.lower()

    h = client.get("/health")
    assert h.status_code == 200 and "duckdb" in h.json()

    pl = client.get("/api/places?category=cafe&limit=5")
    assert pl.status_code == 200 and pl.json()["count"] == 1

    # Conversations CRUD
    cv = client.post("/api/conversations", json={"title": "Test"})
    assert cv.status_code == 200
    cid = cv.json()["conversation"]["id"]
    assert client.patch(f"/api/conversations/{cid}", json={"title": "Đổi tên"}).json()["conversation"]["title"] == "Đổi tên"
    assert any(c["id"] == cid for c in client.get("/api/conversations").json()["conversations"])

    # Normal chat persisted
    ch = client.post("/api/chat", json={"query": "cafe view thông", "session_id": cid})
    assert ch.status_code == 200 and ch.json()["route"] == "both" and ch.json()["trace_id"] == "trace-test-id"

    st = client.post("/api/chat/stream", json={"query": "xin chào"})
    assert st.status_code == 200
    assert "text/event-stream" in st.headers["content-type"]
    assert "event: step" in st.text and "event: token" in st.text and "event: done" in st.text

    # Unified Chat -> Tool Handoff (`handoff_plan_request`) -> interrupted -> approve -> completed (persisted in SQLite)
    monkeypatch.setattr(
        api,
        "run_agent",
        lambda q, history=None, retriever=None: {
            "query": q,
            "effective_query": q,
            "route": "plan",
            "handoff_plan_request": "Lập lịch trình Đà Lạt 2 ngày",
            "answer": "",
            "citations": [],
            "sql_results": [],
            "rag_max_score": 0.0,
            "trace_steps": ["agent_reason [bước 1] -> bàn giao sang Multi-Agent Planner"],
            "timings_ms": {"total_ms": 8.0},
        },
    )
    up1 = client.post("/api/chat", json={"query": "Lập lịch 2 ngày Đà Lạt"})
    assert up1.status_code == 200
    u_sid = up1.json()["session_id"]
    assert up1.json()["route"] == "plan"
    assert up1.json()["plan_status"] == "interrupted"
    assert len(up1.json()["daily_clusters"]) == 1

    # Phản hồi tự nhiên không bấm nút -> phân loại qua _classify_hitl_reply (thay regex cứng)
    monkeypatch.setattr(api, "_classify_hitl_reply", lambda txt: "approve")
    up2 = client.post("/api/chat", json={"query": "duyệt luôn đi bạn ơi", "session_id": u_sid})
    assert up2.status_code == 200
    assert up2.json()["plan_status"] == "completed"
    u_hist = client.get(f"/api/conversations/{u_sid}").json()["conversation"]
    assert len(u_hist["messages"]) == 4
    assert u_hist["active_plan_thread_id"] is None

    # Direct /api/plan still works
    p1 = client.post("/api/plan", json={"request": "2 ngày Đà Lạt", "thread_id": "t-api"})
    assert p1.status_code == 200 and p1.json()["status"] == "interrupted"
    p2 = client.post("/api/plan/t-api/resume", json={"action": "approve"})
    assert p2.status_code == 200 and p2.json()["status"] == "completed"

    assert client.delete(f"/api/conversations/{cid}").status_code == 200
    assert client.get(f"/api/conversations/{cid}").status_code == 404
