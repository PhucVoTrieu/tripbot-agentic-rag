from tripbot.chat_store import DEFAULT_TITLE, ChatStore


def test_chat_store_crud_and_meta_persistence(tmp_path):
    store = ChatStore(db_path=tmp_path / "chat.db")
    c = store.create_conversation()
    assert c["title"] == DEFAULT_TITLE

    # ensure_conversation tự đặt tiêu đề theo câu đầu tiên
    c2 = store.ensure_conversation(c["id"], first_query="Lập lịch trình Đà Lạt 2 ngày cho cặp đôi thích cà phê")
    assert "Lập lịch trình" in c2["title"]

    clusters = [{"day": 1, "est_distance_km": 12.5, "pois": [{"name": "Horizon Coffee", "lat": 11.93, "lon": 108.45}]}]
    store.add_message(c["id"], "user", "Lập lịch 2 ngày")
    store.add_message(c["id"], "assistant", "## Ngày 1...", meta={"route": "plan", "daily_clusters": clusters})
    store.set_active_plan(c["id"], "tid-123", "approval")

    loaded = store.get_conversation(c["id"])
    assert loaded is not None
    assert loaded["active_plan_thread_id"] == "tid-123"
    assert loaded["active_plan_type"] == "approval"
    assert len(loaded["messages"]) == 2
    assert loaded["messages"][1]["meta"]["daily_clusters"][0]["pois"][0]["name"] == "Horizon Coffee"

    hist = store.get_history_for_llm(c["id"])
    assert len(hist) == 2 and hist[0]["role"] == "user"

    listed = store.list_conversations()
    assert len(listed) == 1 and listed[0]["message_count"] == 2

    renamed = store.rename_conversation(c["id"], "Chuyến đi Đà Lạt")
    assert renamed is not None and renamed["title"] == "Chuyến đi Đà Lạt"

    assert store.delete_conversation(c["id"]) is True
    assert store.get_conversation(c["id"]) is None
    assert store.list_conversations() == []


def test_chat_store_history_includes_numbered_map_places(tmp_path):
    store = ChatStore(db_path=tmp_path / "chat_places.db")
    c = store.create_conversation(title="Ga Đà Lạt")
    sql_results = [
        {"name": "Ga Đà Lạt", "lat": 11.9416, "lon": 108.4545},
        {"name": "The Choco", "lat": 11.9417, "lon": 108.4541},
        {"name": "Dalat Train Cafe", "lat": 11.9414, "lon": 108.4535},
        {"name": "Lan Manh Hostel", "lat": 11.9420, "lon": 108.4520},
        {"name": "GÓC HIÊN NHÀ - ĐÀ LẠT", "lat": 11.9425, "lon": 108.4510},
        {"name": "Still Cafe", "lat": 11.9430, "lon": 108.4505},
        {"name": "Không có toạ độ", "lat": None, "lon": None},
    ]
    store.add_message(c["id"], "user", "Tối nay có mưa không kiếm chỗ trong nhà gần ga Đà Lạt")
    store.add_message(c["id"], "assistant", "Gợi ý The Choco và Still Cafe.", meta={"sql_results": sql_results})

    hist = store.get_history_for_llm(c["id"])
    assert len(hist) == 2
    assistant_ctx = hist[1]["content"]
    assert "5. GÓC HIÊN NHÀ - ĐÀ LẠT" in assistant_ctx
    assert "6. Still Cafe" in assistant_ctx
    # Điểm không có toạ độ không xuất hiện trên bản đồ nên không làm lệch số thứ tự
    assert "Không có toạ độ" not in assistant_ctx
