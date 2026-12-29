"""FastAPI serving (Giai đoạn 8): Unified ChatGPT-style API + SSE + SQLite History + HITL + DuckDB Places."""

from __future__ import annotations

import json
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import duckdb
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from loguru import logger
from pydantic import BaseModel, Field

from tripbot.agent import run_agent, stream_agent_events
from tripbot.chat_store import ChatStore
from tripbot.config import settings
from tripbot.embed import has_local_ml
from tripbot.llm import call_gemini_json
from tripbot.observability import record_trace
from tripbot.planner import resume_plan, start_plan
from tripbot.retrieval import Retriever, effective_retrieval_mode
from tripbot.tools import search_places

WEB_INDEX = Path(__file__).parent / "web" / "index.html"

_SHARED_RETRIEVER: Retriever | None = None
_SHARED_STORE: ChatStore | None = None


class HitlIntentDecision(BaseModel):
    action: Literal["approve", "revise", "cancel"] = Field(
        description=(
            "approve: người dùng hài lòng/đồng ý/chốt bản nháp lịch trình; "
            "cancel: người dùng muốn huỷ/bỏ không lập lịch nữa; "
            "revise: người dùng góp ý chỉnh sửa bất kỳ chi tiết nào (kể cả kiểu 'ok nhưng đổi buổi chiều')."
        )
    )


_HITL_INTENT_SYSTEM = """Phân loại phản hồi của người dùng trước một bản nháp lịch trình du lịch Đà Lạt:
- `approve`: đồng ý, chốt, hài lòng (không kèm yêu cầu sửa thêm).
- `cancel`: muốn huỷ, dừng, không lập lịch nữa.
- `revise`: có bất kỳ góp ý chỉnh sửa/thêm/bớt địa điểm, thời gian, ngân sách nào."""


def _classify_hitl_reply(user_text: str) -> Literal["approve", "revise", "cancel"]:
    """Phân loại phản hồi tự nhiên của người dùng cho bản nháp HITL (thay cho regex cứng)."""
    try:
        dec: HitlIntentDecision = call_gemini_json(_HITL_INTENT_SYSTEM, user_text, HitlIntentDecision)  # type: ignore[assignment]
        return dec.action
    except Exception:  # noqa: BLE001
        return "revise"


def get_retriever() -> Retriever | None:
    return _SHARED_RETRIEVER


def get_store() -> ChatStore:
    global _SHARED_STORE
    if _SHARED_STORE is None:
        _SHARED_STORE = ChatStore()
    return _SHARED_STORE


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Khởi tạo 1 Retriever + 1 ChatStore duy nhất dùng chung (tránh nạp trùng model vào 4GB VRAM)."""
    global _SHARED_RETRIEVER, _SHARED_STORE
    settings.ensure_dirs()
    _SHARED_STORE = ChatStore()
    _SHARED_RETRIEVER = Retriever()
    logger.info("TripBot API sẵn sàng (collection={}, chat_db={})", settings.qdrant_collection, _SHARED_STORE.db_path)
    try:
        yield
    finally:
        if _SHARED_RETRIEVER is not None:
            _SHARED_RETRIEVER.close()
            _SHARED_RETRIEVER = None


app = FastAPI(title="TripBot — Trợ lý du lịch Đà Lạt (Agentic RAG)", version="0.8.5", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1500)
    session_id: str | None = None
    plan_action: Literal["approve", "revise", "answer", "cancel"] | None = None


class ConversationCreateRequest(BaseModel):
    title: str | None = Field(default=None, max_length=80)


class ConversationRenameRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=80)


class PlanRequest(BaseModel):
    request: str = Field(..., min_length=3, max_length=1500)
    thread_id: str | None = None


class ResumeRequest(BaseModel):
    action: str = Field(default="approve", description="approve | revise | answer")
    feedback: str | None = None
    answer: str | None = None


def _plan_response_to_chat(plan_res: dict[str, Any], query: str, total_ms: float) -> dict[str, Any]:
    status = plan_res.get("status", "completed")
    st = plan_res.get("state") or {}
    pl = plan_res.get("interrupt_payload") or {}
    if status == "interrupted":
        itype = pl.get("type", "approval")
        if itype == "need_info":
            answer = pl.get("question") or "Bạn dự định đi Đà Lạt trong mấy ngày (1–7 ngày)?"
            ique = answer
        else:
            answer = pl.get("draft_itinerary") or st.get("draft_itinerary", "")
            ique = None
    else:
        itype = None
        ique = None
        answer = st.get("final_itinerary") or st.get("draft_itinerary", "")

    return {
        "query": query,
        "effective_query": query,
        "route": "plan",
        "answer": answer,
        "citations": st.get("citations", []),
        "sql_results": [],
        "daily_clusters": st.get("daily_clusters", []),
        "weather_forecast": st.get("weather_forecast", []),
        "requirements": st.get("requirements", {}),
        "rag_max_score": 0.0,
        "plan_status": status,
        "plan_thread_id": plan_res.get("thread_id"),
        "interrupt_type": itype,
        "interrupt_question": ique,
        "trace_steps": st.get("trace_steps", []),
        "timings_ms": {"total_ms": round(total_ms, 1)},
    }


def _resume_active_hitl_turn(
    req: ChatRequest,
    conv: dict[str, Any],
) -> tuple[dict[str, Any], list[tuple[str, dict[str, Any]]]]:
    """Tiếp tục phiên HITL dang dở (`active_plan_thread_id`); trả rỗng nếu không có bản nháp đang chờ."""
    active_tid = conv.get("active_plan_thread_id")
    if not active_tid:
        return {}, []

    t0 = time.perf_counter()
    store = get_store()
    conv_id = conv["id"]
    active_type = conv.get("active_plan_type")
    ret = get_retriever()

    if req.plan_action:
        action = req.plan_action
    elif active_type == "need_info":
        action = "answer"
    else:
        action = _classify_hitl_reply(req.query)

    if action == "cancel":
        store.set_active_plan(conv_id, None, None)
        ans = "Đã huỷ bản nháp lịch trình hiện tại. Bạn có thể hỏi thông tin khác hoặc yêu cầu lập lịch trình mới bất cứ lúc nào!"
        res = {
            "query": req.query,
            "effective_query": req.query,
            "route": "plan",
            "answer": ans,
            "citations": [],
            "sql_results": [],
            "daily_clusters": [],
            "plan_status": "cancelled",
            "plan_thread_id": None,
            "interrupt_type": None,
            "interrupt_question": None,
            "trace_steps": ["hitl -> đã huỷ bản nháp lịch trình"],
            "timings_ms": {"total_ms": round((time.perf_counter() - t0) * 1000, 1)},
        }
        return res, [("step", {"node": "hitl", "message": res["trace_steps"][0]})]

    resume_payload: dict[str, Any] = {"action": action}
    if action == "answer":
        resume_payload["answer"] = req.query
    elif action == "revise":
        resume_payload["feedback"] = req.query

    plan_res = resume_plan(active_tid, resume_payload, retriever=ret)
    res = _plan_response_to_chat(plan_res, req.query, (time.perf_counter() - t0) * 1000)
    if res["plan_status"] == "interrupted":
        store.set_active_plan(conv_id, active_tid, res["interrupt_type"])
    else:
        store.set_active_plan(conv_id, None, None)
    ev_steps = [("step", {"node": "planner", "message": s}) for s in res["trace_steps"]]
    return res, ev_steps


def _run_handoff_planner(
    plan_request: str,
    original_query: str,
    conv_id: str,
    prior_steps: list[str],
    t0: float,
) -> tuple[dict[str, Any], list[tuple[str, dict[str, Any]]]]:
    """Chạy Multi-Agent Planner sau khi Agentic RAG gọi `tool_start_trip_planner` (1 cửa vào duy nhất)."""
    tid = uuid.uuid4().hex[:10]
    plan_res = start_plan(plan_request, thread_id=tid, retriever=get_retriever())
    res = _plan_response_to_chat(plan_res, original_query, (time.perf_counter() - t0) * 1000)
    res["trace_steps"] = [*prior_steps, *res["trace_steps"]]
    if res["plan_status"] == "interrupted":
        get_store().set_active_plan(conv_id, tid, res["interrupt_type"])
    ev_steps = [("step", {"node": "planner", "message": s}) for s in plan_res["state"].get("trace_steps", [])]
    return res, ev_steps


@app.get("/")
def serve_demo():
    if not WEB_INDEX.exists():
        raise HTTPException(status_code=404, detail="Không tìm thấy giao diện demo.")
    return FileResponse(WEB_INDEX)


@app.get("/health")
def health() -> dict[str, Any]:
    db_info: dict[str, Any] = {"ok": False}
    try:
        con = duckdb.connect(str(settings.processed_dir / "tripbot.duckdb"), read_only=True)
        try:
            docs = con.execute("SELECT count(*) FROM documents").fetchone()[0]
            places = con.execute("SELECT count(*) FROM places").fetchone()[0]
            db_info = {"ok": True, "documents": int(docs), "places": int(places)}
        finally:
            con.close()
    except Exception as e:  # noqa: BLE001
        db_info = {"ok": False, "error": str(e)[:120]}

    qdrant_info: dict[str, Any] = {"ok": False}
    try:
        import httpx

        r = httpx.get(f"{settings.qdrant_url}/collections/{settings.qdrant_collection}", timeout=1.5)
        if r.status_code == 200:
            res = r.json().get("result", {})
            qdrant_info = {
                "ok": True,
                "mode": "docker",
                "status": res.get("status"),
                "points_count": res.get("points_count"),
            }
        else:
            qdrant_info = {"ok": False, "mode": "docker", "status_code": r.status_code}
    except Exception:  # noqa: BLE001
        qdrant_info = {"ok": settings.qdrant_local_dir.exists(), "mode": "local"}

    return {
        "status": "ok" if db_info.get("ok") else "degraded",
        "duckdb": db_info,
        "qdrant": qdrant_info,
        "models": {
            "embedding": settings.embedding_model,
            "embed_backend": (
                settings.embed_backend
                if settings.embed_backend != "auto"
                else ("local" if has_local_ml() else "hf_api")
            ),
            "retrieval_mode": effective_retrieval_mode(settings.agent_retrieval_mode),
            "reranker": settings.reranker_model,
            "llm_primary": settings.gemini_fallback_model,
            "llm_secondary": settings.gemini_model,
        },
    }


@app.get("/api/places")
def api_places(
    q: str | None = Query(default=None),
    category: str | None = Query(default=None),
    max_price_vnd: int | None = Query(default=None, ge=0),
    open_after_hhmm: str | None = Query(default=None),
    near_place: str | None = Query(default=None),
    radius_km: float = Query(default=5.0, gt=0, le=50),
    limit: int = Query(default=20, ge=1, le=50),
) -> dict[str, Any]:
    rows = search_places(
        query=q,
        category=category,
        max_price_vnd=max_price_vnd,
        open_after_hhmm=open_after_hhmm,
        near_place=near_place,
        radius_km=radius_km,
        limit=limit,
    )
    return {"count": len(rows), "places": rows}


# ------------------------- Conversations (SQLite history) -------------------------


@app.get("/api/conversations")
def api_list_conversations(limit: int = Query(default=50, ge=1, le=200)) -> dict[str, Any]:
    return {"conversations": get_store().list_conversations(limit=limit)}


@app.post("/api/conversations")
def api_create_conversation(req: ConversationCreateRequest | None = None) -> dict[str, Any]:
    title = (req.title if req and req.title else None) or "Cuộc trò chuyện mới"
    return {"conversation": get_store().create_conversation(title=title)}


@app.get("/api/conversations/{conv_id}")
def api_get_conversation(conv_id: str) -> dict[str, Any]:
    conv = get_store().get_conversation(conv_id, include_messages=True)
    if conv is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy cuộc trò chuyện.")
    return {"conversation": conv}


@app.patch("/api/conversations/{conv_id}")
def api_rename_conversation(conv_id: str, req: ConversationRenameRequest) -> dict[str, Any]:
    conv = get_store().rename_conversation(conv_id, req.title)
    if conv is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy cuộc trò chuyện.")
    return {"conversation": conv}


@app.delete("/api/conversations/{conv_id}")
def api_delete_conversation(conv_id: str) -> dict[str, Any]:
    ok = get_store().delete_conversation(conv_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Không tìm thấy cuộc trò chuyện.")
    return {"deleted": True, "id": conv_id}


# ------------------------- Unified Chat (REST + SSE) -------------------------


@app.post("/api/chat")
def api_chat(req: ChatRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    store = get_store()
    conv = store.ensure_conversation(req.session_id, first_query=req.query)
    sid = conv["id"]
    history = store.get_history_for_llm(sid)
    store.add_message(sid, "user", req.query, meta={"plan_action": req.plan_action} if req.plan_action else {})

    result, _ = _resume_active_hitl_turn(req, conv)
    if not result:
        result = run_agent(req.query, history=history, retriever=get_retriever())
        handoff_req = result.get("handoff_plan_request")
        if handoff_req or result.get("route") == "plan":
            result, _ = _run_handoff_planner(
                plan_request=str(handoff_req or req.query),
                original_query=req.query,
                conv_id=sid,
                prior_steps=list(result.get("trace_steps") or []),
                t0=t0,
            )

    trace_id = record_trace(
        name="agent_chat",
        input_data={"query": req.query, "session_id": sid},
        output_data=result["answer"],
        latency_ms=result["timings_ms"].get("total_ms", 0.0),
        metadata={"route": result["route"], "citations": len(result.get("citations") or []), "steps": result.get("trace_steps")},
    )
    meta = {
        "route": result.get("route"),
        "citations": result.get("citations", []),
        "sql_results": result.get("sql_results", []),
        "daily_clusters": result.get("daily_clusters", []),
        "trace_steps": result.get("trace_steps", []),
        "timings_ms": result.get("timings_ms", {}),
        "plan_status": result.get("plan_status"),
        "plan_thread_id": result.get("plan_thread_id"),
        "interrupt_type": result.get("interrupt_type"),
        "interrupt_question": result.get("interrupt_question"),
        "trace_id": trace_id,
    }
    store.add_message(sid, "assistant", result["answer"], meta=meta)
    return {**result, "session_id": sid, "conversation_title": conv["title"], "trace_id": trace_id}


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


@app.post("/api/chat/stream")
def api_chat_stream(req: ChatRequest):
    t0 = time.perf_counter()
    store = get_store()
    conv = store.ensure_conversation(req.session_id, first_query=req.query)
    sid = conv["id"]
    history = store.get_history_for_llm(sid)
    store.add_message(sid, "user", req.query, meta={"plan_action": req.plan_action} if req.plan_action else {})

    def _emit_plan_and_save(plan_res: dict[str, Any], ev_steps: list[tuple[str, dict[str, Any]]]):
        for ev, pl in ev_steps:
            yield _sse(ev, pl)
        ans = plan_res.get("answer", "")
        for i in range(0, len(ans), 40):
            yield _sse("token", {"text": ans[i : i + 40]})
        trace_id = record_trace(
            name="agent_chat_stream",
            input_data={"query": req.query, "session_id": sid},
            output_data=ans,
            latency_ms=plan_res["timings_ms"].get("total_ms", 0.0),
            metadata={"route": plan_res["route"], "plan_status": plan_res.get("plan_status")},
        )
        meta = {
            "route": plan_res.get("route"),
            "citations": plan_res.get("citations", []),
            "sql_results": plan_res.get("sql_results", []),
            "daily_clusters": plan_res.get("daily_clusters", []),
            "weather_forecast": plan_res.get("weather_forecast", []),
            "trace_steps": plan_res.get("trace_steps", []),
            "timings_ms": plan_res.get("timings_ms", {}),
            "plan_status": plan_res.get("plan_status"),
            "plan_thread_id": plan_res.get("plan_thread_id"),
            "interrupt_type": plan_res.get("interrupt_type"),
            "interrupt_question": plan_res.get("interrupt_question"),
            "trace_id": trace_id,
        }
        store.add_message(sid, "assistant", ans, meta=meta)
        yield _sse(
            "done",
            {**plan_res, "session_id": sid, "conversation_title": conv["title"], "trace_id": trace_id},
        )

    def gen():
        try:
            unified_res, ev_steps = _resume_active_hitl_turn(req, conv)
            if unified_res:
                yield from _emit_plan_and_save(unified_res, ev_steps)
                return

            for ev, payload in stream_agent_events(req.query, history=history, retriever=get_retriever()):
                if ev == "done":
                    handoff_req = payload.get("handoff_plan_request")
                    if handoff_req or payload.get("route") == "plan":
                        plan_res, plan_steps = _run_handoff_planner(
                            plan_request=str(handoff_req or req.query),
                            original_query=req.query,
                            conv_id=sid,
                            prior_steps=list(payload.get("trace_steps") or []),
                            t0=t0,
                        )
                        yield from _emit_plan_and_save(plan_res, plan_steps)
                        return

                    trace_id = record_trace(
                        name="agent_chat_stream",
                        input_data={"query": req.query, "session_id": sid},
                        output_data=payload["answer"],
                        latency_ms=payload["timings_ms"].get("total_ms", 0.0),
                        metadata={"route": payload["route"], "steps": payload["trace_steps"]},
                    )
                    meta = {
                        "route": payload.get("route"),
                        "citations": payload.get("citations", []),
                        "sql_results": payload.get("sql_results", []),
                        "daily_clusters": [],
                        "trace_steps": payload.get("trace_steps", []),
                        "timings_ms": payload.get("timings_ms", {}),
                        "trace_id": trace_id,
                    }
                    store.add_message(sid, "assistant", payload["answer"], meta=meta)
                    payload = {**payload, "session_id": sid, "conversation_title": conv["title"], "trace_id": trace_id}
                yield _sse(ev, payload)
        except Exception as e:  # noqa: BLE001
            yield _sse("error", {"message": str(e)[:300]})

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.post("/api/plan")
def api_plan(req: PlanRequest) -> dict[str, Any]:
    tid = req.thread_id or uuid.uuid4().hex[:12]
    res = start_plan(req.request, thread_id=tid, retriever=get_retriever())
    trace_id = record_trace(
        name="planner_start",
        input_data={"request": req.request, "thread_id": tid},
        output_data=res["state"].get("draft_itinerary") or res["state"].get("final_itinerary", ""),
        metadata={"status": res["status"]},
    )
    return {**res, "trace_id": trace_id}


@app.post("/api/plan/{thread_id}/resume")
def api_plan_resume(thread_id: str, req: ResumeRequest) -> dict[str, Any]:
    payload: dict[str, Any] = {"action": req.action}
    if req.feedback is not None:
        payload["feedback"] = req.feedback
    if req.answer is not None:
        payload["answer"] = req.answer
    res = resume_plan(thread_id=thread_id, resume_value=payload, retriever=get_retriever())
    trace_id = record_trace(
        name="planner_resume",
        input_data={"thread_id": thread_id, **payload},
        output_data=res["state"].get("final_itinerary") or res["state"].get("draft_itinerary", ""),
        metadata={"status": res["status"]},
    )
    return {**res, "trace_id": trace_id}
