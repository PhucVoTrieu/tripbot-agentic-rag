"""Lưu lịch sử hội thoại bền vững bằng SQLite (`data/chat_history.db`).

Thiết kế:
* Bật `WAL` (Write-Ahead Logging) để đọc/ghi song song mượt hơn trên FastAPI.
* 2 bảng quan hệ: `conversations` (kèm trạng thái `active_plan_thread_id` cho HITL) và `messages` (lưu kèm `meta_json`: citations, sql_results, daily_clusters, trace_steps...).
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tripbot.config import settings

DEFAULT_TITLE = "Cuộc trò chuyện mới"


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _shorten_title(text: str, max_len: int = 55) -> str:
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return DEFAULT_TITLE
    return cleaned if len(cleaned) <= max_len else cleaned[: max_len - 1].rstrip() + "…"


def _format_meta_context(meta: dict[str, Any]) -> str:
    """Tạo tóm tắt ngắn các địa điểm đã đánh số trên bản đồ để LLM hiểu khi user hỏi 'quán số 5'."""
    if not isinstance(meta, dict):
        return ""
    clusters = [c for c in (meta.get("daily_clusters") or []) if isinstance(c, dict) and (c.get("pois") or [])]
    if clusters:
        day_parts: list[str] = []
        for c in clusters:
            pois = [p for p in (c.get("pois") or []) if isinstance(p, dict) and p.get("name")]
            if not pois:
                continue
            numbered = " | ".join(f"{i}. {p['name']}" for i, p in enumerate(pois, start=1))
            day_parts.append(f"Ngày {c.get('day')}: {numbered}")
        if day_parts:
            return "[Các điểm đã đánh số trên bản đồ lịch trình: " + "; ".join(day_parts) + "]"

    sql_rows = [r for r in (meta.get("sql_results") or []) if isinstance(r, dict) and r.get("name")]
    if not sql_rows:
        return ""
    with_coords = [r for r in sql_rows if r.get("lat") is not None and r.get("lon") is not None]
    display_rows = with_coords if with_coords else sql_rows
    numbered = " | ".join(f"{i}. {r['name']}" for i, r in enumerate(display_rows, start=1))
    return f"[Danh sách địa điểm đã hiển thị đánh số trên bản đồ: {numbered}]"


class ChatStore:
    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else settings.chat_db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(str(self.db_path), timeout=10.0)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA foreign_keys=ON")
        return con

    def _init_db(self) -> None:
        with self._connect() as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    active_plan_thread_id TEXT,
                    active_plan_type TEXT
                )
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    meta_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            con.execute(
                "CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id, id)"
            )

    def create_conversation(self, conv_id: str | None = None, title: str = DEFAULT_TITLE) -> dict[str, Any]:
        cid = conv_id or uuid.uuid4().hex[:12]
        now = _now_iso()
        t = (title or DEFAULT_TITLE).strip() or DEFAULT_TITLE
        with self._connect() as con:
            con.execute(
                """
                INSERT INTO conversations (id, title, created_at, updated_at, active_plan_thread_id, active_plan_type)
                VALUES (?, ?, ?, ?, NULL, NULL)
                """,
                (cid, t, now, now),
            )
        return {
            "id": cid,
            "title": t,
            "created_at": now,
            "updated_at": now,
            "active_plan_thread_id": None,
            "active_plan_type": None,
            "message_count": 0,
        }

    def ensure_conversation(self, conv_id: str | None, first_query: str | None = None) -> dict[str, Any]:
        if conv_id:
            existing = self.get_conversation(conv_id, include_messages=False)
            if existing is not None:
                if existing["title"] == DEFAULT_TITLE and first_query:
                    updated = self.rename_conversation(conv_id, _shorten_title(first_query))
                    if updated is not None:
                        return updated
                return existing
        title = _shorten_title(first_query) if first_query else DEFAULT_TITLE
        return self.create_conversation(conv_id=conv_id, title=title)

    def list_conversations(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as con:
            rows = con.execute(
                """
                SELECT c.id, c.title, c.created_at, c.updated_at,
                       c.active_plan_thread_id, c.active_plan_type,
                       COUNT(m.id) AS message_count
                FROM conversations c
                LEFT JOIN messages m ON m.conversation_id = c.id
                GROUP BY c.id
                ORDER BY c.updated_at DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_conversation(self, conv_id: str, include_messages: bool = True) -> dict[str, Any] | None:
        with self._connect() as con:
            row = con.execute(
                """
                SELECT id, title, created_at, updated_at, active_plan_thread_id, active_plan_type
                FROM conversations WHERE id = ?
                """,
                (conv_id,),
            ).fetchone()
            if row is None:
                return None
            conv = dict(row)
            if not include_messages:
                return conv
            msg_rows = con.execute(
                """
                SELECT id, role, content, meta_json, created_at
                FROM messages WHERE conversation_id = ? ORDER BY id ASC
                """,
                (conv_id,),
            ).fetchall()
        messages: list[dict[str, Any]] = []
        for mr in msg_rows:
            try:
                meta = json.loads(mr["meta_json"]) if mr["meta_json"] else {}
            except Exception:  # noqa: BLE001
                meta = {}
            messages.append(
                {
                    "id": mr["id"],
                    "role": mr["role"],
                    "content": mr["content"],
                    "meta": meta,
                    "created_at": mr["created_at"],
                }
            )
        conv["messages"] = messages
        conv["message_count"] = len(messages)
        return conv

    def rename_conversation(self, conv_id: str, title: str) -> dict[str, Any] | None:
        clean = " ".join((title or "").split())[:80] or DEFAULT_TITLE
        now = _now_iso()
        with self._connect() as con:
            cur = con.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                (clean, now, conv_id),
            )
            if cur.rowcount == 0:
                return None
        return self.get_conversation(conv_id, include_messages=False)

    def delete_conversation(self, conv_id: str) -> bool:
        with self._connect() as con:
            cur = con.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))
            return cur.rowcount > 0

    def add_message(self, conv_id: str, role: str, content: str, meta: dict[str, Any] | None = None) -> dict[str, Any]:
        now = _now_iso()
        meta_obj = meta or {}
        meta_json = json.dumps(meta_obj, ensure_ascii=False, default=str)
        with self._connect() as con:
            cur = con.execute(
                """
                INSERT INTO messages (conversation_id, role, content, meta_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (conv_id, role, content, meta_json, now),
            )
            con.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conv_id))
            mid = cur.lastrowid
        return {"id": mid, "role": role, "content": content, "meta": meta_obj, "created_at": now}

    def get_history_for_llm(self, conv_id: str, limit: int = 12) -> list[dict[str, str]]:
        with self._connect() as con:
            rows = con.execute(
                """
                SELECT role, content, meta_json FROM (
                    SELECT id, role, content, meta_json FROM messages
                    WHERE conversation_id = ?
                    ORDER BY id DESC LIMIT ?
                ) ORDER BY id ASC
                """,
                (conv_id, int(limit)),
            ).fetchall()
        history: list[dict[str, str]] = []
        for r in rows:
            content = str(r["content"] or "")
            if r["role"] == "assistant" and r["meta_json"]:
                try:
                    meta = json.loads(r["meta_json"])
                except Exception:  # noqa: BLE001
                    meta = {}
                meta_ctx = _format_meta_context(meta)
                if meta_ctx:
                    content = f"{content}\n\n{meta_ctx}" if content else meta_ctx
            history.append({"role": r["role"], "content": content})
        return history

    def set_active_plan(self, conv_id: str, thread_id: str | None, plan_type: str | None) -> None:
        now = _now_iso()
        with self._connect() as con:
            con.execute(
                """
                UPDATE conversations
                SET active_plan_thread_id = ?, active_plan_type = ?, updated_at = ?
                WHERE id = ?
                """,
                (thread_id, plan_type, now, conv_id),
            )
