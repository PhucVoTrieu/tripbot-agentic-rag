"""Observability: Langfuse (nếu có key trong .env) + local JSONL trace log (`data/traces/traces.jsonl`)."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from typing import Any

from loguru import logger

from tripbot.config import settings

_LANGFUSE_CLIENT: Any = None
_LANGFUSE_TRIED = False


def _get_langfuse() -> Any:
    global _LANGFUSE_CLIENT, _LANGFUSE_TRIED
    if _LANGFUSE_TRIED:
        return _LANGFUSE_CLIENT
    _LANGFUSE_TRIED = True
    if settings.langfuse_public_key and settings.langfuse_secret_key:
        try:
            from langfuse import Langfuse

            _LANGFUSE_CLIENT = Langfuse(
                public_key=settings.langfuse_public_key,
                secret_key=settings.langfuse_secret_key,
                host=settings.langfuse_host,
            )
            logger.info("Đã bật Langfuse observability ({})", settings.langfuse_host)
        except Exception as e:  # noqa: BLE001
            logger.warning("Không khởi tạo được Langfuse: {}", str(e)[:120])
            _LANGFUSE_CLIENT = None
    return _LANGFUSE_CLIENT


def record_trace(
    name: str,
    input_data: Any,
    output_data: Any,
    latency_ms: float = 0.0,
    metadata: dict[str, Any] | None = None,
    usage: dict[str, int] | None = None,
) -> str:
    """Ghi trace JSONL cục bộ (luôn bật) và đẩy lên Langfuse nếu có key."""
    trace_id = uuid.uuid4().hex
    rec = {
        "trace_id": trace_id,
        "name": name,
        "timestamp": datetime.now(UTC).isoformat(),
        "latency_ms": round(float(latency_ms), 1),
        "input": input_data,
        "output": output_data if not isinstance(output_data, str) else output_data[:1200],
        "metadata": metadata or {},
        "usage": usage or {},
    }
    try:
        settings.traces_dir.mkdir(parents=True, exist_ok=True)
        with (settings.traces_dir / "traces.jsonl").open("a", encoding="utf8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    except Exception as e:  # noqa: BLE001
        logger.warning("Ghi local trace lỗi: {}", str(e)[:120])

    lf = _get_langfuse()
    if lf is not None:
        try:
            if hasattr(lf, "create_event"):
                lf.create_event(
                    name=name,
                    input=input_data,
                    output=output_data,
                    metadata={"latency_ms": latency_ms, **(metadata or {}), "usage": usage or {}},
                )
                lf.flush()
        except Exception as e:  # noqa: BLE001
            logger.warning("Langfuse push lỗi: {}", str(e)[:120])
    return trace_id
