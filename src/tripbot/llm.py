"""Tầng gọi Gemini dùng chung (JSON Structured Output, Text, và Native Tool Calling) có retry & fallback model."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel

from tripbot.config import settings


def _models_order() -> list[str]:
    order = [settings.gemini_fallback_model]
    if settings.gemini_model != settings.gemini_fallback_model:
        order.append(settings.gemini_model)
    return order


def _extract_text_parts(content: Any) -> str:
    if not content or not getattr(content, "parts", None):
        return ""
    texts = [str(p.text) for p in content.parts if getattr(p, "text", None)]
    return "\n".join(texts).strip()


def call_gemini_json(system: str, prompt: str, schema: type[BaseModel]) -> BaseModel:
    """Gọi Gemini trả về Pydantic Structured Output với fallback model và retry backoff."""
    from google import genai
    from google.genai import errors, types

    client = genai.Client(api_key=settings.gemini_api_key, http_options=types.HttpOptions(timeout=60_000))
    cfg = types.GenerateContentConfig(
        system_instruction=system,
        response_mime_type="application/json",
        response_schema=schema,
        temperature=0.0,
    )
    last: Exception | None = None
    for model in _models_order():
        for attempt in range(3):
            try:
                resp = client.models.generate_content(model=model, contents=prompt, config=cfg)
                return resp.parsed or schema.model_validate_json(resp.text)
            except errors.APIError as e:
                last = e
                if e.code == 404:
                    break
                if e.code in (429, 500, 503, 504):
                    time.sleep(3 * (attempt + 1))
                    continue
                raise
            except Exception as e:  # noqa: BLE001
                last = e
                time.sleep(2)
    raise RuntimeError(f"Gemini JSON lỗi: {last}")


def call_gemini_text(system: str, prompt: str, temperature: float = 0.2) -> str:
    """Gọi Gemini sinh văn bản thuần với fallback model và retry backoff."""
    from google import genai
    from google.genai import errors, types

    client = genai.Client(api_key=settings.gemini_api_key, http_options=types.HttpOptions(timeout=60_000))
    cfg = types.GenerateContentConfig(system_instruction=system, temperature=temperature)
    last: Exception | None = None
    for model in _models_order():
        for attempt in range(3):
            try:
                resp = client.models.generate_content(model=model, contents=prompt, config=cfg)
                return (resp.text or "").strip()
            except errors.APIError as e:
                last = e
                if e.code == 404:
                    break
                if e.code in (429, 500, 503, 504):
                    time.sleep(3 * (attempt + 1))
                    continue
                raise
            except Exception as e:  # noqa: BLE001
                last = e
                time.sleep(2)
    raise RuntimeError(f"Gemini text lỗi: {last}")


def call_gemini_with_tools(
    system: str,
    contents: list[Any],
    tools: list[Callable[..., str]],
    temperature: float = 0.1,
) -> dict[str, Any]:
    """Gọi Gemini với Native Function Calling (tắt auto-calling để LangGraph kiểm soát vòng lặp)."""
    from google import genai
    from google.genai import errors, types

    client = genai.Client(api_key=settings.gemini_api_key, http_options=types.HttpOptions(timeout=60_000))
    cfg = types.GenerateContentConfig(
        system_instruction=system,
        tools=tools,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        temperature=temperature,
    )
    last: Exception | None = None
    for model in _models_order():
        for attempt in range(3):
            try:
                resp = client.models.generate_content(model=model, contents=contents, config=cfg)
                cand_content = resp.candidates[0].content if resp.candidates else None
                tool_calls: list[dict[str, Any]] = []
                for fc in resp.function_calls or []:
                    tool_calls.append({"name": str(fc.name), "args": dict(fc.args or {})})
                return {
                    "text": _extract_text_parts(cand_content),
                    "tool_calls": tool_calls,
                    "model_content": cand_content,
                }
            except errors.APIError as e:
                last = e
                if e.code == 404:
                    break
                if e.code in (429, 500, 503, 504):
                    time.sleep(3 * (attempt + 1))
                    continue
                raise
            except Exception as e:  # noqa: BLE001
                last = e
                time.sleep(2)
    raise RuntimeError(f"Gemini tool-calling lỗi: {last}")
