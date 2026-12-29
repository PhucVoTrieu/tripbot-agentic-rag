"""Dự báo thời tiết Đà Lạt thời gian thực qua Open-Meteo API (miễn phí, không cần API key).

Hỗ trợ `start_date` (YYYY-MM-DD) tối đa 14 ngày tới, có RAM cache TTL 30 phút và fallback an toàn theo mùa.
"""

from __future__ import annotations

import time
from datetime import date, datetime, timedelta, timezone
from typing import Any

import httpx
from loguru import logger

DALAT_LAT = 11.9404
DALAT_LON = 108.4583
OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
_CACHE_TTL_S = 1800.0
_VN_TZ = timezone(timedelta(hours=7))  # UTC+7 (Việt Nam không có DST, không cần tzdata trên Windows)
_MAX_FORECAST_OFFSET_DAYS = 13

_WEATHER_CACHE: dict[tuple[int, str], tuple[float, list[dict[str, Any]]]] = {}

_RAINY_CODES = {61, 63, 65, 80, 81, 82, 95, 96, 99}

_WMO_VI: dict[int, str] = {
    0: "Trời quang, nắng đẹp",
    1: "Ít mây, nắng nhẹ",
    2: "Có mây rải rác",
    3: "Nhiều mây",
    45: "Sương mù sáng sớm",
    48: "Sương mù dày",
    51: "Mưa phùn nhẹ",
    53: "Mưa phùn vừa",
    55: "Mưa phùn dày",
    56: "Mưa phùn lạnh nhẹ",
    57: "Mưa phùn lạnh dày",
    61: "Mưa rào nhẹ",
    63: "Mưa rào vừa",
    65: "Mưa rào to",
    80: "Mưa rào rải rác nhẹ",
    81: "Mưa rào rải rác vừa",
    82: "Mưa rào rải rác rất to",
    95: "Mưa dông",
    96: "Mưa dông kèm mưa đá nhẹ",
    99: "Mưa dông kèm mưa đá mạnh",
}


def today_dalat() -> date:
    """Ngày hiện tại theo múi giờ Việt Nam (UTC+7)."""
    return datetime.now(_VN_TZ).date()


def clear_weather_cache() -> None:
    """Xoá cache dự báo thời tiết trong RAM (phục vụ kiểm thử)."""
    _WEATHER_CACHE.clear()


def _describe_wmo(code: int) -> str:
    if code in _WMO_VI:
        return _WMO_VI[code]
    if 1 <= code <= 3:
        return "Có mây, nắng nhẹ"
    if 51 <= code <= 57:
        return "Mưa phùn nhẹ"
    if 61 <= code <= 67 or 80 <= code <= 82:
        return "Mưa rào"
    if code >= 95:
        return "Mưa dông"
    return "Thời tiết mát mẻ"


def _build_advice(is_rainy: bool, temp_min_c: float, rain_prob_pct: int, weather_code: int) -> str:
    parts: list[str] = []
    if is_rainy:
        parts.append("Ưu tiên điểm trong nhà/có mái che (quán cà phê, chùa, nhà thờ, chợ), mang áo mưa và hạn chế đi đèo xa trơn trượt.")
    elif weather_code in (45, 48):
        parts.append("Sáng sớm có sương mù, đi săn mây đẹp nhưng chạy xe chậm và chú ý tầm nhìn.")
    elif 51 <= weather_code <= 57 or rain_prob_pct >= 30:
        parts.append("Có thể có mưa phùn/mưa nhẹ bất chợt, nên mang dù gấp hoặc áo mưa mỏng khi đi ngoài trời.")
    else:
        parts.append("Thuận lợi cho các điểm ngoài trời, săn mây và đi cung ngoại ô.")
    if temp_min_c <= 14.0:
        parts.append(f"Sáng sớm và tối khá lạnh (~{temp_min_c:.0f}°C), nên mang áo khoác ấm.")
    else:
        parts.append("Nên mang áo khoác nhẹ cho buổi tối.")
    return " ".join(parts)


def _fallback_forecast(
    days: int,
    start_date_obj: date | None = None,
    extra_note: str | None = None,
) -> list[dict[str, Any]]:
    base = start_date_obj or today_dalat()
    advice = _build_advice(False, 14.0, 20, 2)
    if extra_note:
        advice = f"{extra_note} {advice}"
    result: list[dict[str, Any]] = []
    for day in range(1, days + 1):
        d_str = (base + timedelta(days=day - 1)).isoformat()
        result.append(
            {
                "day": day,
                "date": d_str,
                "weather_code": 2,
                "condition": "Mát mẻ đặc trưng Đà Lạt (ước tính theo mùa)",
                "temp_min_c": 14.0,
                "temp_max_c": 23.0,
                "rain_prob_pct": 20,
                "rain_mm": 0.0,
                "is_rainy": False,
                "advice": advice,
                "source": "fallback",
            }
        )
    return result


def get_dalat_weather(
    days: int = 3,
    start_date: str | None = None,
    timeout_s: float = 6.0,
) -> list[dict[str, Any]]:
    """Lấy dự báo thời tiết Đà Lạt cho `days` ngày (1..7) tính từ `start_date` (YYYY-MM-DD) hoặc hôm nay."""
    n_days = max(1, min(int(days), 7))
    today_vn = today_dalat()
    target_date: date | None = None
    offset = 0
    norm_start = ""

    if start_date and str(start_date).strip():
        raw_s = str(start_date).strip()[:10]
        try:
            target_date = date.fromisoformat(raw_s)
            offset = (target_date - today_vn).days
            if offset < 0:
                offset = 0
                target_date = today_vn
            norm_start = target_date.isoformat()
        except ValueError:
            logger.warning("start_date không hợp lệ '{}', dùng ngày hôm nay", start_date)
            target_date = today_vn
            norm_start = ""

    if target_date is not None and offset > _MAX_FORECAST_OFFSET_DAYS:
        return _fallback_forecast(
            n_days,
            start_date_obj=target_date,
            extra_note="Ngày đi ngoài phạm vi dự báo 14 ngày, dùng ước tính theo mùa.",
        )

    cache_key = (n_days, norm_start)
    now = time.monotonic()
    cached = _WEATHER_CACHE.get(cache_key)
    if cached is not None and cached[0] > now:
        return [dict(item) for item in cached[1]]

    request_days = min(16, offset + n_days)
    params = {
        "latitude": DALAT_LAT,
        "longitude": DALAT_LON,
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,precipitation_sum",
        "timezone": "Asia/Ho_Chi_Minh",
        "forecast_days": request_days,
    }
    try:
        resp = httpx.get(OPEN_METEO_URL, params=params, timeout=timeout_s)
        if resp.status_code != 200:
            logger.warning("Open-Meteo trả mã {}: dùng fallback theo mùa", resp.status_code)
            return _fallback_forecast(n_days, start_date_obj=target_date or today_vn)

        payload = resp.json()
        daily = payload.get("daily") if isinstance(payload, dict) else None
        if not isinstance(daily, dict) or not daily.get("time"):
            logger.warning("Open-Meteo thiếu dữ liệu daily: dùng fallback theo mùa")
            return _fallback_forecast(n_days, start_date_obj=target_date or today_vn)

        times = daily["time"]
        codes = daily.get("weather_code") or []
        t_mins = daily.get("temperature_2m_min") or []
        t_maxs = daily.get("temperature_2m_max") or []
        r_probs = daily.get("precipitation_probability_max") or []
        r_sums = daily.get("precipitation_sum") or []

        end_idx = min(len(times), offset + n_days)
        forecast: list[dict[str, Any]] = []
        for idx in range(offset, end_idx):
            code = int(codes[idx]) if idx < len(codes) and codes[idx] is not None else 2
            t_min = round(float(t_mins[idx]), 1) if idx < len(t_mins) and t_mins[idx] is not None else 14.0
            t_max = round(float(t_maxs[idx]), 1) if idx < len(t_maxs) and t_maxs[idx] is not None else 23.0
            rain_prob = int(round(float(r_probs[idx]))) if idx < len(r_probs) and r_probs[idx] is not None else 0
            rain_mm = round(float(r_sums[idx]), 1) if idx < len(r_sums) and r_sums[idx] is not None else 0.0
            is_rainy = (rain_prob >= 50) or (rain_mm >= 5.0) or (code in _RAINY_CODES)
            forecast.append(
                {
                    "day": len(forecast) + 1,
                    "date": str(times[idx]),
                    "weather_code": code,
                    "condition": _describe_wmo(code),
                    "temp_min_c": t_min,
                    "temp_max_c": t_max,
                    "rain_prob_pct": rain_prob,
                    "rain_mm": rain_mm,
                    "is_rainy": is_rainy,
                    "advice": _build_advice(is_rainy, t_min, rain_prob, code),
                    "source": "open-meteo",
                }
            )

        if not forecast:
            return _fallback_forecast(n_days, start_date_obj=target_date or today_vn)

        _WEATHER_CACHE[cache_key] = (now + _CACHE_TTL_S, forecast)
        return [dict(item) for item in forecast]
    except Exception as exc:  # noqa: BLE001
        logger.warning("Lỗi gọi Open-Meteo ({}): dùng fallback theo mùa", exc)
        return _fallback_forecast(n_days, start_date_obj=target_date or today_vn)


def format_weather_summary(forecast: list[dict[str, Any]]) -> str:
    """Định dạng tóm tắt dự báo thời tiết theo từng ngày cho prompt LLM."""
    if not forecast:
        return "(không có dữ liệu thời tiết)"
    lines: list[str] = []
    for item in forecast:
        rain_tag = " [NGÀY MƯA]" if item.get("is_rainy") else ""
        date_str = item.get("date") or f"Ngày {item.get('day')}"
        rain_mm = item.get("rain_mm", 0.0)
        lines.append(
            f"- Ngày {item.get('day')} ({date_str}){rain_tag}: {item.get('condition')}, "
            f"{item.get('temp_min_c')}–{item.get('temp_max_c')}°C, "
            f"khả năng mưa {item.get('rain_prob_pct')}% ({rain_mm} mm). "
            f"Gợi ý: {item.get('advice')}"
        )
    return "\n".join(lines)
