from __future__ import annotations

from datetime import timedelta

import httpx

from tripbot import weather


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload

    def json(self) -> dict:
        return self._payload


def test_get_dalat_weather_parses_rain_and_caches(monkeypatch):
    weather.clear_weather_cache()
    calls = {"n": 0}

    def fake_get(url: str, params: dict, timeout: float = 6.0):
        calls["n"] += 1
        assert "open-meteo.com" in url
        assert params["forecast_days"] == 2
        return _FakeResponse(
            200,
            {
                "daily": {
                    "time": ["2026-12-28", "2026-12-29"],
                    "weather_code": [45, 63],
                    "temperature_2m_min": [12.0, 13.5],
                    "temperature_2m_max": [23.5, 20.0],
                    "precipitation_probability_max": [15, 80],
                    "precipitation_sum": [0.0, 9.2],
                }
            },
        )

    monkeypatch.setattr(weather.httpx, "get", fake_get)
    f1 = weather.get_dalat_weather(days=2)
    assert len(f1) == 2
    assert f1[0]["source"] == "open-meteo"
    assert f1[0]["condition"] == "Sương mù sáng sớm"
    assert f1[0]["is_rainy"] is False
    assert f1[1]["condition"] == "Mưa rào vừa"
    assert f1[1]["is_rainy"] is True
    assert f1[1]["rain_prob_pct"] == 80
    assert calls["n"] == 1

    f2 = weather.get_dalat_weather(days=2)
    assert f2 == f1
    assert calls["n"] == 1

    summary = weather.format_weather_summary(f1)
    assert "NGÀY MƯA" in summary and "2026-12-29" in summary


def test_get_dalat_weather_start_date_and_out_of_range(monkeypatch):
    weather.clear_weather_cache()
    today = weather.today_dalat()
    tomorrow = today + timedelta(days=1)
    captured_days = []

    def fake_get(_url: str, params: dict, timeout: float = 6.0):
        captured_days.append(params["forecast_days"])
        times = [(today + timedelta(days=i)).isoformat() for i in range(params["forecast_days"])]
        return _FakeResponse(
            200,
            {
                "daily": {
                    "time": times,
                    "weather_code": [0, 61, 45][: len(times)],
                    "temperature_2m_min": [12.0, 13.0, 14.0][: len(times)],
                    "temperature_2m_max": [23.0, 20.0, 22.0][: len(times)],
                    "precipitation_probability_max": [5, 75, 10][: len(times)],
                    "precipitation_sum": [0.0, 6.0, 0.0][: len(times)],
                }
            },
        )

    monkeypatch.setattr(weather.httpx, "get", fake_get)
    res = weather.get_dalat_weather(days=2, start_date=tomorrow.isoformat())
    assert captured_days == [3]  # offset 1 + 2 ngày
    assert len(res) == 2
    assert res[0]["day"] == 1 and res[0]["date"] == tomorrow.isoformat() and res[0]["is_rainy"] is True
    assert res[1]["day"] == 2 and res[1]["condition"] == "Sương mù sáng sớm"

    far_future = (today + timedelta(days=30)).isoformat()
    res_far = weather.get_dalat_weather(days=2, start_date=far_future)
    assert len(res_far) == 2
    assert all(x["source"] == "fallback" for x in res_far)
    assert res_far[0]["date"] == far_future
    assert "ngoài phạm vi dự báo 14 ngày" in res_far[0]["advice"]


def test_get_dalat_weather_fallback_on_timeout_not_cached(monkeypatch):
    weather.clear_weather_cache()
    calls = {"n": 0}

    def boom(_url: str, params: dict, timeout: float = 6.0):
        calls["n"] += 1
        raise httpx.ConnectTimeout("timeout")

    monkeypatch.setattr(weather.httpx, "get", boom)
    f1 = weather.get_dalat_weather(days=3)
    assert len(f1) == 3
    assert all(item["source"] == "fallback" for item in f1)
    assert all(item["is_rainy"] is False for item in f1)
    assert calls["n"] == 1

    f2 = weather.get_dalat_weather(days=3)
    assert len(f2) == 3
    assert calls["n"] == 2
