"""Tính tuyến đường thực tế qua OSRM (Open Source Routing Machine) với fallback Haversine và RAM cache."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import httpx
from loguru import logger

from tripbot.tools import haversine_km

OSRM_BASE_URL = "https://router.project-osrm.org/route/v1/driving"

_ROUTE_CACHE: dict[tuple[tuple[float, float], ...], dict[str, Any]] = {}


def clear_route_cache() -> None:
    """Xoá cache tuyến OSRM trong RAM (phục vụ kiểm thử)."""
    _ROUTE_CACHE.clear()


def _haversine_fallback(coords: list[tuple[float, float]]) -> dict[str, Any]:
    total_km = 0.0
    for i in range(1, len(coords)):
        total_km += haversine_km(coords[i - 1][0], coords[i - 1][1], coords[i][0], coords[i][1])
    dist_km = round(total_km, 1)
    duration_min = max(1, round((total_km / 25.0) * 60.0)) if total_km > 0 else 0
    return {
        "source": "haversine",
        "distance_km": dist_km,
        "duration_min": duration_min,
        "geometry": [[float(lat), float(lon)] for lat, lon in coords],
    }


def _copy_route(route: dict[str, Any]) -> dict[str, Any]:
    return {
        "source": route["source"],
        "distance_km": route["distance_km"],
        "duration_min": route["duration_min"],
        "geometry": [list(pt) for pt in route["geometry"]],
    }


def fetch_osrm_route(coords: list[tuple[float, float]], timeout_s: float = 8.0) -> dict[str, Any]:
    """Lấy tuyến xe ô tô/xe máy từ OSRM cho danh sách toạ độ `(lat, lon)`.

    OSRM/GeoJSON dùng thứ tự `[lon, lat]`, trong khi Leaflet dùng `[lat, lon]`,
    nên hàm này tự động hoán đổi toạ độ trước khi trả về.
    """
    clean_coords = [(float(lat), float(lon)) for lat, lon in coords]
    if len(clean_coords) < 2:
        return {
            "source": "haversine",
            "distance_km": 0.0,
            "duration_min": 0,
            "geometry": [[lat, lon] for lat, lon in clean_coords],
        }

    cache_key = tuple((round(lat, 5), round(lon, 5)) for lat, lon in clean_coords)
    cached = _ROUTE_CACHE.get(cache_key)
    if cached is not None:
        return _copy_route(cached)

    # OSRM nhận lon,lat cách nhau bởi dấu ';'
    waypoints = ";".join(f"{lon:.6f},{lat:.6f}" for lat, lon in clean_coords)
    url = f"{OSRM_BASE_URL}/{waypoints}?overview=full&geometries=geojson"

    try:
        resp = httpx.get(url, timeout=timeout_s)
        if resp.status_code != 200:
            logger.warning("OSRM trả mã {}: fallback về Haversine", resp.status_code)
            return _haversine_fallback(clean_coords)

        data = resp.json()
        routes = data.get("routes") if isinstance(data, dict) else None
        if not routes:
            logger.warning("OSRM không trả về tuyến hợp lệ: fallback về Haversine")
            return _haversine_fallback(clean_coords)

        best = routes[0]
        raw_geom = ((best.get("geometry") or {}).get("coordinates")) or []
        if not raw_geom:
            logger.warning("OSRM thiếu geometry.coordinates: fallback về Haversine")
            return _haversine_fallback(clean_coords)

        # Hoán đổi GeoJSON [lon, lat] -> Leaflet [lat, lon]
        geometry = [[float(pt[1]), float(pt[0])] for pt in raw_geom if len(pt) >= 2]
        if not geometry:
            return _haversine_fallback(clean_coords)

        distance_km = round(float(best.get("distance") or 0.0) / 1000.0, 1)
        duration_min = max(1, round(float(best.get("duration") or 0.0) / 60.0))
        result = {
            "source": "osrm",
            "distance_km": distance_km,
            "duration_min": duration_min,
            "geometry": geometry,
        }
        _ROUTE_CACHE[cache_key] = result
        return _copy_route(result)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Lỗi gọi OSRM ({}): fallback về Haversine", exc)
        return _haversine_fallback(clean_coords)


def enrich_clusters_with_osrm(
    clusters: list[dict[str, Any]],
    fetch_fn: Callable[[list[tuple[float, float]]], dict[str, Any]] = fetch_osrm_route,
) -> list[dict[str, Any]]:
    """Bổ sung tuyến đường thực tế OSRM (hoặc fallback Haversine) cho từng ngày mà không sửa input."""
    enriched: list[dict[str, Any]] = []
    for cluster in clusters:
        stop_coords = [
            (float(p["lat"]), float(p["lon"]))
            for p in (cluster.get("pois") or [])
            if p.get("lat") is not None and p.get("lon") is not None
        ]
        sp = cluster.get("start_point")
        if isinstance(sp, dict) and sp.get("lat") is not None and sp.get("lon") is not None:
            sp_coord = (float(sp["lat"]), float(sp["lon"]))
            coords = [sp_coord, *stop_coords]
            if cluster.get("return_to_start") and stop_coords:
                coords.append(sp_coord)
        else:
            coords = stop_coords
            # Khi khứ hồi mà không tách riêng start_point, nối thêm điểm đầu vào cuối
            if cluster.get("return_to_start") and len(coords) >= 2 and coords[0] != coords[-1]:
                coords = [*coords, coords[0]]
        route = fetch_fn(coords)
        enriched.append(
            {
                **cluster,
                "route_source": route["source"],
                "osrm_distance_km": route["distance_km"],
                "osrm_duration_min": route["duration_min"],
                "route_geometry": route["geometry"],
            }
        )
    return enriched
