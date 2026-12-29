from __future__ import annotations

import httpx

from tripbot import routing


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload

    def json(self) -> dict:
        return self._payload


def test_fetch_osrm_route_swaps_lon_lat_and_caches(monkeypatch):
    routing.clear_route_cache()
    calls = {"n": 0, "url": ""}

    def fake_get(url: str, timeout: float = 8.0):
        calls["n"] += 1
        calls["url"] = url
        return _FakeResponse(
            200,
            {
                "routes": [
                    {
                        "distance": 4321.5,
                        "duration": 295.0,
                        "geometry": {
                            "type": "LineString",
                            "coordinates": [
                                [108.4454, 11.9450],
                                [108.4420, 11.9425],
                                [108.4383, 11.9404],
                            ],
                        },
                    }
                ]
            },
        )

    monkeypatch.setattr(routing.httpx, "get", fake_get)
    coords = [(11.9450, 108.4454), (11.9404, 108.4383)]

    r1 = routing.fetch_osrm_route(coords)
    assert r1["source"] == "osrm"
    assert r1["distance_km"] == 4.3
    assert r1["duration_min"] == 5
    # GeoJSON [lon, lat] phải được đảo thành Leaflet [lat, lon]
    assert r1["geometry"] == [
        [11.9450, 108.4454],
        [11.9425, 108.4420],
        [11.9404, 108.4383],
    ]
    assert "108.445400,11.945000;108.438300,11.940400" in calls["url"]
    assert "overview=full" in calls["url"]
    assert calls["n"] == 1

    # Lần 2 với cùng toạ độ phải trúng RAM cache
    r2 = routing.fetch_osrm_route(coords)
    assert r2 == r1
    assert calls["n"] == 1


def test_fetch_osrm_route_falls_back_to_haversine_on_error(monkeypatch):
    routing.clear_route_cache()

    def boom(_url: str, timeout: float = 8.0):
        raise httpx.ConnectTimeout("timeout")

    monkeypatch.setattr(routing.httpx, "get", boom)
    coords = [(11.9450, 108.4454), (11.9404, 108.4383)]
    res = routing.fetch_osrm_route(coords)

    assert res["source"] == "haversine"
    assert res["distance_km"] > 0
    assert res["duration_min"] >= 1
    assert res["geometry"] == [[11.9450, 108.4454], [11.9404, 108.4383]]


def test_fetch_osrm_route_single_point():
    routing.clear_route_cache()
    res = routing.fetch_osrm_route([(11.9450, 108.4454)])
    assert res["source"] == "haversine"
    assert res["distance_km"] == 0.0
    assert res["duration_min"] == 0
    assert res["geometry"] == [[11.9450, 108.4454]]


def test_enrich_clusters_with_osrm_does_not_mutate_input():
    original = [
        {
            "day": 1,
            "est_distance_km": 1.2,
            "pois": [
                {"place_id": "p1", "name": "Hồ Xuân Hương", "lat": 11.9450, "lon": 108.4454},
                {"place_id": "p2", "name": "Chợ đêm Đà Lạt", "lat": 11.9404, "lon": 108.4383},
            ],
        },
        {
            "day": 2,
            "est_distance_km": 0.0,
            "pois": [],
        },
    ]

    def fake_fetch(coords):
        if len(coords) < 2:
            return {"source": "haversine", "distance_km": 0.0, "duration_min": 0, "geometry": []}
        return {
            "source": "osrm",
            "distance_km": 2.4,
            "duration_min": 6,
            "geometry": [[11.9450, 108.4454], [11.9430, 108.4410], [11.9404, 108.4383]],
        }

    enriched = routing.enrich_clusters_with_osrm(original, fetch_fn=fake_fetch)
    assert "route_geometry" not in original[0]
    assert enriched[0]["route_source"] == "osrm"
    assert enriched[0]["osrm_distance_km"] == 2.4
    assert enriched[0]["osrm_duration_min"] == 6
    assert len(enriched[0]["route_geometry"]) == 3
    assert enriched[1]["route_source"] == "haversine"
    assert enriched[1]["route_geometry"] == []


def test_enrich_clusters_with_osrm_prepends_start_point_and_closes_loop():
    captured: list[list[tuple[float, float]]] = []

    def fake_fetch(coords):
        captured.append(list(coords))
        return {"source": "osrm", "distance_km": 6.2, "duration_min": 12, "geometry": [[lat, lon] for lat, lon in coords]}

    clusters = [
        {
            "day": 1,
            "return_to_start": True,
            "start_point": {"place_id": "osm:n4426128791", "name": "Quảng trường Lâm Viên", "lat": 11.9388, "lon": 108.4450},
            "pois": [
                {"place_id": "p1", "name": "Chợ Đà Lạt", "lat": 11.9418, "lon": 108.4371},
                {"place_id": "p2", "name": "Nhà thờ Con Gà", "lat": 11.9367, "lon": 108.4368},
            ],
        }
    ]
    enriched = routing.enrich_clusters_with_osrm(clusters, fetch_fn=fake_fetch)
    assert len(captured) == 1
    assert captured[0] == [
        (11.9388, 108.4450),
        (11.9418, 108.4371),
        (11.9367, 108.4368),
        (11.9388, 108.4450),
    ]
    assert [p["place_id"] for p in enriched[0]["pois"]] == ["p1", "p2"]
    assert enriched[0]["return_to_start"] is True
