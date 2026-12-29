"""OpenStreetMap qua Overpass API: xương sống POI có cấu trúc (toạ độ, loại, giờ mở cửa, SĐT).

Giấy phép: ODbL - phải ghi attribution "© OpenStreetMap contributors" (xem DATA_CARD).
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime

import httpx
from loguru import logger

from tripbot.config import DALAT_BBOX, settings
from tripbot.schemas import OpeningHours, Place, PlaceCategory, SourceRef
from tripbot.textutil import normalize_name, tidy

OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]

QUERY = """
[out:json][timeout:240];
(
  nwr["tourism"~"^(attraction|viewpoint|museum|gallery|zoo|theme_park|hotel|hostel|guest_house|motel|apartment|chalet|camp_site|artwork|information)$"]["name"]({bbox});
  nwr["amenity"~"^(restaurant|cafe|bar|pub|fast_food|food_court|ice_cream|place_of_worship|monastery|marketplace|nightclub|cinema|theatre|spa|bus_station)$"]["name"]({bbox});
  nwr["leisure"~"^(park|garden|nature_reserve|resort|water_park|golf_course|playground)$"]["name"]({bbox});
  nwr["place"="square"]["name"]({bbox});
  nwr["railway"="station"]["name"]({bbox});
  nwr["aerialway"="station"]["name"]({bbox});
  nwr["aeroway"="aerodrome"]["name"]({bbox});
  nwr["historic"]["name"]({bbox});
  nwr["natural"~"^(waterfall|peak|water|spring|cave_entrance)$"]["name"]({bbox});
  nwr["waterway"="waterfall"]["name"]({bbox});
  nwr["shop"~"^(mall|supermarket|farm|florist|bakery|confectionery|gift|souvenir)$"]["name"]({bbox});
  nwr["man_made"~"^(tower|lighthouse)$"]["name"]({bbox});
);
out center tags;
"""


def category_of(tags: dict[str, str]) -> tuple[PlaceCategory, str | None]:
    a, t, le = tags.get("amenity"), tags.get("tourism"), tags.get("leisure")
    if a == "cafe":
        return PlaceCategory.cafe, a
    if a in ("restaurant", "fast_food", "food_court", "ice_cream"):
        return PlaceCategory.restaurant, a
    if a in ("bar", "pub", "nightclub"):
        return PlaceCategory.bar, a
    if t in ("hotel", "hostel", "guest_house", "motel", "apartment", "chalet", "camp_site") or le == "resort":
        return PlaceCategory.lodging, t or le
    if a in ("place_of_worship", "monastery"):
        return PlaceCategory.religious, tags.get("religion") or a
    if tags.get("natural") or tags.get("waterway") or le in ("nature_reserve",):
        return PlaceCategory.nature, tags.get("natural") or tags.get("waterway")
    if tags.get("shop") or a == "marketplace":
        return PlaceCategory.shopping, tags.get("shop") or a
    if a in ("cinema", "theatre", "spa") or le in ("water_park", "golf_course", "playground"):
        return PlaceCategory.entertainment, a or le
    if tags.get("place") == "square":
        return PlaceCategory.attraction, "square"
    if tags.get("aerialway") == "station":
        return PlaceCategory.attraction, "cable_car"
    if t or le in ("park", "garden") or tags.get("historic"):
        return PlaceCategory.attraction, t or le or tags.get("historic")
    if tags.get("railway") == "station":
        return PlaceCategory.other, "station"
    if a == "bus_station":
        return PlaceCategory.other, "bus_station"
    if tags.get("aeroway") == "aerodrome":
        return PlaceCategory.other, "aerodrome"
    return PlaceCategory.other, None


def fetch_osm(force: bool = False) -> None:
    raw_path = settings.raw_dir / "osm" / "overpass_dalat.json"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if raw_path.exists() and not force:
        logger.info("OSM đã có cache: {}", raw_path)
    else:
        bbox = ",".join(str(x) for x in DALAT_BBOX)
        q = QUERY.format(bbox=bbox)
        last: Exception | None = None
        for round_ in range(4):
            for ep in OVERPASS_ENDPOINTS:
                try:
                    logger.info("Overpass (lượt {}): {}", round_ + 1, ep)
                    r = httpx.post(ep, data={"data": q}, timeout=300, headers={"User-Agent": settings.user_agent})
                    r.raise_for_status()
                    payload = r.json()  # endpoint lỗi trả HTML -> ValueError -> thử endpoint khác
                    payload["_fetched_at"] = datetime.now(UTC).isoformat()
                    payload["_endpoint"] = ep
                    raw_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf8")
                    break
                except Exception as e:  # noqa: BLE001
                    last = e
                    logger.warning("Overpass lỗi: {}", str(e)[:120])
            else:
                time.sleep(20 * (round_ + 1))  # backoff khi server quá tải
                continue
            break
        else:
            raise RuntimeError(f"Tất cả Overpass endpoint đều lỗi: {last}")
    logger.info("OSM raw: {} KB", raw_path.stat().st_size // 1024)
    osm_to_places()


def osm_to_places() -> list[Place]:
    """Overpass JSON -> Place (chuẩn hoá, giữ provenance)."""
    raw_path = settings.raw_dir / "osm" / "overpass_dalat.json"
    payload = json.loads(raw_path.read_text(encoding="utf8"))
    fetched = datetime.fromisoformat(payload.get("_fetched_at", datetime.now(UTC).isoformat()))
    seen: set[str] = set()
    places: list[Place] = []
    for el in payload["elements"]:
        tags = el.get("tags", {})
        name = tidy(tags.get("name", ""))
        if not name:
            continue
        osm_id = f"{el['type']}/{el['id']}"
        if osm_id in seen:
            continue
        seen.add(osm_id)
        lat = el.get("lat") or el.get("center", {}).get("lat")
        lon = el.get("lon") or el.get("center", {}).get("lon")
        cat, sub = category_of(tags)
        aliases = {
            tidy(tags[k]) for k in ("name:en", "name:vi", "alt_name", "old_name", "short_name", "official_name")
            if tags.get(k)
        } - {name}
        addr_parts = [tags.get(k) for k in ("addr:housenumber", "addr:street", "addr:subdistrict", "addr:suburb",
                                            "addr:district", "addr:city")]
        address = tidy(tags["addr:full"]) if tags.get("addr:full") else (
            ", ".join(p for p in addr_parts if p) or None
        )
        oh = tags.get("opening_hours")
        places.append(Place(
            place_id=f"osm:{el['type'][0]}{el['id']}", name=name, name_normalized=normalize_name(name),
            aliases=sorted(aliases), category=cat, subcategory=sub, lat=lat, lon=lon, address=address,
            ward=tags.get("addr:subdistrict") or tags.get("addr:suburb"), district=tags.get("addr:district"),
            description=tidy(tags.get("description:vi") or tags.get("description") or "") or None,
            opening_hours=OpeningHours(raw=oh) if oh else None,
            phone=tags.get("phone") or tags.get("contact:phone"),
            website=tags.get("website") or tags.get("contact:website"),
            tags=sorted({f"{k}={tags[k]}" for k in ("tourism", "amenity", "leisure", "historic", "natural", "place",
                                                    "railway", "aerialway", "aeroway", "cuisine", "stars", "internet_access") if k in tags}),
            sources=[SourceRef(source="osm", ref=osm_id, fetched_at=fetched)], osm_id=osm_id,
            confidence=0.9 if (tags.get("wikidata") or tags.get("website")) else 0.85,
        ))
    out = settings.interim_dir / "osm_places.jsonl"
    out.write_text("\n".join(p.model_dump_json() for p in places) + "\n", encoding="utf8")
    logger.info("OSM -> {} places", len(places))
    return places
