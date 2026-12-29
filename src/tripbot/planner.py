"""Multi-Agent lập lịch trình Đà Lạt + Thời tiết theo ngày đi + Cung đường 1 chiều + OSRM + HITL (Giai đoạn 7).

Các tác tử / node trong LangGraph StateGraph (dùng Checkpointer `MemorySaver` + `interrupt()`):
1. `intake_gate`: trích xuất `TripRequirements` bằng Structured Output (`start_date`, `must_visit_places`,
   `start_location`, `return_to_start`, `end_time`). Khi yêu cầu thiếu hoặc mơ hồ -> dừng bằng HITL `interrupt(need_info)`.
2. `check_weather`: lấy dự báo thời tiết thực tế Đà Lạt từ Open-Meteo theo đúng `start_date` (tối đa 14 ngày tới).
3. `research_pois`: ưu tiên tìm đích danh `must_visit_places` từ DuckDB trước, rồi mới bổ sung theo sở thích
   (tách riêng resort/khách sạn vào `lodging_options`).
4. `research_guides`: tìm kinh nghiệm/lịch trình mẫu từ Qdrant RAG (có trích nguồn `[n]`).
5. `route_optimizer`: phân cụm theo 6 cung đường thực tế của Đà Lạt (tách rõ trục QL27C Lang Biang và TL722 Suối Vàng/Làng Cù Lần, tối đa 1 cung ngoại ô/ngày),
   tôn trọng ràng buộc phủ định (`avoid_preferences`, `max_distance_from_center_km`), cân bằng đa dạng loại hình (`restaurant`/`cafe`/`entertainment`),
   không bao giờ ép về trung tâm nếu người dùng có `must_visit_places` hoặc sở thích ngoại ô (`san_may`, `thien_nhien`),
   ưu tiên trung tâm/trong nhà vào ngày mưa, và sắp thứ tự đi 1 chiều hoặc vòng khứ hồi ngắn nhất từ `start_point`.
6. `itinerary_composer`: Gemini trả về **Structured Output (`StructuredItinerary`)** tôn trọng giờ mở cửa từng buổi
   (`Sáng/Trưa/Chiều/Tối`) và thích ứng thời tiết; khi `revise` có thể nêu tên điểm mới để tra DuckDB động.
7. `sync_route_and_render`: **Single Source of Truth** — dựng `daily_clusters` TỪ CHÍNH `stops` trong JSON vừa sinh
   (fallback tra live DuckDB nếu `revise` thêm điểm mới ngoài giỏ ban đầu), giữ `start_point` tách riêng (`S`),
   gọi **OSRM 1 lần** lấy km/phút/polyline bám đường thật, rồi render Markdown khớp 100% với bản đồ.
8. `itinerary_validator`: kiểm tra đủ Ngày 1..N, có điểm hợp lệ, không trộn 2 cung ngoại ô và **kiểm tra tương thích buổi/giờ mở cửa**.
9. `human_approval`: dừng tại `interrupt()` chờ người dùng duyệt (`approve`) hoặc góp ý sửa (`revise`).
"""

from __future__ import annotations

import itertools
import math
import re
from typing import Any, Literal, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

from tripbot.config import settings
from tripbot.generate import build_context, extract_used_citations
from tripbot.llm import call_gemini_json
from tripbot.retrieval import Retriever, effective_retrieval_mode
from tripbot.routing import enrich_clusters_with_osrm
from tripbot.schemas import Citation
from tripbot.textutil import normalize_name
from tripbot.tools import haversine_km, search_places
from tripbot.weather import format_weather_summary, get_dalat_weather, today_dalat

DALAT_CENTER = (11.9450, 108.4454)  # Hồ Xuân Hương
_CENTER_RADIUS_KM = 4.2
_MAX_DALAT_RADIUS_KM = 20.0
_WEEKDAY_VI = ("Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ Nhật")

_LODGING_RE = re.compile(
    r"\b(hotel|resort|homestay|hostel|villa|motel|nhà nghỉ|khách sạn|lưu trú)\b",
    re.I,
)
_INDOOR_CATEGORIES = {"cafe", "restaurant", "religious", "shopping", "bar"}
_OUTDOOR_INTERESTS = {"san_may", "thien_nhien"}
_DAYTIME_ONLY_NAME_RE = re.compile(
    r"(thác\s|đồi chè|vườn hoa|thung lũng|thiền viện|chùa\s|nhà thờ|dinh\s|làng hoa|làng cù lần|lang\s*biang|đường hầm|clay tunnels|cáp treo|trúc lâm)",
    re.I,
)
_STOP_PREFIX_WORDS = {"hồ", "thác", "chùa", "đồi", "quán", "nhà", "khu", "tiệm", "cafe", "cà", "phê", "the"}

_AVOID_MOUNTAIN_RE = re.compile(
    r"(lang\s*biang|núi\s|đỉnh\s|đồi\s+chè|cầu\s+đất|hòn\s+bồ|đa\s+phú|pinhatt)",
    re.I,
)
_AVOID_WATERFALL_RE = re.compile(r"(thác\s|waterfall)", re.I)
_AVOID_THRILL_RE = re.compile(
    r"(máng\s+trượt|zipline|high\s*rope|cáp\s+treo|roller\s*coaster|go[\s-]*kart)",
    re.I,
)

InterestKey = Literal[
    "ca_phe",
    "am_thuc",
    "tham_quan",
    "san_may",
    "thien_nhien",
    "luu_tru",
    "check_in",
    "van_hoa_lich_su",
    "giai_tri",
]
AvoidKey = Literal["leo_nui", "deo_xa", "thac_nuoc", "tro_choi_manh", "dong_duc"]

_CORRIDOR_LABELS = {
    "trung_tam": "Trung tâm Đà Lạt",
    "dong_cau_dat": "Cung Đông - Trại Mát & Cầu Đất",
    "bac_langbiang": "Cung Bắc - Lang Biang & Lạc Dương",
    "tay_bac_suoi_vang": "Cung Tây Bắc - Suối Vàng & Làng Cù Lần",
    "nam_tuyen_lam": "Cung Nam - Hồ Tuyền Lâm & Prenn",
    "tay_nam_ta_nung": "Cung Tây Nam - Tà Nung & Nam Ban",
}


class TripRequirements(BaseModel):
    days: int | None = Field(
        default=None,
        description=(
            "Số ngày du lịch Đà Lạt (1..7). CHỈ điền khi người dùng nêu rõ ràng và không mơ hồ "
            "(vd '1 ngày', '2 ngày', '3N2Đ', 'đi trong ngày hôm nay'). "
            "Nếu thiếu hoặc mơ hồ (vd 'đi tới tối 9h rồi về' không nói rõ mấy ngày), BẮT BUỘC để null."
        ),
    )
    start_date: str | None = Field(
        default=None,
        description="Ngày khởi hành dạng YYYY-MM-DD nếu người dùng nêu 'hôm nay', 'ngày mai', 'thứ 7 này', '25/01'... Để null nếu không nêu.",
    )
    needs_clarification: bool = Field(
        default=False,
        description=(
            "Đặt true nếu yêu cầu thiếu hoặc mơ hồ thông tin quan trọng (chưa rõ số ngày, "
            "hoặc quá chung chung chưa nêu bất kỳ sở thích/mục tiêu nào) cần hỏi lại người dùng qua HITL."
        ),
    )
    budget_vnd: int | None = Field(default=None, description="Ngân sách tổng (VND) nếu người dùng nêu.")
    audience: str | None = Field(default=None, description="Ví dụ: cặp đôi, gia đình, nhóm bạn, đi một mình.")
    interests: list[InterestKey] = Field(
        default_factory=list,
        description=(
            "Sở thích chính, chỉ chọn trong danh sách chuẩn: "
            "ca_phe, am_thuc, tham_quan, san_may, thien_nhien, luu_tru, check_in, van_hoa_lich_su, giai_tri "
            "(dùng 'giai_tri' cho trò chơi, xe trượt, đua xe, khu vui chơi)."
        ),
    )
    avoid_preferences: list[AvoidKey] = Field(
        default_factory=list,
        description=(
            "Các yếu tố người dùng KHÔNG muốn hoặc nên tránh: "
            "leo_nui (núi/đỉnh/đồi dốc/Cầu Đất/Lang Biang), "
            "deo_xa (đường đèo xa trung tâm > 8km), "
            "thac_nuoc (thác nước/bậc thang dốc), "
            "tro_choi_manh (máng trượt/zipline/cáp treo/cảm giác mạnh), "
            "dong_duc (chợ đêm/chợ đông)."
        ),
    )
    max_distance_from_center_km: float | None = Field(
        default=None,
        description=(
            "Giới hạn bán kính di chuyển tối đa tính từ trung tâm Đà Lạt (km). "
            "Đặt 8.0 nếu người dùng nói 'không đi đường đèo quá xa', 'gần trung tâm', "
            "hoặc gia đình có người lớn tuổi/trẻ em cần nhịp độ nhẹ nhàng."
        ),
    )
    must_visit_places: list[str] = Field(
        default_factory=list,
        description="Tên các địa điểm cụ thể người dùng chỉ định muốn ghé (vd ['Thác Datanla', 'Đồi chè Cầu Đất']).",
    )
    pace: str = Field(default="vừa phải", description="Nhịp độ: nhẹ nhàng | vừa phải | dày đặc.")
    start_location: str | None = Field(
        default=None,
        description="Điểm xuất phát hoặc nơi ở/khách sạn người dùng nêu (vd 'Quảng trường Lâm Viên', 'Chợ Đà Lạt', 'Ga Đà Lạt').",
    )
    return_to_start: bool = Field(
        default=False,
        description="True nếu người dùng muốn quay về điểm xuất phát/khách sạn cuối ngày (vd 'rồi về', 'về trong ngày').",
    )
    end_time: str | None = Field(
        default=None,
        description="Mốc giờ cần kết thúc/về nếu người dùng nêu (dạng HH:MM, vd '21:00', '18:00').",
    )
    missing_info_question: str | None = Field(
        default=None,
        description="1–2 câu hỏi ngắn gọn, lịch sự để làm rõ thông tin còn thiếu/mơ hồ trước khi lập lịch trình.",
    )


class ItineraryStopPlan(BaseModel):
    place_id: str = Field(
        description=(
            "Mã place_id chính xác từ danh sách địa điểm cung cấp. Nếu người dùng GÓP Ý SỬA thêm 1 địa điểm mới "
            "chưa có trong danh sách, hãy điền đúng tên địa điểm đó để hệ thống tra cứu từ DuckDB."
        )
    )
    time_slot: Literal["Sáng", "Trưa", "Chiều", "Tối"] = Field(description="Buổi tham quan trong ngày.")
    activity: str = Field(
        description="Mô tả ngắn gọn trải nghiệm tại điểm này (1–2 câu), phù hợp thời tiết ngày đó, kèm trích dẫn [n] nếu lấy từ nguồn RAG."
    )


class ItineraryDayPlan(BaseModel):
    day: int = Field(description="Số thứ tự ngày (1..N).")
    theme: str = Field(description="Tiêu đề ngắn gọn chủ đề ngày (vd: 'Săn mây Cầu Đất và chùa Linh Phước').")
    stops: list[ItineraryStopPlan] = Field(
        description="Danh sách 3–5 điểm dừng tham quan theo ĐÚNG THỨ TỰ di chuyển của cụm đã tối ưu."
    )
    dining_and_stay_note: str = Field(
        default="",
        description="Gợi ý quán ăn/món đặc sản và khách sạn/resort lưu trú (nếu phù hợp). KHÔNG đưa khách sạn vào danh sách stops.",
    )
    est_cost_note: str = Field(default="", description="Ước tính chi phí trong ngày phù hợp ngân sách (nếu có).")


class StructuredItinerary(BaseModel):
    overview: str = Field(default="", description="1–2 câu mở đầu giới thiệu ngắn gọn lịch trình và thời tiết chung.")
    days: list[ItineraryDayPlan] = Field(description="Danh sách đầy đủ Ngày 1..N.")
    tips: str = Field(default="", description="Lưu ý ngắn về trang phục, đường đèo, thời tiết hoặc an toàn.")


class PlannerState(TypedDict, total=False):
    user_request: str
    requirements: dict[str, Any]
    start_point: dict[str, Any] | None
    weather_forecast: list[dict[str, Any]]
    candidate_pois: list[dict[str, Any]]
    must_visit_ids: list[str]
    lodging_options: list[dict[str, Any]]
    guide_context: str
    all_citations: list[dict[str, Any]]
    citations: list[dict[str, Any]]
    daily_clusters: list[dict[str, Any]]
    structured_itinerary: dict[str, Any]
    draft_itinerary: str
    validation_issues: list[str]
    revision_count: int
    feedback: str | None
    approved: bool
    final_itinerary: str
    trace_steps: list[str]


_INTAKE_SYSTEM_TEMPLATE = """Bạn là chuyên viên tiếp nhận yêu cầu lập lịch trình du lịch Đà Lạt.
Hôm nay tại Đà Lạt là: {today_label} ({today_iso}).

Quy tắc BẮT BUỘC — ưu tiên hỏi lại qua HITL thay vì tự đoán:
- `days` (1..7): CHỈ điền số ngày khi người dùng nêu rõ ràng và không mơ hồ (vd "1 ngày", "2 ngày", "3N2Đ", "đi trong ngày hôm nay"). Nếu thiếu hoặc mơ hồ (vd "đi tới tối 9h rồi về" không nói rõ mấy ngày), BẮT BUỘC đặt `days=null` và `needs_clarification=true`.
- `start_date`: nếu người dùng nói "hôm nay", "ngày mai", "thứ 7 tuần này", "25/01"... hãy đổi thành đúng định dạng `YYYY-MM-DD` dựa trên hôm nay ({today_iso}).
- Nếu người dùng không nêu sở thích nào (chỉ nói chung chung "lập lịch trình cho tôi" mà không kèm địa điểm hay sở thích) và cũng chưa bổ sung từ lượt trước, hãy đặt `needs_clarification=true` và hỏi ngắn gọn 1 câu.
- Trích xuất `budget_vnd`, `audience`, `interests` (chỉ dùng giá trị chuẩn; dùng `giai_tri` cho trò chơi/xe trượt/vui chơi), `avoid_preferences`, `max_distance_from_center_km`, `must_visit_places` (tên địa điểm cụ thể người dùng muốn đi nếu có), `pace`, `start_location`, `return_to_start`, `end_time` (dạng HH:MM nếu nêu).
- Nếu người dùng có ràng buộc phủ định như "không đi leo núi", "không đi đường đèo quá xa", hoặc "gia đình có người lớn tuổi và trẻ em, nhịp độ nhẹ nhàng", hãy đặt `avoid_preferences` phù hợp (vd `["leo_nui", "deo_xa"]`) và `max_distance_from_center_km=8.0`.
- Nếu đã có phần "Bổ sung của người dùng:", hãy tôn trọng câu trả lời đó và chỉ hỏi lại nếu vẫn thiếu số ngày."""

_COMPOSER_SYSTEM = """Bạn là chuyên gia lập lịch trình du lịch Đà Lạt của TripBot.
Hãy trả về JSON đúng schema `StructuredItinerary` với các quy tắc bắt buộc:
- Chỉ chọn `place_id` CÓ THẬT từ danh sách địa điểm được cung cấp bên dưới. Tuyệt đối KHÔNG tự bịa địa điểm.
  Nếu có GÓP Ý CHỈNH SỬA đòi thêm/đổi sang 1 địa điểm Đà Lạt không có sẵn trong danh sách, hãy điền đúng tên địa điểm đó vào `place_id` để hệ thống tra cứu toạ độ thật từ DuckDB.
- Mỗi ngày phải giữ ĐÚNG THỨ TỰ di chuyển của cụm ngày đã tối ưu (KHÔNG đảo ngược vòng vèo, KHÔNG trộn 2 cung ngoại ô khác hướng trong cùng 1 ngày).
- **Tương thích buổi & giờ mở cửa:**
  - `Chợ đêm Đà Lạt` CHỈ xếp buổi `Tối`.
  - KHÔNG xếp thác, đồi chè, vườn hoa, thung lũng, thiền viện, chùa, nhà thờ, dinh, làng hoa, đường hầm, cáp treo vào buổi `Tối` (trừ khi giờ mở cửa ghi rõ mở sau 20:00).
  - Buổi `Tối` ưu tiên quán cà phê mở tối, nhà hàng/ẩm thực, chợ đêm hoặc dạo khu trung tâm.
- Điểm xuất phát (nếu có) sẽ được hệ thống ghim riêng là điểm `S` — KHÔNG đưa điểm xuất phát vào `stops`.
- Mỗi ngày chọn đúng 3–4 điểm dừng tham quan chính (hoặc 5 nếu nhịp độ dày đặc).
- Điều chỉnh mô tả hoạt động và lời khuyên theo DỰ BÁO THỜI TIẾT của từng ngày (ngày mưa nhấn mạnh không gian trong nhà, áo mưa, hạn chế đường đèo trơn trượt; ngày tạnh/sương mù phù hợp săn mây, tham quan ngoài trời, áo khoác ấm).
- Đặt gợi ý khách sạn/resort vào `dining_and_stay_note`, KHÔNG đưa khách sạn/resort vào `stops`.
- Không tự bịa số km hay phút lái xe trong `activity`/`overview` (hệ thống sẽ tự gắn số km & phút từ OSRM).
- Khi dùng thông tin kinh nghiệm từ nguồn RAG, trích dẫn [1], [2]... ngay sau ý đó.
- Nếu có GÓP Ý CHỈNH SỬA từ người dùng, ưu tiên sửa đúng phần người dùng yêu cầu và giữ nguyên các phần hợp lý khác."""

_INTEREST_TO_CATEGORIES: dict[str, list[str]] = {
    "ca_phe": ["cafe"],
    "am_thuc": ["restaurant", "bar"],
    "tham_quan": ["attraction", "religious", "entertainment"],
    "san_may": ["nature", "attraction"],
    "thien_nhien": ["nature", "attraction"],
    "van_hoa_lich_su": ["religious", "attraction"],
    "check_in": ["cafe", "attraction"],
    "luu_tru": ["lodging"],
    "giai_tri": ["entertainment", "attraction"],
}


def _build_intake_system() -> str:
    today = today_dalat()
    return _INTAKE_SYSTEM_TEMPLATE.format(
        today_label=_WEEKDAY_VI[today.weekday()],
        today_iso=today.isoformat(),
    )


def resolve_start_point(start_location: str | None) -> dict[str, Any] | None:
    """Tra cứu điểm xuất phát trực tiếp từ DuckDB (dữ liệu OpenStreetMap thật, không hardcode)."""
    if not start_location or not start_location.strip():
        return None
    rows = search_places(query=start_location.strip(), require_coords=True, limit=3)
    if not rows:
        return None
    r = rows[0]
    return {
        "place_id": str(r["place_id"]),
        "name": str(r["name"]),
        "category": "start",
        "lat": float(r["lat"]),
        "lon": float(r["lon"]),
        "address": r.get("address") or "Đà Lạt",
        "is_start_point": True,
    }


def is_lodging_poi(poi: dict[str, Any]) -> bool:
    """True nếu POI là khách sạn/resort/homestay/lưu trú (không đưa vào điểm dừng tuyến tham quan)."""
    if str(poi.get("category") or "").lower() == "lodging":
        return True
    name = str(poi.get("name") or "")
    return bool(_LODGING_RE.search(name))


def is_indoor_friendly(poi: dict[str, Any]) -> bool:
    """True nếu POI phù hợp khi trời mưa (có mái che/trong nhà)."""
    return str(poi.get("category") or "").lower() in _INDOOR_CATEGORIES


def check_slot_suitability(poi: dict[str, Any], time_slot: str) -> str | None:
    """Kiểm tra tương thích giữa địa điểm (loại hình + giờ đóng cửa) và buổi tham quan. Trả lý do lỗi nếu sai."""
    name = str(poi.get("name") or "")
    name_low = name.lower()
    cat = str(poi.get("category") or "").lower()
    close_time = str(poi.get("close_time") or "").strip()

    if "chợ đêm" in name_low or "cho dem" in name_low:
        if time_slot in ("Sáng", "Trưa"):
            return f"'{name}' chỉ hoạt động buổi tối (không phù hợp buổi {time_slot})."
        return None

    if time_slot == "Tối":
        if re.match(r"^\d{2}:\d{2}$", close_time):
            is_overnight = close_time <= "04:00"
            if not is_overnight and close_time <= "18:30":
                return f"'{name}' đóng cửa lúc {close_time} (không phù hợp buổi Tối)."
            if is_overnight or close_time >= "20:00":
                return None
        if cat in ("nature", "religious") or _DAYTIME_ONLY_NAME_RE.search(name_low):
            return f"'{name}' là điểm ban ngày/ngoài trời hoặc tâm linh (không phù hợp buổi Tối)."
    return None


def violates_avoid_preferences(
    poi: dict[str, Any],
    avoid_prefs: list[str] | set[str] | None,
    max_distance_km: float | None = None,
    center: tuple[float, float] = DALAT_CENTER,
) -> str | None:
    """Kiểm tra POI có vi phạm ràng buộc phủ định hoặc giới hạn bán kính không. Trả lý do lỗi nếu vi phạm."""
    avoids = {str(x).strip().lower() for x in (avoid_prefs or [])}
    name = str(poi.get("name") or "")
    name_low = name.lower()

    eff_max = max_distance_km
    if "deo_xa" in avoids:
        eff_max = min(max_distance_km, 8.0) if max_distance_km is not None else 8.0

    if eff_max is not None and poi.get("lat") is not None and poi.get("lon") is not None:
        dist_km = haversine_km(center[0], center[1], float(poi["lat"]), float(poi["lon"]))
        if dist_km > eff_max:
            return f"'{name}' cách trung tâm {dist_km:.1f} km (vượt giới hạn {eff_max:.1f} km / đường đèo xa)."

    if "leo_nui" in avoids and _AVOID_MOUNTAIN_RE.search(name_low):
        return f"'{name}' thuộc nhóm núi/đồi dốc (tránh 'leo_nui')."
    if "thac_nuoc" in avoids and _AVOID_WATERFALL_RE.search(name_low):
        return f"'{name}' là thác nước (tránh 'thac_nuoc')."
    if "tro_choi_manh" in avoids and _AVOID_THRILL_RE.search(name_low):
        return f"'{name}' có trò chơi cảm giác mạnh/cáp treo (tránh 'tro_choi_manh')."
    if "dong_duc" in avoids and ("chợ đêm" in name_low or "cho dem" in name_low or "chợ đà lạt" in name_low):
        return f"'{name}' thường đông đúc (tránh 'dong_duc')."
    return None


def assign_corridor(poi: dict[str, Any], center: tuple[float, float] = DALAT_CENTER) -> tuple[str, str]:
    """Phân POI vào 1 trong 6 cung đường thực tế của Đà Lạt quanh Hồ Xuân Hương (tách QL27C và TL722)."""
    lat = float(poi["lat"])
    lon = float(poi["lon"])
    dist_km = haversine_km(center[0], center[1], lat, lon)
    if dist_km <= _CENTER_RADIUS_KM:
        return ("trung_tam", _CORRIDOR_LABELS["trung_tam"])
    ang = math.degrees(math.atan2(lat - center[0], lon - center[1]))
    if -65.0 <= ang < 35.0:
        return ("dong_cau_dat", _CORRIDOR_LABELS["dong_cau_dat"])
    if 35.0 <= ang < 120.0:
        return ("bac_langbiang", _CORRIDOR_LABELS["bac_langbiang"])
    if 120.0 <= ang <= 165.0:
        return ("tay_bac_suoi_vang", _CORRIDOR_LABELS["tay_bac_suoi_vang"])
    if -122.0 <= ang < -65.0:
        return ("nam_tuyen_lam", _CORRIDOR_LABELS["nam_tuyen_lam"])
    return ("tay_nam_ta_nung", _CORRIDOR_LABELS["tay_nam_ta_nung"])


def _first_sig_word(name: str) -> str:
    tokens = normalize_name(name).split()
    for tok in tokens:
        if len(tok) >= 3 and tok not in _STOP_PREFIX_WORDS:
            return tok
    return tokens[0] if tokens else ""


def _dedupe_pois(pois: list[dict[str, Any]], priority_ids: set[str] | None = None) -> list[dict[str, Any]]:
    """Loại trùng exact `place_id` và trùng gần (<150m cùng loại hoặc cùng từ khoá đầu)."""
    prio = priority_ids or set()
    sorted_pois = sorted(
        pois,
        key=lambda p: (0 if str(p.get("place_id") or "") in prio else 1, -int(p.get("mention_count") or 0)),
    )
    kept: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_names: set[str] = set()

    for p in sorted_pois:
        pid = str(p.get("place_id") or p.get("name"))
        norm_name = normalize_name(str(p.get("name") or ""))
        if pid in seen_ids or (norm_name and norm_name in seen_names):
            continue
        plat, plon = float(p["lat"]), float(p["lon"])
        pcat = str(p.get("category") or "").lower()
        pword = _first_sig_word(str(p.get("name") or ""))

        is_near_dup = False
        for ex in kept:
            if haversine_km(plat, plon, float(ex["lat"]), float(ex["lon"])) <= 0.15:
                ecat = str(ex.get("category") or "").lower()
                eword = _first_sig_word(str(ex.get("name") or ""))
                if pcat == ecat or (pword and pword == eword):
                    is_near_dup = True
                    break
        if is_near_dup:
            continue

        seen_ids.add(pid)
        if norm_name:
            seen_names.add(norm_name)
        kept.append(p)
    return kept


def _open_path_distance(path: list[dict[str, Any]]) -> float:
    total = 0.0
    for i in range(1, len(path)):
        total += haversine_km(
            float(path[i - 1]["lat"]),
            float(path[i - 1]["lon"]),
            float(path[i]["lat"]),
            float(path[i]["lon"]),
        )
    return total


def _two_opt_open_path(path: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Tối ưu 2-opt đường mở (giữ cố định điểm đầu `path[0]`) để bỏ đường cắt chéo/quay đầu."""
    n = len(path)
    if n < 4:
        return path
    best = list(path)
    best_dist = _open_path_distance(best)
    improved = True
    while improved:
        improved = False
        for i in range(1, n - 1):
            for j in range(i + 1, n):
                candidate = best[:i] + list(reversed(best[i : j + 1])) + best[j + 1 :]
                cand_dist = _open_path_distance(candidate)
                if cand_dist + 1e-6 < best_dist:
                    best = candidate
                    best_dist = cand_dist
                    improved = True
                    break
            if improved:
                break
    return best


def _path_distance_with_start(
    start: dict[str, Any],
    perm: tuple[dict[str, Any], ...],
    return_to_start: bool,
) -> float:
    total = 0.0
    prev = start
    for p in perm:
        total += haversine_km(float(prev["lat"]), float(prev["lon"]), float(p["lat"]), float(p["lon"]))
        prev = p
    if return_to_start and perm:
        total += haversine_km(float(prev["lat"]), float(prev["lon"]), float(start["lat"]), float(start["lon"]))
    return total


def _order_day_stops(
    stops: list[dict[str, Any]],
    center: tuple[float, float] = DALAT_CENTER,
    start_point: dict[str, Any] | None = None,
    return_to_start: bool = False,
) -> tuple[list[dict[str, Any]], float]:
    """Sắp thứ tự 1 chiều không quay đầu; nếu có `start_point` và <=6 điểm, tìm hoán vị ngắn nhất."""
    if not stops:
        return ([], 0.0)

    if start_point is not None and 1 <= len(stops) <= 6:
        best_perm = min(
            itertools.permutations(stops),
            key=lambda perm: _path_distance_with_start(start_point, perm, return_to_start),
        )
        path = list(best_perm)
        ordered: list[dict[str, Any]] = []
        total_km = 0.0
        prev = start_point
        for p in path:
            step_km = haversine_km(float(prev["lat"]), float(prev["lon"]), float(p["lat"]), float(p["lon"]))
            total_km += step_km
            ordered.append({**p, "leg_km": round(step_km, 2)})
            prev = p
        if return_to_start and path:
            total_km += haversine_km(
                float(prev["lat"]),
                float(prev["lon"]),
                float(start_point["lat"]),
                float(start_point["lon"]),
            )
        return (ordered, round(total_km, 2))

    max_r = max(haversine_km(center[0], center[1], float(p["lat"]), float(p["lon"])) for p in stops)
    remaining = list(stops)
    if max_r > 5.0:
        start_idx = max(
            range(len(remaining)),
            key=lambda i: haversine_km(center[0], center[1], float(remaining[i]["lat"]), float(remaining[i]["lon"])),
        )
    else:
        start_idx = min(
            range(len(remaining)),
            key=lambda i: haversine_km(center[0], center[1], float(remaining[i]["lat"]), float(remaining[i]["lon"])),
        )

    path = [remaining.pop(start_idx)]
    while remaining:
        cur = (float(path[-1]["lat"]), float(path[-1]["lon"]))
        nxt_idx = min(
            range(len(remaining)),
            key=lambda i: haversine_km(cur[0], cur[1], float(remaining[i]["lat"]), float(remaining[i]["lon"])),
        )
        path.append(remaining.pop(nxt_idx))

    path = _two_opt_open_path(path)
    ordered = []
    total_km = 0.0
    for idx, p in enumerate(path):
        if idx == 0:
            ordered.append({**p, "leg_km": 0.0})
        else:
            prev = path[idx - 1]
            step_km = haversine_km(float(prev["lat"]), float(prev["lon"]), float(p["lat"]), float(p["lon"]))
            total_km += step_km
            ordered.append({**p, "leg_km": round(step_km, 2)})
    return (ordered, round(total_km, 2))


def _target_stops_for_pace(pace: str | None) -> int:
    low = (pace or "").strip().lower()
    if "nhẹ" in low:
        return 3
    if "dày" in low:
        return 5
    return 4


def optimize_routes_by_day(
    pois: list[dict[str, Any]],
    days: int,
    center: tuple[float, float] = DALAT_CENTER,
    weather_days: list[dict[str, Any]] | None = None,
    pace: str = "vừa phải",
    start_point: dict[str, Any] | None = None,
    return_to_start: bool = False,
    must_visit_ids: set[str] | None = None,
    outdoor_requested: bool = False,
    avoid_preferences: list[str] | None = None,
    max_distance_km: float | None = None,
    preferred_categories: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Phân cụm theo 6 cung đường thực tế (tối đa 1 cung ngoại ô/ngày) + ràng buộc phủ định + cân bằng loại hình."""
    days = max(1, min(int(days), 7))
    target_stops = _target_stops_for_pace(pace)
    must_ids = {str(x) for x in (must_visit_ids or set())}
    weather_by_day = {int(w["day"]): w for w in (weather_days or []) if w.get("day") is not None}

    with_coords = [
        p
        for p in pois
        if p.get("lat") is not None
        and p.get("lon") is not None
        and haversine_km(center[0], center[1], float(p["lat"]), float(p["lon"])) <= _MAX_DALAT_RADIUS_KM
        and (
            str(p.get("place_id") or "") in must_ids
            or violates_avoid_preferences(p, avoid_preferences, max_distance_km=max_distance_km, center=center) is None
        )
    ]
    if start_point is not None:
        sp_id = str(start_point.get("place_id") or "")
        sp_name = str(start_point.get("name") or "").strip().lower()
        sp_lat, sp_lon = float(start_point["lat"]), float(start_point["lon"])
        with_coords = [
            p
            for p in with_coords
            if str(p.get("place_id") or "") != sp_id
            and str(p.get("name") or "").strip().lower() != sp_name
            and not (
                haversine_km(sp_lat, sp_lon, float(p["lat"]), float(p["lon"])) <= 0.15
                and normalize_name(str(p.get("name") or "")) == normalize_name(sp_name)
                and bool(normalize_name(sp_name))
            )
        ]

    non_lodging = [p for p in with_coords if not is_lodging_poi(p)]
    pool = non_lodging if len(non_lodging) >= days * 2 else with_coords
    unique = _dedupe_pois(pool, priority_ids=must_ids)

    if not unique:
        return [
            {
                "day": d,
                "corridor": "trung_tam",
                "corridor_label": _CORRIDOR_LABELS["trung_tam"],
                "start_point": start_point,
                "pois": [],
                "est_distance_km": 0.0,
                "return_to_start": bool(return_to_start and start_point),
                "weather": weather_by_day.get(d),
            }
            for d in range(1, days + 1)
        ]

    buckets: dict[str, list[dict[str, Any]]] = {k: [] for k in _CORRIDOR_LABELS}
    for p in unique:
        ckey, _ = assign_corridor(p, center=center)
        buckets[ckey].append(p)
    for b in buckets.values():
        b.sort(key=lambda p: (0 if str(p.get("place_id") or "") in must_ids else 1, -int(p.get("mention_count") or 0)))

    # Ưu tiên cung ngoại ô có chứa điểm bắt buộc (`must_visit_ids`), sau đó mới theo độ nổi tiếng
    outer_keys = [k for k in _CORRIDOR_LABELS if k != "trung_tam" and buckets[k]]
    outer_keys.sort(
        key=lambda k: (
            -sum(1 for p in buckets[k] if str(p.get("place_id") or "") in must_ids),
            -sum(int(p.get("mention_count") or 0) for p in buckets[k][:target_stops]),
        )
    )
    has_outer_must = any(
        assign_corridor(p, center=center)[0] != "trung_tam"
        for p in unique
        if str(p.get("place_id") or "") in must_ids
    )

    day_corridors: dict[int, str] = {}
    day_order_rainy = [d for d in range(1, days + 1) if (weather_by_day.get(d) or {}).get("is_rainy")]
    day_order_dry = [d for d in range(1, days + 1) if d not in day_order_rainy]

    for d in day_order_rainy:
        day_corridors[d] = "trung_tam"

    # Chỉ ép chuyến 1 ngày về trung tâm khi KHÔNG có điểm bắt buộc/sở thích ngoại ô
    prefer_center_1d = (
        days == 1
        and start_point is not None
        and not has_outer_must
        and not outdoor_requested
        and haversine_km(center[0], center[1], float(start_point["lat"]), float(start_point["lon"])) <= 5.0
        and len(buckets["trung_tam"]) >= min(3, target_stops)
    )

    used_outer: set[str] = set()
    for d in day_order_dry:
        if prefer_center_1d:
            day_corridors[d] = "trung_tam"
            continue
        next_outer = next((k for k in outer_keys if k not in used_outer), None)
        if next_outer is not None:
            day_corridors[d] = next_outer
            used_outer.add(next_outer)
        else:
            day_corridors[d] = "trung_tam"

    used_ids: set[str] = set()
    cat_counts: dict[str, int] = {}
    pref_set = {str(c).strip().lower() for c in (preferred_categories or [])}
    balance_cats = [c for c in ("restaurant", "cafe", "entertainment") if c in pref_set]
    result: list[dict[str, Any]] = []

    def _pid(p: dict[str, Any]) -> str:
        return str(p.get("place_id") or p.get("name"))

    def _pick_into(picked_list: list[dict[str, Any]], p: dict[str, Any]) -> None:
        picked_list.append(p)
        used_ids.add(_pid(p))
        pcat = str(p.get("category") or "").lower()
        cat_counts[pcat] = cat_counts.get(pcat, 0) + 1

    def _pick_diversity_stop(
        picked_list: list[dict[str, Any]],
        corridor_key: str,
        rainy: bool,
    ) -> dict[str, Any] | None:
        if not balance_cats:
            return None
        present_cats = {str(p.get("category") or "").lower() for p in picked_list}
        ranked_cats = sorted(
            balance_cats,
            key=lambda c: (0 if c not in present_cats else 1, cat_counts.get(c, 0)),
        )
        anchor_lat = (
            sum(float(p["lat"]) for p in picked_list) / len(picked_list) if picked_list else center[0]
        )
        anchor_lon = (
            sum(float(p["lon"]) for p in picked_list) / len(picked_list) if picked_list else center[1]
        )
        search_pools = [buckets[corridor_key]]
        if corridor_key != "trung_tam":
            search_pools.append(buckets["trung_tam"])
        for want_cat in ranked_cats:
            for pool_idx, pool_items in enumerate(search_pools):
                matches = [
                    p
                    for p in pool_items
                    if _pid(p) not in used_ids
                    and str(p.get("category") or "").lower() == want_cat
                    and (not rainy or is_indoor_friendly(p))
                ]
                if not matches:
                    continue
                if pool_idx == 1 and picked_list:
                    matches.sort(
                        key=lambda p: (
                            0 if _pid(p) in must_ids else 1,
                            haversine_km(anchor_lat, anchor_lon, float(p["lat"]), float(p["lon"])),
                        )
                    )
                return matches[0]
        return None

    for day_idx in range(1, days + 1):
        w = weather_by_day.get(day_idx)
        is_rainy = bool(w and w.get("is_rainy"))
        ckey = day_corridors.get(day_idx, "trung_tam")
        clabel = _CORRIDOR_LABELS[ckey]
        picked: list[dict[str, Any]] = []
        primary_cap = target_stops - 1 if (balance_cats and target_stops >= 3) else target_stops

        if ckey == "trung_tam":
            cand = [p for p in buckets["trung_tam"] if _pid(p) not in used_ids]
            if is_rainy:
                cand.sort(
                    key=lambda p: (
                        0 if _pid(p) in must_ids else 1,
                        0 if is_indoor_friendly(p) else 1,
                        -int(p.get("mention_count") or 0),
                    )
                )
                clabel = f"{_CORRIDOR_LABELS['trung_tam']} (ưu tiên trong nhà do trời mưa)"
            for p in cand[:primary_cap]:
                _pick_into(picked, p)
            if len(picked) < target_stops and balance_cats:
                div = _pick_diversity_stop(picked, ckey, is_rainy)
                if div is not None:
                    _pick_into(picked, div)
            if len(picked) < target_stops:
                for p in cand:
                    if _pid(p) not in used_ids:
                        _pick_into(picked, p)
                        if len(picked) >= target_stops:
                            break
            if len(picked) < min(2, target_stops):
                for ok in outer_keys:
                    if ok in used_outer:
                        continue
                    extras = [p for p in buckets[ok] if _pid(p) not in used_ids]
                    if extras:
                        used_outer.add(ok)
                        clabel = _CORRIDOR_LABELS[ok]
                        ckey = ok
                        for p in extras[: target_stops - len(picked)]:
                            _pick_into(picked, p)
                        break
        else:
            cand = [p for p in buckets[ckey] if _pid(p) not in used_ids]
            for p in cand[:primary_cap]:
                _pick_into(picked, p)
            if len(picked) < target_stops and balance_cats:
                div = _pick_diversity_stop(picked, ckey, is_rainy)
                if div is not None:
                    _pick_into(picked, div)
            if len(picked) < target_stops:
                for p in cand:
                    if _pid(p) not in used_ids:
                        _pick_into(picked, p)
                        if len(picked) >= target_stops:
                            break
            if len(picked) < target_stops:
                need = target_stops - len(picked)
                center_cand = [p for p in buckets["trung_tam"] if _pid(p) not in used_ids]
                if picked:
                    anchor_lat = sum(float(p["lat"]) for p in picked) / len(picked)
                    anchor_lon = sum(float(p["lon"]) for p in picked) / len(picked)
                    center_cand.sort(
                        key=lambda p: (
                            0 if _pid(p) in must_ids else 1,
                            haversine_km(anchor_lat, anchor_lon, float(p["lat"]), float(p["lon"])),
                        )
                    )
                for p in center_cand[:need]:
                    _pick_into(picked, p)

        ordered, est_km = _order_day_stops(
            picked,
            center=center,
            start_point=start_point,
            return_to_start=return_to_start,
        )
        result.append(
            {
                "day": day_idx,
                "corridor": ckey,
                "corridor_label": clabel,
                "start_point": start_point,
                "pois": ordered,
                "est_distance_km": est_km,
                "return_to_start": bool(return_to_start and start_point),
                "weather": w,
            }
        )
    return result


def validate_itinerary_text(text: str, days: int) -> list[str]:
    """Kiểm tra xác định: đủ heading 'Ngày 1..N' và nội dung đủ chi tiết."""
    issues: list[str] = []
    if not text or len(text.strip()) < 150:
        issues.append("Lịch trình quá ngắn hoặc bị trống.")
        return issues
    low = text.lower()
    for d in range(1, max(1, days) + 1):
        if f"ngày {d}" not in low:
            issues.append(f"Thiếu mục Ngày {d}.")
    return issues


def _slot_hint_tag(poi: dict[str, Any]) -> str:
    name_low = str(poi.get("name") or "").lower()
    if "chợ đêm" in name_low or "cho dem" in name_low:
        return "[CHỈ buổi Tối]"
    if check_slot_suitability(poi, "Tối") is not None:
        return "[KHÔNG xếp buổi Tối]"
    return ""


def _format_clusters_for_prompt(clusters: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for c in clusters:
        w = c.get("weather")
        w_note = ""
        if w:
            flag = " [NGÀY MƯA]" if w.get("is_rainy") else ""
            w_note = f" | Thời tiết: {w.get('condition')}, {w.get('temp_min_c')}–{w.get('temp_max_c')}°C, mưa {w.get('rain_prob_pct')}%{flag}"
        lines.append(f"### Ngày {c['day']} — {c.get('corridor_label', '')} (~{c['est_distance_km']} km){w_note}")
        for idx, p in enumerate(c.get("pois") or [], start=1):
            parts = [f"{idx}. [place_id={p['place_id']}] {p['name']} ({p.get('category')})"]
            if p.get("address"):
                parts.append(f"ĐC: {p['address']}")
            if p.get("opening_hours"):
                parts.append(f"Giờ: {p['opening_hours']}")
            if p.get("price_min_vnd") is not None:
                parts.append(f"Giá từ {int(p['price_min_vnd']):,}đ")
            hint = _slot_hint_tag(p)
            if hint:
                parts.append(hint)
            lines.append(" | ".join(parts))
        lines.append("")
    return "\n".join(lines)


def _format_lodging_for_prompt(lodgings: list[dict[str, Any]]) -> str:
    if not lodgings:
        return "(không có dữ liệu lưu trú riêng)"
    lines = []
    for p in lodgings:
        parts = [f"- {p['name']}"]
        if p.get("address"):
            parts.append(f"ĐC: {p['address']}")
        if p.get("price_min_vnd") is not None:
            parts.append(f"Giá từ {int(p['price_min_vnd']):,}đ")
        lines.append(" | ".join(parts))
    return "\n".join(lines)


def _format_backup_pois_for_prompt(candidates: list[dict[str, Any]], clusters: list[dict[str, Any]]) -> str:
    used_ids = {str(p.get("place_id")) for c in clusters for p in (c.get("pois") or [])}
    extras = [p for p in candidates if str(p.get("place_id")) not in used_ids]
    if not extras:
        return "(không có)"
    lines = []
    for p in extras[:16]:
        _, clabel = assign_corridor(p) if p.get("lat") is not None and p.get("lon") is not None else ("trung_tam", "")
        hint = _slot_hint_tag(p)
        suffix = f" {hint}" if hint else ""
        lines.append(f"- [place_id={p['place_id']}] {p['name']} ({p.get('category')}, {clabel}){suffix}")
    return "\n".join(lines)


def _build_poi_lookup(
    candidates: list[dict[str, Any]],
    clusters: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    by_id: dict[str, dict[str, Any]] = {}
    by_name: dict[str, dict[str, Any]] = {}
    for p in [*candidates, *(poi for c in clusters for poi in (c.get("pois") or []))]:
        pid = str(p.get("place_id") or "")
        if pid and pid not in by_id:
            by_id[pid] = p
        norm = normalize_name(str(p.get("name") or ""))
        if norm and norm not in by_name:
            by_name[norm] = p
    return (by_id, by_name)


def _render_itinerary_markdown(
    plan: StructuredItinerary,
    synced_clusters: list[dict[str, Any]],
    start_point: dict[str, Any] | None = None,
    end_time: str | None = None,
) -> str:
    """Render Markdown xác định từ StructuredItinerary + số liệu OSRM & thời tiết thực tế (1 nguồn sự thật)."""
    cluster_by_day = {int(c["day"]): c for c in synced_clusters}
    lines: list[str] = []
    if plan.overview.strip():
        lines.append(plan.overview.strip())
        lines.append("")

    for day_plan in sorted(plan.days, key=lambda d: d.day):
        c = cluster_by_day.get(day_plan.day, {})
        lines.append(f"## Ngày {day_plan.day}: {day_plan.theme.strip()}")

        w = c.get("weather")
        if w:
            date_str = w.get("date") or f"Ngày {day_plan.day}"
            lines.append(
                f"*Thời tiết ({date_str}): {w.get('condition')}, "
                f"{w.get('temp_min_c')}–{w.get('temp_max_c')}°C, "
                f"khả năng mưa {w.get('rain_prob_pct')}%. {w.get('advice')}*"
            )

        km = c.get("osrm_distance_km") if c.get("osrm_distance_km") is not None else c.get("est_distance_km", 0.0)
        dur = c.get("osrm_duration_min")
        route_label = "đường bộ OSRM" if c.get("route_source") == "osrm" else "ước tính đường chim bay"
        dur_txt = f", ~{dur} phút di chuyển" if dur else ""
        sp = c.get("start_point") or start_point
        loop_txt = f" (khứ hồi về lại {sp['name']})" if (c.get("return_to_start") and sp) else ""
        corridor_label = c.get("corridor_label") or ""
        prefix = f"Khu vực: {corridor_label}. " if corridor_label else ""
        lines.append(f"*{prefix}Quãng đường {route_label}: ~{km} km{dur_txt}{loop_txt}.*")
        lines.append("")

        if sp:
            lines.append(f"- **Xuất phát (S):** Khu vực {sp['name']}.")

        pois = c.get("pois") or []
        for idx, p in enumerate(pois, start=1):
            slot = p.get("time_slot") or "Tham quan"
            activity = p.get("activity") or ""
            lines.append(f"- **{idx}. [{slot}] {p['name']}:** {activity}".rstrip())

        if c.get("return_to_start") and sp:
            until_txt = f" trước {end_time}" if end_time else ""
            lines.append(f"- **Quay về (S):** Kết thúc hành trình và trở về khu vực {sp['name']}{until_txt}.")

        if day_plan.dining_and_stay_note.strip():
            lines.append(f"- **Ăn uống & lưu trú:** {day_plan.dining_and_stay_note.strip()}")
        if day_plan.est_cost_note.strip():
            lines.append(f"- **Chi phí dự kiến:** {day_plan.est_cost_note.strip()}")
        lines.append("")

    if plan.tips.strip():
        lines.append(f"**Lưu ý:** {plan.tips.strip()}")
    lines.append(
        "*Gợi ý: giá vé, giờ mở cửa và tình hình thời tiết có thể thay đổi; bạn nên kiểm tra lại trước khi xuất phát.*"
    )
    return "\n".join(lines).strip()


# Global checkpointer cache per app session (dùng MemorySaver cho HITL)
_SHARED_CHECKPOINTER = MemorySaver()


def build_planner_graph(retriever: Retriever | None = None, checkpointer: MemorySaver | None = None):
    def intake_gate_node(state: PlannerState) -> dict[str, Any]:
        steps = list(state.get("trace_steps") or [])
        req_text = state["user_request"]
        intake_sys = _build_intake_system()
        req: TripRequirements = call_gemini_json(intake_sys, req_text, TripRequirements)  # type: ignore[assignment]

        if req.days is None or req.days < 1 or req.days > 7 or req.needs_clarification:
            question = req.missing_info_question or (
                "Bạn dự định đi Đà Lạt trong mấy ngày (1–7 ngày) và thích trải nghiệm kiểu gì "
                "(ví dụ: cà phê, thiên nhiên, săn mây, ẩm thực)?"
            )
            steps.append(f"intake_gate -> HITL need_info: {question}")
            user_reply = interrupt({"type": "need_info", "question": question})
            extra = user_reply.get("answer") if isinstance(user_reply, dict) else str(user_reply)
            req_text = f"{req_text}\nBổ sung của người dùng: {extra}"
            req = call_gemini_json(intake_sys, req_text, TripRequirements)  # type: ignore[assignment]

        days = max(1, min(int(req.days or 1), 7))
        req_dict = req.model_dump(mode="json")
        req_dict["days"] = days
        req_dict["needs_clarification"] = False
        start_point = resolve_start_point(req.start_location)
        sp_note = f", start={start_point['name']}" if start_point else (
            f", start_unresolved={req.start_location}" if req.start_location else ""
        )
        date_note = f", start_date={req_dict['start_date']}" if req_dict.get("start_date") else ""
        ret_note = ", return=True" if req_dict.get("return_to_start") else ""
        end_note = f", end={req_dict['end_time']}" if req_dict.get("end_time") else ""
        must_note = f", must={req.must_visit_places}" if req.must_visit_places else ""
        avoid_note = f", avoid={req.avoid_preferences}" if req.avoid_preferences else ""
        maxd_note = f", max_km={req.max_distance_from_center_km}" if req.max_distance_from_center_km is not None else ""
        steps.append(
            f"intake_gate -> {days} ngày{date_note}, audience={req.audience}, interests={req.interests}{must_note}{avoid_note}{maxd_note}{sp_note}{ret_note}{end_note}"
        )
        return {
            "user_request": req_text,
            "requirements": req_dict,
            "start_point": start_point,
            "revision_count": 0,
            "trace_steps": steps,
        }

    def check_weather_node(state: PlannerState) -> dict[str, Any]:
        req = state["requirements"]
        days = int(req["days"])
        start_date = req.get("start_date")
        forecast = get_dalat_weather(days=days, start_date=start_date)
        rainy_days = [w["day"] for w in forecast if w.get("is_rainy")]
        src = forecast[0].get("source") if forecast else "none"
        first_date = forecast[0].get("date") if forecast else ""
        steps = list(state.get("trace_steps") or [])
        steps.append(f"check_weather ({src}, từ {first_date}) -> {len(forecast)} ngày, ngày mưa={rainy_days or 'không có'}")
        return {"weather_forecast": forecast, "trace_steps": steps}

    def research_pois_node(state: PlannerState) -> dict[str, Any]:
        req = state["requirements"]
        days = int(req["days"])
        interests = req.get("interests") or ["tham_quan", "ca_phe", "am_thuc"]
        cats: list[str] = []
        for it in interests:
            for c in _INTEREST_TO_CATEGORIES.get(it, []):
                if c != "lodging" and c not in cats:
                    cats.append(c)
        if not cats:
            cats = ["attraction", "cafe", "restaurant", "nature"]

        avoid_prefs = req.get("avoid_preferences") or []
        max_dist_km = req.get("max_distance_from_center_km")
        pool_limit = max(32, days * 12)
        per_cat = max(8, days * 3)
        pois: list[dict[str, Any]] = []
        seen: set[str] = set()
        must_ids: list[str] = []

        for place_name in req.get("must_visit_places") or []:
            matches = search_places(query=str(place_name), require_coords=True, limit=2)
            for r in matches:
                pid = str(r.get("place_id"))
                if pid not in seen and not is_lodging_poi(r):
                    dist = haversine_km(DALAT_CENTER[0], DALAT_CENTER[1], float(r["lat"]), float(r["lon"]))
                    if dist <= _MAX_DALAT_RADIUS_KM:
                        seen.add(pid)
                        must_ids.append(pid)
                        pois.append({**r, "mention_count": max(int(r.get("mention_count") or 0), 500)})
                        break

        for cat in cats:
            rows = search_places(category=cat, require_coords=True, limit=per_cat * 2 if avoid_prefs or max_dist_km else per_cat)
            added = 0
            for r in rows:
                pid = str(r.get("place_id"))
                if pid not in seen and r.get("mention_count", 0) > 0 and not is_lodging_poi(r):
                    dist = haversine_km(DALAT_CENTER[0], DALAT_CENTER[1], float(r["lat"]), float(r["lon"]))
                    if dist <= _MAX_DALAT_RADIUS_KM and violates_avoid_preferences(r, avoid_prefs, max_distance_km=max_dist_km) is None:
                        seen.add(pid)
                        pois.append(r)
                        added += 1
                        if added >= per_cat:
                            break

        if len(pois) < pool_limit:
            for r in search_places(require_coords=True, limit=pool_limit * 2 if avoid_prefs or max_dist_km else pool_limit):
                pid = str(r.get("place_id"))
                if pid not in seen and not is_lodging_poi(r):
                    dist = haversine_km(DALAT_CENTER[0], DALAT_CENTER[1], float(r["lat"]), float(r["lon"]))
                    if dist <= _MAX_DALAT_RADIUS_KM and violates_avoid_preferences(r, avoid_prefs, max_distance_km=max_dist_km) is None:
                        seen.add(pid)
                        pois.append(r)
                        if len(pois) >= pool_limit:
                            break

        lodgings = [r for r in search_places(category="lodging", require_coords=False, limit=3)]
        steps = list(state.get("trace_steps") or [])
        steps.append(
            f"research_pois -> {len(pois[:pool_limit])} điểm tham quan (must_visit={len(must_ids)}), {len(lodgings)} gợi ý lưu trú"
        )
        return {
            "candidate_pois": pois[:pool_limit],
            "must_visit_ids": must_ids,
            "lodging_options": lodgings,
            "trace_steps": steps,
        }

    def research_guides_node(state: PlannerState) -> dict[str, Any]:
        req = state["requirements"]
        days = int(req["days"])
        q = f"lịch trình du lịch Đà Lạt {days} ngày {req.get('audience') or ''} {' '.join(req.get('interests') or [])}".strip()
        owns = retriever is None
        ret = retriever if retriever is not None else Retriever()
        try:
            chunks, _ = ret.search(q, mode=effective_retrieval_mode(settings.agent_retrieval_mode), k=5)
        finally:
            if owns:
                ret.close()
        ctx_str, all_cites, _ = build_context(chunks) if chunks else ("", [], [])
        steps = list(state.get("trace_steps") or [])
        steps.append(f"research_guides -> {len(chunks)} chunks kinh nghiệm")
        return {
            "guide_context": ctx_str,
            "all_citations": [c.model_dump(mode="json") for c in all_cites],
            "trace_steps": steps,
        }

    def route_optimizer_node(state: PlannerState) -> dict[str, Any]:
        req = state["requirements"]
        days = int(req["days"])
        start_point = state.get("start_point")
        ret_start = bool(req.get("return_to_start") and start_point)
        must_ids = set(state.get("must_visit_ids") or [])
        interests = req.get("interests") or []
        outdoor_req = bool(set(interests) & _OUTDOOR_INTERESTS)
        preferred_cats: list[str] = []
        for it in interests:
            for c in _INTEREST_TO_CATEGORIES.get(it, []):
                if c != "lodging" and c not in preferred_cats:
                    preferred_cats.append(c)
        clusters = optimize_routes_by_day(
            state.get("candidate_pois") or [],
            days=days,
            weather_days=state.get("weather_forecast") or [],
            pace=str(req.get("pace") or "vừa phải"),
            start_point=start_point,
            return_to_start=ret_start,
            must_visit_ids=must_ids,
            outdoor_requested=outdoor_req,
            avoid_preferences=req.get("avoid_preferences") or [],
            max_distance_km=req.get("max_distance_from_center_km"),
            preferred_categories=preferred_cats,
        )
        summary = "; ".join(
            f"N{c['day']}={c['corridor']}({len(c['pois'])}đ, ~{c['est_distance_km']}km{' vòng' if c.get('return_to_start') else ''})"
            for c in clusters
        )
        steps = list(state.get("trace_steps") or [])
        steps.append(f"route_optimizer -> {summary}")
        return {"daily_clusters": clusters, "trace_steps": steps}

    def itinerary_composer_node(state: PlannerState) -> dict[str, Any]:
        req = state["requirements"]
        start_point = state.get("start_point")
        end_time = req.get("end_time")
        ret_start = bool(req.get("return_to_start") and start_point)
        clusters = state.get("daily_clusters") or []
        clusters_txt = _format_clusters_for_prompt(clusters)
        weather_txt = format_weather_summary(state.get("weather_forecast") or [])
        lodging_txt = _format_lodging_for_prompt(state.get("lodging_options") or [])
        backup_txt = _format_backup_pois_for_prompt(state.get("candidate_pois") or [], clusters)
        guide_ctx = state.get("guide_context") or "(không có)"

        trip_rules = ""
        if start_point:
            trip_rules += (
                f"\nĐIỂM XUẤT PHÁT (hệ thống tự ghim riêng ký hiệu S, KHÔNG đưa vào `stops`): "
                f"{start_point['name']} ({start_point.get('address')})."
            )
        if ret_start and start_point:
            until = f" trước {end_time}" if end_time else ""
            trip_rules += (
                f"\nYÊU CẦU KHỨ HỒI: Người dùng muốn quay về khu vực {start_point['name']}{until}."
                " Hãy sắp hoạt động kết thúc kịp giờ về và KHÔNG gợi ý đặt thêm khách sạn khác nếu đi 1 ngày hoặc đã có khách sạn."
            )
        elif end_time:
            trip_rules += f"\nMỐC GIỜ KẾT THÚC: {end_time}."

        prev_draft = ""
        feedback_block = ""
        if state.get("feedback"):
            if state.get("draft_itinerary"):
                prev_draft = f"\n\nBẢN NHÁP TRƯỚC:\n{str(state['draft_itinerary'])[:2500]}"
            feedback_block = f"\n\nGÓP Ý CHỈNH SỬA CỦA NGƯỜI DÙNG (bắt buộc cập nhật):\n{state['feedback']}"
        if state.get("validation_issues"):
            feedback_block += "\n\nLỖI CẦN SỬA:\n- " + "\n- ".join(state["validation_issues"])

        prompt = (
            f"YÊU CẦU: {state['user_request']}\n"
            f"THÔNG TIN TRÍCH XUẤT: {req}{trip_rules}\n\n"
            f"DỰ BÁO THỜI TIẾT ĐÀ LẠT:\n{weather_txt}\n\n"
            f"CỤM ĐỊA ĐIỂM ĐÃ TỐI ƯU (giữ đúng thứ tự place_id):\n{clusters_txt}\n"
            f"ĐỊA ĐIỂM DỰ PHÒNG (chỉ dùng nếu cần đổi theo góp ý người dùng):\n{backup_txt}\n\n"
            f"GỢI Ý LƯU TRÚ (chỉ đưa vào dining_and_stay_note nếu người dùng cần đặt phòng, KHÔNG đưa vào stops):\n{lodging_txt}\n\n"
            f"NGUỒN KINH NGHIỆM RAG:\n{guide_ctx}"
            f"{prev_draft}{feedback_block}"
        )
        structured: StructuredItinerary = call_gemini_json(_COMPOSER_SYSTEM, prompt, StructuredItinerary)  # type: ignore[assignment]
        steps = list(state.get("trace_steps") or [])
        total_stops = sum(len(d.stops) for d in structured.days)
        steps.append(f"itinerary_composer -> JSON {len(structured.days)} ngày, {total_stops} điểm tham quan")
        return {
            "structured_itinerary": structured.model_dump(mode="json"),
            "validation_issues": [],
            "trace_steps": steps,
        }

    def sync_route_and_render_node(state: PlannerState) -> dict[str, Any]:
        """Single Source of Truth: dựng lại clusters TỪ CHÍNH `stops` LLM chọn -> tra DuckDB nếu là điểm mới -> OSRM -> Markdown."""
        req = state["requirements"]
        start_point = state.get("start_point")
        ret_start = bool(req.get("return_to_start") and start_point)
        end_time = req.get("end_time")

        raw_plan = state.get("structured_itinerary") or {}
        plan = StructuredItinerary.model_validate(raw_plan)
        pre_clusters = state.get("daily_clusters") or []
        pre_by_day = {int(c["day"]): c for c in pre_clusters}

        weather_forecast = list(state.get("weather_forecast") or [])
        plan_days = len(plan.days)
        max_day_num = max((d.day for d in plan.days), default=int(req.get("days") or 1))
        if max_day_num > len(weather_forecast):
            weather_forecast = get_dalat_weather(days=max_day_num, start_date=req.get("start_date"))
        weather_by_day = {int(w["day"]): w for w in weather_forecast if w.get("day") is not None}
        updated_req = {**req, "days": max(1, plan_days)} if (plan_days > 0 and plan_days != req.get("days")) else req
        poi_by_id, poi_by_name = _build_poi_lookup(state.get("candidate_pois") or [], pre_clusters)

        sp_id = str(start_point["place_id"]) if start_point else ""
        sp_name_low = str(start_point.get("name") or "").strip().lower() if start_point else ""
        dyn_resolved = 0

        synced_clusters: list[dict[str, Any]] = []
        for day_plan in sorted(plan.days, key=lambda d: d.day):
            base_c = pre_by_day.get(day_plan.day, {})
            resolved_pois: list[dict[str, Any]] = []
            seen_day_ids: set[str] = set()

            for stop in day_plan.stops:
                found = poi_by_id.get(stop.place_id) or poi_by_name.get(normalize_name(stop.place_id))
                # Nếu người dùng góp ý `revise` thêm địa điểm ngoài giỏ ban đầu -> tra trực tiếp DuckDB
                if not found and stop.place_id and not stop.place_id.startswith(("osm:", "llm:", "mytour:")):
                    live_hits = search_places(query=stop.place_id.strip(), require_coords=True, limit=1)
                    if live_hits:
                        cand = live_hits[0]
                        dist = haversine_km(DALAT_CENTER[0], DALAT_CENTER[1], float(cand["lat"]), float(cand["lon"]))
                        if dist <= _MAX_DALAT_RADIUS_KM and not is_lodging_poi(cand):
                            found = cand
                            poi_by_id[str(cand["place_id"])] = cand
                            dyn_resolved += 1
                if not found:
                    continue
                pid = str(found.get("place_id") or found.get("name"))
                if pid in seen_day_ids or is_lodging_poi(found):
                    continue
                if sp_id and (pid == sp_id or str(found.get("name") or "").strip().lower() == sp_name_low):
                    continue
                seen_day_ids.add(pid)
                resolved_pois.append({**found, "time_slot": stop.time_slot, "activity": stop.activity})

            if not resolved_pois and base_c.get("pois"):
                resolved_pois = [
                    {**p, "time_slot": "Tham quan", "activity": ""} for p in (base_c.get("pois") or [])
                ]

            est_km = 0.0
            final_pois: list[dict[str, Any]] = []
            prev: dict[str, Any] | None = start_point
            for p in resolved_pois:
                if prev is None:
                    final_pois.append({**p, "leg_km": 0.0})
                else:
                    step_km = haversine_km(float(prev["lat"]), float(prev["lon"]), float(p["lat"]), float(p["lon"]))
                    est_km += step_km
                    final_pois.append({**p, "leg_km": round(step_km, 2)})
                prev = p
            if ret_start and start_point and prev is not None and resolved_pois:
                est_km += haversine_km(
                    float(prev["lat"]),
                    float(prev["lon"]),
                    float(start_point["lat"]),
                    float(start_point["lon"]),
                )

            outer_in_day = [
                assign_corridor(p)[0]
                for p in final_pois
                if p.get("lat") is not None and p.get("lon") is not None and assign_corridor(p)[0] != "trung_tam"
            ]
            ckey = outer_in_day[0] if outer_in_day else "trung_tam"
            w = weather_by_day.get(day_plan.day) or base_c.get("weather")
            clabel = base_c.get("corridor_label") or _CORRIDOR_LABELS[ckey]
            if ckey != base_c.get("corridor"):
                clabel = _CORRIDOR_LABELS[ckey]

            synced_clusters.append(
                {
                    "day": day_plan.day,
                    "corridor": ckey,
                    "corridor_label": clabel,
                    "start_point": start_point,
                    "pois": final_pois,
                    "est_distance_km": round(est_km, 2),
                    "return_to_start": ret_start,
                    "weather": w,
                }
            )

        synced_clusters = enrich_clusters_with_osrm(synced_clusters)
        draft = _render_itinerary_markdown(plan, synced_clusters, start_point=start_point, end_time=end_time)
        all_cites = [Citation.model_validate(c) for c in (state.get("all_citations") or [])]
        used_cites = extract_used_citations(draft, all_cites)

        osrm_days = sum(1 for c in synced_clusters if c.get("route_source") == "osrm")
        total_km = round(
            sum(
                float(c["osrm_distance_km"]) if c.get("osrm_distance_km") is not None else float(c["est_distance_km"])
                for c in synced_clusters
            ),
            1,
        )
        src_note = f"OSRM {osrm_days}/{len(synced_clusters)} ngày" if osrm_days else "fallback Haversine"
        dyn_note = f", tra động {dyn_resolved} điểm mới" if dyn_resolved else ""
        steps = list(state.get("trace_steps") or [])
        steps.append(f"sync_route_and_render -> {src_note}, tổng ~{total_km} km{dyn_note}, {len(used_cites)} citations")
        return {
            "requirements": updated_req,
            "weather_forecast": weather_forecast,
            "daily_clusters": synced_clusters,
            "draft_itinerary": draft,
            "citations": [c.model_dump(mode="json") for c in used_cites],
            "trace_steps": steps,
        }

    def itinerary_validator_node(state: PlannerState) -> dict[str, Any]:
        req = state["requirements"]
        days = int(req["days"])
        avoid_prefs = req.get("avoid_preferences") or []
        max_dist_km = req.get("max_distance_from_center_km")
        must_ids = {str(x) for x in (state.get("must_visit_ids") or [])}
        issues = validate_itinerary_text(state.get("draft_itinerary") or "", days)
        for c in state.get("daily_clusters") or []:
            pois = c.get("pois") or []
            if not pois:
                issues.append(f"Ngày {c.get('day')} chưa có điểm dừng hợp lệ có toạ độ.")
            outers = {
                assign_corridor(p)[0]
                for p in pois
                if p.get("lat") is not None and p.get("lon") is not None and assign_corridor(p)[0] != "trung_tam"
            }
            if len(outers) > 1:
                issues.append(f"Ngày {c.get('day')} đang trộn nhiều cung ngoại ô ngược hướng ({', '.join(sorted(outers))}).")
            osrm_km = c.get("osrm_distance_km")
            if osrm_km is not None and len(pois) >= 3:
                dist_limit = 65.0 if c.get("return_to_start") else 55.0
                if float(osrm_km) > dist_limit:
                    issues.append(
                        f"Ngày {c.get('day')} có quãng đường đường bộ OSRM quá dài (~{osrm_km} km > {dist_limit:.0f} km)."
                    )
            for p in pois:
                slot_err = check_slot_suitability(p, str(p.get("time_slot") or ""))
                if slot_err:
                    issues.append(f"Ngày {c.get('day')}: {slot_err}")
                if str(p.get("place_id") or "") not in must_ids:
                    avoid_err = violates_avoid_preferences(p, avoid_prefs, max_distance_km=max_dist_km)
                    if avoid_err:
                        issues.append(f"Ngày {c.get('day')}: {avoid_err}")
        rev = int(state.get("revision_count") or 0)
        steps = list(state.get("trace_steps") or [])
        steps.append(f"itinerary_validator -> {'ĐẠT' if not issues else issues}")
        return {
            "validation_issues": issues,
            "revision_count": rev + (1 if issues else 0),
            "trace_steps": steps,
        }

    def route_after_validator(state: PlannerState) -> str:
        if state.get("validation_issues") and int(state.get("revision_count") or 0) <= 1:
            return "itinerary_composer"
        return "human_approval"

    def human_approval_node(state: PlannerState) -> Command:
        decision = interrupt(
            {
                "type": "approval",
                "draft_itinerary": state.get("draft_itinerary", ""),
                "daily_clusters": state.get("daily_clusters", []),
                "weather_forecast": state.get("weather_forecast", []),
                "citations": state.get("citations", []),
                "requirements": state.get("requirements", {}),
                "trace_steps": state.get("trace_steps", []),
            }
        )
        action = decision.get("action", "approve") if isinstance(decision, dict) else "approve"
        steps = list(state.get("trace_steps") or [])
        if action == "revise":
            fb = str(decision.get("feedback") or "").strip() if isinstance(decision, dict) else ""
            steps.append(f"human_approval -> yêu cầu chỉnh sửa: {fb}")
            return Command(
                update={
                    "feedback": fb,
                    "approved": False,
                    "revision_count": int(state.get("revision_count") or 0) + 1,
                    "trace_steps": steps,
                },
                goto="itinerary_composer",
            )
        steps.append("human_approval -> ĐÃ DUYỆT")
        return Command(
            update={
                "approved": True,
                "final_itinerary": state.get("draft_itinerary", ""),
                "trace_steps": steps,
            },
            goto=END,
        )

    g = StateGraph(PlannerState)
    g.add_node("intake_gate", intake_gate_node)
    g.add_node("check_weather", check_weather_node)
    g.add_node("research_pois", research_pois_node)
    g.add_node("research_guides", research_guides_node)
    g.add_node("route_optimizer", route_optimizer_node)
    g.add_node("itinerary_composer", itinerary_composer_node)
    g.add_node("sync_route_and_render", sync_route_and_render_node)
    g.add_node("itinerary_validator", itinerary_validator_node)
    g.add_node("human_approval", human_approval_node)

    g.add_edge(START, "intake_gate")
    g.add_edge("intake_gate", "check_weather")
    g.add_edge("check_weather", "research_pois")
    g.add_edge("research_pois", "research_guides")
    g.add_edge("research_guides", "route_optimizer")
    g.add_edge("route_optimizer", "itinerary_composer")
    g.add_edge("itinerary_composer", "sync_route_and_render")
    g.add_edge("sync_route_and_render", "itinerary_validator")
    g.add_conditional_edges(
        "itinerary_validator",
        route_after_validator,
        {"itinerary_composer": "itinerary_composer", "human_approval": "human_approval"},
    )
    return g.compile(checkpointer=checkpointer or _SHARED_CHECKPOINTER)


def _format_plan_result(graph, config: dict[str, Any], thread_id: str) -> dict[str, Any]:
    snap = graph.get_state(config)
    values = dict(snap.values or {})
    interrupts = [i.value for task in (snap.tasks or []) for i in (task.interrupts or [])]
    if interrupts:
        return {
            "status": "interrupted",
            "thread_id": thread_id,
            "interrupt_payload": interrupts[-1],
            "state": {
                "requirements": values.get("requirements", {}),
                "start_point": values.get("start_point"),
                "weather_forecast": values.get("weather_forecast", []),
                "daily_clusters": values.get("daily_clusters", []),
                "draft_itinerary": values.get("draft_itinerary", ""),
                "citations": values.get("citations", []),
                "trace_steps": values.get("trace_steps", []),
            },
        }
    return {
        "status": "completed",
        "thread_id": thread_id,
        "interrupt_payload": None,
        "state": {
            "requirements": values.get("requirements", {}),
            "start_point": values.get("start_point"),
            "weather_forecast": values.get("weather_forecast", []),
            "daily_clusters": values.get("daily_clusters", []),
            "final_itinerary": values.get("final_itinerary") or values.get("draft_itinerary", ""),
            "citations": values.get("citations", []),
            "approved": bool(values.get("approved")),
            "trace_steps": values.get("trace_steps", []),
        },
    }


def start_plan(
    request: str,
    thread_id: str,
    retriever: Retriever | None = None,
    checkpointer: MemorySaver | None = None,
) -> dict[str, Any]:
    graph = build_planner_graph(retriever=retriever, checkpointer=checkpointer)
    cfg = {"configurable": {"thread_id": thread_id}}
    graph.invoke({"user_request": request}, config=cfg)
    return _format_plan_result(graph, cfg, thread_id)


def resume_plan(
    thread_id: str,
    resume_value: dict[str, Any],
    retriever: Retriever | None = None,
    checkpointer: MemorySaver | None = None,
) -> dict[str, Any]:
    graph = build_planner_graph(retriever=retriever, checkpointer=checkpointer)
    cfg = {"configurable": {"thread_id": thread_id}}
    snap = graph.get_state(cfg)
    if not snap.values:
        return {
            "status": "expired",
            "thread_id": thread_id,
            "interrupt_payload": None,
            "state": {
                "requirements": {},
                "start_point": None,
                "weather_forecast": [],
                "daily_clusters": [],
                "final_itinerary": (
                    "Phiên nháp lịch trình trước đã hết hạn sau khi khởi động lại máy chủ. "
                    "Bạn hãy gửi lại yêu cầu lập lịch trình mới nhé!"
                ),
                "citations": [],
                "approved": False,
                "trace_steps": ["resume_plan -> phiên nháp đã hết hạn (MemorySaver)"],
            },
        }
    graph.invoke(Command(resume=resume_value), config=cfg)
    return _format_plan_result(graph, cfg, thread_id)
