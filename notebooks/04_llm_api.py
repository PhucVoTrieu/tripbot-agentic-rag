# %% [markdown]
# # Notebook 04: Gọi LLM qua API (Gemini) và Structured Output
# Lý thuyết: docs/01_nen_tang_llm.md, mục 5–7
#
# Chuẩn bị:
# 1. Lấy API key miễn phí: https://aistudio.google.com/apikey
# 2. Copy `.env.example` thành `.env`, rồi điền GEMINI_API_KEY
#
# Mục tiêu:
# 1. Gọi API cơ bản: system prompt, temperature, đếm token
# 2. Streaming: nhận từng phần câu trả lời (chatbot nào cũng cần)
# 3. **Structured output**: bắt LLM trả về JSON đúng schema (Pydantic).
#    Đây là nền móng của intent router, entity extraction và tool calling trong agent sau này.
# 4. Hội thoại nhiều lượt: LLM **không có trí nhớ**, ta phải tự gửi lại lịch sử

# %%
import os
from typing import Literal, Optional

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field

load_dotenv()
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
FALLBACK_MODELS = [MODEL, "gemini-3.8-flash"]


def generate_with_fallback(**kwargs):
    """Thực tế sản phẩm LLM luôn cần retry + fallback sang model dự phòng khi gặp 503/429."""
    import time

    for model_name in FALLBACK_MODELS:
        for attempt in range(3):
            try:
                return client.models.generate_content(model=model_name, **kwargs)
            except errors.APIError as e:
                if e.code in (429, 500, 503, 504):
                    if attempt < 2:
                        wait = 1.5 * (2**attempt)
                        print(f"[{model_name} bận ({e.code}), thử lại sau {wait:.1f}s...]")
                        time.sleep(wait)
                    else:
                        print(f"[{model_name} quá tải, chuyển sang model dự phòng...]")
                else:
                    raise
    raise RuntimeError("Tất cả model đều đang quá tải, vui lòng thử lại sau.")

# Nếu MODEL báo lỗi không tồn tại, chạy dòng dưới để xem danh sách model hiện có:
# for m in client.models.list(): print(m.name)

# %% [markdown]
# ## 1. Gọi cơ bản
# - `system_instruction`: "vai trò" và luật chơi cho model, có hiệu lực suốt cuộc hội thoại
# - `temperature`: như notebook 03
# - `usage_metadata`: số token input/output, dùng để **tính chi phí**

# %%
resp = generate_with_fallback(
    contents="Đà Lạt tháng 12 thời tiết thế nào? Trả lời trong 3 câu.",
    config=types.GenerateContentConfig(
        system_instruction="Bạn là trợ lý du lịch Đà Lạt, thân thiện, ngắn gọn.",
        temperature=0.3,
    ),
)
print(resp.text)
u = resp.usage_metadata
print(f"\n[input={u.prompt_token_count} tokens, output={u.candidates_token_count} tokens]")

# %% [markdown]
# ## 2. Streaming
# Thay vì đợi toàn bộ câu trả lời (vài giây), ta nhận từng mảnh ngay khi model sinh ra.
# Thời gian chờ tới mảnh đầu tiên gọi là **TTFT (time to first token)**, chỉ số UX quan trọng.
# Ở Giai đoạn 8 ta sẽ đẩy stream này qua FastAPI (SSE) tới giao diện.

# %%
import time

t0 = time.perf_counter()
first = None
for chunk in client.models.generate_content_stream(
    model=MODEL,
    contents="Kể tên 5 món ăn đường phố nên thử ở Đà Lạt, mỗi món 1 câu.",
):
    if first is None:
        first = time.perf_counter() - t0
    print(chunk.text or "", end="", flush=True)
print(f"\n\n[TTFT = {first:.2f}s, tổng = {time.perf_counter() - t0:.2f}s]")

# %% [markdown]
# ## 3. Structured output: bắt LLM trả về JSON đúng schema
# Trong hệ thống thật, output của LLM thường được **code khác đọc**, không chỉ người đọc.
# Ví dụ intent router của TripBot cũ cần biết: người dùng muốn gì, đi đâu, mấy ngày, ngân sách bao nhiêu.
#
# Ta định nghĩa schema bằng **Pydantic**, truyền vào `response_schema`. API sẽ ép model
# sinh JSON hợp lệ theo schema (constrained decoding), rồi parse thành object Python.

# %%
class TripRequest(BaseModel):
    intent: Literal["plan_trip", "info_lookup", "weather", "general"] = Field(
        description="plan_trip: muốn lập lịch trình; info_lookup: hỏi thông tin địa điểm/món ăn/khách sạn; "
        "weather: hỏi thời tiết; general: chào hỏi/khác"
    )
    destination: Optional[str] = Field(None, description="Điểm đến, ví dụ 'Đà Lạt'")
    num_days: Optional[int] = Field(None, description="Số ngày đi")
    budget_vnd: Optional[int] = Field(None, description="Ngân sách tổng, đơn vị VND")
    travelers: Optional[str] = Field(None, description="Đối tượng đi cùng: cặp đôi, gia đình, nhóm bạn...")
    interests: list[str] = Field(default_factory=list, description="Sở thích: săn mây, cà phê, chụp ảnh...")


def parse_request(text: str) -> TripRequest:
    r = generate_with_fallback(
        contents=text,
        config=types.GenerateContentConfig(
            system_instruction="Trích xuất thông tin yêu cầu du lịch từ câu của người dùng. "
            "Trường nào không được nhắc tới thì để null.",
            temperature=0,  # tác vụ trích xuất: cần tất định
            response_mime_type="application/json",
            response_schema=TripRequest,
        ),
    )
    return r.parsed  # đã là object TripRequest


tests = [
    "Lên lịch Đà Lạt 3 ngày 2 đêm cho cặp đôi, thích săn mây và cà phê, tầm 5 triệu",
    "Bánh căn ở Đà Lạt ăn ở đâu ngon?",
    "Cuối tuần này Đà Lạt có mưa không?",
    "Chào bạn!",
]
for t in tests:
    req = parse_request(t)
    print(f"\n> {t}\n{req.model_dump_json(indent=2, exclude_none=True)}")

# %% [markdown]
# **Vì sao quan trọng:** từ đây code có thể rẽ nhánh `if req.intent == "plan_trip": ...`.
# Đó chính là **router**, node đầu tiên của graph LangGraph ở Giai đoạn 6.
# So với cách cũ (bảo LLM "hãy trả JSON" rồi tự cắt chuỗi), structured output an toàn hơn nhiều.

# %% [markdown]
# ## 4. Hội thoại nhiều lượt: LLM không có trí nhớ
# Mỗi lần gọi API là **độc lập**. Muốn model "nhớ", ta phải gửi lại toàn bộ lịch sử
# mỗi lượt. Vì vậy hội thoại càng dài càng tốn token, và sau này cần **memory**:
# tóm tắt lịch sử, chỉ giữ N lượt gần nhất (Giai đoạn 6–7).

# %%
history: list[types.Content] = []


def chat_turn(user_msg: str) -> str:
    history.append(types.Content(role="user", parts=[types.Part(text=user_msg)]))
    r = generate_with_fallback(
        contents=history,  # gửi lại TOÀN BỘ lịch sử
        config=types.GenerateContentConfig(
            system_instruction="Bạn là trợ lý du lịch Đà Lạt. Trả lời ngắn gọn.",
            temperature=0.3,
        ),
    )
    history.append(types.Content(role="model", parts=[types.Part(text=r.text)]))
    print(f"[lượt {len(history) // 2}: input = {r.usage_metadata.prompt_token_count} tokens]")
    return r.text


print(chat_turn("Mình định đi Đà Lạt 2 ngày."))
print(chat_turn("Vậy nên ở khu nào?"))         # model phải hiểu "vậy" là đi Đà Lạt
print(chat_turn("Mình vừa nói đi mấy ngày?"))  # kiểm tra trí nhớ
# Để ý số input tokens tăng dần qua từng lượt.

# %% [markdown]
# ## Bài tập nhỏ
# 1. Thêm field `start_date` vào `TripRequest`, thử câu "đi Đà Lạt từ 24/12".
#    LLM có biết hôm nay là ngày nào không? Cần đưa ngày hiện tại vào prompt ra sao?
# 2. Viết 20 câu test với intent đã biết trước, đo **accuracy** của `parse_request`.
#    Đây là bài **eval** đầu tiên của bạn (Giai đoạn 5 sẽ làm bài bản).
# 3. Tính chi phí: tra bảng giá model đang dùng, ước lượng 1.000 lượt chat 5 vòng tốn bao nhiêu.
