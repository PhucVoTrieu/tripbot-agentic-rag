# %% [markdown]
# # Notebook 01: Tokenizer, cách máy "đọc" tiếng Việt
# Lý thuyết: docs/01_nen_tang_llm.md, mục 1
#
# Cách chạy: mở file trong VS Code, bấm "Run Cell" trên từng ô `# %%`
# (cần extension Python + Jupyter), hoặc chạy cả file:
#   uv run python notebooks/01_tokenizer.py
#
# Mục tiêu:
# 1. Xem tokenizer cắt câu tiếng Việt thành các mảnh như thế nào
# 2. So sánh số token giữa tiếng Việt và tiếng Anh, giữa các tokenizer
# 3. Hiểu chat template và special tokens

# %%
from dotenv import load_dotenv
import tiktoken
from transformers import AutoTokenizer

load_dotenv()

VI = "Lên lịch trình Đà Lạt 3 ngày 2 đêm cho cặp đôi, thích săn mây và uống cà phê, ngân sách khoảng 5 triệu."
EN = "Plan a 3-day 2-night Da Lat itinerary for a couple who love cloud hunting and coffee, budget around 5 million VND."

# %% [markdown]
# ## 1. Tải các tokenizer
# - `o200k_base`: tokenizer của GPT-4o (thư viện tiktoken của OpenAI)
# - `Qwen2.5`: một LLM mã nguồn mở decoder-only, hỗ trợ tiếng Việt khá tốt
# - `BGE-M3`: embedding model sẽ dùng cho RAG (tokenizer SentencePiece của XLM-R, đa ngôn ngữ)
# - `PhoBERT`: model encoder chuyên tiếng Việt của VinAI
#
# Chỉ tải file tokenizer (vài MB), chưa tải trọng số model.

# %%
gpt = tiktoken.get_encoding("o200k_base")
hf_tokenizers = {
    "Qwen2.5": AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct"),
    "BGE-M3": AutoTokenizer.from_pretrained("BAAI/bge-m3"),
    "PhoBERT": AutoTokenizer.from_pretrained("vinai/phobert-base"),
}


def tokenize(name: str, text: str) -> list[str]:
    """Trả về danh sách mảnh token (dạng chữ) để dễ nhìn."""
    if name == "GPT-4o":
        ids = gpt.encode(text)
        # decode từng id riêng lẻ; một số id là mảnh byte của ký tự UTF-8 nên có thể hiện "�"
        return [gpt.decode([i]) for i in ids]
    tok = hf_tokenizers[name]
    ids = tok.encode(text, add_special_tokens=False)
    return [tok.decode([i]) for i in ids]


# %% [markdown]
# ## 2. Nhìn các mảnh token
# Chú ý:
# - Dấu tiếng Việt có thể làm một âm tiết bị cắt thành nhiều mảnh ("m" + "ây").
# - PhoBERT được huấn luyện trên văn bản **đã tách từ** ("Đà_Lạt", "cặp_đôi") bằng VnCoreNLP.
#   Đưa câu chưa tách từ vào sẽ ra kết quả lạ, và PhoBERT gần như không biết tiếng Anh.
#   Đây là lý do nó ít được dùng cho RAG hiện đại so với các model đa ngôn ngữ như BGE-M3.

# %%
for name in ["GPT-4o", *hf_tokenizers]:
    pieces = tokenize(name, VI)
    print(f"\n[{name}] {len(pieces)} tokens")
    print(pieces)

# %% [markdown]
# ### Dạng "thô" bên trong tokenizer
# Qwen/GPT dùng **byte-level BPE**: văn bản được đổi sang byte UTF-8, sau đó mỗi byte được
# ánh xạ sang một ký tự in được. Vì vậy khi xem dạng thô, bạn sẽ thấy chuỗi lạ như `Ġ` (dấu cách)
# hoặc `Ã¡`. Ưu điểm của cách này: **không bao giờ gặp token "unknown"**, vì chuỗi nào cũng là byte.
# BGE-M3 dùng SentencePiece, ký tự `▁` đánh dấu đầu một từ.

# %%
print("Qwen thô  :", hf_tokenizers["Qwen2.5"].tokenize("Đà Lạt săn mây"))
print("BGE-M3 thô:", hf_tokenizers["BGE-M3"].tokenize("Đà Lạt săn mây"))

# %% [markdown]
# ## 3. Tiếng Việt và tiếng Anh: cùng một ý, số token khác nhau bao nhiêu?

# %%
print(f"{'Tokenizer':<10} {'VI':>5} {'EN':>5} {'VI/EN':>7}")
for name in ["GPT-4o", *hf_tokenizers]:
    n_vi, n_en = len(tokenize(name, VI)), len(tokenize(name, EN))
    print(f"{name:<10} {n_vi:>5} {n_en:>5} {n_vi / n_en:>7.2f}")

# %% [markdown]
# **Đọc kết quả:**
# - Tỉ lệ VI/EN > 1 nghĩa là tiếng Việt tốn token hơn, tức tốn tiền API hơn và chiếm context nhiều hơn.
# - Tokenizer có vocab lớn và được huấn luyện trên nhiều dữ liệu tiếng Việt sẽ cho tỉ lệ thấp hơn.
# - Bài học cho RAG: **đặt chunk size theo token của chính embedding model**
#   (ở đây là BGE-M3), không đặt theo số ký tự.

# %% [markdown]
# ## 4. Token -> id -> token (encode / decode)
# Model chỉ nhìn thấy dãy số nguyên. Decode lại phải ra đúng câu ban đầu.

# %%
qwen = hf_tokenizers["Qwen2.5"]
ids = qwen.encode(VI)
print("ids:", ids[:20], "...")
print("vocab size của Qwen:", qwen.vocab_size)
print("decode lại:", qwen.decode(ids))
assert qwen.decode(ids) == VI

# %% [markdown]
# ## 5. Chuẩn hóa Unicode: cái bẫy riêng của tiếng Việt
# Chữ "ạ" có thể được lưu theo 2 cách:
# - **NFC**: 1 ký tự dựng sẵn (U+1EA1)
# - **NFD**: chữ "a" + dấu nặng tổ hợp (U+0061 U+0323)
#
# Mắt người thấy giống hệt nhau, nhưng tokenizer và BM25 thì thấy hai chuỗi khác nhau.
# Dữ liệu crawl từ web hay lẫn cả hai kiểu, vì vậy pipeline dữ liệu (Giai đoạn 2)
# phải chuẩn hóa về NFC.

# %%
import unicodedata

nfc = unicodedata.normalize("NFC", "Đà Lạt")
nfd = unicodedata.normalize("NFD", "Đà Lạt")
print("Nhìn giống nhau:", nfc, "|", nfd, "| bằng nhau?", nfc == nfd)
print("Số ký tự:", len(nfc), "vs", len(nfd))
print("GPT-4o tokens NFC:", tokenize("GPT-4o", nfc))
print("GPT-4o tokens NFD:", tokenize("GPT-4o", nfd))
print("Qwen   tokens NFC:", tokenize("Qwen2.5", nfc))
print("Qwen   tokens NFD:", tokenize("Qwen2.5", nfd))

# %% [markdown]
# Kết quả: tokenizer của Qwen **tự chuẩn hóa NFC** bên trong (nó có bước *normalizer*) nên
# hai kiểu cho ra cùng token. tiktoken của GPT thì không: NFD bị cắt thành nhiều mảnh hơn.
# Dù vậy, những thứ ngoài tokenizer như so khớp chuỗi, BM25, lọc trùng (dedup) hay tìm theo
# metadata vẫn coi đây là hai chuỗi khác nhau. Quy tắc: **luôn chuẩn hóa NFC ngay khi nhập dữ liệu**.

# %% [markdown]
# ## 6. Chat template và special tokens
# LLM chat thực chất vẫn chỉ nhận **một chuỗi duy nhất**. Danh sách tin nhắn
# (system/user/assistant) được "trải phẳng" thành chuỗi có special tokens
# theo template riêng của từng model. Đây là lý do không dùng tokenizer
# hay template của model này cho model khác.

# %%
messages = [
    {"role": "system", "content": "Bạn là trợ lý du lịch Đà Lạt."},
    {"role": "user", "content": "Đà Lạt tháng 12 có lạnh không?"},
]
prompt = qwen.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
print(prompt)
print("Special tokens:", qwen.all_special_tokens)

# %% [markdown]
# ## Bài tập nhỏ
# 1. Thử một câu không dấu ("Da Lat co lanh khong") và so số token với câu có dấu.
# 2. Thử một đoạn văn dài khoảng 300 chữ, tính xem 1 token tương ứng trung bình bao nhiêu ký tự tiếng Việt.
# 3. Câu hỏi: nếu API tính 0.30 USD / 1 triệu token input, thì 10.000 câu hỏi kiểu VI ở trên
#    (cộng 2.000 token context RAG mỗi câu) tốn bao nhiêu tiền?
