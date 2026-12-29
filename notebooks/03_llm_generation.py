# %% [markdown]
# # Notebook 03: LLM sinh chữ như thế nào (chạy local trên GPU)
# Lý thuyết: docs/01_nen_tang_llm.md, mục 4–5, 7
#
# Model: Qwen2.5-0.5B-Instruct (0.5 tỉ tham số, khoảng 1GB ở fp16, vừa với RTX 3050 4GB).
# Lần đầu chạy sẽ tải model khoảng 1GB từ HuggingFace Hub.
#
# Mục tiêu:
# 1. Thấy tận mắt: LLM chỉ trả ra **logits cho token tiếp theo**
# 2. Tự viết vòng lặp sinh chữ (autoregressive), không dùng .generate()
# 3. Hiểu temperature / top-p bằng thí nghiệm
# 4. Dùng .generate() chuẩn và đo tốc độ

# %%
import time

import torch
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer

load_dotenv()

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device, torch.cuda.get_device_name(0) if device == "cuda" else "")

tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    dtype=torch.float16 if device == "cuda" else torch.float32,
).to(device)
model.eval()

n_params = sum(p.numel() for p in model.parameters())
print(f"Số tham số: {n_params / 1e6:.0f}M")
if device == "cuda":
    print(f"VRAM đang dùng: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
print(model.config.num_hidden_layers, "Transformer blocks, d_model =", model.config.hidden_size)

# %% [markdown]
# ## 1. Một lần forward: model trả về gì?
# Input: dãy token id có shape (1, seq_len).
# Output `logits` có shape (1, seq_len, vocab_size): tại **mỗi vị trí**, điểm cho
# từng token trong từ điển. Để sinh chữ, ta chỉ cần hàng cuối cùng.

# %%
messages = [
    {"role": "system", "content": "Bạn là trợ lý du lịch. Trả lời ngắn gọn bằng tiếng Việt."},
    {"role": "user", "content": "Đặc sản nổi tiếng nhất của Đà Lạt là gì?"},
]
prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
input_ids = tok(prompt, return_tensors="pt").input_ids.to(device)
print("input shape:", input_ids.shape)

with torch.no_grad():
    logits = model(input_ids).logits
print("logits shape:", logits.shape, "(batch, seq_len, vocab_size)")

probs = torch.softmax(logits[0, -1].float(), dim=-1)
top = torch.topk(probs, 10)
print("\nTop-10 ứng viên cho token TIẾP THEO:")
for p, i in zip(top.values, top.indices):
    print(f"  {p.item():6.2%}  {tok.decode([i])!r}")

# %% [markdown]
# ## 2. Tự viết vòng lặp sinh chữ
# ```
# lặp: logits -> chia temperature -> softmax -> lọc top-p -> bốc thăm 1 token -> nối vào -> lặp
# ```
# Bản đơn giản này **không dùng KV cache**: mỗi bước chạy lại cả chuỗi, chỉ để minh họa.

# %%
def sample_next(logits_last: torch.Tensor, temperature: float, top_p: float) -> int:
    if temperature == 0:  # greedy: luôn chọn token cao nhất
        return int(torch.argmax(logits_last))
    probs = torch.softmax(logits_last.float() / temperature, dim=-1)
    # nucleus (top-p): giữ tập token nhỏ nhất có tổng xác suất >= top_p
    sorted_p, sorted_i = torch.sort(probs, descending=True)
    keep = torch.cumsum(sorted_p, dim=-1) - sorted_p < top_p
    sorted_p = sorted_p * keep
    sorted_p = sorted_p / sorted_p.sum()
    choice = torch.multinomial(sorted_p, 1)
    return int(sorted_i[choice])


@torch.no_grad()
def my_generate(prompt_ids, max_new_tokens=60, temperature=0.7, top_p=0.9) -> str:
    ids = prompt_ids.clone()
    for _ in range(max_new_tokens):
        logits_last = model(ids).logits[0, -1]
        nxt = sample_next(logits_last, temperature, top_p)
        if nxt == tok.eos_token_id or nxt == tok.convert_tokens_to_ids("<|im_end|>"):
            break
        ids = torch.cat([ids, torch.tensor([[nxt]], device=device)], dim=1)
    return tok.decode(ids[0, prompt_ids.shape[1]:])


print(my_generate(input_ids, temperature=0))

# %% [markdown]
# ## 3. Thí nghiệm temperature
# Chạy cùng một prompt 3 lần với mỗi mức temperature:
# - T = 0: 3 lần giống hệt nhau (tất định)
# - T = 0.7: khác nhau nhưng vẫn hợp lý
# - T = 1.5: bắt đầu lan man và bịa
#
# Bài học: với RAG, agent và trích xuất JSON, dùng T thấp (0–0.3).

# %%
for T in [0, 0.7, 1.5]:
    print(f"\n===== temperature = {T} =====")
    for k in range(3):
        torch.manual_seed(k)
        print(f"[{k}]", my_generate(input_ids, max_new_tokens=40, temperature=T).replace("\n", " "))

# %% [markdown]
# ## 4. Dùng .generate() chuẩn của HuggingFace (có KV cache) và đo tốc độ

# %%
def chat(user_msg: str, max_new_tokens=200, temperature=0.3) -> str:
    msgs = [messages[0], {"role": "user", "content": user_msg}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt").input_ids.to(device)
    t0 = time.perf_counter()
    out = model.generate(
        ids, max_new_tokens=max_new_tokens, do_sample=temperature > 0,
        temperature=temperature, top_p=0.9,
    )
    dt = time.perf_counter() - t0
    new_tokens = out.shape[1] - ids.shape[1]
    print(f"[{new_tokens} tokens trong {dt:.1f}s = {new_tokens / dt:.1f} tokens/s]")
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


print(chat("Gợi ý 3 địa điểm săn mây ở Đà Lạt."))

# %% [markdown]
# ## 5. Quan sát quan trọng: hallucination
# Model 0.5B rất nhỏ nên câu trả lời ở trên có thể **bịa tên địa điểm** hoặc sai thông tin.
# Nó không "biết", nó chỉ chọn token có xác suất cao về mặt ngôn ngữ.
#
# Thử cho model biết sự thật ngay trong prompt (đây chính là ý tưởng của RAG):

# %%
context = (
    "Thông tin tham khảo:\n"
    "- Đồi chè Cầu Đất: cách trung tâm khoảng 20km, săn mây đẹp từ 5h-7h sáng.\n"
    "- Đồi Đa Phú: gần trung tâm, view mây và thung lũng, nên đi trước 6h.\n"
    "- Langbiang: núi cao nhất khu vực, có thể ngắm mây khi lên đỉnh buổi sáng.\n\n"
    "Chỉ trả lời dựa trên thông tin tham khảo ở trên.\n"
)
print(chat(context + "Câu hỏi: Gợi ý 3 địa điểm săn mây ở Đà Lạt."))

# %% [markdown]
# Câu trả lời thứ hai bám sát dữ kiện hơn hẳn. **RAG không làm model thông minh hơn,
# nó đưa sự thật vào context để các token đúng có xác suất cao hơn.**
# Phần còn lại của dự án chính là: tìm đúng "thông tin tham khảo" một cách tự động.

# %% [markdown]
# ## Bài tập nhỏ
# 1. Đổi `MODEL_ID` sang "Qwen/Qwen2.5-1.5B-Instruct" (khoảng 3GB fp16, vẫn vừa 4GB VRAM).
#    So sánh chất lượng và tokens/s với bản 0.5B.
# 2. Đo tốc độ `my_generate` (không KV cache) so với `.generate()` khi sinh 100 token. Giải thích chênh lệch.
# 3. Tính tay: Qwen2.5-7B ở fp16 cần bao nhiêu GB VRAM? Ở 4-bit thì sao?
