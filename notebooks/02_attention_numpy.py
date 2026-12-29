# %% [markdown]
# # Notebook 02: Tự viết Attention bằng numpy
# Lý thuyết: docs/01_nen_tang_llm.md, mục 2–3
#
# Mục tiêu: tự cài đặt từ con số 0 những gì nằm bên trong một Transformer block:
# 1. Scaled dot-product attention
# 2. Causal mask (dùng trong model sinh chữ)
# 3. Multi-head attention
# Sau đó đối chiếu với PyTorch để chắc chắn mình viết đúng.

# %%
import numpy as np

np.set_printoptions(precision=3, suppress=True)
rng = np.random.default_rng(42)

# %% [markdown]
# ## 1. Dữ liệu giả lập
# Một câu gồm 5 token, mỗi token đã được tra bảng embedding thành vector d_model = 8 chiều.
# (Model thật: d_model = 896 với Qwen2.5-0.5B, 4096 với Llama-8B.)

# %%
tokens = ["Đà", "Lạt", "săn", "mây", "đẹp"]
seq_len, d_model = len(tokens), 8
X = rng.normal(size=(seq_len, d_model))  # (5, 8): mỗi hàng là một token
print("X shape:", X.shape)

# %% [markdown]
# ## 2. Tạo Q, K, V
# Ba ma trận W_q, W_k, W_v là **tham số học được** (ở đây khởi tạo ngẫu nhiên).
# Mỗi token được chiếu ra 3 "vai trò":
# - Q: tôi đang tìm gì
# - K: tôi chứa gì
# - V: nội dung tôi đóng góp

# %%
d_k = 8
W_q = rng.normal(size=(d_model, d_k))
W_k = rng.normal(size=(d_model, d_k))
W_v = rng.normal(size=(d_model, d_k))
Q, K, V = X @ W_q, X @ W_k, X @ W_v
print("Q, K, V shape:", Q.shape, K.shape, V.shape)

# %% [markdown]
# ## 3. Scaled dot-product attention
# $$\text{Attention}(Q,K,V) = \text{softmax}(QK^T / \sqrt{d_k})\,V$$

# %%
def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    # trừ max để tránh tràn số khi tính exp (numerical stability)
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def attention(Q, K, V, mask=None):
    scores = Q @ K.T / np.sqrt(Q.shape[-1])     # (seq, seq): điểm token i "nhìn" token j
    if mask is not None:
        scores = np.where(mask, scores, -np.inf)  # chỗ mask=False bị gán -inf, softmax ra 0
    weights = softmax(scores, axis=-1)            # mỗi hàng có tổng = 1
    return weights @ V, weights


out, w = attention(Q, K, V)
print("Ma trận trọng số attention (hàng = token đang xét, cột = token được nhìn):")
print("        " + "  ".join(f"{t:>5}" for t in tokens))
for t, row in zip(tokens, w):
    print(f"{t:>6}  " + "  ".join(f"{v:5.2f}" for v in row))
print("Tổng mỗi hàng:", w.sum(axis=1))
print("Output shape:", out.shape, "(mỗi token có vector mới, đã trộn ngữ cảnh)")

# %% [markdown]
# ### Vì sao phải chia cho sqrt(d_k)?
# Tích vô hướng của 2 vector ngẫu nhiên d chiều có phương sai tăng theo d.
# Điểm càng lớn thì softmax càng "nhọn" (gần one-hot), dẫn tới gradient gần 0 và model khó học.
# Thử nghiệm bên dưới cho thấy điều đó:

# %%
for d in [8, 512]:
    q, k = rng.normal(size=(1, d)), rng.normal(size=(10, d))
    raw = softmax(q @ k.T)
    scaled = softmax(q @ k.T / np.sqrt(d))
    print(f"d={d:4}: max weight KHÔNG scale = {raw.max():.3f} | CÓ scale = {scaled.max():.3f}")

# %% [markdown]
# ## 4. Causal mask: model sinh chữ không được "nhìn trộm tương lai"
# Token i chỉ được nhìn các token 0..i, nên ta dùng ma trận tam giác dưới.

# %%
causal = np.tril(np.ones((seq_len, seq_len), dtype=bool))
print(causal.astype(int))
_, w_causal = attention(Q, K, V, mask=causal)
print("Trọng số có causal mask (nửa trên = 0):")
print(w_causal)

# %% [markdown]
# **Kết nối:** BERT / BGE-M3 (encoder) **không** dùng mask này, vì mỗi token nhìn cả hai phía.
# Nhờ vậy chúng hiểu câu tốt hơn, phù hợp để làm embedding. GPT / Qwen (decoder) **bắt buộc**
# dùng mask này để học dự đoán token tiếp theo.

# %% [markdown]
# ## 5. Multi-head attention
# Chia d_model thành h head, mỗi head làm attention riêng trên d_model/h chiều,
# sau đó nối kết quả lại và chiếu qua W_o.

# %%
def multi_head_attention(X, n_heads, W_q, W_k, W_v, W_o, mask=None):
    seq, d = X.shape
    d_head = d // n_heads
    # (seq, d) -> (n_heads, seq, d_head)
    split = lambda M: M.reshape(seq, n_heads, d_head).transpose(1, 0, 2)
    Qh, Kh, Vh = split(X @ W_q), split(X @ W_k), split(X @ W_v)
    heads = [attention(Qh[h], Kh[h], Vh[h], mask)[0] for h in range(n_heads)]
    concat = np.concatenate(heads, axis=-1)  # (seq, d)
    return concat @ W_o


n_heads = 2
Wq, Wk, Wv, Wo = (rng.normal(size=(d_model, d_model)) for _ in range(4))
mha_out = multi_head_attention(X, n_heads, Wq, Wk, Wv, Wo, mask=causal)
print("Multi-head output shape:", mha_out.shape)

# %% [markdown]
# ## 6. Đối chiếu với PyTorch
# PyTorch có sẵn `scaled_dot_product_attention` (đây là hàm mà các LLM thật gọi,
# phiên bản tối ưu như FlashAttention). Kết quả phải khớp với bản numpy.

# %%
import torch
import torch.nn.functional as F

t = lambda a: torch.tensor(a, dtype=torch.float64)
ref = F.scaled_dot_product_attention(t(Q), t(K), t(V), is_causal=True).numpy()
mine, _ = attention(Q, K, V, mask=causal)
print("Khớp với PyTorch?", np.allclose(ref, mine))

# %% [markdown]
# ## Bài tập nhỏ
# 1. Đếm số phép nhân của `Q @ K.T` theo seq_len. Vì sao context dài lại đắt (O(n²))?
# 2. Sửa code để có **KV cache**: khi thêm 1 token mới, chỉ tính q cho token đó
#    rồi nối k, v mới vào K, V cũ. So sánh kết quả với cách tính lại toàn bộ.
# 3. Liên hệ: trong vector search của RAG, bước nào giống `Q @ K.T`?
