# Giai đoạn 1: Nền tảng LLM, Transformer, HuggingFace

> Mục tiêu: hiểu **một LLM thực sự làm gì** từ lúc nhận chuỗi chữ đến lúc trả ra chữ.
> Mọi thứ sau này (embedding, RAG, agent) đều dựa trên những khái niệm ở đây.

Thứ tự học: đọc từng mục, sau đó chạy notebook tương ứng.

| Mục | Notebook |
|---|---|
| 1. Token và Tokenizer | `notebooks/01_tokenizer.py` |
| 2–3. Embedding, Attention, Transformer | `notebooks/02_attention_numpy.py` |
| 4–5. LLM sinh chữ như thế nào, sampling | `notebooks/03_llm_generation.py` |
| 6–7. Gọi LLM qua API, structured output | `notebooks/04_llm_api.py` |

---

## 1. Token và Tokenizer

Máy không hiểu chữ, nó chỉ hiểu số. **Tokenizer** cắt văn bản thành các mảnh (token) và ánh xạ mỗi mảnh thành một số nguyên gọi là *token id*.

```
"Đà Lạt mùa săn mây"  →  ["Đ", "à", " L", "ạt", " mùa", " săn", " mây"]  →  [35, 1204, 445, ...]
```

**Vì sao không cắt theo từ?** Vì từ điển sẽ vô hạn (tên riêng, lỗi chính tả, từ mới). **Vì sao không cắt theo ký tự?** Vì chuỗi sẽ quá dài và mỗi ký tự mang quá ít nghĩa. Giải pháp nằm ở giữa là **subword**:

- **BPE (Byte-Pair Encoding):** bắt đầu từ ký tự hoặc byte, lặp lại thao tác *gộp cặp xuất hiện nhiều nhất* thành token mới cho đến khi đủ kích thước từ điển (vocab), ví dụ 150k. GPT, Qwen, Llama dùng BPE.
- **WordPiece** (BERT) và **SentencePiece/Unigram** (T5, XLM-R) dựa trên ý tưởng tương tự.

**Hệ quả thực tế, rất quan trọng với tiếng Việt:**
1. Tokenizer học chủ yếu từ dữ liệu tiếng Anh nên tiếng Việt bị cắt vụn hơn, tức **nhiều token hơn cho cùng một ý**. Điều đó kéo theo **tốn tiền hơn** (API tính tiền theo token), **chậm hơn**, và **chiếm context window nhiều hơn**.
2. Chunk size trong RAG nên tính theo **token** chứ không theo ký tự.
3. Mỗi model có tokenizer riêng, **không dùng lẫn được**: tokenizer của Qwen không dùng cho Llama.

**Special tokens:** `<|im_start|>`, `<|endoftext|>`, `[CLS]`, `[SEP]`... đánh dấu cấu trúc như đầu/cuối câu, vai trò system/user/assistant. **Chat template** chính là cách xếp các tin nhắn hội thoại thành một chuỗi có special tokens.

---

## 2. Embedding: biến token id thành vector

Token id chỉ là số thứ tự, không mang nghĩa. Model có một **bảng embedding** kích thước `vocab_size × d_model` (ví dụ 150k × 896). Mỗi token id tra ra một hàng, tức một vector `d_model` chiều. Bảng này được **học** trong lúc huấn luyện, nên các token có nghĩa gần nhau sẽ có vector gần nhau.

> ⚠️ Phân biệt hai loại "embedding":
> - **Token embedding**: vector cho *từng token*, nằm ở lớp đầu vào của mọi Transformer.
> - **Sentence/text embedding**: *một* vector cho cả câu hoặc đoạn văn, do các **embedding model** (BGE-M3, e5...) tạo ra. Đây là thứ dùng trong RAG (Giai đoạn 3). Nó thường được tạo bằng cách cho câu đi qua Transformer encoder rồi **pooling** (lấy trung bình, hoặc lấy vector của token `[CLS]`).

---

## 3. Attention và kiến trúc Transformer

### 3.1 Vấn đề
Nghĩa của một từ phụ thuộc vào ngữ cảnh. Trong "con **đường** này dẫn tới hồ Xuân Hương" và "cho thêm **đường** vào cà phê", cùng một chữ "đường" nhưng nghĩa khác hẳn. Ta cần một cơ chế để mỗi token **nhìn các token khác và cập nhật nghĩa của mình**.

RNN/LSTM đọc tuần tự từng token nên khó song song hóa và dễ quên ngữ cảnh ở xa. Transformer (2017, *Attention Is All You Need*) thay vòng lặp bằng **self-attention**: mọi token nhìn mọi token **cùng lúc**.

### 3.2 Scaled Dot-Product Attention
Từ vector `x` của mỗi token, nhân với 3 ma trận học được để tạo ra:
- **Q (Query)**: "tôi đang tìm thông tin gì?"
- **K (Key)**: "tôi chứa thông tin gì?"
- **V (Value)**: "nếu được chọn, tôi đóng góp nội dung gì?"

$$\text{Attention}(Q,K,V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

1. `QKᵀ`: tích vô hướng giữa query của token i và key của token j cho ra **điểm liên quan**.
2. Chia cho √d_k: tránh điểm quá lớn khi số chiều lớn, vì softmax sẽ bão hòa và gradient gần bằng 0.
3. `softmax` theo hàng: biến điểm thành **trọng số** có tổng bằng 1.
4. Nhân với `V`: mỗi token nhận **trung bình có trọng số** của các value, tức là một vector mới đã "trộn" ngữ cảnh.

Đây cũng chính là ý tưởng của **vector search** trong RAG: so query với key bằng tích vô hướng. Chỉ khác là RAG lấy top-k thay vì softmax.

### 3.3 Causal mask
Với model **sinh văn bản** (GPT, Qwen), token thứ i **không được nhìn các token sau nó**, vì khi sinh thì tương lai chưa tồn tại. Ta gán điểm của các vị trí j > i bằng −∞ trước khi softmax, nên trọng số tại đó bằng 0.

### 3.4 Multi-Head Attention
Chạy h attention song song (h "head"), mỗi head có Q, K, V riêng với số chiều d_model/h, rồi nối kết quả lại. Mỗi head có thể học một kiểu quan hệ khác nhau (ngữ pháp, đồng tham chiếu, vị trí...).

### 3.5 Một Transformer block
```
x → LayerNorm → Multi-Head Attention → + x (residual)
  → LayerNorm → Feed-Forward (MLP)  → + x (residual)
```
Một LLM là **N block chồng lên nhau** (Qwen2.5-0.5B có 24 block). Cuối cùng có một lớp `lm_head` chiếu vector về kích thước vocab, cho ra **logits** (điểm cho từng token trong từ điển).

**Positional encoding:** attention bản chất không biết thứ tự ("Đà Lạt đi Nha Trang" và "Nha Trang đi Đà Lạt" sẽ giống nhau), nên phải thêm thông tin vị trí. Model hiện đại dùng **RoPE** (xoay vector Q và K theo vị trí).

### 3.6 Ba họ kiến trúc
| Họ | Attention | Ví dụ | Dùng cho |
|---|---|---|---|
| Encoder-only | Hai chiều (nhìn cả trước lẫn sau) | BERT, PhoBERT, XLM-R, **BGE-M3** | Hiểu văn bản: **embedding**, phân loại, NER, **reranker** |
| Decoder-only | Causal (chỉ nhìn phía trước) | GPT, Llama, Qwen, Gemini | **Sinh văn bản**, chat, agent |
| Encoder-decoder | Encoder hai chiều + decoder causal | T5, ViT5, BART | Dịch, tóm tắt |

Trong dự án này, embedding model và reranker thuộc họ **encoder**, còn LLM trả lời và điều phối agent thuộc họ **decoder**.

---

## 4. LLM sinh chữ như thế nào

LLM chỉ làm đúng một việc: **cho chuỗi token, dự đoán phân phối xác suất của token kế tiếp.**

```
vòng lặp:
    logits = model(tokens)[-1]          # điểm cho token tiếp theo
    probs  = softmax(logits / T)
    next   = chọn 1 token từ probs
    tokens.append(next)
    nếu next == EOS hoặc đủ max_tokens: dừng
```
Đây là **autoregressive generation**. Các hệ quả:
- Sinh N token cần chạy model N lần, nên **output đắt và chậm hơn input** (API thường tính giá output cao hơn).
- **KV cache:** lưu lại K và V của các token cũ để mỗi bước chỉ phải tính cho token mới.
- **Hallucination** có nguồn gốc ở đây: model chọn token *có xác suất cao về mặt ngôn ngữ*, chứ không kiểm tra đúng hay sai. RAG cung cấp sự thật vào context để những token đúng có xác suất cao hơn.

### 4.1 Context window
Số token tối đa (input + output) mà model xử lý được trong một lần. Chi phí attention tăng theo `O(n²)` với độ dài n. Context dài không có nghĩa là dùng tốt: model hay bỏ sót thông tin nằm ở giữa context dài (hiện tượng *lost in the middle*). Đây là lý do RAG chỉ đưa **vài chunk liên quan nhất** vào thay vì nhồi cả tài liệu.

---

## 5. Các tham số sampling

| Tham số | Ý nghĩa | Gợi ý |
|---|---|---|
| `temperature` (T) | Chia logits cho T trước softmax. T nhỏ cho phân phối nhọn (chắc chắn, lặp lại), T lớn cho phân phối phẳng (sáng tạo, dễ bịa) | RAG/agent/trích xuất: 0–0.3. Viết sáng tạo: 0.7–1 |
| `top_k` | Chỉ giữ k token xác suất cao nhất | |
| `top_p` (nucleus) | Giữ tập token nhỏ nhất có tổng xác suất ≥ p | 0.9–0.95 |
| `max_tokens` | Giới hạn độ dài output | |
| T = 0 / greedy | Luôn chọn token cao nhất, gần như tất định | Dùng khi eval để kết quả lặp lại được |

---

## 6. Vòng đời huấn luyện một LLM
1. **Pre-training:** đọc hàng nghìn tỷ token, học dự đoán token kế tiếp. Kết quả là **base model**: biết ngôn ngữ nhưng chỉ "viết tiếp" chứ không biết làm theo chỉ dẫn.
2. **SFT (Supervised Fine-Tuning)** trên các cặp (chỉ dẫn, câu trả lời mẫu). Kết quả là **instruct/chat model**.
3. **Alignment** (RLHF, DPO...): học theo sở thích của con người, trở nên hữu ích và an toàn hơn.
4. (Tùy chọn) **Fine-tune theo miền**, thường dùng **LoRA/QLoRA**: chỉ huấn luyện vài ma trận nhỏ thay vì toàn bộ model.

**RAG hay fine-tune?** Đây là câu hỏi phỏng vấn kinh điển:
- **RAG**: dùng để đưa *kiến thức* (thay đổi thường xuyên, cần trích nguồn). Cập nhật chỉ bằng cách thêm tài liệu.
- **Fine-tune**: dùng để thay đổi *hành vi/định dạng/văn phong* hoặc dạy một tác vụ hẹp. Không phải cách tốt để nhồi sự kiện.

---

## 7. Hệ sinh thái HuggingFace và cách chạy model

- **Hub** (huggingface.co): nơi chứa model, dataset, demo (Spaces). Mỗi model có *model card* mô tả.
- **`transformers`**: `AutoTokenizer`, `AutoModel`, `AutoModelForCausalLM`, `pipeline(...)`. Đây là cách chuẩn để tải và chạy model.
- **`sentence-transformers`**: thư viện cho embedding model và reranker (dùng từ Giai đoạn 3).
- **`datasets`, `peft`** (LoRA), **`accelerate`**.

**Ba cách dùng LLM trong thực tế:**
| Cách | Ví dụ | Ưu | Nhược |
|---|---|---|---|
| API cloud | Gemini, OpenAI, Claude | Mạnh nhất, không cần GPU | Tốn tiền, dữ liệu đi ra ngoài, phụ thuộc mạng |
| Local đơn giản | Ollama, LM Studio (llama.cpp, model **GGUF**) | Dễ dùng, riêng tư, có API giống OpenAI | Bị giới hạn bởi phần cứng |
| Serving production | **vLLM**, TGI, SGLang | Throughput cao (continuous batching, PagedAttention) | Cần GPU mạnh |

**Quantization** (rất liên quan đến RTX 3050 4GB của bạn): lưu trọng số bằng ít bit hơn.
- RAM/VRAM cần ≈ `số tham số × số byte mỗi tham số`. Model 7B ở fp16 (2 byte) cần khoảng 14GB. Ở 4-bit (0.5 byte) cần khoảng 3.5GB cộng thêm KV cache.
- Với 4GB VRAM: chạy thoải mái model ≤ 1.5B ở fp16, hoặc 3B ở 4-bit. Model 7B 4-bit phải đẩy bớt sang CPU nên chậm.

---

## 🎯 Tự kiểm tra (trả lời không cần nhìn tài liệu)
1. Vì sao cùng một ý, tiếng Việt tốn nhiều token hơn tiếng Anh? Điều đó ảnh hưởng gì tới chi phí và tới chunking trong RAG?
2. Q, K, V là gì? Vì sao chia cho √d_k?
3. Causal mask dùng để làm gì? Vì sao BERT không cần nó?
4. Vì sao embedding model thường là encoder, còn chatbot là decoder?
5. Giải thích vì sao LLM hallucinate, dựa trên cơ chế sinh token.
6. Temperature = 0 nghĩa là gì? Khi nào nên dùng?
7. Base model khác instruct model ở đâu?
8. Khi nào chọn RAG, khi nào chọn fine-tune?
9. Model 3B ở 4-bit cần khoảng bao nhiêu VRAM?
