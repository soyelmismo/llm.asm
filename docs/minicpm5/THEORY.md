# MiniCPM5-15B-A2.5B (`Q4_0` Dense + `Q2_0` MoE) on RX 470 4 GiB + i5-3470 (DDR3) — Exact Specification & Theoretical Ceilings

## 1. Hardware Inventory (`host="pc"`)
- **GPU**: AMD Radeon RX 470 (Polaris 10, GCN 4, 32 CUs, Wave64), `4,096 MiB` GDDR5 (`~3.50 GiB = 3,584 MiB` target peak VRAM cap with desktop active and zero GTT spill; engine VRAM budget `~2,850–2,950 MiB`), **`155 GB/s`** measured practical bandwidth, **`2.13 TFLOPS`** FP16/FP32 @ 50% MFU, stock 75W.
- **CPU**: Intel Core i5-3470 (4 cores / 4 threads, AVX1, 6 MiB L3), `15 GiB` DDR3 (`~12 GiB` available), **`21.55 GB/s`** measured practical bandwidth.
- **Host-Device / GTT**: Hard gate `peak_gtt <= 512 MiB` (zero GTT spill), `peak_vram <= 3,584 MiB`.

---

## 2. Exact Mathematical Specification (`LLM_ARCH_MINICPM5_MOE`)

Extracted verbatim from `/home/rot/llama.cpp/src/models/minicpm5-moe.cpp`, `/home/rot/llama.cpp/src/llama-model.cpp`, `/home/rot/llama.cpp/src/llama-arch.cpp`, `/home/rot/llama.cpp/src/llama-graph.cpp`, and verified against the GGUF header of `/home/rot/llm-asm/models/minicpm5-15b/MiniCPM5-15B-A2.5B-Q4_0.gguf`.

### 2.1 Hyperparameters (GGUF KV)
| Parameter | GGUF Key | Value |
|---|---|---:|
| Architecture | `general.architecture` | `minicpm5_moe` (`LLM_ARCH_MINICPM5_MOE`) |
| Layers | `minicpm5_moe.block_count` | `28` (`blk.0` dense, `blk.1..27` MoE) |
| Leading dense layers | `minicpm5_moe.leading_dense_block_count` | `1` |
| Hidden dim (`n_embd`) | `minicpm5_moe.embedding_length` | `2,048` |
| Dense FFN dim (`n_ff`, `blk.0`) | `minicpm5_moe.feed_forward_length` | `8,192` |
| MoE Expert FFN dim (`n_ff_exp`) | `minicpm5_moe.expert_feed_forward_length` | `512` |
| Routed experts (`n_expert`) | `minicpm5_moe.expert_count` | `160` |
| Active experts (`n_expert_used`) | `minicpm5_moe.expert_used_count` | `16` (`top-16`, `10.0%`) |
| Shared experts (`n_expert_shared`) | `minicpm5_moe.expert_shared_count` | `1` (`n_ff_shexp = 512`) |
| Attention heads (`n_head`) | `minicpm5_moe.attention.head_count` | `32` (`n_embd_q = 4,096 = 2 × n_embd`) |
| KV heads (`n_head_kv`) | `minicpm5_moe.attention.head_count_kv` | `2` (GQA 16:1, `n_embd_kv = 256`) |
| Head dim (`d_head`) | `attention.key_length` = `attention.value_length` | `128` (strictly equal) |
| Attention type | Full attention on all 28 layers | No SWA, no QK-norm, no QKV/O biases |
| RoPE type / `n_rot` / `freq_base` | `llama-model.cpp:3952`, `rope.dimension_count`, `rope.freq_base` | **`LLAMA_ROPE_TYPE_NEOX`**, `n_rot = 128`, `freq_base = 5,000,000.0` |
| RMSNorm epsilon | `minicpm5_moe.attention.layer_norm_rms_epsilon` | `1e-6` (`9.999999974752427e-07`) |
| Router gating function | `expert_gating_func` (default in `load_arch_hparams`) | **`SIGMOID`** (`LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID`) |
| Router weight normalization | `minicpm5_moe.expert_weights_norm` | `true` |
| Router scaling factor | `minicpm5_moe.expert_weights_scale` | **`3.66`** (`3.6600000858306885f`) |
| Vocabulary (`n_vocab`) | `minicpm5_moe.vocab_size` | `130,560` (untied `output.weight`) |
| Native context | `minicpm5_moe.context_length` | `524,288` (`512K`) |

### 2.2 Exact GGUF Tensor Inventory (`418` tensors total)
All shapes in GGML `(ne[0], ne[1], ...)` column-major order (where `mul_mat(W, x)` contracts along `ne[0]`):

- **Global (`3` tensors)**:
  - `token_embd.weight`: `[2048, 130560]` (CPU RAM lookup, 0 VRAM)
  - `output_norm.weight`: `[2048]` (`F32`)
  - `output.weight`: `[2048, 130560]` (untied LM head; fallback to `token_embd.weight` only if absent)
- **Layer 0 Dense (`blk.0`, `10` tensors)**:
  - `blk.0.attn_norm.weight`: `[2048]` (`F32`)
  - `blk.0.attn_q.weight`: `[2048, 4096]`
  - `blk.0.attn_k.weight`: `[2048, 256]`
  - `blk.0.attn_v.weight`: `[2048, 256]`
  - `blk.0.attn_gate.weight`: `[2048, 4096]` (loaded into `layer.wqkv_gate`)
  - `blk.0.attn_output.weight`: `[4096, 2048]` (loaded into `layer.wo`)
  - `blk.0.ffn_norm.weight`: `[2048]` (`F32`)
  - `blk.0.ffn_gate.weight`: `[2048, 8192]`
  - `blk.0.ffn_up.weight`: `[2048, 8192]`
  - `blk.0.ffn_down.weight`: `[8192, 2048]`
- **Layers 1–27 MoE (`blk.{i}`, `i = 1..27`, `15 × 27 = 405` tensors)**:
  - `blk.{i}.attn_norm.weight`: `[2048]` (`F32`)
  - `blk.{i}.attn_q.weight`: `[2048, 4096]`
  - `blk.{i}.attn_k.weight`: `[2048, 256]`
  - `blk.{i}.attn_v.weight`: `[2048, 256]`
  - `blk.{i}.attn_gate.weight`: `[2048, 4096]` (`layer.wqkv_gate`)
  - `blk.{i}.attn_output.weight`: `[4096, 2048]` (`layer.wo`)
  - `blk.{i}.ffn_norm.weight`: `[2048]` (`F32`)
  - `blk.{i}.ffn_gate_inp.weight`: `[2048, 160]` (`F32`, router linear projection)
  - `blk.{i}.exp_probs_b.bias`: `[160]` (`F32`, router selection bias — note GGUF name is `blk.{i}.exp_probs_b.bias`, NOT `ffn_exp_probs_b`)
  - `blk.{i}.ffn_gate_exps.weight`: `[2048, 512, 160]`
  - `blk.{i}.ffn_up_exps.weight`: `[2048, 512, 160]`
  - `blk.{i}.ffn_down_exps.weight`: `[512, 2048, 160]`
  - `blk.{i}.ffn_gate_shexp.weight`: `[2048, 512]`
  - `blk.{i}.ffn_up_shexp.weight`: `[2048, 512]`
  - `blk.{i}.ffn_down_shexp.weight`: `[512, 2048]`

Total: `3 + 10 + 405 = 418` tensors.

### 2.3 Forward Pass Equations (Layer `l = 0..27`)
1. **Embedding**:
   $$h^{(0)} = \text{token\_embd}[\text{tok\_id}] \in \mathbb{R}^{2048}$$
2. **Attention Pre-Norm (RMSNorm, $\epsilon = 10^{-6}$)**:
   $$x_{\text{attn}} = \text{RMSNorm}(h^{(l)}, w_{\text{attn\_norm}}^{(l)}, 10^{-6})$$
3. **Q, K, V Projections + Attention Gate**:
   $$Q = W_q x_{\text{attn}} \in \mathbb{R}^{32 \times 128}, \quad K = W_k x_{\text{attn}} \in \mathbb{R}^{2 \times 128}, \quad V = W_v x_{\text{attn}} \in \mathbb{R}^{2 \times 128}$$
   $$g_{\text{attn}} = W_{\text{attn\_gate}} x_{\text{attn}} \in \mathbb{R}^{4096}$$
4. **RoPE (`LLAMA_ROPE_TYPE_NEOX`, `n_rot = 128`, $\theta = 5\times 10^6$)**:
   Applied to each head of $Q$ and $K$ using split-half (NeoX) pairing $(j, j + 64)$ for $j \in [0, 64)$ with $\omega_j = 5000000^{-2j/128}$:
   $$\begin{pmatrix} x'_j \\ x'_{j+64} \end{pmatrix} = \begin{pmatrix} \cos(p \omega_j) & -\sin(p \omega_j) \\ \sin(p \omega_j) & \cos(p \omega_j) \end{pmatrix} \begin{pmatrix} x_j \\ x_{j+64} \end{pmatrix}$$
5. **GQA Attention (`32` Q heads, `2` KV heads, scale $= 1/\sqrt{128}$)**:
   $$a = \text{Attn}(Q_{\text{rope}}, K_{\text{cache}}, V_{\text{cache}}; \text{scale} = 1/\sqrt{128}) \in \mathbb{R}^{4096}$$
6. **Post-Attention Sigmoid Gate (BEFORE `wo`) + Output Projection + Residual**:
   $$a_{\text{gated}} = a \odot \sigma(g_{\text{attn}}), \quad \sigma(z) = \frac{1}{1 + e^{-z}}$$
   $$h_{\text{mid}}^{(l)} = h^{(l)} + W_o \, a_{\text{gated}}$$
7. **FFN Pre-Norm**:
   $$x_{\text{ffn}} = \text{RMSNorm}(h_{\text{mid}}^{(l)}, w_{\text{ffn\_norm}}^{(l)}, 10^{-6})$$
8. **SwiGLU Primitive** (used identically in `blk.0` dense FFN, shared experts, and routed experts; no clamp):
   $$\text{SwiGLU}(x; W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}) = W_{\text{down}}\Big(\text{SiLU}(W_{\text{gate}} x) \odot (W_{\text{up}} x)\Big), \quad \text{SiLU}(u) = u \cdot \sigma(u)$$
   - **Layer 0 (`l = 0`, Dense)**:
     $$y_{\text{ffn}} = \text{SwiGLU}(x_{\text{ffn}}; W_{\text{gate}}^{(0)}, W_{\text{up}}^{(0)}, W_{\text{down}}^{(0)})$$
   - **Layers 1–27 (`l = 1..27`, DeepSeek-V3-style Sigmoid MoE + Ungated Shared Expert)**:
     - Router logits & unbiased sigmoid probabilities:
       $$r = W_{\text{gate\_inp}}^{(l)} x_{\text{ffn}} \in \mathbb{R}^{160}, \quad p = \sigma(r) \in (0, 1)^{160}$$
     - Biased selection scores (DeepSeek-V3 bias affects **selection only**, NOT final weights):
       $$s = p + b_{\text{exp\_probs}}^{(l)}, \quad \mathcal{I} = \text{TopK}_{16}(s)$$
     - Normalized & scaled weights from **unbiased** $p_e$ (sum clamped to $\ge 2^{-14} = 6.103515625 \times 10^{-5}$):
       $$w_e = 3.66 \cdot \frac{p_e}{\max\!\left(\sum_{j \in \mathcal{I}} p_j,\; 6.103515625\times 10^{-5}\right)}, \quad e \in \mathcal{I}$$
     - Routed MoE output:
       $$y_{\text{moe}} = \sum_{e \in \mathcal{I}} w_e \cdot \text{SwiGLU}\!\left(x_{\text{ffn}};\; W_{\text{gate},e}^{(l)}, W_{\text{up},e}^{(l)}, W_{\text{down},e}^{(l)}\right)$$
     - Shared expert (NO gate; direct residual addition):
       $$y_{\text{shexp}} = \text{SwiGLU}\!\left(x_{\text{ffn}};\; W_{\text{gate\_shexp}}^{(l)}, W_{\text{up\_shexp}}^{(l)}, W_{\text{down\_shexp}}^{(l)}\right)$$
       $$y_{\text{ffn}} = y_{\text{moe}} + y_{\text{shexp}}$$
9. **Layer Output & LM Head**:
   $$h^{(l+1)} = h_{\text{mid}}^{(l)} + y_{\text{ffn}}$$
   $$\text{logits} = W_{\text{output}} \cdot \text{RMSNorm}(h^{(28)}, w_{\text{output\_norm}}, 10^{-6}) \in \mathbb{R}^{130560}$$

---

## 3. Exact Weight & KV Byte Breakdown (`Q4_0` Dense + `Q2_0` MoE)

Quantization block sizes used in `llm-asm`:
- **`Q4_0`**: `18 B / 32 elems` = `0.5625 B/param` (`4.50 bpw`)
- **`Q2_0`**: `9 B / 32 elems` (`18 B / 64 elems`) = `0.28125 B/param` (`2.25 bpw`)

### 3.1 Weights Breakdown
| Component | Shape / Count | Format | Exact Bytes | Size (MiB) | Size (MB) | Residency |
|---|---|---|---:|---:|---:|---|
| Attention (`q, k, v, gate, o`) | `28 × 26,214,400` params | `Q4_0` | `412,876,800` | `393.75` | `412.88` | GPU VRAM |
| Dense FFN `blk.0` (`gate, up, down`) | `50,331,648` params | `Q4_0` | `28,311,552` | `27.00` | `28.31` | GPU VRAM |
| Shared Experts `blk.1..27` (`gate, up, down`) | `27 × 3,145,728` params | `Q4_0` | `47,775,744` | `45.56` | `47.78` | GPU VRAM |
| Routers + `exp_probs_b` (`blk.1..27`) | `27 × (327,680 + 160)` | `F32` | `35,406,720` | `33.77` | `35.41` | GPU VRAM |
| RMSNorms (`28×2 + 1`) | `57 × 2,048` | `F32` | `466,944` | `0.45` | `0.47` | GPU VRAM |
| LM Head (`output.weight`) | `2048 × 130,560` | `Q4_0` | `150,405,120` | `143.44` | `150.41` | GPU VRAM |
| **Total Dense GPU-Resident (exact)** | — | `Q4_0`+`F32` | **`675,242,880`** | **`643.96`** | **`675.24`** | **GPU VRAM** |
| *Budgeted Dense GPU (with alignment / optional Q8_0 K,V)* | — | — | *`~707,788,800`* | *`~675.00`* | *`~707.79`* | **GPU VRAM** |
| Token Embedding (`token_embd.weight`) | `2048 × 130,560` | `Q4_0` | `150,405,120` | `143.44` | `150.41` | CPU RAM (`0` VRAM) |
| **1 Routed Expert (`gate+up+down`)** | `3 × 2048 × 512 = 3,145,728` | `Q2_0` | **`884,736`** | **`0.84375`** | **`0.885`** | CPU RAM + Strata VRAM |
| **All Routed Experts (`27 × 160`)** | `4,320` experts | `Q2_0` | **`3,822,059,520`** | **`3,645.00`** | **`3,822.06`** | CPU RAM + Strata VRAM |
| **Active Routed Experts (`c=1`, `27 × 16`)** | `432` experts/tok | `Q2_0` | **`382,205,952`** | **`364.50`** | **`382.21`** | Read/tok (GPU hit + CPU miss) |

### 3.2 KV Cache Breakdown (28 Full-Attention Layers, `n_head_kv = 2`, `head_dim = 128`)
Elements per token across all 28 layers: `28 × 2 (K,V) × 2 (kv_heads) × 128 = 14,336` elems/tok (`512` elems/tok/layer).

| KV Quant | Bytes / tok | `c=1 @ 32K` (`32,768` toks) | `c=8 @ 256K` (`262,144` toks) | GPU KV Read @ `32K` (`155 GB/s`) |
|---|---:|---:|---:|---:|
| **`Q4_0`** (`0.5625 B/el`) | **`8,064 B`** | **`252.00 MiB` (`264.24 MB`)** | **`2,016.00 MiB` (`2,113.93 MB`)** | `1.70 ms` (`c=1`) / `13.64 ms` (`c=8` step) |
| **`Q2_0`** (`0.28125 B/el`) | **`4,032 B`** | **`126.00 MiB` (`132.12 MB`)** | **`1,008.00 MiB` (`1,056.96 MB`)** | `0.85 ms` (`c=1`) / `6.82 ms` (`c=8` step) |

### 3.3 VRAM Budget & Strata Slot Capacity (`cap <= 3,584 MiB` total / `~2,860–2,940 MiB` engine budget)
Each Strata slot holds 1 `Q2_0` routed expert = **`884,736 B` (`0.84375 MiB`)**.

| Scenario | Dense (`~675 MiB`) | KV Cache | Compute/Scratch | Strata VRAM | Strata Slots (`0.84375 MiB/slot`) | % of `4,320` Experts in VRAM | Est. Peak VRAM (incl. Desktop) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`c=1 @ 32K`, `Q4_0` KV** | `675 MiB` | `252 MiB` | `~200 MiB` | `~1,730 MiB` | **`~2,050`** | **`47.5%`** | `~3.25–3.45 GiB` |
| **`c=1 @ 32K`, `Q2_0` KV** | `675 MiB` | `126 MiB` | `~200 MiB` | `~1,856 MiB` | **`~2,200`** | **`50.9%`** | `~3.25–3.45 GiB` |
| **`c=8 @ 256K`, `Q4_0` KV** | `675 MiB` | `2,016 MiB` | `~250 MiB` | `~240 MiB` | **`~285`** | **`6.6%`** (starved!) | `~3.55–3.65 GiB` (tight!) |
| **`c=8 @ 256K`, `Q2_0` KV** | `675 MiB` | `1,008 MiB` | `~250 MiB` | `~970 MiB` | **`~1,150`** | **`26.6%`** | `~3.30–3.50 GiB` |

---

## 4. Decode Theoretical Ceilings (`RX 470 155 GB/s` + `i5-3470 21.55 GB/s`)

Using exact `Q4_0` dense (`675.24 MB` = `643.96 MiB`) and `Q2_0` MoE (`382.21 MB/tok` at `c=1`). *(Note: using budgeted `675 MiB = 707.79 MB` dense adds `0.21 ms/step` on GPU, changing ceilings by `< 2%`.)*

### 4.1 `c=1 @ 32K` Saturated (`32,768` KV tokens read per emitted token)
Total bytes/tok = `675.2 MB` dense + `382.2 MB` active MoE + KV (`264.2 MB` `Q4_0` or `132.1 MB` `Q2_0`) = **`1,321.7 MB/tok` (`Q4_0` KV)** or **`1,189.6 MB/tok` (`Q2_0` KV)**.
*(At short context `L ≈ 0`, subtract `264.2 MB` / `1.70 ms` from GPU time.)*

| Configuration & Strata Hit Rate | GPU Read (`MB/tok`) | `t_GPU` (`155 GB/s`) | CPU Read (`MB/tok`) | `t_CPU` (`21.55 GB/s`) | **Serial Ceiling** (`1/(t_G+t_C)`) | **Overlapped Ceiling** (`1/max(t_G,t_C)`) |
|---|---:|---:|---:|---:|---:|---:|
| **`Q4_0` KV (`252 MiB`), `0%` hit** (all MoE CPU) | `939.5` | `6.06 ms` | `382.2` | `17.74 ms` | **`42.0 tok/s`** | **`56.4 tok/s`** |
| **`Q4_0` KV (`252 MiB`), `47.5%` hit** (uniform worst case, `2,050` slots) | `1,120.8` | `7.23 ms` | `200.8` | `9.32 ms` | **`60.4 tok/s`** | **`107.3 tok/s`** |
| **`Q4_0` KV (`252 MiB`), `85%` hit** (realistic Zipf, `2,050` slots) | `1,264.4` | `8.16 ms` | `57.3` | `2.66 ms` | **`92.4 tok/s`** | **`122.6 tok/s`** |
| **`Q4_0` KV (`252 MiB`), `90%` hit** (warm Zipf, `2,050` slots) | `1,283.5` | `8.28 ms` | `38.2` | `1.77 ms` | **`99.5 tok/s`** | **`120.8 tok/s`** |
| **`Q4_0` KV (`252 MiB`), `100%` hit** (GPU-only upper bound) | `1,321.7` | `8.53 ms` | `0.0` | `0.00 ms` | **`117.3 tok/s`** | **`117.3 tok/s`** |
| **`Q2_0` KV (`126 MiB`), `90%` hit** (warm Zipf, `2,200` slots) | `1,151.3` | `7.43 ms` | `38.2` | `1.77 ms` | **`108.7 tok/s`** | **`134.6 tok/s`** |

**Key takeaway (`c=1 @ 32K`)**: At `2,050` Strata slots (`47.5%` of all experts in VRAM), realistic Zipf locality (`85–90%` hit) makes `c=1 @ 32K` **GPU-bandwidth-bound** (`8.16–8.28 ms` GPU vs `1.77–2.66 ms` CPU) with a hard physical ceiling of **`92–100 tok/s` serial** (`~121–123 tok/s` overlapped). Notice KV read alone (`264.2 MB = 1.70 ms`) is **`20.5%`** of GPU decode time at 32K!

### 4.2 `c=8 @ 256K` Saturated (`8 × 32,768 = 262,144` KV tokens total)
Per batch step (emits `8` tokens):
- Dense weights are read **once per step**: `675.2 MB/step` (`84.4 MB/tok`, `8×` amortized).
- Expected unique routed experts per layer under uniform routing:
  $$E[\text{unique}/layer] = 160 \times \left(1 - \left(\frac{144}{160}\right)^8\right) = 91.125 \implies 27 \times 91.125 = 2,460.4\text{ experts/step}$$
  $$B_{\text{MoE,step}} = 2,460.4 \times 884,736\text{ B} = 2,176.8\text{ MB/step}\quad (272.1\text{ MB/tok},\; -28.8\%\text{ vs }c=1)$$
  *(With real Zipf skew across 8 streams, unique experts/step drop further to `~1,500–2,000`, so the table below is a conservative analytical bound.)*
- KV cache read per step (`8 × 32K`): **`2,113.9 MB/step`** (`Q4_0` KV) vs **`1,057.0 MB/step`** (`Q2_0` KV).

| KV Config & Strata Hit Rate | GPU Read (`MB/step`) | `t_GPU` (`155 GB/s`) | CPU Read (`MB/step`) | `t_CPU` (`21.55 GB/s`) | **Serial Agg (`per-stream`)** | **Overlapped Agg (`per-stream`)** |
|---|---:|---:|---:|---:|---:|---:|
| **`Q4_0` KV (`2,016 MiB`, `~285` slots = `6.6%`), `0%` hit** | `2,789.2` | `17.99 ms` | `2,176.8` | `101.01 ms` | **`67.2 tok/s`** (`8.4/s`) | **`79.2 tok/s`** (`9.9/s`) |
| **`Q4_0` KV (`2,016 MiB`, `~285` slots = `6.6%`), `6.6%` hit** (uniform) | `2,932.8` | `18.92 ms` | `2,033.1` | `94.34 ms` | **`70.6 tok/s`** (`8.8/s`) | **`84.8 tok/s`** (`10.6/s`) |
| **`Q4_0` KV (`2,016 MiB`, `~285` slots = `6.6%`), `20%` hit** (Zipf) | `3,224.5` | `20.80 ms` | `1,741.4` | `80.81 ms` | **`78.7 tok/s`** (`9.8/s`) | **`99.0 tok/s`** (`12.4/s`) |
| **`Q2_0` KV (`1,008 MiB`, `~1,150` slots = `26.6%`), `0%` hit** | `1,732.2` | `11.18 ms` | `2,176.8` | `101.01 ms` | **`71.3 tok/s`** (`8.9/s`) | **`79.2 tok/s`** (`9.9/s`) |
| **`Q2_0` KV (`1,008 MiB`, `~1,150` slots = `26.6%`), `26.6%` hit** (uniform) | `2,311.2` | `14.91 ms` | `1,597.8` | `74.14 ms` | **`89.8 tok/s`** (`11.2/s`) | **`107.9 tok/s`** (`13.5/s`) |
| **`Q2_0` KV (`1,008 MiB`, `~1,150` slots = `26.6%`), `65%` hit** (realistic Zipf) | `3,147.1` | `20.30 ms` | `761.9` | `35.35 ms` | **`143.7 tok/s`** (`18.0/s`) | **`226.3 tok/s`** (`28.3/s`) |
| **`Q2_0` KV (`1,008 MiB`, `~1,150` slots = `26.6%`), `75%` hit** (warm Zipf) | `3,364.8` | `21.71 ms` | `544.2` | `25.25 ms` | **`170.4 tok/s`** (`21.3/s`) | **`316.8 tok/s`** (`39.6/s`) |
| **`Q2_0` KV (`1,008 MiB`, `~1,150` slots = `26.6%`), `77.6%` hit** (`t_G ≈ t_C` balance) | `3,421.4` | `22.07 ms` | `487.6` | `22.63 ms` | **`179.0 tok/s`** (`22.4/s`) | **`353.6 tok/s`** (`44.2/s`) |

**Key takeaway (`c=8 @ 256K`)**: `Q2_0` KV is **architecturally mandatory** for `c=8 @ 256K` on 4 GiB VRAM. `Q4_0` KV (`2,016 MiB`) consumes `~70%` of engine VRAM, starving Strata to `~285` slots (`6.6%`) and trapping `c=8` on CPU DDR3 (`80–94 ms/step`, ceiling `71–79 tok/s` serial). Switching to `Q2_0` KV (`1,008 MiB`) simultaneously halves GPU KV bandwidth (`13.64 → 6.82 ms/step`) and quadruples Strata capacity (`~1,150` slots = `26.6%`), raising the `c=8 @ 256K` ceiling by **`~2.0–3.2×`** (`144–170 tok/s` serial, `226–317 tok/s` overlapped).

---

## 5. Prefill, TTFT & Startup Ceilings

- **Active linear params per token**: `2.228B` (excluding LM head) / `2.496B` (including LM head).
- **Prefill compute ceiling** (`2.13 TFLOPS` @ 50% MFU on RX 470, $\text{FLOPs/tok} = 2 P_{\text{act}} + 4 L_{\text{layers}} n_{\text{head}} d_{\text{head}} (L/2)$):
  - `L = 512`: `4.57 GFLOP/tok` → **`465.7 tok/s`**
  - `L = 4,096`: `5.40 GFLOP/tok` → **`394.7 tok/s`**
  - `L = 32,768`: `11.97 GFLOP/tok` → **`177.9 tok/s`**
  *(Note: CPU-resident MoE misses during prefill will bottleneck effective prefill well below GPU compute ceiling unless batched/chunked or promoted to Strata.)*
- **Short-prompt TTFT floor**: 1 forward pass (`~10–24 ms`) + tokenization & Vulkan dispatch (`~5–15 ms`) → **`~15–40 ms`**.
- **Startup floor**: Total packed weights `~4.43 GiB` (`644 MiB` dense + `143 MiB` embd + `3,645 MiB` MoE). From warm OS page cache (`~10 GB/s` memcpy + PCIe upload of `644 MiB` dense @ `~6 GB/s`) → **`~0.6–1.5 s`** with precompiled SPIR-V pipelines (zero JIT/shader compile).
