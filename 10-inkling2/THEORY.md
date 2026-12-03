# Inkling-2-Mini (`IQ2_S`) on RX 470 4 GiB + i5-3470 (DDR3) — Theoretical Ceilings

## Hardware (`pc`)
- **GPU**: AMD Radeon RX 470 (Polaris 10, GCN 4, 32 CUs, Wave64), `4096 MiB` GDDR5 (`~3.65 GiB` usable with desktop), `~155 GB/s` practical bandwidth, `2.13 TFLOPS` @ 50% MFU, stock 75W.
- **CPU**: Intel Core i5-3470 (4 cores / 4 threads, AVX1, 6 MiB L3), `15 GiB` DDR3 (`~12 GiB` available), `~18–22 GB/s` practical memory bandwidth.
- **PCIe / Host-Device**: `GTT_SPILL` threshold `> 512 MiB`; target `peak_vram <= 3.50 GiB` with zero GTT spill.

## Model Architecture (`inkling2_loop`, `Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf`, 26.07B params, 8.359 GiB)
- **Looped Sparse MoE**: `24` physical layers (`blk.0..23`) → **`48` effective layers**:
  - Pre-loop: `blk.0..5` (6 layers: 5 SWA-1024 + 1 FULL `blk.5`)
  - Core loop: `blk.6..17` (**12 layers × 3 passes = 36 effective layers**: 30 SWA-1024 + 6 FULL)
  - Post-loop: `blk.18..23` (6 layers: 5 SWA-1024 + 1 FULL `blk.23`)
  - **75% of all MoE expert traffic occurs in the 12 core layers (`blk.6..17`)** because each physical core layer executes 3 times per token!
- **Dimensions**: `hidden=2304`, `n_heads=24`, `n_kv_heads=8`, `head_dim=128`, `intermediate=1152`, `128` routed experts (`8` active/tok = `6.25%`), `0` shared experts, `vocab=201024`, `context_length=1,048,576`.
- **Weight Breakdown (`IQ2_S`, 2.75 bpw)**:
  - Dense GPU-resident (Attention `393.7 MiB` + LM Head `234.7 MiB` + Routers `27.0 MiB` + Loop Controllers & Norms `109.7 MiB`): **`~765 MiB`**
  - Routed MoE Experts (`24` physical layers, mixed `IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`Q2_0`/`IQ4_NL`): **`~6.74 GiB`** (`~287 MiB`/physical layer avg; `Q2_0` core layers `blk.6,7,12,13` total `~967 MiB`; 6 core layers `blk.6,7,9,12,13,14` total `~1666 MiB`)
  - Token Embedding (`token_embd.weight`, BF16): **`883.4 MiB`** (CPU RAM lookup, 0 VRAM)

## VRAM Budget at `--ctx 32768` (`-kvu`, 40 SWA-1024 + 8 FULL effective layers)
Per token per layer: `8 × 128 × 2 = 2048` elems (`4096 B` FP16, `2176 B` Q8_0, `1152 B` Q4_0).

| Configuration | Dense + LM | KV 32K (`c=1` / `c=4`) | Core MoE on GPU | Compute/Scratch + Desktop | Est. Peak VRAM | Headroom (3.65 GiB) |
|---|---:|---:|---:|---:|---:|---:|
| **0 core (`Q8_0` KV)** | 765 MiB | 629 / 884 MiB | 0 MiB | ~550 MiB | ~2.0–2.2 GiB | +1.5 GiB |
| **4 core (`Q8_0` KV)** | 765 MiB | 629 / 884 MiB | 967 MiB | ~550 MiB | ~2.9–3.2 GiB | +0.5 GiB |
| **6 core (`Q8_0` KV)** | 765 MiB | 629 / 884 MiB | 1666 MiB | ~550 MiB | ~3.6–3.9 GiB | Tight (watch GTT!) |
| **6 core (`Q4_0` KV)** | 765 MiB | 333 / 468 MiB | 1666 MiB | ~550 MiB | ~3.3–3.5 GiB | +0.2–0.3 GiB |

## Decode Theoretical Ceilings (`c1` and `c4`, DDR3 20 GB/s + RX 470 155 GB/s)
Active MoE bytes per token across 48 effective layers (8/128 experts = 6.25%):
- `0 core on GPU`: `~860 MiB` (`~902 MB`) CPU + `~765 MiB` GPU dense → CPU time `902 MB / 20 GB/s ≈ 45.1 ms`, GPU time `~5.5 ms` → **c1 ceiling ≈ `19.8 tok/s`** (`18–22 tok/s` for 18–22 GB/s DDR3).
- `4 core on GPU` (`12/48 = 25%` effective MoE offloaded to GPU): `~676 MB` CPU (`33.8 ms`) + `~1.0 GB` GPU (`6.5 ms`) → **c1 ceiling ≈ `24.8 tok/s`** (`+25%`).
- `6 core on GPU` (`18/48 = 37.5%` effective MoE offloaded to GPU): `~564 MB` CPU (`28.2 ms`) + `~1.1 GB` GPU (`7.2 ms`) → **c1 ceiling ≈ `28.2 tok/s`** (`+42%`).
- `c4` concurrent decode: 4 independent tokens activate `128 × (1 - (120/128)^4) ≈ 29.2` unique experts/layer (~3.65× c1 experts vs 4× tokens = ~9.5% batch reuse on CPU, plus near-4× amortization on GPU dense layers) → **c4 aggregate ceiling ≈ `22–35 tok/s`** depending on core layers in GPU.
- **Note on `--no-op-offload`**: With host MoE tensors, llama.cpp's default op-offload copies active expert weights over PCIe to GPU for matmul; `--no-op-offload` keeps host-resident MoE matmuls on CPU, avoiding PCIe transfer overhead and GTT pressure during prefill/decode.

## Measured Hill-Climb Progression (Rondas 4 → 8, `-c 32768 -kvu -np 4`)

| Milestone | Key Lever | `c1` Decode | `c4` Decode (`per-stream`) | `peak_vram` | `peak_gtt` | Status |
|---|---|---:|---:|---:|---:|---|
| `r4-base-0core` | 0 core GPU, default op-offload | 3.46 tok/s | 5.17 tok/s (`1.29/s`) | 4066.7 MiB | 2624.5 MiB | `GTT_SPILL` |
| `r4-no-op-offload` | `--no-op-offload` (eliminates spill, -1.86 GiB VRAM) | 3.71 tok/s | 5.31 tok/s (`1.33/s`) | 2207.2 MiB | 511.7 MiB | `OK` |
| `r4-6core-q8` | 6 core layers (`blk.6,7,9,12,13,14`) + KV `q8_0` | 5.53 tok/s | 7.75 tok/s (`1.94/s`) | 3876.6 MiB | 511.7 MiB | `OK` |
| `r5-7core-q4` | AVX1 `Q2_0` + 7 core layers + KV `q4_0` | 6.27 tok/s | 8.49 tok/s (`2.12/s`) | 3843.7 MiB | 511.7 MiB | `OK` |
| `r6-75core-q4-ub128` | +`blk.11.ffn_gate_up_exps` (7.5 core) + `-ub 128` | 6.62 tok/s | 9.09 tok/s (`2.27/s`) | 3939.1 MiB | 465.4 MiB | `OK` |
| `r7-t4-poll100` | `-t 4 -tb 4 --poll 100` | 6.47 tok/s | 9.25 tok/s (`2.31/s`) | 3946.7 MiB | 465.4 MiB | `OK` |
| **`r8-vk-nostreamk`** | **`GGML_VK_DISABLE_STREAM_K=1`** (production winner) | **6.67 tok/s** | **9.21 tok/s (`2.30/s`)** | **3978.4 MiB** | **465.4 MiB** | **`OK`** |

- **Production script**: `scripts/run_inkling2_server.sh` (locks `/tmp/gemma4-gpu.lock`, applies `r8-vk-nostreamk` flags with `--kv-unified-per-slot`).
- **DSpark rejected**: even with only 3 core layers in VRAM (`r6-dspark-3core-k2`), DSpark Q8_0 spilled GTT (`580.8 MiB`) and trailed `7.5-core` (`c1=6.04`, `c4=6.88`).
- **Native reasoning flags**: uses `--reasoning-format auto --reasoning-effort low --reasoning-budget -1` (never `--reasoning-format deepseek --reasoning-budget 0`, which causes `<|message_model|><|content_thinking|><|end_message|>` control-token loops on Inkling-2-Mini's native template).
