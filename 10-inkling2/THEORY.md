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

## Pure ASM + Vulkan 1.3 + Strata (`build/asm-inkling2-vk`) vs `llama.cpp` vs Techo Físico (Ronda 9)

Binario final `build/asm-inkling2-vk` (`234,920 B` stripped, `NEEDED: [libvulkan.so.1]` únicamente, `0 non-AVX1`, `IK2_VRAM_BUDGET_BYTES = 2700 MiB`, `k=8` expertos activos completos): incorpora caché Strata LRU con promoción async (`promo_dma`), readback `HOST_CACHED`, y deduplicación batch AVX1 en `ik2_cpu_q2_0.asm`.

### Comparativa Honesta de Motores y Techo Físico

| Motor / Referencia | Contexto / Carga | `c1` Decode | `c4` Decode (`per-stream`) | `c8` Decode (`per-stream`) | `peak_vram` | `peak_gtt` | Notas / Cavidad Metodológica |
|---|---|---:|---:|---:|---:|---:|---|
| **`llama.cpp` base** (`r8-vk-nostreamk`, 7.5 core, `k=8`) | `32K` HTTP (`p~60 / g64`) | 6.67 tok/s | 9.21 tok/s (`2.30/s`) | — | 3978.4 MiB | 465.4 MiB | Servidor HTTP completo, KV `q4_0`, `GGML_VK_DISABLE_STREAM_K=1` |
| **`llama.cpp + Strata`** (`w2-strata-dedup-2200-s95`, `k=8`) | `32K` HTTP (`p~60 / g64`) | 7.43 tok/s | 13.14 tok/s (`3.28/s`) | — | 3916.8 MiB | 471.8 MiB | Caché MoE `2200 MiB` (`cpu_share=0.95`), `k=8` |
| **`build/asm-inkling2-vk`** (100% NASM AVX1 + VK 1.3 + Strata, `k=8`) | `4K` `--bench` (`p16 / g32`) | **9.71 tok/s** | **16.27 tok/s** (`4.07/s`) | **16.04 tok/s** (`2.01/s`) | **3255.9–3396.8 MiB** | **313.9–325.9 MiB** | `916 / 847 / 755` slots Strata (`88.6% / 88.3% / 84.9%` hit) |
| **`build/asm-inkling2-vk`** (100% NASM AVX1 + VK 1.3 + Strata, `k=8`) | `4K` `--bench` (`p64 / g64`) | **8.70 tok/s** | **17.21 tok/s** (`4.30/s`) | **17.86 tok/s** (`2.23/s`) | **3234.4–3275.7 MiB** | **323.9–329.9 MiB** | `916 / 847 / 755` slots Strata (`92.2% / 91.7% / 89.6%` hit) |
| **`build/asm-inkling2-vk`** (100% NASM AVX1 + VK 1.3 + Strata, `k=8`) | `32K` `--bench` (`p32/g32` `c1`, `p16/g16` `c4`) | **11.37 tok/s** | **16.69 tok/s** (`4.17/s`) | — | **3228.2–3228.6 MiB** | **313.9 MiB** | `798 / 729` slots Strata (`90.6% / 82.9%` hit), sin GTT spill |
| **Techo físico (6-core estático, sin Strata)** | RX 470 `155 GB/s` + i5-3470 `21.55 GB/s` | ~28.2 tok/s | ~35 tok/s | — | — | — | `564 MB` CPU (`26.2 ms`) + `1.1 GB` GPU (`7.1 ms`), 0 overhead |
| **Techo físico idealizado (Strata 90% hit, 0 overhead)** | RX 470 `155 GB/s` + i5-3470 `21.55 GB/s` | ~68.5 tok/s | ~130+ tok/s | — | — | — | `1.61 GB` GPU (`10.4 ms`) + `90 MB` CPU misses (`4.2 ms`), sin sync/dispatch |

### Lectura Honesta de Cuellos de Botella (`PROF(ms/tok)`) y Metodología
- **Ventaja real vs `llama.cpp`**: Con los mismos `k=8` expertos activos y `<= 3400 MiB` de VRAM (`~650–740 MiB` menos VRAM que `llama.cpp`), `asm-inkling2-vk` supera a `llama.cpp` base en **+30% a +70%** en `c1` (`8.70–11.37` vs `6.67 tok/s`) y **+77% a +87%** en `c4` (`16.27–17.21` vs `9.21 tok/s`), y supera a `llama.cpp + Strata` en **+17% a +53%** en `c1` y **+24% a +31%** en `c4` (`16.27–17.21` vs `13.14 tok/s`).
- **Advertencia metodológica**: `asm-inkling2-vk --bench` mide decodificación greedy directa en proceso local sin overhead de servidor HTTP/JSON ni plantilla de chat; además, los prompts sintéticos repetitivos en `--bench` tienden a concentrar el enrutamiento MoE (elevando el hit rate Strata a `88–92%`), mientras que prompts reales cortos (`-p "..." -n 16..24`) empiezan con caché fría (`76–80%` hit rate, `4.4–5.8 tok/s`).
- **Distancia al techo físico**: En `c1` (`p64/g64`, `8.70 tok/s`, `114.9 ms/tok`), el tiempo se reparte en `pre_moe=40.68 ms` (envío Vulkan/atención/router), `cpu_miss=35.08 ms` (misses MoE `Q2_0` en DDR3/AVX1), `gpu_wait=30.16 ms` (cómputo GPU + sincronización), `promo_dma=3.94 ms` y `lm_head=3.54 ms`. En `c4`/`c8`, la amortización reduce `pre_moe` a `8.5–13.2 ms/tok` y `gpu_wait` a `11.2–19.3 ms/tok`, dejando `cpu_miss` (`21.7–30.6 ms/tok`) como el cuello de botella dominante.
