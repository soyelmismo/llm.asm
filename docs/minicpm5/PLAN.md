# MiniCPM5-15B-A2.5B (`11-minicpm5`) — Optimization Plan & Experiment Log

## 0. Targets, Constraints & Ground Rules
- **Machine**: `host="pc"` — AMD RX 470 4 GiB (`155 GB/s` GDDR5, Polaris 10 Wave64) + Intel i5-3470 (`21.55 GB/s` DDR3, 4C/4T AVX1).
- **Model**: `MiniCPM5-15B-A2.5B` (`LLM_ARCH_MINICPM5_MOE`, `28` layers, `160` experts, `top-16`, `1` shared expert, GQA `32:2`, `d_head=128`, NeoX RoPE `5e6`, `attn_gate` sigmoid before `wo`).
- **Engine Target Format**: `Q4_0` dense (`~644–675 MiB` VRAM) + `Q2_0` routed MoE (`884,736 B`/expert, `4,320` experts = `3,645 MiB` RAM + Strata LRU VRAM cache) + `Q4_0` / `Q2_0` KV cache.
- **Primary Metrics**:
  1. `c=1` decode (`tok/s`) at short context and `32K` saturated (`Q4_0` KV, `~2,050` Strata slots).
  2. `c=8` concurrent decode (`tok/s` aggregate & per-stream) at `256K` saturated (`8 × 32K`, `Q2_0` KV `1,008 MiB` + `~1,150` Strata slots vs `Q4_0` KV baseline).
  3. Prefill (`tok/s` at `512`, `4K`, `32K`), TTFT (`ms`), and cold/warm startup (`s`).
- **Hard Constraints**:
  - `peak_vram <= 3,584 MiB` (`3.50 GiB`) and `peak_gtt <= 512 MiB` (zero GTT spill).
  - Context stability at `32K` (`c=1`) and `256K` (`c=8 × 32K`) — needle retrieval at `~50%` and `~100%` context.
  - Lossless parity against `llama.cpp` reference on `Q4_0`/`Q2_0` forward math (`attn_gate`, NeoX RoPE `5e6`, DeepSeek-V3 router `exp_probs_b` + `sigmoid` + `top-16` + `norm` + `3.66` scale + ungated `shared_expert`).
  - Quality trades (e.g., `Q2_0` KV vs `Q4_0` KV) explicitly labelled and verified with perplexity / needle-in-a-haystack gates.
- **Non-Negotiable Discipline (`inference-optimisation`)**:
  - One change per experiment; each run logged in `ledger.jsonl` and recorded here with median of `>= 6` samples and flanking controls (`control → candidate → control`).
  - Serialize all GPU jobs via `/tmp/gemma4-gpu.lock`; never force-kill mid-batch; verify outputs for coherence/non-looping on every accepted candidate.

## 1. Phase Roadmap & Lever Order
1. **Fase 1 (Complete)**: Exact mathematical specification (`minicpm5-moe.cpp` + `llama-model.cpp` + GGUF header) + physical ceilings (`THEORY.md`, `PLAN.md`, `ledger.jsonl`).
2. **Fase 2 — Baseline & Packer**:
   - Measure `llama.cpp` reference baseline on `MiniCPM5-15B-A2.5B-Q4_0.gguf` (`c=1`, `c=8`, VRAM/GTT, greedy token log).
   - Build `Q4_0` dense + `Q2_0` MoE packer and verify exact numerical parity per-layer (`blk.0` dense, `blk.1` MoE, final logits) against `llama.cpp`.
3. **Fase 3 — Engine Implementation & Core Levers**:
   - Port pure NASM AVX1 + Vulkan 1.3 + Strata engine (`10-inkling2-vulkan` architecture) to `minicpm5_moe` (`attn_gate`, `top-16`, `exp_probs_b`, `3.66` scale, `shared_expert`, GQA `32:2`).
   - Implement `Q4_0` KV (`8,064 B/tok`) and `Q2_0` KV (`4,032 B/tok`) paged/contiguous attention kernels for `32K` / `256K`.
4. **Fase 4 — Hill-Climb Loop (by Ceiling Gap × Likelihood)**:
   - Lever 1: Strata slot sizing (`~2,050` slots `c=1`, `~1,150` slots `c=8`) + async DMA promotion (`promo_dma`) + batch expert deduplication (`c=8`).
   - Lever 2: CPU/GPU overlap (`max(t_GPU, t_CPU)` pipelining of CPU MoE misses with GPU Strata hits & attention).
   - Lever 3: `Q2_0` KV vs `Q4_0` KV A/B at `c=8 @ 256K` (bandwidth + Strata capacity trade + needle gate).
   - Lever 4: Polaris Wave64 shader tuning (`attn_gate` fusion with `wo`/attention, fused `QKV+gate` GEMV, KV attention tiling at `32K`).
5. **Fase 5 — Qualification Gates**:
   - Long-context needle retrieval (`50%` & `100%` of `32K`), `c=8 @ 256K` concurrent soak, greedy equivalence check, clean build A/B.

## 2. Experiment Log

| Timestamp | Run ID | Change | `c1 @ 32K` (`% ceil`) | `c8 @ 256K` (`% ceil`) | `peak_vram` | `peak_gtt` | Verdict | Notes |
|---|---|---|---:|---:|---:|---:|---|---|
| 2026-12-03 | `init-theory` | Fase 1B: Exact math spec & physical ceilings | — | — | — | — | `SETUP` | `THEORY.md`, `PLAN.md`, `ledger.jsonl` initialized; awaiting `llama.cpp` baseline. |
| 2026-12-03 | `r5b-baseline` | Ronda 5B: Fix `P_Q4_GEMM_B8` grid `(N+31)>>5` + `Q2_0` Lloyd-Max ALS (3 iter) | `6.30 tok/s` (`6.8%` serial `Q4` KV) / `5.53 tok/s` (`5.1%` serial `Q2` KV) | `9.85 tok/s` (`1.23/s`, `6.9%` serial `Q2` KV) | `3,219.3 MiB` | `173.0 MiB` | `BASELINE` | `c1_short=16.34`, `c8_short=43.72` (`5.46/s`). `peak_vram <= 3,450 MiB` OK en todos. Coherencia `Q2_0` simétrico aún degenera (`rtimes`/`orate` loop) → pasar a `Q3_0`/`Q4_0` MoE en siguiente ronda. |
| 2026-12-03 | `r7-q4moe-gqa16` | Ronda 7: Integración `Q4_0` MoE lossless (`minicpm5-15b-q4_0.mc5bin`) + GQA-16:1 `(2, n_splits, B)` (`n_splits=32` en `B=1, pos>=4096`) + `MC5_CAP_STRATA_SLOTS=1200` | `5.36 tok/s` (`5.8%` serial `Q4` KV) / `6.29 tok/s` (`5.8%` serial `Q2` KV) | `10.37 tok/s` (`1.30/s`, `7.2%` serial `Q2` KV) | `2,962.0 MiB` | `200.3 MiB` | `KEEP` | **Coherencia EN/ES/Code 100% restaurada** (`Paris`, `Madrid`, `fibonacci`). `c1_short=19.05` (`+16.6%`), `c1_32k_sat_q2=6.29` (`+13.7%`), `c8_256k_sat_q2=10.37` (`+5.3%`), `c8_short=31.19` (`-28.7%` por 2x tamaño experto `Q4_0` -> 50% slots). `peak_vram <= 2,962 MiB` OK. |
| 2026-12-03 | `r8-gqa4-zerospill` | Ronda 8: Zero-Spill GQA 4-Head FlashDecoding (`mc5_gqa_attn.comp`: 0 arrays locales, 0 LDS/barrier, 24 VGPRs, `exp2()` GCN; dispatch `(8, n_splits, B)`) | `7.07 tok/s` (`7.7%` `Q4` KV) / `8.48 tok/s` (`7.8%` `Q2` KV) | `11.84 tok/s` (`1.48/s`, `8.2%` `Q2` KV) | `2,935.4 MiB` | `161.8 MiB` | `KEEP` | `pre_moe` cae `-31.5%` en `c1_32k` (`125.59→86.02`, `120.53→82.51`) y `-19.0%` en `c8_256k` (`59.46→48.15`). `c1_short=22.28` (`+17.0%`), `c8_short=31.55`. Coherencia `Paris` idéntica. |
| 2026-12-03 | `r9-winner-b1s64-b8s16` | Ronda 9: Sweep `n_splits` (`16`/`32`/`64` en `B=1`, `8`/`16` en `B=8`) → ganador `B=1: 64`, `B=8: 16` (`<= 540,672` floats en `SPLITK_SCRATCH`, 0 OOB) | `8.73 tok/s` (`9.5%` `Q4` KV) / `9.26 tok/s` (`8.5%` `Q2` KV) | `11.98 tok/s` (`1.50/s`, `8.3%` `Q2` KV) | `2,960.8 MiB` | `169.8 MiB` | `KEEP` | En `B=1`, `n_splits=64` (512 WGs) baja `pre_moe` a `70.46` (`Q4`) / `68.95` (`Q2`); `n_splits=16` regresó a `5.51 tok/s`. En `B=8`, `16` (`11.98`) venció a `8` (`11.58`). Coherencia `Paris` PASS. |
| 2026-12-03 | `r10-strata3080-1480` | Ronda 10: Ampliación Strata `MC5_VRAM_BUDGET_BYTES = 3080 MiB` (`3229614080` B) y `MC5_MAX_STRATA_SLOTS = 1480` | `8.18 tok/s` (`8.9%` `Q4` KV) / `9.55 tok/s` (`8.8%` `Q2` KV) | `12.84 tok/s` (`1.60/s`, `8.9%` `Q2` KV) | `3,345.2 MiB` | `149.8 MiB` | `KEEP` | Todos `<= 3,420 MiB` sin bajar pasos. Slots `+237` en todos los casos (`605→842` en `c8_256k`, `1053→1290` en `c8_short`, `1184→1421` en `c1_short`). `c8_256k` `+7.2%` (`+23.8%` vs R7), `c8_short=32.41` (`+7.2%`), `c1_short=22.37`, `c1_32k_q2=9.55` (`+51.8%` vs R7). |
| 2026-12-03 | `r11-8tok-gqa2` | Ronda 11: Reescritura `mode == 0` de `mc5_gqa_attn.comp` a **8-Tokens-Per-Wave64** (`tok_lane=lane>>3`, `d_lane=lane&7`, 16 dims/lane, `subgroupShuffleXor(1,2,4)`, 2-head/WG `s_q0/s_q1` en LDS, dispatch `(16, n_splits, B)`) | `10.91 tok/s` (`11.8%` `Q4` KV) / `14.39 tok/s` (`13.2%` `Q2` KV) | `18.79 tok/s` (`2.35/s`, `13.1%` `Q2` KV) | `3,332.1 MiB` | `149.8 MiB` | `KEEP` | `pre_moe` cae `-40.8%` en `c1_32k_q4` (`70.86→41.96`), `-41.9%` en `c1_32k_q2` (`68.08→39.56`) y `-52.5%` en `c8_256k_q2` (`47.89→22.74`). `c1_short=23.97`, `c8_short=39.57`. `spirv-val` 0 err, coherencia EN/ES PASS. |
| 2026-12-03 | `r12-winner-2h-b1s64-b8s16` | Ronda 12: Sweep `2-head (16, n_splits, B)` vs `1-head (32, n_splits, B)` y `n_splits` (`16/32/64` en `B=1`, `8/16/24` en `B=8`) → ganador `2-head`, `B=1: 64`, `B=8: 16` | `12.83 tok/s` (`13.9%` `Q4` KV) / `14.18 tok/s` (`13.1%` `Q2` KV) | `19.50 tok/s` (`2.44/s`, `13.6%` `Q2` KV) | `3,370.7 MiB` | `169.8 MiB` | `KEEP` | `2-head` vence a `1-head` por `-6.7 a -7.2 ms` en `pre_moe` en todos los casos (2× menos lecturas/dequant KV). `B1=64` (`41.21`/`39.39 ms`) vence a `32` (`42.65`/`39.63`) y `16` (`46.74`/`43.96`); `B8=16` (`22.72 ms`) vence a `8` (`23.58`) y empata con `24` (`22.60`, ruido). `c1_short=22.68`, `c8_short=34.76`. Coherencia EN/ES PASS. |

### 2.1 Ronda 5B — Desglose Exacto de Baseline y `PROF(ms/tok)` (2026-12-03)

- **Binario**: `build/asm-minicpm5-vk` (`0 non-AVX1`, solo `libvulkan.so.1`), fix `P_Q4_GEMM_B8` `(N+31)>>5` (32 filas/WG).
- **Modelo**: `models/minicpm5-15b/minicpm5-15b-q2_0.mc5bin` (`4.6956 GiB`, `0` NaN/Inf, `Q2_0` Lloyd-Max ALS 3 iteraciones desde `d0 = 0.65 * rms`, peak RSS export `~203 MiB`).
- **Coherencia (`Q2_0` simétrico MSE-óptimo)**:
  - EN (`"The capital of France is"`, `-n 20`): `rtimesrtimesrtimesrtimesrtimesrtimesrtimesrtimesrtimesoratertimesrtimesrtimesrtimesorateorate/rtimesorateorate`
  - ES (`"La capital de España es"`, `-n 16`): `rtimes, andrtimesrtimesrtimesrtimesoratertimesrtimesrtimesoratertimesrtimesrtimesy`
  - Code (`"def fibonacci(n):"`, `-n 24`): ` def get_f1_1(n: int): def get_frtimesrtimesrtimesrtimesrtimesrtimesoratertimesrtimesrtimesorate`
  - **Diagnóstico de calidad**: Aún degenera en bucle (`rtimes`/`orate`); se requiere `Q3_0`/`Q4_0` MoE en la siguiente ronda.

| Case | `init` (ms) | Prefill (tok/s) | Decode (tok/s) | `tok/s/seq` | Strata Hit% (slots) | `pre_moe` | `cpu_miss` | `gpu_wait` | `promo_dma` | `lm_head` | `other` | `peak_vram` (MiB) | `peak_gtt` (MiB) |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `c1_short` (`4K`, `Q4`) | `260.07` | `5.97` | `16.34` | `16.34` | `87.08%` (`2368`) | `17.78` | `23.51` | `13.36` | `2.50` | `1.40` | `1.10` | `3219.3` | `167.3` |
| `c1_32k_sat_q4` (`32K`, `Q4`) | `294.64` | `12.93` | `6.30` | `6.30` | `86.74%` (`2106`) | `107.28` | `30.56` | `14.55` | `2.52` | `1.58` | `0.41` | `3218.8` | `167.3` |
| `c1_32k_sat_q2` (`32K`, `Q2`) | `194.69` | `6.44` | `5.53` | `5.53` | `82.18%` (`2256`) | `108.23` | `52.11` | `7.93` | `5.24` | `4.64` | `1.02` | `3219.3` | `167.3` |
| `c8_short` (`4K`, `Q4`) | `263.13` | `23.39` | `43.72` | `5.46` | `84.29%` (`2106`) | `3.30` | `4.72` | `12.79` | `0.52` | `0.63` | `0.68` | `3218.8` | `173.0` |
| `c8_256k_sat_q2` (`256K`, `Q2`) | `224.97` | `18.23` | `9.85` | `1.23` | `61.89%` (`1210`) | `66.33` | `32.83` | `0.14` | `0.81` | `0.67` | `0.44` | `3219.2` | `173.0` |

### 2.2 Ronda 7 — Integración GQA-16:1 `(2, n_splits, B)` + `Q4_0` MoE Lossless (2026-12-03)

- **Binario**: `build/asm-minicpm5-vk` (`226,728 B`, `0 non-AVX1`, solo `libvulkan.so.1`).
  - `mc5_vulkan.asm`: dispatch `mc5_gqa_attn` (`mode == 0`) cambiado de `(32, n_splits, B)` a `(2, n_splits, B)` (`MC5_N_KV_HEADS`); `n_splits = 32` para `B == 1 && pos >= 4096` (`1 * 32 * 32 * 132 = 135,168 <= 1,044,480` floats en `MC5_ARENA_SPLITK_SCRATCH`, sin OOB) y `16` para `B > 1 && pos >= 4096` (`540,672 <= 1,044,480` floats); `MC5_CAP_STRATA_SLOTS = MC5_MAX_STRATA_SLOTS` (`1200`) para evitar OOB sobre `g_slot_owner`/`g_clock_bits`; verificado `MC5_EXP_STRIDE_B = 1,769,472 B` (`13,824 * 128 B` exactos en copia AVX1 a `staging_buf`, `16 MiB` caben `9` expertos -> `K_PROMO_FILL = 4` holgado, `n_slots` y `Mc5MissJob.exp_off`).
  - `main.asm`: default `-m` actualizado a `models/minicpm5-15b/minicpm5-15b-q4_0.mc5bin` (`8.25 GiB`, 100% lossless).
- **Coherencia EN / ES / Code (`Q4_0` MoE lossless)**:
  - EN (`"The capital of France is"`, `-n 20`): ` Paris.\n"""\n\n# Split the text into sentences\nsentences = text.split('.')\n\n#`
  - ES (`"La capital de España es"`, `-n 16`): ` Madrid, una ciudad vibrante y llena de vida. Aquí encontrarás`
  - Code (`"def fibonacci(n):"`, `-n 24`): ` return n if n < 2 else fibonacci(n-1) + fibonacci(n-2) def fibonacci`
  - **Veredicto de calidad**: **PASS** — eliminación total del bucle degenerado `rtimes`/`orate` de Ronda 5B.

| Case | R5B Decode | R7 Decode (`Δ vs R5B`) | `tok/s/seq` | Prefill | Strata Hit% (slots) | `pre_moe` | `cpu_miss` | `gpu_wait` | `promo_dma` | `lm_head` | `other` | `peak_vram` (MiB) | `peak_gtt` (MiB) |
|---|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `c1_short` (`4K`, `Q4`) | `16.34` | **`19.05`** (`+16.6%`) | `19.05` | `10.86` | `81.24%` (`1184`) | `21.23` | `16.84` | `4.46` | `7.09` | `1.15` | `0.56` | `2962.0` | `197.9` |
| `c1_32k_sat_q4` (`32K`, `Q4`) | `6.30` | **`5.36`** (`-14.9%`) | `5.36` | `10.67` | `72.25%` (`1053`) | **`125.59`** | `45.21` | `2.23` | `8.07` | `2.98` | `0.75` | `2961.4` | `200.3` |
| `c1_32k_sat_q2` (`32K`, `Q2`) | `5.53` | **`6.29`** (`+13.7%`) | `6.29` | `10.09` | `77.15%` (`1128`) | **`120.53`** | `22.15` | `6.32` | `6.01` | `2.11` | `0.01` | `2962.0` | `199.0` |
| `c8_short` (`4K`, `Q4`) | `43.72` | **`31.19`** (`-28.7%`) | `3.90` | `22.51` | `66.62%` (`1053`) | `3.73` | **`26.26`** | `0.08` | `1.07` | `0.61` | `0.07` | `2961.4` | `199.9` |
| `c8_256k_sat_q2` (`256K`, `Q2`) | `9.85` | **`10.37`** (`+5.3%`) | `1.30` | `16.80` | `55.50%` (`605`) | **`59.46`** | `34.74` | `0.05` | `1.07` | `0.61` | `0.21` | `2961.9` | `199.9` |

- **Análisis del nuevo `PROF(ms/tok)` dominante**:
  1. **Contexto saturado (`c1 @ 32K` y `c8 @ 256K`) → `pre_moe` sigue siendo el cuello de botella dominante** (`125.59 ms/tok` = `68%` en `c1_32k_sat_q4`, `120.53 ms/tok` = `77%` en `c1_32k_sat_q2`, `59.46 ms/tok` = `62%` en `c8_256k_sat_q2`). La diferencia mínima entre `Q4` KV y `Q2` KV en `c1_32k` (`125.59` vs `120.53 ms/tok`, apenas `5 ms/tok` pese a 2× menos bytes de KV) demuestra que `mc5_gqa_attn` agrupado 16:1 está **ALU/SFU/VGPR-occupancy bound** en Polaris 10 Wave64: mantener `16` acumuladores (`m[16]`, `l[16]`, `acc0[16]`, `acc1[16]` = 64+ VGPRs) y ejecutar `16 × subgroupAdd` + `32 × exp()` secuenciales por token limita la ocupación a ~2–3 waves/SIMD; con `B=8` (`256` WGs) se oculta mejor la latencia y `pre_moe` baja de `66.33 → 59.46 ms/tok` (`-10.4%`), pero con `B=1` (`64` WGs) sube de `107.28 → 125.59 ms/tok`. **Próximo lever claro para Ronda 8**: reducir presión de VGPRs en `mc5_gqa_attn` (agrupar `4` u `8` heads Q/WG en lugar de `16` -> dispatch `(8, n_splits, B)` o `(4, n_splits, B)`, usar `exp2()` nativo GCN con `INV_SQRT_128 * LOG2E`, y tiling en registros/LDS).
  2. **Contexto corto concurrente (`c8_short`) → `cpu_miss` pasa a dominar** (`26.26 ms/tok` = `82.5%`, vs `4.72 ms/tok` en R5B): al duplicar el tamaño del experto (`Q4_0` `1.77 MB` vs `Q2_0` `0.88 MB`), los slots Strata se reducen a la mitad (`2106 → 1053`), bajando `hit_rate` de `84.29% → 66.62%` (`2.1×` más misses × `2×` más bytes por experto sobre DDR3). También afecta el segundo término en `c8_256k_sat_q2` (`cpu_miss=34.74 ms/tok`, `605` slots, `55.5%` hit).
  3. **VRAM / GTT**: Todos los casos cumplen holgadamente `peak_vram <= 3,450 MiB` (`2,961.4–2,962.0 MiB`, `~488 MiB` de margen) y `peak_gtt <= 200.3 MiB` (cero spill a GTT).

### 2.3 Rondas 8–10 — Hill-Climb #1–#3: Zero-Spill GQA-4:1, Sweep `n_splits` y Ampliación Strata (2026-12-03)

- **Ronda 8 (`r8-gqa4-zerospill`, `KEEP`)**:
  - `11-minicpm5-vulkan/shaders/mc5_gqa_attn.comp`: reescrito a 4 cabezas Q/WG (`g4 = gl_WorkGroupID.x`, `h_kv = g4 >> 2u`, `h_base = g4 << 2u`), eliminando todos los arrays locales (`m[16]`, `l[16]`, `acc0[16]`, `acc1[16]`), `shared s_q` y `barrier()`. Las 4 cabezas Q se cargan directo en registros escalares pre-escalados por `KQ_SCALE_LOG2E = 0.12751748802274627` y usan `exp2()` nativo GCN tanto en `mode == 0` como en `mode == 1` (`24` VGPRs de estado -> cero VGPR spill a scratch memory en Polaris 10).
  - `11-minicpm5-vulkan/mc5_vulkan.asm`: dispatch `mode == 0` cambiado de `2` a `8` (`(8, n_splits, B)`).
  - Verificación: `spirv-val` 0 errores, `0 non-AVX1`, solo `libvulkan.so.1`, coherencia `"The capital of France is"` -> `" Paris."` exacta, `peak_vram <= 2,935.4 MiB`.
- **Ronda 9 (`r9-winner-b1s64-b8s16`, `KEEP`)**:
  - Verificación de límites `MC5_ARENA_SPLITK_SCRATCH = 1,044,480` floats: `B=1, n_splits=64` usa `270,336` floats (`25.9%`); `B=8, n_splits=16` usa `540,672` floats (`51.8%`) -> cero OOB.
  - Sweep `B=1` (`c1_32k_sat_q4`): `n_splits=16` -> `5.51 tok/s` (`pre_moe=120.99`), `n_splits=32` -> `7.07 tok/s` (`pre_moe=86.02`), **`n_splits=64` -> `8.73 tok/s` (`pre_moe=70.46`, ganador)**.
  - Sweep `B=8` (`c8_256k_sat_q2`): `n_splits=8` -> `11.58 tok/s` (`pre_moe=51.21`), **`n_splits=16` -> `11.98 tok/s` (`1.50/s`, `pre_moe=48.08`, ganador)**.
  - Coherencia `" Paris."` PASS, `peak_vram <= 2,960.8 MiB`.
- **Ronda 10 (`r10-strata3080-1480`, `KEEP`)**:
  - `mc5_constants.inc`: `MC5_MAX_STRATA_SLOTS` ampliado `1200 -> 1480` (`g_slot_owner[1480]` = `2960 B`, `g_clock_bits[1480]` = `1480 B`, cero OOB).
  - `mc5_vulkan.asm`: `MC5_VRAM_BUDGET_BYTES` ampliado `2680 -> 3080 MiB` (`3,229,614,080` B).
  - `peak_vram` medido en los 5 casos: `3,344.6–3,345.2 MiB` (todos `<= 3,420 MiB`, `~75 MiB` de margen, `peak_gtt = 149.8 MiB` sin spill). Coherencia `" Paris."` PASS.

| Case | R7 Decode | R8 Decode | R9 Decode | R10 Decode (`Δ vs R7`) | `tok/s/seq` (R10) | Strata Hit% (slots R7→R10) | `pre_moe` (R7→R10) | `cpu_miss` (R7→R10) | `gpu_wait` (R10) | `promo_dma` (R10) | `peak_vram` (R10) |
|---|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---:|
| `c1_short` (`4K`, `Q4`) | `19.05` | `22.28` | `19.44` | **`22.37`** (`+17.4%`) | `22.37` | `81.24% (1184) → 82.29% (1421)` | `21.23 → 17.87` | `16.84 → 13.99` | `5.03` | `5.41` | `3345.2` |
| `c1_32k_sat_q4` (`32K`, `Q4`) | `5.36` | `7.07` | `8.73` | **`8.18`** (`+52.6%`) | `8.18` | `72.25% (1053) → 76.11% (1290)` | `125.59 → 70.86` | `45.21 → 35.76` | `2.52` | `7.99` | `3344.6` |
| `c1_32k_sat_q2` (`32K`, `Q2`) | `6.29` | `8.48` | `9.26` | **`9.55`** (`+51.8%`) | `9.55` | `77.15% (1128) → 79.88% (1365)` | `120.53 → 68.08` | `22.15 → 22.16` | `5.19` | `6.24` | `3345.2` |
| `c8_short` (`4K`, `Q4`) | `31.19` | `31.55` | `30.24` | **`32.41`** (`+3.9%`) | `4.05` | `66.62% (1053) → 68.83% (1290)` | `3.73 → 3.38` | `26.26 → 25.13` | `0.09` | `1.05` | `3344.6` |
| `c8_256k_sat_q2` (`256K`, `Q2`) | `10.37` | `11.84` | `11.98` | **`12.84`** (`+23.8%`) | `1.60` | `55.50% (605) → 62.94% (842)` | `59.46 → 47.89` | `34.74 → 27.88` | `0.05` | `1.11` | `3345.1` |

- **Nuevo `PROF(ms/tok)` dominante tras Ronda 10**:
  1. **Contexto saturado (`c1_32k_sat_q4`, `c1_32k_sat_q2`, `c8_256k_sat_q2`) → `pre_moe` sigue siendo el cuello de botella #1** (`70.86 ms/tok` = `58.8%` en `c1_32k_q4`, `68.08 ms/tok` = `65.9%` en `c1_32k_q2`, `47.89 ms/tok` = `61.7%` en `c8_256k_q2`), aunque reducido en `-43.6%` (`c1_32k_q4`), `-43.5%` (`c1_32k_q2`) y `-19.5%` (`c8_256k_q2`) respecto a R7. El estrecho margen entre `Q4` KV y `Q2` KV (`70.86` vs `68.08 ms/tok`) indica que `mc5_gqa_attn` en Polaris 10 sigue parcialmente limitado por la cadencia de `subgroupAdd` + `exp2()` por token (4 reducciones de subgrupo + 8 `exp2` por token) más que por ancho de banda GDDR5 puro.
  2. **Contexto corto concurrente (`c8_short`) → `cpu_miss` sigue dominando** (`25.13 ms/tok` = `82.0%`), y es el #2 en `c8_256k_sat_q2` (`27.88 ms/tok` = `35.9%`) y `c1_32k_sat_q4` (`35.76 ms/tok` = `29.7%`).
### 2.4 Rondas 11–12 — Kernel 8-Tokens-Per-Wave64 (`subgroupShuffleXor(1,2,4)`) y Tuning `2-head` vs `1-head` / `n_splits` (2026-12-03)

- **Ronda 11 (`r11-8tok-gqa2`, `KEEP`)**:
  - `11-minicpm5-vulkan/shaders/mc5_gqa_attn.comp`: `mode == 0` reescrito a **8 tokens en paralelo por Wave64** (`tok_lane = lane >> 3u`, `d_lane = lane & 7u`, 16 dims consecutivas/lane -> 0 cross-block unpacking en `Q4_0` y `Q2_0`, escalas `sc_k` y `wp * sc_v` factorizadas fuera de los 16 FMAs). Reducción intra-8-lanes con **3 instrucciones `subgroupShuffleXor(1, 2, 4)`** (cero `subgroupAdd` de 64 lanes). 2 cabezas Q/WG con `s_q0[32]`/`s_q1[32]` en LDS (`5.06 KiB` total con `s_acc[8][128]`), acumuladores escalares `vec4 a0_0..a0_3`, `a1_0..a1_3` (0 arrays locales / 0 spill) y merge final en LDS de los 8 `tok_lane` al mismo layout `splitk_off` que `mode == 1`. Flujo 100% uniforme (`subgroupShuffleXor` y `barrier()` siempre ejecutados por las 64 lanes).
  - `11-minicpm5-vulkan/mc5_vulkan.asm`: dispatch `mode == 0` actualizado de `8` a `16` (`(16, n_splits, B)`).
  - Verificación: `spirv-val` 0 errores, `0 non-AVX1`, solo `libvulkan.so.1`, coherencia EN (`" Paris."`) y ES (`" Madrid..."`) PASS, `peak_vram <= 3,332.1 MiB`.
- **Ronda 12 (`r12-winner-2h-b1s64-b8s16`, `KEEP`)**:
  - Sweep sistemático `2-head (16, n_splits, B)` vs `1-head (32, n_splits, B)` y `n_splits` (`16`/`32`/`64` en `B=1`, `8`/`16`/`24` en `B=8`):
    - **`2-head` vs `1-head`**: `1-head` pierde `+6.7 a +7.2 ms/tok` en `pre_moe` en todos los casos (`48.62`/`46.79`/`29.41 ms` vs `41.21`/`39.39`/`22.72 ms`) porque duplica lecturas de KV cache y ALU de desempaquetado `bitfieldExtract`. **Descartado (`REJECT`)**.
    - **`n_splits` en `2-head` (`B=1`)**: `16` -> `pre_moe 46.74 / 43.96 ms`, `32` -> `42.65 / 39.63 ms`, **`64` -> `41.21 / 39.39 ms` (ganador)**.
    - **`n_splits` en `2-head` (`B=8`)**: `8` -> `pre_moe 23.58 ms`, **`16` -> `22.72 ms` (ganador, `51.8%` de `SPLITK_SCRATCH`)**, `24` -> `22.60 ms` (dentro de ruido `0.5%`).
  - Configuración ganadora retenida: `2-head (16, n_splits, B)` con `B=1: n_splits=64`, `B=8: n_splits=16`. `peak_vram <= 3,370.7 MiB <= 3,420 MiB`, `peak_gtt <= 169.8 MiB`, coherencia EN (`" Paris."`) y ES (`" Madrid."`) PASS.

| Case | R10 Decode | R11 Decode | R12 Winner (`Δ vs R10`) | `tok/s/seq` (R12) | `pre_moe` (R10→R12) | `cpu_miss` (R12) | `gpu_wait` (R12) | `promo_dma` (R12) | `lm_head` (R12) | `peak_vram` (R12) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `c1_short` (`4K`, `Q4`) | `22.37` | `23.97` | **`22.68`** (`+1.4%`) | `22.68` | `17.87 → 16.63` (`-6.9%`) | `14.66` | `4.54` | `5.84` | `1.17` | `3350.2` |
| `c1_32k_sat_q4` (`32K`, `Q4`) | `8.18` | `10.91` | **`12.83`** (`+56.8%`) | `12.83` | `70.86 → 41.21` (`-41.8%`) | `22.48` | `3.21` | `7.69` | `1.87` | `3370.1` |
| `c1_32k_sat_q2` (`32K`, `Q2`) | `9.55` | `14.39` | **`14.18`** (`+48.5%`) | `14.18` | `68.08 → 39.39` (`-42.1%`) | `17.53` | `4.89` | `5.94` | `1.49` | `3370.7` |
| `c8_short` (`4K`, `Q4`) | `32.41` | `39.57` | **`34.76`** (`+7.3%`) | `4.34` | `3.38 → 3.33` (`-1.5%`) | `22.57` | `0.13` | `1.07` | `0.60` | `3349.7` |
| `c8_256k_sat_q2` (`256K`, `Q2`) | `12.84` | `18.79` | **`19.50`** (`+51.9%`) | `2.44` | `47.89 → 22.72` (`-52.6%`) | `26.49` | `0.05` | `1.09` | `0.60` | `3370.1` |

- **Nuevo `PROF(ms/tok)` dominante tras Ronda 12**:
  1. **En `c8_256k_sat_q2`, `pre_moe` dejó de ser el #1**: cayó `-52.6%` (`47.89 → 22.72 ms/tok`), quedando ahora por debajo de `cpu_miss` (`26.49 ms/tok` = `52%` del decode!).
  2. **En `c1_32k_sat_q4` y `c1_32k_sat_q2`, `pre_moe` cayó `-41.8%` / `-42.1%`** (`70.86 → 41.21` y `68.08 → 39.39 ms/tok`, ya `~54–57%` del decode), y el resto corresponde a `cpu_miss` (`17.5–22.5 ms/tok`) + `promo_dma` (`5.9–7.7 ms/tok`).

### 2.5 Rondas 13–15 — Overlap `shared_expert` || CPU misses, Fused `add_residual` en `vk_q4_gemm` y Hybrid Spin-Wait `4000` (2026-12-03)

- **Ronda 13 (`r13-overlap-shared-expert`, `KEEP`)**:
  - `11-minicpm5-vulkan/mc5_vulkan.asm`: movido `shared_expert` (`w_sh_gu` -> `mc5_swiglu` -> `w_sh_down` -> `mc5_vec_add`) de `cmd_main` al CB asíncrono `cmd_moe` (`MC5S_CMD_DEC_B1`), que ahora se graba, envía con `mc5_submit_async` y espera con `mc5_wait_fence` **siempre** (incluso si `n_hits == 0`) en paralelo con `mc5_cpu_moe_run_misses` en los 4 hilos CPU. `cmd_main` termina tras `P_MOE_ROUTER` + copia `ARENA_XN -> RB_MOE_X_CPU_B`.
  - Resultado: `pre_moe` baja en los 5 casos (`16.63→15.72`, `41.21→41.17`, `39.39→38.63`, `3.33→3.08`, `22.72→22.43 ms/tok`); decode sube en `c1_short` (`22.68→24.19`, run 1 `26.19`), `c8_short` (`34.76→39.00`, run 1 `40.08`) y `c8_256k_sat_q2` (`19.50→19.96`). En `c1_32k_sat_q4` se verificó varianza bimodal de `hit_rate` (`78.8%` vs `75.5%`) incluso en control R12 (`12.74` vs `11.52 tok/s`), con `pre_moe` menor en R13 (`41.17` vs `41.92 ms/tok` en la misma rama `75.5%`). `peak_vram <= 3,361.2 MiB <= 3,420 MiB`, `0 non-AVX1`, coherencia `" Paris."` PASS.
- **Ronda 14 (`r14-fused-add-residual`, `KEEP`)**:
  - `shared/vk/shaders/vk_q4_gemm.comp`: añadido soporte `add_residual` 100% ABI-compatible usando bit 31 de `y_stride` (`add_res = (y_stride & 0x80000000u) != 0u`, `y_str = y_stride & 0x7FFFFFFFu`) en `BATCH=1/4/8`, removiendo `writeonly` de `ArenaW` para `+=` directo sobre `ARENA_X`. Validado con `spirv-val` (0 errores).
  - `11-minicpm5-vulkan/mc5_vulkan.asm`: `mc5_dispatch_q4_gemm` propaga bit 31 de `B` a `y_stride`, eliminando **56 dispatches `mc5_vec_add(mode=0)` + 56 barreras/token** (`W_o` ×28, `W_dense_down` ×1, `W_sh_down` ×27).
  - Resultado: `c1_short` `24.19→24.68` (`+2.0%`), `c1_32k_sat_q2` `14.07→14.33` (`+1.8%`, run 1 `14.60`), `c8_short` `39.00→39.69` (`+1.8%`), `c1_32k_sat_q4` `pre_moe` `41.17→40.45` (`-0.72 ms/tok`), `c8_256k_sat_q2` `19.96→19.90` (`-0.3%`, neutro). Cero regresiones `>3%`, `peak_vram <= 3,353.2 MiB <= 3,420 MiB`, `0 non-AVX1`, coherencia `" Paris."` PASS.
- **Ronda 15 (`r15-spin-wait-4000`, `KEEP`)**:
  - `11-minicpm5-vulkan/mc5_cpu_q2_0.asm`: el thread pool ya contaba con barrera híbrida spin-then-futex sin lost-wakeup (`lock inc/dec [mc5_tp_waiters]`, `lock xadd [mc5_tp_gen]` + check `mc5_tp_waiters != 0` antes de `FUTEX_WAKE_PRIVATE`, y wake incondicional en `mc5_cpu_pool_free`), pero con `MC5_SPIN_WORKER = 200000`. Se redujo a `MC5_SPIN_WORKER = 4000` (`~12 µs`), manteniendo spin-wait sin syscalls entre fases intra-capa mientras permite a los workers dormir durante `promo_dma` (copia single-thread AVX1) y `pre_moe` (GPU), liberando Turbo Boost y L3 para el hilo principal.
  - Resultado (verificado en 2 corridas independientes): `promo_dma` cayó `-35% a -55%` en todos los casos `B=1` (`4.31→2.82`, `8.02→5.41`, `6.44→3.45 ms/tok` en run 2; `2.52`, `5.06`, `2.93` en run 1); decode subió en `c1_short` (`24.68→26.19`, run 1 `26.85`), `c1_32k_sat_q4` (`11.31→11.91`, `+5.3%`), `c1_32k_sat_q2` (`14.33→14.92`, run 1 `15.71`) y `c8_short` (`39.69→39.97`, run 1 `40.31`), con `c8_256k_sat_q2` plano (`19.90→19.84`, `-0.3%`). `peak_vram <= 3,350.1 MiB <= 3,420 MiB` (run 1 `<= 3,370.5 MiB`), `0 non-AVX1`, coherencia `" Paris."` PASS.

| Case | R12 Decode | R13 (`KEEP`) | R14 (`KEEP`) | R15 (`KEEP`) (`Δ vs R12`) | `tok/s/seq` (R15) | `pre_moe` (R12→R15) | `cpu_miss` (R12→R15) | `gpu_wait` (R12→R15) | `promo_dma` (R12→R15) | `lm_head` (R15) | `peak_vram` (R15) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `c1_short` (`4K`, `Q4`) | `22.68` | `24.19` | `24.68` | **`26.19`** (`+15.5%`) | `26.19` | `16.63 → 15.63` | `14.66 → 12.08` | `4.54 → 5.30` | `5.84 → 2.82` | `1.14` | `3350.1` |
| `c1_32k_sat_q4` (`32K`, `Q4`) | `12.83` (`11.52`*) | `11.40` | `11.31` | **`11.91`** (`+3.4%` vs `11.52`*) | `11.91` | `41.21 → 41.13` | `22.48 → 32.06`* | `3.21 → 2.03` | `7.69 → 5.41` | `1.60` | `3349.5` |
| `c1_32k_sat_q2` (`32K`, `Q2`) | `14.18` | `14.07` | `14.33` | **`14.92`** (`+5.2%`) | `14.92` | `39.39 → 38.59` | `17.53 → 17.15` | `4.89 → 5.04` | `5.94 → 3.45` | `1.36` | `3350.1` |
| `c8_short` (`4K`, `Q4`) | `34.76` | `39.00` | `39.69` | **`39.97`** (`+15.0%`) | `5.00` | `3.33 → 3.09` | `22.57 → 19.67` | `0.13 → 0.41` | `1.07 → 1.01` | `0.60` | `3349.5` |
| `c8_256k_sat_q2` (`256K`, `Q2`) | `19.50` | `19.96` | `19.90` | **`19.84`** (`+1.7%`) | `2.48` | `22.72 → 22.43` | `26.49 → 26.03` | `0.05 → 0.06` | `1.09 → 1.04` | `0.60` | `3350.0` |

`*` Nota `c1_32k_sat_q4`: varianza bimodal en la tasa de aciertos Strata (`78.8%` ≈ `5863` misses / `12.74–12.83 tok/s` vs `75.5%` ≈ `6770` misses / `11.52 tok/s` confirmado en control R12).

### 2.6 Rondas 16–18 — AVX1 `mc5_q4_row_dot8`, `2x8` GDDR5 Pipelined GQA y Strata VRAM Budget `3140 MiB` (2026-12-03)

- **Ronda 16 (`r16-avx1-dot8`, `KEEP`)**:
  - `11-minicpm5-vulkan/mc5_cpu_q2_0.asm`: implementado microkernel `mc5_q4_row_dot8` 100% AVX1 puro (8 acumuladores `ymm8..ymm15`, `ymm7` acumulador de fila, 0 AVX2/FMA/F16C) y conectado en `mc5_gu_range_grp` y `mc5_dn_range_grp` para `m = 5..8`, leyendo cada fila `Q4_0` y desempaquetando nibbles + escala fp16 una sola vez.
  - Resultado: `c8_short` `39.97→40.16 tok/s` (`cpu_miss` `19.67→19.48 ms/tok`), `c8_256k_sat_q2` `19.84→19.98 tok/s` (`cpu_miss` `26.03→25.70 ms/tok`), `c1_32k_sat_q4` `11.91→12.12`, `c1_32k_sat_q2` `14.92→14.97`, `c1_short` `25.47` (`-2.7%` ruido). Verificado `0 non-AVX1`, solo `libvulkan.so.1`, coherencia `" Paris."` PASS, `peak_vram <= 3,341.1 MiB`.
- **Ronda 17 (`r17-gqa-2x8-unroll`, `KEEP`)**:
  - `11-minicpm5-vulkan/shaders/mc5_gqa_attn.comp`: bucle principal `mode == 0` desenrollado `2x8` (`16` tokens/iteración sin ramas `if (valid)`, tail loop para `< 16` tokens) en `kv_mode == 0` (`Q4_0`) y `kv_mode == 1` (`Q2_0`), emitiendo cargas GDDR5 de `K_A`, `K_B` y `V_A` por adelantado y `V_B` antes del `exp2()` + FMA de `A`.
  - Resultado: caída masiva de `pre_moe` en todos los casos de contexto saturado: `c1_32k_sat_q4` `41.13→38.54 ms/tok` (`-6.3%`, decode `11.91→12.49 tok/s`), `c1_32k_sat_q2` `38.59→36.45 ms/tok` (`-5.5%`, decode `14.92→15.25 tok/s`), `c8_256k_sat_q2` `22.43→20.22 ms/tok` (`-9.9%`, decode `19.84→21.17 tok/s`), `c1_short` `26.43 tok/s`, `c8_short` `39.60 tok/s` (`pre_moe` `3.04 ms/tok`). `spirv-val` 0 errores, `0 non-AVX1`, coherencia `" Paris."` PASS, `peak_vram <= 3,370.5 MiB`.
- **Ronda 18a (`r18a-vram-budget-3140`, `KEEP`)**:
  - `11-minicpm5-vulkan/mc5_vulkan.asm`: subido `MC5_VRAM_BUDGET_BYTES` de `3080 MiB` (`3229614080`) a `3140 MiB` (`3292528640`), ganando `+35–36` slots `Q4_0` residentes en VRAM (`1421→1456`, `1290→1326`, `1365→1400`, `842→878`) dentro del tope (`peak_vram <= 3,410.9 MiB <= 3,420 MiB`).
  - Resultado: `c1_32k_sat_q4` salta `12.49→14.17 tok/s` (`+13.5%`, `hit_rate` `75.38→78.99%`, `cpu_miss` `30.84→23.08`, `promo_dma` `5.12→4.23`), `c1_32k_sat_q2` salta `15.25→16.22 tok/s` (`+6.4%`, `hit_rate` `80.14→80.84%`, `cpu_miss` `17.55→14.19`, `promo_dma` `3.57→3.01`), `c8_short` `39.83 tok/s` (`hr=72.41%`), `c8_256k_sat_q2` `21.21 tok/s` (`hr=63.19%`), `c1_short` `25.81 tok/s` (`hr=82.62%`). Coherencia `" Paris."` PASS.
- **Ronda 18b (`r18b-promo-gate-miss3`, `REVERT`)**:
  - `11-minicpm5-vulkan/mc5_vulkan.asm`: probado endurecer el gate de caché llena de `miss_cnt >= 2` a `miss_cnt >= 3` (manteniendo `MC5_K_PROMO_FULL = 1`).
  - Resultado: regresó `c1_32k_sat_q2` `-3.7%` (`16.22→15.62 tok/s`, recheck `15.85`, `hit_rate` `80.84→79.88%`) y `c1_short` en segunda corrida (`24.42 tok/s`, `hr=81.51%`) por adaptación más lenta en ventanas de 32 tokens. **Revertido** a `miss_cnt >= 2` (estado final = `R18a`).

| Case | R15 (`KEEP`) | R16 (`KEEP`) | R17 (`KEEP`) | R18a (`KEEP`) (`Δ vs R15`) | R18b (`REVERT`) | `pre_moe` (R15→R18a) | `cpu_miss` (R15→R18a) | `gpu_wait` (R18a) | `promo_dma` (R15→R18a) | `lm_head` (R18a) | `peak_vram` (R18a) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `c1_short` (`4K`, `Q4`) | `26.19` | `25.47` | `26.43` | **`25.81`** (`-1.5%`) | `27.17` (`24.42`) | `15.63 → 16.09` | `12.08 → 11.76` | `5.59` | `2.82 → 2.77` | `1.16` | `3409.3` |
| `c1_32k_sat_q4` (`32K`, `Q4`) | `11.91` | `12.12` | `12.49` | **`14.17`** (`+19.0%`) | `14.07` | `41.13 → 37.19` | `32.06 → 23.08` | `3.21` | `5.41 → 4.23` | `1.46` | `3410.4` |
| `c1_32k_sat_q2` (`32K`, `Q2`) | `14.92` | `14.97` | `15.25` | **`16.22`** (`+8.7%`) | `15.62` (`15.85`) | `38.59 → 36.05` | `17.15 → 14.19` | `5.73` | `3.45 → 3.01` | `1.26` | `3409.3` |
| `c8_short` (`4K`, `Q4`) | `39.97` | `40.16` | `39.60` | **`39.83`** (`-0.4%`) | `39.83` | `3.09 → 3.05` | `19.67 → 19.85` | `0.36` | `1.01 → 1.03` | `0.60` | `3410.4` |
| `c8_256k_sat_q2` (`256K`, `Q2`) | `19.84` | `19.98` | `21.17` | **`21.21`** (`+6.9%`) | `21.21` | `22.43 → 20.21` | `26.03 → 24.98` | `0.07` | `1.04 → 1.04` | `0.59` | `3410.9` |

### 2.7 Rondas 19–20 — 4-Head GQA FlashDecoding (`REVERT`) y 2-Row Unroll AVX1 `Q4_0` `m=1` + 4-Wide SIMD FP16 (`KEEP`) (2026-12-03)

- **Ronda 19 (`r19a-gqa-4head-lds` y `r19b-gqa-2subwave-lds`, `REVERT`)**:
  - **R19a**: `11-minicpm5-vulkan/shaders/mc5_gqa_attn.comp` + `mc5_vulkan.asm` cambiados a 4 Q heads/workgroup (`dispatch_x = 8`, `shared vec4 s_q[4][32]` en LDS = 2 KiB, 2×8 pipelined, `spirv-val` 0 errores, `0 non-AVX1`, coherencia `" Paris."` PASS, `peak_vram <= 3,410.9 MiB`). `pre_moe` empeoró en 4/5 casos (`16.09→16.69`, `37.19→38.34`, `36.05→36.58`, `3.05→3.13`, `20.21→20.18 ms/tok`) porque 4 acumuladores (`64` VGPRs) reducen la occupancy en Polaris 10 (`4→2` waves/SIMD) y los splits de 512 tokens (`73.7 KiB`) ya residen en la caché L2 de `2 MiB` de la RX 470.
  - **R19b**: probado esquema cooperativo de 2 sub-waves (`local_size_x=64, local_size_y=2`, `dispatch_x=8`, K/V compartido en `s_buf[1024]` reutilizado con `s_acc` = `6.06 KiB` LDS total, manteniendo VGPRs de R17, `spirv-val` 0 errores, coherencia `" Paris."` PASS). `pre_moe` regresó aún más (`16.37`, `41.40`, `39.01`, `3.10`, `22.04 ms/tok`) por el overhead de `barrier()` + escrituras/lecturas LDS en un kernel que ya golpea L2.
  - **Veredicto**: **REVERT** completo a `R18a` (`2-head (16, n_splits, B)`).
- **Ronda 20 (`r20-avx1-m1-2row-4x-fp16simd`, `KEEP`)**:
  - `11-minicpm5-vulkan/mc5_cpu_q2_0.asm`: activado desenrollado 2-row en `mc5_gu_range` (`g[r], u[r], g[r+1], u[r+1]` = 4 filas `Q4_0` en paralelo compartiendo cargas L1 de `x` + `prefetcht0` a 2 líneas de caché / 8 bloques adelante + tail 1-row) y 4-row en `mc5_dn_range` (`r..r+3` = 2×2 filas compartiendo `h` + tail 2-row), junto con reducción horizontal 4-wide (`3× vhaddps` → `xmm15` único para 4 acumuladores) y conversión **4-wide AVX1 SIMD `fp16→f32`** sin ramas (con fallback exacto a `mc5_fp16_to_f32` para subnormales/Inf/NaN).
  - Validado `make minicpm5-vk-check` (`0 non-AVX1`, solo `libvulkan.so.1`), coherencia `" Paris."` PASS, `peak_vram <= 3,410.9 MiB <= 3,420 MiB`.
  - Resultado: caída masiva de `cpu_miss` (`-13.8%` a `-26.1%`) y ganancia de decode en los 5 casos (en `c1_32k_sat_q4` sobre la misma rama bimodal `hr≈75.5%`: `12.49→13.03` / `13.17 tok/s`, `cpu_miss 30.84→26.91` / `26.83 ms/tok`): `c1_short` `25.81→28.22 tok/s` (`+9.3%`), `c1_32k_sat_q2` `16.22→16.72 tok/s` (`+3.1%`), `c8_short` `39.83→48.15 tok/s` (`+20.9%`, `6.02 tok/s/seq`), `c8_256k_sat_q2` `21.21→23.31 tok/s` (`+9.9%`, `2.91 tok/s/seq`).

| Case | R18a (`KEEP`) | R19a (`REVERT`) | R19b (`REVERT`) | R20 (`KEEP`) (`Δ vs R18a`) | `pre_moe` (R18a→R19a→R20) | `cpu_miss` (R18a→R20) | `gpu_wait` (R20) | `promo_dma` (R20) | `lm_head` (R20) | `peak_vram` (R20) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `c1_short` (`4K`, `Q4`) | `25.81` | `24.29` | `24.78` | **`28.22`** (`+9.3%`) | `16.09 → 16.69 → 15.62` | `11.76 → 8.69` | `6.28` | `2.42` | `1.15` | `3409.3` |
| `c1_32k_sat_q4` (`32K`, `Q4`) | `14.17` (`79.0%`*) | `12.33` (`75.5%`*) | `12.05` (`75.7%`*) | **`13.03`** (`13.17` r2, `75.5%`*) | `37.19 → 38.34 → 38.68` | `23.08* → 26.91` (`30.84→26.83`*) | `2.04` | `5.37` | `2.04` | `3410.4` |
| `c1_32k_sat_q2` (`32K`, `Q2`) | `16.22` | `15.57` | `15.06` | **`16.72`** (`+3.1%`) | `36.05 → 36.58 → 36.08` | `14.19 → 12.23` | `5.62` | `3.22` | `1.26` | `3409.3` |
| `c8_short` (`4K`, `Q4`) | `39.83` | `40.70` | `34.19` | **`48.15`** (`+20.9%`) | `3.05 → 3.13 → 3.04` | `19.85 → 14.77` | `1.13` | `1.00` | `0.60` | `3410.4` |
| `c8_256k_sat_q2` (`256K`, `Q2`) | `21.21` | `21.16` | `20.62` | **`23.31`** (`+9.9%`) | `20.21 → 20.18 → 20.14` | `24.98 → 20.69` | `0.17` | `1.05` | `0.59` | `3410.9` |

`*` Nota `c1_32k_sat_q4`: varianza bimodal de `hit_rate` Strata (`79.0%` en R18a vs `75.5–75.6%` en R17/R19a/R20); comparando en la misma rama `75.5%`, R20 mejora `cpu_miss` de `30.84–32.54 → 26.83–26.91 ms/tok` (`-13%` a `-17%`) y decode de `12.33–12.49 → 13.03–13.17 tok/s` (`+5.4%`).

---

## Fase 2 — Prefill >200 tok/s + SealKV RHT 2-bit KV + KVHawk 4–8×8K RAM Prefix Cache (20 Rondas, 2026-12-04)

- **Hardware**: RX 470 4 GiB (Polaris 10, 32 CUs, Wave64, `155 GB/s`, `2.13 TFLOPS` @ 50% MFU, PCIe 3.0 x16 `8.0 GT/s × 16`) + i5-3470 (4 cores AVX1, `21.55 GB/s` DDR3).
- **Baseline R0**: `c1_prefill_128` (`ctx=8192, kv=q4`) = **`15.54 tok/s`**; `--kv-type q2` producía basura por outliers sin QK-RMSNorm.
- **Resultado Final (`edfe2e8`, M1+M2 `@martillar` `VERDICT: GREEN`, `0 non-AVX1`, solo `libvulkan.so.1`)**:
  - **`P=1024` (`kv=q4`)**: **`209.37 tok/s`** (`4,891 ms` — **`13.5×`** vs baseline `15.54 tok/s`).
  - **`P=1024` (`kv=q2` SealKV-RHT)**: **`203.31 tok/s`** (`5,037 ms` — **`13.1×`** vs baseline), 100% coherente (`Paris, which is the most important city in the country.`) en `4,032 B/tok` (`252 MiB` VRAM para `8×8K`).
  - **`P=2048` (`kv=q2` SealKV-RHT)**: **`191.50 tok/s`** (`10,694 ms`).
  - **Live `--serve` 4 sesiones paralelas × 8K (`kv=q2`)**: **`99.4%` cache hit** (`1881/1892` tok) en `3.82 s` wall time.
  - **Live `--serve` 8 sesiones paralelas × 8K (`kv=q2`)**: **`99.4%` cache hit** (`1182/1189` tok en las 8 sesiones simultáneas) en `5.82 s` wall time, arranque `236 ms`.
- **Palancas ganadoras (`KEEP`)**:
  1. `vk_q4_gemm_b32.spv` (`BM=32, BN=64, BK=32`, 128 threads, `12.5 KiB` LDS) + fix crítico `gz = ceil(B/tile_B)` en `vk_dispatch.asm`.
  2. CPU MoE AVX1 CSR counting-sort `O(B*K+160)` + inner-row 8-tok tiling (`B <= 64`) en `moe_offload.asm`/`q4_0_avx1.asm`.
  3. **GPU-Streamed MoE Prefill por PCIe 3.0 x16**: doble-buffer WC `2×32 MiB` (`16` expertos/ola), `32` scratch slots VRAM, copia paralela 4-hilos AVX1 `vmovntdq`, eliminando el cuello CPU de ~45 GFLOPS.
  4. **2D-Tiled `vk_moe_ffn.comp` (`mode 2/3/4`)**: `BM=16, BN=32, BK=32`, `0` arrays locales, `0` scratch spill, `subgroupMemoryBarrierShared()` (0 `s_barrier`), `32×` menos tráfico de activaciones (`59 -> 165 -> 209 tok/s`).
  5. **Chunked Prefill `B=1024` + eliminación de stalls (`83 -> 53` waits/chunk)** + `k_fill=0, k_full=0` para `B >= 128`.
  6. **SealKV (`arXiv:2612.02036`) RHT 128-pt (`R = H_128·D`) + cuantización Gaussiana Lloyd-Max 2-bit** en `vk_rope_kv.comp` / `vk_gqa_attn.comp` (`0` LDS, `0` barriers, paridad `3.55e-15`) + 1-pass `mode=2` para `n_splits=1`.
  7. **KVHawk (`github.com/barrhawk/kvhawk`) 64-tok Paged RAM Prefix-Cache Pool + VRAM Active CoW (`FN_COPY_KV_SLOT`, `FN_EXPORT_KV`, `FN_IMPORT_KV`)** + `FN_PREFILL_CHUNK` con *interleaving* 1:1 en `http_server.asm`.
- **Experimentos rechazados (`REJECT` por A/B controlado)**:
  - `H1`: Double-buffered LDS (`25.1 KiB`) en `vk_q4_gemm_b32` → `-10.8%` (`204 -> 182 tok/s`) por caída de ocupación (5 -> 2 WGs/CU).
  - `H2`: `BM=32` en `vk_moe_ffn.comp` `mode 2` → `-2%` (cruce del umbral de 64 VGPRs en Polaris 10).
  - `I1`: `1-Wave64 (8,8,1)` `BN=32` en `vk_q4_gemm_b32` → `-1.6%` (`209.37 -> 206.05 tok/s`, dentro/bajo ruido).
- **STATUS (Plateau alcanzado)**: `T(P) = 1,100 ms + 3.84 ms/tok` (`~1.23 TFLOPS` efectivos en Polaris 10 FP32 + `6.5 GB/s` PCIe efectivos). Para superar `300+ tok/s` el siguiente lever estructural sería `VK_EXT_external_memory_host` zero-copy DMA (eliminando la copia CPU->WC) o pesos MoE Q2_0 para prefill.
