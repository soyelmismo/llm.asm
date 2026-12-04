# Gemma 4 E4B Vulkan (RX 470 / Polaris 10) — Optimization Plan & Ledger Summary

Target: `--ctx 32768`, concurrency `c1`, `c4`, `c8` on AMD Radeon RX 470 4 GiB (Polaris 10, 75W stock TDP, SCLK 1040 MHz / MCLK 1400 MHz, ~155 GB/s practical, ~2.13 TFLOPS @ 50% MFU).
Practical ceilings (`THEORY.md`): **c1 decode = 59.3 tok/s**, **c4/c8 decode = 229.3 tok/s**, **prefill = 268.0 tok/s**.

## Completed Waves (All Verified & Audited 3/3 `VERDICT: GREEN`)

1. **Harness & Gate (`scripts/bench_gemma4.py`, `THEORY.md`, `parity_ref.json`, `ledger.jsonl`)**
   - GPU `flock`, sysfs VRAM/GTT/SCLK/MCLK/temp telemetry, `GTT_SPILL` detector (>512 MiB), greedy SHA-256 parity gate (3 prompts).
2. **Wave 1 + 2A/2B/2C — `g4_q4_gemm.comp` Polaris 10 ISA Rewrite**
   - `local_size=(32,8,1)` (32 lanes/row, 8 weights/lane = 1 full `uint32`, 0% redundant weight loads).
   - `lo/hi` byte-aligned nibble unpack (`v_cvt_f32_ubyte0..3`), pre-dequant `fma(w, sc, -8*sc)`, 0 `s_zp`, 5-step `subgroupShuffleXor` `reduce32`, 0 `memoryBarrierShared()`.
   - B4: 32 rows/WG (4 KB LDS, 2×2 row-pair register reuse). B8: 16 rows/WG (8 KB LDS, 1 LDS read/batch shared across 2 rows). Safe `batch` 1..8.
3. **Wave 1 + 3 — `g4_lmhead_argmax.comp` & `g4_argmax.comp`**
   - 1-barrier epilogue (`s_mv[BATCH][8]` / `s_mi[BATCH][8]`), B8 upgraded to 1-pass 16 rows/WG (16384 WGs, 64 VGPRs, 0 spills), B4 32 rows/WG (8192 WGs), B1 16 rows/WG with `if (kk < K)` OOB guard.
   - `g4_argmax.comp`: `uvec2` vectorized loads + `subgroupMax`/`subgroupMin` + 1 barrier.
4. **Wave 1 + 3 — `g4_gqa_attn.comp` & `g4_qk_norm_rope_kv.comp`**
   - Replaced `unpackSnorm4x8` with `unpack_i8x4` (0 `v_med3_f32`), wave-uniform `if (score > m)` + `exp2` (`LOG2E / 127.0` pre-scaled in Q), direct FP16 `mx` (127× dynamic range before subnormals), 2× unroll (`step += 8u` + tail, 36 VGPRs, 7 sg/SIMD).
   - OOB guards `min(pos+1, cap_pos)` and `if (is_swa == 0u && pos >= cap_pos) return;`, parallel `subgroupShuffleXor` `blk_max`, skip `cos/sin` when `freq == 0.0`.
5. **Wave 3 — Runtime ASM (`g4_vulkan.asm`, `g4_constants.inc`, `main.asm`, `g4_rmsnorm.comp`, `g4_ple_combine.comp`)**
   - Async Compute Queue Family 1 (ACE) + `VK_KHR_global_priority` (`HIGH` with automatic fallback).
   - 2 static reusable command buffers (`G4S_CMD_PREFILL`, `G4S_CMD_DECODE`, `flags=0`).
   - Fused `g4_rmsnorm` modes 3 & 4 (-84 dispatches & -84 barriers/step), `srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT (0x40)`.
   - GPU-side Q4_0 PLE dequant in `g4_ple_combine.comp` (`B * 6048 B` DMA = 7.1× less transfer, 0 CPU dequant).
   - Full reverse-order cleanup in `g4_vk_free`, `heapSize >= alloc_size` check in `g4_find_mem_type`, `main.asm` unsigned underflow & `pos < cap_full` fixes.
6. **Wave 4B — `main.asm` c1 Prefill B=8 Chunking**
   - Causally-exact `B=8` prefill chunking for `c1` (`pos + 8 <= 512`), lifting `c1` prefill from `48.99` to `115.17–115.57 tok/s` (+135%).

## Rejected Hypotheses (Logged in `ledger.jsonl`, Do Not Retry)
- `memoryBarrierShared()` between rows inside `g4_q4_gemm` K-loop (`c4: 95.8 -> 78.9`, `c8: 96.6 -> 83.1`).
- `local_size=(16,16,1)` 16-lanes/row (`c4: 107.8 -> 82.8`, `c8: 123.5 -> 84.5` — 4-way cache line split per Wave64).
- Double LDS reads (`s_xe`/`s_xo`) in B8 (`c8: 122.2 -> 89.6`).

## Next Frontier (Future Waves if Needed)
- 2-stage Split-K FlashDecoding with 4-Q-head GQA sharing per WG in `g4_gqa_attn.comp` for ultra-deep `c1@32K` / `c4@8K`.
- Pre-repacking Q4_0 weights on upload (FP16/planar 4-bit layout) to cut VALU unpack further in `g4_q4_gemm.comp` (currently ~1.8–2.1 VALU/FMA under 75W TDP ceiling).
