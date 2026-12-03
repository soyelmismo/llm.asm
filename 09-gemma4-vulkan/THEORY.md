# Gemma 4 E4B on RX 470 (Polaris 10, 4 GB GDDR5) — Theoretical Ceilings

## Hardware (Measured / Verified on `pc`)
- GPU: AMD Radeon RX 470 (Polaris 10, GCN 4, 32 CUs, 2048 SPs, Wave64)
- Clocks under load: SCLK = 1040 MHz, MCLK = 1400 MHz (256-bit GDDR5 @ 5600 MT/s -> 179.2 GB/s spec, ~155 GB/s practical)
- Peak FP32 Compute: 32 * 64 * 2 * 1.04 GHz = 4.26 TFLOPS peak (~2.13 TFLOPS at 50% MFU, ~3.0 TFLOPS at 70% MFU)
- VRAM: 4096 MiB total (~3.65 GiB available with desktop), 64 KB LDS/CU, 16 KB L1/CU, 2 MB L2
- Power cap: 75W stock (DO NOT MODIFY)

## Model Component Sizes (`gemma4-e4b-q4_0.g4bin`, Q4_0 = 0.5625 B/weight)
| Component | Weight GB | % of Total | Params |
|---|---:|---:|---:|
| FFN (42x gate+up+down) | 1.858 GB | 71.1% | 3.303B |
| Tied LM head (262144x2560) | 0.377 GB | 14.5% | 0.671B |
| QKV (20 SWAu + 15 SWAs + 4 FULLu + 3 FULLs) | 0.186 GB | 7.1% | 0.331B |
| O proj (35 SWA + 7 FULL) | 0.145 GB | 5.5% | 0.258B |
| PLE (model_proj + 42x inp_gate + 42x proj) | 0.046 GB | 1.8% | 0.082B |
| **Total 42 layers (prefill)** | **2.235 GB** | **85.5%** | **3.973B** |
| **Total w/ LM head (decode)** | **2.612 GB** | **100.0%** | **4.644B** |
| Host-RAM PLE table (`per_layer_token_embd`) | 1.477 GB (CPU RAM) | — | 43 KB/tok DMA |

## Ceilings vs Current Baseline (Commit `376c508`, `--ctx 32768`)
| Metric | Current (`376c508`) | Practical Ceiling (155 GB/s, 2.13 TFLOPS) | % of Ceiling | Primary Bottleneck |
|---|---:|---:|---:|---|
| **c1 Decode** | `41.74 tok/s` (`23.9 ms`) | `59.3 tok/s` (`16.9 ms`) | **70.4%** | Bandwidth + barrier overhead + LM head |
| **c4 Decode** | `90.88–96.43 tok/s` (`41.6–44.0 ms`) | `229.3 tok/s` (`17.4 ms`) | **42.0%** | Q4_0 GEMM unpack VALU & 2x redundant W loads |
| **c8 Decode** | `96.10–97.83 tok/s` (`81.8–83.2 ms`) | `229.3 tok/s` (`34.9 ms`) | **42.6%** | Q4_0 GEMM 2-row/wave, unpack VALU, 16 barriers in LM head |
| **c4 Prefill** | `110.43 tok/s` | `268 tok/s` (42L compute) | **41.2%** | Same Q4_0 GEMM kernel |
| **c8 Prefill** | `114.11 tok/s` | `268 tok/s` (42L compute) | **42.6%** | Same Q4_0 GEMM kernel |
| **c8 Deep 4K KV** | `85.08 tok/s` | ~`195 tok/s` | **43.6%** | GEMM + non-Split-K attention at long ctx |
