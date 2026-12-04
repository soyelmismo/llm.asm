#!/usr/bin/env python3
"""
export_minicpm5.py — Offline GGUF -> .mc5bin v1 exporter for models/minicpm5-15b/

Converts MiniCPM5-15B-A2.5B-Q4_0.gguf into a flat, alignment-clean binary
for the 100% NASM x86-64 ASM + Vulkan 1.3 SPIR-V runtime:
  - Header: 256 B ("<16I4f12Q" = 176 B + 80 B zero pad; magic "MC5B" = 0x4235434D)
  - LayerDesc[28]: 64 B/layer ("<16I", 1792 B at 0x100..0x800, padded to 0x1000)
  - Tokenizer (0x1000): 64 B "<8Q" header + tok_offs + tok_bytes + byte_to_tok[256]
                        + Fibonacci HT (2^19 = 524,288 slots)
  - weights_buf (4096B aligned): contiguous GPU-resident DEVICE_LOCAL weights
      * output_norm.weight (F32, 2048), output.weight (Q4_0, 130560 x 2048)
      * Per-layer (28 layers): attn_norm (F32), fused Q+K+V+Gate (8704 x 2048 Q4_0),
        attn_output (2048 x 4096 Q4_0), ffn_norm (F32)
      * Layer 0 (dense): fused gate+up (16384 x 2048 Q4_0), down (2048 x 8192 Q4_0)
      * Layers 1..27 (MoE): router (160 x 2048 F32), router_b (160 F32),
        shared gate+up (1024 x 2048 Q4_0), shared down (2048 x 512 Q4_0)
  - token_embd (4096B aligned): BF16 [130560, 2048] = 534,773,760 B (CPU RAM mmap)
  - moe_experts (4096B aligned): 27 * 160 = 4,320 experts in Q4_0 row-wise split
      * block=32, 18 B = 4.5 bpw, [K/2 bytes nibbles (q+8)][K/32 fp16 scales], 0 LUTs
      * 100% lossless repack from GGUF Q4_0 (dequant+Q4_0 fallback for non-Q4_0 tensors)
      * gate_up [1024, 2048] (0..511 gate, 512..1023 up) = 1,179,648 B (1152 B/row, 288 u32/row)
      * down [2048, 512] = 589,824 B (288 B/row, 72 u32/row)
      * stride = 1,769,472 B/expert (442,368 u32; total 7,644,119,040 B)
"""

import argparse
import gc
import math
import struct
import time
import numpy as np

import sys
from pathlib import Path
_SCRIPTS_DIR = str(Path(__file__).resolve().parents[2] / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from export_common import (
    GGUFReader,
    GgmlDequantizer,
    atomic_output,
    build_tokenizer_blob,
    pad64,
    pad_to,
    quantize_q4_0_rows,
    write_f32,
    write_q4,
    write_q4_concat,
)

MC5_MAGIC = 0x4235434D  # "MC5B"
MC5_VERSION = 1
HEADER_SIZE = 256
LAYER_DESC_SIZE = 64    # 16 * uint32 (28 * 64 = 1792 B -> ends at 0x800)

HT_BITS = 19

N_LAYERS = 28
N_MOE_LAYERS = 27
DIM = 2048
DENSE_FFN = 8192
MOE_FFN = 512
HEADS = 32
KV_HEADS = 2
HD = 128
EXPS = 160
TOPK = 16
VOCAB_SIZE = 130560
BOS_ID = 0
EOS_ID = 1
EOS_ID2 = 130073  # <|im_end|>

ROPE_THETA = 5000000.0
RMS_EPS = 1e-6
ROUTED_SCALE = 3.66
KQ_SCALE = 1.0 / math.sqrt(float(HD))  # 0.08838834764831845

EXPERT_GATE_UP_BYTES = (2 * MOE_FFN) * (DIM // 32) * 18    # 1024 * 1152 = 1,179,648 B
EXPERT_DOWN_BYTES    = DIM * (MOE_FFN // 32) * 18          # 2048 * 288  = 589,824 B
EXPERT_STRIDE_BYTES  = EXPERT_GATE_UP_BYTES + EXPERT_DOWN_BYTES  # 1,769,472 B
TOKEN_EMBD_BYTES     = VOCAB_SIZE * DIM * 2                # 534,773,760 B


def repack_ggml_q4_0_rows(raw: bytes, M: int, K: int) -> bytes:
    """100% lossless repack from GGML_TYPE_Q4_0 (ttype=2) to row-wise [K/2 nibbles][K/32 fp16 scales]."""
    assert K % 32 == 0, f"K={K} not divisible by 32"
    nb = K // 32
    expected = M * nb * 18
    assert len(raw) == expected, f"Expected {expected} B for Q4_0 ({M}x{K}), got {len(raw)} B"
    blk = np.frombuffer(raw, dtype=np.uint8).reshape(M, nb, 18)
    d_u8 = blk[:, :, :2]  # (M, nb, 2) fp16 scales
    d_f16 = np.ascontiguousarray(d_u8).view("<f2")
    if not np.all(np.isfinite(d_f16)):
        raise ValueError("Non-finite Q4_0 fp16 scale in GGUF!")
    qs = blk[:, :, 2:]  # (M, nb, 16)
    nib = np.concatenate([qs & 0x0F, qs >> 4], axis=2).reshape(M, K)
    packed_q = nib[:, 0::2] | (nib[:, 1::2] << 4)
    scales_u8 = d_u8.reshape(M, nb * 2)
    return np.concatenate([packed_q, scales_u8], axis=1).tobytes()


def export_expert_q4_0(gguf: GGUFReader, name: str, exp_id: int) -> bytes:
    """Export a single MoE expert matrix to row-wise Q4_0 (100% lossless if GGUF tensor is Q4_0)."""
    dims, ttype, _ = gguf.tensors[name]
    assert len(dims) == 3
    K, M, _ = dims
    if ttype == 2:  # GGML_TYPE_Q4_0
        eb = (M * K // 32) * 18
        raw = gguf.read_raw(name, exp_id * eb, eb)
        return repack_ggml_q4_0_rows(raw, M, K)
    w = gguf.read_expert_f32(name, exp_id)
    return quantize_q4_0_rows(w)


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    """Round-to-nearest-even F32 -> BF16 with NaN/Inf verification."""
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite F32 input for BF16 conversion!")
    u32 = np.ascontiguousarray(arr, dtype="<f4").view("<u4").copy()
    u32 += np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    bf16 = (u32 >> np.uint32(16)).astype("<u2")
    if np.any((bf16 & 0x7F80) == 0x7F80):
        raise ValueError("Non-finite BF16 produced during conversion!")
    return bf16.tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--gguf",
        default="/home/rot/llm-asm/models/minicpm5-15b/MiniCPM5-15B-A2.5B-Q4_0.gguf",
    )
    ap.add_argument(
        "--out",
        default="/home/rot/llm-asm/models/minicpm5-15b/minicpm5-15b-q4_0.mc5bin",
    )
    ap.add_argument(
        "--libggml",
        default="/home/rot/llama.cpp/build/bin/libggml-base.so",
    )
    args = ap.parse_args()

    t0 = time.monotonic()
    print(f"[export_minicpm5] loading libggml: {args.libggml}", flush=True)
    deq = GgmlDequantizer(args.libggml)
    print(f"[export_minicpm5] reading GGUF metadata: {args.gguf}", flush=True)
    gguf = GGUFReader(args.gguf, deq)
    m = gguf.meta

    assert int(m["minicpm5_moe.block_count"]) == N_LAYERS
    assert int(m["minicpm5_moe.embedding_length"]) == DIM
    assert int(m["minicpm5_moe.feed_forward_length"]) == DENSE_FFN
    assert int(m["minicpm5_moe.expert_feed_forward_length"]) == MOE_FFN
    assert int(m["minicpm5_moe.attention.head_count"]) == HEADS
    assert int(m["minicpm5_moe.attention.head_count_kv"]) == KV_HEADS
    assert int(m["minicpm5_moe.attention.key_length"]) == HD
    assert int(m["minicpm5_moe.expert_count"]) == EXPS
    assert int(m["minicpm5_moe.expert_used_count"]) == TOPK
    assert int(m["minicpm5_moe.vocab_size"]) == VOCAB_SIZE

    tokens = m["tokenizer.ggml.tokens"]
    token_types = m.get("tokenizer.ggml.token_type", [1] * len(tokens))
    merges = m.get("tokenizer.ggml.merges", [])
    assert len(tokens) == VOCAB_SIZE, f"tokens={len(tokens)} != {VOCAB_SIZE}"

    print(
        f"[export_minicpm5] layers={N_LAYERS} (1 dense + {N_MOE_LAYERS} MoE) dim={DIM} "
        f"dense_ffn={DENSE_FFN} moe_ffn={MOE_FFN} heads={HEADS}/{KV_HEADS}x{HD} "
        f"exps={EXPS}(top-{TOPK}) vocab={VOCAB_SIZE}",
        flush=True,
    )

    layer_descs = []

    try:
        with atomic_output(args.out) as out:
            # Reserve Header (256 B) + LayerDesc[28] (1792 B = 0x700) -> ends at 0x800
            off_layer_table = HEADER_SIZE
            out.write(b"\x00" * (HEADER_SIZE + N_LAYERS * LAYER_DESC_SIZE))
            assert out.tell() == 0x800, f"Expected 0x800, got 0x{out.tell():x}"

            # --- 1. Tokenizer section (aligned to 0x1000) ---
            off_tokenizer = pad_to(out, 4096)
            assert off_tokenizer == 0x1000
            tok_blob, tok_stats = build_tokenizer_blob(
                tokens=tokens,
                merges=merges,
                token_types=token_types,
                vocab_size=VOCAB_SIZE,
                mode="gpt2",
                layout="gguf_v1",
                ht_bits=HT_BITS,
                header_vocab_field=VOCAB_SIZE,
                require_all_256_bytes=True,
                return_stats=True,
            )
            out.write(tok_blob)
            del tok_blob
            end_tok = out.tell()
            print(
                f"[export_minicpm5] tokenizer written at 0x{off_tokenizer:x} ({tok_stats['n_merges_ok']}/{len(merges)} merges, "
                f"HT=2^{HT_BITS}, {(end_tok - off_tokenizer) / 1024**2:.2f} MiB) [{time.monotonic()-t0:.1f}s]",
                flush=True,
            )

            # --- 2. Contiguous GPU-resident weights_buf (4096B aligned) ---
            off_weights_gpu = pad_to(out, 4096)

            w_output_norm_w = write_f32(out, gguf.read_f32("output_norm.weight"), gpu_base=off_weights_gpu)
            w_output_w      = write_q4(out, gguf, "output.weight", gpu_base=off_weights_gpu, chunk_rows=4096)
            print(
                f"[export_minicpm5] global weights written: w_output_norm_w={w_output_norm_w}, "
                f"w_output_w={w_output_w} [{time.monotonic()-t0:.1f}s]",
                flush=True,
            )

            for l in range(N_LAYERS):
                p = f"blk.{l}"
                is_moe = 1 if l >= 1 else 0

                w_attn_norm = write_f32(out, gguf.read_f32(f"{p}.attn_norm.weight"), gpu_base=off_weights_gpu)
                # Fused Q[4096] + K[256] + V[256] + Gate[4096] = 8704 x 2048 in Q4_0
                w_qkvg = write_q4_concat(
                    out,
                    gguf,
                    [
                        f"{p}.attn_q.weight",
                        f"{p}.attn_k.weight",
                        f"{p}.attn_v.weight",
                        f"{p}.attn_gate.weight",
                    ],
                    gpu_base=off_weights_gpu,
                )
                w_o        = write_q4(out, gguf, f"{p}.attn_output.weight", gpu_base=off_weights_gpu)
                w_ffn_norm = write_f32(out, gguf.read_f32(f"{p}.ffn_norm.weight"), gpu_base=off_weights_gpu)

                if is_moe == 0:
                    w_dense_gu   = write_q4_concat(
                        out, gguf, [f"{p}.ffn_gate.weight", f"{p}.ffn_up.weight"], gpu_base=off_weights_gpu
                    )
                    w_dense_down = write_q4(out, gguf, f"{p}.ffn_down.weight", gpu_base=off_weights_gpu)
                    w_router     = 0
                    w_router_b   = 0
                    w_sh_gu      = 0
                    w_sh_down    = 0
                else:
                    w_dense_gu   = 0
                    w_dense_down = 0
                    w_router     = write_f32(out, gguf.read_f32(f"{p}.ffn_gate_inp.weight"), gpu_base=off_weights_gpu)
                    w_router_b   = write_f32(out, gguf.read_f32(f"{p}.exp_probs_b.bias"), gpu_base=off_weights_gpu)
                    w_sh_gu      = write_q4_concat(
                        out, gguf, [f"{p}.ffn_gate_shexp.weight", f"{p}.ffn_up_shexp.weight"], gpu_base=off_weights_gpu
                    )
                    w_sh_down    = write_q4(out, gguf, f"{p}.ffn_down_shexp.weight", gpu_base=off_weights_gpu)

                desc = (
                    is_moe,
                    w_attn_norm,
                    w_qkvg,
                    w_o,
                    w_ffn_norm,
                    w_dense_gu,
                    w_dense_down,
                    w_router,
                    w_router_b,
                    w_sh_gu,
                    w_sh_down,
                    0, 0, 0, 0, 0,  # 5 reserved u32 -> 16 u32 = 64 B
                )
                layer_descs.append(desc)

            end_weights_gpu = pad64(out)
            weights_gpu_bytes = end_weights_gpu - off_weights_gpu
            print(
                f"[export_minicpm5] weights_buf done: off=0x{off_weights_gpu:x} size={weights_gpu_bytes:,d} B "
                f"({weights_gpu_bytes / 1024**2:.2f} MiB) [{time.monotonic()-t0:.1f}s]",
                flush=True,
            )

            # --- 3. Contiguous token_embd (BF16, 130560 x 2048 x 2 = 534,773,760 B, 4096B aligned) ---
            off_token_embd = pad_to(out, 4096)
            emb_dims, emb_type, _ = gguf.tensors["token_embd.weight"]
            assert emb_dims == (DIM, VOCAB_SIZE), f"Unexpected token_embd dims: {emb_dims}"
            chunk = 8192
            for r0 in range(0, VOCAB_SIZE, chunk):
                r1 = min(r0 + chunk, VOCAB_SIZE)
                if emb_type == 30:  # Already BF16
                    raw = gguf.read_raw("token_embd.weight", r0 * DIM * 2, (r1 - r0) * DIM * 2)
                    u16 = np.frombuffer(raw, dtype="<u2")
                    if np.any((u16 & 0x7F80) == 0x7F80):
                        raise ValueError(f"Non-finite BF16 in token_embd.weight rows {r0}:{r1}!")
                    out.write(raw)
                else:
                    w = gguf.read_f32_rows("token_embd.weight", r0, r1)
                    out.write(f32_to_bf16_bytes(w))
            token_embd_bytes = out.tell() - off_token_embd
            assert token_embd_bytes == TOKEN_EMBD_BYTES, f"{token_embd_bytes} != {TOKEN_EMBD_BYTES}"
            print(
                f"[export_minicpm5] token_embd (BF16) done: off=0x{off_token_embd:x} "
                f"size={token_embd_bytes:,d} B ({token_embd_bytes / 1024**2:.2f} MiB) [{time.monotonic()-t0:.1f}s]",
                flush=True,
            )

            # --- 4. Contiguous moe_experts (27 * 160 = 4,320 experts in Q4_0, 4096B aligned) ---
            off_moe_experts = pad_to(out, 4096)
            n_q4_lossless = 0
            n_q4_requant = 0
            for l in range(1, N_LAYERS):
                tl = time.monotonic()
                g_name = f"blk.{l}.ffn_gate_exps.weight"
                u_name = f"blk.{l}.ffn_up_exps.weight"
                d_name = f"blk.{l}.ffn_down_exps.weight"
                g_ttype = gguf.tensors[g_name][1]
                u_ttype = gguf.tensors[u_name][1]
                d_ttype = gguf.tensors[d_name][1]
                for e in range(EXPS):
                    g_q4 = export_expert_q4_0(gguf, g_name, e)
                    u_q4 = export_expert_q4_0(gguf, u_name, e)
                    assert len(g_q4) + len(u_q4) == EXPERT_GATE_UP_BYTES
                    out.write(g_q4)
                    out.write(u_q4)

                    dn_q4 = export_expert_q4_0(gguf, d_name, e)
                    assert len(dn_q4) == EXPERT_DOWN_BYTES
                    out.write(dn_q4)
                    del g_q4, u_q4, dn_q4
                for tt in (g_ttype, u_ttype, d_ttype):
                    if tt == 2:
                        n_q4_lossless += EXPS
                    else:
                        n_q4_requant += EXPS
                gc.collect()
                print(
                    f"[export_minicpm5] moe blk.{l:02d}/27 (160 exps Q4_0, types={g_ttype}/{u_ttype}/{d_ttype}) "
                    f"done in {time.monotonic()-tl:.1f}s [elapsed {time.monotonic()-t0:.1f}s]",
                    flush=True,
                )

            total_file_bytes = out.tell()
            expected_moe_bytes = N_MOE_LAYERS * EXPS * EXPERT_STRIDE_BYTES
            assert (total_file_bytes - off_moe_experts) == expected_moe_bytes

            # --- 5. Write Header (256 B, "<16I4f12Q" = 176 B + 80 B pad) and LayerDesc[28] (1792 B) ---
            out.seek(0)
            hdr = struct.pack(
                "<16I4f12Q",
                MC5_MAGIC,
                MC5_VERSION,
                N_LAYERS,
                DIM,
                DENSE_FFN,
                MOE_FFN,
                HEADS,
                KV_HEADS,
                HD,
                EXPS,
                TOPK,
                VOCAB_SIZE,
                BOS_ID,
                EOS_ID,
                EOS_ID2,
                0,  # flags
                ROPE_THETA,
                RMS_EPS,
                ROUTED_SCALE,
                KQ_SCALE,
                off_layer_table,
                off_tokenizer,
                off_weights_gpu,
                weights_gpu_bytes,
                off_token_embd,
                token_embd_bytes,
                off_moe_experts,
                EXPERT_STRIDE_BYTES,
                total_file_bytes,
                w_output_norm_w,
                w_output_w,
                0,  # reserved
            )
            assert len(hdr) == 176, f"Expected 176 B header, got {len(hdr)}"
            out.write(hdr + b"\x00" * (HEADER_SIZE - len(hdr)))

            out.seek(off_layer_table)
            for desc in layer_descs:
                out.write(struct.pack("<16I", *desc))
    finally:
        gguf.close()

    dt = time.monotonic() - t0
    print(
        f"[export_minicpm5] SUCCESS: {args.out}\n"
        f"  total_file_bytes  = {total_file_bytes:,d} B ({total_file_bytes / 1024**3:.4f} GiB)\n"
        f"  off_layer_table   = 0x{off_layer_table:x}\n"
        f"  off_tokenizer     = 0x{off_tokenizer:x}\n"
        f"  off_weights_gpu   = 0x{off_weights_gpu:x} ({weights_gpu_bytes:,d} B = {weights_gpu_bytes / 1024**2:.2f} MiB)\n"
        f"  off_token_embd    = 0x{off_token_embd:x} ({token_embd_bytes:,d} B = {token_embd_bytes / 1024**2:.2f} MiB)\n"
        f"  off_moe_experts   = 0x{off_moe_experts:x} ({expected_moe_bytes:,d} B = {expected_moe_bytes / 1024**3:.4f} GiB)\n"
        f"  w_output_norm_w   = {w_output_norm_w} (0x{w_output_norm_w:x})\n"
        f"  w_output_w        = {w_output_w} (0x{w_output_w:x})\n"
        f"  NaN/Inf           = 0 (all finite verified)\n"
        f"  elapsed           = {dt:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
