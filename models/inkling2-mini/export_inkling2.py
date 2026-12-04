#!/usr/bin/env python3
"""
export_inkling2.py — Offline GGUF -> .ik2bin v1 exporter for models/inkling2-mini/

Converts Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf into a flat, alignment-clean binary
for the 100% NASM x86-64 ASM + Vulkan 1.3 SPIR-V runtime:
  - Header: 256 B (magic "IK2B" = 0x42324B49, version 1)
  - LayerDesc[24]: 160 B/layer (ends at exact offset 4096)
  - Tokenizer: 64 B header + tok_offs + tok_bytes + byte_to_tok[256] + Fibonacci HT (1M slots)
  - weights_buf (4096B aligned): contiguous GPU-resident DEVICE_LOCAL weights
      * Q4_0 row-wise ([K/2 nibbles][K/32 fp16 scales]) for attn Q/K/V/G/O, attn_rel,
        loop_*_ctrl_{down,forget,gain} (optional FP32 via --loop-ctrl-f32), output.weight
      * FP32 for norms, res_queries, convs, clips, rel_bias, small projs, routers
  - token_embd (4096B aligned): raw BF16 [201024, 2304] (CPU RAM mmap, 0 VRAM)
  - moe_experts (4096B aligned): 24 * 128 = 3,072 experts in Q2_0 row-wise split
      * block=64, 18 B = 2.25 bpw, symmetric q in {0,1,2,3}, w = d * (q - 1.5)
      * gate_up [2304, 2304] = 1,492,992 B + down [2304, 1152] = 746,496 B = 2,239,488 B/expert
"""

import argparse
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
    quantize_q2_0_rows,
    write_f32,
    write_q4,
    write_q4_concat,
)

IK2_MAGIC = 0x42324B49  # "IK2B"
IK2_VERSION = 1
HEADER_SIZE = 256
LAYER_DESC_SIZE = 160   # 40 * uint32 (256 + 24*160 = 4096 exact!)

HT_BITS = 20

EXPERT_GATE_UP_BYTES = 2304 * (2304 // 64) * 18   # 1,492,992 B
EXPERT_DOWN_BYTES    = 2304 * (1152 // 64) * 18   #   746,496 B
EXPERT_STRIDE_BYTES  = EXPERT_GATE_UP_BYTES + EXPERT_DOWN_BYTES  # 2,239,488 B

FLAG_LOOP_CTRL_Q4 = 1 << 0
FLAG_EMBD_BF16    = 1 << 1
FLAG_KV_Q4_DEF    = 1 << 2

LFLAG_IS_FULL        = 1 << 0
LFLAG_IS_CORE        = 1 << 1
LFLAG_HAS_ATTN_RES_Q = 1 << 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--gguf",
        default="/home/rot/llm-asm/models/inkling2-mini/Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf",
    )
    ap.add_argument(
        "--out",
        default="/home/rot/llm-asm/models/inkling2-mini/inkling2-mini-q2_0.ik2bin",
    )
    ap.add_argument(
        "--libggml",
        default="/home/rot/llama.cpp/build/bin/libggml-base.so",
    )
    ap.add_argument("--loop-ctrl-f32", action="store_true", help="Keep loop controllers in FP32 instead of Q4_0")
    args = ap.parse_args()

    t0 = time.monotonic()
    print(f"[export_inkling2] loading libggml: {args.libggml}", flush=True)
    deq = GgmlDequantizer(args.libggml)
    print(f"[export_inkling2] reading GGUF metadata: {args.gguf}", flush=True)
    gguf = GGUFReader(args.gguf, deq)
    m = gguf.meta

    n_phys_layers = int(m["inkling2_loop.block_count"])
    loop_start = int(m["inkling2_loop.loop.start"])
    loop_end = int(m["inkling2_loop.loop.end"])
    loop_count = int(m["inkling2_loop.loop.count"])
    n_eff_layers = loop_start + (loop_end - loop_start) * loop_count + (n_phys_layers - loop_end)
    dim = int(m["inkling2_loop.embedding_length"])
    ffn_dim = int(m["inkling2_loop.expert_feed_forward_length"])
    n_heads = int(m["inkling2_loop.attention.head_count"][0])
    n_kv_heads = int(m["inkling2_loop.attention.head_count_kv"][0])
    head_dim = int(m["inkling2_loop.attention.key_length"])
    n_experts = int(m["inkling2_loop.expert_count"])
    n_experts_used = int(m["inkling2_loop.expert_used_count"])
    sliding_window = int(m["inkling2_loop.attention.sliding_window"])
    shortconv_l = int(m["inkling2_loop.shortconv.l_cache"])
    vocab_size = int(m["inkling2_loop.vocab_size"])
    vocab_unpadded = int(m["inkling2_loop.vocab_size_unpadded"])
    eos_id = int(m["tokenizer.ggml.eos_token_id"])
    swa_pat = m["inkling2_loop.attention.sliding_window_pattern"]

    rms_eps = float(m["inkling2_loop.attention.layer_norm_rms_epsilon"])
    exp_w_scale = float(m["inkling2_loop.expert_weights_scale"])
    situ_beta = float(m["inkling2_loop.activation.situ_beta"])
    situ_lin_beta = float(m["inkling2_loop.activation.situ_linear_beta"])
    softcap = float(m["inkling2_loop.final_logit_softcapping"])
    qk_clip = float(m["inkling2_loop.attention.qk_clip"])
    rel_clip = float(m["inkling2_loop.attention.relative_clip"])
    log_scale_alpha = float(m["inkling2_loop.attention.log_scale_alpha"])

    use_loop_q4 = not args.loop_ctrl_f32
    flags = (FLAG_LOOP_CTRL_Q4 if use_loop_q4 else 0) | FLAG_EMBD_BF16 | FLAG_KV_Q4_DEF

    tokens = m["tokenizer.ggml.tokens"]
    merges = m.get("tokenizer.ggml.merges", [])
    assert len(tokens) == vocab_unpadded, f"tokens={len(tokens)} != vocab_unpadded={vocab_unpadded}"

    print(
        f"[export_inkling2] phys={n_phys_layers} eff={n_eff_layers} loop=[{loop_start},{loop_end})x{loop_count} "
        f"dim={dim} ffn={ffn_dim} heads={n_heads}/{n_kv_heads}x{head_dim} exps={n_experts}(top-{n_experts_used}) "
        f"vocab={vocab_unpadded}/{vocab_size} flags=0x{flags:x}",
        flush=True,
    )

    layer_descs = []

    try:
        with atomic_output(args.out) as out:
            # Reserve Header (256 B) + LayerDesc[24] (3840 B) = 4096 B
            off_layer_table = HEADER_SIZE
            out.write(b"\x00" * (HEADER_SIZE + n_phys_layers * LAYER_DESC_SIZE))
            assert out.tell() == 4096

            # --- 1. Tokenizer section (GPT-2 byte-level BPE) ---
            off_tok = pad64(out)
            tok_blob, tok_stats = build_tokenizer_blob(
                tokens=tokens,
                merges=merges,
                vocab_size=vocab_unpadded,
                mode="gpt2",
                layout="gguf_v1",
                ht_bits=HT_BITS,
                header_vocab_field=vocab_unpadded,
                return_stats=True,
            )
            out.write(tok_blob)
            del tok_blob
            end_tok = out.tell()
            print(
                f"[export_inkling2] tokenizer written at 0x{off_tok:x} ({tok_stats['n_merges_ok']}/{len(merges)} merges, "
                f"{(end_tok - off_tok) / 1024**2:.2f} MiB) [{time.monotonic()-t0:.1f}s]",
                flush=True,
            )

            # --- 2. Contiguous GPU-resident weights_buf (4096B aligned) ---
            off_weights_gpu = pad_to(out, 4096)

            w_tok_embd_norm = write_f32(out, gguf.read_f32("token_embd_norm.weight"), gpu_base=off_weights_gpu)
            w_output_norm   = write_f32(out, gguf.read_f32("output_norm.weight"), gpu_base=off_weights_gpu)
            w_output_res_q  = write_f32(out, gguf.read_f32("output_res_query.weight"), gpu_base=off_weights_gpu)
            w_output        = write_q4(out, gguf, "output.weight", gpu_base=off_weights_gpu, chunk_rows=4096)

            print(f"[export_inkling2] global dense weights + output.weight written [{time.monotonic()-t0:.1f}s]", flush=True)

            for l in range(n_phys_layers):
                p = f"blk.{l}"
                is_full = not bool(swa_pat[l])
                is_core = loop_start <= l < loop_end
                has_attn_res_q = f"{p}.attn_res_query.weight" in gguf.tensors
                lflags = (
                    (LFLAG_IS_FULL if is_full else 0)
                    | (LFLAG_IS_CORE if is_core else 0)
                    | (LFLAG_HAS_ATTN_RES_Q if has_attn_res_q else 0)
                )

                w_attn_q    = write_q4(out, gguf, f"{p}.attn_q.weight", gpu_base=off_weights_gpu)
                w_attn_k    = write_q4(out, gguf, f"{p}.attn_k.weight", gpu_base=off_weights_gpu)
                w_attn_v    = write_q4(out, gguf, f"{p}.attn_v.weight", gpu_base=off_weights_gpu)
                w_attn_gate = write_q4(out, gguf, f"{p}.attn_gate.weight", gpu_base=off_weights_gpu)
                w_attn_out  = write_q4(out, gguf, f"{p}.attn_output.weight", gpu_base=off_weights_gpu)

                w_attn_rel  = write_q4(out, gguf, f"{p}.attn_rel.weight", gpu_base=off_weights_gpu)
                w_rel_bias  = write_f32(out, gguf.read_f32(f"{p}.attn_rel_bias.weight"), gpu_base=off_weights_gpu)
                w_rel_clip  = write_f32(out, gguf.read_f32(f"{p}.attn_rel_clip.weight"), gpu_base=off_weights_gpu)
                w_q_clip    = write_f32(out, gguf.read_f32(f"{p}.attn_q_clip.weight"), gpu_base=off_weights_gpu)
                w_sink_proj = write_f32(out, gguf.read_f32(f"{p}.attn_sink_proj.weight"), gpu_base=off_weights_gpu)

                w_k_conv        = write_f32(out, gguf.read_f32(f"{p}.attn_k_conv.weight"), gpu_base=off_weights_gpu)
                w_v_conv        = write_f32(out, gguf.read_f32(f"{p}.attn_v_conv.weight"), gpu_base=off_weights_gpu)
                w_attn_post_c   = write_f32(out, gguf.read_f32(f"{p}.attn_post_conv.weight"), gpu_base=off_weights_gpu)
                w_ffn_post_c    = write_f32(out, gguf.read_f32(f"{p}.ffn_post_conv.weight"), gpu_base=off_weights_gpu)

                if is_full:
                    w_attn_norm   = 0
                    w_q_inp_norm  = write_f32(out, gguf.read_f32(f"{p}.attn_q_inp_norm.weight"), gpu_base=off_weights_gpu)
                    w_k_inp_norm  = write_f32(out, gguf.read_f32(f"{p}.attn_k_inp_norm.weight"), gpu_base=off_weights_gpu)
                    w_v_inp_norm  = write_f32(out, gguf.read_f32(f"{p}.attn_v_inp_norm.weight"), gpu_base=off_weights_gpu)
                    w_k_conv_proj = write_f32(out, gguf.read_f32(f"{p}.attn_k_conv_proj.weight"), gpu_base=off_weights_gpu)
                    w_v_conv_proj = write_f32(out, gguf.read_f32(f"{p}.attn_v_conv_proj.weight"), gpu_base=off_weights_gpu)
                else:
                    w_attn_norm   = write_f32(out, gguf.read_f32(f"{p}.attn_norm.weight"), gpu_base=off_weights_gpu)
                    w_q_inp_norm  = 0
                    w_k_inp_norm  = 0
                    w_v_inp_norm  = 0
                    w_k_conv_proj = 0
                    w_v_conv_proj = 0

                w_attn_res_q = (
                    write_f32(out, gguf.read_f32(f"{p}.attn_res_query.weight"), gpu_base=off_weights_gpu)
                    if has_attn_res_q
                    else 0
                )
                w_ffn_norm   = write_f32(out, gguf.read_f32(f"{p}.ffn_norm.weight"), gpu_base=off_weights_gpu)
                w_ffn_res_q  = write_f32(out, gguf.read_f32(f"{p}.ffn_res_query.weight"), gpu_base=off_weights_gpu)
                w_router_w   = write_f32(out, gguf.read_f32(f"{p}.ffn_gate_inp.weight"), gpu_base=off_weights_gpu)
                w_router_b   = write_f32(out, gguf.read_f32(f"{p}.exp_probs_b.bias"), gpu_base=off_weights_gpu)

                if is_core:
                    w_loop_msg_q = write_f32(out, gguf.read_f32(f"{p}.loop_msg_query.weight"), gpu_base=off_weights_gpu)
                    if use_loop_q4:
                        w_q_down   = write_q4(out, gguf, f"{p}.loop_q_ctrl_down.weight", gpu_base=off_weights_gpu)
                        w_q_fg     = write_q4_concat(out, gguf, [f"{p}.loop_q_ctrl_forget.weight", f"{p}.loop_q_ctrl_gain.weight"], gpu_base=off_weights_gpu)
                        w_k_down   = write_q4(out, gguf, f"{p}.loop_k_ctrl_down.weight", gpu_base=off_weights_gpu)
                        w_k_fg     = write_q4_concat(out, gguf, [f"{p}.loop_k_ctrl_forget.weight", f"{p}.loop_k_ctrl_gain.weight"], gpu_base=off_weights_gpu)
                        w_v_down   = write_q4(out, gguf, f"{p}.loop_v_ctrl_down.weight", gpu_base=off_weights_gpu)
                        w_v_fg     = write_q4_concat(out, gguf, [f"{p}.loop_v_ctrl_forget.weight", f"{p}.loop_v_ctrl_gain.weight"], gpu_base=off_weights_gpu)
                        w_ffn_down = write_q4(out, gguf, f"{p}.loop_ffn_ctrl_down.weight", gpu_base=off_weights_gpu)
                        w_ffn_fg   = write_q4_concat(out, gguf, [f"{p}.loop_ffn_ctrl_forget.weight", f"{p}.loop_ffn_ctrl_gain.weight"], gpu_base=off_weights_gpu)
                    else:
                        w_q_down   = write_f32(out, gguf.read_f32(f"{p}.loop_q_ctrl_down.weight"), gpu_base=off_weights_gpu)
                        w_q_fg     = write_f32(out, np.concatenate([gguf.read_f32(f"{p}.loop_q_ctrl_forget.weight"), gguf.read_f32(f"{p}.loop_q_ctrl_gain.weight")], axis=0), gpu_base=off_weights_gpu)
                        w_k_down   = write_f32(out, gguf.read_f32(f"{p}.loop_k_ctrl_down.weight"), gpu_base=off_weights_gpu)
                        w_k_fg     = write_f32(out, np.concatenate([gguf.read_f32(f"{p}.loop_k_ctrl_forget.weight"), gguf.read_f32(f"{p}.loop_k_ctrl_gain.weight")], axis=0), gpu_base=off_weights_gpu)
                        w_v_down   = write_f32(out, gguf.read_f32(f"{p}.loop_v_ctrl_down.weight"), gpu_base=off_weights_gpu)
                        w_v_fg     = write_f32(out, np.concatenate([gguf.read_f32(f"{p}.loop_v_ctrl_forget.weight"), gguf.read_f32(f"{p}.loop_v_ctrl_gain.weight")], axis=0), gpu_base=off_weights_gpu)
                        w_ffn_down = write_f32(out, gguf.read_f32(f"{p}.loop_ffn_ctrl_down.weight"), gpu_base=off_weights_gpu)
                        w_ffn_fg   = write_f32(out, np.concatenate([gguf.read_f32(f"{p}.loop_ffn_ctrl_forget.weight"), gguf.read_f32(f"{p}.loop_ffn_ctrl_gain.weight")], axis=0), gpu_base=off_weights_gpu)
                else:
                    w_loop_msg_q = w_q_down = w_q_fg = w_k_down = w_k_fg = w_v_down = w_v_fg = w_ffn_down = w_ffn_fg = 0

                desc = (
                    lflags,
                    w_attn_q, w_attn_k, w_attn_v, w_attn_gate, w_attn_out,
                    w_attn_rel, w_rel_bias, w_rel_clip, w_q_clip, w_sink_proj,
                    w_k_conv, w_v_conv, w_attn_post_c, w_ffn_post_c,
                    w_attn_norm, w_q_inp_norm, w_k_inp_norm, w_v_inp_norm,
                    w_k_conv_proj, w_v_conv_proj, w_attn_res_q,
                    w_ffn_norm, w_ffn_res_q, w_router_w, w_router_b,
                    w_loop_msg_q, w_q_down, w_q_fg, w_k_down, w_k_fg, w_v_down, w_v_fg, w_ffn_down, w_ffn_fg,
                    0, 0, 0, 0, 0,  # 5 reserved u32 -> 40 u32 = 160 B
                )
                layer_descs.append(desc)

            end_weights_gpu = pad64(out)
            weights_gpu_bytes = end_weights_gpu - off_weights_gpu
            print(
                f"[export_inkling2] weights_buf done: off=0x{off_weights_gpu:x} size={weights_gpu_bytes:,d} B "
                f"({weights_gpu_bytes / 1024**2:.2f} MiB) [{time.monotonic()-t0:.1f}s]",
                flush=True,
            )

            # --- 3. Contiguous token_embd (BF16 raw, CPU RAM mmap, 4096B aligned) ---
            off_token_embd = pad_to(out, 4096)
            emb_dims, emb_type, _ = gguf.tensors["token_embd.weight"]
            assert emb_type == 30, f"Expected BF16 (30) for token_embd.weight, got {emb_type}"
            emb_row_bytes = emb_dims[0] * 2
            chunk = 8192
            for r0 in range(0, emb_dims[1], chunk):
                r1 = min(r0 + chunk, emb_dims[1])
                raw = gguf.read_raw("token_embd.weight", r0 * emb_row_bytes, (r1 - r0) * emb_row_bytes)
                u16 = np.frombuffer(raw, dtype="<u2")
                if np.any((u16 & 0x7F80) == 0x7F80):
                    raise ValueError(f"Non-finite BF16 in token_embd.weight rows {r0}:{r1}!")
                out.write(raw)
            print(
                f"[export_inkling2] token_embd (BF16) done: off=0x{off_token_embd:x} "
                f"size={(out.tell() - off_token_embd) / 1024**2:.2f} MiB [{time.monotonic()-t0:.1f}s]",
                flush=True,
            )

            # --- 4. Contiguous moe_experts (3,072 experts in Q2_0, 4096B aligned) ---
            off_moe_experts = pad_to(out, 4096)
            for l in range(n_phys_layers):
                tl = time.monotonic()
                gu_name = f"blk.{l}.ffn_gate_up_exps.weight"
                dn_name = f"blk.{l}.ffn_down_exps.weight"
                for e in range(n_experts):
                    gu_w = gguf.read_expert_f32(gu_name, e)
                    gu_q2 = quantize_q2_0_rows(gu_w)
                    assert len(gu_q2) == EXPERT_GATE_UP_BYTES
                    out.write(gu_q2)

                    dn_w = gguf.read_expert_f32(dn_name, e)
                    dn_q2 = quantize_q2_0_rows(dn_w)
                    assert len(dn_q2) == EXPERT_DOWN_BYTES
                    out.write(dn_q2)
                print(
                    f"[export_inkling2] moe blk.{l:02d}/23 (128 exps Q2_0) done in {time.monotonic()-tl:.1f}s "
                    f"[elapsed {time.monotonic()-t0:.1f}s]",
                    flush=True,
                )

            total_file_bytes = out.tell()
            expected_moe_bytes = n_phys_layers * n_experts * EXPERT_STRIDE_BYTES
            assert (total_file_bytes - off_moe_experts) == expected_moe_bytes

            # --- 5. Write Header (256 B) and LayerDesc[24] (3840 B) ---
            out.seek(0)
            hdr = struct.pack(
                "<20I8f12Q",
                IK2_MAGIC,
                IK2_VERSION,
                n_phys_layers,
                n_eff_layers,
                loop_start,
                loop_end,
                loop_count,
                dim,
                ffn_dim,
                n_heads,
                n_kv_heads,
                head_dim,
                n_experts,
                n_experts_used,
                sliding_window,
                shortconv_l,
                vocab_size,
                vocab_unpadded,
                eos_id,
                flags,
                rms_eps,
                exp_w_scale,
                situ_beta,
                situ_lin_beta,
                softcap,
                qk_clip,
                rel_clip,
                log_scale_alpha,
                off_layer_table,
                off_tok,
                off_weights_gpu,
                weights_gpu_bytes,
                off_token_embd,
                off_moe_experts,
                EXPERT_STRIDE_BYTES,
                w_tok_embd_norm,
                w_output,
                w_output_norm,
                w_output_res_q,
                total_file_bytes,
            )
            assert len(hdr) == 208
            out.write(hdr + b"\x00" * (HEADER_SIZE - len(hdr)))

            out.seek(off_layer_table)
            for desc in layer_descs:
                out.write(struct.pack("<40I", *desc))
    finally:
        gguf.close()

    dt = time.monotonic() - t0
    print(
        f"[export_inkling2] SUCCESS: {args.out} ({total_file_bytes:,d} B = "
        f"{total_file_bytes / 1024**3:.4f} GiB) in {dt:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
