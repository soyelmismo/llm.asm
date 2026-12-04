#!/usr/bin/env python3
"""
Export Gemma 4 E4B GGUF (Q4_K_M) into a 64-byte aligned, directly mmap-able
.g4bin v1 file for models/gemma4-e4b (pure x86-64 NASM + Vulkan 1.3):
  - GPU-resident weights region (from off_gpu_weights .. off_ple_host): ~2.43 GB Q4_0 + F32 norms
  - Host-RAM-resident PLE table (per_layer_token_embd, Q4_0, ~1.58 GB)
  - Tokenizer vocab (262,144 tokens) + BPE merges hash table

Usage:
  python3 scripts/export_gemma4.py \
    --gguf models/gemma4-e4b/gemma-4-E4B-it-ultra-uncensored-heretic-Q4_K_M.gguf \
    --out  models/gemma4-e4b/gemma4-e4b-q4_0.g4bin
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
    atomic_output,
    build_tokenizer_blob,
    pad64,
    write_f32,
    write_q4,
    write_q4_concat,
)

MAGIC = 0x344D4547  # "GEM4" little-endian
VERSION = 1
HEADER_SIZE = 256
LAYER_DESC_SIZE = 96

HT_BITS = 20
HT_SIZE = 1 << HT_BITS  # 1,048,576 slots (for 514,906 merges -> <50% load factor!)
HT_MASK = HT_SIZE - 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.monotonic()
    print(f"[export_gemma4] reading GGUF metadata: {args.gguf}")
    gguf = GGUFReader(args.gguf)
    m = gguf.meta

    n_layers = int(m["gemma4.block_count"])
    dim = int(m["gemma4.embedding_length"])
    hidden_dim = int(m["gemma4.feed_forward_length"])
    n_heads = int(m["gemma4.attention.head_count"])
    n_kv_heads = int(m["gemma4.attention.head_count_kv"])
    head_dim_full = int(m["gemma4.attention.key_length"])
    head_dim_swa = int(m["gemma4.attention.key_length_swa"])
    sliding_win = int(m["gemma4.attention.sliding_window"])
    shared_kv = int(m["gemma4.attention.shared_kv_layers"])
    ple_dim = int(m["gemma4.embedding_length_per_layer_input"])
    rms_eps = float(m["gemma4.attention.layer_norm_rms_epsilon"])
    rope_base_full = float(m["gemma4.rope.freq_base"])
    rope_base_swa = float(m["gemma4.rope.freq_base_swa"])
    softcap = float(m.get("gemma4.final_logit_softcapping", 30.0))
    swa_pat = m["gemma4.attention.sliding_window_pattern"]
    bos_id = int(m["tokenizer.ggml.bos_token_id"])
    eos_id = int(m["tokenizer.ggml.eos_token_id"])
    tokens = m["tokenizer.ggml.tokens"]
    vocab_size = len(tokens)
    merges = m.get("tokenizer.ggml.merges", [])

    n_unique_layers = n_layers - shared_kv  # 24
    # Build KV donor map & cache slot indices
    swa_slot = 0
    full_slot = 0
    last_swa_slot = -1
    last_full_slot = -1
    layer_info = []
    for l in range(n_layers):
        is_swa = bool(swa_pat[l])
        is_shared = l >= n_unique_layers
        if not is_shared:
            if is_swa:
                cslot = swa_slot
                last_swa_slot = swa_slot
                swa_slot += 1
            else:
                cslot = full_slot
                last_full_slot = full_slot
                full_slot += 1
        else:
            cslot = last_swa_slot if is_swa else last_full_slot
        layer_info.append((is_swa, is_shared, cslot))

    n_swa_unique = swa_slot
    n_full_unique = full_slot
    print(
        f"[export_gemma4] layers={n_layers} (unique={n_unique_layers}: {n_swa_unique} SWA + {n_full_unique} FULL, shared={shared_kv}), "
        f"dim={dim}, ffn={hidden_dim}, ple={ple_dim}, vocab={vocab_size}, merges={len(merges)}"
    )

    try:
        with atomic_output(args.out) as out:
            # Reserve Header + LayerDesc table
            out.write(b"\x00" * (HEADER_SIZE + n_layers * LAYER_DESC_SIZE))

            # --- 1. Tokenizer section ---
            off_tok = pad64(out)
            tok_blob, tok_stats = build_tokenizer_blob(
                tokens=tokens,
                merges=merges,
                vocab_size=vocab_size,
                mode="sentencepiece",
                layout="gguf_v1",
                ht_bits=HT_BITS,
                header_vocab_field=0,
                return_stats=True,
            )
            out.write(tok_blob)
            del tok_blob
            end_tok = out.tell()
            print(
                f"[export_gemma4] tokenizer written ({tok_stats['n_merges_ok']} merges, "
                f"{(end_tok - off_tok) / 1e6:.1f} MB)"
            )

            # --- 2. GPU-resident weights region ---
            off_gpu_base = pad64(out)

            print("[export_gemma4] quantizing token_embd (tied LM head) -> Q4_0...")
            w_emb = write_q4(out, gguf, "token_embd.weight", gpu_base=off_gpu_base)
            print("[export_gemma4] quantizing per_layer_model_proj -> Q4_0...")
            w_ple_proj_glob = write_q4(out, gguf, "per_layer_model_proj.weight", gpu_base=off_gpu_base)

            w_out_norm = write_f32(out, gguf.read_f32_1d("output_norm.weight"), gpu_base=off_gpu_base)
            w_ple_norm = write_f32(out, gguf.read_f32_1d("per_layer_proj_norm.weight"), gpu_base=off_gpu_base)

            # Precompute inv_freq_swa (128 floats) and inv_freq_full (256 floats using rope_freqs.weight)
            inv_swa = (1.0 / (rope_base_swa ** (np.arange(0, head_dim_swa, 2, dtype=np.float64) / head_dim_swa))).astype(np.float32)
            rope_factors = gguf.read_f32_1d("rope_freqs.weight").astype(np.float64)
            inv_full = ((1.0 / (rope_base_full ** (np.arange(0, head_dim_full, 2, dtype=np.float64) / head_dim_full))) / rope_factors).astype(np.float32)
            inv_full = np.where(rope_factors > 1e10, 0.0, inv_full).astype(np.float32)
            w_inv_swa = write_f32(out, inv_swa, gpu_base=off_gpu_base)
            w_inv_full = write_f32(out, inv_full, gpu_base=off_gpu_base)

            layer_descs = []
            for l in range(n_layers):
                is_swa, is_shared, cslot = layer_info[l]
                p = f"blk.{l}"
                w_attn_norm = write_f32(out, gguf.read_f32_1d(f"{p}.attn_norm.weight"), gpu_base=off_gpu_base)
                w_q_norm = write_f32(out, gguf.read_f32_1d(f"{p}.attn_q_norm.weight"), gpu_base=off_gpu_base)
                w_k_norm = write_f32(out, gguf.read_f32_1d(f"{p}.attn_k_norm.weight"), gpu_base=off_gpu_base) if not is_shared else 0
                w_post_attn_norm = write_f32(out, gguf.read_f32_1d(f"{p}.post_attention_norm.weight"), gpu_base=off_gpu_base)
                w_ffn_norm = write_f32(out, gguf.read_f32_1d(f"{p}.ffn_norm.weight"), gpu_base=off_gpu_base)
                w_post_ffw_norm = write_f32(out, gguf.read_f32_1d(f"{p}.post_ffw_norm.weight"), gpu_base=off_gpu_base)
                w_ple_post_norm = write_f32(out, gguf.read_f32_1d(f"{p}.post_norm.weight"), gpu_base=off_gpu_base)
                layer_scale = float(gguf.read_f32_1d(f"{p}.layer_output_scale.weight")[0])

                # Fused QKV for non-shared layers, Q-only for shared layers!
                if not is_shared:
                    w_qkv = write_q4_concat(
                        out, gguf, [f"{p}.attn_q.weight", f"{p}.attn_k.weight", f"{p}.attn_v.weight"],
                        gpu_base=off_gpu_base,
                    )
                else:
                    w_qkv = write_q4(out, gguf, f"{p}.attn_q.weight", gpu_base=off_gpu_base)

                w_o = write_q4(out, gguf, f"{p}.attn_output.weight", gpu_base=off_gpu_base)
                w_gate_up = write_q4_concat(
                    out, gguf, [f"{p}.ffn_gate.weight", f"{p}.ffn_up.weight"], gpu_base=off_gpu_base
                )
                w_down = write_q4(out, gguf, f"{p}.ffn_down.weight", gpu_base=off_gpu_base)
                w_inp_gate = write_q4(out, gguf, f"{p}.inp_gate.weight", gpu_base=off_gpu_base)
                w_ple_proj = write_q4(out, gguf, f"{p}.proj.weight", gpu_base=off_gpu_base)

                flags = (1 if is_swa else 0) | (2 if is_shared else 0)
                # 96-byte LayerDesc: 24 x uint32/float32
                desc = struct.pack(
                    "<2If16I5I",
                    flags,
                    cslot,
                    layer_scale,
                    w_attn_norm,
                    w_q_norm,
                    w_k_norm,
                    w_post_attn_norm,
                    w_ffn_norm,
                    w_post_ffw_norm,
                    w_ple_post_norm,
                    w_qkv,
                    w_o,
                    w_gate_up,
                    w_down,
                    w_inp_gate,
                    w_ple_proj,
                    head_dim_swa if is_swa else head_dim_full,
                    sliding_win if is_swa else 0,
                    0,
                    0, 0, 0, 0, 0,
                )
                assert len(desc) == LAYER_DESC_SIZE
                layer_descs.append(desc)
                if (l + 1) % 7 == 0 or l == n_layers - 1:
                    print(f"[export_gemma4] layer {l+1}/{n_layers} exported ({(out.tell()-off_gpu_base)/1e9:.3f} GB GPU)")

            gpu_weights_bytes = pad64(out) - off_gpu_base
            print(f"[export_gemma4] TOTAL GPU WEIGHTS: {gpu_weights_bytes/1e9:.3f} GB")

            # --- 3. Host-RAM-resident PLE table (per_layer_token_embd, Q4_0) ---
            print("[export_gemma4] quantizing host-RAM PLE table (262144 x 10752) -> Q4_0...")
            off_ple_host = write_q4(out, gguf, "per_layer_token_embd.weight", chunk_rows=4096)
            ple_host_bytes = pad64(out) - off_ple_host
            total_file_bytes = out.tell()

            # --- 4. Write 256-byte Header + LayerDesc table ---
            out.seek(0)
            hdr = struct.pack(
                "<16I5fI14Q",
                MAGIC,
                VERSION,
                n_layers,
                dim,
                hidden_dim,
                n_heads,
                n_kv_heads,
                head_dim_full,
                head_dim_swa,
                sliding_win,
                n_swa_unique,
                n_full_unique,
                ple_dim,
                vocab_size,
                bos_id,
                eos_id,
                rms_eps,
                rope_base_full,
                rope_base_swa,
                softcap,
                float(np.sqrt(dim)),
                HT_MASK,
                off_tok,
                off_gpu_base,
                gpu_weights_bytes,
                off_ple_host,
                ple_host_bytes,
                w_emb,
                w_ple_proj_glob,
                w_out_norm,
                w_ple_norm,
                w_inv_swa,
                w_inv_full,
                total_file_bytes,
                0,
                0,
            )
            hdr = hdr.ljust(HEADER_SIZE, b"\x00")
            assert len(hdr) == HEADER_SIZE
            out.write(hdr)
            for d in layer_descs:
                out.write(d)
    finally:
        gguf.close()

    dt = time.monotonic() - t0
    print(
        f"[export_gemma4] DONE in {dt:.1f}s -> {args.out} "
        f"(total={total_file_bytes/1e9:.3f} GB, GPU={gpu_weights_bytes/1e9:.3f} GB, HostPLE={ple_host_bytes/1e9:.3f} GB)"
    )


if __name__ == "__main__":
    main()
