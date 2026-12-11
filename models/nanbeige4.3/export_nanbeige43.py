#!/usr/bin/env python3
"""Export Nanbeige4.3-3B GGUF -> native .nb4bin v1 for llm-asm Vulkan 1.3 GPU engine.

Architecture:
  - Looped Llama Transformer: 22 physical layers x 2 loops = 44 effective layers
  - dim=3072, ffn=10752, n_heads=48, n_kv_heads=8, head_dim=128 (GQA 6:1)
  - rope_theta=120000000.0, rms_eps=1e-5, skip_loop_final_norm=False
  - Untied token_embd & lm_head, vocab_size=166144
  - All matmul weights quantized to Polaris 10 split Q4_0; norms in F32
  - SentencePiece BPE tokenizer (gguf_v1 layout, HT_BITS=20)
"""

from __future__ import annotations

import argparse
import struct
import sys
import time
from pathlib import Path
import numpy as np

_SCRIPTS_DIR = str(Path(__file__).resolve().parents[2] / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from export_common import (
    FIB_MULT,
    GGUFReader,
    TOK_HEADER_SIZE,
    align64,
    atomic_output,
    pad64,
    write_f32,
    write_q4,
    write_q4_concat,
)

MAGIC = 0x3334424E  # "NB43" little-endian
VERSION = 1
HEADER_BYTES = 256
LD_SIZE = 64
HT_BITS = 20


def build_nanbeige_tokenizer_blob(gguf: GGUFReader) -> tuple[bytes, dict]:
    """Build gguf_v1 tokenizer blob for Nanbeige4.3 SentencePiece BPE."""
    tokens: list[str] = gguf.meta["tokenizer.ggml.tokens"]
    scores: list[float] = gguf.meta["tokenizer.ggml.scores"]
    ttypes: list[int] = gguf.meta["tokenizer.ggml.token_type"]
    vocab_size = len(tokens)

    s2i: dict[str, int] = {}
    tok_bytes_ba = bytearray()
    tok_offsets = np.zeros(vocab_size + 1, dtype="<u4")
    byte_to_tok = np.zeros(256, dtype="<u4")

    # 1. Decode token strings & map fallback <0xXX> bytes first
    for tid, s in enumerate(tokens):
        s2i[s] = tid
        if len(s) == 6 and s.startswith("<0x") and s.endswith(">"):
            try:
                bval = int(s[3:5], 16)
                b = bytes([bval])
                byte_to_tok[bval] = tid
            except ValueError:
                b = s.encode("utf-8")
        else:
            b = s.replace("\u2581", " ").encode("utf-8")
        tok_offsets[tid] = len(tok_bytes_ba)
        tok_bytes_ba.extend(b)
    tok_offsets[vocab_size] = len(tok_bytes_ba)
    tok_bytes = bytes(tok_bytes_ba)

    # 2. Override byte_to_tok with SentencePiece type==1 single-byte ASCII tokens
    #    and map ASCII space (0x20) -> '▁' (U+2581) so BPE merges work directly!
    assert "\u2581" in s2i, "Missing SentencePiece space token '▁'"
    byte_to_tok[0x20] = s2i["\u2581"]
    for b in range(1, 128):
        if b == 0x20:
            continue
        ch = chr(b)
        tid = s2i.get(ch)
        if tid is not None and ttypes[tid] == 1:
            byte_to_tok[b] = tid

    # 3. Build Fibonacci open-addressing merge table for all valid (a, b) -> ab pairs
    #    In SentencePiece BPE, score == -merge_rank (higher score = earlier merge).
    ht_size = 1 << HT_BITS
    ht_mask = ht_size - 1
    ht = np.zeros((ht_size, 4), dtype="<u4")

    # Sort normal tokens by descending score (lowest rank first)
    pairs = []
    for tid, s in enumerate(tokens):
        if ttypes[tid] != 1 or len(s) < 2:
            continue
        rank = int(round(-scores[tid])) + 1
        if rank < 1:
            rank = 1
        for k in range(1, len(s)):
            ia = s2i.get(s[:k])
            ib = s2i.get(s[k:])
            if ia is not None and ib is not None:
                pairs.append((ia, ib, tid, rank))

    n_merges_ok = 0
    max_probe = 0
    total_probes = 0
    for ia, ib, ic, rank in pairs:
        key = (ia << 32) | ib
        slot = ((key * FIB_MULT) & 0xFFFFFFFFFFFFFFFF) >> (64 - HT_BITS)
        probes = 1
        while ht[slot, 3] != 0:
            if ht[slot, 0] == ia and ht[slot, 1] == ib:
                if rank < ht[slot, 3]:
                    ht[slot, 2] = ic
                    ht[slot, 3] = rank
                break
            slot = (slot + 1) & ht_mask
            probes += 1
        else:
            ht[slot, 0] = ia
            ht[slot, 1] = ib
            ht[slot, 2] = ic
            ht[slot, 3] = rank
            n_merges_ok += 1
            total_probes += probes
            if probes > max_probe:
                max_probe = probes

    ht_bytes = ht.tobytes()
    off_offs = TOK_HEADER_SIZE
    off_bytes = align64(off_offs + tok_offsets.nbytes)
    off_b2t = align64(off_bytes + len(tok_bytes))
    off_ht = align64(off_b2t + byte_to_tok.nbytes)
    total_size = align64(off_ht + len(ht_bytes))

    buf = bytearray(total_size)
    struct.pack_into(
        "<8Q",
        buf,
        0,
        off_offs,
        off_bytes,
        off_b2t,
        off_ht,
        len(tok_bytes),
        n_merges_ok,
        ht_size,
        vocab_size,
    )
    buf[off_offs : off_offs + tok_offsets.nbytes] = tok_offsets.tobytes()
    buf[off_bytes : off_bytes + len(tok_bytes)] = tok_bytes
    buf[off_b2t : off_b2t + byte_to_tok.nbytes] = byte_to_tok.tobytes()
    buf[off_ht : off_ht + len(ht_bytes)] = ht_bytes

    stats = {
        "vocab_size": vocab_size,
        "n_merges_ok": n_merges_ok,
        "avg_probe": total_probes / max(n_merges_ok, 1),
        "max_probe": max_probe,
        "tok_bytes_len": len(tok_bytes),
    }
    return bytes(buf), stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--gguf",
        default="models/nanbeige4.3/Nanbeige4.3-3B-Q4_K_M.gguf",
    )
    ap.add_argument(
        "--out",
        default="models/nanbeige4.3/nanbeige4.3-3b-q4_0.nb4bin",
    )
    args = ap.parse_args()

    t0 = time.monotonic()
    print(f"[export_nanbeige43] reading {args.gguf}", flush=True)
    with GGUFReader(args.gguf) as gguf:
        m = gguf.meta
        assert m["general.architecture"] == "nanbeige", f"Unexpected arch: {m['general.architecture']}"
        n_layers = int(m["nanbeige.block_count"])
        num_loops = int(m.get("nanbeige.num_loops", 2))
        dim = int(m["nanbeige.embedding_length"])
        ffn = int(m["nanbeige.feed_forward_length"])
        n_heads = int(m["nanbeige.attention.head_count"])
        n_kv_heads = int(m["nanbeige.attention.head_count_kv"])
        head_dim = int(m["nanbeige.attention.key_length"])
        vocab_size = int(m["nanbeige.vocab_size"])
        bos_id = int(m.get("tokenizer.ggml.bos_token_id", 166100))
        eos_id = int(m.get("tokenizer.ggml.eos_token_id", 166101))
        eos_id2 = 166102  # <|endoftext|>
        rms_eps = float(m["nanbeige.attention.layer_norm_rms_epsilon"])
        rope_theta = float(m["nanbeige.rope.freq_base"])
        skip_loop_final_norm = 1 if m.get("nanbeige.skip_loop_final_norm", False) else 0

        q_dim = n_heads * head_dim
        kv_dim = n_kv_heads * head_dim
        print(
            f"[export_nanbeige43] L={n_layers}x{num_loops} dim={dim} ffn={ffn} "
            f"hq={n_heads} hkv={n_kv_heads} hd={head_dim} V={vocab_size} "
            f"theta={rope_theta:.0f} eps={rms_eps}",
            flush=True,
        )

        tok_blob, tok_stats = build_nanbeige_tokenizer_blob(gguf)
        print(
            f"[export_nanbeige43] tokenizer: V={tok_stats['vocab_size']} "
            f"merges={tok_stats['n_merges_ok']} avg_probe={tok_stats['avg_probe']:.2f} "
            f"max_probe={tok_stats['max_probe']} bytes={len(tok_blob)/(1024*1024):.1f} MiB",
            flush=True,
        )

        with atomic_output(args.out) as out:
            # Reserve header + layer table
            out.write(b"\x00" * HEADER_BYTES)
            off_layer_table = out.tell()
            out.write(b"\x00" * (n_layers * LD_SIZE))

            # Write tokenizer
            off_tokenizer = pad64(out)
            out.write(tok_blob)
            tokenizer_bytes = len(tok_blob)

            # Write GPU weights buffer (all word offsets relative to off_weights)
            off_weights = pad64(out)

            print("[export_nanbeige43] quantizing token_embd -> Q4_0...", flush=True)
            w_token_embd = write_q4(
                out, gguf, "token_embd.weight",
                gpu_base=off_weights, expected_shape=(vocab_size, dim),
            )

            layer_descs = []
            for l in range(n_layers):
                t_l = time.monotonic()
                w_attn_norm = write_f32(
                    out, gguf.read_f32_1d(f"blk.{l}.attn_norm.weight"),
                    gpu_base=off_weights,
                )
                w_qkv = write_q4_concat(
                    out, gguf,
                    [
                        (f"blk.{l}.attn_q.weight", (q_dim, dim)),
                        (f"blk.{l}.attn_k.weight", (kv_dim, dim)),
                        (f"blk.{l}.attn_v.weight", (kv_dim, dim)),
                    ],
                    gpu_base=off_weights,
                )
                w_o = write_q4(
                    out, gguf, f"blk.{l}.attn_output.weight",
                    gpu_base=off_weights, expected_shape=(dim, q_dim),
                )
                w_ffn_norm = write_f32(
                    out, gguf.read_f32_1d(f"blk.{l}.ffn_norm.weight"),
                    gpu_base=off_weights,
                )
                w_gate_up = write_q4_concat(
                    out, gguf,
                    [
                        (f"blk.{l}.ffn_gate.weight", (ffn, dim)),
                        (f"blk.{l}.ffn_up.weight", (ffn, dim)),
                    ],
                    gpu_base=off_weights,
                )
                w_down = write_q4(
                    out, gguf, f"blk.{l}.ffn_down.weight",
                    gpu_base=off_weights, expected_shape=(dim, ffn),
                )
                layer_descs.append((w_attn_norm, w_qkv, w_o, w_ffn_norm, w_gate_up, w_down))
                print(
                    f"[export_nanbeige43] layer {l:2d}/{n_layers} done ({time.monotonic() - t_l:.2f}s)",
                    flush=True,
                )

            w_output_norm = write_f32(
                out, gguf.read_f32_1d("output_norm.weight"),
                gpu_base=off_weights,
            )
            print("[export_nanbeige43] quantizing output.weight (lm_head) -> Q4_0...", flush=True)
            w_lm_head = write_q4(
                out, gguf, "output.weight",
                gpu_base=off_weights, expected_shape=(vocab_size, dim),
            )

            end_weights = pad64(out)
            weights_bytes = end_weights - off_weights
            total_file_bytes = end_weights

            # Patch header + layer descriptors
            hdr = bytearray(HEADER_BYTES)
            struct.pack_into(
                "<14I2f6Q4I",
                hdr,
                0,
                MAGIC,
                VERSION,
                n_layers,
                num_loops,
                dim,
                ffn,
                n_heads,
                n_kv_heads,
                head_dim,
                vocab_size,
                bos_id,
                eos_id,
                eos_id2,
                HT_BITS,
                rms_eps,
                rope_theta,
                off_layer_table,
                off_tokenizer,
                tokenizer_bytes,
                off_weights,
                weights_bytes,
                total_file_bytes,
                w_token_embd,
                w_output_norm,
                w_lm_head,
                skip_loop_final_norm,
            )
            out.seek(0)
            out.write(hdr)

            out.seek(off_layer_table)
            for desc in layer_descs:
                ld = bytearray(LD_SIZE)
                struct.pack_into("<6I", ld, 0, *desc)
                out.write(ld)

    print(
        f"[export_nanbeige43] SUCCESS: {args.out} "
        f"({total_file_bytes / (1024**3):.3f} GiB total, "
        f"weights={weights_bytes / (1024**3):.3f} GiB) in {time.monotonic() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
