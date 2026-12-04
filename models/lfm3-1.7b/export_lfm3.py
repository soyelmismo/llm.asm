#!/usr/bin/env python3
"""
Export LFM3-1.7B-Looped (BF16 safetensors + config.json + tokenizer.json) into
a 64-byte aligned, directly mmap-able .lfm3bin v1 file (Q4_0 weights + FP32 norms/conv).

Usage:
  python3 scripts/export_lfm3.py \
    --model-dir models/lfm3-1.7b/bf16 \
    --out models/lfm3-1.7b/lfm3-1.7b-looped-q4_0.lfm3bin
"""

import argparse
import json
import os
import struct
import time
import numpy as np

import sys
from pathlib import Path
_SCRIPTS_DIR = str(Path(__file__).resolve().parents[2] / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from export_common import (
    atomic_output,
    build_tokenizer_blob,
    pad64,
    write_f32,
    write_q4,
    write_q4_concat,
)

MAGIC = 0x334D464C  # "LFM3" little-endian
VERSION = 1
HEADER_SIZE = 256
LAYER_DESC_SIZE = 64

HT_BITS = 19
HT_SIZE = 1 << HT_BITS  # 524,288 slots
HT_MASK = HT_SIZE - 1   # 0x7FFFF

LAYER_TYPE_MAP = {
    "conv": 0,
    "sliding_attention": 1,
    "full_attention": 2,
}


class SafetensorsReader:
    """Minimal zero-dependency BF16/F16/F32 safetensors reader supporting row-chunked reads."""

    def __init__(self, path: str):
        self.path = path
        self.f = open(path, "rb")
        hlen = struct.unpack("<Q", self.f.read(8))[0]
        self.header = json.loads(self.f.read(hlen).decode("utf-8"))
        self.data_offset = 8 + hlen

    def shape(self, name: str):
        return tuple(self.header[name]["shape"])

    def read_f32(self, name: str) -> np.ndarray:
        info = self.header[name]
        dtype = info["dtype"]
        shape = tuple(info["shape"])
        start, end = info["data_offsets"]
        self.f.seek(self.data_offset + start)
        raw = self.f.read(end - start)
        return self._decode(raw, dtype, shape)

    def read_rows_f32(self, name: str, r0: int, r1: int) -> np.ndarray:
        info = self.header[name]
        dtype = info["dtype"]
        shape = tuple(info["shape"])
        assert len(shape) == 2, f"Expected 2D tensor for {name}, got {shape}"
        cols = shape[1]
        elem_size = {"BF16": 2, "F16": 2, "F32": 4}[dtype]
        start = info["data_offsets"][0] + r0 * cols * elem_size
        nbytes = (r1 - r0) * cols * elem_size
        self.f.seek(self.data_offset + start)
        raw = self.f.read(nbytes)
        return self._decode(raw, dtype, (r1 - r0, cols))

    @staticmethod
    def _decode(raw: bytes, dtype: str, shape) -> np.ndarray:
        if dtype == "BF16":
            u16 = np.frombuffer(raw, dtype="<u2")
            u32 = u16.astype(np.uint32) << 16
            return u32.view(np.float32).reshape(shape)
        if dtype == "F16":
            return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape)
        if dtype == "F32":
            return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
        raise ValueError(f"Unsupported dtype {dtype}")

    def close(self):
        self.f.close()


def _write_f32_tensor(out, st: SafetensorsReader, name: str, expected_shape, *, gpu_base: int | None = None) -> int:
    arr = st.read_f32(name)
    assert arr.shape == expected_shape, f"{name}: expected {expected_shape}, got {arr.shape}"
    return write_f32(out, arr, gpu_base=gpu_base)


def export_lfm3(model_dir: str, out_path: str):
    t0 = time.time()
    cfg_path = os.path.join(model_dir, "config.json")
    st_path = os.path.join(model_dir, "model.safetensors")
    tok_path = os.path.join(model_dir, "tokenizer.json")

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    dim = int(cfg["hidden_size"])
    hidden_dim = int(cfg["intermediate_size"])
    n_layers = int(cfg["num_hidden_layers"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["head_dim"])
    vocab_size = int(cfg["vocab_size"])
    max_seq_len = int(cfg["max_position_embeddings"])
    conv_kernel = int(cfg["conv_L_cache"])
    sliding_window = int(cfg["sliding_window"])
    rms_eps = float(cfg["norm_eps"])
    rope_theta_full = float(cfg["rope_parameters"]["full_attention"]["rope_theta"])
    rope_theta_swa = float(cfg["rope_parameters"]["sliding_attention"]["rope_theta"])
    partial_rotary_full = float(cfg["rope_parameters"]["full_attention"]["partial_rotary_factor"])
    bos_id = int(cfg["bos_token_id"])
    eos_1 = int(cfg["eos_token_id"])
    eos_2 = 124895  # <|endoftext|>
    layer_types = cfg["layer_types"]
    assert len(layer_types) == n_layers

    n_conv = sum(1 for t in layer_types if t == "conv")
    n_swa = sum(1 for t in layer_types if t == "sliding_attention")
    n_full = sum(1 for t in layer_types if t == "full_attention")
    print(
        f"Config: dim={dim} hidden={hidden_dim} layers={n_layers} "
        f"(conv={n_conv}, swa={n_swa}, full={n_full}) "
        f"heads={n_heads}/{n_kv_heads} head_dim={head_dim} vocab={vocab_size}"
    )

    tok_blob, tok_stats = build_tokenizer_blob(
        tok_json_path=tok_path,
        vocab_size=vocab_size,
        mode="gpt2",
        layout="asmbin",
        ht_bits=HT_BITS,
        return_stats=True,
    )
    print(
        f"Tokenizer: {tok_stats['n_merges_ok']:,} merges inserted (skipped={tok_stats['skipped']}) "
        f"in {HT_SIZE:,} slots (load={tok_stats['n_merges_ok']/HT_SIZE:.3f}, "
        f"avg_probe={tok_stats['avg_probe']:.2f}, max_probe={tok_stats['max_probe']}), "
        f"tok_bytes={tok_stats['tok_bytes_len']:,} B"
    )
    st = SafetensorsReader(st_path)

    try:
        with atomic_output(out_path) as out:
            # Reserve 256B header
            out.write(b"\x00" * HEADER_SIZE)

            # 1. Tokenizer section
            off_tokenizer = pad64(out)
            out.write(tok_blob)
            del tok_blob

            # 2. Layer Table section (28 * 64B, filled after weights are written)
            off_layer_table = pad64(out)
            out.write(b"\x00" * (n_layers * LAYER_DESC_SIZE))

            # 3. Weights block (starts at off_embed)
            off_embed = pad64(out)

            # 3a. embed_tokens [128000, 2048] -> Q4_0 (word offset 0)
            emb_off = write_q4(out, st, "model.embed_tokens.weight", expected_shape=(vocab_size, dim), chunk_rows=4096)
            assert emb_off == off_embed
            print(f"  embed_tokens: {out.tell() - off_embed:,} B (Q4_0)")

            # 3b. Layers 0..27
            layer_descs = []
            slot_counters = {0: 0, 1: 0, 2: 0}
            for l, lt_name in enumerate(layer_types):
                lt_code = LAYER_TYPE_MAP[lt_name]
                cache_slot = slot_counters[lt_code]
                slot_counters[lt_code] += 1
                pfx = f"model.layers.{l}"

                w_op_norm = _write_f32_tensor(out, st, f"{pfx}.operator_norm.weight", (dim,), gpu_base=off_embed)
                w_post_op_norm = _write_f32_tensor(out, st, f"{pfx}.post_operator_norm.weight", (dim,), gpu_base=off_embed)
                w_ffn_norm = _write_f32_tensor(out, st, f"{pfx}.ffn_norm.weight", (dim,), gpu_base=off_embed)
                w_post_ffn_norm = _write_f32_tensor(out, st, f"{pfx}.post_ffn_norm.weight", (dim,), gpu_base=off_embed)

                if lt_code == 0:  # conv
                    w_op_a = write_q4(
                        out, st, f"{pfx}.conv.in_proj.weight",
                        expected_shape=(3 * dim, dim), gpu_base=off_embed, chunk_rows=4096,
                    )
                    # conv.conv.weight is [2048, 1, 7] -> write as FP32 [2048, 7] contiguous
                    conv_w = st.read_f32(f"{pfx}.conv.conv.weight")
                    assert conv_w.shape == (dim, 1, conv_kernel), f"Unexpected conv shape {conv_w.shape}"
                    w_op_b = write_f32(out, conv_w.reshape(dim, conv_kernel), gpu_base=off_embed)
                    w_op_c = write_q4(
                        out, st, f"{pfx}.conv.out_proj.weight",
                        expected_shape=(dim, dim), gpu_base=off_embed, chunk_rows=4096,
                    )
                    w_op_d = 0
                else:  # sliding_attention or full_attention
                    w_op_a = write_q4_concat(
                        out,
                        st,
                        [
                            (f"{pfx}.self_attn.q_proj.weight", (n_heads * head_dim, dim)),
                            (f"{pfx}.self_attn.k_proj.weight", (n_kv_heads * head_dim, dim)),
                            (f"{pfx}.self_attn.v_proj.weight", (n_kv_heads * head_dim, dim)),
                            (f"{pfx}.self_attn.gate_proj.weight", (n_heads, dim)),
                        ],
                        gpu_base=off_embed,
                        chunk_rows=4096,
                    )
                    w_op_b = _write_f32_tensor(out, st, f"{pfx}.self_attn.q_norm.weight", (head_dim,), gpu_base=off_embed)
                    w_op_c = _write_f32_tensor(out, st, f"{pfx}.self_attn.k_norm.weight", (head_dim,), gpu_base=off_embed)
                    w_op_d = write_q4(
                        out, st, f"{pfx}.self_attn.o_proj.weight",
                        expected_shape=(dim, n_heads * head_dim), gpu_base=off_embed, chunk_rows=4096,
                    )

                w_ffn_gate_up = write_q4_concat(
                    out,
                    st,
                    [
                        (f"{pfx}.feed_forward.w1.weight", (hidden_dim, dim)),
                        (f"{pfx}.feed_forward.w3.weight", (hidden_dim, dim)),
                    ],
                    gpu_base=off_embed,
                    chunk_rows=4096,
                )
                w_ffn_down = write_q4(
                    out, st, f"{pfx}.feed_forward.w2.weight",
                    expected_shape=(dim, hidden_dim), gpu_base=off_embed, chunk_rows=4096,
                )

                layer_descs.append(
                    struct.pack(
                        "<12I16x",
                        lt_code,
                        cache_slot,
                        w_op_norm,
                        w_post_op_norm,
                        w_ffn_norm,
                        w_post_ffn_norm,
                        w_op_a,
                        w_op_b,
                        w_op_c,
                        w_op_d,
                        w_ffn_gate_up,
                        w_ffn_down,
                    )
                )
                if (l + 1) % 7 == 0 or l == n_layers - 1:
                    print(f"  Exported layer {l + 1:2d}/{n_layers} ({lt_name}, slot={cache_slot})")

            # 3c. Final norm (embedding_norm)
            off_final_norm = _write_f32_tensor(out, st, "model.embedding_norm.weight", (dim,))
            file_size = pad64(out)

            # Back-patch Layer Table
            out.seek(off_layer_table)
            for desc in layer_descs:
                assert len(desc) == LAYER_DESC_SIZE
                out.write(desc)

            # Back-patch 256B Header
            hdr = bytearray(HEADER_SIZE)
            struct.pack_into(
                "<12I4f4I5Q3I",
                hdr,
                0,
                MAGIC,
                VERSION,
                dim,
                hidden_dim,
                n_layers,
                n_heads,
                n_kv_heads,
                head_dim,
                vocab_size,
                max_seq_len,
                conv_kernel,
                sliding_window,
                rms_eps,
                rope_theta_full,
                rope_theta_swa,
                partial_rotary_full,
                bos_id,
                eos_1,
                eos_2,
                HT_MASK,
                off_tokenizer,
                off_embed,
                off_final_norm,
                off_layer_table,
                file_size,
                n_conv,
                n_swa,
                n_full,
            )
            out.seek(0)
            out.write(hdr)

    finally:
        st.close()

    dt = time.time() - t0
    print(f"\nExport complete in {dt:.1f}s: {out_path}")
    print(f"  file_size      : {file_size:,} B ({file_size / (1024**3):.3f} GiB, {file_size / 1e9:.3f} GB)")
    print(f"  off_tokenizer  : 0x{off_tokenizer:x} ({off_tokenizer:,})")
    print(f"  off_layer_table: 0x{off_layer_table:x} ({off_layer_table:,})")
    print(f"  off_embed      : 0x{off_embed:x} ({off_embed:,})")
    print(f"  off_final_norm : 0x{off_final_norm:x} ({off_final_norm:,})")
    print(f"  weights_bytes  : {file_size - off_embed:,} B ({(file_size - off_embed) >> 2:,} u32 words)")


def main():
    ap = argparse.ArgumentParser(description="Export LFM3 BF16 safetensors to .lfm3bin v1 (Q4_0)")
    ap.add_argument("--model-dir", default="models/lfm3-1.7b/bf16", help="HF model directory")
    ap.add_argument("--out", default="models/lfm3-1.7b/lfm3-1.7b-looped-q4_0.lfm3bin", help="Output .lfm3bin path")
    args = ap.parse_args()
    export_lfm3(args.model_dir, args.out)


if __name__ == "__main__":
    main()
