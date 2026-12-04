#!/usr/bin/env python3
"""
Export LFM3-1.7B-Looped (BF16 safetensors + config.json + tokenizer.json) into
a 64-byte aligned, directly mmap-able .lfm3bin v1 file (Q4_0 weights + FP32 norms/conv).

Usage:
  python3 scripts/export_lfm3.py \
    --model-dir models/lfm3-1.7b-looped-bf16 \
    --out models/lfm3-1.7b-looped-q4_0.lfm3bin
"""

import argparse
import contextlib
import json
import os
import struct
import time
import numpy as np

MAGIC = 0x334D464C  # "LFM3" little-endian
VERSION = 1
HEADER_SIZE = 256
LAYER_DESC_SIZE = 64
TOK_HEADER_SIZE = 64

HT_BITS = 19
HT_SIZE = 1 << HT_BITS  # 524,288 slots
HT_MASK = HT_SIZE - 1   # 0x7FFFF
FIB_MULT = 0x9E3779B97F4A7C15

LAYER_TYPE_MAP = {
    "conv": 0,
    "sliding_attention": 1,
    "full_attention": 2,
}


def align64(n: int) -> int:
    return (n + 63) & ~63


def pad64(f) -> int:
    pos = f.tell()
    aligned = align64(pos)
    if aligned > pos:
        f.write(b"\x00" * (aligned - pos))
    return aligned


def bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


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


def quantize_q4_0_rows(w: np.ndarray) -> bytes:
    """
    Row-wise Q4_0 quantization (block size 32).
    Per row of length K (K % 32 == 0):
      [K/2 bytes: byte i = nibble[2i] | (nibble[2i+1] << 4)]
      followed by [K/32 uint16 FP16 scales]
    where scale = max(|x|) / 7.0 (FP16), q = clip(round(x / scale), -8, 7), nibble = (q + 8) & 0xF.
    """
    M, K = w.shape
    assert K % 32 == 0, f"K={K} must be divisible by 32"
    nb = K // 32
    blocks = w.reshape(M, nb, 32)
    max_abs = np.max(np.abs(blocks), axis=2)
    scale_f16 = (max_abs / 7.0).astype(np.float16)
    scale_f32 = scale_f16.astype(np.float32)

    nonzero = scale_f32 > 0.0
    safe_scale = np.where(nonzero, scale_f32, 1.0)
    inv_scale = np.where(nonzero, 1.0 / safe_scale, 0.0)

    q = np.clip(np.rint(blocks * inv_scale[:, :, None]), -8, 7).astype(np.int16)
    q = np.where(max_abs[:, :, None] == 0.0, 0, q)
    nibble = ((q + 8) & 0xF).astype(np.uint8).reshape(M, K)

    packed_q = nibble[:, 0::2] | (nibble[:, 1::2] << 4)
    scales_u8 = scale_f16.astype("<f2").view(np.uint8).reshape(M, nb * 2)
    row_packed = np.concatenate([packed_q, scales_u8], axis=1)
    assert row_packed.shape == (M, K // 2 + nb * 2)
    return row_packed.tobytes()


def write_q4_matrix(out, st: SafetensorsReader, name: str, expected_shape, chunk_rows: int = 4096) -> int:
    off = pad64(out)
    shape = st.shape(name)
    assert shape == expected_shape, f"{name}: expected {expected_shape}, got {shape}"
    M, _ = shape
    for r0 in range(0, M, chunk_rows):
        r1 = min(r0 + chunk_rows, M)
        w = st.read_rows_f32(name, r0, r1)
        out.write(quantize_q4_0_rows(w))
    return off


def write_q4_concat_rows(out, st: SafetensorsReader, names_and_shapes, chunk_rows: int = 4096) -> int:
    off = pad64(out)
    for name, expected_shape in names_and_shapes:
        shape = st.shape(name)
        assert shape == expected_shape, f"{name}: expected {expected_shape}, got {shape}"
        M, _ = shape
        for r0 in range(0, M, chunk_rows):
            r1 = min(r0 + chunk_rows, M)
            w = st.read_rows_f32(name, r0, r1)
            out.write(quantize_q4_0_rows(w))
    return off


def write_f32_tensor(out, st: SafetensorsReader, name: str, expected_shape) -> int:
    off = pad64(out)
    arr = st.read_f32(name)
    assert arr.shape == expected_shape, f"{name}: expected {expected_shape}, got {arr.shape}"
    out.write(np.ascontiguousarray(arr, dtype="<f4").tobytes())
    return off


def build_tokenizer_blob(tok_json_path: str, vocab_size: int) -> bytes:
    """
    Build tokenizer section 100% compatible with engine/core/tokenizer.asm:
      Header (64B): <QQQQ (off_b2t, off_offsets, off_bytes, off_ht)
      byte_to_tok[256] (u32)
      tok_offsets[vocab_size + 1] (u32)
      tok_bytes (raw UTF-8 bytes)
      ht[524288] (16B entries: <Q key, <I merged_id, <I rank; 0xFFFFFFFF = empty)
    """
    with open(tok_json_path, "r", encoding="utf-8") as f:
        tj = json.load(f)

    vocab = tj["model"]["vocab"]
    merges = tj["model"]["merges"]
    added_tokens = tj.get("added_tokens", [])

    b2u = bytes_to_unicode()
    u2b = {v: k for k, v in b2u.items()}

    # 1. byte_to_tok[256]
    byte_to_tok = np.array([vocab[b2u[b]] for b in range(256)], dtype="<u4")

    # 2. Raw decoded UTF-8 byte string for every token ID 0..vocab_size-1
    tok_raw = [b""] * vocab_size
    for piece, tid in vocab.items():
        if 0 <= tid < vocab_size:
            tok_raw[tid] = bytes(u2b[ch] for ch in piece)
    for at in added_tokens:
        tid = at["id"]
        if 0 <= tid < vocab_size:
            tok_raw[tid] = at["content"].encode("utf-8")

    tok_offsets = np.zeros(vocab_size + 1, dtype="<u4")
    chunks = []
    cur = 0
    for tid in range(vocab_size):
        b = tok_raw[tid]
        tok_offsets[tid] = cur
        chunks.append(b)
        cur += len(b)
    tok_offsets[vocab_size] = cur
    tok_bytes = b"".join(chunks)

    # 3. Pre-built Fibonacci-hashed open-addressing merge table
    ht_keys = np.zeros(HT_SIZE, dtype="<u8")
    ht_merged = np.zeros(HT_SIZE, dtype="<u4")
    ht_rank = np.full(HT_SIZE, 0xFFFFFFFF, dtype="<u4")

    max_probe = 0
    total_probes = 0
    inserted = 0
    skipped = 0
    for rank, m in enumerate(merges):
        if isinstance(m, (list, tuple)):
            a, b = m[0], m[1]
        else:
            a, b = m.split(" ", 1)
        ia = vocab.get(a)
        ib = vocab.get(b)
        ic = vocab.get(a + b)
        if ia is None or ib is None or ic is None:
            skipped += 1
            continue
        key = (ia << 32) | ib
        slot = ((key * FIB_MULT) & 0xFFFFFFFFFFFFFFFF) >> (64 - HT_BITS)
        probes = 1
        while ht_rank[slot] != 0xFFFFFFFF:
            slot = (slot + 1) & HT_MASK
            probes += 1
        ht_keys[slot] = key
        ht_merged[slot] = ic
        ht_rank[slot] = rank
        total_probes += probes
        inserted += 1
        if probes > max_probe:
            max_probe = probes

    avg_probe = total_probes / max(inserted, 1)
    print(
        f"Tokenizer: {inserted:,} merges inserted (skipped={skipped}) in {HT_SIZE:,} slots "
        f"(load={inserted/HT_SIZE:.3f}, avg_probe={avg_probe:.2f}, max_probe={max_probe}), "
        f"tok_bytes={len(tok_bytes):,} B"
    )

    ht_dtype = np.dtype([("key", "<u8"), ("merged_id", "<u4"), ("rank", "<u4")])
    ht_arr = np.empty(HT_SIZE, dtype=ht_dtype)
    ht_arr["key"] = ht_keys
    ht_arr["merged_id"] = ht_merged
    ht_arr["rank"] = ht_rank
    ht_bytes = ht_arr.tobytes()

    off_byte_to_tok = TOK_HEADER_SIZE
    off_tok_offsets = align64(off_byte_to_tok + byte_to_tok.nbytes)
    off_tok_bytes = align64(off_tok_offsets + tok_offsets.nbytes)
    off_merge_ht = align64(off_tok_bytes + len(tok_bytes))
    total_tok_size = align64(off_merge_ht + len(ht_bytes))

    buf = bytearray(total_tok_size)
    struct.pack_into(
        "<QQQQ",
        buf,
        0,
        off_byte_to_tok,
        off_tok_offsets,
        off_tok_bytes,
        off_merge_ht,
    )
    buf[off_byte_to_tok : off_byte_to_tok + byte_to_tok.nbytes] = byte_to_tok.tobytes()
    buf[off_tok_offsets : off_tok_offsets + tok_offsets.nbytes] = tok_offsets.tobytes()
    buf[off_tok_bytes : off_tok_bytes + len(tok_bytes)] = tok_bytes
    buf[off_merge_ht : off_merge_ht + len(ht_bytes)] = ht_bytes
    return bytes(buf)


@contextlib.contextmanager
def atomic_output(out_path: str):
    tmp_path = out_path + ".tmp"
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    try:
        with open(tmp_path, "wb") as f:
            yield f
        os.replace(tmp_path, out_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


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

    tok_blob = build_tokenizer_blob(tok_path, vocab_size)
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

            def to_word_off(byte_off: int) -> int:
                rel = byte_off - off_embed
                assert rel >= 0 and (rel & 3) == 0, f"Unaligned offset {byte_off} vs {off_embed}"
                w = rel >> 2
                assert w < (1 << 32), f"Word offset overflow: {w}"
                return w

            # 3a. embed_tokens [128000, 2048] -> Q4_0 (word offset 0)
            emb_off = write_q4_matrix(out, st, "model.embed_tokens.weight", (vocab_size, dim))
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

                w_op_norm = to_word_off(write_f32_tensor(out, st, f"{pfx}.operator_norm.weight", (dim,)))
                w_post_op_norm = to_word_off(write_f32_tensor(out, st, f"{pfx}.post_operator_norm.weight", (dim,)))
                w_ffn_norm = to_word_off(write_f32_tensor(out, st, f"{pfx}.ffn_norm.weight", (dim,)))
                w_post_ffn_norm = to_word_off(write_f32_tensor(out, st, f"{pfx}.post_ffn_norm.weight", (dim,)))

                if lt_code == 0:  # conv
                    w_op_a = to_word_off(
                        write_q4_matrix(out, st, f"{pfx}.conv.in_proj.weight", (3 * dim, dim))
                    )
                    # conv.conv.weight is [2048, 1, 7] -> write as FP32 [2048, 7] contiguous
                    conv_off = pad64(out)
                    conv_w = st.read_f32(f"{pfx}.conv.conv.weight")
                    assert conv_w.shape == (dim, 1, conv_kernel), f"Unexpected conv shape {conv_w.shape}"
                    out.write(np.ascontiguousarray(conv_w.reshape(dim, conv_kernel), dtype="<f4").tobytes())
                    w_op_b = to_word_off(conv_off)
                    w_op_c = to_word_off(
                        write_q4_matrix(out, st, f"{pfx}.conv.out_proj.weight", (dim, dim))
                    )
                    w_op_d = 0
                else:  # sliding_attention or full_attention
                    w_op_a = to_word_off(
                        write_q4_concat_rows(
                            out,
                            st,
                            [
                                (f"{pfx}.self_attn.q_proj.weight", (n_heads * head_dim, dim)),
                                (f"{pfx}.self_attn.k_proj.weight", (n_kv_heads * head_dim, dim)),
                                (f"{pfx}.self_attn.v_proj.weight", (n_kv_heads * head_dim, dim)),
                                (f"{pfx}.self_attn.gate_proj.weight", (n_heads, dim)),
                            ],
                        )
                    )
                    w_op_b = to_word_off(write_f32_tensor(out, st, f"{pfx}.self_attn.q_norm.weight", (head_dim,)))
                    w_op_c = to_word_off(write_f32_tensor(out, st, f"{pfx}.self_attn.k_norm.weight", (head_dim,)))
                    w_op_d = to_word_off(
                        write_q4_matrix(out, st, f"{pfx}.self_attn.o_proj.weight", (dim, n_heads * head_dim))
                    )

                w_ffn_gate_up = to_word_off(
                    write_q4_concat_rows(
                        out,
                        st,
                        [
                            (f"{pfx}.feed_forward.w1.weight", (hidden_dim, dim)),
                            (f"{pfx}.feed_forward.w3.weight", (hidden_dim, dim)),
                        ],
                    )
                )
                w_ffn_down = to_word_off(
                    write_q4_matrix(out, st, f"{pfx}.feed_forward.w2.weight", (dim, hidden_dim))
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
            off_final_norm = write_f32_tensor(out, st, "model.embedding_norm.weight", (dim,))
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
    ap.add_argument("--model-dir", default="models/lfm3-1.7b-looped-bf16", help="HF model directory")
    ap.add_argument("--out", default="models/lfm3-1.7b-looped-q4_0.lfm3bin", help="Output .lfm3bin path")
    args = ap.parse_args()
    export_lfm3(args.model_dir, args.out)


if __name__ == "__main__":
    main()
