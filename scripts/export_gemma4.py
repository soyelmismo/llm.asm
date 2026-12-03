#!/usr/bin/env python3
"""
Export Gemma 4 E4B GGUF (Q4_K_M) into a 64-byte aligned, directly mmap-able
.g4bin v1 file for 09-gemma4-vulkan (pure x86-64 NASM + Vulkan 1.3):
  - GPU-resident weights region (from off_gpu_weights .. off_ple_host): ~2.43 GB Q4_0 + F32 norms
  - Host-RAM-resident PLE table (per_layer_token_embd, Q4_0, ~1.58 GB)
  - Tokenizer vocab (262,144 tokens) + BPE merges hash table

Usage:
  python3 scripts/export_gemma4.py \
    --gguf models/gemma4-e4b/gemma-4-E4B-it-ultra-uncensored-heretic-Q4_K_M.gguf \
    --out  models/gemma4-e4b/gemma4-e4b-q4_0.g4bin
"""

import argparse
import os
import struct
import time
import numpy as np

MAGIC = 0x344D4547  # "GEM4" little-endian
VERSION = 1
HEADER_SIZE = 256
LAYER_DESC_SIZE = 96
TOK_HEADER_SIZE = 64

HT_BITS = 20
HT_SIZE = 1 << HT_BITS  # 1,048,576 slots (for 514,906 merges -> <50% load factor!)
HT_MASK = HT_SIZE - 1
FIB_MULT = 0x9E3779B97F4A7C15


def align64(n: int) -> int:
    return (n + 63) & ~63


def pad64(f) -> int:
    pos = f.tell()
    aligned = align64(pos)
    if aligned > pos:
        f.write(b"\x00" * (aligned - pos))
    return aligned


# ---------------------------------------------------------------------------
# Fast vectorized NumPy dequantizers for GGUF Q4_K, Q6_K, BF16, F32
# ---------------------------------------------------------------------------

def dequant_q4_k(raw: bytes, n_elems: int) -> np.ndarray:
    """GGML Q4_K: 256 elements per 144-byte superblock."""
    nb = n_elems // 256
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 144)
    d = arr[:, 0:2].copy().view("<f2").astype(np.float32)       # (nb, 1)
    dmin = arr[:, 2:4].copy().view("<f2").astype(np.float32)   # (nb, 1)
    sc = arr[:, 4:16]                                           # (nb, 12)
    qs = arr[:, 16:144]                                         # (nb, 128)

    # Decode 8 6-bit scales and 8 6-bit mins from 12 bytes
    scales = np.empty((nb, 8), dtype=np.float32)
    mins = np.empty((nb, 8), dtype=np.float32)
    for j in range(4):
        scales[:, j] = (sc[:, j] & 63).astype(np.float32)
        mins[:, j] = (sc[:, j + 4] & 63).astype(np.float32)
    for j in range(4, 8):
        scales[:, j] = ((sc[:, j + 4] & 0xF) | ((sc[:, j - 4] >> 6) << 4)).astype(np.float32)
        mins[:, j] = ((sc[:, j + 4] >> 4) | ((sc[:, j] >> 6) << 4)).astype(np.float32)

    ds = d * scales     # (nb, 8)
    dm = dmin * mins    # (nb, 8)

    out = np.empty((nb, 256), dtype=np.float32)
    for g in range(4):
        q = qs[:, g * 32 : (g + 1) * 32]
        lo = (q & 0xF).astype(np.float32)
        hi = (q >> 4).astype(np.float32)
        out[:, g * 64 : g * 64 + 32] = ds[:, 2 * g : 2 * g + 1] * lo - dm[:, 2 * g : 2 * g + 1]
        out[:, g * 64 + 32 : g * 64 + 64] = ds[:, 2 * g + 1 : 2 * g + 2] * hi - dm[:, 2 * g + 1 : 2 * g + 2]
    return out.reshape(-1)


def dequant_q6_k(raw: bytes, n_elems: int) -> np.ndarray:
    """GGML Q6_K: 256 elements per 210-byte superblock."""
    nb = n_elems // 256
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 210)
    ql = arr[:, 0:128]
    qh = arr[:, 128:192]
    sc = arr[:, 192:208].view(np.int8).astype(np.float32)      # (nb, 16)
    d = arr[:, 208:210].copy().view("<f2").astype(np.float32)  # (nb, 1)

    out = np.empty((nb, 256), dtype=np.float32)
    for half in range(2):
        ql_h = ql[:, half * 64 : (half + 1) * 64]
        qh_h = qh[:, half * 32 : (half + 1) * 32]
        sc_h = sc[:, half * 8 : (half + 1) * 8]  # 8 scales of 16 elems each

        q1 = ((ql_h[:, 0:32] & 0xF) | (((qh_h >> 0) & 3) << 4)).astype(np.int16) - 32
        q2 = ((ql_h[:, 32:64] & 0xF) | (((qh_h >> 2) & 3) << 4)).astype(np.int16) - 32
        q3 = ((ql_h[:, 0:32] >> 4) | (((qh_h >> 4) & 3) << 4)).astype(np.int16) - 32
        q4 = ((ql_h[:, 32:64] >> 4) | (((qh_h >> 6) & 3) << 4)).astype(np.int16) - 32

        base = half * 128
        for l_half, q_arr, sc_off in ((0, q1, 0), (32, q2, 2), (64, q3, 4), (96, q4, 6)):
            s0 = (d * sc_h[:, sc_off : sc_off + 1])
            s1 = (d * sc_h[:, sc_off + 1 : sc_off + 2])
            out[:, base + l_half : base + l_half + 16] = s0 * q_arr[:, 0:16]
            out[:, base + l_half + 16 : base + l_half + 32] = s1 * q_arr[:, 16:32]
    return out.reshape(-1)


def quantize_q4_0_rows(w: np.ndarray) -> bytes:
    """Row-wise Q4_0 matching lfm3_q4_gemv/gemm_batch: [K/2 nibbles][K/32 fp16 scales]."""
    M, K = w.shape
    assert K % 32 == 0
    nb = K // 32
    blocks = w.reshape(M, nb, 32)
    max_abs = np.max(np.abs(blocks), axis=2)
    scale_f16 = (max_abs / 7.0).astype(np.float16)
    scale_f32 = scale_f16.astype(np.float32)
    nonzero = scale_f32 > 0.0
    inv_scale = np.where(nonzero, 1.0 / np.where(nonzero, scale_f32, 1.0), 0.0)
    q = np.clip(np.rint(blocks * inv_scale[:, :, None]), -8, 7).astype(np.int16)
    q = np.where(max_abs[:, :, None] == 0.0, 0, q)
    nibble = ((q + 8) & 0xF).astype(np.uint8).reshape(M, K)
    packed_q = nibble[:, 0::2] | (nibble[:, 1::2] << 4)
    scales_u8 = scale_f16.astype("<f2").view(np.uint8).reshape(M, nb * 2)
    return np.concatenate([packed_q, scales_u8], axis=1).tobytes()


class GGUFReader:
    def __init__(self, path: str):
        self.f = open(path, "rb")
        magic = self.f.read(4)
        assert magic == b"GGUF"
        ver, n_tensors, n_kv = struct.unpack("<IQQ", self.f.read(20))
        self.meta = {}
        for _ in range(n_kv):
            k = self._read_str()
            vt = struct.unpack("<I", self.f.read(4))[0]
            self.meta[k] = self._read_val(vt)
        self.tensors = {}
        for _ in range(n_tensors):
            name = self._read_str()
            nd = struct.unpack("<I", self.f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", self.f.read(8 * nd))
            tt = struct.unpack("<I", self.f.read(4))[0]
            off = struct.unpack("<Q", self.f.read(8))[0]
            self.tensors[name] = (dims, tt, off)
        pos = self.f.tell()
        self.data_start = (pos + 31) & ~31

    def _read_str(self) -> str:
        n = struct.unpack("<Q", self.f.read(8))[0]
        return self.f.read(n).decode("utf-8", "replace")

    def _read_val(self, vt: int):
        if vt == 0: return struct.unpack("<B", self.f.read(1))[0]
        if vt == 1: return struct.unpack("<b", self.f.read(1))[0]
        if vt == 2: return struct.unpack("<H", self.f.read(2))[0]
        if vt == 3: return struct.unpack("<h", self.f.read(2))[0]
        if vt == 4: return struct.unpack("<I", self.f.read(4))[0]
        if vt == 5: return struct.unpack("<i", self.f.read(4))[0]
        if vt == 6: return struct.unpack("<f", self.f.read(4))[0]
        if vt == 7: return bool(struct.unpack("<B", self.f.read(1))[0])
        if vt == 8: return self._read_str()
        if vt == 9:
            et, cnt = struct.unpack("<IQ", self.f.read(12))
            if et == 8:
                return [self._read_str() for _ in range(cnt)]
            if et == 6:
                return np.frombuffer(self.f.read(cnt * 4), dtype="<f4").tolist()
            if et == 5:
                return np.frombuffer(self.f.read(cnt * 4), dtype="<i4").tolist()
            if et == 7:
                return [bool(b) for b in self.f.read(cnt)]
            return [self._read_val(et) for _ in range(cnt)]
        if vt == 10: return struct.unpack("<Q", self.f.read(8))[0]
        if vt == 11: return struct.unpack("<q", self.f.read(8))[0]
        if vt == 12: return struct.unpack("<d", self.f.read(8))[0]
        raise ValueError(f"Unknown GGUF vtype {vt}")

    def read_f32_rows(self, name: str, r0: int, r1: int) -> np.ndarray:
        """Read rows [r0, r1) of a 2D GGUF tensor (dims=(cols, rows) in GGML order!)."""
        dims, tt, off = self.tensors[name]
        assert len(dims) == 2
        cols, rows = dims[0], dims[1]
        assert 0 <= r0 < r1 <= rows
        n_rows = r1 - r0
        n_elems = n_rows * cols
        if tt == 0:  # F32
            bpr = cols * 4
            self.f.seek(self.data_start + off + r0 * bpr)
            return np.frombuffer(self.f.read(n_rows * bpr), dtype="<f4").reshape(n_rows, cols).copy()
        if tt == 30:  # BF16
            bpr = cols * 2
            self.f.seek(self.data_start + off + r0 * bpr)
            u16 = np.frombuffer(self.f.read(n_rows * bpr), dtype="<u2")
            return (u16.astype(np.uint32) << 16).view(np.float32).reshape(n_rows, cols)
        if tt == 12:  # Q4_K
            assert cols % 256 == 0
            bpr = (cols // 256) * 144
            self.f.seek(self.data_start + off + r0 * bpr)
            return dequant_q4_k(self.f.read(n_rows * bpr), n_elems).reshape(n_rows, cols)
        if tt == 14:  # Q6_K
            assert cols % 256 == 0
            bpr = (cols // 256) * 210
            self.f.seek(self.data_start + off + r0 * bpr)
            return dequant_q6_k(self.f.read(n_rows * bpr), n_elems).reshape(n_rows, cols)
        raise ValueError(f"Unsupported tensor type {tt} for {name}")

    def read_f32_1d(self, name: str) -> np.ndarray:
        dims, tt, off = self.tensors[name]
        n = 1
        for d in dims:
            n *= d
        assert tt == 0, f"Expected F32 for {name}, got {tt}"
        self.f.seek(self.data_start + off)
        return np.frombuffer(self.f.read(n * 4), dtype="<f4").copy()

    def close(self):
        self.f.close()


def write_q4_tensor(out, gguf: GGUFReader, name: str, chunk_rows: int = 2048) -> int:
    off = pad64(out)
    dims, _, _ = gguf.tensors[name]
    cols, rows = dims[0], dims[1]
    for r0 in range(0, rows, chunk_rows):
        r1 = min(r0 + chunk_rows, rows)
        w = gguf.read_f32_rows(name, r0, r1)
        out.write(quantize_q4_0_rows(w))
    return off


def write_q4_concat(out, gguf: GGUFReader, names: list[str], chunk_rows: int = 2048) -> int:
    off = pad64(out)
    for name in names:
        dims, _, _ = gguf.tensors[name]
        _, rows = dims[0], dims[1]
        for r0 in range(0, rows, chunk_rows):
            r1 = min(r0 + chunk_rows, rows)
            w = gguf.read_f32_rows(name, r0, r1)
            out.write(quantize_q4_0_rows(w))
    return off


def write_f32(out, arr: np.ndarray) -> int:
    off = pad64(out)
    out.write(arr.astype("<f4").tobytes())
    return off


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

    tmp_path = args.out + ".tmp"
    with open(tmp_path, "wb") as out:
        # Reserve Header + LayerDesc table
        out.write(b"\x00" * (HEADER_SIZE + n_layers * LAYER_DESC_SIZE))

        # --- 1. Tokenizer section ---
        off_tok = pad64(out)
        tok_bytes = bytearray()
        tok_offs = np.zeros(vocab_size + 1, dtype="<u4")
        str_to_id = {}
        byte_to_tok = np.zeros(256, dtype="<u4")

        for tid, s in enumerate(tokens):
            str_to_id[s] = tid
            # SentencePiece/Gemma4 uses ▁ (U+2581) for space and <0xXX> for raw byte fallbacks
            if len(s) == 6 and s.startswith("<0x") and s.endswith(">"):
                try:
                    bval = int(s[3:5], 16)
                    b = bytes([bval])
                    byte_to_tok[bval] = tid
                except ValueError:
                    b = s.encode("utf-8")
            else:
                b = s.replace("\u2581", " ").encode("utf-8")
                if len(b) == 1 and byte_to_tok[b[0]] == 0:
                    byte_to_tok[b[0]] = tid
            tok_offs[tid] = len(tok_bytes)
            tok_bytes.extend(b)
        tok_offs[vocab_size] = len(tok_bytes)

        # Build Fibonacci hash table for BPE merges (1M slots * 16B = 16 MB)
        ht = np.zeros((HT_SIZE, 4), dtype="<u4")  # (a, b, merged, rank+1) -> rank+1==0 means empty
        n_merges_ok = 0
        for rank, mg in enumerate(merges):
            parts = mg.split(" ", 1)
            if len(parts) != 2:
                continue
            a = str_to_id.get(parts[0])
            b = str_to_id.get(parts[1])
            ab = str_to_id.get(parts[0] + parts[1])
            if a is None or b is None or ab is None:
                continue
            key = (a << 32) | b
            slot = ((key * FIB_MULT) & 0xFFFFFFFFFFFFFFFF) >> (64 - HT_BITS)
            while ht[slot, 3] != 0:
                slot = (slot + 1) & HT_MASK
            ht[slot, 0] = a
            ht[slot, 1] = b
            ht[slot, 2] = ab
            ht[slot, 3] = rank + 1
            n_merges_ok += 1

        out.write(b"\x00" * TOK_HEADER_SIZE)
        off_tok_offs = pad64(out)
        out.write(tok_offs.tobytes())
        off_tok_bytes = pad64(out)
        out.write(bytes(tok_bytes))
        off_b2t = pad64(out)
        out.write(byte_to_tok.tobytes())
        off_ht = pad64(out)
        out.write(ht.tobytes())

        end_tok = out.tell()
        out.seek(off_tok)
        out.write(
            struct.pack(
                "<8Q",
                off_tok_offs - off_tok,
                off_tok_bytes - off_tok,
                off_b2t - off_tok,
                off_ht - off_tok,
                len(tok_bytes),
                n_merges_ok,
                HT_SIZE,
                0,
            )
        )
        out.seek(end_tok)
        print(f"[export_gemma4] tokenizer written ({n_merges_ok} merges, {(end_tok-off_tok)/1e6:.1f} MB)")

        # --- 2. GPU-resident weights region ---
        off_gpu_base = pad64(out)
        def gpu_w(abs_off: int) -> int:
            assert (abs_off - off_gpu_base) % 4 == 0
            return (abs_off - off_gpu_base) // 4

        print("[export_gemma4] quantizing token_embd (tied LM head) -> Q4_0...")
        off_emb = write_q4_tensor(out, gguf, "token_embd.weight")
        print("[export_gemma4] quantizing per_layer_model_proj -> Q4_0...")
        off_ple_proj = write_q4_tensor(out, gguf, "per_layer_model_proj.weight")

        off_out_norm = write_f32(out, gguf.read_f32_1d("output_norm.weight"))
        off_ple_norm = write_f32(out, gguf.read_f32_1d("per_layer_proj_norm.weight"))

        # Precompute inv_freq_swa (128 floats) and inv_freq_full (256 floats using rope_freqs.weight)
        inv_swa = (1.0 / (rope_base_swa ** (np.arange(0, head_dim_swa, 2, dtype=np.float64) / head_dim_swa))).astype(np.float32)
        rope_factors = gguf.read_f32_1d("rope_freqs.weight").astype(np.float64)
        inv_full = ((1.0 / (rope_base_full ** (np.arange(0, head_dim_full, 2, dtype=np.float64) / head_dim_full))) / rope_factors).astype(np.float32)
        inv_full = np.where(rope_factors > 1e10, 0.0, inv_full).astype(np.float32)
        off_inv_swa = write_f32(out, inv_swa)
        off_inv_full = write_f32(out, inv_full)

        layer_descs = []
        for l in range(n_layers):
            is_swa, is_shared, cslot = layer_info[l]
            p = f"blk.{l}"
            w_attn_norm = gpu_w(write_f32(out, gguf.read_f32_1d(f"{p}.attn_norm.weight")))
            w_q_norm = gpu_w(write_f32(out, gguf.read_f32_1d(f"{p}.attn_q_norm.weight")))
            w_k_norm = gpu_w(write_f32(out, gguf.read_f32_1d(f"{p}.attn_k_norm.weight"))) if not is_shared else 0
            w_post_attn_norm = gpu_w(write_f32(out, gguf.read_f32_1d(f"{p}.post_attention_norm.weight")))
            w_ffn_norm = gpu_w(write_f32(out, gguf.read_f32_1d(f"{p}.ffn_norm.weight")))
            w_post_ffw_norm = gpu_w(write_f32(out, gguf.read_f32_1d(f"{p}.post_ffw_norm.weight")))
            w_ple_post_norm = gpu_w(write_f32(out, gguf.read_f32_1d(f"{p}.post_norm.weight")))
            layer_scale = float(gguf.read_f32_1d(f"{p}.layer_output_scale.weight")[0])

            # Fused QKV for non-shared layers, Q-only for shared layers!
            if not is_shared:
                w_qkv = gpu_w(write_q4_concat(out, gguf, [f"{p}.attn_q.weight", f"{p}.attn_k.weight", f"{p}.attn_v.weight"]))
            else:
                w_qkv = gpu_w(write_q4_tensor(out, gguf, f"{p}.attn_q.weight"))

            w_o = gpu_w(write_q4_tensor(out, gguf, f"{p}.attn_output.weight"))
            w_gate_up = gpu_w(write_q4_concat(out, gguf, [f"{p}.ffn_gate.weight", f"{p}.ffn_up.weight"]))
            w_down = gpu_w(write_q4_tensor(out, gguf, f"{p}.ffn_down.weight"))
            w_inp_gate = gpu_w(write_q4_tensor(out, gguf, f"{p}.inp_gate.weight"))
            w_ple_proj = gpu_w(write_q4_tensor(out, gguf, f"{p}.proj.weight"))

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
        off_ple_host = write_q4_tensor(out, gguf, "per_layer_token_embd.weight", chunk_rows=4096)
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
            gpu_w(off_emb),
            gpu_w(off_ple_proj),
            gpu_w(off_out_norm),
            gpu_w(off_ple_norm),
            gpu_w(off_inv_swa),
            gpu_w(off_inv_full),
            total_file_bytes,
            0,
            0,
        )
        hdr = hdr.ljust(HEADER_SIZE, b"\x00")
        assert len(hdr) == HEADER_SIZE
        out.write(hdr)
        for d in layer_descs:
            out.write(d)

    os.replace(tmp_path, args.out)
    gguf.close()
    dt = time.monotonic() - t0
    print(
        f"[export_gemma4] DONE in {dt:.1f}s -> {args.out} "
        f"(total={total_file_bytes/1e9:.3f} GB, GPU={gpu_weights_bytes/1e9:.3f} GB, HostPLE={ple_host_bytes/1e9:.3f} GB)"
    )


if __name__ == "__main__":
    main()
