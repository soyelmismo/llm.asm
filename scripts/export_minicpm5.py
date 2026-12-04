#!/usr/bin/env python3
"""
export_minicpm5.py — Offline GGUF -> .mc5bin v1 exporter for graphs/minicpm5/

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
import ctypes
import gc
import math
import os
import struct
import time
import numpy as np

MC5_MAGIC = 0x4235434D  # "MC5B"
MC5_VERSION = 1
HEADER_SIZE = 256
LAYER_DESC_SIZE = 64    # 16 * uint32 (28 * 64 = 1792 B -> ends at 0x800)
TOK_HEADER_SIZE = 64

HT_BITS = 19
HT_SIZE = 1 << HT_BITS  # 524,288 slots (~24.8% load for 129,794 merges)
HT_MASK = HT_SIZE - 1
FIB_MULT = 11400714819323198485  # 0x9E3779B97F4A7C15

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


# --- libggml-base.so ctypes binding for exact offline GGUF dequantization ---
TO_FLOAT_FN = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64)


class GgmlTypeTraits(ctypes.Structure):
    _fields_ = [
        ("type_name", ctypes.c_char_p),
        ("blck_size", ctypes.c_int64),
        ("blck_size_interleave", ctypes.c_int64),
        ("type_size", ctypes.c_size_t),
        ("is_quantized", ctypes.c_bool),
        ("to_float", TO_FLOAT_FN),
        ("from_float_ref", ctypes.c_void_p),
    ]


class GgmlDequantizer:
    def __init__(self, lib_path: str):
        self.lib = ctypes.CDLL(lib_path)
        self.lib.ggml_get_type_traits.argtypes = [ctypes.c_int]
        self.lib.ggml_get_type_traits.restype = ctypes.POINTER(GgmlTypeTraits)
        self._cache = {}

    def traits(self, ttype: int):
        if ttype not in self._cache:
            tr = self.lib.ggml_get_type_traits(ttype).contents
            self._cache[ttype] = (
                tr.type_name.decode("utf-8"),
                int(tr.blck_size),
                int(tr.type_size),
                bool(tr.is_quantized),
                tr.to_float,
            )
        return self._cache[ttype]

    def row_bytes(self, ttype: int, n_elems: int) -> int:
        _, blck, tsize, _, _ = self.traits(ttype)
        assert n_elems % blck == 0, f"n_elems={n_elems} not divisible by blck={blck}"
        return (n_elems // blck) * tsize

    def to_f32(self, raw: bytes, ttype: int, n_elems: int) -> np.ndarray:
        if ttype == 0:  # F32
            return np.frombuffer(raw, dtype="<f4", count=n_elems).copy()
        name, blck, tsize, _, fn = self.traits(ttype)
        expected = (n_elems // blck) * tsize
        assert len(raw) == expected, f"type {name}: len={len(raw)} != expected={expected}"
        out = np.empty(n_elems, dtype="<f4")
        fn(ctypes.c_char_p(raw), out.ctypes.data_as(ctypes.c_void_p), ctypes.c_int64(n_elems))
        return out


# --- Minimal GGUF v3 Reader ---
def _read_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")


def _read_val(f, vtype: int):
    if vtype == 0: return struct.unpack("<B", f.read(1))[0]
    if vtype == 1: return struct.unpack("<b", f.read(1))[0]
    if vtype == 2: return struct.unpack("<H", f.read(2))[0]
    if vtype == 3: return struct.unpack("<h", f.read(2))[0]
    if vtype == 4: return struct.unpack("<I", f.read(4))[0]
    if vtype == 5: return struct.unpack("<i", f.read(4))[0]
    if vtype == 6: return struct.unpack("<f", f.read(4))[0]
    if vtype == 7: return struct.unpack("<?", f.read(1))[0]
    if vtype == 8: return _read_str(f)
    if vtype == 9:
        atype = struct.unpack("<I", f.read(4))[0]
        alen = struct.unpack("<Q", f.read(8))[0]
        return [_read_val(f, atype) for _ in range(alen)]
    if vtype == 10: return struct.unpack("<Q", f.read(8))[0]
    if vtype == 11: return struct.unpack("<q", f.read(8))[0]
    if vtype == 12: return struct.unpack("<d", f.read(8))[0]
    raise ValueError(f"Unknown GGUF vtype {vtype}")


class GGUFReader:
    def __init__(self, path: str, deq: GgmlDequantizer):
        self.path = path
        self.deq = deq
        self.f = open(path, "rb")
        magic = self.f.read(4)
        assert magic == b"GGUF", f"Bad GGUF magic: {magic}"
        ver, n_tensors, n_kv = struct.unpack("<IQQ", self.f.read(20))
        self.meta = {}
        for _ in range(n_kv):
            k = _read_str(self.f)
            vt = struct.unpack("<I", self.f.read(4))[0]
            self.meta[k] = _read_val(self.f, vt)
        self.alignment = int(self.meta.get("general.alignment", 32))
        self.tensors = {}
        for _ in range(n_tensors):
            name = _read_str(self.f)
            ndims = struct.unpack("<I", self.f.read(4))[0]
            dims = struct.unpack(f"<{ndims}Q", self.f.read(8 * ndims))
            ttype = struct.unpack("<I", self.f.read(4))[0]
            offset = struct.unpack("<Q", self.f.read(8))[0]
            self.tensors[name] = (dims, ttype, offset)
        pos = self.f.tell()
        self.data_offset = (pos + self.alignment - 1) & ~(self.alignment - 1)

    def read_raw(self, name: str, byte_off: int = 0, n_bytes: int = -1) -> bytes:
        dims, ttype, off = self.tensors[name]
        if n_bytes < 0:
            n_elems = 1
            for d in dims:
                n_elems *= d
            n_bytes = self.deq.row_bytes(ttype, n_elems)
        self.f.seek(self.data_offset + off + byte_off)
        raw = self.f.read(n_bytes)
        assert len(raw) == n_bytes, f"Short read on {name}: {len(raw)} != {n_bytes}"
        return raw

    def read_f32(self, name: str) -> np.ndarray:
        dims, ttype, _ = self.tensors[name]
        n_elems = 1
        for d in dims:
            n_elems *= d
        raw = self.read_raw(name)
        arr = self.deq.to_f32(raw, ttype, n_elems)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values after dequantizing {name}!")
        if len(dims) == 2:
            return arr.reshape(dims[1], dims[0])
        elif len(dims) == 3:
            return arr.reshape(dims[2], dims[1], dims[0])
        return arr

    def read_f32_rows(self, name: str, r0: int, r1: int) -> np.ndarray:
        dims, ttype, _ = self.tensors[name]
        assert len(dims) == 2
        K = dims[0]
        rb = self.deq.row_bytes(ttype, K)
        raw = self.read_raw(name, r0 * rb, (r1 - r0) * rb)
        arr = self.deq.to_f32(raw, ttype, (r1 - r0) * K)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values in {name}[{r0}:{r1}]!")
        return arr.reshape(r1 - r0, K)

    def read_expert_f32(self, name: str, exp_id: int) -> np.ndarray:
        dims, ttype, _ = self.tensors[name]
        assert len(dims) == 3
        K, M, _ = dims
        eb = self.deq.row_bytes(ttype, K * M)
        raw = self.read_raw(name, exp_id * eb, eb)
        arr = self.deq.to_f32(raw, ttype, K * M)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values in {name}[exp={exp_id}]!")
        return arr.reshape(M, K)


# --- Quantizers (zero LUTs, verified finite) ---
def quantize_q4_0_rows(w: np.ndarray) -> bytes:
    """Row-wise Q4_0 matching engine/vk/shaders/vk_q4_gemm: [K/2 nibbles][K/32 fp16 scales]."""
    M, K = w.shape
    assert K % 32 == 0, f"K={K} not divisible by 32"
    nb = K // 32
    blocks = w.reshape(M, nb, 32)
    max_abs = np.max(np.abs(blocks), axis=2)
    scale_f16 = (max_abs / 7.0).astype(np.float16)
    if not np.all(np.isfinite(scale_f16)):
        raise ValueError("Non-finite Q4_0 fp16 scale!")
    scale_f32 = scale_f16.astype(np.float32)
    nonzero = scale_f32 > 0.0
    inv_scale = np.where(nonzero, 1.0 / np.where(nonzero, scale_f32, 1.0), 0.0)
    q = np.clip(np.rint(blocks * inv_scale[:, :, None]), -8, 7).astype(np.int16)
    q = np.where(max_abs[:, :, None] == 0.0, 0, q)
    nibble = ((q + 8) & 0xF).astype(np.uint8).reshape(M, K)
    packed_q = nibble[:, 0::2] | (nibble[:, 1::2] << 4)
    scales_u8 = scale_f16.astype("<f2").view(np.uint8).reshape(M, nb * 2)
    return np.concatenate([packed_q, scales_u8], axis=1).tobytes()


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
    # GGML Q4_0 stores elem j (0..15) in low nibble and elem j+16 (16..31) in high nibble.
    # Target layout packs adjacent pairs (2j, 2j+1) into byte j.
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


def quantize_q2_0_rows(w: np.ndarray) -> bytes:
    """
    Row-wise split Q2_0 (block=64, 18 B = 2.25 bpw, ZERO LUTs):
      [K/4 bytes packed 2-bit quants][K/64 fp16 scales]
    Symmetric 4-level mapping: q in {0, 1, 2, 3}, w ~= d * (q - 1.5).
    Uses Lloyd-Max / MSE-optimal alternating least squares (3 iterations)
    per 64-weight block starting from d0 = 0.65 * rms.
    """
    M, K = w.shape
    assert K % 64 == 0, f"K={K} not divisible by 64"
    nb = K // 64
    blocks = np.asarray(w, dtype=np.float32).reshape(M, nb, 64)
    if not np.all(np.isfinite(blocks)):
        raise ValueError("Non-finite F32 input in quantize_q2_0_rows!")
    d = np.sqrt(np.mean(blocks * blocks, axis=2)) * np.float32(0.65)
    for _ in range(3):
        nonzero = d > 0.0
        inv_d = np.where(nonzero, 1.0 / np.where(nonzero, d, 1.0), 0.0)
        qf = np.clip(np.rint(blocks * inv_d[:, :, None] + 1.5), 0.0, 3.0) - 1.5
        num = np.sum(blocks * qf, axis=2)
        den = np.sum(qf * qf, axis=2)
        d = np.where(den > 0.0, num / np.where(den > 0.0, den, 1.0), 0.0)
        d = np.maximum(d, 0.0)
    scale_f16 = d.astype(np.float16)
    if not np.all(np.isfinite(scale_f16)):
        raise ValueError("Non-finite Q2_0 fp16 scale!")
    scale_f32 = scale_f16.astype(np.float32)
    nonzero = scale_f32 > 0.0
    inv_scale = np.where(nonzero, 1.0 / np.where(nonzero, scale_f32, 1.0), 0.0)
    q = np.clip(np.rint(blocks * inv_scale[:, :, None] + 1.5), 0, 3).astype(np.uint8).reshape(M, K)
    packed = q[:, 0::4] | (q[:, 1::4] << 2) | (q[:, 2::4] << 4) | (q[:, 3::4] << 6)
    scales_u8 = scale_f16.astype("<f2").view(np.uint8).reshape(M, nb * 2)
    return np.concatenate([packed, scales_u8], axis=1).tobytes()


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


def pad_to(f, align: int) -> int:
    pos = f.tell()
    rem = pos % align
    if rem != 0:
        f.write(b"\x00" * (align - rem))
        pos += align - rem
    return pos


def write_f32_gpu(out, gpu_base: int, arr: np.ndarray) -> int:
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite F32 tensor in write_f32_gpu!")
    off = pad_to(out, 64)
    out.write(arr.astype("<f4").tobytes())
    return (off - gpu_base) // 4


def write_q4_gpu(out, gpu_base: int, gguf: GGUFReader, name: str, chunk_rows: int = 2048) -> int:
    off = pad_to(out, 64)
    dims, _, _ = gguf.tensors[name]
    _, M = dims[0], dims[1]
    for r0 in range(0, M, chunk_rows):
        r1 = min(r0 + chunk_rows, M)
        w = gguf.read_f32_rows(name, r0, r1)
        out.write(quantize_q4_0_rows(w))
    return (off - gpu_base) // 4


def write_q4_concat_gpu(out, gpu_base: int, gguf: GGUFReader, names: list, chunk_rows: int = 2048) -> int:
    off = pad_to(out, 64)
    for name in names:
        dims, _, _ = gguf.tensors[name]
        _, M = dims[0], dims[1]
        for r0 in range(0, M, chunk_rows):
            r1 = min(r0 + chunk_rows, M)
            w = gguf.read_f32_rows(name, r0, r1)
            out.write(quantize_q4_0_rows(w))
    return (off - gpu_base) // 4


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

    tmp_path = args.out + ".tmp"
    layer_descs = []

    with open(tmp_path, "wb") as out:
        # Reserve Header (256 B) + LayerDesc[28] (1792 B = 0x700) -> ends at 0x800
        off_layer_table = HEADER_SIZE
        out.write(b"\x00" * (HEADER_SIZE + N_LAYERS * LAYER_DESC_SIZE))
        assert out.tell() == 0x800, f"Expected 0x800, got 0x{out.tell():x}"

        # --- 1. Tokenizer section (aligned to 0x1000, <8Q header compatible with engine/core/tokenizer.asm & graphs/inkling2/main.asm) ---
        off_tokenizer = pad_to(out, 4096)
        assert off_tokenizer == 0x1000
        b2u = bytes_to_unicode()
        u2b = {v: k for k, v in b2u.items()}

        tok_bytes = bytearray()
        tok_offs = np.zeros(VOCAB_SIZE + 1, dtype="<u4")
        str_to_id = {}
        byte_to_tok = np.zeros(256, dtype="<u4")
        seen_bytes = set()

        for tid, (s, tt) in enumerate(zip(tokens, token_types)):
            str_to_id[s] = tid
            if tt == 3 or (s.startswith("<|") and s.endswith("|>")):
                b = s.encode("utf-8")
            else:
                raw_b = bytearray()
                for ch in s:
                    if ch in u2b:
                        raw_b.append(u2b[ch])
                    else:
                        raw_b.extend(ch.encode("utf-8"))
                b = bytes(raw_b)
                if len(b) == 1 and len(s) == 1 and s in u2b:
                    byte_to_tok[b[0]] = tid
                    seen_bytes.add(b[0])
            tok_offs[tid] = len(tok_bytes)
            tok_bytes.extend(b)
        tok_offs[VOCAB_SIZE] = len(tok_bytes)
        assert len(seen_bytes) == 256, f"Only {len(seen_bytes)}/256 single-byte tokens mapped!"

        ht = np.zeros((HT_SIZE, 4), dtype="<u4")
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
        off_tok_offs = pad_to(out, 64)
        out.write(tok_offs.tobytes())
        off_tok_bytes = pad_to(out, 64)
        out.write(bytes(tok_bytes))
        off_b2t = pad_to(out, 64)
        out.write(byte_to_tok.tobytes())
        off_ht = pad_to(out, 64)
        out.write(ht.tobytes())
        end_tok = out.tell()

        out.seek(off_tokenizer)
        out.write(
            struct.pack(
                "<8Q",
                off_tok_offs - off_tokenizer,
                off_tok_bytes - off_tokenizer,
                off_b2t - off_tokenizer,
                off_ht - off_tokenizer,
                len(tok_bytes),
                n_merges_ok,
                HT_SIZE,
                VOCAB_SIZE,
            )
        )
        out.seek(end_tok)
        print(
            f"[export_minicpm5] tokenizer written at 0x{off_tokenizer:x} ({n_merges_ok}/{len(merges)} merges, "
            f"HT=2^{HT_BITS}, {(end_tok - off_tokenizer) / 1024**2:.2f} MiB) [{time.monotonic()-t0:.1f}s]",
            flush=True,
        )

        # --- 2. Contiguous GPU-resident weights_buf (4096B aligned) ---
        off_weights_gpu = pad_to(out, 4096)

        w_output_norm_w = write_f32_gpu(out, off_weights_gpu, gguf.read_f32("output_norm.weight"))
        w_output_w      = write_q4_gpu(out, off_weights_gpu, gguf, "output.weight", chunk_rows=4096)
        print(
            f"[export_minicpm5] global weights written: w_output_norm_w={w_output_norm_w}, "
            f"w_output_w={w_output_w} [{time.monotonic()-t0:.1f}s]",
            flush=True,
        )

        for l in range(N_LAYERS):
            p = f"blk.{l}"
            is_moe = 1 if l >= 1 else 0

            w_attn_norm = write_f32_gpu(out, off_weights_gpu, gguf.read_f32(f"{p}.attn_norm.weight"))
            # Fused Q[4096] + K[256] + V[256] + Gate[4096] = 8704 x 2048 in Q4_0
            w_qkvg = write_q4_concat_gpu(
                out,
                off_weights_gpu,
                gguf,
                [
                    f"{p}.attn_q.weight",
                    f"{p}.attn_k.weight",
                    f"{p}.attn_v.weight",
                    f"{p}.attn_gate.weight",
                ],
            )
            w_o        = write_q4_gpu(out, off_weights_gpu, gguf, f"{p}.attn_output.weight")
            w_ffn_norm = write_f32_gpu(out, off_weights_gpu, gguf.read_f32(f"{p}.ffn_norm.weight"))

            if is_moe == 0:
                # Layer 0: Dense FFN (fused gate[8192] + up[8192] = 16384 x 2048, down 2048 x 8192)
                w_dense_gu   = write_q4_concat_gpu(
                    out, off_weights_gpu, gguf, [f"{p}.ffn_gate.weight", f"{p}.ffn_up.weight"]
                )
                w_dense_down = write_q4_gpu(out, off_weights_gpu, gguf, f"{p}.ffn_down.weight")
                w_router     = 0
                w_router_b   = 0
                w_sh_gu      = 0
                w_sh_down    = 0
            else:
                # Layers 1..27: MoE router (F32) + bias (F32) + shared expert (Q4_0)
                w_dense_gu   = 0
                w_dense_down = 0
                w_router     = write_f32_gpu(out, off_weights_gpu, gguf.read_f32(f"{p}.ffn_gate_inp.weight"))
                w_router_b   = write_f32_gpu(out, off_weights_gpu, gguf.read_f32(f"{p}.exp_probs_b.bias"))
                w_sh_gu      = write_q4_concat_gpu(
                    out, off_weights_gpu, gguf, [f"{p}.ffn_gate_shexp.weight", f"{p}.ffn_up_shexp.weight"]
                )
                w_sh_down    = write_q4_gpu(out, off_weights_gpu, gguf, f"{p}.ffn_down_shexp.weight")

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

        end_weights_gpu = pad_to(out, 64)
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
                g_q4 = export_expert_q4_0(gguf, g_name, e)  # 512 * 1152 = 589,824 B
                u_q4 = export_expert_q4_0(gguf, u_name, e)  # 512 * 1152 = 589,824 B
                assert len(g_q4) + len(u_q4) == EXPERT_GATE_UP_BYTES
                out.write(g_q4)
                out.write(u_q4)

                dn_q4 = export_expert_q4_0(gguf, d_name, e)  # 2048 * 288 = 589,824 B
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

    os.replace(tmp_path, args.out)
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
