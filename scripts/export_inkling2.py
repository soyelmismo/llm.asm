#!/usr/bin/env python3
"""
export_inkling2.py — Offline GGUF -> .ik2bin v1 exporter for graphs/inkling2/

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
import ctypes
import os
import struct
import sys
import time
import numpy as np

IK2_MAGIC = 0x42324B49  # "IK2B"
IK2_VERSION = 1
HEADER_SIZE = 256
LAYER_DESC_SIZE = 160   # 40 * uint32 (256 + 24*160 = 4096 exact!)
TOK_HEADER_SIZE = 64

HT_BITS = 20
HT_SIZE = 1 << HT_BITS
HT_MASK = HT_SIZE - 1
FIB_MULT = 11400714819323198485  # 0x9E3779B97F4A7C15

EXPERT_GATE_UP_BYTES = 2304 * (2304 // 64) * 18   # 1,492,992 B
EXPERT_DOWN_BYTES    = 2304 * (1152 // 64) * 18   #   746,496 B
EXPERT_STRIDE_BYTES  = EXPERT_GATE_UP_BYTES + EXPERT_DOWN_BYTES  # 2,239,488 B

FLAG_LOOP_CTRL_Q4 = 1 << 0
FLAG_EMBD_BF16    = 1 << 1
FLAG_KV_Q4_DEF    = 1 << 2

LFLAG_IS_FULL        = 1 << 0
LFLAG_IS_CORE        = 1 << 1
LFLAG_HAS_ATTN_RES_Q = 1 << 2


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
            # GGUF dims=(ne0=K, ne1=M) -> NumPy row-major (M, K)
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


def quantize_q2_0_rows(w: np.ndarray) -> bytes:
    """
    Row-wise split Q2_0 (block=64, 18 B = 2.25 bpw, ZERO LUTs):
      [K/4 bytes packed 2-bit quants][K/64 fp16 scales]
    Symmetric 4-level mapping: q in {0, 1, 2, 3}, w ~= d * (q - 1.5).
    """
    M, K = w.shape
    assert K % 64 == 0, f"K={K} not divisible by 64"
    nb = K // 64
    blocks = w.reshape(M, nb, 64)
    max_abs = np.max(np.abs(blocks), axis=2)
    scale_f16 = (max_abs / 1.5).astype(np.float16)
    if not np.all(np.isfinite(scale_f16)):
        raise ValueError("Non-finite Q2_0 fp16 scale!")
    scale_f32 = scale_f16.astype(np.float32)
    nonzero = scale_f32 > 0.0
    inv_scale = np.where(nonzero, 1.0 / np.where(nonzero, scale_f32, 1.0), 0.0)
    q = np.clip(np.rint(blocks * inv_scale[:, :, None] + 1.5), 0, 3).astype(np.uint8).reshape(M, K)
    packed = q[:, 0::4] | (q[:, 1::4] << 2) | (q[:, 2::4] << 4) | (q[:, 3::4] << 6)
    scales_u8 = scale_f16.astype("<f2").view(np.uint8).reshape(M, nb * 2)
    return np.concatenate([packed, scales_u8], axis=1).tobytes()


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

    tmp_path = args.out + ".tmp"
    layer_descs = []

    with open(tmp_path, "wb") as out:
        # Reserve Header (256 B) + LayerDesc[24] (3840 B) = 4096 B
        off_layer_table = HEADER_SIZE
        out.write(b"\x00" * (HEADER_SIZE + n_phys_layers * LAYER_DESC_SIZE))
        assert out.tell() == 4096

        # --- 1. Tokenizer section (GPT-2 byte-level BPE, compatible with engine/core/tokenizer.asm & export_gemma4.py) ---
        off_tok = pad_to(out, 64)
        b2u = bytes_to_unicode()
        u2b = {v: k for k, v in b2u.items()}

        tok_bytes = bytearray()
        tok_offs = np.zeros(vocab_unpadded + 1, dtype="<u4")
        str_to_id = {}
        byte_to_tok = np.zeros(256, dtype="<u4")

        for tid, s in enumerate(tokens):
            str_to_id[s] = tid
            if s.startswith("<|") and s.endswith("|>"):
                b = s.encode("utf-8")
            else:
                # Decode GPT-2 byte-level unicode characters back to raw bytes
                raw_b = bytearray()
                for ch in s:
                    if ch in u2b:
                        raw_b.append(u2b[ch])
                    else:
                        raw_b.extend(ch.encode("utf-8"))
                b = bytes(raw_b)
                if len(b) == 1 and len(s) == 1 and s in u2b:
                    byte_to_tok[b[0]] = tid
            tok_offs[tid] = len(tok_bytes)
            tok_bytes.extend(b)
        tok_offs[vocab_unpadded] = len(tok_bytes)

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
                vocab_unpadded,
            )
        )
        out.seek(end_tok)
        print(
            f"[export_inkling2] tokenizer written at 0x{off_tok:x} ({n_merges_ok}/{len(merges)} merges, "
            f"{(end_tok - off_tok) / 1024**2:.2f} MiB) [{time.monotonic()-t0:.1f}s]",
            flush=True,
        )

        # --- 2. Contiguous GPU-resident weights_buf (4096B aligned) ---
        off_weights_gpu = pad_to(out, 4096)

        w_tok_embd_norm = write_f32_gpu(out, off_weights_gpu, gguf.read_f32("token_embd_norm.weight"))
        w_output_norm   = write_f32_gpu(out, off_weights_gpu, gguf.read_f32("output_norm.weight"))
        w_output_res_q  = write_f32_gpu(out, off_weights_gpu, gguf.read_f32("output_res_query.weight"))
        w_output        = write_q4_gpu(out, off_weights_gpu, gguf, "output.weight", chunk_rows=4096)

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

            w_attn_q    = write_q4_gpu(out, off_weights_gpu, gguf, f"{p}.attn_q.weight")
            w_attn_k    = write_q4_gpu(out, off_weights_gpu, gguf, f"{p}.attn_k.weight")
            w_attn_v    = write_q4_gpu(out, off_weights_gpu, gguf, f"{p}.attn_v.weight")
            w_attn_gate = write_q4_gpu(out, off_weights_gpu, gguf, f"{p}.attn_gate.weight")
            w_attn_out  = write_q4_gpu(out, off_weights_gpu, gguf, f"{p}.attn_output.weight")

            w_attn_rel  = write_q4_gpu(out, off_weights_gpu, gguf, f"{p}.attn_rel.weight")
            w_rel_bias  = write_f32_gpu(out, off_weights_gpu, gguf.read_f32(f"{p}.attn_rel_bias.weight"))
            w_rel_clip  = write_f32_gpu(out, off_weights_gpu, gguf.read_f32(f"{p}.attn_rel_clip.weight"))
            w_q_clip    = write_f32_gpu(out, off_weights_gpu, gguf.read_f32(f"{p}.attn_q_clip.weight"))
            w_sink_proj = write_f32_gpu(out, off_weights_gpu, gguf.read_f32(f"{p}.attn_sink_proj.weight"))

            w_k_conv        = write_f32_gpu(out, off_weights_gpu, gguf.read_f32(f"{p}.attn_k_conv.weight"))
            w_v_conv        = write_f32_gpu(out, off_weights_gpu, gguf.read_f32(f"{p}.attn_v_conv.weight"))
            w_attn_post_c   = write_f32_gpu(out, off_weights_gpu, gguf.read_f32(f"{p}.attn_post_conv.weight"))
            w_ffn_post_c    = write_f32_gpu(out, off_weights_gpu, gguf.read_f32(f"{p}.ffn_post_conv.weight"))

            if is_full:
                w_attn_norm   = 0
                w_q_inp_norm  = write_f32_gpu(out, off_weights_gpu, gguf.read_f32(f"{p}.attn_q_inp_norm.weight"))
                w_k_inp_norm  = write_f32_gpu(out, off_weights_gpu, gguf.read_f32(f"{p}.attn_k_inp_norm.weight"))
                w_v_inp_norm  = write_f32_gpu(out, off_weights_gpu, gguf.read_f32(f"{p}.attn_v_inp_norm.weight"))
                w_k_conv_proj = write_f32_gpu(out, off_weights_gpu, gguf.read_f32(f"{p}.attn_k_conv_proj.weight"))
                w_v_conv_proj = write_f32_gpu(out, off_weights_gpu, gguf.read_f32(f"{p}.attn_v_conv_proj.weight"))
            else:
                w_attn_norm   = write_f32_gpu(out, off_weights_gpu, gguf.read_f32(f"{p}.attn_norm.weight"))
                w_q_inp_norm  = 0
                w_k_inp_norm  = 0
                w_v_inp_norm  = 0
                w_k_conv_proj = 0
                w_v_conv_proj = 0

            w_attn_res_q = (
                write_f32_gpu(out, off_weights_gpu, gguf.read_f32(f"{p}.attn_res_query.weight"))
                if has_attn_res_q
                else 0
            )
            w_ffn_norm   = write_f32_gpu(out, off_weights_gpu, gguf.read_f32(f"{p}.ffn_norm.weight"))
            w_ffn_res_q  = write_f32_gpu(out, off_weights_gpu, gguf.read_f32(f"{p}.ffn_res_query.weight"))
            w_router_w   = write_f32_gpu(out, off_weights_gpu, gguf.read_f32(f"{p}.ffn_gate_inp.weight"))
            w_router_b   = write_f32_gpu(out, off_weights_gpu, gguf.read_f32(f"{p}.exp_probs_b.bias"))

            if is_core:
                w_loop_msg_q = write_f32_gpu(out, off_weights_gpu, gguf.read_f32(f"{p}.loop_msg_query.weight"))
                if use_loop_q4:
                    w_q_down   = write_q4_gpu(out, off_weights_gpu, gguf, f"{p}.loop_q_ctrl_down.weight")
                    w_q_fg     = write_q4_concat_gpu(out, off_weights_gpu, gguf, [f"{p}.loop_q_ctrl_forget.weight", f"{p}.loop_q_ctrl_gain.weight"])
                    w_k_down   = write_q4_gpu(out, off_weights_gpu, gguf, f"{p}.loop_k_ctrl_down.weight")
                    w_k_fg     = write_q4_concat_gpu(out, off_weights_gpu, gguf, [f"{p}.loop_k_ctrl_forget.weight", f"{p}.loop_k_ctrl_gain.weight"])
                    w_v_down   = write_q4_gpu(out, off_weights_gpu, gguf, f"{p}.loop_v_ctrl_down.weight")
                    w_v_fg     = write_q4_concat_gpu(out, off_weights_gpu, gguf, [f"{p}.loop_v_ctrl_forget.weight", f"{p}.loop_v_ctrl_gain.weight"])
                    w_ffn_down = write_q4_gpu(out, off_weights_gpu, gguf, f"{p}.loop_ffn_ctrl_down.weight")
                    w_ffn_fg   = write_q4_concat_gpu(out, off_weights_gpu, gguf, [f"{p}.loop_ffn_ctrl_forget.weight", f"{p}.loop_ffn_ctrl_gain.weight"])
                else:
                    w_q_down   = write_f32_gpu(out, off_weights_gpu, gguf.read_f32(f"{p}.loop_q_ctrl_down.weight"))
                    w_q_fg     = write_f32_gpu(out, off_weights_gpu, np.concatenate([gguf.read_f32(f"{p}.loop_q_ctrl_forget.weight"), gguf.read_f32(f"{p}.loop_q_ctrl_gain.weight")], axis=0))
                    w_k_down   = write_f32_gpu(out, off_weights_gpu, gguf.read_f32(f"{p}.loop_k_ctrl_down.weight"))
                    w_k_fg     = write_f32_gpu(out, off_weights_gpu, np.concatenate([gguf.read_f32(f"{p}.loop_k_ctrl_forget.weight"), gguf.read_f32(f"{p}.loop_k_ctrl_gain.weight")], axis=0))
                    w_v_down   = write_f32_gpu(out, off_weights_gpu, gguf.read_f32(f"{p}.loop_v_ctrl_down.weight"))
                    w_v_fg     = write_f32_gpu(out, off_weights_gpu, np.concatenate([gguf.read_f32(f"{p}.loop_v_ctrl_forget.weight"), gguf.read_f32(f"{p}.loop_v_ctrl_gain.weight")], axis=0))
                    w_ffn_down = write_f32_gpu(out, off_weights_gpu, gguf.read_f32(f"{p}.loop_ffn_ctrl_down.weight"))
                    w_ffn_fg   = write_f32_gpu(out, off_weights_gpu, np.concatenate([gguf.read_f32(f"{p}.loop_ffn_ctrl_forget.weight"), gguf.read_f32(f"{p}.loop_ffn_ctrl_gain.weight")], axis=0))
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

        end_weights_gpu = pad_to(out, 64)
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
            # Check NaN/Inf in BF16 (exp == 0xFF)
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

    os.replace(tmp_path, args.out)
    dt = time.monotonic() - t0
    print(
        f"[export_inkling2] SUCCESS: {args.out} ({total_file_bytes:,d} B = "
        f"{total_file_bytes / 1024**3:.4f} GiB) in {dt:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
