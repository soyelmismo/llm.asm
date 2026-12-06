#!/usr/bin/env python3
"""
export_qwen4.py — Offline LookAtMyQuant (qwen4-packed-1 / qwen4-packed-1-split) -> .qw4bin v1 exporter
for models/qwen4-35b-a3b/ in llm-asm.

Converts `shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB` (in `models/qwen4-35b-a3b/hf/`)
into a flat, 4096B-aligned binary (`qwen4-35b-a3b.qw4bin`) for the pure x86-64 NASM + Vulkan 1.3 engine:
  - Header (256 B) + LayerDesc[40] (96 B/layer = 3,840 B) = 4,096 B exact (0x0000..0x1000)
  - Tokenizer (4096B aligned at 0x1000): 64 B <8Q header + tok_offs + tok_bytes + byte_to_tok[256]
      + Fibonacci HT (2^20 = 1,048,576 slots), compatible with engine/core/tokenizer.asm (tok_encode_bpe_v2)
  - weights_gpu (4096B aligned): contiguous GPU-resident DEVICE_LOCAL weights
      * Q4_0 row-wise (block=32, 18 B/block = 4.5 bpw, [K/2 nibbles][K/32 fp16 scales],
        identical to mc5bin & vk_q4_gemm.comp):
          - lm_head [248320, 2048]
          - 40 layers: attn_hc.{down,up}, mlp_hc.{down,up}, shared_expert.{gate+up,down}
          - 30 GDN layers: linear_attn.{in_proj_qkv, in_proj_z, out_proj}
          - 10 Full-Attn layers: self_attn.{q_proj, k_proj, v_proj, o_proj}
          - Layer 1 PLE: ple.{key_proj, value_proj}
      * FP32 steering & small weights:
          - final_mixer.{hc_norm, input_mix_weight_down, input_mix_weight_up}
          - 40 layers: {attn,mlp}_hc.{hc_norm, block_inject_weight}, shared_expert_gate,
            BOTH routers (stock & fast, [256, 2048] FP32 each)
          - 30 GDN layers: in_proj_a, in_proj_b, conv1d [8192, 4], A_log, dt_bias, norm
          - 10 Full-Attn layers: q_norm, k_norm, indexer.{index_qk_proj, q_layernorm, k_layernorm}
          - Layer 1 PLE: norm_key, norm_query, norm_conv, conv1d [8192, 4]
  - ple_ngram_meta (4096B aligned): hash params (layer_multipliers, ngram_heads_vocab_sizes,
      ngram_heads_offsets), bucket table (byte_offset, nbytes, rows, row_bytes, fmt_id, has_mean),
      bucket_s_in [n_buckets, 128], bucket_mean [n_buckets, 128], and all FP32 LUTs for zero-copy
      pread on hf/ple_ngram.bin + mmap on hf/ple_ngram_index.bin (without duplicating 6.88 GB!).
  - ram_mask (4096B aligned): uint8[40, 256] (10,240 B) from split.ram_mask for STRATA warmup.
  - token_embd (4096B aligned): [248320, 2048] in Q4_0 (286,064,640 B = 272.81 MiB, CPU RAM mmap).
  - moe_experts (4096B aligned): 40 * 256 = 10,240 experts in Q2_0 row-wise split
      * block=64, 18 B/block = 2.25 bpw, [K/4 packed 2b][K/64 fp16 scales], w = d * (q - 1.5)
      * gate_up [1024, 2048] = 589,824 B + down [2048, 512] = 294,912 B = 884,736 B/expert
      * Total: 10,240 * 884,736 = 9,059,696,640 B = 8.4375 GiB (100% compatible with
        vk_moe_ffn.comp MOE_MODE==1 & engine/cpu/moe_offload.asm).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import mmap
import os
from concurrent.futures import ThreadPoolExecutor
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_SCRIPTS_DIR = str(Path(__file__).resolve().parents[2] / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from export_common import (
    align64,
    atomic_output,
    build_tokenizer_blob,
    pad64,
    pad_to,
    quantize_q2_0_rows,
    quantize_q4_0_rows,
    write_f32,
)

# ---------------------------------------------------------------------------
# Format constants (synchronized byte-for-byte with qw4_constants.inc)
# ---------------------------------------------------------------------------

QW4_MAGIC = 0x42345751  # "QW4B"
QW4_VERSION = 1
QW4_PLE_META_MAGIC = 0x4C503451  # "Q4PL"
QW4_PLE_META_VERSION = 1

HEADER_SIZE = 256
LAYER_DESC_SIZE = 96    # 24 * uint32; 256 + 40 * 96 = 4096 exact!
OFF_LAYER_TABLE = 256
OFF_TOKENIZER_ALIGN = 4096

HT_BITS = 20  # 1,048,576 slots (~24% load for 248K vocab)

N_LAYERS = 40
HIDDEN_SIZE = 2048
HC_COUNT = 4
HC_LOWRANK = 256
VOCAB_SIZE = 248320
N_EXPERTS = 256
TOP_K = 8
MOE_FF = 512
FULL_HQ = 16
FULL_HKV = 2
FULL_HD = 256
GDN_HK = 16
GDN_HV = 32
GDN_HD = 128
PLE_LAYER_IDX = 1  # 0-based index (ple_layer_ids = [2] is 1-based)
EOS_ID = 248044

RMS_EPS = 1e-6
ROPE_THETA = 10_000_000.0
PARTIAL_ROTARY_FACTOR = 0.25
KQ_SCALE = 1.0 / math.sqrt(float(FULL_HD))  # 0.0625

# Q4_0 (block=32, 18 B/block) row sizes
Q4_ROW_BYTES_2048 = (2048 // 32) * 18  # 1152 B
TOKEN_EMBD_Q4_BYTES = VOCAB_SIZE * Q4_ROW_BYTES_2048  # 286,064,640 B (~272.81 MiB)

# Q2_0 (block=64, 18 B/block) expert sizes
EXPERT_GATE_UP_BYTES = (2 * MOE_FF) * (HIDDEN_SIZE // 64) * 18  # 1024 * 576 = 589,824 B
EXPERT_DOWN_BYTES = HIDDEN_SIZE * (MOE_FF // 64) * 18           # 2048 * 144 = 294,912 B
EXPERT_STRIDE_BYTES = EXPERT_GATE_UP_BYTES + EXPERT_DOWN_BYTES  # 884,736 B

HFLAG_HAS_SPLIT_ROUTERS = 1 << 0
HFLAG_HAS_RAM_MASK = 1 << 1
HFLAG_HAS_PLE_META = 1 << 2
HFLAG_EMBD_Q4_0 = 1 << 3
HFLAG_EXPERTS_Q2_0 = 1 << 4

LFLAG_IS_FULL = 1 << 0
LFLAG_HAS_PLE = 1 << 1

FMT_TO_ID = {
    "rtr1": 0, "rtr2": 1, "rtr3": 2, "rtr4": 3,
    "lm4": 4, "lm5": 5, "lm6": 6, "lm8": 7,
    "nvfp4r": 8, "fp16": 9, "mean": 10, "zero": 11,
}
ID_TO_FMT = {v: k for k, v in FMT_TO_ID.items()}

E2M1_NP = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)

_E4M3_NP: np.ndarray | None = None
_H16_NP: np.ndarray | None = None


# ---------------------------------------------------------------------------
# Pure-Python + NumPy Safetensors reader (zero dependency on `safetensors`/`torch`)
# ---------------------------------------------------------------------------

_ST_DTYPE_MAP: dict[str, np.dtype] = {
    "F32": np.dtype("<f4"),
    "F16": np.dtype("<f2"),
    "F64": np.dtype("<f8"),
    "I64": np.dtype("<i8"),
    "I32": np.dtype("<i4"),
    "I16": np.dtype("<i2"),
    "I8": np.dtype("i1"),
    "U64": np.dtype("<u8"),
    "U32": np.dtype("<u4"),
    "U16": np.dtype("<u2"),
    "U8": np.dtype("u1"),
    "BOOL": np.dtype("?"),
}


class SafetensorsFile:
    """Minimal zero-dependency mmap safetensors reader supporting BF16, F16, F32, I/U8..64."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        self._fd = os.open(self.path, os.O_RDONLY)
        self._size = os.fstat(self._fd).st_size
        self._mm = mmap.mmap(self._fd, self._size, access=mmap.ACCESS_READ)
        hlen = struct.unpack_from("<Q", self._mm, 0)[0]
        self._data_base = 8 + hlen
        raw_hdr = json.loads(self._mm[8 : 8 + hlen].decode("utf-8"))
        self.metadata = raw_hdr.pop("__metadata__", {})
        self.header: dict[str, dict[str, Any]] = raw_hdr

    def __contains__(self, key: str) -> bool:
        return key in self.header

    def keys(self):
        return self.header.keys()

    def info(self, key: str) -> dict[str, Any]:
        return self.header[key]

    def get(self, key: str, *, as_f32: bool = False) -> np.ndarray:
        """Read tensor `key` as a NumPy array (BF16 is always decoded to float32)."""
        meta = self.header[key]
        dt_str = meta["dtype"]
        shape = tuple(meta["shape"])
        s0, s1 = meta["data_offsets"]
        off = self._data_base + s0
        nbytes = s1 - s0
        if dt_str == "BF16":
            u16 = np.frombuffer(self._mm, dtype="<u2", count=nbytes // 2, offset=off)
            arr = (u16.astype(np.uint32) << np.uint32(16)).view(np.float32).reshape(shape)
            return arr
        dt = _ST_DTYPE_MAP[dt_str]
        arr = np.frombuffer(self._mm, dtype=dt, count=nbytes // dt.itemsize, offset=off).reshape(shape)
        if as_f32 and arr.dtype != np.float32:
            return arr.astype(np.float32)
        return arr.copy()

    def get_optional(self, key: str, *, as_f32: bool = False) -> np.ndarray | None:
        if key not in self.header:
            return None
        return self.get(key, as_f32=as_f32)

    def close(self) -> None:
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None
        if getattr(self, "_fd", None) is not None:
            os.close(self._fd)
            self._fd = None

    def __enter__(self) -> "SafetensorsFile":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


# ---------------------------------------------------------------------------
# LookAtMyQuant Dequantization Codecs (100% exact pure NumPy)
# ---------------------------------------------------------------------------

def e4m3_table_np() -> np.ndarray:
    """float32[256] FP8 E4M3 lookup table (0x7F / 0xFF NaN -> 0.0)."""
    global _E4M3_NP
    if _E4M3_NP is None:
        t = np.zeros(256, dtype=np.float32)
        for b in range(256):
            sign = -1.0 if (b & 0x80) else 1.0
            exp, mant = (b >> 3) & 0xF, b & 0x7
            if exp == 15 and mant == 7:
                t[b] = 0.0
            elif exp == 0:
                t[b] = sign * (mant / 8.0) * (2.0 ** -6)
            else:
                t[b] = sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
        _E4M3_NP = t
    return _E4M3_NP


def h16_matrix_np() -> np.ndarray:
    """Normalized 16x16 Sylvester Hadamard matrix (float32, 1/4 scaled)."""
    global _H16_NP
    if _H16_NP is None:
        H = np.ones((1, 1), dtype=np.float32)
        while H.shape[0] < 16:
            H = np.block([[H, H], [H, -H]])
        _H16_NP = (H * np.float32(0.25)).astype(np.float32)
    return _H16_NP


def unpack_signs_np(packed: np.ndarray, n: int | None = None) -> np.ndarray:
    """Unpack bit-packed +/-1 sign array uint8[..., n//8] -> float32[..., n]."""
    bits = np.unpackbits(np.asarray(packed, dtype=np.uint8), axis=-1, bitorder="little")
    if n is not None:
        bits = bits[..., :n]
    return np.where(bits > 0, np.float32(1.0), np.float32(-1.0))


def fwht_pow2_np(x: np.ndarray) -> np.ndarray:
    """Normalized Sylvester Walsh-Hadamard transform (1/sqrt(n)) along last axis."""
    y = np.array(x, dtype=np.float32, copy=True, order='C')
    n = y.shape[-1]
    orig = y.shape
    assert n > 0 and (n & (n - 1)) == 0, f"FWHT requires power-of-2 last dim, got {n}"
    h = 1
    while h < n:
        yv = y.reshape(-1, n // (2 * h), 2, h)
        a = yv[:, :, 0, :].copy()
        b = yv[:, :, 1, :]
        np.add(a, b, out=yv[:, :, 0, :])
        np.subtract(a, b, out=yv[:, :, 1, :])
        h <<= 1
    y *= np.float32(1.0 / math.sqrt(n))
    return y.reshape(orig)


def unpack_lm_codes_np(packed: np.ndarray, n: int, bits: int) -> np.ndarray:
    """Unpack Lloyd-Max codes [..., *] -> [..., n] int64 (bits in {4, 5, 6, 8})."""
    if bits == 8:
        return np.asarray(packed, dtype=np.uint8).astype(np.int64)
    if bits == 6:
        orig_shape = packed.shape[:-1]
        t = np.asarray(packed, dtype=np.uint8).astype(np.int64).reshape(*orig_shape, n // 4, 3)
        v = t[..., 0] | (t[..., 1] << 8) | (t[..., 2] << 16)
        idx = np.stack([v & 63, (v >> 6) & 63, (v >> 12) & 63, (v >> 18) & 63], axis=-1)
        return idx.reshape(*orig_shape, n)
    if bits == 4:
        orig_shape = packed.shape[:-1]
        p = np.asarray(packed, dtype=np.uint8).astype(np.int64)
        idx = np.stack([p & 15, (p >> 4) & 15], axis=-1)
        return idx.reshape(*orig_shape, n)
    if bits == 5:
        arr = np.ascontiguousarray(packed)
        if arr.dtype != np.uint32:
            arr = arr.view(np.uint32)
        u = arr.astype(np.uint64)
        orig_shape = u.shape[:-1]
        u = np.concatenate([u, np.zeros((*orig_shape, 1), dtype=np.uint64)], axis=-1)
        bp = np.arange(n, dtype=np.int64) * 5
        wi, off = bp >> 5, bp & 31
        pair = u[..., wi] | (u[..., wi + 1] << np.uint64(32))
        return ((pair >> off.astype(np.uint64)) & np.uint64(31)).astype(np.int64)
    raise ValueError(f"Unsupported lm bits={bits}")


def decode_trellis_np(
    packed_i32: np.ndarray,
    scales_f16: np.ndarray,
    lut_f32: np.ndarray,
    n: int,
    k: int,
) -> np.ndarray:
    """Decode packed row-wise rtr1..rtr4 trellis -> float32 [..., n] in rotated basis."""
    u = np.ascontiguousarray(packed_i32).view(np.uint32).astype(np.uint64)
    u = np.concatenate([u, np.zeros((*u.shape[:-1], 1), dtype=np.uint64)], axis=-1)
    bp = (n - 1 - np.arange(n, dtype=np.int64)) * k
    wi, off = bp >> 5, bp & 31
    pair = u[..., wi] | (u[..., wi + 1] << np.uint64(32))
    states = ((pair >> off.astype(np.uint64)) & np.uint64(4095)).astype(np.int64)
    W = np.asarray(lut_f32, dtype=np.float32)[states]
    return W * np.asarray(scales_f16, dtype=np.float32)[..., None]


def decode_lm_np(
    packed: np.ndarray,
    scales_f16: np.ndarray,
    lut_f32: np.ndarray,
    n: int,
    bits: int,
) -> np.ndarray:
    """Decode packed row-wise lm4/lm5/lm6/lm8 -> float32 [..., n] in rotated basis."""
    idx = unpack_lm_codes_np(packed, n, bits)
    return np.asarray(lut_f32, dtype=np.float32)[idx] * np.asarray(scales_f16, dtype=np.float32)[..., None]


def decode_nvfp4r_np(
    codes: np.ndarray,
    block_scales: np.ndarray,
    outer: np.ndarray | float,
    s_blk: np.ndarray,
) -> np.ndarray:
    """Decode NVFP4R (E2M1 + E4M3 + outer + block-16 H_16 * s_blk) -> effective float32 [m, n].

    Forward pass computes:
        xr_blk = (x_blk * s_blk) @ H16.T
        y = xr @ W_nv.T
    Therefore:
        W_eff_blk = (W_nv_blk @ H16) * s_blk
    """
    e4m3 = e4m3_table_np()
    c = np.asarray(codes, dtype=np.uint8)
    m = c.shape[0]
    n = c.shape[1] * 2
    lo = E2M1_NP[c & 0x0F]
    hi = E2M1_NP[c >> 4]
    vals = np.stack([lo, hi], axis=-1).reshape(m, n // 16, 16)
    bs = e4m3[np.asarray(block_scales, dtype=np.uint8)]  # [m, n//16]
    outer_val = float(np.asarray(outer).reshape(-1)[0])
    W_nv_blk = vals * (bs * np.float32(outer_val))[:, :, None]  # [m, n//16, 16]
    H16 = h16_matrix_np()
    sb = np.asarray(s_blk, dtype=np.float32).reshape(1, 1, 16)
    W_eff_blk = (W_nv_blk @ H16) * sb
    return W_eff_blk.reshape(m, n).astype(np.float32, copy=False)


def apply_rht_effective_np(
    Q: np.ndarray,
    s_in: np.ndarray | None,
    s_out: np.ndarray | None = None,
) -> np.ndarray:
    """Compute dense effective weight W_eff = R_out^T @ Q @ R_in (or Q @ R_in if s_out is None).

    Forward pass computes:
        y = rht_out(rht_in(x, s_in) @ Q.T, s_out)
          = x @ (R_out^T @ Q @ R_in)^T
    where R_in = H_n diag(s_in) / sqrt(n) and R_out = H_m diag(s_out) / sqrt(m).
    """
    W = np.asarray(Q, dtype=np.float32)
    if s_in is not None:
        W = fwht_pow2_np(W) * np.asarray(s_in, dtype=np.float32)[None, :]
    if s_out is not None:
        W = (fwht_pow2_np(W.T) * np.asarray(s_out, dtype=np.float32)[None, :]).T
        W = np.ascontiguousarray(W)
    return W


def decode_packed_linear_np(
    fmt: str,
    m: int,
    n: int,
    tensors: dict[str, np.ndarray],
    luts: dict[str, np.ndarray],
    *,
    row_scale: np.ndarray | None = None,
    lora_A: np.ndarray | None = None,
    lora_B: np.ndarray | None = None,
) -> np.ndarray:
    """Decode any packed linear (rtr1..4, lm4/5/6/8, nvfp4r, fp16) + absorb row_scale & LoRA in FP32."""
    if fmt == "fp16":
        W = np.asarray(tensors["dense"], dtype=np.float32)
    elif fmt == "nvfp4r":
        W = decode_nvfp4r_np(
            tensors["codes"],
            tensors["block_scales"],
            tensors["outer"],
            tensors["s_blk"],
        )
    elif fmt.startswith("rtr"):
        k = int(fmt[-1])
        Q = decode_trellis_np(tensors["codes"], tensors["scales"], luts[fmt], n, k)
        W = apply_rht_effective_np(Q, tensors.get("s_in"), tensors.get("s_out"))
    elif fmt.startswith("lm"):
        bits = int(fmt[2:])
        Q = decode_lm_np(tensors["codes"], tensors["scales"], luts[fmt], n, bits)
        W = apply_rht_effective_np(Q, tensors.get("s_in"), tensors.get("s_out"))
    else:
        raise ValueError(f"Unsupported packed linear format: {fmt!r}")

    assert W.shape == (m, n), f"Expected {(m, n)}, got {W.shape} for fmt={fmt}"

    if row_scale is not None:
        W = W * np.asarray(row_scale, dtype=np.float32)[:, None]
    if lora_A is not None and lora_B is not None:
        W = W + (np.asarray(lora_B, dtype=np.float32) @ np.asarray(lora_A, dtype=np.float32))
    if not np.all(np.isfinite(W)):
        raise ValueError(f"Non-finite values after dequantizing fmt={fmt} shape={(m, n)}")
    return W


# ---------------------------------------------------------------------------
# Helpers for GPU weight writing (returning u32 word offset relative to off_weights_gpu)
# ---------------------------------------------------------------------------

def _to_word_off(byte_off: int, gpu_base: int) -> int:
    rel = byte_off - gpu_base
    assert rel >= 0 and (rel & 3) == 0, f"Unaligned GPU offset {byte_off} vs {gpu_base}"
    return rel >> 2


def write_q4_mat(out, w_f32: np.ndarray, *, gpu_base: int) -> int:
    off = pad64(out)
    out.write(quantize_q4_0_rows(np.ascontiguousarray(w_f32, dtype=np.float32)))
    return _to_word_off(off, gpu_base)


def write_q4_concat_mats(out, mats: list[np.ndarray], *, gpu_base: int) -> int:
    off = pad64(out)
    for w_f32 in mats:
        out.write(quantize_q4_0_rows(np.ascontiguousarray(w_f32, dtype=np.float32)))
    return _to_word_off(off, gpu_base)


def decode_bucketed_table_to_q4(
    st_path: Path,
    meta_path: Path,
    luts: dict[str, np.ndarray],
    expected_v: int,
    expected_d: int,
    chunk_rows: int = 4096,
) -> bytes:
    """Decode bucketed `embed_packed.safetensors` or `head_packed.safetensors` directly into
    row-major Q4_0 bytes `[expected_v, expected_d/32 * 18]` using ~286 MB peak RAM."""
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    V, D = int(meta["shape"][0]), int(meta["shape"][1])
    assert (V, D) == (expected_v, expected_d), f"{meta_path.name}: got {(V, D)}, expected {(expected_v, expected_d)}"
    row_bytes = (D // 32) * 18
    out_q4 = np.empty((V, row_bytes), dtype=np.uint8)
    seen = np.zeros(V, dtype=np.uint8)

    with SafetensorsFile(st_path) as st:
        for bm in meta["buckets"]:
            kb = int(bm["bucket"])
            fmt = bm["fmt"]
            rows = st.get(f"b{kb}.rows").astype(np.int64)
            m = len(rows)
            if fmt == "fp16":
                dense = st.get(f"b{kb}.dense", as_f32=True)
                for r0 in range(0, m, chunk_rows):
                    r1 = min(r0 + chunk_rows, m)
                    q4_b = quantize_q4_0_rows(np.ascontiguousarray(dense[r0:r1], dtype=np.float32))
                    out_q4[rows[r0:r1]] = np.frombuffer(q4_b, dtype=np.uint8).reshape(r1 - r0, row_bytes)
            else:
                codes = st.get(f"b{kb}.codes")
                scales = st.get(f"b{kb}.scales")
                s_in = st.get(f"b{kb}.s_in", as_f32=True)
                lut = luts[fmt]
                for r0 in range(0, m, chunk_rows):
                    r1 = min(r0 + chunk_rows, m)
                    if fmt.startswith("rtr"):
                        Q = decode_trellis_np(codes[r0:r1], scales[r0:r1], lut, D, int(fmt[-1]))
                    elif fmt.startswith("lm"):
                        Q = decode_lm_np(codes[r0:r1], scales[r0:r1], lut, D, int(fmt[2:]))
                    else:
                        raise ValueError(f"Unsupported bucket fmt={fmt!r} in {st_path.name}")
                    W = apply_rht_effective_np(Q, s_in, None)
                    q4_b = quantize_q4_0_rows(W)
                    out_q4[rows[r0:r1]] = np.frombuffer(q4_b, dtype=np.uint8).reshape(r1 - r0, row_bytes)
            seen[rows] = 1

    missing = int(V - seen.sum())
    if missing != 0:
        raise ValueError(f"{st_path.name}: {missing} rows not covered by buckets!")
    return out_q4.tobytes()


# ---------------------------------------------------------------------------
# Cold expert blob reader (stage 5/6 split format)
# ---------------------------------------------------------------------------

_COLD_DTYPE_MAP = {
    "uint8": np.uint8,
    "int8": np.int8,
    "int32": np.int32,
    "float16": np.float16,
    "float32": np.float32,
}


def read_cold_expert_parts(fd: int, entry: dict[str, Any]) -> dict[str, dict[str, np.ndarray]]:
    raw = os.pread(fd, int(entry["nbytes"]), int(entry["offset"]))
    assert len(raw) == int(entry["nbytes"]), f"Short pread on cold expert: {len(raw)} != {entry['nbytes']}"
    parsed: dict[str, dict[str, np.ndarray]] = {"gu": {}, "dn": {}}
    pos = 0
    for part in entry["parts"]:
        nb = int(part["nbytes"])
        dt = np.dtype(_COLD_DTYPE_MAP[part["dtype"]])
        arr = np.frombuffer(raw, dtype=dt, count=nb // dt.itemsize, offset=pos).reshape(tuple(part["shape"])).copy()
        parsed[part["side"]][part["name"]] = arr
        pos += nb
    return parsed


# ---------------------------------------------------------------------------
# PLE n-gram metadata blob builder (embeds LUTs + bucket table + s_in/mean + hash params)
# ---------------------------------------------------------------------------

def build_ple_ngram_meta_blob(
    hf_dir: Path,
    steering: SafetensorsFile,
    luts: dict[str, np.ndarray],
    ple_layer_idx: int = PLE_LAYER_IDX,
) -> bytes:
    """Build binary `ple_ngram_meta` section for zero-copy pread on hf/ple_ngram.bin."""
    meta_json_path = hf_dir / "ple_ngram_meta.json"
    meta_st_path = hf_dir / "ple_ngram_meta.safetensors"
    meta = json.loads(meta_json_path.read_text(encoding="utf-8"))

    num_rows = int(meta["num_rows"])
    dim = int(meta["dim"])
    block_rows = int(meta["block_rows"])
    n_buckets = int(meta["n_buckets"])
    buckets = meta["buckets"]
    assert len(buckets) == n_buckets

    # Hash params from steering.safetensors
    pref = f"model.language_model.layers.{ple_layer_idx}.ple.ple_embedding"
    mult = steering.get(f"{pref}.layer_multipliers").astype("<i8").reshape(3)
    vsizes = steering.get(f"{pref}.ngram_heads_vocab_sizes").astype("<i8").reshape(16)
    offsets = steering.get(f"{pref}.ngram_heads_offsets").astype("<i8").reshape(16)
    hash_params_bytes = mult.tobytes() + vsizes.tobytes() + offsets.tobytes()  # 35 * 8 = 280 B

    # Per-bucket s_in and mean from ple_ngram_meta.safetensors
    s_in_arr = np.ones((n_buckets, dim), dtype="<f4")
    mean_arr = np.zeros((n_buckets, dim), dtype="<f4")
    has_mean = np.zeros(n_buckets, dtype=np.uint32)
    with SafetensorsFile(meta_st_path) as mst:
        for k in mst.keys():
            kb = int(k.split(".")[0][1:])
            if k.endswith(".s_in"):
                s_in_arr[kb] = mst.get(k, as_f32=True).reshape(dim)
            elif k.endswith(".mean"):
                mean_arr[kb] = mst.get(k, as_f32=True).reshape(dim)
                has_mean[kb] = 1

    # Bucket table: 32 B/bucket = <QQIIII (byte_offset, nbytes, rows, row_bytes, fmt_id, has_mean)
    bucket_buf = bytearray()
    for kb, em in enumerate(buckets):
        fmt = em["fmt"]
        fmt_id = FMT_TO_ID[fmt]
        rows = int(em.get("rows", 0))
        row_bytes = int(em.get("row_bytes", 0))
        nbytes = int(em.get("nbytes", rows * row_bytes))
        byte_offset = int(em.get("byte_offset", 0))
        bucket_buf.extend(
            struct.pack("<QQIIII", byte_offset, nbytes, rows, row_bytes, fmt_id, int(has_mean[kb]))
        )

    # LUTs sorted by fmt_id
    lut_items = sorted(
        [(FMT_TO_ID[k], np.ascontiguousarray(v, dtype="<f4").reshape(-1)) for k, v in luts.items() if k in FMT_TO_ID],
        key=lambda x: x[0],
    )
    n_luts = len(lut_items)

    # Assemble section with 64B alignment
    hdr_size = 64
    off_hash_params = hdr_size
    off_buckets = align64(off_hash_params + len(hash_params_bytes))
    off_bucket_s_in = align64(off_buckets + len(bucket_buf))
    off_bucket_mean = align64(off_bucket_s_in + s_in_arr.nbytes)
    off_lut_table = align64(off_bucket_mean + mean_arr.nbytes)
    lut_data_cur = align64(off_lut_table + n_luts * 16)

    lut_descs = bytearray()
    lut_payloads: list[tuple[int, bytes]] = []
    for fmt_id, arr in lut_items:
        raw = arr.tobytes()
        lut_descs.extend(struct.pack("<4I", fmt_id, len(arr), lut_data_cur, 0))
        lut_payloads.append((lut_data_cur, raw))
        lut_data_cur = align64(lut_data_cur + len(raw))

    total_size = lut_data_cur
    buf = bytearray(total_size)

    # 64 B header: <IIQ11I4x -> 4+4+8+44+4 = 64 B
    struct.pack_into(
        "<IIQ11I4x",
        buf,
        0,
        QW4_PLE_META_MAGIC,
        QW4_PLE_META_VERSION,
        num_rows,
        dim,
        block_rows,
        n_buckets,
        n_luts,
        3,   # ngram_size
        8,   # heads_per_ngram
        off_hash_params,
        off_buckets,
        off_bucket_s_in,
        off_bucket_mean,
        off_lut_table,
    )
    buf[off_hash_params : off_hash_params + len(hash_params_bytes)] = hash_params_bytes
    buf[off_buckets : off_buckets + len(bucket_buf)] = bucket_buf
    buf[off_bucket_s_in : off_bucket_s_in + s_in_arr.nbytes] = s_in_arr.tobytes()
    buf[off_bucket_mean : off_bucket_mean + mean_arr.nbytes] = mean_arr.tobytes()
    buf[off_lut_table : off_lut_table + len(lut_descs)] = lut_descs
    for pos, raw in lut_payloads:
        buf[pos : pos + len(raw)] = raw

    return bytes(buf)


# ---------------------------------------------------------------------------
# Full checkpoint exporter
# ---------------------------------------------------------------------------

def export_qwen4(
    hf_dir: Path,
    out_path: Path,
    *,
    moe_mse_iters: int = 0,
    tokenizer_json: Path | None = None,
) -> None:
    t0 = time.monotonic()
    print(f"[export_qwen4] reading checkpoint from {hf_dir}", flush=True)

    manifest = json.loads((hf_dir / "manifest.json").read_text(encoding="utf-8"))
    cfg_raw = json.loads((hf_dir / "config.json").read_text(encoding="utf-8"))
    tc = cfg_raw.get("text_config", cfg_raw)
    is_split = str(manifest.get("format", "")).endswith("-split")

    n_layers = int(tc.get("num_hidden_layers", N_LAYERS))
    hidden_size = int(tc.get("hidden_size", HIDDEN_SIZE))
    hc_count = int(tc.get("hc_count", HC_COUNT))
    hc_lowrank = int(tc.get("hc_lowrank", HC_LOWRANK))
    vocab_size = int(tc.get("vocab_size", VOCAB_SIZE))
    n_experts = int(tc.get("num_experts", N_EXPERTS))
    top_k = int(tc.get("num_experts_per_tok", TOP_K))
    moe_ff = int(tc.get("moe_intermediate_size", MOE_FF))
    full_hq = int(tc.get("num_attention_heads", FULL_HQ))
    full_hkv = int(tc.get("num_key_value_heads", FULL_HKV))
    full_hd = int(tc.get("head_dim", FULL_HD))
    gdn_hk = int(tc.get("linear_num_key_heads", GDN_HK))
    gdn_hv = int(tc.get("linear_num_value_heads", GDN_HV))
    gdn_hd = int(tc.get("linear_key_head_dim", GDN_HD))
    ple_layer_ids = tuple(int(x) for x in tc.get("ple_layer_ids", [2]))
    ple_layer_idx = ple_layer_ids[0] - 1 if ple_layer_ids else PLE_LAYER_IDX
    eos = tc.get("eos_token_id", EOS_ID)
    eos_id = int(eos[0] if isinstance(eos, list) else eos)
    rms_eps = float(tc.get("rms_norm_eps", RMS_EPS))
    rp = tc.get("rope_parameters", {})
    rope_theta = float(rp.get("rope_theta", tc.get("rope_theta", ROPE_THETA)))
    partial_rotary = float(rp.get("partial_rotary_factor", tc.get("partial_rotary_factor", PARTIAL_ROTARY_FACTOR)))
    kq_scale = 1.0 / math.sqrt(float(full_hd))

    layer_types = list(
        tc.get("layer_types")
        or [
            "full_attention" if (i + 1) % int(tc.get("full_attention_interval", 4)) == 0 else "linear_attention"
            for i in range(n_layers)
        ]
    )

    assert n_layers == N_LAYERS, f"Expected {N_LAYERS} layers, got {n_layers}"
    assert hidden_size == HIDDEN_SIZE, f"Expected H={HIDDEN_SIZE}, got {hidden_size}"
    assert vocab_size == VOCAB_SIZE, f"Expected V={VOCAB_SIZE}, got {vocab_size}"
    assert n_experts == N_EXPERTS and moe_ff == MOE_FF

    # Load LUTs
    with SafetensorsFile(hf_dir / "luts.safetensors") as st_luts:
        luts: dict[str, np.ndarray] = {k: st_luts.get(k, as_f32=True).copy() for k in st_luts.keys()}
    print(f"[export_qwen4] loaded {len(luts)} LUTs: {sorted(luts.keys())}", flush=True)

    steering = SafetensorsFile(hf_dir / "steering.safetensors")
    has_split_routers = "split.routers.fast.layer_00" in steering and "split.routers.stock.layer_00" in steering
    has_ram_mask = "split.ram_mask" in steering
    has_ple_meta = (hf_dir / "ple_ngram_meta.json").exists() and (hf_dir / "ple_ngram_meta.safetensors").exists()

    flags = (
        (HFLAG_HAS_SPLIT_ROUTERS if has_split_routers else 0)
        | (HFLAG_HAS_RAM_MASK if has_ram_mask else 0)
        | (HFLAG_HAS_PLE_META if has_ple_meta else 0)
        | HFLAG_EMBD_Q4_0
        | HFLAG_EXPERTS_Q2_0
    )

    tok_path = tokenizer_json if tokenizer_json is not None else (hf_dir / "tokenizer.json")
    assert tok_path.exists(), f"tokenizer.json not found at {tok_path}"

    layer_descs: list[tuple[int, ...]] = []
    ple_gpu_offs = [0, 0, 0, 0, 0, 0]  # key_proj, val_proj, norm_key, norm_query, norm_conv, conv1d

    try:
        with atomic_output(str(out_path)) as out:
            # --- 0. Reserve Header (256 B) + LayerDesc[40] (3840 B) = 4096 B ---
            out.write(b"\x00" * (HEADER_SIZE + N_LAYERS * LAYER_DESC_SIZE))
            assert out.tell() == OFF_TOKENIZER_ALIGN

            # --- 1. Tokenizer section (4096B aligned at 0x1000) ---
            off_tokenizer = pad_to(out, 4096)
            assert off_tokenizer == OFF_TOKENIZER_ALIGN
            tok_blob, tok_stats = build_tokenizer_blob(
                tok_json_path=str(tok_path),
                vocab_size=vocab_size,
                mode="gpt2",
                layout="gguf_v1",
                ht_bits=HT_BITS,
                header_vocab_field=vocab_size,
                return_stats=True,
            )
            out.write(tok_blob)
            tokenizer_bytes = len(tok_blob)
            del tok_blob
            print(
                f"[export_qwen4] tokenizer at 0x{off_tokenizer:x} ({tok_stats['n_merges_ok']}/{tok_stats['n_merges_total']} "
                f"merges, HT=2^{HT_BITS}, {tokenizer_bytes / 1024**2:.2f} MiB) [{time.monotonic()-t0:.1f}s]",
                flush=True,
            )

            # --- 2. Contiguous GPU-resident weights_gpu (4096B aligned) ---
            off_weights_gpu = pad_to(out, 4096)

            # Global final_mixer (FP32) + lm_head (Q4_0)
            fm_pref = "model.language_model.hyper_connection_mixer"
            w_final_hc_norm = write_f32(out, steering.get(f"{fm_pref}.hc_norm.weight", as_f32=True), gpu_base=off_weights_gpu)
            w_final_hc_down = write_f32(out, steering.get(f"{fm_pref}.input_mix_weight_down.weight", as_f32=True), gpu_base=off_weights_gpu)
            w_final_hc_up = write_f32(out, steering.get(f"{fm_pref}.input_mix_weight_up.weight", as_f32=True), gpu_base=off_weights_gpu)

            print("[export_qwen4] decoding lm_head -> Q4_0...", flush=True)
            head_q4 = decode_bucketed_table_to_q4(
                hf_dir / "head_packed.safetensors",
                hf_dir / "head_meta.json",
                luts,
                vocab_size,
                hidden_size,
            )
            w_lm_head = _to_word_off(pad64(out), off_weights_gpu)
            out.write(head_q4)
            del head_q4
            gc.collect()
            print(f"[export_qwen4] final_mixer + lm_head written [{time.monotonic()-t0:.1f}s]", flush=True)

            # Per-layer dense & steering weights
            for li in range(n_layers):
                tl = time.monotonic()
                pref = f"model.language_model.layers.{li}"
                lmeta = json.loads((hf_dir / f"layer_{li:02d}_meta.json").read_text(encoding="utf-8"))
                is_full = layer_types[li] == "full_attention"
                has_ple = (li + 1) in ple_layer_ids
                lflags = (LFLAG_IS_FULL if is_full else 0) | (LFLAG_HAS_PLE if has_ple else 0)

                with SafetensorsFile(hf_dir / f"layer_{li:02d}_packed.safetensors") as lt:
                    def _dec_lin(sub: str) -> np.ndarray:
                        info = lmeta["linears"][sub]
                        m, n = int(info["shape"][0]), int(info["shape"][1])
                        pfx = f"lin.{sub}."
                        td = {k[len(pfx):]: lt.get(k) for k in lt.keys() if k.startswith(pfx)}
                        return decode_packed_linear_np(
                            info["fmt"],
                            m,
                            n,
                            td,
                            luts,
                            row_scale=steering.get_optional(f"stage4_row_scale.{li}.{sub}", as_f32=True),
                            lora_A=steering.get_optional(f"lora.{li}.{sub}.A", as_f32=True),
                            lora_B=steering.get_optional(f"lora.{li}.{sub}.B", as_f32=True),
                        )

                    # Hyper-connections (attn_hc & mlp_hc)
                    w_attn_hc_norm = write_f32(out, steering.get(f"{pref}.attn_hyper_connection.hc_norm.weight", as_f32=True), gpu_base=off_weights_gpu)
                    w_attn_hc_down = write_q4_mat(out, _dec_lin("attn_hyper_connection.input_mix_weight_down"), gpu_base=off_weights_gpu)
                    w_attn_hc_up = write_q4_mat(out, _dec_lin("attn_hyper_connection.input_mix_weight_up"), gpu_base=off_weights_gpu)
                    w_attn_hc_inj = write_f32(out, steering.get(f"{pref}.attn_hyper_connection.block_inject_weight.weight", as_f32=True), gpu_base=off_weights_gpu)

                    w_mlp_hc_norm = write_f32(out, steering.get(f"{pref}.mlp_hyper_connection.hc_norm.weight", as_f32=True), gpu_base=off_weights_gpu)
                    w_mlp_hc_down = write_q4_mat(out, _dec_lin("mlp_hyper_connection.input_mix_weight_down"), gpu_base=off_weights_gpu)
                    w_mlp_hc_up = write_q4_mat(out, _dec_lin("mlp_hyper_connection.input_mix_weight_up"), gpu_base=off_weights_gpu)
                    w_mlp_hc_inj = write_f32(out, steering.get(f"{pref}.mlp_hyper_connection.block_inject_weight.weight", as_f32=True), gpu_base=off_weights_gpu)

                    # Attention (9 union slots)
                    if not is_full:
                        w_attn_0 = write_q4_mat(out, _dec_lin("linear_attn.in_proj_qkv"), gpu_base=off_weights_gpu)
                        w_attn_1 = write_q4_mat(out, _dec_lin("linear_attn.in_proj_z"), gpu_base=off_weights_gpu)
                        w_attn_2 = write_q4_mat(out, _dec_lin("linear_attn.out_proj"), gpu_base=off_weights_gpu)
                        w_attn_3 = write_f32(out, steering.get(f"{pref}.linear_attn.in_proj_a.weight", as_f32=True), gpu_base=off_weights_gpu)
                        w_attn_4 = write_f32(out, steering.get(f"{pref}.linear_attn.in_proj_b.weight", as_f32=True), gpu_base=off_weights_gpu)
                        conv_w = steering.get(f"{pref}.linear_attn.conv1d.weight", as_f32=True).reshape(-1, 4)
                        w_attn_5 = write_f32(out, conv_w, gpu_base=off_weights_gpu)
                        w_attn_6 = write_f32(out, steering.get(f"{pref}.linear_attn.A_log", as_f32=True), gpu_base=off_weights_gpu)
                        w_attn_7 = write_f32(out, steering.get(f"{pref}.linear_attn.dt_bias", as_f32=True), gpu_base=off_weights_gpu)
                        w_attn_8 = write_f32(out, steering.get(f"{pref}.linear_attn.norm.weight", as_f32=True), gpu_base=off_weights_gpu)
                    else:
                        w_attn_0 = write_q4_mat(out, _dec_lin("self_attn.q_proj"), gpu_base=off_weights_gpu)
                        w_attn_1 = write_q4_mat(out, _dec_lin("self_attn.k_proj"), gpu_base=off_weights_gpu)
                        w_attn_2 = write_q4_mat(out, _dec_lin("self_attn.v_proj"), gpu_base=off_weights_gpu)
                        w_attn_3 = write_q4_mat(out, _dec_lin("self_attn.o_proj"), gpu_base=off_weights_gpu)
                        w_attn_4 = write_f32(out, steering.get(f"{pref}.self_attn.q_norm.weight", as_f32=True), gpu_base=off_weights_gpu)
                        w_attn_5 = write_f32(out, steering.get(f"{pref}.self_attn.k_norm.weight", as_f32=True), gpu_base=off_weights_gpu)
                        w_attn_6 = write_f32(out, steering.get(f"{pref}.self_attn.indexer.index_qk_proj.weight", as_f32=True), gpu_base=off_weights_gpu)
                        w_attn_7 = write_f32(out, steering.get(f"{pref}.self_attn.indexer.q_layernorm.weight", as_f32=True), gpu_base=off_weights_gpu)
                        w_attn_8 = write_f32(out, steering.get(f"{pref}.self_attn.indexer.k_layernorm.weight", as_f32=True), gpu_base=off_weights_gpu)

                    # MoE routers (stock + fast) & shared expert
                    if has_split_routers:
                        r_stock = steering.get(f"split.routers.stock.layer_{li:02d}", as_f32=True)
                        r_fast = steering.get(f"split.routers.fast.layer_{li:02d}", as_f32=True)
                    else:
                        r_stock = steering.get(f"{pref}.mlp.gate.weight", as_f32=True)
                        r_fast = r_stock
                    w_router_stock = write_f32(out, r_stock, gpu_base=off_weights_gpu)
                    w_router_fast = write_f32(out, r_fast, gpu_base=off_weights_gpu)

                    w_sh_gu = write_q4_concat_mats(
                        out,
                        [_dec_lin("mlp.shared_expert.gate_proj"), _dec_lin("mlp.shared_expert.up_proj")],
                        gpu_base=off_weights_gpu,
                    )
                    w_sh_down = write_q4_mat(out, _dec_lin("mlp.shared_expert.down_proj"), gpu_base=off_weights_gpu)
                    w_sh_gate = write_f32(out, steering.get(f"{pref}.mlp.shared_expert_gate.weight", as_f32=True).reshape(-1), gpu_base=off_weights_gpu)

                    # Layer 1 PLE GPU weights
                    if has_ple:
                        ple_gpu_offs[0] = write_q4_mat(out, _dec_lin("ple.key_proj"), gpu_base=off_weights_gpu)
                        ple_gpu_offs[1] = write_q4_mat(out, _dec_lin("ple.value_proj"), gpu_base=off_weights_gpu)
                        ple_gpu_offs[2] = write_f32(out, steering.get(f"{pref}.ple.norm_key.weight", as_f32=True), gpu_base=off_weights_gpu)
                        ple_gpu_offs[3] = write_f32(out, steering.get(f"{pref}.ple.norm_query.weight", as_f32=True), gpu_base=off_weights_gpu)
                        ple_gpu_offs[4] = write_f32(out, steering.get(f"{pref}.ple.norm_conv.weight", as_f32=True), gpu_base=off_weights_gpu)
                        ple_conv = steering.get(f"{pref}.ple.conv1d.weight", as_f32=True).reshape(-1, 4)
                        ple_gpu_offs[5] = write_f32(out, ple_conv, gpu_base=off_weights_gpu)

                desc = (
                    lflags,
                    w_attn_hc_norm, w_attn_hc_down, w_attn_hc_up, w_attn_hc_inj,
                    w_mlp_hc_norm, w_mlp_hc_down, w_mlp_hc_up, w_mlp_hc_inj,
                    w_attn_0, w_attn_1, w_attn_2, w_attn_3, w_attn_4, w_attn_5, w_attn_6, w_attn_7, w_attn_8,
                    w_router_stock, w_router_fast, w_sh_gu, w_sh_down, w_sh_gate,
                    0,  # reserved -> 24 * u32 = 96 B
                )
                layer_descs.append(desc)
                if (li + 1) % 10 == 0 or li == 0:
                    print(
                        f"[export_qwen4] dense layer {li:02d}/{n_layers - 1} ({'FULL' if is_full else 'GDN '}"
                        f"{'+PLE' if has_ple else '    '}) done in {time.monotonic()-tl:.1f}s "
                        f"[elapsed {time.monotonic()-t0:.1f}s]",
                        flush=True,
                    )

            end_weights_gpu = pad64(out)
            weights_gpu_bytes = end_weights_gpu - off_weights_gpu
            print(
                f"[export_qwen4] weights_gpu done: off=0x{off_weights_gpu:x} size={weights_gpu_bytes:,d} B "
                f"({weights_gpu_bytes / 1024**2:.2f} MiB = {weights_gpu_bytes / 1024**3:.3f} GiB)",
                flush=True,
            )

            # --- 3. PLE n-gram metadata (4096B aligned) ---
            off_ple_ngram_meta = pad_to(out, 4096)
            if has_ple_meta:
                ple_meta_blob = build_ple_ngram_meta_blob(hf_dir, steering, luts, ple_layer_idx=ple_layer_idx)
                out.write(ple_meta_blob)
                ple_ngram_meta_bytes = len(ple_meta_blob)
                del ple_meta_blob
            else:
                ple_ngram_meta_bytes = 0
            print(
                f"[export_qwen4] ple_ngram_meta: off=0x{off_ple_ngram_meta:x} size={ple_ngram_meta_bytes:,d} B",
                flush=True,
            )

            # --- 4. split.ram_mask (4096B aligned, uint8[40, 256] = 10,240 B) ---
            off_ram_mask = pad_to(out, 4096)
            if has_ram_mask:
                rm = steering.get("split.ram_mask").astype(np.uint8)
                assert rm.shape == (n_layers, n_experts), f"Unexpected ram_mask shape {rm.shape}"
                out.write(rm.tobytes())
                hot_cnt = int(rm.sum())
            else:
                out.write(b"\x00" * (n_layers * n_experts))
                hot_cnt = 0
            print(
                f"[export_qwen4] ram_mask: off=0x{off_ram_mask:x} size={n_layers * n_experts:,d} B (hot={hot_cnt})",
                flush=True,
            )

            # --- 5. Host RAM mmap token_embd in Q4_0 (4096B aligned, 286,064,640 B) ---
            off_token_embd = pad_to(out, 4096)
            print("[export_qwen4] decoding embed_packed -> Q4_0...", flush=True)
            emb_q4 = decode_bucketed_table_to_q4(
                hf_dir / "embed_packed.safetensors",
                hf_dir / "embed_meta.json",
                luts,
                vocab_size,
                hidden_size,
            )
            assert len(emb_q4) == TOKEN_EMBD_Q4_BYTES
            out.write(emb_q4)
            del emb_q4
            gc.collect()
            print(
                f"[export_qwen4] token_embd (Q4_0) done: off=0x{off_token_embd:x} "
                f"size={TOKEN_EMBD_Q4_BYTES:,d} B ({TOKEN_EMBD_Q4_BYTES / 1024**2:.2f} MiB) "
                f"[{time.monotonic()-t0:.1f}s]",
                flush=True,
            )

            # --- 6. Host RAM mmap moe_experts: 40 * 256 = 10,240 experts in Q2_0 (4096B aligned) ---
            off_moe_experts = pad_to(out, 4096)
            for li in range(n_layers):
                tl = time.monotonic()
                lmeta = json.loads((hf_dir / f"layer_{li:02d}_meta.json").read_text(encoding="utf-8"))
                em = lmeta["experts"]
                l_is_split = bool(lmeta.get("is_split", is_split))
                cold_fd: int | None = None
                cold_index: dict[int, dict[str, Any]] = {}
                if l_is_split and em.get("cold_file"):
                    cold_fd = os.open(str(hf_dir / em["cold_file"]), os.O_RDONLY)
                    cold_index = {int(k): v for k, v in em.get("cold_index", {}).items()}

                try:
                    with SafetensorsFile(hf_dir / f"layer_{li:02d}_packed.safetensors") as lt:
                        gu_s_in = lt.get("exp.gu.s_in", as_f32=True)
                        gu_fmt_arr = lt.get("exp.gu.fmt")
                        dn_fmt_arr = lt.get("exp.dn.fmt")
                        gu_slot_arr = lt.get("exp.gu.hot_slot" if l_is_split else "exp.gu.slot")
                        dn_slot_arr = lt.get("exp.dn.hot_slot" if l_is_split else "exp.dn.slot")

                        # Pre-load hot slabs for this layer
                        gu_slabs: dict[str, dict[str, np.ndarray]] = {}
                        for fmt in em["gu_formats"]:
                            d = {"codes": lt.get(f"exp.gu.{fmt}.codes")}
                            if fmt == "nvfp4r":
                                d["block_scales"] = lt.get(f"exp.gu.{fmt}.block_scales")
                                d["outer"] = lt.get(f"exp.gu.{fmt}.outer")
                                d["s_blk"] = lt.get(f"exp.gu.{fmt}.s_blk", as_f32=True)
                            else:
                                d["scales"] = lt.get(f"exp.gu.{fmt}.scales")
                                d["s_out_bits"] = lt.get(f"exp.gu.{fmt}.s_out_bits")
                            gu_slabs[fmt] = d

                        dn_slabs: dict[str, dict[str, np.ndarray]] = {}
                        for fmt in em["dn_formats"]:
                            d = {"codes": lt.get(f"exp.dn.{fmt}.codes")}
                            if fmt == "nvfp4r":
                                d["block_scales"] = lt.get(f"exp.dn.{fmt}.block_scales")
                                d["outer"] = lt.get(f"exp.dn.{fmt}.outer")
                                d["s_blk"] = lt.get(f"exp.dn.{fmt}.s_blk", as_f32=True)
                            else:
                                d["scales"] = lt.get(f"exp.dn.{fmt}.scales")
                                d["s_in_bits"] = lt.get(f"exp.dn.{fmt}.s_in_bits")
                                d["s_out_bits"] = lt.get(f"exp.dn.{fmt}.s_out_bits")
                            dn_slabs[fmt] = d

                        def _encode_one_expert(e: int) -> tuple[bytes, bytes]:
                            gf = ID_TO_FMT[int(gu_fmt_arr[e])]
                            df = ID_TO_FMT[int(dn_fmt_arr[e])]
                            g_sl = int(gu_slot_arr[e])
                            d_sl = int(dn_slot_arr[e])

                            if g_sl >= 0:
                                gs = gu_slabs[gf]
                                ds = dn_slabs[df]
                                if gf == "nvfp4r":
                                    gu_w = decode_nvfp4r_np(
                                        gs["codes"][g_sl], gs["block_scales"][g_sl], gs["outer"][g_sl], gs["s_blk"][g_sl]
                                    )
                                else:
                                    s_out = unpack_signs_np(gs["s_out_bits"][g_sl], 2 * moe_ff)
                                    gu_w = decode_packed_linear_np(
                                        gf, 2 * moe_ff, hidden_size,
                                        {"codes": gs["codes"][g_sl], "scales": gs["scales"][g_sl], "s_in": gu_s_in, "s_out": s_out},
                                        luts,
                                    )
                                if df == "nvfp4r":
                                    dn_w = decode_nvfp4r_np(
                                        ds["codes"][d_sl], ds["block_scales"][d_sl], ds["outer"][d_sl], ds["s_blk"][d_sl]
                                    )
                                else:
                                    s_in = unpack_signs_np(ds["s_in_bits"][d_sl], moe_ff)
                                    s_out = unpack_signs_np(ds["s_out_bits"][d_sl], hidden_size)
                                    dn_w = decode_packed_linear_np(
                                        df, hidden_size, moe_ff,
                                        {"codes": ds["codes"][d_sl], "scales": ds["scales"][d_sl], "s_in": s_in, "s_out": s_out},
                                        luts,
                                    )
                            else:
                                assert cold_fd is not None
                                raw = read_cold_expert_parts(cold_fd, cold_index[e])
                                gu_d, dn_d = raw["gu"], raw["dn"]
                                if gf == "nvfp4r":
                                    gu_w = decode_nvfp4r_np(
                                        gu_d["codes"], gu_d["block_scales"], gu_d["outer"], gu_d["s_blk"]
                                    )
                                else:
                                    s_out = unpack_signs_np(gu_d["s_out_bits"], 2 * moe_ff)
                                    gu_w = decode_packed_linear_np(
                                        gf, 2 * moe_ff, hidden_size,
                                        {"codes": gu_d["codes"], "scales": gu_d["scales"], "s_in": gu_s_in, "s_out": s_out},
                                        luts,
                                    )
                                if df == "nvfp4r":
                                    dn_w = decode_nvfp4r_np(
                                        dn_d["codes"], dn_d["block_scales"], dn_d["outer"], dn_d["s_blk"]
                                    )
                                else:
                                    s_in = unpack_signs_np(dn_d["s_in_bits"], moe_ff)
                                    s_out = unpack_signs_np(dn_d["s_out_bits"], hidden_size)
                                    dn_w = decode_packed_linear_np(
                                        df, hidden_size, moe_ff,
                                        {"codes": dn_d["codes"], "scales": dn_d["scales"], "s_in": s_in, "s_out": s_out},
                                        luts,
                                    )

                            gu_q2 = quantize_q2_0_rows(gu_w, mse_iters=moe_mse_iters)
                            dn_q2 = quantize_q2_0_rows(dn_w, mse_iters=moe_mse_iters)
                            assert len(gu_q2) == EXPERT_GATE_UP_BYTES
                            assert len(dn_q2) == EXPERT_DOWN_BYTES
                            return gu_q2, dn_q2

                        n_workers = max(1, min(os.cpu_count() or 1, 4))
                        with ThreadPoolExecutor(max_workers=n_workers) as pool:
                            for gu_q2, dn_q2 in pool.map(_encode_one_expert, range(n_experts)):
                                out.write(gu_q2)
                                out.write(dn_q2)
                finally:
                    if cold_fd is not None:
                        os.close(cold_fd)
                gc.collect()
                print(
                    f"[export_qwen4] moe layer {li:02d}/{n_layers - 1} (256 exps Q2_0) done in "
                    f"{time.monotonic()-tl:.1f}s [elapsed {time.monotonic()-t0:.1f}s]",
                    flush=True,
                )

            total_file_bytes = out.tell()
            expected_moe_bytes = n_layers * n_experts * EXPERT_STRIDE_BYTES
            assert (total_file_bytes - off_moe_experts) == expected_moe_bytes

            # --- 7. Write Header (256 B) and LayerDesc[40] (3840 B) ---
            # Header struct "<20I4f13Q10I" = 80 + 16 + 104 + 40 = 240 B + 16 B zero pad = 256 B
            out.seek(0)
            hdr = struct.pack(
                "<20I4f13Q10I",
                QW4_MAGIC,
                QW4_VERSION,
                n_layers,
                hidden_size,
                hc_count,
                hc_lowrank,
                vocab_size,
                n_experts,
                top_k,
                moe_ff,
                full_hq,
                full_hkv,
                full_hd,
                gdn_hk,
                gdn_hv,
                gdn_hd,
                ple_layer_idx,
                eos_id,
                flags,
                HT_BITS,
                rms_eps,
                rope_theta,
                partial_rotary,
                kq_scale,
                OFF_LAYER_TABLE,
                off_tokenizer,
                tokenizer_bytes,
                off_weights_gpu,
                weights_gpu_bytes,
                off_ple_ngram_meta,
                ple_ngram_meta_bytes,
                off_ram_mask,
                off_token_embd,
                TOKEN_EMBD_Q4_BYTES,
                off_moe_experts,
                EXPERT_STRIDE_BYTES,
                total_file_bytes,
                w_final_hc_norm,
                w_final_hc_down,
                w_final_hc_up,
                w_lm_head,
                ple_gpu_offs[0],
                ple_gpu_offs[1],
                ple_gpu_offs[2],
                ple_gpu_offs[3],
                ple_gpu_offs[4],
                ple_gpu_offs[5],
            )
            assert len(hdr) == 240, f"Expected 240 B header, got {len(hdr)}"
            out.write(hdr + b"\x00" * (HEADER_SIZE - len(hdr)))

            out.seek(OFF_LAYER_TABLE)
            for desc in layer_descs:
                out.write(struct.pack("<24I", *desc))
    finally:
        steering.close()

    dt = time.monotonic() - t0
    print(
        f"[export_qwen4] SUCCESS: {out_path}\n"
        f"  total_file_bytes     = {total_file_bytes:,d} B ({total_file_bytes / 1024**3:.4f} GiB)\n"
        f"  off_tokenizer        = 0x{off_tokenizer:x} ({tokenizer_bytes:,d} B)\n"
        f"  off_weights_gpu      = 0x{off_weights_gpu:x} ({weights_gpu_bytes:,d} B = {weights_gpu_bytes / 1024**2:.2f} MiB)\n"
        f"  off_ple_ngram_meta   = 0x{off_ple_ngram_meta:x} ({ple_ngram_meta_bytes:,d} B)\n"
        f"  off_ram_mask         = 0x{off_ram_mask:x} ({n_layers * n_experts:,d} B)\n"
        f"  off_token_embd       = 0x{off_token_embd:x} ({TOKEN_EMBD_Q4_BYTES:,d} B = {TOKEN_EMBD_Q4_BYTES / 1024**2:.2f} MiB)\n"
        f"  off_moe_experts      = 0x{off_moe_experts:x} ({expected_moe_bytes:,d} B = {expected_moe_bytes / 1024**3:.4f} GiB)\n"
        f"  elapsed              = {dt:.1f}s",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Synthetic Unit Self-Test (all codecs, FWHT/RHT, row_scale+LoRA, Q4_0, Q2_0, Safetensors BF16)
# ---------------------------------------------------------------------------

def _dequant_q4_0_rowwise_check(raw: bytes, M: int, K: int) -> np.ndarray:
    """Reference decoder for row-wise Q4_0 [K/2 nibbles][K/32 fp16 scales] (vk_q4_gemm.comp)."""
    nb = K // 32
    rb = K // 2 + nb * 2
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(M, rb)
    pq = arr[:, : K // 2]
    sc = arr[:, K // 2 :].copy().view("<f2").astype(np.float32)  # [M, nb]
    lo = (pq & 0x0F).astype(np.int16) - 8
    hi = (pq >> 4).astype(np.int16) - 8
    q = np.stack([lo, hi], axis=-1).reshape(M, nb, 32).astype(np.float32)
    return (q * sc[:, :, None]).reshape(M, K)


def _dequant_q2_0_rowwise_check(raw: bytes, M: int, K: int) -> np.ndarray:
    """Reference decoder for row-wise Q2_0 [K/4 packed 2b][K/64 fp16 scales] (vk_moe_ffn.comp MOE_MODE==1)."""
    nb = K // 64
    rb = K // 4 + nb * 2
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(M, rb)
    pq = arr[:, : K // 4]
    sc = arr[:, K // 4 :].copy().view("<f2").astype(np.float32)  # [M, nb]
    q0 = (pq & 3).astype(np.float32) - 1.5
    q1 = ((pq >> 2) & 3).astype(np.float32) - 1.5
    q2 = ((pq >> 4) & 3).astype(np.float32) - 1.5
    q3 = ((pq >> 6) & 3).astype(np.float32) - 1.5
    q = np.stack([q0, q1, q2, q3], axis=-1).reshape(M, nb, 64)
    return (q * sc[:, :, None]).reshape(M, K)


def run_self_test() -> None:
    import tempfile

    rng = np.random.default_rng(42)
    print("[self-test] 1. FWHT orthogonality & RHT forward equivalence (out_rot=True/False)...", flush=True)
    for n in (16, 64, 128, 256):
        x = rng.standard_normal((5, n)).astype(np.float32)
        y = fwht_pow2_np(x)
        x_rec = fwht_pow2_np(y)
        err = float(np.max(np.abs(x - x_rec)))
        assert err < 1e-5, f"FWHT involution failed for n={n}: err={err}"

    # Verify x @ W_eff.T == rht_out(rht_in(x, s_in) @ Q.T, s_out)
    m, n = 64, 128
    x = rng.standard_normal((4, n)).astype(np.float32)
    Q = rng.standard_normal((m, n)).astype(np.float32)
    s_in = rng.choice([-1.0, 1.0], size=n).astype(np.float32)
    s_out = rng.choice([-1.0, 1.0], size=m).astype(np.float32)

    xr = fwht_pow2_np(x * s_in[None, :])
    y_no_out = xr @ Q.T
    W_no_out = apply_rht_effective_np(Q, s_in, None)
    assert float(np.max(np.abs(y_no_out - x @ W_no_out.T))) < 1e-4

    y_with_out = fwht_pow2_np(y_no_out) * s_out[None, :]
    W_with_out = apply_rht_effective_np(Q, s_in, s_out)
    assert float(np.max(np.abs(y_with_out - x @ W_with_out.T))) < 1e-4
    print("  PASS: FWHT + RHT (out_rot=False & out_rot=True) exact < 1e-4", flush=True)

    print("[self-test] 2. Trellis decoders (rtr2, rtr3, rtr4)...", flush=True)
    for k in (2, 3, 4):
        fmt = f"rtr{k}"
        lut = rng.standard_normal(4096).astype(np.float32)
        scales = rng.uniform(0.05, 0.5, size=m).astype(np.float16)
        wpr = (n * k) // 32
        codes = rng.integers(0, 2**32, size=(m, wpr), dtype=np.uint32).view(np.int32)
        Q_dec = decode_trellis_np(codes, scales, lut, n, k)
        # Verify single element bit extraction manually
        u_row = codes[0].view(np.uint32).tolist() + [0]
        for col in (0, 1, 17, n - 2, n - 1):
            bp = (n - 1 - col) * k
            wi, off = bp >> 5, bp & 31
            pair = u_row[wi] | (u_row[wi + 1] << 32)
            st = (pair >> off) & 4095
            exp_val = float(lut[st]) * float(scales[0])
            assert abs(float(Q_dec[0, col]) - exp_val) < 1e-6, f"{fmt} mismatch at col={col}"
        W_eff = decode_packed_linear_np(
            fmt, m, n, {"codes": codes, "scales": scales, "s_in": s_in, "s_out": s_out}, {fmt: lut}
        )
        y_ref = fwht_pow2_np(fwht_pow2_np(x * s_in[None, :]) @ Q_dec.T) * s_out[None, :]
        assert float(np.max(np.abs(y_ref - x @ W_eff.T))) < 1e-4
    print("  PASS: rtr2, rtr3, rtr4 bit-exact", flush=True)

    print("[self-test] 3. Lloyd-Max decoders (lm4, lm5, lm6, lm8)...", flush=True)
    for bits in (4, 5, 6, 8):
        fmt = f"lm{bits}"
        K_lvl = 1 << bits
        lut = np.linspace(-2.0, 2.0, K_lvl, dtype=np.float32)
        scales = rng.uniform(0.05, 0.5, size=m).astype(np.float16)
        idx_gt = rng.integers(0, K_lvl, size=(m, n), dtype=np.int64)
        if bits == 8:
            packed = idx_gt.astype(np.uint8)
        elif bits == 4:
            packed = (idx_gt[:, 0::2] | (idx_gt[:, 1::2] << 4)).astype(np.uint8)
        elif bits == 6:
            g = idx_gt.reshape(m, n // 4, 4)
            v = g[:, :, 0] | (g[:, :, 1] << 6) | (g[:, :, 2] << 12) | (g[:, :, 3] << 18)
            packed = np.stack([v & 0xFF, (v >> 8) & 0xFF, (v >> 16) & 0xFF], axis=-1).astype(np.uint8).reshape(m, -1)
        elif bits == 5:
            wpr = (n * 5) // 32
            u = np.zeros((m, wpr), dtype=np.uint32)
            for col in range(n):
                bp = col * 5
                wi, off = bp >> 5, bp & 31
                val = idx_gt[:, col].astype(np.uint64)
                u[:, wi] |= ((val << off) & 0xFFFFFFFF).astype(np.uint32)
                if off + 5 > 32:
                    u[:, wi + 1] |= (val >> (32 - off)).astype(np.uint32)
            packed = u.view(np.int32)
        idx_dec = unpack_lm_codes_np(packed, n, bits)
        assert np.array_equal(idx_dec, idx_gt), f"{fmt} unpack mismatch!"
        Q_dec = decode_lm_np(packed, scales, lut, n, bits)
        assert float(np.max(np.abs(Q_dec - lut[idx_gt] * scales.astype(np.float32)[:, None]))) < 1e-6
    print("  PASS: lm4, lm5, lm6, lm8 bit-exact", flush=True)

    print("[self-test] 4. NVFP4R (E2M1 + E4M3 + outer + block-16 H_16 * s_blk)...", flush=True)
    codes_nv = rng.integers(0, 256, size=(m, n // 2), dtype=np.uint8)
    # Valid non-NaN E4M3 bytes
    bs_nv = rng.integers(0, 126, size=(m, n // 16), dtype=np.uint8)
    outer_nv = np.array([0.375], dtype=np.float32)
    s_blk = rng.choice([-1.0, 1.0], size=16).astype(np.float32)
    W_nv_eff = decode_nvfp4r_np(codes_nv, bs_nv, outer_nv, s_blk)
    # Direct forward pass reference
    H16 = h16_matrix_np()
    xr_blk = (x.reshape(4, n // 16, 16) * s_blk[None, None, :]) @ H16.T
    xr_nv = xr_blk.reshape(4, n)
    e4m3 = e4m3_table_np()
    vals = np.stack([E2M1_NP[codes_nv & 0xF], E2M1_NP[codes_nv >> 4]], axis=-1).reshape(m, n // 16, 16)
    W_raw = (vals * e4m3[bs_nv][:, :, None]).reshape(m, n) * float(outer_nv[0])
    y_nv_ref = xr_nv @ W_raw.T
    y_nv_got = x @ W_nv_eff.T
    rel_nv = float(np.max(np.abs(y_nv_ref - y_nv_got)) / (np.max(np.abs(y_nv_ref)) + 1e-8))
    assert rel_nv < 1e-5, f"NVFP4R forward mismatch: rel_err={rel_nv}"
    print(f"  PASS: nvfp4r exact (rel_err={rel_nv:.2e})", flush=True)

    print("[self-test] 5. Stage 4 row_scale + LoRA absorption & fp16 path...", flush=True)
    W_base = rng.standard_normal((m, n)).astype(np.float32)
    row_scale = rng.uniform(0.5, 1.5, size=m).astype(np.float32)
    lora_A = rng.standard_normal((16, n)).astype(np.float16)
    lora_B = rng.standard_normal((m, 16)).astype(np.float16)
    W_merged = decode_packed_linear_np(
        "fp16", m, n, {"dense": W_base}, {}, row_scale=row_scale, lora_A=lora_A, lora_B=lora_B
    )
    y_ref = (x @ W_base.T) * row_scale[None, :] + (x @ lora_A.astype(np.float32).T) @ lora_B.astype(np.float32).T
    err_lora = float(np.max(np.abs(y_ref - x @ W_merged.T)))
    assert err_lora < 1e-4, f"row_scale + LoRA mismatch: err={err_lora}"
    print(f"  PASS: row_scale + LoRA exact (max_err={err_lora:.2e})", flush=True)

    print("[self-test] 6. Q4_0 (block=32) & Q2_0 (block=64) round-trip quantizers...", flush=True)
    W_q = rng.standard_normal((64, 512)).astype(np.float32) * 0.25
    q4_bytes = quantize_q4_0_rows(W_q)
    assert len(q4_bytes) == 64 * (512 // 32) * 18
    W_q4 = _dequant_q4_0_rowwise_check(q4_bytes, 64, 512)
    cos_q4 = float(np.sum(W_q * W_q4) / (np.linalg.norm(W_q) * np.linalg.norm(W_q4)))
    assert cos_q4 > 0.992, f"Q4_0 cosine too low: {cos_q4}"

    q2_bytes = quantize_q2_0_rows(W_q, mse_iters=2)
    assert len(q2_bytes) == 64 * (512 // 64) * 18
    W_q2 = _dequant_q2_0_rowwise_check(q2_bytes, 64, 512)
    cos_q2 = float(np.sum(W_q * W_q2) / (np.linalg.norm(W_q) * np.linalg.norm(W_q2)))
    assert cos_q2 > 0.92, f"Q2_0 cosine too low: {cos_q2}"
    print(f"  PASS: Q4_0 cos={cos_q4:.5f}, Q2_0 cos={cos_q2:.5f}", flush=True)

    print("[self-test] 7. Pure-Python SafetensorsFile reader (BF16 + F16 + I64 + U8)...", flush=True)
    with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as tf:
        tmp_st = tf.name
        bf_src = np.array([1.0, -2.5, 0.125, 3.5], dtype=np.float32)
        bf_u16 = (bf_src.view("<u4") >> 16).astype("<u2").tobytes()
        i64_src = np.array([23703573157769, 20109073645365, 8052911324071], dtype="<i8")
        u8_src = np.array([[1, 0], [0, 1]], dtype=np.uint8)
        payload = bf_u16 + i64_src.tobytes() + u8_src.tobytes()
        hdr_obj = {
            "w_bf16": {"dtype": "BF16", "shape": [4], "data_offsets": [0, len(bf_u16)]},
            "mult": {"dtype": "I64", "shape": [3], "data_offsets": [len(bf_u16), len(bf_u16) + i64_src.nbytes]},
            "mask": {"dtype": "U8", "shape": [2, 2], "data_offsets": [len(bf_u16) + i64_src.nbytes, len(payload)]},
        }
        hdr_b = json.dumps(hdr_obj).encode("utf-8")
        tf.write(struct.pack("<Q", len(hdr_b)) + hdr_b + payload)
    try:
        with SafetensorsFile(tmp_st) as st:
            assert np.allclose(st.get("w_bf16"), bf_src, atol=1e-2)
            assert np.array_equal(st.get("mult"), i64_src)
            assert np.array_equal(st.get("mask"), u8_src)
    finally:
        os.remove(tmp_st)
    print("  PASS: SafetensorsFile BF16/I64/U8 verified", flush=True)

    print("[self-test] 8. Bit-packed sign unpack_signs_np...", flush=True)
    signs_gt = rng.choice([-1.0, 1.0], size=256).astype(np.float32)
    packed_s = np.packbits((signs_gt > 0).astype(np.uint8), bitorder="little")
    assert np.array_equal(unpack_signs_np(packed_s, 256), signs_gt)
    print("  PASS: unpack_signs_np bit-exact", flush=True)

    print("[self-test] ALL 8 TESTS PASSED 100%!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Export Qwen4-35B-A3B LookAtMyQuant checkpoint to .qw4bin v1")
    ap.add_argument("--hf-dir", default="/home/rot/llm-asm/models/qwen4-35b-a3b/hf")
    ap.add_argument("--out", default="/home/rot/llm-asm/models/qwen4-35b-a3b/qwen4-35b-a3b.qw4bin")
    ap.add_argument("--tokenizer", default=None, help="Optional override path to tokenizer.json")
    ap.add_argument("--moe-mse-iters", type=int, default=0, help="ALS MSE refinement iterations for Q2_0 experts (0=absmax, 2-4=higher quality)")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic unit self-test for all codecs and quantizers")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    export_qwen4(
        Path(args.hf_dir),
        Path(args.out),
        moe_mse_iters=args.moe_mse_iters,
        tokenizer_json=Path(args.tokenizer) if args.tokenizer else None,
    )


if __name__ == "__main__":
    main()
