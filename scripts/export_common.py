#!/usr/bin/env python3
"""Shared utilities for llm-asm offline model exporters.

Centralizes:
  - Alignment & atomic file output helpers: align64, pad_to, pad64, atomic_output
  - GPT-2 byte-level unicode mapping: bytes_to_unicode
  - GGUF v3 reader & GGML dequantization (ctypes libggml-base.so + pure-NumPy
    fallback for F32/F16/BF16/Q4_0/Q8_0/Q4_K/Q6_K): GgmlTypeTraits,
    GgmlDequantizer, GGUFReader
  - Row-wise quantizers: quantize_q4_0_rows, quantize_q2_0_rows
  - Binary tensor writers: write_f32, write_q4, write_q4_concat
  - Parameterized tokenizer blob builder: build_tokenizer_blob
"""

from __future__ import annotations

import contextlib
import ctypes
import json
import os
import struct
import numpy as np

TOK_HEADER_SIZE = 64
FIB_MULT = 0x9E3779B97F4A7C15


# ---------------------------------------------------------------------------
# Alignment, atomic output, and GPT-2 byte-to-unicode table
# ---------------------------------------------------------------------------

def align64(n: int) -> int:
    return (n + 63) & ~63


def pad_to(f, align: int) -> int:
    pos = f.tell()
    rem = pos % align
    if rem != 0:
        f.write(b"\x00" * (align - rem))
        pos += align - rem
    return pos


def pad64(f) -> int:
    return pad_to(f, 64)


def bytes_to_unicode() -> dict[int, str]:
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


@contextlib.contextmanager
def atomic_output(out_path: str):
    """Binary output file that appears at out_path only when the block ends
    without an error. The bytes go to a temporary file in the same directory
    (same filesystem, so the rename is atomic), which then replaces out_path.
    On any error the temporary file is removed and an existing out_path keeps
    its bytes."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp_path = f"{out_path}.tmp{os.getpid()}"
    out = open(tmp_path, "xb")
    try:
        with out:
            yield out
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp_path, out_path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(tmp_path)
        raise


# ---------------------------------------------------------------------------
# Pure-NumPy GGML dequantizers (F32, F16, BF16, Q4_0, Q8_0, Q4_K, Q6_K)
# ---------------------------------------------------------------------------

def _dequant_f32(raw: bytes, n_elems: int) -> np.ndarray:
    return np.frombuffer(raw, dtype="<f4", count=n_elems).copy()


def _dequant_f16(raw: bytes, n_elems: int) -> np.ndarray:
    return np.frombuffer(raw, dtype="<f2", count=n_elems).astype(np.float32)


def _dequant_bf16(raw: bytes, n_elems: int) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2", count=n_elems)
    return (u16.astype(np.uint32) << 16).view(np.float32)


def _dequant_q4_0(raw: bytes, n_elems: int) -> np.ndarray:
    """GGML Q4_0: 32 elements per 18-byte block (fp16 d + 16 packed nibble bytes)."""
    nb = n_elems // 32
    blk = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 18)
    d = blk[:, 0:2].copy().view("<f2").astype(np.float32)
    qs = blk[:, 2:18]
    lo = (qs & 0x0F).astype(np.int16) - 8
    hi = (qs >> 4).astype(np.int16) - 8
    return (np.concatenate([lo, hi], axis=1).astype(np.float32) * d).reshape(-1)


def _dequant_q8_0(raw: bytes, n_elems: int) -> np.ndarray:
    """GGML Q8_0: 32 elements per 34-byte block (fp16 d + 32 int8 quants)."""
    nb = n_elems // 32
    blk = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 34)
    d = blk[:, 0:2].copy().view("<f2").astype(np.float32)
    qs = blk[:, 2:34].view(np.int8).astype(np.float32)
    return (qs * d).reshape(-1)


def _dequant_q4_k(raw: bytes, n_elems: int) -> np.ndarray:
    """GGML Q4_K: 256 elements per 144-byte superblock."""
    nb = n_elems // 256
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 144)
    d = arr[:, 0:2].copy().view("<f2").astype(np.float32)
    dmin = arr[:, 2:4].copy().view("<f2").astype(np.float32)
    sc = arr[:, 4:16]
    qs = arr[:, 16:144]

    scales = np.empty((nb, 8), dtype=np.float32)
    mins = np.empty((nb, 8), dtype=np.float32)
    for j in range(4):
        scales[:, j] = (sc[:, j] & 63).astype(np.float32)
        mins[:, j] = (sc[:, j + 4] & 63).astype(np.float32)
    for j in range(4, 8):
        scales[:, j] = ((sc[:, j + 4] & 0xF) | ((sc[:, j - 4] >> 6) << 4)).astype(np.float32)
        mins[:, j] = ((sc[:, j + 4] >> 4) | ((sc[:, j] >> 6) << 4)).astype(np.float32)

    ds = d * scales
    dm = dmin * mins

    out = np.empty((nb, 256), dtype=np.float32)
    for g in range(4):
        q = qs[:, g * 32 : (g + 1) * 32]
        lo = (q & 0xF).astype(np.float32)
        hi = (q >> 4).astype(np.float32)
        out[:, g * 64 : g * 64 + 32] = ds[:, 2 * g : 2 * g + 1] * lo - dm[:, 2 * g : 2 * g + 1]
        out[:, g * 64 + 32 : g * 64 + 64] = ds[:, 2 * g + 1 : 2 * g + 2] * hi - dm[:, 2 * g + 1 : 2 * g + 2]
    return out.reshape(-1)


def _dequant_q5_k(raw: bytes, n_elems: int) -> np.ndarray:
    """GGML Q5_K: 256 elements per 176-byte superblock."""
    nb = n_elems // 256
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 176)
    d = arr[:, 0:2].copy().view("<f2").astype(np.float32)
    dmin = arr[:, 2:4].copy().view("<f2").astype(np.float32)
    sc = arr[:, 4:16]
    qh = arr[:, 16:48]
    qs = arr[:, 48:176]

    scales = np.empty((nb, 8), dtype=np.float32)
    mins = np.empty((nb, 8), dtype=np.float32)
    for j in range(4):
        scales[:, j] = (sc[:, j] & 63).astype(np.float32)
        mins[:, j] = (sc[:, j + 4] & 63).astype(np.float32)
    for j in range(4, 8):
        scales[:, j] = ((sc[:, j + 4] & 0xF) | ((sc[:, j - 4] >> 6) << 4)).astype(np.float32)
        mins[:, j] = ((sc[:, j + 4] >> 4) | ((sc[:, j] >> 6) << 4)).astype(np.float32)

    ds = d * scales
    dm = dmin * mins

    out = np.empty((nb, 256), dtype=np.float32)
    for g in range(4):
        q = qs[:, g * 32 : (g + 1) * 32]
        h_lo = ((qh >> (2 * g)) & 1) << 4
        h_hi = ((qh >> (2 * g + 1)) & 1) << 4
        lo = ((q & 0xF) | h_lo).astype(np.float32)
        hi = ((q >> 4) | h_hi).astype(np.float32)
        out[:, g * 64 : g * 64 + 32] = ds[:, 2 * g : 2 * g + 1] * lo - dm[:, 2 * g : 2 * g + 1]
        out[:, g * 64 + 32 : g * 64 + 64] = ds[:, 2 * g + 1 : 2 * g + 2] * hi - dm[:, 2 * g + 1 : 2 * g + 2]
    return out.reshape(-1)


def _dequant_q6_k(raw: bytes, n_elems: int) -> np.ndarray:
    """GGML Q6_K: 256 elements per 210-byte superblock."""
    nb = n_elems // 256
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 210)
    ql = arr[:, 0:128]
    qh = arr[:, 128:192]
    sc = arr[:, 192:208].view(np.int8).astype(np.float32)
    d = arr[:, 208:210].copy().view("<f2").astype(np.float32)

    out = np.empty((nb, 256), dtype=np.float32)
    for half in range(2):
        ql_h = ql[:, half * 64 : (half + 1) * 64]
        qh_h = qh[:, half * 32 : (half + 1) * 32]
        sc_h = sc[:, half * 8 : (half + 1) * 8]

        q1 = ((ql_h[:, 0:32] & 0xF) | (((qh_h >> 0) & 3) << 4)).astype(np.int16) - 32
        q2 = ((ql_h[:, 32:64] & 0xF) | (((qh_h >> 2) & 3) << 4)).astype(np.int16) - 32
        q3 = ((ql_h[:, 0:32] >> 4) | (((qh_h >> 4) & 3) << 4)).astype(np.int16) - 32
        q4 = ((ql_h[:, 32:64] >> 4) | (((qh_h >> 6) & 3) << 4)).astype(np.int16) - 32

        base = half * 128
        for l_half, q_arr, sc_off in ((0, q1, 0), (32, q2, 2), (64, q3, 4), (96, q4, 6)):
            s0 = d * sc_h[:, sc_off : sc_off + 1]
            s1 = d * sc_h[:, sc_off + 1 : sc_off + 2]
            out[:, base + l_half : base + l_half + 16] = s0 * q_arr[:, 0:16]
            out[:, base + l_half + 16 : base + l_half + 32] = s1 * q_arr[:, 16:32]
    return out.reshape(-1)


_NUMPY_GGML_TRAITS = {
    0: ("F32", 1, 4, False, _dequant_f32),
    1: ("F16", 1, 2, False, _dequant_f16),
    2: ("Q4_0", 32, 18, True, _dequant_q4_0),
    8: ("Q8_0", 32, 34, True, _dequant_q8_0),
    12: ("Q4_K", 256, 144, True, _dequant_q4_k),
    13: ("Q5_K", 256, 176, True, _dequant_q5_k),
    14: ("Q6_K", 256, 210, True, _dequant_q6_k),
    30: ("BF16", 1, 2, False, _dequant_bf16),
}


# ---------------------------------------------------------------------------
# libggml-base.so ctypes binding + NumPy fallback GgmlDequantizer & GGUFReader
# ---------------------------------------------------------------------------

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
    """GGML tensor dequantizer supporting optional libggml-base.so ctypes and
    built-in pure-NumPy F32/F16/BF16/Q4_0/Q8_0/Q4_K/Q6_K dequantizers."""

    def __init__(self, lib_path: str | None = None):
        self.lib = None
        if lib_path is not None:
            self.lib = ctypes.CDLL(lib_path)
            self.lib.ggml_get_type_traits.argtypes = [ctypes.c_int]
            self.lib.ggml_get_type_traits.restype = ctypes.POINTER(GgmlTypeTraits)
        self._cache: dict[int, tuple] = {}

    def traits(self, ttype: int):
        if ttype not in self._cache:
            if self.lib is not None:
                tr = self.lib.ggml_get_type_traits(ttype).contents
                self._cache[ttype] = (
                    tr.type_name.decode("utf-8"),
                    int(tr.blck_size),
                    int(tr.type_size),
                    bool(tr.is_quantized),
                    tr.to_float,
                )
            elif ttype in _NUMPY_GGML_TRAITS:
                self._cache[ttype] = _NUMPY_GGML_TRAITS[ttype]
            else:
                raise ValueError(
                    f"Unsupported GGML tensor type {ttype} without libggml-base.so"
                )
        return self._cache[ttype]

    def row_bytes(self, ttype: int, n_elems: int) -> int:
        _, blck, tsize, _, _ = self.traits(ttype)
        assert n_elems % blck == 0, f"n_elems={n_elems} not divisible by blck={blck}"
        return (n_elems // blck) * tsize

    def to_f32(self, raw: bytes, ttype: int, n_elems: int) -> np.ndarray:
        if ttype == 0:  # F32 fast path
            return np.frombuffer(raw, dtype="<f4", count=n_elems).copy()
        name, blck, tsize, _, fn = self.traits(ttype)
        expected = (n_elems // blck) * tsize
        assert len(raw) == expected, f"type {name}: len={len(raw)} != expected={expected}"
        if self.lib is not None:
            out = np.empty(n_elems, dtype="<f4")
            fn(ctypes.c_char_p(raw), out.ctypes.data_as(ctypes.c_void_p), ctypes.c_int64(n_elems))
            return out
        return fn(raw, n_elems)


class GGUFReader:
    """Minimal GGUF v3 reader with row-chunked & MoE-expert F32 dequantization."""

    def __init__(self, path: str, deq: GgmlDequantizer | None = None):
        self.path = path
        self.deq = deq if deq is not None else GgmlDequantizer(None)
        self.f = open(path, "rb")
        magic = self.f.read(4)
        assert magic == b"GGUF", f"Bad GGUF magic: {magic}"
        ver, n_tensors, n_kv = struct.unpack("<IQQ", self.f.read(20))
        self.meta: dict[str, object] = {}
        for _ in range(n_kv):
            k = self._read_str()
            vt = struct.unpack("<I", self.f.read(4))[0]
            self.meta[k] = self._read_val(vt)
        self.alignment = int(self.meta.get("general.alignment", 32))
        self.tensors: dict[str, tuple] = {}
        for _ in range(n_tensors):
            name = self._read_str()
            ndims = struct.unpack("<I", self.f.read(4))[0]
            dims = struct.unpack(f"<{ndims}Q", self.f.read(8 * ndims))
            ttype = struct.unpack("<I", self.f.read(4))[0]
            offset = struct.unpack("<Q", self.f.read(8))[0]
            self.tensors[name] = (dims, ttype, offset)
        pos = self.f.tell()
        self.data_offset = (pos + self.alignment - 1) & ~(self.alignment - 1)
        self.data_start = self.data_offset

    def _read_str(self) -> str:
        n = struct.unpack("<Q", self.f.read(8))[0]
        return self.f.read(n).decode("utf-8", errors="replace")

    def _read_val(self, vt: int):
        if vt == 0:
            return struct.unpack("<B", self.f.read(1))[0]
        if vt == 1:
            return struct.unpack("<b", self.f.read(1))[0]
        if vt == 2:
            return struct.unpack("<H", self.f.read(2))[0]
        if vt == 3:
            return struct.unpack("<h", self.f.read(2))[0]
        if vt == 4:
            return struct.unpack("<I", self.f.read(4))[0]
        if vt == 5:
            return struct.unpack("<i", self.f.read(4))[0]
        if vt == 6:
            return struct.unpack("<f", self.f.read(4))[0]
        if vt == 7:
            return bool(struct.unpack("<B", self.f.read(1))[0])
        if vt == 8:
            return self._read_str()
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
        if vt == 10:
            return struct.unpack("<Q", self.f.read(8))[0]
        if vt == 11:
            return struct.unpack("<q", self.f.read(8))[0]
        if vt == 12:
            return struct.unpack("<d", self.f.read(8))[0]
        raise ValueError(f"Unknown GGUF vtype {vt}")

    def shape(self, name: str) -> tuple[int, ...]:
        """Return NumPy row-major shape (reversed from GGML ne0, ne1, ...)."""
        dims = self.tensors[name][0]
        return tuple(reversed(dims))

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
        if len(dims) == 3:
            return arr.reshape(dims[2], dims[1], dims[0])
        return arr

    def read_f32_1d(self, name: str) -> np.ndarray:
        return self.read_f32(name).reshape(-1)

    def read_f32_rows(self, name: str, r0: int, r1: int) -> np.ndarray:
        dims, ttype, _ = self.tensors[name]
        assert len(dims) == 2
        K = dims[0]
        assert 0 <= r0 < r1 <= dims[1]
        rb = self.deq.row_bytes(ttype, K)
        raw = self.read_raw(name, r0 * rb, (r1 - r0) * rb)
        arr = self.deq.to_f32(raw, ttype, (r1 - r0) * K)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values in {name}[{r0}:{r1}]!")
        return arr.reshape(r1 - r0, K)

    read_rows_f32 = read_f32_rows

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

    def close(self) -> None:
        self.f.close()

    def __enter__(self) -> "GGUFReader":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Row-wise quantizers (Q4_0 and Q2_0)
# ---------------------------------------------------------------------------

def quantize_q4_0_rows(w: np.ndarray) -> bytes:
    """Row-wise Q4_0 matching vk_q4_gemm/lfm3_q4_gemv: [K/2 nibbles][K/32 fp16 scales]."""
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


def quantize_q2_0_rows(w: np.ndarray, *, mse_iters: int = 0) -> bytes:
    """Row-wise split Q2_0 (block=64, 18 B = 2.25 bpw, ZERO LUTs):
      [K/4 bytes packed 2-bit quants][K/64 fp16 scales]
    Symmetric 4-level mapping: q in {0, 1, 2, 3}, w ~= d * (q - 1.5).
    If mse_iters > 0, refines d with Lloyd-Max alternating least squares;
    otherwise uses absmax / 1.5.
    """
    M, K = w.shape
    assert K % 64 == 0, f"K={K} not divisible by 64"
    nb = K // 64
    blocks = np.asarray(w, dtype=np.float32).reshape(M, nb, 64)
    if mse_iters > 0:
        if not np.all(np.isfinite(blocks)):
            raise ValueError("Non-finite F32 input in quantize_q2_0_rows!")
        d = np.sqrt(np.mean(blocks * blocks, axis=2)) * np.float32(0.65)
        for _ in range(mse_iters):
            nonzero = d > 0.0
            inv_d = np.where(nonzero, 1.0 / np.where(nonzero, d, 1.0), 0.0)
            qf = np.clip(np.rint(blocks * inv_d[:, :, None] + 1.5), 0.0, 3.0) - 1.5
            num = np.sum(blocks * qf, axis=2)
            den = np.sum(qf * qf, axis=2)
            d = np.where(den > 0.0, num / np.where(den > 0.0, den, 1.0), 0.0)
            d = np.maximum(d, 0.0)
        scale_f16 = d.astype(np.float16)
    else:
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


# ---------------------------------------------------------------------------
# Binary tensor writers (supporting both GGUFReader and SafetensorsReader)
# ---------------------------------------------------------------------------

def _to_offset(byte_off: int, gpu_base: int | None) -> int:
    if gpu_base is None:
        return byte_off
    rel = byte_off - gpu_base
    assert rel >= 0 and (rel & 3) == 0, f"Unaligned offset {byte_off} vs {gpu_base}"
    return rel >> 2


def write_f32(out, arr: np.ndarray, *, gpu_base: int | None = None, check_finite: bool = True) -> int:
    if check_finite and not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite F32 tensor in write_f32!")
    off = pad64(out)
    out.write(np.ascontiguousarray(arr, dtype="<f4").tobytes())
    return _to_offset(off, gpu_base)


def write_q4(
    out,
    reader,
    name: str,
    *,
    gpu_base: int | None = None,
    expected_shape: tuple[int, int] | None = None,
    chunk_rows: int = 2048,
) -> int:
    off = pad64(out)
    shape = reader.shape(name)
    if expected_shape is not None:
        assert shape == expected_shape, f"{name}: expected {expected_shape}, got {shape}"
    M = shape[0]
    for r0 in range(0, M, chunk_rows):
        r1 = min(r0 + chunk_rows, M)
        w = reader.read_rows_f32(name, r0, r1)
        out.write(quantize_q4_0_rows(w))
    return _to_offset(off, gpu_base)


def write_q4_concat(
    out,
    reader,
    items,
    *,
    gpu_base: int | None = None,
    chunk_rows: int = 2048,
) -> int:
    off = pad64(out)
    for item in items:
        if isinstance(item, tuple):
            name, expected_shape = item
        else:
            name, expected_shape = item, None
        shape = reader.shape(name)
        if expected_shape is not None:
            assert shape == expected_shape, f"{name}: expected {expected_shape}, got {shape}"
        M = shape[0]
        for r0 in range(0, M, chunk_rows):
            r1 = min(r0 + chunk_rows, M)
            w = reader.read_rows_f32(name, r0, r1)
            out.write(quantize_q4_0_rows(w))
    return _to_offset(off, gpu_base)


# ---------------------------------------------------------------------------
# Unified tokenizer blob builder for all 5 exporters
# ---------------------------------------------------------------------------

def build_tokenizer_blob(
    *,
    tok_json_path: str | None = None,
    tokens: list[str] | None = None,
    merges: list | None = None,
    token_types: list[int] | None = None,
    vocab_size: int | None = None,
    mode: str = "gpt2",
    layout: str = "asmbin",
    ht_bits: int = 19,
    header_vocab_field: int = 0,
    require_all_256_bytes: bool = False,
    return_stats: bool = False,
):
    """Build a binary tokenizer section for any llm-asm exporter.

    Supports:
      - Sources: HuggingFace tokenizer.json (`tok_json_path`) OR GGUF metadata
        lists (`tokens`, `merges`, optional `token_types`).
      - Encodings: `mode="gpt2"` (GPT-2 byte-level) or `mode="sentencepiece"`
        (U+2581 space + <0xXX> byte fallbacks).
      - Layouts:
        * `layout="asmbin"` (Qwen3 .asmbin & LFM3 .lfm3bin):
            Header 64B: <4Q (off_b2t, off_offs, off_bytes, off_ht)
            Sections (64B aligned, total padded to 64B):
              byte_to_tok[256], tok_offsets[V+1], tok_bytes,
              ht[1<<ht_bits] of (<u8 key=(a<<32)|b, <u4 merged_id, <u4 rank),
              empty sentinel rank == 0xFFFFFFFF.
        * `layout="gguf_v1"` (Gemma4 .g4bin, Inkling2 .ik2bin, MiniCPM5 .mc5bin):
            Header 64B: <8Q (off_offs, off_bytes, off_b2t, off_ht,
                             len(tok_bytes), n_merges_ok, ht_size, header_vocab_field)
            Sections (64B aligned):
              tok_offsets[V+1], tok_bytes, byte_to_tok[256],
              ht[1<<ht_bits] of (<u4 a, <u4 b, <u4 ab, <u4 rank+1),
              empty sentinel rank+1 == 0.
    """
    ht_size = 1 << ht_bits
    ht_mask = ht_size - 1

    if tok_json_path is not None:
        with open(tok_json_path, "r", encoding="utf-8") as f:
            tj = json.load(f)
        vocab = tj["model"]["vocab"]
        merges_list = tj["model"]["merges"]
        added_tokens = tj.get("added_tokens", [])
        if vocab_size is None:
            vocab_size = len(vocab)

        b2u = bytes_to_unicode()
        u2b = {v: k for k, v in b2u.items()}
        byte_to_tok = np.array([vocab[b2u[b]] for b in range(256)], dtype="<u4")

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
        str_to_id = vocab
    else:
        assert tokens is not None, "Either tok_json_path or tokens must be provided"
        merges_list = merges if merges is not None else []
        vocab_size = len(tokens) if vocab_size is None else vocab_size
        ttypes = token_types if token_types is not None else [1] * vocab_size

        tok_bytes_ba = bytearray()
        tok_offsets = np.zeros(vocab_size + 1, dtype="<u4")
        str_to_id = {}
        byte_to_tok = np.zeros(256, dtype="<u4")

        if mode == "sentencepiece":
            for tid, s in enumerate(tokens):
                str_to_id[s] = tid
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
                tok_offsets[tid] = len(tok_bytes_ba)
                tok_bytes_ba.extend(b)
        elif mode == "gpt2":
            b2u = bytes_to_unicode()
            u2b = {v: k for k, v in b2u.items()}
            seen_bytes = set()
            for tid, (s, tt) in enumerate(zip(tokens, ttypes)):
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
                tok_offsets[tid] = len(tok_bytes_ba)
                tok_bytes_ba.extend(b)
            if require_all_256_bytes:
                assert len(seen_bytes) == 256, f"Only {len(seen_bytes)}/256 single-byte tokens mapped!"
        else:
            raise ValueError(f"Unsupported tokenizer mode: {mode}")

        tok_offsets[vocab_size] = len(tok_bytes_ba)
        tok_bytes = bytes(tok_bytes_ba)

    # Build Fibonacci open-addressing merge hash table
    max_probe = 0
    total_probes = 0
    n_merges_ok = 0
    skipped = 0

    if layout == "asmbin":
        ht_keys = np.zeros(ht_size, dtype="<u8")
        ht_merged = np.zeros(ht_size, dtype="<u4")
        ht_rank = np.full(ht_size, 0xFFFFFFFF, dtype="<u4")

        for rank, mg in enumerate(merges_list):
            if isinstance(mg, (list, tuple)):
                a_s, b_s = mg[0], mg[1]
            else:
                parts = mg.split(" ", 1)
                if len(parts) != 2:
                    skipped += 1
                    continue
                a_s, b_s = parts[0], parts[1]
            ia = str_to_id.get(a_s)
            ib = str_to_id.get(b_s)
            ic = str_to_id.get(a_s + b_s)
            if ia is None or ib is None or ic is None:
                skipped += 1
                continue
            key = (ia << 32) | ib
            slot = ((key * FIB_MULT) & 0xFFFFFFFFFFFFFFFF) >> (64 - ht_bits)
            probes = 1
            while ht_rank[slot] != 0xFFFFFFFF:
                slot = (slot + 1) & ht_mask
                probes += 1
            ht_keys[slot] = key
            ht_merged[slot] = ic
            ht_rank[slot] = rank
            total_probes += probes
            n_merges_ok += 1
            if probes > max_probe:
                max_probe = probes

        ht_dtype = np.dtype([("key", "<u8"), ("merged_id", "<u4"), ("rank", "<u4")])
        ht_arr = np.empty(ht_size, dtype=ht_dtype)
        ht_arr["key"] = ht_keys
        ht_arr["merged_id"] = ht_merged
        ht_arr["rank"] = ht_rank
        ht_bytes = ht_arr.tobytes()

        off_b2t = TOK_HEADER_SIZE
        off_offs = align64(off_b2t + byte_to_tok.nbytes)
        off_bytes = align64(off_offs + tok_offsets.nbytes)
        off_ht = align64(off_bytes + len(tok_bytes))
        total_size = align64(off_ht + len(ht_bytes))

        buf = bytearray(total_size)
        struct.pack_into("<QQQQ", buf, 0, off_b2t, off_offs, off_bytes, off_ht)
        buf[off_b2t : off_b2t + byte_to_tok.nbytes] = byte_to_tok.tobytes()
        buf[off_offs : off_offs + tok_offsets.nbytes] = tok_offsets.tobytes()
        buf[off_bytes : off_bytes + len(tok_bytes)] = tok_bytes
        buf[off_ht : off_ht + len(ht_bytes)] = ht_bytes
    elif layout == "gguf_v1":
        ht = np.zeros((ht_size, 4), dtype="<u4")
        for rank, mg in enumerate(merges_list):
            if isinstance(mg, (list, tuple)):
                a_s, b_s = mg[0], mg[1]
            else:
                parts = mg.split(" ", 1)
                if len(parts) != 2:
                    skipped += 1
                    continue
                a_s, b_s = parts[0], parts[1]
            ia = str_to_id.get(a_s)
            ib = str_to_id.get(b_s)
            ic = str_to_id.get(a_s + b_s)
            if ia is None or ib is None or ic is None:
                skipped += 1
                continue
            key = (ia << 32) | ib
            slot = ((key * FIB_MULT) & 0xFFFFFFFFFFFFFFFF) >> (64 - ht_bits)
            probes = 1
            while ht[slot, 3] != 0:
                slot = (slot + 1) & ht_mask
                probes += 1
            ht[slot, 0] = ia
            ht[slot, 1] = ib
            ht[slot, 2] = ic
            ht[slot, 3] = rank + 1
            total_probes += probes
            n_merges_ok += 1
            if probes > max_probe:
                max_probe = probes

        ht_bytes = ht.tobytes()
        off_offs = TOK_HEADER_SIZE
        off_bytes = align64(off_offs + tok_offsets.nbytes)
        off_b2t = align64(off_bytes + len(tok_bytes))
        off_ht = align64(off_b2t + byte_to_tok.nbytes)
        total_size = off_ht + len(ht_bytes)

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
            header_vocab_field,
        )
        buf[off_offs : off_offs + tok_offsets.nbytes] = tok_offsets.tobytes()
        buf[off_bytes : off_bytes + len(tok_bytes)] = tok_bytes
        buf[off_b2t : off_b2t + byte_to_tok.nbytes] = byte_to_tok.tobytes()
        buf[off_ht : off_ht + len(ht_bytes)] = ht_bytes
    else:
        raise ValueError(f"Unsupported tokenizer layout: {layout}")

    blob = bytes(buf)
    if return_stats:
        stats = {
            "n_merges_ok": n_merges_ok,
            "n_merges_total": len(merges_list),
            "skipped": skipped,
            "ht_size": ht_size,
            "avg_probe": total_probes / max(n_merges_ok, 1),
            "max_probe": max_probe,
            "tok_bytes_len": len(tok_bytes),
        }
        return blob, stats
    return blob
