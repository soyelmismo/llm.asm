#!/usr/bin/env python3
"""q35_format.py - .q35bin v1 container: header + LayerDesc[33] + section table.

Shared by export_qwen35.py (writer) and verify_qwen35_ref.py (reader).
Layout mirrors models/qwen35-4b/q35_constants.inc byte-for-byte.
"""
from __future__ import annotations

import struct

Q35_MAGIC = 0x50353351  # "Q35P"
Q35_VERSION = 1
HEADER_SIZE = 256
LAYER_DESC_SIZE = 64
OFF_LAYER_TABLE = 256
OFF_TOKENIZER_ALIGN = 4096

# Header field offsets (uint32 unless noted) - keep in sync with q35_constants.inc
H_MAGIC = 0
H_VERSION = 4
H_N_LAYERS = 8
H_DIM = 12
H_FFN = 16
H_VOCAB = 20
H_N_FULL = 24
H_N_REC = 28
H_FULL_HQ = 32
H_FULL_HKV = 36
H_FULL_HD = 40
H_SSM_HEADS = 44
H_SSM_KHEADS = 48
H_SSM_HD = 52
H_SSM_GROUPS = 56
H_SSM_TIME_RANK = 60
H_SSM_CONV_K = 64
H_EOS_ID = 68
H_FLAGS = 72
H_HT_BITS = 76
H_RMS_EPS = 80    # float32
H_ROPE_THETA = 84  # float32
H_ROPE_DIM = 88
H_KQ_SCALE = 92   # float32
H_OFF_LAYER_TABLE = 96   # uint64
H_OFF_TOKENIZER = 104   # uint64
H_TOKENIZER_BYTES = 112   # uint64
H_OFF_WEIGHTS = 120   # uint64 (4096B aligned)
H_WEIGHTS_BYTES = 128   # uint64
H_OFF_TOKEN_EMBD = 136   # uint64
H_TOKEN_EMBD_BYTES = 144   # uint64
H_OFF_OUTPUT_NORM = 152   # uint64
H_OFF_LM_HEAD = 160   # uint64
H_LM_HEAD_BYTES = 168   # uint64
H_TOTAL_FILE_BYTES = 176   # uint64
H_W_LM_HEAD = 184   # uint32 word offset inside weights
H_PAD0 = 188
H_OFF_NEXTN = 192   # uint64 (0 if MTP head absent)
H_NEXTN_BYTES = 200   # uint64

# LayerDesc[33], 64 B each - 16 uint32 per layer
LD_N_FIELDS = 16
LD_IS_FULL = 0
LD_OFF_ATTN_NORM = 1
LD_OFF_QKV = 2
LD_OFF_QGATE = 3
LD_OFF_OUT = 4
LD_OFF_QNORM = 5
LD_OFF_KNORM = 6
LD_OFF_FFN_NORM = 7
LD_OFF_POST_NORM = 8
LD_OFF_FFN_GATE = 9
LD_OFF_FFN_UP = 10
LD_OFF_FFN_DOWN = 11
LD_OFF_SSM_A = 12
LD_OFF_SSM_ALPHA = 13
LD_OFF_SSM_BETA = 14
LD_OFF_SSM_CONV = 15

# SSM-only tensors that do not fit the 16 LayerDesc fields live in a per-layer
# SSM side table right after the LayerDesc array (one 16 B entry per recurrent layer).
SSM_EXTRA_SIZE = 16  # 4 uint32 per recurrent layer
SX_OFF_DT_BIAS = 0
SX_OFF_NORM = 4
SX_OFF_OUT = 8
SX_OFF_PAD = 12


def pack_header(**f: int | float) -> bytes:
    h = bytearray(HEADER_SIZE)
    struct.pack_into("<I", h, H_MAGIC, Q35_MAGIC)
    struct.pack_into("<I", h, H_VERSION, Q35_VERSION)
    u32 = (
        "n_layers", "dim", "ffn", "vocab", "n_full", "n_rec", "full_hq", "full_hkv",
        "full_hd", "ssm_heads", "ssm_kheads", "ssm_hd", "ssm_groups", "ssm_time_rank",
        "ssm_conv_k", "eos_id", "ht_bits", "rope_dim",
    )
    offs = (
        H_N_LAYERS, H_DIM, H_FFN, H_VOCAB, H_N_FULL, H_N_REC, H_FULL_HQ, H_FULL_HKV,
        H_FULL_HD, H_SSM_HEADS, H_SSM_KHEADS, H_SSM_HD, H_SSM_GROUPS, H_SSM_TIME_RANK,
        H_SSM_CONV_K, H_EOS_ID, H_HT_BITS, H_ROPE_DIM,
    )
    for name, off in zip(u32, offs):
        struct.pack_into("<I", h, off, int(f[name]))
    struct.pack_into("<I", h, H_W_LM_HEAD, int(f.get("w_lm_head", 0)))
    struct.pack_into("<f", h, H_RMS_EPS, float(f["rms_eps"]))
    struct.pack_into("<f", h, H_ROPE_THETA, float(f["rope_theta"]))
    struct.pack_into("<f", h, H_KQ_SCALE, float(f["kq_scale"]))
    u64 = (
        "off_layer_table", "off_tokenizer", "tokenizer_bytes", "off_weights",
        "weights_bytes", "off_token_embd", "token_embd_bytes", "off_output_norm",
        "off_lm_head", "lm_head_bytes", "total_file_bytes", "off_nextn", "nextn_bytes",
    )
    offs = (
        H_OFF_LAYER_TABLE, H_OFF_TOKENIZER, H_TOKENIZER_BYTES, H_OFF_WEIGHTS,
        H_WEIGHTS_BYTES, H_OFF_TOKEN_EMBD, H_TOKEN_EMBD_BYTES, H_OFF_OUTPUT_NORM,
        H_OFF_LM_HEAD, H_LM_HEAD_BYTES, H_TOTAL_FILE_BYTES, H_OFF_NEXTN, H_NEXTN_BYTES,
    )
    for name, off in zip(u64, offs):
        struct.pack_into("<Q", h, off, int(f.get(name, 0)))
    return bytes(h)


def unpack_header(raw: bytes) -> dict:
    assert len(raw) >= HEADER_SIZE
    out = {"magic": struct.unpack_from("<I", raw, H_MAGIC)[0],
           "version": struct.unpack_from("<I", raw, H_VERSION)[0]}
    for name, off in (
        ("n_layers", H_N_LAYERS), ("dim", H_DIM), ("ffn", H_FFN), ("vocab", H_VOCAB),
        ("n_full", H_N_FULL), ("n_rec", H_N_REC), ("full_hq", H_FULL_HQ),
        ("full_hkv", H_FULL_HKV), ("full_hd", H_FULL_HD), ("ssm_heads", H_SSM_HEADS),
        ("ssm_kheads", H_SSM_KHEADS), ("ssm_hd", H_SSM_HD), ("ssm_groups", H_SSM_GROUPS),
        ("ssm_time_rank", H_SSM_TIME_RANK), ("ssm_conv_k", H_SSM_CONV_K),
        ("eos_id", H_EOS_ID), ("ht_bits", H_HT_BITS), ("rope_dim", H_ROPE_DIM),
        ("w_lm_head", H_W_LM_HEAD),
    ):
        out[name] = struct.unpack_from("<I", raw, off)[0]
    out["rms_eps"] = struct.unpack_from("<f", raw, H_RMS_EPS)[0]
    out["rope_theta"] = struct.unpack_from("<f", raw, H_ROPE_THETA)[0]
    out["kq_scale"] = struct.unpack_from("<f", raw, H_KQ_SCALE)[0]
    for name, off in (
        ("off_layer_table", H_OFF_LAYER_TABLE), ("off_tokenizer", H_OFF_TOKENIZER),
        ("tokenizer_bytes", H_TOKENIZER_BYTES), ("off_weights", H_OFF_WEIGHTS),
        ("weights_bytes", H_WEIGHTS_BYTES), ("off_token_embd", H_OFF_TOKEN_EMBD),
        ("token_embd_bytes", H_TOKEN_EMBD_BYTES), ("off_output_norm", H_OFF_OUTPUT_NORM),
        ("off_lm_head", H_OFF_LM_HEAD), ("lm_head_bytes", H_LM_HEAD_BYTES),
        ("total_file_bytes", H_TOTAL_FILE_BYTES), ("off_nextn", H_OFF_NEXTN),
        ("nextn_bytes", H_NEXTN_BYTES),
    ):
        out[name] = struct.unpack_from("<Q", raw, off)[0]
    return out


def pack_layer_desc(fields: list[int]) -> bytes:
    assert len(fields) == LD_N_FIELDS
    return struct.pack("<16I", *fields)


def unpack_layer_desc(raw: bytes) -> list[int]:
    return list(struct.unpack("<16I", raw))
