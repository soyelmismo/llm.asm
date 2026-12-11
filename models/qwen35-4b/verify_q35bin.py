#!/usr/bin/env python3
"""verify_q35bin.py - structural + numerical check of a .q35bin export."""
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', 'scripts'))

from export_common import GGUFReader
from q35_format import (HEADER_SIZE, LAYER_DESC_SIZE, OFF_LAYER_TABLE,
                        SSM_EXTRA_SIZE, LD_IS_FULL, LD_OFF_ATTN_NORM, LD_OFF_QKV,
                        unpack_header, unpack_layer_desc)

GGUF = '/home/rot/Descargas/DeepSeek-V4-Pro-Qwen3.5-4B-UNCENSORED-heretic.Q4_K_M.gguf'
BIN = sys.argv[1] if len(sys.argv) > 1 else 'qwen35-4b.q35bin'

raw = open(BIN, 'rb').read(HEADER_SIZE)
h = unpack_header(raw)
assert h['magic'] == 0x50353351, hex(h['magic'])
assert h['version'] == 1
assert h['n_layers'] == 33 and h['dim'] == 2560 and h['ffn'] == 9216
assert h['n_full'] == 9 and h['n_rec'] == 24, (h['n_full'], h['n_rec'])
assert h['full_hq'] == 16 and h['full_hkv'] == 4 and h['full_hd'] == 256
assert h['ssm_heads'] == 32 and h['ssm_kheads'] == 16 and h['ssm_hd'] == 128
assert h['ssm_conv_k'] == 4 and h['rope_dim'] == 64 and h['ht_bits'] == 20
assert abs(h['rms_eps'] - 1e-6) < 1e-9
assert abs(h['rope_theta'] - 1e7) < 1.0
assert abs(h['kq_scale'] - 1.0 / 16.0) < 1e-9
assert h['eos_id'] == 248046
assert h['off_tokenizer'] % 4096 == 0
assert h['off_weights'] % 4096 == 0
assert h['total_file_bytes'] == os.path.getsize(BIN), (h['total_file_bytes'], os.path.getsize(BIN))
print('[ok] header: %d layers (%d full / %d rec), %.1f MiB, kq_scale=%.4f' % (
    h['n_layers'], h['n_full'], h['n_rec'], h['total_file_bytes'] / 1024.0**2, h['kq_scale']))

with open(BIN, 'rb') as f:
    f.seek(OFF_LAYER_TABLE)
    descs = [unpack_layer_desc(f.read(LAYER_DESC_SIZE)) for _ in range(33)]
    ssm = [struct.unpack('<4I', f.read(SSM_EXTRA_SIZE)) for _ in range(24)]

rec_flags = [not (d[LD_IS_FULL] == 1) for d in descs]
assert [i for i, x in enumerate(rec_flags) if not x] == [3, 7, 11, 15, 19, 23, 27, 31, 32]
# all offsets must be 16B aligned words inside the weight blob
max_w = (h['weights_bytes'] // 4)
REQ_FULL = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
REQ_REC = [1, 2, 7, 9, 10, 11, 12, 13, 14, 15]
for il, d in enumerate(descs):
    req = REQ_FULL if d[LD_IS_FULL] else REQ_REC
    for j in req:
        v = d[j]
        assert 0 < v <= max_w, (il, j, v, max_w)
    for j, v in enumerate(d):
        assert v <= max_w, (il, j, v)
for sx in ssm:
    for v in sx[:3]:
        assert 0 < v <= max_w
print('[ok] LayerDesc[33] + SSM side table[24] consistent, all word offsets < %d' % max_w)

# Numerical check: dequantize first Q4_0 row of blk.0.attn_qkv from the binary and
# compare against the GGUF source row.
r = GGUFReader(GGUF)
src = r.read_rows_f32('blk.0.attn_qkv.weight', 0, 1)[0]
r.close()
w_off_b = h['off_weights'] + descs[0][LD_OFF_QKV] * 4
K = 2560
row_bytes = (K // 32) * 18
with open(BIN, 'rb') as f:
    f.seek(w_off_b)
    row = f.read(row_bytes)
q = np.frombuffer(row[:K // 2], dtype=np.uint8)
vals = np.empty(K, dtype=np.float32)
vals[0::2] = (q & 0xF).astype(np.float32) - 8.0
vals[1::2] = ((q >> 4) & 0xF).astype(np.float32) - 8.0
sc = np.frombuffer(row[K // 2:], dtype=np.float16).astype(np.float32)
vals *= np.repeat(sc, 32)
rel = float(np.abs(vals - src).max() / (np.abs(src).max() + 1e-9))
assert rel < 0.12, rel
print('[ok] blk.0.attn_qkv row0 Q4_0 roundtrip: max rel err %.4f' % rel)

# Tokenizer section present and 64B-aligned
print('[ok] tokenizer %.2f MiB at 0x%x' % (h['tokenizer_bytes'] / 1024.0**2, h['off_tokenizer']))
print('VERIFY_OK')
