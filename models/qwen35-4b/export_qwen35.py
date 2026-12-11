#!/usr/bin/env python3
"""export_qwen35.py - Qwen3.5-4B GGUF -> .q35bin v1 (Q4_0 row-wise + F32 SSM)."""
from __future__ import annotations

import os
import struct
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', 'scripts'))

from export_common import (GGUFReader, build_tokenizer_blob, pad64,
                           quantize_q4_0_rows, write_f32, write_q4)
from q35_format import (HEADER_SIZE, LAYER_DESC_SIZE, OFF_LAYER_TABLE,
                        OFF_TOKENIZER_ALIGN, SSM_EXTRA_SIZE, SX_OFF_DT_BIAS,
                        SX_OFF_NORM, SX_OFF_OUT, LD_N_FIELDS, pack_header,
                        pack_layer_desc)

HT_BITS = 20
N_LAYERS = 33
DIM = 2560
FFN = 9216
VOCAB = 248320
CONV_K = 4
ZERO = bytes(0)


def pad_to(out, align):
    pos = out.tell()
    new = (pos + align - 1) & ~(align - 1)
    if new > pos:
        out.write(bytes(new - pos))
    return new


def q4_row_bytes(k):
    return (k // 32) * 18


def main():
    if len(sys.argv) != 3:
        print('usage: export_qwen35.py <model.gguf> <out.q35bin>')
        return 2
    gguf_path, out_path = sys.argv[1], sys.argv[2]
    t0 = time.monotonic()
    r = GGUFReader(gguf_path)
    m = r.meta

    rec_flags = m['qwen35.attention.recurrent_layers']
    assert len(rec_flags) == N_LAYERS
    n_rec = sum(1 for x in rec_flags if x)
    n_full = N_LAYERS - n_rec
    eos_id = int(m['tokenizer.ggml.eos_token_id'])
    eps = float(m['qwen35.attention.layer_norm_rms_epsilon'])
    theta = float(m['qwen35.rope.freq_base'])
    head_dim = int(m['qwen35.attention.key_length'])
    rope_dim = int(m['qwen35.rope.dimension_count'])
    kq_scale = 1.0 / (head_dim ** 0.5)

    with open(out_path, 'wb') as out:
        out.write(bytes(HEADER_SIZE + N_LAYERS * LAYER_DESC_SIZE + n_rec * SSM_EXTRA_SIZE))
        pad_to(out, OFF_TOKENIZER_ALIGN)

        tok_blob, tok_stats = build_tokenizer_blob(
            tokens=m['tokenizer.ggml.tokens'],
            merges=m['tokenizer.ggml.merges'],
            token_types=m['tokenizer.ggml.token_type'],
            vocab_size=VOCAB, mode='gpt2', layout='gguf_v1', ht_bits=HT_BITS,
            header_vocab_field=VOCAB, return_stats=True)
        out.write(tok_blob)
        tok_bytes = len(tok_blob)
        print('[q35] tokenizer %d/%d merges HT=2^%d %.2f MiB [%.1fs]' % (
            tok_stats['n_merges_ok'], tok_stats['n_merges_total'], HT_BITS,
            tok_bytes / 1024.0**2, time.monotonic() - t0), flush=True)

        off_w = pad_to(out, 4096)
        def wq(name):
            return write_q4(out, r, name, gpu_base=off_w)

        def wf(arr):
            return write_f32(out, arr, gpu_base=off_w)

        embd = wq('token_embd.weight')
        out_norm = wf(r.read_f32_1d('output_norm.weight'))
        lm_head = embd
        lm_head_bytes = VOCAB * q4_row_bytes(DIM)

        descs = []
        ssm_extra = []
        for il in range(N_LAYERS):
            p = 'blk.%d.' % il
            is_full = 0 if rec_flags[il] else 1
            f = [0] * LD_N_FIELDS
            f[0] = is_full
            f[1] = wf(r.read_f32_1d(p + 'attn_norm.weight'))
            f[7] = wf(r.read_f32_1d(p + 'post_attention_norm.weight'))
            f[9] = wq(p + 'ffn_gate.weight')
            f[10] = wq(p + 'ffn_up.weight')
            f[11] = wq(p + 'ffn_down.weight')
            if is_full:
                f[2] = wq(p + 'attn_q.weight')
                f[3] = wq(p + 'attn_k.weight')
                f[4] = wq(p + 'attn_v.weight')
                f[5] = wq(p + 'attn_output.weight')
                f[6] = wf(r.read_f32_1d(p + 'attn_q_norm.weight'))
                f[8] = wf(r.read_f32_1d(p + 'attn_k_norm.weight'))
            else:
                f[2] = wq(p + 'attn_qkv.weight')
                f[3] = wq(p + 'attn_gate.weight')   # GDN z gate [4096,2560]
                f[13] = wq(p + 'ssm_alpha.weight')
                f[14] = wq(p + 'ssm_beta.weight')
                f[15] = wq(p + 'ssm_out.weight')
                # vk_deltanet expects raw A_log and does -exp() itself; the GGUF
                # stores ssm_a already as -exp(A_log), so invert it.
                ssm_a = r.read_f32_1d(p + 'ssm_a')
                f[12] = wf(np.log(np.maximum(-ssm_a, 1e-30)).astype(np.float32))
                sx = [0, 0, 0, 0]
                sx[SX_OFF_DT_BIAS // 4] = wf(r.read_f32_1d(p + 'ssm_dt.bias'))
                sx[SX_OFF_NORM // 4] = wf(r.read_f32_1d(p + 'ssm_norm.weight'))
                conv = r.read_f32(p + 'ssm_conv1d.weight')
                # vk_deltanet reads one vec4 per channel: [lag3, lag2, lag1, lag0].
                # GGUF rows are already [C, 4] with w[0]=lag3 .. w[3]=lag0, so keep
                # row-major order (channel-major, 4 consecutive taps per channel).
                sx[SX_OFF_OUT // 4] = wf(np.ascontiguousarray(conv).reshape(-1))
                ssm_extra.append(sx)
            descs.append(f)
            print('[q35] layer %2d %s [%.1fs]' % (
                il, 'full' if is_full else 'rec ', time.monotonic() - t0), flush=True)

        weights_bytes = out.tell() - off_w
        total = out.tell()

        hdr = pack_header(
            n_layers=N_LAYERS, dim=DIM, ffn=FFN, vocab=VOCAB, n_full=n_full, n_rec=n_rec,
            full_hq=16, full_hkv=4, full_hd=head_dim, ssm_heads=32, ssm_kheads=16,
            ssm_hd=128, ssm_groups=16, ssm_time_rank=32, ssm_conv_k=CONV_K,
            eos_id=eos_id, ht_bits=HT_BITS, rope_dim=rope_dim, w_lm_head=lm_head,
            rms_eps=eps, rope_theta=theta, kq_scale=kq_scale,
            off_layer_table=OFF_LAYER_TABLE, off_tokenizer=OFF_TOKENIZER_ALIGN,
            tokenizer_bytes=tok_bytes, off_weights=off_w, weights_bytes=weights_bytes,
            off_token_embd=embd, token_embd_bytes=lm_head_bytes,
            off_output_norm=out_norm, off_lm_head=lm_head, lm_head_bytes=lm_head_bytes,
            total_file_bytes=total, off_nextn=0, nextn_bytes=0)
        assert len(hdr) == HEADER_SIZE
        out.seek(0)
        out.write(hdr)

        out.seek(OFF_LAYER_TABLE)
        for f in descs:
            out.write(pack_layer_desc(f))
        for sx in ssm_extra:
            out.write(struct.pack('<4I', *sx))

    r.close()
    print('[q35] weights %.1f MiB total %.1f MiB %.1fs' % (
        weights_bytes / 1024.0**2, total / 1024.0**2, time.monotonic() - t0), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
