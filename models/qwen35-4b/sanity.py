import sys
sys.path.insert(0, '.')
sys.path.insert(0, '../../scripts')
from export_common import GGUFReader

GGUF = '/home/rot/Descargas/DeepSeek-V4-Pro-Qwen3.5-4B-UNCENSORED-heretic.Q4_K_M.gguf'
r = GGUFReader(GGUF)
print('rope_theta=%.1f eps=%.9f' % (r.meta['qwen35.rope.freq_base'],
                                   r.meta['qwen35.attention.layer_norm_rms_epsilon']))
print('q4k row bytes K=2560:', (2560 // 256) * 144)
for n in ('blk.0.attn_qkv.weight', 'blk.3.attn_q.weight', 'blk.0.ssm_out.weight',
          'blk.0.ssm_conv1d.weight', 'blk.0.ssm_alpha.weight', 'token_embd.weight'):
    print(n, 'shape', r.shape(n), 'ttype', r.tensors[n][1])
r.close()
