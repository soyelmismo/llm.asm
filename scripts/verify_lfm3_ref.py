#!/usr/bin/env python3
"""
Pure-NumPy FP32 exact reference forward pass for LFM3-1.7B-Looped, reading
directly from BF16 model.safetensors + config.json.

Saves the final-position logits (float32[vocab_size]) to --out-logits and
prints the top-5 predicted token IDs and logit values.

Usage:
  python3 scripts/verify_lfm3_ref.py \
    --model-dir models/lfm3-1.7b-looped-bf16 \
    --tokens 124894,124899,6423,198,2822,124900 \
    --out-logits /tmp/lfm3_ref_logits.bin
"""

import argparse
import json
import os
import struct
import time
import numpy as np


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


def load_id_to_str(tok_json_path: str, vocab_size: int):
    if not os.path.exists(tok_json_path):
        return {}
    with open(tok_json_path, "r", encoding="utf-8") as f:
        tj = json.load(f)
    b2u = bytes_to_unicode()
    u2b = {v: k for k, v in b2u.items()}
    id2s = {}
    for piece, tid in tj["model"]["vocab"].items():
        if 0 <= tid < vocab_size:
            id2s[tid] = bytes(u2b[ch] for ch in piece).decode("utf-8", errors="replace")
    for at in tj.get("added_tokens", []):
        tid = at["id"]
        if 0 <= tid < vocab_size:
            id2s[tid] = at["content"]
    return id2s


class SafetensorsReader:
    def __init__(self, path: str):
        self.f = open(path, "rb")
        hlen = struct.unpack("<Q", self.f.read(8))[0]
        self.header = json.loads(self.f.read(hlen).decode("utf-8"))
        self.data_offset = 8 + hlen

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
        cols = shape[1]
        elem_size = {"BF16": 2, "F16": 2, "F32": 4}[dtype]
        start = info["data_offsets"][0] + r0 * cols * elem_size
        nbytes = (r1 - r0) * cols * elem_size
        self.f.seek(self.data_offset + start)
        raw = self.f.read(nbytes)
        return self._decode(raw, dtype, (r1 - r0, cols))

    def read_row_indices_f32(self, name: str, indices) -> np.ndarray:
        info = self.header[name]
        dtype = info["dtype"]
        cols = info["shape"][1]
        elem_size = {"BF16": 2, "F16": 2, "F32": 4}[dtype]
        base = self.data_offset + info["data_offsets"][0]
        rows = []
        for idx in indices:
            self.f.seek(base + int(idx) * cols * elem_size)
            raw = self.f.read(cols * elem_size)
            rows.append(self._decode(raw, dtype, (cols,)))
        return np.stack(rows, axis=0)

    @staticmethod
    def _decode(raw: bytes, dtype: str, shape) -> np.ndarray:
        if dtype == "BF16":
            u16 = np.frombuffer(raw, dtype="<u2")
            return (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape)
        if dtype == "F16":
            return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape)
        if dtype == "F32":
            return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
        raise ValueError(f"Unsupported dtype {dtype}")

    def close(self):
        self.f.close()


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    var = np.mean(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(var + eps)) * weight


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def compute_rope(seq_len: int, head_dim: int, base: float, partial_rotary_factor: float):
    rope_angles = int(partial_rotary_factor * head_dim) // 2
    inv_freq = 1.0 / (base ** (np.arange(0, 2 * rope_angles, 2, dtype=np.float32) / float(head_dim)))
    if rope_angles < head_dim // 2:
        inv_freq = np.concatenate([inv_freq, np.zeros(head_dim // 2 - rope_angles, dtype=np.float32)])
    pos = np.arange(seq_len, dtype=np.float32)
    freqs = pos[:, None] * inv_freq[None, :]
    emb = np.concatenate([freqs, freqs], axis=-1)  # [T, head_dim]
    return np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)


def apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    # x: [T, H, D], cos/sin: [T, D]
    half = x.shape[-1] // 2
    rot = np.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return x * cos[:, None, :] + rot * sin[:, None, :]


def forward_lfm3(model_dir: str, token_ids: list[int]) -> np.ndarray:
    t0 = time.time()
    with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)

    dim = int(cfg["hidden_size"])
    n_layers = int(cfg["num_hidden_layers"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["head_dim"])
    vocab_size = int(cfg["vocab_size"])
    conv_kernel = int(cfg["conv_L_cache"])
    sliding_window = int(cfg["sliding_window"])
    eps = float(cfg["norm_eps"])
    layer_types = cfg["layer_types"]
    n_rep = n_heads // n_kv_heads
    scale = head_dim ** -0.5

    T = len(token_ids)
    rope_cache = {
        "full_attention": compute_rope(
            T,
            head_dim,
            float(cfg["rope_parameters"]["full_attention"]["rope_theta"]),
            float(cfg["rope_parameters"]["full_attention"].get("partial_rotary_factor", 1.0)),
        ),
        "sliding_attention": compute_rope(
            T,
            head_dim,
            float(cfg["rope_parameters"]["sliding_attention"]["rope_theta"]),
            float(cfg["rope_parameters"]["sliding_attention"].get("partial_rotary_factor", 1.0)),
        ),
    }

    st = SafetensorsReader(os.path.join(model_dir, "model.safetensors"))
    try:
        # 1. Embeddings: [T, dim]
        h = st.read_row_indices_f32("model.embed_tokens.weight", token_ids)

        # 2. Layers 0..n_layers-1
        for l, lt in enumerate(layer_types):
            pfx = f"model.layers.{l}"
            op_norm_w = st.read_f32(f"{pfx}.operator_norm.weight")
            post_op_norm_w = st.read_f32(f"{pfx}.post_operator_norm.weight")
            h_norm = rms_norm(h, op_norm_w, eps)

            if lt == "conv":
                in_proj = st.read_f32(f"{pfx}.conv.in_proj.weight")   # [6144, 2048]
                conv_w = st.read_f32(f"{pfx}.conv.conv.weight").reshape(dim, conv_kernel)  # [2048, 7]
                out_proj = st.read_f32(f"{pfx}.conv.out_proj.weight")  # [2048, 2048]

                bcx = h_norm @ in_proj.T  # [T, 6144]
                B = bcx[:, :dim]
                C = bcx[:, dim : 2 * dim]
                x_in = bcx[:, 2 * dim :]
                bx = B * x_in  # [T, dim]

                conv_out = np.zeros_like(bx)
                for k in range(conv_kernel):
                    shift = (conv_kernel - 1) - k
                    if shift < T:
                        conv_out[shift:] += bx[: T - shift] * conv_w[:, k]
                op_out = (C * conv_out) @ out_proj.T
            else:
                q_proj = st.read_f32(f"{pfx}.self_attn.q_proj.weight")
                k_proj = st.read_f32(f"{pfx}.self_attn.k_proj.weight")
                v_proj = st.read_f32(f"{pfx}.self_attn.v_proj.weight")
                o_proj = st.read_f32(f"{pfx}.self_attn.o_proj.weight")
                g_proj = st.read_f32(f"{pfx}.self_attn.gate_proj.weight")
                q_norm_w = st.read_f32(f"{pfx}.self_attn.q_norm.weight")
                k_norm_w = st.read_f32(f"{pfx}.self_attn.k_norm.weight")

                q = rms_norm((h_norm @ q_proj.T).reshape(T, n_heads, head_dim), q_norm_w, eps)
                k = rms_norm((h_norm @ k_proj.T).reshape(T, n_kv_heads, head_dim), k_norm_w, eps)
                v = (h_norm @ v_proj.T).reshape(T, n_kv_heads, head_dim)

                cos, sin = rope_cache[lt]
                q = apply_rope(q, cos, sin)
                k = apply_rope(k, cos, sin)

                k_rep = np.repeat(k, n_rep, axis=1)  # [T, n_heads, head_dim]
                v_rep = np.repeat(v, n_rep, axis=1)

                qt = q.transpose(1, 0, 2)      # [H, T, D]
                kt = k_rep.transpose(1, 2, 0)  # [H, D, T]
                vt = v_rep.transpose(1, 0, 2)  # [H, T, D]

                scores = (qt @ kt) * scale  # [H, T, T]
                idx = np.arange(T)
                mask = idx[None, :] > idx[:, None]
                if lt == "sliding_attention":
                    mask = mask | ((idx[:, None] - idx[None, :]) >= sliding_window)
                scores = np.where(mask[None, :, :], -1e30, scores)
                scores = scores - np.max(scores, axis=-1, keepdims=True)
                probs = np.exp(scores)
                probs = probs / np.sum(probs, axis=-1, keepdims=True)

                attn_out = (probs @ vt).transpose(1, 0, 2)  # [T, H, D]
                gate = sigmoid(h_norm @ g_proj.T)           # [T, H]
                attn_out = (attn_out * gate[:, :, None]).reshape(T, dim)
                op_out = attn_out @ o_proj.T

            # Sandwich norm + residual
            h = h + rms_norm(op_out, post_op_norm_w, eps)

            # FFN
            ffn_norm_w = st.read_f32(f"{pfx}.ffn_norm.weight")
            post_ffn_norm_w = st.read_f32(f"{pfx}.post_ffn_norm.weight")
            w1 = st.read_f32(f"{pfx}.feed_forward.w1.weight")
            w2 = st.read_f32(f"{pfx}.feed_forward.w2.weight")
            w3 = st.read_f32(f"{pfx}.feed_forward.w3.weight")

            h_ffn = rms_norm(h, ffn_norm_w, eps)
            ffn_out = (silu(h_ffn @ w1.T) * (h_ffn @ w3.T)) @ w2.T
            h = h + rms_norm(ffn_out, post_ffn_norm_w, eps)

        # 3. Final norm + tied LM head on last token position
        emb_norm_w = st.read_f32("model.embedding_norm.weight")
        h_last = rms_norm(h[-1], emb_norm_w, eps)  # [dim]

        logits = np.empty(vocab_size, dtype=np.float32)
        chunk = 8192
        for r0 in range(0, vocab_size, chunk):
            r1 = min(r0 + chunk, vocab_size)
            w_emb = st.read_rows_f32("model.embed_tokens.weight", r0, r1)
            logits[r0:r1] = w_emb @ h_last

    finally:
        st.close()

    dt = time.time() - t0
    print(f"Reference forward pass ({T} tokens, {n_layers} layers) finished in {dt:.1f}s")
    return logits


def main():
    ap = argparse.ArgumentParser(description="Pure-NumPy FP32 reference forward pass for LFM3")
    ap.add_argument("--model-dir", default="models/lfm3-1.7b-looped-bf16")
    ap.add_argument("--tokens", default="124894,124899,6423,198,2822,124900",
                    help="Comma-separated token IDs")
    ap.add_argument("--out-logits", default="/tmp/lfm3_ref_logits.bin")
    args = ap.parse_args()

    token_ids = [int(t.strip()) for t in args.tokens.split(",") if t.strip()]
    id2s = load_id_to_str(os.path.join(args.model_dir, "tokenizer.json"), 128000)
    tok_preview = [(tid, id2s.get(tid, "?")) for tid in token_ids]
    print(f"Input tokens ({len(token_ids)}): {tok_preview}")

    logits = forward_lfm3(args.model_dir, token_ids)
    has_nan = bool(np.isnan(logits).any())
    has_inf = bool(np.isinf(logits).any())
    print(f"Logits stats: shape={logits.shape}, min={logits.min():.4f}, max={logits.max():.4f}, nan={has_nan}, inf={has_inf}")
    assert not has_nan and not has_inf, "NaN or Inf detected in reference logits!"

    os.makedirs(os.path.dirname(os.path.abspath(args.out_logits)), exist_ok=True)
    logits.astype("<f4").tofile(args.out_logits)
    print(f"Saved logits to {args.out_logits} ({logits.nbytes:,} bytes)")

    top5 = np.argsort(logits)[-5:][::-1]
    print("Top-5 next tokens:")
    for rank, tid in enumerate(top5, 1):
        print(f"  #{rank}: id={int(tid):6d}  logit={float(logits[tid]):8.4f}  text={id2s.get(int(tid), '?')!r}")


if __name__ == "__main__":
    main()
