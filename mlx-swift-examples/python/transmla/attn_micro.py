"""Step 6 microbenchmark: attention core of one decode step (28 layers, batch 1, float16 cache),
GQA-8 (fused SDPA, 8 KV heads x 128) vs MLA absorbed variants (latent c 512 + k_rope 64, 16 heads):
  mla_f32      current MLAAttention: scores in float32 (whole cache cast to float32 each step)
  mla_f16      float16 matmuls (fp32 accumulation inside), softmax in float32
  mla_sdpa     mx.fast SDPA with q/k = [c | k_rope] (576 dims), v = c (512): cache stored as one
               576-dim buffer, v a slice of it
Projections (q_up, v_up, ...) excluded: those are per-token weight reads, independent of length.
Usage: python/.venv/bin/python python/transmla/attn_micro.py
"""
import time

import mlx.core as mx

f16, f32 = mx.bfloat16, mx.float32  # model dtype (name kept)
S = 128 ** -0.5


def bench(fn, n=50):
    for _ in range(5):
        mx.eval(fn())
    t = time.perf_counter()
    for _ in range(n):
        mx.eval(fn())
    return (time.perf_counter() - t) / n * 1000


for T in (128, 1024, 2048, 4096):
    q = mx.random.normal((1, 16, 1, 128)).astype(f16)
    ks = [mx.random.normal((1, 8, T, 128)).astype(f16) for _ in range(28)]
    vs = [mx.random.normal((1, 8, T, 128)).astype(f16) for _ in range(28)]
    qa = mx.random.normal((1, 16, 1, 576)).astype(f16)
    kv = [mx.random.normal((1, 1, T, 576)).astype(f16) for _ in range(28)]
    mx.eval(q, ks, vs, qa, kv)

    def gqa():
        return [mx.fast.scaled_dot_product_attention(q, k, v, scale=S) for k, v in zip(ks, vs)]

    def mla_f32():
        out = []
        for b in kv:
            c, kr = b[..., :512], b[..., 512:]
            s = (qa[..., :512].astype(f32) @ c.astype(f32).swapaxes(-1, -2) + qa[..., 512:].astype(f32) @ kr.astype(f32).swapaxes(-1, -2)) * S
            out.append(mx.softmax(s, axis=-1).astype(f16) @ c)
        return out

    def mla_f16():
        out = []
        for b in kv:
            s = (qa @ b.swapaxes(-1, -2)).astype(f32) * S   # one matmul over [c | k_rope]
            out.append(mx.softmax(s, axis=-1).astype(f16) @ b[..., :512])
        return out

    def mla_sdpa():
        return [mx.fast.scaled_dot_product_attention(qa, b, b[..., :512], scale=S) for b in kv]

    gq = bench(gqa)
    row = f"T={T:5d}: GQA-8 {gq:6.2f} ms (KV {2 * 28 * 8 * T * 128 * 2 / 2**20:4.0f} MB)"
    for name, fn in (("mla_f32", mla_f32), ("mla_f16", mla_f16), ("mla_sdpa", mla_sdpa)):
        try:
            row += f" | {name} {bench(fn):6.2f} ms"
        except Exception as e:  # noqa: BLE001
            row += f" | {name} error {type(e).__name__}: {str(e)[:60]}"
    print(row + f" (MLA KV {28 * T * 576 * 2 / 2**20:4.0f} MB)", flush=True)
