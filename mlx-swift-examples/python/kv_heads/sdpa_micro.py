"""Microbenchmark: decode-step attention (mx.fast SDPA, 16 query heads, head_dim 128, bf16, 28 layers)
vs number of KV heads at 1024 / 4096 tokens. Usage: python/.venv/bin/python python/kv_heads/sdpa_micro.py
"""
import time, mlx.core as mx
for T in (1024, 4096):
    for n in (8, 4, 1):
        q = mx.random.normal((1, 16, 1, 128)).astype(mx.bfloat16)
        ks = [mx.random.normal((1, n, T, 128)).astype(mx.bfloat16) for _ in range(28)]
        vs = [mx.random.normal((1, n, T, 128)).astype(mx.bfloat16) for _ in range(28)]
        mx.eval(q, ks, vs)
        def step():
            return [mx.fast.scaled_dot_product_attention(q, k, v, scale=128**-0.5) for k, v in zip(ks, vs)]
        for _ in range(5): mx.eval(step())
        t = time.perf_counter()
        for _ in range(50): mx.eval(step())
        dt = (time.perf_counter() - t) / 50 * 1000
        mb = 2 * 28 * n * T * 128 * 2 / 2**20
        print(f"T={T:5d} kv_heads={n}: {dt:6.2f} ms per decode step (28 layers), KV read {mb:5.0f} MB -> {mb / 1024 / (dt / 1000):5.1f} GB/s")
