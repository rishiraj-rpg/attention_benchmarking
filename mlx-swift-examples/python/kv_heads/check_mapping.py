"""Exact head-mapping test for convert.py (run from repo root).
Make KV heads within each pooling group copies of the group's first head in the 8-head model (X),
then pool to n heads (Y). Mean of identical heads = that head, so X and Y must give identical
logits: this proves the head grouping / query->KV mapping is right, independent of quality.
Usage: python/.venv/bin/python python/kv_heads/check_mapping.py
"""
import sys, json
sys.path.insert(0, "python/kv_heads"); sys.path.insert(0, "python")
import mlx.core as mx, mlx.nn as nn
import convert
from check_equivalence import prompt_ids
model, tok, cfg = convert.load_reduced(8)
def dup(q, rep):
    w = mx.dequantize(q.weight, q.scales, q.biases, q.group_size, q.bits)
    w = w.reshape(8 // rep, rep, 128, -1)[:, :1]
    w = mx.repeat(w, rep, axis=1).reshape(1024, -1)
    o = nn.QuantizedLinear(2048, 1024, bias=False, group_size=64, bits=4)
    o.weight, o.scales, o.biases = mx.quantize(w, 64, 4); return o
work = json.load(open("workloads/dailydialog_buckets.json"))
ids = mx.array([prompt_ids(tok, work["system_prompt"], work["threads"][0]["thread"])])
for n in (4, 2, 1):
    m, _, _ = convert.load_reduced(8)
    for l in m.layers:
        a = l.self_attn; a.k_proj = dup(a.k_proj, 8 // n); a.v_proj = dup(a.v_proj, 8 // n)
    x = m(ids).astype(mx.float32); mx.eval(x)
    convert.reduce_kv_heads(m, n)
    y = m(ids).astype(mx.float32); mx.eval(y)
    print(f"n={n}: max|X-Y| = {mx.abs(x - y).max().item():.3g}, argmax equal {mx.array_equal(x.argmax(-1), y.argmax(-1)).item()}")
