"""Step 2 follow-up: float16 noise floor. Stock fp16 vs stock fp32 and vs the identity rewrite with fp16 or fp32 attention internals, on 2 threads. Run from repo root."""
import sys, json
sys.path.insert(0, "python/transmla"); sys.path.insert(0, "python")
import numpy as np, mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache
import load_own, mla
from check_exact import run, same_prefix
from check_equivalence import prompt_ids
work = json.load(open("workloads/dailydialog_buckets.json")); th = {t["id"]: t for t in work["threads"]}
T = ["b128_00", "b1024_00"]
def kl(a, b):  # mean KL(softmax a || softmax b) over rows, a=ref
    a = a - a.max(1, keepdims=True); b = b - b.max(1, keepdims=True)
    la = a - np.log(np.exp(a).sum(1, keepdims=True)); lb = b - np.log(np.exp(b).sum(1, keepdims=True))
    return float((np.exp(la) * (la - lb)).sum(1).mean())
m, tok = load_own.load(); ids = {t: prompt_ids(tok, work["system_prompt"], th[t]["thread"]) for t in T}
ref = {t: run(m, ids[t], make_prompt_cache(m)) for t in T}
m32, _ = load_own.load(); m32.set_dtype(mx.float32)
f32 = {t: run(m32, ids[t], make_prompt_cache(m32)) for t in T}; del m32
for t in T:
    print(f"stock fp32 vs stock fp16  {t}: prefill max|Δ| {np.abs(f32[t][0]-ref[t][0]).max():.2e}  KL {kl(f32[t][0], ref[t][0]):.2e}  greedy {same_prefix(f32[t][1], ref[t][1])}/60", flush=True)
for name, cd in [("identity fp16-internal", None), ("identity fp32-internal", mx.float32)]:
    mm, _ = load_own.load(); mla.convert_rotated(mm, [mla.identity_rotation()] * 28, cd)
    for t in T:
        p, toks, _ = run(mm, ids[t], mla.make_cache(mm))
        print(f"{name:24s} {t}: prefill max|Δ| {np.abs(p-ref[t][0]).max():.2e}  KL vs stock16 {kl(ref[t][0], p):.2e}  greedy {same_prefix(toks, ref[t][1])}/60", flush=True)
    del mm
