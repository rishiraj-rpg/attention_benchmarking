"""Interleaved (ABAB) decode timing in the real model, GQA-8 vs GQA-4 distilled, after prefilling a
128- and a 4096-token test thread; cancels thermal/order drift of sequential sweeps.
Usage (repo root): python/.venv/bin/python python/kv_heads/decode_ab.py
"""
import sys, json, time, statistics as st
sys.path.insert(0, "python/kv_heads"); sys.path.insert(0, "python")
import mlx.core as mx
import convert
from distill_lora import PROJ, Modes
from eval_quality import load_attn
from check_equivalence import prompt_ids
from mlx_lm.models.cache import make_prompt_cache
W = sorted(__import__("pathlib").Path("models/kv_heads/gqa4_distill").glob("*/attn_weights.safetensors"))[-1]
model, tok, _ = convert.load_reduced(8)
modes = Modes(model)
modes.add("GQA-8", 8, [{p: getattr(l.self_attn, p) for p in PROJ} for l in model.layers])
modes.add("GQA-4", 4, load_attn(W, model))
mx.eval([m[p].parameters() for _, (_, ls) in modes.sets.items() for m in ls for p in PROJ])
work = json.load(open("workloads/dailydialog_buckets.json"))
for bucket in (128, 4096):
    ids = mx.array(prompt_ids(tok, work["system_prompt"], next(t for t in work["threads"] if t["bucket"] == bucket)["thread"]))
    caches = {}
    for name in ("GQA-8", "GQA-4"):
        modes.use(name); c = make_prompt_cache(model)
        for i in range(0, ids.size, 512): model(ids[None, i:i + 512], cache=c); mx.eval([s for x in c for s in x.state])
        caches[name] = c
    res = {"GQA-8": [], "GQA-4": []}
    y = mx.array([[ids[-1].item()]])
    for rnd in range(6):
        for name in (("GQA-8", "GQA-4") if rnd % 2 == 0 else ("GQA-4", "GQA-8")):
            modes.use(name); c = caches[name]
            for _ in range(3): mx.eval(model(y, cache=c))
            ts = []
            for _ in range(20):
                t = time.perf_counter(); mx.eval(model(y, cache=c)); ts.append((time.perf_counter() - t) * 1000)
            res[name].append(st.median(ts))
    print(f"bucket {bucket}: decode ms/token median over 6 interleaved rounds: "
          + ", ".join(f"{k} {st.median(v):.2f} (rounds {', '.join(f'{x:.1f}' for x in v)})" for k, v in res.items()))
