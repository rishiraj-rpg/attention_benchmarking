"""Step 6 check: absorbed MLA (inference form) vs decompressed MLA (per-head training form).

A (float32, all float params cast; 4-bit stock weights unchanged; MLA matrices float32):
  - absorbed (MLAAttention, no cache) vs decompressed (MLATrain layout, fused SDPA) on 3 test-workload
    threads: max |logit diff| <= 1e-3 x max |logit| (as step 2's relative criterion)
  - absorbed with the app's cache path (prefill chunks of 512 into a KVCache) vs one-shot: last-position logits
B (native bfloat16; MLA matrices in the model dtype, 8-bit): validation-set quality of the three decode
  paths: float32 scores (reference), bfloat16 score matmuls (`fast`), fused SDPA over one [c | k_rope]
  buffer (`sdpa`). (The first run of this script, absorb/2026-12-02T205726, built float16 matrices,
  which promoted the MLA path to float32 with bfloat16 activations.)

Outputs: results/transmla/absorb/<timestamp>/  results.json, NOTES.md
Usage: python/.venv/bin/python python/transmla/check_absorb.py [--weights models/transmla/recovery/<ts>/mla_weights.safetensors]
"""

import argparse
import importlib.util
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "kv_heads"))
sys.path.insert(0, str(HERE.parent))

import mlx.core as mx  # noqa: E402
import mlx_lm  # noqa: E402
from mlx_lm.models.cache import make_prompt_cache  # noqa: E402

import load_own  # noqa: E402
from check_equivalence import git_info, prompt_ids  # noqa: E402
import mla  # noqa: E402

_spec = importlib.util.spec_from_file_location("transmla_convert", HERE / "convert.py")
tconv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tconv)
ROOT = tconv.ROOT
THREADS = ["b128_00", "b1024_00", "b2048_00"]
REL = 1e-3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path)
    args = ap.parse_args()
    wpath = args.weights or sorted((ROOT / "models" / "transmla" / "recovery").iterdir())[-1] / "mla_weights.safetensors"
    mats, meta = mla.load_mla_weights(wpath)
    stamp = datetime.now().strftime("%Y-%m-%dT%H%M%S")
    out_dir = ROOT / "results" / "transmla" / "absorb" / stamp
    out_dir.mkdir(parents=True, exist_ok=False)
    work = json.loads(tconv.WORKLOAD.read_text())
    by_id = {t["id"]: t for t in work["threads"]}

    # ---------- A: float32 ----------
    model, tok = load_own.load()
    model.set_dtype(mx.float32)
    stock = [l.self_attn for l in model.layers]
    f32 = mx.float32
    res = {"weights": str(wpath.relative_to(ROOT)), "A_float32": {}}
    for t in THREADS:
        ids = prompt_ids(tok, work["system_prompt"], by_id[t]["thread"])
        x = mx.array(ids)[None]
        for l, a, m in zip(model.layers, stock, mats):
            l.self_attn = mla.MLAAttention(a, m, None, dtype=f32)
        ab = model(x)[0].astype(f32)
        mx.eval(ab)
        cache = make_prompt_cache(model)
        for s in range(0, len(ids), 512):
            lg = model(x[:, s:s + 512], cache=cache)
            mx.eval(lg)
        cached_last = lg[0, -1].astype(f32)
        for l, a, m in zip(model.layers, stock, mats):
            l.self_attn = mla.MLATrain(a, m, dtype=f32)
        de = model(x)[0].astype(f32)
        mx.eval(de, cached_last)
        ab, de = np.array(ab), np.array(de)
        r = {"tokens": len(ids), "max_abs_diff": float(np.abs(ab - de).max()), "logit_scale": float(np.abs(de).max()),
             "argmax_agree": float((ab.argmax(-1) == de.argmax(-1)).mean()),
             "cached_vs_oneshot_last_max_abs": float(np.abs(np.array(cached_last) - ab[-1]).max())}
        r["pass"] = r["max_abs_diff"] <= REL * r["logit_scale"] and r["cached_vs_oneshot_last_max_abs"] <= REL * r["logit_scale"]
        res["A_float32"][t] = r
        print(t, r, flush=True)
    del model
    mx.clear_cache()

    # ---------- B: float16, benchmark configuration ----------
    model, tok = load_own.load()
    sw = tconv.Swapper(model)
    seqs = tconv.make_sequences(tok, work["system_prompt"], 16, 4, None)
    out = {}
    for name, mode in (("q8_f32scores", False), ("q8_fast", True), ("q8_sdpa", "sdpa")):
        attns = [mla.MLAAttention(a, m, 8, fast=mode) for a, m in zip(sw.stock, mats)]
        r = tconv.score(sw, seqs, {name: (attns, None)})
        out["gqa8"], out[name] = r["gqa8"], r[name]
        del attns
        mx.clear_cache()
        print(name, out[name], flush=True)
    res["B_bfloat16"] = out
    (out_dir / "results.json").write_text(json.dumps(res, indent=1))

    commit, dirty = git_info()
    lines = [f"# Step 6 absorbed vs decompressed check ({stamp})", "",
             f"- git {commit}{' (dirty)' if dirty else ''}, mlx {mx.__version__}, mlx-lm {mlx_lm.__version__}, {platform.machine()}",
             f"- weights `{res['weights']}` (step 5a, rank {meta['rank']})", "",
             f"## A. float32: absorbed vs decompressed, cached (512-token chunks) vs one-shot; pass = both <= {REL} x max |logit|", "",
             "| thread | tokens | absorbed vs decompressed max abs | logit scale | argmax agree | cached vs one-shot (last pos) | pass |",
             "|---|---|---|---|---|---|---|"]
    for t, r in res["A_float32"].items():
        lines.append(f"| {t} | {r['tokens']} | {r['max_abs_diff']:.2e} | {r['logit_scale']:.1f} | {r['argmax_agree']:.4f} | "
                     f"{r['cached_vs_oneshot_last_max_abs']:.2e} | {'PASS' if r['pass'] else 'FAIL'} |")
    lines += ["", "## B. bfloat16 (model dtype), 8-bit MLA matrices, validation set", "",
              "| decode path | PPL | KL vs GQA-8 | top-1 |", "|---|---|---|---|"]
    for n in ("q8_f32scores", "q8_fast", "q8_sdpa"):
        q = out[n]
        lines.append(f"| {n} | {q['ppl']:.2f} | {q['kl']:.4f} | {q['top1_agree']:.3f} |")
    (out_dir / "NOTES.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"results: {out_dir}")


if __name__ == "__main__":
    main()
