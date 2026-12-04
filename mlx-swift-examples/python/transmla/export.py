"""Step 8: export the final MLA model as a self-contained MLX model folder for the iPhone app.

Folder (same layout as kv_heads/export.py): the stock mlx-community/Qwen3-1.7B-4bit snapshot
(tokenizer, MLP, norms, embeddings, q/k/o projections unchanged) with, per layer:
  - self_attn.v_proj removed (MLA replaces it with v_down)
  - self_attn.{k_down, v_down}.{weight, scales, biases}   8-bit affine, group 64 (quantizedMatmul)
  - self_attn.{q_up, v_up}.{weight, scales, biases}       per-head stacks (16, out, in), 8-bit
                                                         group 64 (gatherQuantizedMM)
  - self_attn.rope_freqs                                  (32,) float32 = 1/theta of the 32 kept
                                                         RoPE pairs (mx.fast.rope `freqs`)
config.json: model_type "qwen3_mla" plus mla_kv_rank 512, mla_rope_dim 64, mla_bits 8,
mla_group_size 64, mla_compute_dtype "float16" (the MLA part runs in float16, the rest in the
model's bfloat16, exactly like the Mac benchmark configuration `bench.py --attn-dtype float16`).
The tensors are taken from the evaluated Python modules (mla.MLAAttention(..., 8, fast=True,
dtype=float16)), so they are bit-identical to what was measured on the Mac.

Also writes mla_reference.json into the folder: for 3 test-workload threads (128 / 1024 / 4096
buckets), the app's EquivalenceRun procedure on the Mac (prefill in 512-token chunks into a KV
cache, last-position logits, 60 greedy steps): prompt token count, top-64 last-position logits,
greedy tokens and the logit of each greedy token. The app's "Check MLA" compares against it.

Checks here: every exported MLA tensor equals the evaluated module's; stock tensors unchanged;
v_proj removed; no <think> in the greedy replies.

Writes models/transmla/export/Qwen3-1.7B-4bit-MLA-r512/ (gitignored; refuses to overwrite) and
results/transmla/export/<timestamp>/NOTES.md.
Usage: python/.venv/bin/python python/transmla/export.py [--weights models/transmla/recovery/<ts>/mla_weights.safetensors]
"""

import argparse
import json
import platform
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import mlx.core as mx  # noqa: E402
import mlx_lm  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from mlx_lm.models.cache import make_prompt_cache  # noqa: E402

import load_own  # noqa: E402
from check_equivalence import git_info, prompt_ids  # noqa: E402
import mla  # noqa: E402

ROOT = HERE.parents[1]
WORKLOAD = ROOT / "workloads" / "dailydialog_buckets.json"
NAME = "Qwen3-1.7B-4bit-MLA-r512"
REF_THREADS = ["b128_00", "b1024_00", "b4096_00"]
GREEDY, CHUNK, TOPK, BITS, GS = 60, 512, 64, 8, 64
NAMES = ("k_down", "v_down", "q_up", "v_up")


def equivalence_run(model, ids):
    """Same procedure as the app's EquivalenceRun.make (prefill chunks of 512, 60 greedy steps)."""
    cache = make_prompt_cache(model)
    x = mx.array(ids)[None]
    off = 0
    while len(ids) - off > CHUNK:
        model(x[:, off:off + CHUNK], cache=cache)
        mx.eval([s for c in cache for s in c.state])
        off += CHUNK
    logits = model(x[:, off:], cache=cache)[0, -1].astype(mx.float32)
    mx.eval(logits)
    last = np.array(logits)
    toks, tok_logit = [], []
    for _ in range(GREEDY):
        l32 = np.array(logits.astype(mx.float32))
        t = int(l32.argmax())
        toks.append(t)
        tok_logit.append(float(l32[t]))
        logits = model(mx.array([[t]]), cache=cache)[0, -1]
        mx.eval(logits)
    top = np.argsort(last)[::-1][:TOPK]
    return {"prompt_tokens": len(ids), "last_top_ids": [int(i) for i in top],
            "last_top_logits": [float(last[i]) for i in top], "greedy_tokens": toks, "greedy_token_logits": tok_logit}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path)
    args = ap.parse_args()
    weights = (args.weights or sorted((ROOT / "models" / "transmla" / "recovery").iterdir())[-1] / "mla_weights.safetensors").resolve()
    out = ROOT / "models" / "transmla" / "export" / NAME
    if out.exists():
        raise SystemExit(f"{out} exists; refusing to overwrite")

    src = Path(snapshot_download(load_own.DEFAULT_MODEL, local_files_only=True))
    model, tok = load_own.load()
    stock = [l.self_attn for l in model.layers]
    mats, meta = mla.load_mla_weights(weights)
    attns = [mla.MLAAttention(a, m, BITS, fast=True, dtype=mx.float16) for a, m in zip(stock, mats)]
    r = int(meta["rank"])

    out.mkdir(parents=True)
    for f in src.iterdir():
        if f.name not in ("config.json", "model.safetensors", "model.safetensors.index.json"):
            shutil.copy(f.resolve(), out / f.name)
    cfg = json.loads((src / "config.json").read_text())
    assert cfg["model_type"] == "qwen3" and cfg["num_key_value_heads"] == 8
    cfg.update({"model_type": "qwen3_mla", "mla_kv_rank": r, "mla_rope_dim": 2 * mla.N_ROPE_PAIRS,
                "mla_bits": BITS, "mla_group_size": GS, "mla_compute_dtype": "float16",
                "mla_source": "TransMLA conversion (RoRoPE + FreqFold 4 + balanced KV PCA) + layer-wise recovery; "
                              "results/transmla/SUMMARY.md"})
    (out / "config.json").write_text(json.dumps(cfg, indent=4))

    base, smeta = mx.load(str(src / "model.safetensors"), return_metadata=True)
    removed = [k for k in list(base) if ".self_attn.v_proj." in k]
    for k in removed:
        del base[k]
    added = {}
    for i, a in enumerate(attns):
        pre = f"model.layers.{i}.self_attn."
        for n in NAMES:
            lin = getattr(a, n)
            assert lin.bits == BITS and lin.gs == GS
            added[pre + n + ".weight"], added[pre + n + ".scales"], added[pre + n + ".biases"] = lin.wq, lin.s, lin.b
        added[pre + "rope_freqs"] = a._freqs
    assert not set(added) & set(base)
    base.update(added)
    mx.save_safetensors(str(out / "model.safetensors"), base, metadata=smeta)
    index = {"metadata": {"total_size": sum(v.nbytes for v in base.values())},
             "weight_map": {k: "model.safetensors" for k in sorted(base)}}
    (out / "model.safetensors.index.json").write_text(json.dumps(index, indent=4))
    size_mb = sum(f.stat().st_size for f in out.iterdir()) / 2**20
    print(f"wrote {out.relative_to(ROOT)} ({size_mb:.0f} MB): removed {len(removed)} v_proj tensors, added {len(added)}")

    # ---------- checks: re-read the file ----------
    w = mx.load(str(out / "model.safetensors"))
    stock_w = mx.load(str(src / "model.safetensors"))
    mla_equal = all(mx.array_equal(w[k], v).item() and w[k].dtype == v.dtype for k, v in added.items())
    stock_equal = all(mx.array_equal(w[k], v).item() for k, v in stock_w.items() if ".self_attn.v_proj." not in k)
    no_vproj = not any(".self_attn.v_proj." in k for k in w)
    shapes = {n: (tuple(w[f"model.layers.0.self_attn.{n}.weight"].shape), tuple(w[f"model.layers.0.self_attn.{n}.scales"].shape),
                  str(w[f"model.layers.0.self_attn.{n}.scales"].dtype)) for n in NAMES}
    del w, stock_w, base
    print(f"MLA tensors identical: {mla_equal}; stock tensors unchanged: {stock_equal}; v_proj removed: {no_vproj}")
    print("layer-0 shapes:", shapes)

    # ---------- reference for the in-app check ----------
    work = json.loads(WORKLOAD.read_text())
    threads = {t["id"]: t for t in work["threads"]}
    for l, a in zip(model.layers, attns):
        l.self_attn = a
    ref = {"model": NAME, "procedure": "prefill chunks 512 into KVCache, last-position logits, 60 greedy steps (app EquivalenceRun)",
           "dtype": "bfloat16 model, MLA part float16, MLA matrices 8-bit", "mac": platform.platform(),
           "mlx": mx.__version__, "threads": []}
    replies = {}
    for tid in REF_THREADS:
        ids = prompt_ids(tok, work["system_prompt"], threads[tid]["thread"])
        r_ = equivalence_run(model, ids)
        ref["threads"].append({"id": tid, **r_})
        replies[tid] = tok.decode(r_["greedy_tokens"])
        print(f"reference {tid}: {len(ids)} prompt tokens, reply {replies[tid][:80]!r}", flush=True)
    (out / "mla_reference.json").write_text(json.dumps(ref))
    leaks = [t for t, s in replies.items() if "<think>" in s or "</think>" in s]

    stamp = datetime.now().strftime("%Y-%m-%dT%H%M%S")
    res = ROOT / "results" / "transmla" / "export" / stamp
    res.mkdir(parents=True, exist_ok=False)
    commit, dirty = git_info()
    (res / "NOTES.md").write_text("\n".join([
        f"# TransMLA step 8: export of {NAME} ({stamp})", "",
        f"- Command: `python/.venv/bin/python python/transmla/export.py{' --weights ' + str(args.weights) if args.weights else ''}`",
        f"- Output folder (gitignored): `{out.relative_to(ROOT)}` ({size_mb:.0f} MB)",
        f"- Source: stock `{load_own.DEFAULT_MODEL}` snapshot + MLA weights `{weights.relative_to(ROOT)}` (rank {r}); "
        f"{len(removed)} v_proj tensors removed, {len(added)} tensors added (k_down / v_down / q_up / v_up "
        f"weight+scales+biases, {BITS}-bit group {GS}, + rope_freqs, x 28 layers); config model_type qwen3_mla + mla_* keys",
        f"- mlx {mx.__version__}, mlx-lm {mlx_lm.__version__}, {platform.platform()}",
        f"- Git: `{commit}`{' (uncommitted changes)' if dirty else ''}", "",
        "## Checks", "",
        f"- exported MLA tensors identical to the evaluated modules (values + dtype): **{mla_equal}**",
        f"- stock tensors unchanged: **{stock_equal}**; v_proj removed: **{no_vproj}**",
        f"- layer-0 shapes (weight, scales, scales dtype): {shapes}",
        f"- reference `mla_reference.json` ({', '.join(REF_THREADS)}), greedy replies, think leaks: {leaks or 'none'}:", "",
        *[f"  - {t}: {s!r}" for t, s in replies.items()], "",
        "## iPhone", "",
        f"Add the folder `{NAME}` to the LLMEval target as a folder reference (blue), pick Weights = MLA, "
        "run 'Check MLA (vs Mac reference)', then the benchmark (Baseline method).", "",
    ]))
    print(f"-> {res.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
