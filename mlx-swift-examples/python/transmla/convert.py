"""TransMLA conversion stages with evaluation vs stock GQA-8 (see README.md / results/transmla/PLAN.md).

--stage rope (step 3): partial RoPE. Keep RoPE on 64 dims (32 pairs, collapse 2) after
RoRoPE + FreqFold; drop it from the other 960 key dims (both q and k). Nothing is compressed
yet (keys stay 1024 rotated dims, values stay GQA). Variants compared:
  rorope_ff1   exact rewrite (all RoPE kept): noise-floor reference, KL should be ~1e-3 (fp16)
  naive64      no rotation, keep RoPE on the 32 highest-energy (head, freq) channels (MHA2MLA-like)
  ff2/ff4/ff8  RoRoPE + FreqFold M, top M/2 components per group keep RoPE (authors' scheme)
Metrics on the DailyDialog *validation* set used for kv_heads step 0 (16 sequences x 4 dialogs,
seed 0, ~9.9k scored tokens; `kv_heads/diagnose.make_sequences`): perplexity, KL(GQA-8 || variant)
per token, top-1 agreement. Then per-layer KL for the best FreqFold (only that layer converted),
and greedy replies on two test-workload threads.

Outputs:
  results/transmla/rope/<timestamp>/  eval.json, per_layer.csv, replies.md, NOTES.md
  models/transmla/rope/<timestamp>/rotations_ff<M>.npz  (rot, theta per layer for the best M)

--stage mla (step 4): joint key/value latent on top of the step-3 partial-RoPE model.
Calibration pass B (calib.pass_b) on the partial-RoPE model, same DailyDialog train chunks as
pass A: per layer, covariance of [k_nope (960); v (1024)]. Balanced joint PCA (alpha, damping as
the authors) to rank r; MLA matrices k_down / v_down / q_up / v_up (mla.build_mla), absorbed
attention with a latent cache (r + 64 per token per layer). Checks and variants:
  full-rank check  r = 1984 (complete basis) must reproduce the partial-RoPE model (fp16 noise)
  r512, r960       float16 and 4-bit (group 64) new matrices; KL/PPL/top-1 vs GQA-8, greedy replies
Outputs:
  results/transmla/mla/<timestamp>/  eval.json, pca.csv, replies.md, NOTES.md
  models/transmla/mla/<timestamp>/passB_kv_cov.npz  (per layer G float32, alpha)

Usage (repo root):
  python/.venv/bin/python python/transmla/convert.py --stage rope [--calib models/transmla/calib/<ts>]
  python/.venv/bin/python python/transmla/convert.py --stage mla [--rope models/transmla/rope/<ts>]
"""

import argparse
import csv
import json
import math
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "kv_heads"))
sys.path.insert(0, str(HERE.parent))

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
import mlx_lm  # noqa: E402
from mlx_lm.models.cache import make_prompt_cache  # noqa: E402

import load_own  # noqa: E402
from check_equivalence import git_info, prompt_ids  # noqa: E402
from diagnose import make_sequences  # noqa: E402
import mla  # noqa: E402
from calib import pass_b  # noqa: E402
from make_workloads import load_system_prompt  # noqa: E402
from recover_layerwise import train_chunks  # noqa: E402

ROOT = HERE.parents[1]
WORKLOAD = ROOT / "workloads" / "dailydialog_buckets.json"
CALIB_BASE = ROOT / "models" / "transmla" / "calib"
ROPE_BASE = ROOT / "models" / "transmla" / "rope"
REPLY_THREADS = ["b128_00", "b1024_00"]
GEN = 60


# ---------------- swapping attention modules ----------------
class Swapper:
    def __init__(self, model):
        self.model = model
        self.stock = [l.self_attn for l in model.layers]

    def build(self, rotations):
        return [mla.RotatedAttention(a, rot, theta) for a, (rot, theta) in zip(self.stock, rotations)]

    def use(self, attns, layers=None):
        for i, l in enumerate(self.model.layers):
            l.self_attn = attns[i] if (attns is not None and (layers is None or i in layers)) else self.stock[i]


def logprobs(model, s):
    ids = mx.array(s["ids"])
    lp = nn.log_softmax(model(ids[None, :-1])[0].astype(mx.float32), axis=-1)[s["score_from"] - 1:]
    mx.eval(lp)
    return lp, ids[s["score_from"]:]


def score(sw, seqs, variants):
    """variants: name -> (attns, layers or None). Teacher = stock, recomputed per sequence."""
    acc = {n: {"nll": 0.0, "kl": 0.0, "agree": 0.0} for n in ["gqa8"] + list(variants)}
    count = 0
    for s in seqs:
        sw.use(None)
        t, tgt = logprobs(sw.model, s)
        t_top = t.argmax(-1)
        acc["gqa8"]["nll"] += -mx.take_along_axis(t, tgt[:, None], axis=-1).sum().item()
        acc["gqa8"]["agree"] += tgt.size
        for n, (attns, layers) in variants.items():
            sw.use(attns, layers)
            lp, _ = logprobs(sw.model, s)
            a = acc[n]
            a["nll"] += -mx.take_along_axis(lp, tgt[:, None], axis=-1).sum().item()
            a["kl"] += (mx.exp(t) * (t - lp)).sum().item()
            a["agree"] += (t_top == lp.argmax(-1)).sum().item()
        count += tgt.size
    sw.use(None)
    return {n: {"ppl": math.exp(a["nll"] / count), "kl": a["kl"] / count, "top1_agree": a["agree"] / count,
                "tokens": count} for n, a in acc.items()}


def greedy(model, tok, ids, cache):
    logits = model(mx.array([ids]), cache=cache)[:, -1]
    out = []
    for _ in range(GEN):
        t = mx.argmax(logits, axis=-1)
        mx.eval(t)
        out.append(t.item())
        logits = model(t[:, None], cache=cache)[:, -1]
    return tok.decode(out)


def stage_rope(args, model, tok, H, out_dir, model_dir):
    sw = Swapper(model)
    work = json.loads(WORKLOAD.read_text())
    seqs = make_sequences(tok, work["system_prompt"], 16, 4, None)
    rots = {"rorope_ff1": [mla.rorope_rotation(h) for h in H],
            "naive64": [mla.naive_partial_rope(h)[:2] for h in H]}
    for M in args.freqfolds:
        rots[f"ff{M}"] = [mla.partial_rope_rotation(h, M)[:2] for h in H]
    attns = {n: sw.build(r) for n, r in rots.items()}

    t0 = time.time()
    res = score(sw, seqs, {n: (a, None) for n, a in attns.items()})
    t_score = time.time() - t0
    for n, r in res.items():
        print(f"{n:11s} ppl {r['ppl']:8.2f}  KL {r['kl']:.4f}  top1 {r['top1_agree']:.3f}", flush=True)

    best = min((f"ff{M}" for M in args.freqfolds), key=lambda n: res[n]["kl"])
    best_m = int(best[2:])
    np.savez_compressed(model_dir / f"rotations_ff{best_m}.npz",
                        **{f"rot{i}": r for i, (r, _) in enumerate(rots[best])},
                        **{f"theta{i}": t for i, (_, t) in enumerate(rots[best])}, freqfold=best_m, collapse=2)

    t1 = time.time()
    per_layer = []
    for i in range(len(H)):
        r = score(sw, seqs, {best: (attns[best], {i})})[best]
        per_layer.append({"layer": i, "kl": r["kl"], "top1_agree": r["top1_agree"]})
        print(f"  layer {i:2d} only: KL {r['kl']:.4f}", flush=True)
    t_layers = time.time() - t1
    with open(out_dir / "per_layer.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["layer", "kl", "top1_agree"])
        w.writeheader()
        for r in per_layer:
            w.writerow({k: (f"{v:.5f}" if isinstance(v, float) else v) for k, v in r.items()})

    threads = {t["id"]: t for t in work["threads"]}
    reps = ["# Greedy replies (60 tokens)", ""]
    for t in REPLY_THREADS:
        ids = prompt_ids(tok, work["system_prompt"], threads[t]["thread"])
        reps += [f"## {t} ({len(ids)} prompt tokens)", ""]
        sw.use(None)
        reps.append(f"- **gqa8**: {greedy(model, tok, ids, make_prompt_cache(model))!r}")
        for n in ["naive64", best]:
            sw.use(attns[n])
            reps.append(f"- **{n}**: {greedy(model, tok, ids, mla.make_cache(model))!r}")
        reps.append("")
    sw.use(None)
    (out_dir / "replies.md").write_text("\n".join(reps) + "\n")

    (out_dir / "eval.json").write_text(json.dumps({"configs": res, "best": best, "per_layer": per_layer}, indent=1))
    worst = sorted(per_layer, key=lambda r: -r["kl"])[:6]
    lines = ["| variant | RoPE dims | PPL | KL vs GQA-8 | top-1 agree |", "|---|---|---|---|---|"]
    dims = {"gqa8": "all (stock)", "rorope_ff1": "all (exact rewrite)", "naive64": "64, no rotation"}
    for n, r in res.items():
        lines.append(f"| {n} | {dims.get(n, '64, RoRoPE + FreqFold ' + n[2:])} | {r['ppl']:.2f} | {r['kl']:.4f} | {r['top1_agree']:.3f} |")
    lines += ["", f"Best FreqFold by KL: **{best}**. Rotations saved to `{(model_dir / f'rotations_ff{best_m}.npz').relative_to(ROOT)}`.",
              "", f"Per-layer KL with only that layer converted ({best}), worst 6: " +
              ", ".join(f"L{r['layer']} {r['kl']:.4f}" for r in worst) + f"; sum over layers {sum(r['kl'] for r in per_layer):.4f}.",
              "", f"Time: variants {t_score:.0f} s, per-layer {t_layers:.0f} s."]
    return lines


def logits_np(model, s):
    out = model(mx.array(s["ids"])[None, :-1])[0, s["score_from"] - 1:].astype(mx.float32)
    mx.eval(out)
    return np.array(out)


def kl_np(t, v):
    def ls(z):
        z = z - z.max(-1, keepdims=True)
        return z - np.log(np.exp(z).sum(-1, keepdims=True))
    lt, lv = ls(t.astype(np.float64)), ls(v.astype(np.float64))
    return float((np.exp(lt) * (lt - lv)).sum(-1).mean())


def stage_mla(args, model, tok, H, out_dir, model_dir):
    rope_dir = args.rope or sorted(ROPE_BASE.iterdir())[-1]
    rot_file = sorted(rope_dir.glob("rotations_ff*.npz"))[0]
    rots, M = mla.load_rotations(rot_file)
    sw = Swapper(model)
    ffM = sw.build(rots)
    work = json.loads(WORKLOAD.read_text())
    seqs = make_sequences(tok, work["system_prompt"], 16, 4, None)
    lines = [f"- rotations: `{rot_file.relative_to(ROOT)}` (FreqFold {M}, 64 RoPE dims)"]

    # ---------- pass B + PCA ----------
    t0 = time.time()
    chunks, info = train_chunks(tok, load_system_prompt(), work, args.seqs, 4, args.chunk, seed=0)
    chunks = chunks[:args.chunks]
    sw.use(ffM)
    alphas, eig, covs, pca_rows = [], [], {}, []
    for li, G in pass_b(model, sw.stock, rots, chunks, args.batch):
        alpha, w, V, C = mla.kv_pca(G)
        alphas.append(alpha)
        eig.append((w, V.astype(np.float32)))
        covs[f"layer{li}"] = G.astype(np.float32)
        row = {"layer": li, "alpha": alpha}
        for r in args.ranks:
            ke, ve, en = mla.kv_residual(C, w, V, r)
            row.update({f"r{r}_energy": en, f"r{r}_k_err": ke, f"r{r}_v_err": ve})
        pca_rows.append(row)
        print(f"  pass B layer {li:2d}: alpha {alpha:.3f} " + " ".join(
            f"r{r} kept {row[f'r{r}_energy']:.3f} (k err {row[f'r{r}_k_err']:.3f}, v err {row[f'r{r}_v_err']:.3f})"
            for r in args.ranks), flush=True)
    sw.use(None)
    del ffM
    n_tok = int(chunks.size)
    np.savez(model_dir / "passB_kv_cov.npz", **covs, alpha=np.array(alphas), n_tokens=n_tok,
             rotations=str(rot_file.relative_to(ROOT)))
    del covs
    t_calib = time.time() - t0
    with open(out_dir / "pca.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(pca_rows[0]))
        wr.writeheader()
        for r in pca_rows:
            wr.writerow({k: (f"{v:.5f}" if isinstance(v, float) else v) for k, v in r.items()})
    W_V = [mla.dense_weight(a.v_proj) for a in sw.stock]

    def build(r, bits):
        return [mla.MLAAttention(a, mla.build_mla(rot, th, V.astype(np.float64), al, wv, r), bits)
                for a, (rot, th), (_, V), al, wv in zip(sw.stock, rots, eig, alphas, W_V)]

    # ---------- full-rank check: MLA with the complete basis == partial-RoPE model ----------
    t1 = time.time()
    full_r = mla.N_NOPE + mla.KV_DIM
    ref = sw.build(rots)
    sw.use(ref)
    ref_lg = [logits_np(model, s) for s in seqs[:2]]
    sw.use(None)
    del ref
    full = build(full_r, None)
    sw.use(full)
    full_lg = [logits_np(model, s) for s in seqs[:2]]
    sw.use(None)
    del full
    mx.clear_cache()
    check = {"rank": full_r, "max_abs_logit_diff": float(max(np.abs(a - b).max() for a, b in zip(ref_lg, full_lg))),
             "logit_scale": float(max(np.abs(a).max() for a in ref_lg)),
             "kl_ff_vs_full": float(np.mean([kl_np(a, b) for a, b in zip(ref_lg, full_lg)])),
             "tokens": int(sum(len(a) for a in ref_lg))}
    del ref_lg, full_lg
    print(f"full-rank check: {check}", flush=True)

    # ---------- variants ----------
    threads = {t["id"]: t for t in work["threads"]}
    rep_ids = {t: prompt_ids(tok, work["system_prompt"], threads[t]["thread"]) for t in REPLY_THREADS}
    replies = {t: {"gqa8": greedy(model, tok, rep_ids[t], make_prompt_cache(model))} for t in REPLY_THREADS}
    res, sizes = {}, {}
    for r in args.ranks:
        for bits in (None, args.bits):
            name = f"r{r}_" + ("fp16" if bits is None else f"q{bits}")
            tv = time.time()
            attns = build(r, bits)
            sizes[name] = {"new_param_MB": sum(a.new_nbytes for a in attns) / 2**20,
                           "kv_bytes_per_token": (r + 64) * 2 * len(attns)}
            out = score(sw, seqs, {name: (attns, None)})
            res["gqa8"] = out["gqa8"]
            res[name] = out[name]
            sw.use(attns)
            for t in REPLY_THREADS:
                replies[t][name] = greedy(model, tok, rep_ids[t], mla.make_cache(model))
            sw.use(None)
            del attns
            mx.clear_cache()
            print(f"{name:10s} ppl {res[name]['ppl']:9.2f}  KL {res[name]['kl']:.4f}  top1 "
                  f"{res[name]['top1_agree']:.3f}  ({time.time() - tv:.0f} s)", flush=True)
    t_var = time.time() - t1

    reps = ["# Greedy replies (60 tokens)", ""]
    for t in REPLY_THREADS:
        reps += [f"## {t} ({len(rep_ids[t])} prompt tokens)", ""]
        reps += [f"- **{n}**: {txt!r}" for n, txt in replies[t].items()] + [""]
    (out_dir / "replies.md").write_text("\n".join(reps) + "\n")
    (out_dir / "eval.json").write_text(json.dumps({"full_rank_check": check, "configs": res, "sizes": sizes,
                                                   "pca": pca_rows, "rotations": str(rot_file.relative_to(ROOT))}, indent=1))

    gqa_kv = 2 * mla.KV_DIM * 2 * len(sw.stock)
    lines += [f"- pass B: {n_tok} tokens on the partial-RoPE model, {t_calib:.0f} s (incl. PCA); "
              f"covariances `{(model_dir / 'passB_kv_cov.npz').relative_to(ROOT)}`",
              f"- alpha (key/value balance) per layer: min {min(alphas):.3f}, median {np.median(alphas):.3f}, max {max(alphas):.3f}",
              "", "## Full-rank check (r = 1984, complete PCA basis, float16)", "",
              f"MLA vs the partial-RoPE model it was built from, {check['tokens']} tokens: max |logit diff| "
              f"{check['max_abs_logit_diff']:.3f} (logit scale {check['logit_scale']:.1f}), KL {check['kl_ff_vs_full']:.2e} "
              "(float16 noise floor ~1e-3).", "", "## PCA (balanced [k_nope/alpha; v])", "",
              "| rank | energy kept (mean / min layer) | key-NoPE rel. error (mean / max) | value rel. error (mean / max) |",
              "|---|---|---|---|"]
    for r in args.ranks:
        e, k, v = ([row[f"r{r}_{x}"] for row in pca_rows] for x in ("energy", "k_err", "v_err"))
        lines.append(f"| {r} | {np.mean(e):.3f} / {min(e):.3f} | {np.mean(k):.3f} / {max(k):.3f} | {np.mean(v):.3f} / {max(v):.3f} |")
    lines += ["", "## Quality vs GQA-8 (DailyDialog validation)", "",
              "| variant | KV cache per token (28 layers) | new weights | PPL | KL vs GQA-8 | top-1 agree |", "|---|---|---|---|---|---|",
              f"| gqa8 | {gqa_kv / 1024:.1f} KiB | - | {res['gqa8']['ppl']:.2f} | 0 | 1.000 |"]
    for n, sz in sizes.items():
        lines.append(f"| {n} | {sz['kv_bytes_per_token'] / 1024:.1f} KiB ({100 * (sz['kv_bytes_per_token'] / gqa_kv - 1):+.0f}%) | "
                     f"{sz['new_param_MB']:.0f} MB | {res[n]['ppl']:.2f} | {res[n]['kl']:.4f} | {res[n]['top1_agree']:.3f} |")
    lines += ["", "Step 3 reference (partial RoPE only, no compression): FF4 KL 1.15, top-1 0.704 (`rope/2026-12-02T124458`).",
              "", f"Time: pass B + PCA {t_calib:.0f} s, check + variants {t_var:.0f} s."]
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["rope", "mla"])
    ap.add_argument("--rope", type=Path, help="mla: rope run folder with rotations (default: latest)")
    ap.add_argument("--ranks", type=int, nargs="*", default=[512, 960])
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--chunks", type=int, default=128)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--seqs", type=int, default=64)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--calib", type=Path, help="calib run folder (default: latest)")
    ap.add_argument("--freqfolds", type=int, nargs="*", default=[2, 4, 8])
    args = ap.parse_args()
    calib = args.calib or sorted(CALIB_BASE.iterdir())[-1]
    H = mla.load_key_cov(calib / "passA_key_cov.npz")

    stamp = datetime.now().strftime("%Y-%m-%dT%H%M%S")
    out_dir = ROOT / "results" / "transmla" / args.stage / stamp
    model_dir = ROOT / "models" / "transmla" / args.stage / stamp
    out_dir.mkdir(parents=True, exist_ok=False)  # never overwrite a previous run
    model_dir.mkdir(parents=True, exist_ok=False)

    model, tok = load_own.load()
    body = (stage_rope if args.stage == "rope" else stage_mla)(args, model, tok, H, out_dir, model_dir)

    commit, dirty = git_info()
    head = [f"# Stage {args.stage} ({stamp})", "",
            f"- git {commit}{' (dirty)' if dirty else ''}, mlx {mx.__version__}, mlx-lm {mlx_lm.__version__}, {platform.machine()}",
            f"- calibration: `{calib.relative_to(ROOT)}`; model dtype float16 (native); args {vars(args)}",
            "- eval: DailyDialog validation, 16 seqs x 4 dialogs, seed 0 (same set as kv_heads step 0); "
            "KL(GQA-8 || variant) per scored token. float16 noise floor ~1e-3 (exact/2026-12-02T121948/fp16_floor.md).", ""]
    (out_dir / "NOTES.md").write_text("\n".join(head + body) + "\n")
    print("\n".join(body))
    print(f"results: {out_dir}")


if __name__ == "__main__":
    main()
