"""Step 5a: layer-wise recovery of the MLA matrices (see README.md / results/transmla/PLAN.md).

Same procedure as kv_heads/recover_layerwise.py. One layer at a time (0..27), only that layer's
four new MLA matrices (k_down, v_down, q_up, v_up; float32, init = step-4 balanced PCA at rank r)
are trained so the attention block output (after the frozen stock o_proj) matches **stock GQA-8**
attention on the same input:
  X  = layer input from the *recovered* model (earlier layers already MLA + recovered)
  Y  = stock attention(input_layernorm(X))                                 (target)
  loss = MSE(student, Y); Adam. The RoPE assignment (step-3 rotations) is fixed; recovery can only
  re-fit the projections around it (the dropped RoPE cannot come back).
Then the layer runs as float16 MLAAttention to produce the next X. Stock q_proj/q_norm/k_proj/
k_norm/o_proj, norms and MLP stay frozen.

Data: DailyDialog train (test-workload duplicates dropped), --seqs x 4 dialogs as chat turns,
--chunk-token chunks (kv_heads construction); the last --holdout chunks only measure MSE.

Then evaluates (DailyDialog validation, as steps 3-4) recovered float16 and 8-bit, plus greedy
replies. The storage format (4-bit fix vs 8-bit) is decided after step 5b (LOG step 4).

Outputs:
  results/transmla/recovery/<timestamp>/  layers.csv, data_ids.json, eval.json, replies.md, NOTES.md
  models/transmla/recovery/<timestamp>/mla_weights.safetensors  (float16 k_down/v_down/q_up/v_up,
                                                                theta_rope per layer; gitignored)
Usage (repo root):
  python/.venv/bin/python python/transmla/recover_layerwise.py --trial     # layer 0: timing + loss curve
  python/.venv/bin/python python/transmla/recover_layerwise.py [--mla models/transmla/mla/<ts>]
"""

import argparse
import csv
import importlib.util
import json
import platform
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "kv_heads"))
sys.path.insert(0, str(HERE.parent))

import mlx.core as mx  # noqa: E402
import mlx.optimizers as optim  # noqa: E402
import mlx_lm  # noqa: E402

import load_own  # noqa: E402
from check_equivalence import git_info  # noqa: E402
from make_workloads import load_system_prompt  # noqa: E402
import mla  # noqa: E402

# transmla/convert.py under another name (`convert` is kv_heads/convert.py, needed by kv_heads modules)
_spec = importlib.util.spec_from_file_location("transmla_convert", HERE / "convert.py")
tconv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tconv)
from recover_layerwise import batched, mse, train_chunks  # noqa: E402  (kv_heads helpers)

ROOT = tconv.ROOT
MLA_BASE = ROOT / "models" / "transmla" / "mla"
NAMES = ("k_down", "v_down", "q_up", "v_up")


student = mla.absorbed_f32  # shared with distill.py


def init_mats(cov, rots, li, stock_attn, r):
    alpha, _, V, _ = mla.kv_pca(cov[f"layer{li}"].astype(np.float64))
    rot, th = rots[li]
    return mla.build_mla(rot, th, V[:, :r], alpha, mla.dense_weight(stock_attn.v_proj), r)


def recover_layer(layer, stock_attn, mats, X, args, log_every=0):
    r = mats["rank"]
    xn = batched(layer.input_layernorm, X, args.batch)
    Y = batched(lambda x: stock_attn(x, mask="causal"), xn, args.batch)
    n_train = X.shape[0] - args.holdout
    xt, yt, xh, yh = xn[:n_train], Y[:n_train], xn[n_train:], Y[n_train:]
    y_pow = mx.mean(yh.astype(mx.float32) ** 2).item()

    def rel_holdout(module):
        errs = [mse(module(xh[i:i + 1], mask="causal"), yh[i:i + 1]).item() for i in range(xh.shape[0])]
        return sum(errs) / len(errs) / y_pow

    rel_init = rel_holdout(mla.MLAAttention(stock_attn, mats))
    p = {n: mx.array(mats[n].astype(np.float32)) for n in NAMES}
    freqs = mx.array(1.0 / mats["theta_rope"], dtype=mx.float32)
    opt = optim.Adam(learning_rate=args.lr)
    loss_grad = mx.value_and_grad(lambda p, x, y: mse(student(stock_attn, p, x, r, freqs), y))
    rng = random.Random(0)
    t0 = time.perf_counter()
    for step in range(args.steps):
        idx = mx.array(rng.sample(range(n_train), args.batch))
        loss, g = loss_grad(p, xt[idx], yt[idx])
        p = opt.apply_gradients(g, p)
        mx.eval(p, opt.state, loss)
        if log_every and (step + 1) % log_every == 0:
            print(f"    step {step + 1}: train rel-MSE {loss.item() / y_pow:.4f} "
                  f"({(time.perf_counter() - t0) / (step + 1) * 1000:.0f} ms/step)", flush=True)
    train_s = time.perf_counter() - t0
    new = dict(mats, **{n: np.array(p[n], dtype=np.float64) for n in NAMES})
    m16 = mla.MLAAttention(stock_attn, new)
    stats = {"rel_mse_pca": rel_init, "rel_mse_recovered_fp16": rel_holdout(m16),
             "rel_mse_recovered_q8": rel_holdout(mla.MLAAttention(stock_attn, new, 8)), "train_s": round(train_s, 1)}
    layer.self_attn = m16
    X_next = batched(lambda x: layer(x, mask="causal"), X, args.batch)
    return X_next, new, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mla", type=Path, help="models/transmla/mla/<ts> (pass-B covariances; default latest)")
    ap.add_argument("--rank", type=int, default=512)
    ap.add_argument("--seqs", type=int, default=64)
    ap.add_argument("--dialogs-per-seq", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--holdout", type=int, default=8)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-5)  # 1e-4 diverged on layer 0 (trial, LOG step 5a)
    ap.add_argument("--trial", action="store_true", help="layer 0 only: timing + loss curve, no outputs")
    args = ap.parse_args()
    mdir = args.mla or sorted(MLA_BASE.iterdir())[-1]
    cov = np.load(mdir / "passB_kv_cov.npz")
    rot_file = ROOT / str(cov["rotations"])
    rots, M = mla.load_rotations(rot_file)

    work = json.loads(tconv.WORKLOAD.read_text())
    model, tok = load_own.load()
    sw = tconv.Swapper(model)
    chunks, info = train_chunks(tok, load_system_prompt(), work, args.seqs, args.dialogs_per_seq, args.chunk)
    print(f"data: {chunks.shape[0]} chunks x {args.chunk} ({args.holdout} holdout)", flush=True)
    X = batched(model.model.embed_tokens, chunks, args.batch)

    if args.trial:
        t = time.perf_counter()
        _, _, s = recover_layer(model.layers[0], sw.stock[0], init_mats(cov, rots, 0, sw.stock[0], args.rank), X, args, 25)
        total = time.perf_counter() - t
        print(f"layer 0: {s}\nlayer wall time {total:.0f} s -> projected 28 layers ~{total * 28 / 60:.0f} min (+ eval)")
        return

    stamp = datetime.now().strftime("%Y-%m-%dT%H%M%S")
    out_dir = ROOT / "results" / "transmla" / "recovery" / stamp
    model_dir = ROOT / "models" / "transmla" / "recovery" / stamp
    out_dir.mkdir(parents=True, exist_ok=False)
    model_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "data_ids.json").write_text(json.dumps(info, indent=1))

    t0 = time.perf_counter()
    weights, rows, recovered = {}, [], []
    for i, layer in enumerate(model.layers):
        X, new, s = recover_layer(layer, sw.stock[i], init_mats(cov, rots, i, sw.stock[i], args.rank), X, args)
        rows.append({"layer": i, **s})
        for n in NAMES:
            weights[f"model.layers.{i}.self_attn.{n}"] = mx.array(new[n].astype(np.float32)).astype(mx.float16)
        weights[f"model.layers.{i}.self_attn.theta_rope"] = mx.array(new["theta_rope"].astype(np.float32))
        recovered.append(new)
        print(f"layer {i:2d}: rel-MSE PCA {s['rel_mse_pca']:.4f} -> recovered fp16 {s['rel_mse_recovered_fp16']:.4f}"
              f" / q8 {s['rel_mse_recovered_q8']:.4f} ({s['train_s']:.0f} s)", flush=True)
    t_rec = (time.perf_counter() - t0) / 60
    del X
    sw.use(None)
    mx.save_safetensors(str(model_dir / "mla_weights.safetensors"), weights,
                        metadata={"rank": str(args.rank), "rope_dim": "64", "rotations": str(rot_file.relative_to(ROOT)),
                                  "pass_b": str(mdir.relative_to(ROOT))})
    with open(out_dir / "layers.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.5f}" if isinstance(v, float) else v) for k, v in r.items()})

    # ---------- evaluation (one variant in memory at a time) ----------
    seqs = tconv.make_sequences(tok, work["system_prompt"], 16, 4, None)
    threads = {t["id"]: t for t in work["threads"]}
    rep_ids = {t: tconv.prompt_ids(tok, work["system_prompt"], threads[t]["thread"]) for t in tconv.REPLY_THREADS}
    replies = {t: {"gqa8": tconv.greedy(model, tok, rep_ids[t], tconv.make_prompt_cache(model))} for t in tconv.REPLY_THREADS}
    res = {}
    t1 = time.perf_counter()
    for name, bits in (("recovered_fp16", None), ("recovered_q8", 8)):
        attns = [mla.MLAAttention(a, m, bits) for a, m in zip(sw.stock, recovered)]
        out = tconv.score(sw, seqs, {name: (attns, None)})
        res["gqa8"], res[name] = out["gqa8"], out[name]
        sw.use(attns)
        for t in tconv.REPLY_THREADS:
            replies[t][name] = tconv.greedy(model, tok, rep_ids[t], mla.make_cache(model))
        sw.use(None)
        del attns
        mx.clear_cache()
        print(f"{name}: ppl {res[name]['ppl']:.2f} KL {res[name]['kl']:.4f} top1 {res[name]['top1_agree']:.3f}", flush=True)
    t_eval = (time.perf_counter() - t1) / 60

    reps = ["# Greedy replies (60 tokens)", ""]
    for t in tconv.REPLY_THREADS:
        reps += [f"## {t} ({len(rep_ids[t])} prompt tokens)", "", f"Reference (real next message): {threads[t]['reference']}", ""]
        reps += [f"- **{n}**: {txt!r}" for n, txt in replies[t].items()] + [""]
    (out_dir / "replies.md").write_text("\n".join(reps) + "\n")
    (out_dir / "eval.json").write_text(json.dumps({"configs": res, "layers": rows, "args": {k: str(v) for k, v in vars(args).items()}}, indent=1))

    commit, dirty = git_info()
    worst = sorted(rows, key=lambda r: -r["rel_mse_recovered_fp16"])[:5]
    lines = [f"# Step 5a layer-wise recovery, rank {args.rank} ({stamp})", "",
             f"- git {commit}{' (dirty)' if dirty else ''}, mlx {mx.__version__}, mlx-lm {mlx_lm.__version__}, {platform.machine()}",
             f"- init: step-4 PCA from `{mdir.relative_to(ROOT)}`, rotations `{rot_file.relative_to(ROOT)}` (FreqFold {M})",
             f"- target: stock GQA-8 attention output; args {vars(args)}",
             f"- data: DailyDialog train, {info['n_chunks']} chunks x {args.chunk} ({args.holdout} holdout); "
             f"{info['dropped_as_test_duplicates']} train dialogs dropped as test duplicates",
             f"- time: recovery {t_rec:.1f} min, eval {t_eval:.1f} min; weights `{(model_dir / 'mla_weights.safetensors').relative_to(ROOT)}`",
             "", "## Attention-output error (holdout, MSE / mean(Y^2)), `layers.csv`", "",
             f"- mean over layers: PCA {np.mean([r['rel_mse_pca'] for r in rows]):.4f} -> recovered fp16 "
             f"{np.mean([r['rel_mse_recovered_fp16'] for r in rows]):.4f} (8-bit {np.mean([r['rel_mse_recovered_q8'] for r in rows]):.4f})",
             "- worst recovered: " + ", ".join(f"L{r['layer']} {r['rel_mse_pca']:.3f}->{r['rel_mse_recovered_fp16']:.3f}" for r in worst),
             "", "## Validation (same set as steps 3-4)", "",
             "| variant | PPL | KL vs GQA-8 | top-1 agree |", "|---|---|---|---|",
             f"| gqa8 | {res['gqa8']['ppl']:.2f} | 0 | 1.000 |",
             "| step 4 PCA r512 fp16 (before recovery) | 726.72 | 1.4773 | 0.648 |"]
    for n in ("recovered_fp16", "recovered_q8"):
        lines.append(f"| {n} | {res[n]['ppl']:.2f} | {res[n]['kl']:.4f} | {res[n]['top1_agree']:.3f} |")
    (out_dir / "NOTES.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"results: {out_dir}")


if __name__ == "__main__":
    main()
