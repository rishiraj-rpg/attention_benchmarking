"""Step 5b: long-context distillation of the MLA model toward GQA-8 (see results/transmla/PLAN.md).

Student: MLA (rank r) with the four new matrices (k_down, v_down, q_up, v_up) trained directly in
float32 (mla.MLATrain), initialised from step 5a (recover_layerwise.py). Everything else frozen
(stock q_proj/q_norm/k_proj/k_norm/o_proj, norms, MLP, embeddings; RoPE assignment fixed).
Teacher: stock GQA-8 attention in the same model (attention modules swapped per pass).
Data / loss: as kv_heads/distill_long.py: app-format DailyDialog-train threads (test duplicates
dropped) with prompt length <= --lengths, plus the real next message; KL(GQA-8 || MLA) at the
last --tail thread positions and every reply position; 1 thread per step; gradient checkpointing.
Holdout threads every --eval-every steps (KL, first-reply-token agreement); checkpoints saved
then (float16) for --resume.

At the end: validation-set eval (same as steps 3-5a) of the float16 and 8-bit model + greedy
replies.

Outputs:
  results/transmla/distill/<timestamp>/  train_log.csv, data_ids.json, eval.json, replies.md, NOTES.md
  models/transmla/distill/<timestamp>/   mla_<step>.safetensors (float16), mla_weights.safetensors (final)
Usage (repo root):
  python/.venv/bin/python python/transmla/distill.py --trial          # 1 step per length: time / peak memory
  python/.venv/bin/python python/transmla/distill.py [--steps 200] [--resume <timestamp>]
"""

import argparse
import csv
import importlib.util
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "kv_heads"))
sys.path.insert(0, str(HERE.parent))

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
import mlx.optimizers as optim  # noqa: E402
import mlx_lm  # noqa: E402
from mlx_lm.tuner.trainer import grad_checkpoint  # noqa: E402

import load_own  # noqa: E402
from check_equivalence import git_info  # noqa: E402
from make_workloads import load_system_prompt  # noqa: E402
from distill_long import build_threads, lp_at, score_positions  # noqa: E402  (kv_heads)
from bench_mac import thermal_state  # noqa: E402
import mla  # noqa: E402

_spec = importlib.util.spec_from_file_location("transmla_convert", HERE / "convert.py")
tconv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tconv)
ROOT = tconv.ROOT
REC_BASE = ROOT / "models" / "transmla" / "recovery"
MODEL_BASE = ROOT / "models" / "transmla" / "distill"
OUT_BASE = ROOT / "results" / "transmla" / "distill"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", type=Path, help="step-5a mla_weights.safetensors (default: latest recovery run)")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lengths", type=int, nargs="*", default=[512, 1024, 2048, 3072, 4096])
    ap.add_argument("--tail", type=int, default=128)
    ap.add_argument("--holdout", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--trial", action="store_true")
    ap.add_argument("--resume", help="timestamp of a stopped run: continue from its last checkpoint "
                    "(same --steps/--lengths; Adam state restarts)")
    args = ap.parse_args()

    resume_step = 0
    if args.resume:
        prev = max((MODEL_BASE / args.resume).glob("mla_[0-9]*.safetensors"), key=lambda p: int(p.stem.split("_")[1]))
        resume_step = int(prev.stem.split("_")[1])
        init = prev
    else:
        init = args.init or sorted(REC_BASE.iterdir())[-1] / "mla_weights.safetensors"
    mats, meta = mla.load_mla_weights(init)

    work = json.loads(tconv.WORKLOAD.read_text())
    model, tok = load_own.load()
    model.freeze()
    sw = tconv.Swapper(model)
    train_attns = [mla.MLATrain(a, m) for a, m in zip(sw.stock, mats)]
    for m in train_attns:
        m.freeze()
        m.unfreeze(recurse=False, keys=list(mla.MLATrain.NAMES))
    sw.use(train_attns)
    n_train = sum(v.size for _, v in nn.utils.tree_flatten(model.trainable_parameters()))
    grad_checkpoint(model.layers[0])

    system_prompt = load_system_prompt()
    n_total = args.steps + args.holdout if not args.trial else len(args.lengths)
    threads, info = build_threads(tok, system_prompt, work, n_total + len(args.lengths), args.lengths)
    H = threads[:args.holdout] if not args.trial else []
    T = threads[len(H):]
    print(f"data: {len(T)} train + {len(H)} holdout threads; init {init.relative_to(ROOT)}; "
          f"trainable params {n_train / 1e6:.1f}M", flush=True)

    opt = optim.Adam(learning_rate=args.lr)

    def teacher_lp(t):
        x = mx.array(t["ids"])[None]
        pos = score_positions(t, args.tail)
        sw.use(None)
        tl = lp_at(model, x, pos)
        mx.eval(tl)
        sw.use(train_attns)
        return x, pos, tl

    def loss_fn(m, x, pos, tl):
        sl = lp_at(m, x, pos)
        return (mx.exp(tl) * (tl - sl)).sum(-1).mean()

    loss_grad = nn.value_and_grad(model, loss_fn)

    def step(t):
        x, pos, tl = teacher_lp(t)
        loss, g = loss_grad(model, x, pos, tl)
        opt.update(model, g)
        mx.eval(model.trainable_parameters(), opt.state, loss)
        return loss.item()

    def holdout_eval():
        kls, agree = [], 0
        for t in H:
            x, pos, tl = teacher_lp(t)
            sl = lp_at(model, x, pos)
            kls.append((mx.exp(tl) * (tl - sl)).sum(-1).mean().item())
            fp = t["prompt_len"] - 1 - pos[0].item()
            agree += int(tl[fp].argmax().item() == sl[fp].argmax().item())
        return sum(kls) / len(kls), agree / len(H)

    if args.trial:
        for t in T[:len(args.lengths)]:
            mx.reset_peak_memory()
            t0 = time.perf_counter()
            loss = step(t)
            print(f"  {len(t['ids'])} tokens: {time.perf_counter() - t0:.1f} s/step, KL {loss:.3f}, "
                  f"peak {mx.get_peak_memory() / 2**30:.2f} GB", flush=True)
        return

    meta_out = dict(meta, init=str(init.relative_to(ROOT)))
    if args.resume:
        stamp = args.resume
        out_dir, model_dir = OUT_BASE / stamp, MODEL_BASE / stamp
        assert json.loads((out_dir / "data_ids.json").read_text()) == json.loads(json.dumps(info)), "data differs"
        log_f = open(out_dir / "train_log.csv", "a", newline="")
        log = csv.writer(log_f)
        print(f"resuming {stamp} at step {resume_step} (fresh Adam state)", flush=True)
    else:
        stamp = datetime.now().strftime("%Y-%m-%dT%H%M%S")
        out_dir, model_dir = OUT_BASE / stamp, MODEL_BASE / stamp
        out_dir.mkdir(parents=True, exist_ok=False)
        model_dir.mkdir(parents=True, exist_ok=False)
        (out_dir / "data_ids.json").write_text(json.dumps(info, indent=1))
        log_f = open(out_dir / "train_log.csv", "w", newline="")
        log = csv.writer(log_f)
        log.writerow(["step", "train_kl_avg", "holdout_kl", "holdout_first_token_agree", "elapsed_min", "thermal"])
        h, fa = holdout_eval()
        log.writerow([0, "", f"{h:.4f}", f"{fa:.2f}", 0, thermal_state()])
        log_f.flush()
        print(f"step 0: holdout KL {h:.4f}, first-reply-token agree {fa:.0%}", flush=True)

    t_start, run = time.perf_counter(), []
    for i in range(resume_step, args.steps):
        run.append(step(T[i % len(T)]))
        if (i + 1) % args.eval_every == 0 or i + 1 == args.steps:
            h, fa = holdout_eval()
            el = (time.perf_counter() - t_start) / 60
            th = thermal_state()
            log.writerow([i + 1, f"{sum(run) / len(run):.4f}", f"{h:.4f}", f"{fa:.2f}", f"{el:.1f}", th])
            log_f.flush()
            print(f"step {i + 1}: train KL {sum(run) / len(run):.4f}, holdout KL {h:.4f}, "
                  f"first-token agree {fa:.0%}, {el:.0f} min, {th}", flush=True)
            run = []
            mla.save_mla_weights(model_dir / f"mla_{i + 1}.safetensors", [m.mats() for m in train_attns],
                                 dict(meta_out, step=i + 1))
    log_f.close()
    train_min = (time.perf_counter() - t_start) / 60

    final = [m.mats() for m in train_attns]
    weights = model_dir / "mla_weights.safetensors"
    mla.save_mla_weights(weights, final, dict(meta_out, step=args.steps))
    sw.use(None)
    del train_attns, opt
    mx.clear_cache()

    # ---------- validation eval (one variant at a time) + replies ----------
    seqs = tconv.make_sequences(tok, work["system_prompt"], 16, 4, None)
    by_id = {t["id"]: t for t in work["threads"]}
    rep_ids = {t: tconv.prompt_ids(tok, work["system_prompt"], by_id[t]["thread"]) for t in tconv.REPLY_THREADS}
    replies = {t: {"gqa8": tconv.greedy(model, tok, rep_ids[t], tconv.make_prompt_cache(model))} for t in tconv.REPLY_THREADS}
    res = {}
    t1 = time.perf_counter()
    for name, bits in (("distilled_fp16", None), ("distilled_q8", 8)):
        attns = [mla.MLAAttention(a, m, bits) for a, m in zip(sw.stock, final)]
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
        reps += [f"## {t} ({len(rep_ids[t])} prompt tokens)", "", f"Reference (real next message): {by_id[t]['reference']}", ""]
        reps += [f"- **{n}**: {txt!r}" for n, txt in replies[t].items()] + [""]
    (out_dir / "replies.md").write_text("\n".join(reps) + "\n")
    (out_dir / "eval.json").write_text(json.dumps({"configs": res, "args": {k: str(v) for k, v in vars(args).items()}}, indent=1))

    commit, dirty = git_info()
    lines = [f"# Step 5b distillation toward GQA-8, rank {meta['rank']} ({stamp})", "",
             f"- git {commit}{' (dirty)' if dirty else ''}, mlx {mx.__version__}, mlx-lm {mlx_lm.__version__}, {platform.machine()}",
             f"- init `{meta_out['init']}`; trainable: k_down/v_down/q_up/v_up, {n_train / 1e6:.1f}M params (float32)",
             f"- data: {len(T)} train + {len(H)} holdout app-format DailyDialog-train threads, prompt length <= {args.lengths}; "
             f"{info['dropped_as_test_duplicates']} test duplicates dropped (`data_ids.json`)",
             f"- loss: KL(GQA-8 || MLA) on the last {args.tail} thread positions + reply; Adam lr {args.lr}, {args.steps} steps, 1 thread/step",
             *([f"- resumed at step {resume_step} from `{init.relative_to(ROOT)}` (fresh Adam state)"] if args.resume else []),
             f"- time: training {train_min:.0f} min{' (resumed part)' if args.resume else ''}, eval {t_eval:.0f} min; "
             f"curve `train_log.csv`; weights `{weights.relative_to(ROOT)}`",
             "", "## Validation (same set as steps 3-5a)", "",
             "| variant | PPL | KL vs GQA-8 | top-1 agree |", "|---|---|---|---|",
             f"| gqa8 | {res['gqa8']['ppl']:.2f} | 0 | 1.000 |",
             "| step 5a recovered fp16 (start) | 114.89 | 0.3089 | 0.807 |"]
    for n in ("distilled_fp16", "distilled_q8"):
        lines.append(f"| {n} | {res[n]['ppl']:.2f} | {res[n]['kl']:.4f} | {res[n]['top1_agree']:.3f} |")
    (out_dir / "NOTES.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"results: {out_dir}")


if __name__ == "__main__":
    main()
