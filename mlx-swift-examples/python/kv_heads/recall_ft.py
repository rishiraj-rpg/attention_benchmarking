"""GQA-4 recall fine-tune, steps 2-3 (results/kv_heads/recall_ft/PLAN.md).

Continues the final GQA-4 student (layer-wise k/v + LoRA r=16 on q/k/v/o from distill_long.py, adapters_400)
on the mixed planted-fact / normal threads from make_recall_train.py. Same objective as distill_long.py:
KL(GQA-8 teacher || student) on the last --tail thread positions + every reply position. On planted
threads the reply is the correct answer, so the teacher's distribution there carries the fact.
Optional fallback (--ce-weight > 0): + cross-entropy on the reply tokens of planted threads.

Held-out check every --eval-every steps (model selection only; the 60 test threads are not touched):
  - KL on the held-out normal threads (reply quality must not drift: distill_long ended at ~0.48),
  - greedy recall on the held-out planted threads (templates H1-H10, never trained on),
  - median log P(reply) on the held-out planted threads (teacher-forced, a smoother recall signal).

Outputs: results/kv_heads/recall_ft/<timestamp>/ (train_log.csv, holdout_<step>.md, NOTES.md)
         models/kv_heads/gqa4_recall_ft/<timestamp>/ (adapters_<step>.safetensors, attn_weights.safetensors)
Usage (repo root):
  python/.venv/bin/python python/kv_heads/recall_ft.py --data results/kv_heads/recall_ft_data/<ts> --trial
  python/.venv/bin/python python/kv_heads/recall_ft.py --data results/kv_heads/recall_ft_data/<ts> --steps 200
  python/.venv/bin/python python/kv_heads/recall_ft.py --data ... --steps 400 --resume <timestamp>
"""
import argparse
import csv
import json
import platform
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import mlx_lm
from mlx_lm.tuner.lora import LoRALinear
from mlx_lm.tuner.trainer import grad_checkpoint

import convert  # sets sys.path to python/
from bench_mac import thermal_state
from check_equivalence import git_info
from distill_long import kl_for, lp_at
from distill_lora import PROJ, Modes, latest_layerwise, load_kv, lora_params
from make_workloads import load_system_prompt
from recover_layerwise import MODEL_BASE, ROOT

sys.path.insert(0, str(ROOT / "python" / "sliding"))
from eval_recall import greedy_reply, has_answer  # noqa: E402

OUT_BASE = ROOT / "results" / "kv_heads" / "recall_ft"
DEFAULT_ADAPTERS = MODEL_BASE / "gqa4_distill_long" / "2026-11-27T023336" / "adapters_400.safetensors"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="make_recall_train.py output folder")
    ap.add_argument("--adapters", type=Path, default=DEFAULT_ADAPTERS)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--scale", type=float, default=20.0)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--tail", type=int, default=128)
    ap.add_argument("--ce-weight", type=float, default=0.0)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--trial", action="store_true")
    ap.add_argument("--resume", help="timestamp of a stopped run: continue from its last adapters (fresh Adam)")
    args = ap.parse_args()
    n = 4

    data = json.loads((args.data / "data.json").read_text())
    T = data["train"]
    H_planted = [t for t in data["holdout"] if t["kind"] == "planted"]
    H_normal = [t for t in data["holdout"] if t["kind"] == "normal"]

    resume_step, start_adapters = 0, args.adapters
    if args.resume:
        prev = max((MODEL_BASE / "gqa4_recall_ft" / args.resume).glob("adapters_*.safetensors"),
                   key=lambda p: int(p.stem.split("_")[1]))
        resume_step = int(prev.stem.split("_")[1])
        assert resume_step < args.steps
        args.adapters = prev

    model, tok, _ = convert.load_reduced(8)
    system_prompt = load_system_prompt()
    assert system_prompt == data["meta"]["system_prompt"], "app system prompt changed since the data was built"
    model.freeze()
    teacher = [{p: getattr(l.self_attn, p) for p in PROJ} for l in model.layers]
    init_kv = latest_layerwise(n)
    kv = load_kv(init_kv, model, n)
    student = [{p: LoRALinear.from_base(m[p], r=args.rank, scale=args.scale) for p in PROJ}
               for m in (dict(t, k_proj=k, v_proj=v) for t, (k, v) in zip(teacher, kv))]
    ad = mx.load(str(args.adapters))
    for i, m in enumerate(student):
        for p in PROJ:
            for t in ("lora_a", "lora_b"):
                setattr(m[p], t, ad[f"model.layers.{i}.self_attn.{p}.{t}"])
    modes = Modes(model)
    modes.add("teacher", 8, teacher)
    modes.add("student", n, student)
    modes.use("student")
    grad_checkpoint(model.layers[0])
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eos_ids = {im_end, tok.eos_token_id}
    print(f"data: {len(T)} train ({sum(t['kind'] == 'planted' for t in T)} planted), held-out "
          f"{len(H_planted)} planted + {len(H_normal)} normal; start {args.adapters.relative_to(ROOT)}")

    opt = optim.Adam(learning_rate=args.lr)

    def loss_fn(m, x, pos, tl, ce_idx, ce_tgt, w):
        h = m.model(x)[0][pos]
        sl = nn.log_softmax(m.model.embed_tokens.as_linear(h).astype(mx.float32), axis=-1)
        loss = (mx.exp(tl) * (tl - sl)).sum(-1).mean()
        if w > 0:
            ce = -mx.take_along_axis(sl[ce_idx], ce_tgt[:, None], axis=-1).mean()
            loss = loss + w * ce
        return loss

    loss_grad = nn.value_and_grad(model, loss_fn)

    def reply_idx(t, pos):
        """Indices into `pos` of the predictions of reply tokens, and those target tokens."""
        first = t["prompt_len"] - 1 - pos[0].item()
        idx = mx.arange(first, pos.shape[0])
        tgt = mx.array(t["ids"][t["prompt_len"]:])
        return idx, tgt

    def step(t):
        x, pos, tl = kl_for(model, modes, t, args.tail)
        idx, tgt = reply_idx(t, pos)
        w = args.ce_weight if t["kind"] == "planted" else 0.0
        loss, g = loss_grad(model, x, pos, tl, idx, tgt, w)
        opt.update(model, g)
        mx.eval(model.trainable_parameters(), opt.state, loss)
        return loss.item()

    def reply_logprob(t):
        x = mx.array(t["ids"])[None]
        pos = mx.arange(t["prompt_len"] - 1, len(t["ids"]) - 1)
        lp = lp_at(model, x, pos)
        tgt = mx.array(t["ids"][t["prompt_len"]:])
        return mx.take_along_axis(lp, tgt[:, None], axis=-1).sum().item()

    def holdout_eval(mode="student"):
        modes.use(mode)
        rows = []
        for t in H_planted:
            g = greedy_reply(model, tok, t["ids"][:t["prompt_len"]], eos_ids)
            rows.append({"template": t["template"], "target": t["target"], "answer": t["answer"],
                         "recalled": has_answer(g, t["answer_variants"]), "logp": reply_logprob(t), "reply": g})
        modes.use("student")
        kls = []
        if mode == "student":
            for t in H_normal:
                x, pos, tl = kl_for(model, modes, t, args.tail)
                sl = lp_at(model, x, pos)
                kls.append((mx.exp(tl) * (tl - sl)).sum(-1).mean().item())
        recall = sum(r["recalled"] for r in rows) / len(rows)
        return (sum(kls) / len(kls) if kls else float("nan")), recall, statistics.median(r["logp"] for r in rows), rows

    if args.trial:
        by_len = {}
        for t in T:
            by_len.setdefault((t["kind"], t["target"]), t)
        for (kind, target), t in sorted(by_len.items(), key=lambda z: (z[0][1], z[0][0])):
            if kind == "planted" or target == 4096:
                mx.reset_peak_memory()
                t0 = time.perf_counter()
                loss = step(t)
                print(f"  {kind:7s} {len(t['ids']):5d} tokens: {time.perf_counter() - t0:5.1f} s/step, loss {loss:.3f}, "
                      f"peak {mx.get_peak_memory() / 2**30:.2f} GB")
        t0 = time.perf_counter()
        g = greedy_reply(model, tok, H_planted[-1]["ids"][:H_planted[-1]["prompt_len"]], eos_ids)
        print(f"  greedy reply, held-out {H_planted[-1]['prompt_len']} tokens: {time.perf_counter() - t0:.1f} s -> {g!r}")
        return

    stamp = args.resume or datetime.now().strftime("%Y-%m-%dT%H%M%S")
    out_dir, model_dir = OUT_BASE / stamp, MODEL_BASE / "gqa4_recall_ft" / stamp
    if args.resume:
        log_f = open(out_dir / "train_log.csv", "a", newline="")
        log = csv.writer(log_f)
        print(f"resuming {stamp} at step {resume_step} (fresh Adam state)")
    else:
        out_dir.mkdir(parents=True, exist_ok=False)
        model_dir.mkdir(parents=True, exist_ok=False)
        log_f = open(out_dir / "train_log.csv", "w", newline="")
        log = csv.writer(log_f)
        log.writerow(["step", "train_loss_avg", "holdout_kl_normal", "holdout_recall", "holdout_reply_logp_median",
                      "elapsed_min", "thermal"])
        _, t_rec, t_lp, t_rows = holdout_eval("teacher")
        print(f"teacher GQA-8 on held-out planted: recall {t_rec:.0%}, reply logp median {t_lp:.2f}")
        (out_dir / "holdout_teacher.md").write_text(
            "\n".join(f"- {r['template']} {r['target']}: {'OK ' if r['recalled'] else 'MISS'} ({r['answer']}) {r['reply']!r}"
                      for r in t_rows) + "\n")
        h, rec, lp, rows = holdout_eval()
        log.writerow([0, "", f"{h:.4f}", f"{rec:.2f}", f"{lp:.2f}", 0, thermal_state()])
        log_f.flush()
        (out_dir / "holdout_0.md").write_text(
            "\n".join(f"- {r['template']} {r['target']}: {'OK ' if r['recalled'] else 'MISS'} ({r['answer']}) {r['reply']!r}"
                      for r in rows) + "\n")
        print(f"step 0: held-out KL {h:.4f}, recall {rec:.0%} (teacher {t_rec:.0%}), reply logp {lp:.2f}")

    t_start, run = time.perf_counter(), []
    for i in range(resume_step, args.steps):
        run.append(step(T[i % len(T)]))
        if (i + 1) % args.eval_every == 0 or i + 1 == args.steps:
            mx.save_safetensors(str(model_dir / f"adapters_{i + 1}.safetensors"), lora_params(student))
            h, rec, lp, rows = holdout_eval()
            el = (time.perf_counter() - t_start) / 60
            th = thermal_state()
            log.writerow([i + 1, f"{sum(run) / len(run):.4f}", f"{h:.4f}", f"{rec:.2f}", f"{lp:.2f}", f"{el:.1f}", th])
            log_f.flush()
            (out_dir / f"holdout_{i + 1}.md").write_text(
                "\n".join(f"- {r['template']} {r['target']}: {'OK ' if r['recalled'] else 'MISS'} ({r['answer']}) "
                          f"{r['reply']!r}" for r in rows) + "\n")
            print(f"step {i + 1}: train loss {sum(run) / len(run):.4f}, held-out KL {h:.4f}, recall {rec:.0%}, "
                  f"reply logp {lp:.2f}, {el:.0f} min, {th}")
            run = []
    log_f.close()
    train_min = (time.perf_counter() - t_start) / 60

    fused = [{p: m[p].fuse() for p in PROJ} for m in student]
    mx.eval([f[p].parameters() for f in fused for p in PROJ])
    weights = model_dir / "attn_weights.safetensors"
    mx.save_safetensors(str(weights),
                        {f"model.layers.{i}.self_attn.{p}.{t}": getattr(f[p], t)
                         for i, f in enumerate(fused) for p in PROJ for t in ("weight", "scales", "biases")},
                        metadata={"num_key_value_heads": str(n), "group_size": "64", "bits": "4"})
    commit, dirty = git_info()
    notes = out_dir / "NOTES.md"
    lines = [
        f"# GQA-4 recall fine-tune ({stamp})", "",
        f"- Command: `python/.venv/bin/python python/kv_heads/recall_ft.py --data {args.data} --steps {args.steps} "
        f"--lr {args.lr} --tail {args.tail}{' --ce-weight ' + str(args.ce_weight) if args.ce_weight else ''}"
        f"{' --resume ' + args.resume if args.resume else ''}`",
        f"- Model: `{data['meta']['model']}`, mlx {mx.__version__}, mlx-lm {mlx_lm.__version__}, {platform.platform()}",
        f"- Git: `{commit}`{' (uncommitted changes)' if dirty else ''}",
        f"- Start: k/v `{init_kv.relative_to(ROOT)}` + LoRA `{start_adapters.relative_to(ROOT)}` (rank {args.rank})",
        f"- Data: `{args.data}` ({len(T)} train threads; held-out {len(H_planted)} planted on unseen templates + "
        f"{len(H_normal)} normal); 1 thread per step, gradient checkpointing",
        f"- Loss: KL(GQA-8 || student) on the last {args.tail} thread positions + all reply positions"
        f"{f' + {args.ce_weight} x CE on planted reply tokens' if args.ce_weight else ''}",
        f"- Training wall time {train_min:.0f} min{' (resumed part)' if args.resume else ''}; curve `train_log.csv`; "
        f"held-out replies `holdout_<step>.md` (teacher: `holdout_teacher.md`); weights `{weights.relative_to(ROOT)}`",
        "", "## Observations", "", "_(fill in)_", "",
    ]
    if args.resume and notes.exists():
        notes.write_text(notes.read_text() + f"\n- Resumed at step {resume_step} -> {args.steps}: {train_min:.0f} min "
                         f"(fresh Adam state); weights `{weights.relative_to(ROOT)}`\n")
    else:
        notes.write_text("\n".join(lines))
    print(f"-> {out_dir}\nweights {weights.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
