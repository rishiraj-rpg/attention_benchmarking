"""Step 3b: long-context LoRA distillation of GQA-n toward GQA-8 (see results/kv_heads/LOG.md).

The 256-token distillation (distill_lora.py) left GQA-4 usable only at <=512 tokens: at >=1024
it leaks `</think>` and drifts. This continues training the same student on app-format long
threads so it learns to use 1k-4k-token contexts with fewer KV heads.

Student: layer-wise k/v (step 1) + LoRA q/k/v/o initialised from distill_lora.py's adapters.
Teacher: stock GQA-8 in the same model (projections swapped per pass).
Data: DailyDialog *train* dialogs (minus exact duplicates of test-workload dialogs), packed into
app-format threads exactly like the app / make_workloads.py: system prompt + Them/Me chat turns
ending on a Them turn + generation prompt (thinking off), followed by the real next Me message
+ <|im_end|>. Target prompt lengths are drawn from --lengths.
Loss: KL(teacher || student) at the last --tail thread positions plus every reply position
(the first reply position is where `</think>` leaked). Logits are computed only at those
positions, so long sequences fit in 8 GB (with gradient checkpointing over the 28 layers).

Outputs:
  results/kv_heads/distill_long/<timestamp>/  train_log.csv, data_ids.json, NOTES.md
  models/kv_heads/gqa<n>_distill_long/<timestamp>/  adapters_<step>.safetensors, attn_weights.safetensors
Then evaluate with: python/kv_heads/eval_quality.py --weights <attn_weights.safetensors>
Usage (repo root):
  python/.venv/bin/python python/kv_heads/distill_long.py --trial     # 1 step per length: timing / memory
  python/.venv/bin/python python/kv_heads/distill_long.py --steps 400
"""

import argparse
import csv
import json
import platform
import random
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
from distill_lora import PROJ, Modes, latest_layerwise, load_kv, lora_params
from make_workloads import flatten, load_dialogs, load_system_prompt
from recover_layerwise import MODEL_BASE, ROOT, WORKLOAD

OUT_BASE = ROOT / "results" / "kv_heads" / "distill_long"


def prompt_len(tok, system_prompt, turns):
    msgs = [{"role": "system", "content": system_prompt}] + [
        {"role": "assistant" if me else "user", "content": t} for me, t in turns]
    return tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False)


def build_threads(tok, system_prompt, work, n, lengths, seed=0):
    """n app-format threads (+ real reply), non-overlapping train dialogs, prompt length <= target."""
    test = load_dialogs("test")
    test_text = {"\n".join(test[i]) for t in work["threads"] for i in t["source_dialog_ids"]}
    train = load_dialogs("train")
    order = [i for i in range(len(train)) if "\n".join(train[i]) not in test_text]
    dropped = len(train) - len(order)
    rng = random.Random(seed)
    rng.shuffle(order)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    out, pos = [], 0
    for s in range(n):
        target = lengths[s % len(lengths)]
        used, turns = [], []
        # take dialogs until the full chat is clearly longer than the target (~ chars/4 heuristic, then exact)
        while pos < len(order):
            used.append(order[pos]); pos += 1
            turns = flatten([train[j] for j in used])
            if len(prompt_len(tok, system_prompt, turns)) > target:
                break
        # largest cut k (thread = turns[:k] ending on Them, i.e. k odd; reply = turns[k] is Me) within target
        ks = [k for k in range(1, len(turns)) if k % 2 == 1]
        lo, hi, best = 0, len(ks) - 1, None
        while lo <= hi:
            mid = (lo + hi) // 2
            if len(prompt_len(tok, system_prompt, turns[:ks[mid]])) <= target:
                best, lo = ks[mid], mid + 1
            else:
                hi = mid - 1
        if best is None:
            continue
        prompt = prompt_len(tok, system_prompt, turns[:best])
        reply = tok.encode(turns[best][1], add_special_tokens=False) + [im_end]
        out.append({"ids": prompt + reply, "prompt_len": len(prompt), "target": target,
                    "train_dialog_ids": used})
    info = {"split": "train", "seed": seed, "dropped_as_test_duplicates": dropped,
            "lengths": lengths, "threads": [{k: v for k, v in t.items() if k != "ids"} | {"tokens": len(t["ids"])}
                                             for t in out]}
    return out, info


def score_positions(t, tail):
    """Positions whose next-token prediction is scored: last `tail` thread positions + reply."""
    start = max(t["prompt_len"] - tail, 1) - 1
    return mx.arange(start, len(t["ids"]) - 1)


def lp_at(model, x, pos):
    h = model.model(x)[0][pos]
    return nn.log_softmax(model.model.embed_tokens.as_linear(h).astype(mx.float32), axis=-1)


def kl_for(model, modes, t, tail):
    x = mx.array(t["ids"])[None]
    pos = score_positions(t, tail)
    modes.use("teacher")
    tl = lp_at(model, x, pos)
    mx.eval(tl)
    modes.use("student")
    return x, pos, tl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-kv", type=int, default=4, choices=[4, 2, 1])
    ap.add_argument("--adapters", type=Path, help="distill_lora.py adapters to start from (default: latest run, last step)")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--scale", type=float, default=20.0)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lengths", type=int, nargs="*", default=[512, 1024, 2048, 3072, 4096])
    ap.add_argument("--tail", type=int, default=128)
    ap.add_argument("--holdout", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--trial", action="store_true")
    ap.add_argument("--resume", help="timestamp of a stopped run: continue it in the same folders from its last "
                    "adapters_<step> (use the same --steps/--lengths so the data order matches; Adam state restarts)")
    args = ap.parse_args()
    n = args.n_kv
    label = convert.LABELS[n]
    resume_step = 0
    if args.resume:
        prev = sorted((MODEL_BASE / f"gqa{n}_distill_long" / args.resume).glob("adapters_*.safetensors"),
                      key=lambda p: int(p.stem.split("_")[1]))[-1]
        resume_step = int(prev.stem.split("_")[1])
        assert args.adapters is None and resume_step < args.steps
        args.adapters = prev
    elif args.adapters is None:
        run = sorted((MODEL_BASE / f"gqa{n}_distill").glob("*/"))[-1]
        args.adapters = max(run.glob("adapters_*.safetensors"), key=lambda p: int(p.stem.split("_")[1]))
    init_kv = latest_layerwise(n)
    start_adapters = args.adapters
    if args.resume:  # original start of the stopped run, for NOTES.md
        run0 = sorted((MODEL_BASE / f"gqa{n}_distill").glob("*/"))[-1]
        start_adapters = max(run0.glob("adapters_*.safetensors"), key=lambda p: int(p.stem.split("_")[1]))

    work = json.loads(WORKLOAD.read_text())
    model, tok, _ = convert.load_reduced(8)
    system_prompt = load_system_prompt()
    assert system_prompt == work["system_prompt"]
    model.freeze()
    teacher = [{p: getattr(l.self_attn, p) for p in PROJ} for l in model.layers]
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

    n_total = args.steps + args.holdout if not args.trial else len(args.lengths)
    threads, info = build_threads(tok, system_prompt, work, n_total + len(args.lengths), args.lengths)
    H = threads[:args.holdout] if not args.trial else []
    T = threads[len(H):]
    print(f"data: {len(T)} train + {len(H)} holdout threads, lengths {args.lengths}, "
          f"{info['dropped_as_test_duplicates']} test duplicates dropped; start adapters {args.adapters.relative_to(ROOT)}")

    opt = optim.Adam(learning_rate=args.lr)

    def loss_fn(m, x, pos, tl):
        h = m.model(x)[0][pos]
        sl = nn.log_softmax(m.model.embed_tokens.as_linear(h).astype(mx.float32), axis=-1)
        return (mx.exp(tl) * (tl - sl)).sum(-1).mean()

    loss_grad = nn.value_and_grad(model, loss_fn)

    def step(t):
        x, pos, tl = kl_for(model, modes, t, args.tail)
        loss, g = loss_grad(model, x, pos, tl)
        opt.update(model, g)
        mx.eval(model.trainable_parameters(), opt.state, loss)
        return loss.item()

    def holdout_eval():
        kls, first_agree = [], 0
        for t in H:
            x, pos, tl = kl_for(model, modes, t, args.tail)
            sl = lp_at(model, x, pos)
            kls.append((mx.exp(tl) * (tl - sl)).sum(-1).mean().item())
            fp = t["prompt_len"] - 1 - pos[0].item()  # index of the first-reply-token prediction
            first_agree += int(tl[fp].argmax().item() == sl[fp].argmax().item())
        return sum(kls) / len(kls), first_agree / len(H)

    if args.trial:
        for t in T[:len(args.lengths)]:
            mx.reset_peak_memory()
            t0 = time.perf_counter()
            loss = step(t)
            print(f"  {len(t['ids'])} tokens: {time.perf_counter() - t0:.1f} s/step, KL {loss:.3f}, "
                  f"peak {mx.get_peak_memory() / 2**30:.2f} GB")
        return

    if args.resume:
        stamp = args.resume
        out_dir, model_dir = OUT_BASE / stamp, MODEL_BASE / f"gqa{n}_distill_long" / stamp
        assert json.loads((out_dir / "data_ids.json").read_text()) == json.loads(json.dumps(info)), "data differs"
        log_f = open(out_dir / "train_log.csv", "a", newline="")
        log = csv.writer(log_f)
        print(f"resuming {stamp} at step {resume_step} (fresh Adam state)")
    else:
        stamp = datetime.now().strftime("%Y-%m-%dT%H%M%S")
        out_dir = OUT_BASE / stamp
        out_dir.mkdir(parents=True, exist_ok=False)
        model_dir = MODEL_BASE / f"gqa{n}_distill_long" / stamp
        model_dir.mkdir(parents=True, exist_ok=False)
        (out_dir / "data_ids.json").write_text(json.dumps(info, indent=1))
        log_f = open(out_dir / "train_log.csv", "w", newline="")
        log = csv.writer(log_f)
        log.writerow(["step", "train_kl_avg", "holdout_kl", "holdout_first_token_agree", "elapsed_min", "thermal"])
        h, fa = holdout_eval()
        log.writerow([0, "", f"{h:.4f}", f"{fa:.2f}", 0, thermal_state()])
        print(f"step 0: holdout KL {h:.4f}, first-reply-token agree {fa:.0%}")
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
                  f"first-token agree {fa:.0%}, {el:.0f} min, {th}")
            run = []
            mx.save_safetensors(str(model_dir / f"adapters_{i + 1}.safetensors"), lora_params(student))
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
    (out_dir / "NOTES.md").write_text("\n".join([
        f"# KV-head reduction: step 3b long-context LoRA distillation, {label} ({stamp})", "",
        f"- Command: `python/.venv/bin/python python/kv_heads/distill_long.py --n-kv {n} --steps {args.steps} "
        f"--lr {args.lr} --tail {args.tail} --lengths {' '.join(map(str, args.lengths))}`",
        f"- Model: `{work['model']}`, mlx {mx.__version__}, mlx-lm {mlx_lm.__version__}, {platform.platform()}",
        f"- Git: `{commit}`{' (uncommitted changes)' if dirty else ''}",
        f"- Start: k/v `{init_kv.relative_to(ROOT)}` + LoRA `{start_adapters.relative_to(ROOT)}` (rank {args.rank})",
        f"- Data: {len(T)} train + {len(H)} holdout app-format DailyDialog-train threads (prompt length <= "
        f"{args.lengths}, real next message as reply), {info['dropped_as_test_duplicates']} test duplicates "
        "dropped (`data_ids.json`); 1 thread per step, gradient checkpointing",
        f"- Loss: KL(GQA-8 || student) on the last {args.tail} thread positions + all reply positions",
        *([f"- Stopped by system memory pressure after step {resume_step}; resumed from "
            f"`{args.adapters.relative_to(ROOT)}` with a fresh Adam state (`--resume {stamp}`)"] if args.resume else []),
        f"- Training wall time {train_min:.0f} min{' (resumed part only)' if args.resume else ''}; curve `train_log.csv`; weights `{weights.relative_to(ROOT)}`",
        f"- Evaluate: `python/.venv/bin/python python/kv_heads/eval_quality.py --weights {weights.relative_to(ROOT)}`",
        "", "## Observations", "", "_(fill in)_", "",
    ]))
    print(f"-> {out_dir}\nweights {weights.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
