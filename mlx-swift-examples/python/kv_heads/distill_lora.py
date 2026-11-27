"""Step 3: end-to-end LoRA distillation of a reduced-KV model toward GQA-8 (see results/kv_heads/LOG.md).

Student: GQA-n with k/v from step 1 (layer-wise recovered), LoRA (rank r) on q/k/v/o of every
layer; everything else frozen 4-bit. Teacher: the stock GQA-8 model. Both live in ONE model:
only the 4 attention projections and n_kv_heads are swapped per pass, so the teacher is exactly
the stock model and memory stays ~1 model.
Loss: KL(teacher || student) over every token of each chunk (full vocabulary, temperature 1).
After training, LoRA is fused into the weights and requantized (group 64, 4 bit), as for k/v.

Data: all DailyDialog *train* dialogs minus exact duplicates of test-workload dialogs (same
builder as step 1), packed into --chunk-token chunks; the last --holdout chunks are held out.
Evaluation: the step 0 validation set (DailyDialog validation) + greedy replies on test threads.

Outputs:
  results/kv_heads/distill/<timestamp>/  train_log.csv, data_ids.json, eval.json, replies.md, NOTES.md
  models/kv_heads/gqa<n>_distill/<timestamp>/  adapters_<step>.safetensors, attn_weights.safetensors
Usage (repo root):
  python/.venv/bin/python python/kv_heads/distill_lora.py --trial            # ~30 steps, timing
  python/.venv/bin/python python/kv_heads/distill_lora.py --steps 3000
"""

import argparse
import csv
import json
import math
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
from check_equivalence import git_info, prompt_ids
from diagnose import make_sequences
from make_workloads import load_dialogs, load_system_prompt
from recover_layerwise import MODEL_BASE, ROOT, WORKLOAD, train_chunks
from validate import logits_and_greedy

OUT_BASE = ROOT / "results" / "kv_heads" / "distill"
REPLY_THREADS = ["b128_00", "b512_00", "b1024_00"]
PROJ = ("q_proj", "k_proj", "v_proj", "o_proj")


def latest_layerwise(n):
    runs = sorted((MODEL_BASE / f"gqa{n}_layerwise").glob("*/kv_weights.safetensors"))
    if not runs:
        raise FileNotFoundError(f"no layer-wise weights for GQA-{n}; run recover_layerwise.py first")
    return runs[-1]


def load_kv(path, model, n):
    w = mx.load(str(path))
    out = []
    for i, layer in enumerate(model.layers):
        pair = []
        for name in ("k_proj", "v_proj"):
            like = getattr(layer.self_attn, name)
            q = nn.QuantizedLinear(2048, n * 128, bias=False, group_size=like.group_size, bits=like.bits)
            for t in ("weight", "scales", "biases"):
                setattr(q, t, w[f"model.layers.{i}.self_attn.{name}.{t}"])
            pair.append(q)
        out.append(pair)
    return out


class Modes:
    """Holds per-layer module sets and swaps them into the model."""

    def __init__(self, model):
        self.model = model
        self.sets = {}

    def add(self, name, n_kv, layers):  # layers: list of {proj: module}
        self.sets[name] = (n_kv, layers)

    def use(self, name):
        n_kv, layers = self.sets[name]
        for layer, mods in zip(self.model.layers, layers):
            a = layer.self_attn
            for p in PROJ:
                setattr(a, p, mods[p])
            a.n_kv_heads = n_kv


def kl_terms(t_lp, s_logits):
    s_lp = nn.log_softmax(s_logits.astype(mx.float32), axis=-1)
    return (mx.exp(t_lp) * (t_lp - s_lp)).sum(-1)  # per token


def teacher_lp(model, modes, x):
    modes.use("teacher")
    lp = nn.log_softmax(model(x).astype(mx.float32), axis=-1)
    mx.eval(lp)
    modes.use("student")
    return lp


def holdout_kl(model, modes, H):
    tot = 0.0
    for i in range(H.shape[0]):
        x = H[i:i + 1]
        t = teacher_lp(model, modes, x)
        tot += kl_terms(t, model(x)).mean().item()
    return tot / H.shape[0]


def score_val(model, modes, names, seqs):
    """Like diagnose.score_all but swapping full q/k/v/o sets."""
    acc = {n: {"nll": 0.0, "kl": 0.0, "agree": 0.0} for n in names}
    count = 0
    for s in seqs:
        ids = mx.array(s["ids"])
        tgt = ids[s["score_from"]:]

        def lp_of(name):
            modes.use(name)
            lp = nn.log_softmax(model(ids[None, :-1])[0].astype(mx.float32), axis=-1)[s["score_from"] - 1:]
            mx.eval(lp)
            return lp

        t = lp_of("teacher")
        for n in names:
            lp = t if n == "teacher" else lp_of(n)
            a = acc[n]
            a["nll"] += -mx.take_along_axis(lp, tgt[:, None], axis=-1).sum().item()
            a["kl"] += (mx.exp(t) * (t - lp)).sum().item()
            a["agree"] += (t.argmax(-1) == lp.argmax(-1)).sum().item()
        count += tgt.size
    return {n: {"ppl": math.exp(a["nll"] / count), "kl": a["kl"] / count,
                "top1_agree": a["agree"] / count, "tokens": count} for n, a in acc.items()}


def lora_params(student):
    return {f"model.layers.{i}.self_attn.{p}.{t}": getattr(m[p], t)
            for i, m in enumerate(student) for p in PROJ for t in ("lora_a", "lora_b")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-kv", type=int, default=4, choices=[4, 2, 1])
    ap.add_argument("--init", type=Path, help="layer-wise kv_weights.safetensors (default: latest)")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--scale", type=float, default=20.0)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--holdout", type=int, default=16)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--trial", action="store_true", help="timing + KL before/after, no outputs")
    ap.add_argument("--trial-steps", type=int, default=30)
    args = ap.parse_args()
    n = args.n_kv
    label = convert.LABELS[n]
    init = args.init or latest_layerwise(n)

    work = json.loads(WORKLOAD.read_text())
    model, tok, _ = convert.load_reduced(8)
    system_prompt = load_system_prompt()
    assert system_prompt == work["system_prompt"]
    model.freeze()

    # module sets: teacher (stock), layer-wise (step 1), student (layer-wise + LoRA)
    teacher = [{p: getattr(l.self_attn, p) for p in PROJ} for l in model.layers]
    kv = load_kv(init, model, n)
    layerwise = [dict(t, k_proj=k, v_proj=v) for t, (k, v) in zip(teacher, kv)]
    student = [{p: LoRALinear.from_base(m[p], r=args.rank, scale=args.scale) for p in PROJ} for m in layerwise]
    modes = Modes(model)
    modes.add("teacher", 8, teacher)
    modes.add("layerwise", n, layerwise)
    modes.add("student", n, student)
    modes.use("student")
    n_train_params = sum(v.size for v in lora_params(student).values())
    if args.grad_checkpoint:
        grad_checkpoint(model.layers[0])

    n_dialogs = len(load_dialogs("train"))
    chunks, data_info = train_chunks(tok, system_prompt, work, n_dialogs // 4, 4, args.chunk)
    H, T = chunks[-args.holdout:], chunks[:-args.holdout]
    print(f"data: {T.shape[0]} train chunks + {H.shape[0]} holdout x {args.chunk} tokens "
          f"({T.size / 1e6:.2f}M train tokens); {data_info['dropped_as_test_duplicates']} test duplicates dropped; "
          f"LoRA params {n_train_params / 1e6:.2f}M; init {init.relative_to(ROOT)}")

    opt = optim.Adam(learning_rate=args.lr)
    loss_grad = nn.value_and_grad(model, lambda m, x, t: kl_terms(t, m(x)).mean())
    rng = random.Random(0)
    order = list(range(T.shape[0]))
    rng.shuffle(order)

    def train_step(step):
        x = T[order[step % len(order)]][None]
        t = teacher_lp(model, modes, x)
        loss, g = loss_grad(model, x, t)
        opt.update(model, g)
        mx.eval(model.trainable_parameters(), opt.state, loss)
        return loss.item()

    if args.trial:
        h0 = holdout_kl(model, modes, H[:4])
        train_step(0)  # warm-up / compile
        t0 = time.perf_counter()
        k = args.trial_steps
        losses = [train_step(s) for s in range(1, k + 1)]
        dt = (time.perf_counter() - t0) / k
        h1 = holdout_kl(model, modes, H[:4])
        print(f"holdout KL (4 chunks) before {h0:.4f} -> after {k + 1} steps {h1:.4f}; "
              f"train KL last 10 avg {sum(losses[-10:]) / len(losses[-10:]):.4f}")
        print(f"{dt:.2f} s/step = {args.chunk / dt:.0f} tok/s; peak mem {mx.get_peak_memory() / 2**30:.2f} GB")
        print(f"projected: 1 epoch ({T.shape[0]} steps of {args.chunk} tokens) {T.shape[0] * dt / 3600:.1f} h; "
              f"{args.steps} steps {args.steps * dt / 3600:.1f} h (+ holdout evals, + ~15 min final eval)")
        return

    stamp = datetime.now().strftime("%Y-%m-%dT%H%M%S")
    out_dir = OUT_BASE / stamp
    out_dir.mkdir(parents=True, exist_ok=False)
    model_dir = MODEL_BASE / f"gqa{n}_distill" / stamp
    model_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "data_ids.json").write_text(json.dumps(data_info, indent=1))

    log_f = open(out_dir / "train_log.csv", "w", newline="")
    log = csv.writer(log_f)
    log.writerow(["step", "train_kl_avg", "holdout_kl", "elapsed_min", "thermal"])
    h = holdout_kl(model, modes, H)
    log.writerow([0, "", f"{h:.4f}", 0, thermal_state()])
    print(f"step 0: holdout KL {h:.4f}")
    t_start, run = time.perf_counter(), []
    for step in range(args.steps):
        run.append(train_step(step))
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            h = holdout_kl(model, modes, H)
            el = (time.perf_counter() - t_start) / 60
            th = thermal_state()
            log.writerow([step + 1, f"{sum(run) / len(run):.4f}", f"{h:.4f}", f"{el:.1f}", th])
            log_f.flush()
            print(f"step {step + 1}: train KL {sum(run) / len(run):.4f}, holdout KL {h:.4f}, {el:.0f} min, {th}")
            run = []
            mx.save_safetensors(str(model_dir / f"adapters_{step + 1}.safetensors"), lora_params(student))
    log_f.close()
    train_min = (time.perf_counter() - t_start) / 60

    # fuse LoRA -> 4-bit weights; save
    fused = [{p: m[p].fuse() for p in PROJ} for m in student]
    mx.eval([f[p].parameters() for f in fused for p in PROJ])
    modes.add("distilled", n, fused)
    mx.save_safetensors(str(model_dir / "attn_weights.safetensors"),
                        {f"model.layers.{i}.self_attn.{p}.{t}": getattr(f[p], t)
                         for i, f in enumerate(fused) for p in PROJ for t in ("weight", "scales", "biases")},
                        metadata={"num_key_value_heads": str(n), "group_size": "64", "bits": "4"})

    # evaluation
    print("eval")
    names = ["teacher", "layerwise", "distilled"]
    display = {"teacher": "GQA-8", "layerwise": f"{label} layer-wise (step 1)", "distilled": f"{label} distilled"}
    val = make_sequences(tok, system_prompt, 16, 4, None)
    res = score_val(model, modes, names, val)
    res = {display[k]: v for k, v in res.items()}
    for k, r in res.items():
        print(f"  {k:28s} ppl {r['ppl']:9.2f}  KL {r['kl']:.4f}  top1 {r['top1_agree']:.1%}")

    replies = [f"# Greedy replies ({stamp})", ""]
    by_id = {t["id"]: t for t in work["threads"]}
    for tid in REPLY_THREADS:
        ids = prompt_ids(tok, system_prompt, by_id[tid]["thread"])
        replies += [f"## {tid} ({len(ids)} tokens)", "", f"Reference (real next message): {by_id[tid]['reference']}", ""]
        for name in names:
            modes.use(name)
            _, toks, _, _, _ = logits_and_greedy(model, ids)
            text = tok.decode(toks).split("<|im_end|>")[0].strip()
            replies.append(f"- **{display[name]}**: {text}")
        replies.append("")
    (out_dir / "replies.md").write_text("\n".join(replies))
    (out_dir / "eval.json").write_text(json.dumps({"validation": res, "args": {k: str(v) for k, v in vars(args).items()},
                                                   "init": str(init.relative_to(ROOT))}, indent=2))

    commit, dirty = git_info()
    table = ["| Config | Perplexity | KL vs GQA-8 | Top-1 agree |", "|---|---|---|---|"]
    table += [f"| {k} | {r['ppl']:.2f} | {r['kl']:.3f} | {r['top1_agree']:.1%} |" for k, r in res.items()]
    notes = [
        f"# KV-head reduction: step 3 LoRA distillation, {label} ({stamp})", "",
        f"- Command: `python/.venv/bin/python python/kv_heads/distill_lora.py --n-kv {n} --rank {args.rank} "
        f"--scale {args.scale} --lr {args.lr} --steps {args.steps} --chunk {args.chunk} --holdout {args.holdout}"
        f"{' --grad-checkpoint' if args.grad_checkpoint else ''}`",
        f"- Model: `{work['model']}`, mlx {mx.__version__}, mlx-lm {mlx_lm.__version__}, {platform.platform()}",
        f"- Git: `{commit}`{' (uncommitted changes)' if dirty else ''}",
        f"- Init: `{init.relative_to(ROOT)}` (step 1 layer-wise k/v); LoRA rank {args.rank} on q/k/v/o, "
        f"{n_train_params / 1e6:.2f}M trainable params; loss KL(GQA-8 || student), batch 1 x {args.chunk} tokens",
        f"- Data: DailyDialog train, {T.shape[0]} chunks ({T.size / 1e6:.2f}M tokens, {args.steps} steps = "
        f"{args.steps / T.shape[0]:.2f} epochs), {H.shape[0]} holdout chunks; "
        f"{data_info['dropped_as_test_duplicates']} test duplicates dropped (`data_ids.json`)",
        f"- Training wall time {train_min:.0f} min; holdout KL curve `train_log.csv`; "
        f"weights `{model_dir.relative_to(ROOT)}/attn_weights.safetensors` (LoRA fused, 4-bit)",
        "", "## Validation set (same as steps 0-1)", "", *table, "",
        "Greedy replies on test-workload threads: `replies.md`.", "", "## Observations", "", "_(fill in)_", "",
    ]
    (out_dir / "NOTES.md").write_text("\n".join(notes))
    print(f"-> {out_dir}")


if __name__ == "__main__":
    main()
