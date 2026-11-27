"""Quality evaluation on the benchmark test workload: GQA-8 vs a reduced-KV model (see LOG.md).

Workload: workloads/dailydialog_buckets.json (60 DailyDialog test threads, 10 per bucket
128..4096 tokens), prompts built exactly like the app (system prompt, chat turns, thinking off).
Per thread and config:
  1. Reference-reply NLL: prompt + real next message + <|im_end|>, teacher-forced; NLL over the
     reference tokens only -> perplexity (the app-relevant quality metric).
  2. KL(GQA-8 || config) and top-1 agreement with GQA-8 on those same reference positions.
  3. App-style replies (bench_mac.generate: 3 sampled replies, temp 0.7 / top-p 0.8 / top-k 20,
     seed 1000 + thread index, 60 tokens EOS ignored) -> replies, <think> leaks, repetition
     (distinct-2), token-F1 vs reference. Timings from this run are NOT the benchmark (step 4).

Configs: GQA-8 (stock) and the reduced model from --weights (attn_weights.safetensors of
distill_lora.py, i.e. fused q/k/v/o; default: latest gqa<n>_distill). One model in memory,
attention projections swapped per config.

Writes results/kv_heads/quality_mac/<timestamp>/{per_thread.csv, summary.csv, replies.md, NOTES.md}.
Usage (repo root): python/.venv/bin/python python/kv_heads/eval_quality.py [--n-kv 4] [--weights PATH]
"""

import argparse
import csv
import json
import math
import platform
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import median

import mlx.core as mx
import mlx.nn as nn
import mlx_lm

import convert  # sets sys.path to python/
from bench_mac import generate
from check_equivalence import git_info, prompt_ids
from distill_lora import PROJ, Modes
from recover_layerwise import MODEL_BASE, ROOT, WORKLOAD
from validate import eos_ids_for

OUT_BASE = ROOT / "results" / "kv_heads" / "quality_mac"


def load_attn(path, model):
    w = mx.load(str(path))
    sets = []
    for i in range(len(model.layers)):
        mods = {}
        for p in PROJ:
            pre = f"model.layers.{i}.self_attn.{p}."
            out_dim, packed_in = w[pre + "weight"].shape
            m = nn.QuantizedLinear(packed_in * 32 // 4, out_dim, bias=False, group_size=64, bits=4)
            for t in ("weight", "scales", "biases"):
                setattr(m, t, w[pre + t])
            mods[p] = m
        sets.append(mods)
    return sets


def ref_logprobs(model, prompt, ref):
    """Log-probs at the positions predicting the reference tokens (lm head only on the tail)."""
    ids = mx.array(prompt + ref)
    h = model.model(ids[None, :-1])[:, len(prompt) - 1:]
    logits = model.model.embed_tokens.as_linear(h)[0].astype(mx.float32)  # tied embeddings
    lp = nn.log_softmax(logits, axis=-1)
    mx.eval(lp)
    return lp


def words(s):
    return re.findall(r"[a-z0-9']+", s.lower())


def token_f1(a, b):
    a, b = words(a), words(b)
    if not a or not b:
        return 0.0
    common = sum((Counter(a) & Counter(b)).values())
    if common == 0:
        return 0.0
    p, r = common / len(a), common / len(b)
    return 2 * p * r / (p + r)


def distinct2(texts):
    bigrams = [tuple(w[i:i + 2]) for t in texts for w in [words(t)] for i in range(len(w) - 1)]
    return len(set(bigrams)) / len(bigrams) if bigrams else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-kv", type=int, default=4, choices=[4, 2, 1])
    ap.add_argument("--weights", type=Path)
    args = ap.parse_args()
    n = args.n_kv
    label = f"{convert.LABELS[n]} distilled"
    weights = (args.weights or sorted((MODEL_BASE / f"gqa{n}_distill").glob("*/attn_weights.safetensors"))[-1]).resolve()

    stamp = datetime.now().strftime("%Y-%m-%dT%H%M%S")
    out_dir = OUT_BASE / stamp
    out_dir.mkdir(parents=True, exist_ok=False)

    work = json.loads(WORKLOAD.read_text())
    model, tok, config = convert.load_reduced(8)
    assert model.args.tie_word_embeddings
    eos_ids = eos_ids_for(tok, config)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    modes = Modes(model)
    modes.add("GQA-8", 8, [{p: getattr(l.self_attn, p) for p in PROJ} for l in model.layers])
    modes.add(label, n, load_attn(weights, model))
    names = ["GQA-8", label]

    rows, reply_md = [], [f"# App-style replies on the test workload ({stamp})", ""]
    print("warmup")
    for name in names:
        modes.use(name)
        generate(model, tok, prompt_ids(tok, work["system_prompt"], work["threads"][0]["thread"]), eos_ids, 0)
    for idx, t in enumerate(work["threads"]):
        prompt = prompt_ids(tok, work["system_prompt"], t["thread"])
        ref = tok.encode(t["reference"], add_special_tokens=False) + [im_end]
        tgt = mx.array(ref)
        reply_md += [f"## {t['id']} ({len(prompt)} tokens)", "", f"Reference: {t['reference']}", ""]
        teacher = None
        for name in names:
            modes.use(name)
            lp = ref_logprobs(model, prompt, ref)
            if teacher is None:
                teacher = lp
            nll = -mx.take_along_axis(lp, tgt[:, None], axis=-1).sum().item()
            kl = (mx.exp(teacher) * (teacher - lp)).sum(-1).mean().item()
            top1 = (teacher.argmax(-1) == lp.argmax(-1)).astype(mx.float32).mean().item()
            s, replies = generate(model, tok, prompt, eos_ids, 1000 + idx)
            replies += [""] * (3 - len(replies))
            rows.append({
                "config": name, "bucket": t["bucket"], "thread_id": t["id"], "prompt_tokens": len(prompt),
                "ref_tokens": len(ref), "ref_nll_sum": nll, "ref_nll_per_token": nll / len(ref),
                "kl_vs_gqa8": kl, "top1_vs_gqa8": top1,
                "think_leaked": s["think_leaked"], "distinct2": distinct2(replies),
                "f1_vs_ref_mean": sum(token_f1(r, t["reference"]) for r in replies) / 3,
                "kv_bytes": s["kv_bytes"], "reply1": replies[0], "reply2": replies[1], "reply3": replies[2],
            })
            reply_md.append(f"**{name}**")
            reply_md += [f"{i + 1}. {r}" for i, r in enumerate(replies)] + [""]
        print(f"{t['id']}: " + ", ".join(
            f"{r['config']} refPPL {math.exp(r['ref_nll_per_token']):.1f} KL {r['kl_vs_gqa8']:.3f}"
            for r in rows[-2:]))

    with open(out_dir / "per_thread.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # summary per config x bucket (+ all): reference PPL pooled over tokens
    summary = []
    for name in names:
        for b in work["buckets"] + ["all"]:
            rs = [r for r in rows if r["config"] == name and (b == "all" or r["bucket"] == b)]
            ntok = sum(r["ref_tokens"] for r in rs)
            summary.append({
                "config": name, "bucket": b, "threads": len(rs),
                "ref_ppl": math.exp(sum(r["ref_nll_sum"] for r in rs) / ntok),
                "kl_vs_gqa8_median": median(r["kl_vs_gqa8"] for r in rs),
                "top1_vs_gqa8_mean": sum(r["top1_vs_gqa8"] for r in rs) / len(rs),
                "f1_vs_ref_mean": sum(r["f1_vs_ref_mean"] for r in rs) / len(rs),
                "distinct2_mean": sum(r["distinct2"] for r in rs) / len(rs),
                "think_leaks": sum(r["think_leaked"] for r in rs),
                "kv_mb_median": median(r["kv_bytes"] for r in rs) / 2**20,
            })
    with open(out_dir / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    (out_dir / "replies.md").write_text("\n".join(reply_md))

    commit, dirty = git_info()
    table = ["| Config | Bucket | Ref PPL | KL vs GQA-8 (median) | Top-1 vs GQA-8 | F1 vs ref | distinct-2 | think leaks | KV MB |",
             "|---|---|---|---|---|---|---|---|---|"]
    for s in summary:
        table.append(f"| {s['config']} | {s['bucket']} | {s['ref_ppl']:.1f} | {s['kl_vs_gqa8_median']:.3f} | "
                     f"{s['top1_vs_gqa8_mean']:.1%} | {s['f1_vs_ref_mean']:.3f} | {s['distinct2_mean']:.2f} | "
                     f"{s['think_leaks']} | {s['kv_mb_median']:.1f} |")
    notes = [
        f"# KV-head reduction: quality on the test workload, GQA-8 vs {label} ({stamp})", "",
        f"- Command: `python/.venv/bin/python python/kv_heads/eval_quality.py --n-kv {n}"
        f"{' --weights ' + str(args.weights) if args.weights else ''}`",
        f"- Model: `{work['model']}`, mlx {mx.__version__}, mlx-lm {mlx_lm.__version__}, {platform.platform()}",
        f"- Git: `{commit}`{' (uncommitted changes)' if dirty else ''}",
        f"- {label} weights: `{weights.relative_to(ROOT)}`",
        f"- Workload: `{WORKLOAD.relative_to(ROOT)}` (unchanged), {len(work['threads'])} threads, "
        f"buckets {work['buckets']}",
        "- Ref PPL: perplexity of the real next message (+ `<|im_end|>`) given the app prompt, pooled over "
        "tokens. KL / top-1 on the same positions. Replies: app procedure (3 sampled x 60 tokens, EOS "
        "ignored, cut at EOS); F1 = word-overlap with the reference (rough); distinct-2 = unique bigram "
        "ratio over the 3 replies.", "",
        *table, "", "Replies: `replies.md`; per thread: `per_thread.csv`.", "", "## Observations", "",
        "_(fill in)_", "",
    ]
    (out_dir / "NOTES.md").write_text("\n".join(notes))
    print(f"-> {out_dir}")


if __name__ == "__main__":
    main()
