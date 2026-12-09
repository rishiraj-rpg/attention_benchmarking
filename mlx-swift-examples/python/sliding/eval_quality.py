"""Step 3: quality on the test workload, Baseline vs sliding window + sinks (budgets 256/512/1024), Mac.

Workload: workloads/dailydialog_buckets.json (60 DailyDialog test threads, 10 per bucket
128..4096 tokens), prompts built exactly like the app (system prompt, chat turns, thinking off).
Per thread and config:
  1. Reference-reply NLL: the real next message + <|im_end|>, teacher-forced THROUGH THE CONFIG'S
     CACHE: prompt prefilled in chunks of 512 (like the app), then the reference tokens as one more
     chunk (the sink+window mask applies to them as it would in decoding). NLL over the reference
     tokens only -> perplexity.
  2. KL(Baseline || config) and top-1 agreement with Baseline on those same positions.
  3. App-style replies (bench_mac.generate: 3 sampled replies, temp 0.7 / top-p 0.8 / top-k 20,
     seed 1000 + thread index, 60 tokens EOS ignored, cut at EOS) -> <think> leaks, distinct-2,
     word-F1 vs the reference. Timings from this run are not the benchmark (step 2).
Where prompt + reference fit in the budget nothing is evicted, so the config equals Baseline
(KL 0, same replies): a built-in sanity check.

Configs differ only in the cache (one model in memory). Uses python/sliding/bench.py's `use`
(model.make_cache) and its sliding-aware copy_cache patch; kv_heads/eval_quality.py's metric
helpers are re-implemented here (not imported) to keep the experiments separate.

Writes results/sliding/quality_mac/<timestamp>/{per_thread.csv, summary.csv, replies.md, NOTES.md}.
With --sys-sinks the sinks are the whole system block (system prompt + chat-template wrapper,
74 tokens for this workload; a prefix of every prompt) instead of 4 tokens: configs
"Window+sys-<budget>", same total budget (window = budget - sinks), so memory/compute equal plain
Window and only which tokens are kept differs.

Usage (repo root): python/.venv/bin/python python/sliding/eval_quality.py [--budgets 256 512 1024]
    [--sys-sinks] [--threads-per-bucket N]
"""

import argparse
import csv
import json
import math
import platform
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # python/
sys.path.insert(0, str(HERE))

import mlx.core as mx
import mlx.nn as nn
import mlx_lm
from mlx_lm.models.cache import make_prompt_cache

import load_own
from bench import eos_ids_for, use  # importing bench also patches bench_mac.copy_cache
from bench_mac import generate
from check_equivalence import git_info, prompt_ids

ROOT = HERE.parent.parent
WORKLOAD = ROOT / "workloads" / "dailydialog_buckets.json"
OUT_BASE = ROOT / "results" / "sliding" / "quality_mac"
PREFILL_STEP = 512


def ref_logprobs(model, prompt, ref):
    """Log-probs [len(ref), vocab] at the positions predicting each reference token, computed
    through the model's cache (make_prompt_cache -> config's cache)."""
    cache = make_prompt_cache(model)
    p = mx.array(prompt)
    L, off = len(prompt), 0
    while L - off > PREFILL_STEP:
        model(p[None, off:off + PREFILL_STEP], cache=cache)
        mx.eval([s for c in cache for s in c.state])
        off += PREFILL_STEP
    last = model(p[None, off:], cache=cache)[:, -1:]           # predicts ref[0]
    rest = model(mx.array(ref[:-1])[None], cache=cache)          # predict ref[1:]
    logits = mx.concatenate([last, rest], axis=1)[0].astype(mx.float32)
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
    ap.add_argument("--budgets", type=int, nargs="*", default=[256, 512, 1024])
    ap.add_argument("--sys-sinks", action="store_true",
                    help="sinks = whole system block instead of 4 tokens (configs Window+sys-<budget>)")
    ap.add_argument("--threads-per-bucket", type=int)
    ap.add_argument("--model", help="weights path/repo (default: the workload's model), e.g. the "
                    "pruned SFT folder b1-w5568-4bit-v69k-dwq; KL is then vs that model's own Baseline")
    ap.add_argument("--out-base", type=Path, default=OUT_BASE)
    args = ap.parse_args()

    stamp = datetime.now().strftime("%Y-%m-%dT%H%M%S")
    out_dir = args.out_base.resolve() / stamp
    out_dir.mkdir(parents=True, exist_ok=False)

    work = json.loads(WORKLOAD.read_text())
    model_id = args.model or work["model"]
    model, tok, config = load_own.load(model_id, return_config=True)
    assert type(model).__module__ == "qwen3_own", type(model).__module__
    eos_ids = eos_ids_for(tok, config)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    sys_block = tok.apply_chat_template(
        [{"role": "system", "content": work["system_prompt"]}], tokenize=True)
    sinks = len(sys_block) if args.sys_sinks else 4
    label = "Window+sys" if args.sys_sinks else "Window"
    assert all(b > sinks for b in args.budgets), (args.budgets, sinks)
    configs = [("Baseline", None)] + [(f"{label}-{b}", b) for b in args.budgets]
    names = [n for n, _ in configs]

    threads = []
    for b in work["buckets"]:
        threads += [t for t in work["threads"] if t["bucket"] == b][: args.threads_per_bucket]
    index = {t["id"]: i for i, t in enumerate(work["threads"])}

    rows, reply_md = [], [f"# App-style replies, Baseline vs sliding window + sinks ({stamp})", ""]
    for t in threads:
        idx = index[t["id"]]
        prompt = prompt_ids(tok, work["system_prompt"], t["thread"])
        assert prompt[:len(sys_block)] == sys_block, t["id"]  # sinks = exactly the system block
        ref = tok.encode(t["reference"], add_special_tokens=False) + [im_end]
        tgt = mx.array(ref)
        reply_md += [f"## {t['id']} ({len(prompt)} tokens)", "", f"Reference: {t['reference']}", ""]
        teacher = None
        for name, budget in configs:
            use(model, budget, sinks)
            lp = ref_logprobs(model, prompt, ref)
            if teacher is None:
                teacher = lp
            nll = -mx.take_along_axis(lp, tgt[:, None], axis=-1).sum().item()
            kl = (mx.exp(teacher) * (teacher - lp)).sum(-1).mean().item()
            top1 = (teacher.argmax(-1) == lp.argmax(-1)).astype(mx.float32).mean().item()
            s, replies = generate(model, tok, prompt, eos_ids, 1000 + idx)
            replies += [""] * (3 - len(replies))
            rows.append({
                "config": name, "budget": budget or "", "bucket": t["bucket"], "thread_id": t["id"],
                "prompt_tokens": len(prompt), "ref_tokens": len(ref),
                "evicts": budget is not None and len(prompt) + len(ref) > budget,
                "ref_nll_sum": nll, "ref_nll_per_token": nll / len(ref),
                "kl_vs_baseline": kl, "top1_vs_baseline": top1,
                "think_leaked": s["think_leaked"], "distinct2": distinct2(replies),
                "f1_vs_ref_mean": sum(token_f1(r, t["reference"]) for r in replies) / 3,
                "kv_bytes": s["kv_bytes"], "reply1": replies[0], "reply2": replies[1], "reply3": replies[2],
            })
            reply_md.append(f"**{name}**")
            reply_md += [f"{i + 1}. {r}" for i, r in enumerate(replies)] + [""]
        use(model, None)
        print(f"{t['id']}: " + ", ".join(
            f"{r['config']} PPL {math.exp(r['ref_nll_per_token']):.1f} KL {r['kl_vs_baseline']:.3f}"
            for r in rows[-len(configs):]), flush=True)

    with open(out_dir / "per_thread.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    summary = []
    for name in names:
        for b in work["buckets"] + ["all"]:
            rs = [r for r in rows if r["config"] == name and (b == "all" or r["bucket"] == b)]
            if not rs:
                continue
            ntok = sum(r["ref_tokens"] for r in rs)
            summary.append({
                "config": name, "bucket": b, "threads": len(rs),
                "evicting_threads": sum(r["evicts"] for r in rs),
                "ref_ppl": math.exp(sum(r["ref_nll_sum"] for r in rs) / ntok),
                "kl_vs_baseline_median": median(r["kl_vs_baseline"] for r in rs),
                "kl_vs_baseline_mean": sum(r["kl_vs_baseline"] for r in rs) / len(rs),
                "top1_vs_baseline_mean": sum(r["top1_vs_baseline"] for r in rs) / len(rs),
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
    table = ["| Config | Bucket | evicting | Ref PPL | KL vs Baseline (median / mean) | Top-1 vs Baseline | "
             "F1 vs ref | distinct-2 | think leaks | KV MB |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for s in summary:
        table.append(f"| {s['config']} | {s['bucket']} | {s['evicting_threads']}/{s['threads']} | "
                     f"{s['ref_ppl']:.2f} | {s['kl_vs_baseline_median']:.4f} / {s['kl_vs_baseline_mean']:.4f} | "
                     f"{s['top1_vs_baseline_mean']:.1%} | {s['f1_vs_ref_mean']:.3f} | {s['distinct2_mean']:.2f} | "
                     f"{s['think_leaks']} | {s['kv_mb_median']:.1f} |")
    cmd = ("python/.venv/bin/python python/sliding/eval_quality.py"
           f"{' --budgets ' + ' '.join(map(str, args.budgets)) if args.budgets != [256, 512, 1024] else ''}"
           f"{' --sys-sinks' if args.sys_sinks else ''}"
           f"{' --threads-per-bucket ' + str(args.threads_per_bucket) if args.threads_per_bucket else ''}"
           f"{' --model ' + args.model if args.model else ''}"
           f"{' --out-base ' + str(args.out_base) if args.out_base != OUT_BASE else ''}")
    notes = [
        f"# Sliding window + {'system-block sinks' if args.sys_sinks else 'sinks'}: quality on the test "
        f"workload, Mac ({stamp})", "",
        f"- Command: `{cmd}`",
        f"- Model: `{model_id}` (4-bit), owned qwen3_own.py, mlx {mx.__version__}, "
        f"mlx-lm {mlx_lm.__version__}, {platform.platform()}",
        f"- Git: `{commit}`{' (uncommitted changes)' if dirty else ''}",
        f"- Configs: {', '.join(names)} ({sinks} sink tokens"
        f"{' = the whole system block' if args.sys_sinks else ''} + window, budget = keys per layer/KV head, "
        f"window = budget - {sinks})",
        f"- Workload: `{WORKLOAD.relative_to(ROOT)}`, {len(threads)} threads, buckets {work['buckets']}",
        "- Ref PPL: perplexity of the real next message (+ `<|im_end|>`) given the app prompt, pooled over "
        "tokens, teacher-forced through each config's cache (prefill chunks of 512, then the reference as "
        "one chunk). KL / top-1 vs Baseline on the same positions. Replies: app procedure (3 sampled x 60 "
        "tokens, EOS ignored, cut at EOS); F1 = word overlap with the reference (rough); distinct-2 = "
        "unique-bigram ratio over the 3 replies. 'evicting' = threads with prompt + reference > budget.", "",
        *table, "", "Replies: `replies.md`; per thread: `per_thread.csv`.", "", "## Observations", "",
        "_(fill in)_", "",
    ]
    (out_dir / "NOTES.md").write_text("\n".join(notes))
    print(f"-> {out_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
