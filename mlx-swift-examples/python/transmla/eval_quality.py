"""Step 7: quality on the benchmark test workload, GQA-8 vs MLA (TransMLA, final step-5a weights).

Same procedure and metrics as python/kv_heads/eval_quality.py (its helpers are imported):
workloads/dailydialog_buckets.json (60 DailyDialog test threads, 10 per bucket 128..4096), app
prompts (thinking off). Per thread and config:
  1. reference-reply NLL (real next message + <|im_end|>, teacher-forced) -> perplexity
  2. KL(GQA-8 || config) and top-1 agreement on the same positions
  3. app-style replies (bench_mac.generate: 3 sampled x 60 tokens, temp 0.7 / top-p 0.8 / top-k 20,
     seed 1000 + thread index, EOS ignored) -> <think> leaks, distinct-2, word-F1 vs reference
MLA config = the benchmark configuration (bench.py): new matrices 8-bit, model dtype (bfloat16),
`fast` decode path. For comparison, the GQA-4 long-distilled summary on the same workload
(kv_heads quality_mac/2026-11-27T103520) is added to NOTES.md.

Writes results/transmla/quality_mac/<timestamp>/{per_thread.csv, summary.csv, replies.md, NOTES.md}.
Usage: python/.venv/bin/python python/transmla/eval_quality.py [--weights PATH]
"""

import argparse
import csv
import json
import math
import platform
import sys
from datetime import datetime
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "kv_heads"))
sys.path.insert(0, str(HERE.parent))

import mlx.core as mx  # noqa: E402
import mlx_lm  # noqa: E402

import load_own  # noqa: E402
from bench_mac import generate  # noqa: E402
from check_equivalence import git_info, prompt_ids  # noqa: E402
from eval_quality import distinct2, ref_logprobs, token_f1  # noqa: E402  (kv_heads)
from validate import eos_ids_for  # noqa: E402  (kv_heads)
import mla  # noqa: E402

ROOT = HERE.parents[1]
WORKLOAD = ROOT / "workloads" / "dailydialog_buckets.json"
OUT_BASE = ROOT / "results" / "transmla" / "quality_mac"
GQA4_SUMMARY = ROOT / "results" / "kv_heads" / "quality_mac" / "2026-11-27T103520" / "summary.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path)
    args = ap.parse_args()
    weights = (args.weights or sorted((ROOT / "models" / "transmla" / "recovery").iterdir())[-1] / "mla_weights.safetensors").resolve()

    stamp = datetime.now().strftime("%Y-%m-%dT%H%M%S")
    out_dir = OUT_BASE / stamp
    out_dir.mkdir(parents=True, exist_ok=False)

    work = json.loads(WORKLOAD.read_text())
    model, tok, config = load_own.load(return_config=True)
    assert model.args.tie_word_embeddings
    eos_ids = eos_ids_for(tok, config)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    stock = [l.self_attn for l in model.layers]
    mats, meta = mla.load_mla_weights(weights)
    sets = {"GQA-8": stock, "MLA-r512": [mla.MLAAttention(a, m, 8, fast=True) for a, m in zip(stock, mats)]}
    del mats
    names = list(sets)

    def use(name):
        for l, a in zip(model.layers, sets[name]):
            l.self_attn = a

    rows, reply_md = [], [f"# App-style replies on the test workload ({stamp})", ""]
    print("warmup", flush=True)
    for name in names:
        use(name)
        generate(model, tok, prompt_ids(tok, work["system_prompt"], work["threads"][0]["thread"]), eos_ids, 0)
    for idx, t in enumerate(work["threads"]):
        prompt = prompt_ids(tok, work["system_prompt"], t["thread"])
        ref = tok.encode(t["reference"], add_special_tokens=False) + [im_end]
        tgt = mx.array(ref)
        reply_md += [f"## {t['id']} ({len(prompt)} tokens)", "", f"Reference: {t['reference']}", ""]
        teacher = None
        for name in names:
            use(name)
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
        print(f"{t['id']}: " + ", ".join(f"{r['config']} refPPL {math.exp(r['ref_nll_per_token']):.1f} "
                                         f"KL {r['kl_vs_gqa8']:.3f}" for r in rows[-2:]), flush=True)
    use("GQA-8")

    with open(out_dir / "per_thread.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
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

    gqa4 = [r for r in csv.DictReader(open(GQA4_SUMMARY)) if r["config"] != "GQA-8"] if GQA4_SUMMARY.exists() else []
    commit, dirty = git_info()
    table = ["| Config | Bucket | Ref PPL | KL vs GQA-8 (median) | Top-1 vs GQA-8 | F1 vs ref | distinct-2 | think leaks | KV MB |",
             "|---|---|---|---|---|---|---|---|---|"]
    for s in summary + [{**r, "config": r["config"] + " (kv_heads run)"} for r in gqa4]:
        table.append(f"| {s['config']} | {s['bucket']} | {float(s['ref_ppl']):.1f} | {float(s['kl_vs_gqa8_median']):.3f} | "
                     f"{float(s['top1_vs_gqa8_mean']):.1%} | {float(s['f1_vs_ref_mean']):.3f} | {float(s['distinct2_mean']):.2f} | "
                     f"{s['think_leaks']} | {float(s['kv_mb_median']):.1f} |")
    notes = [
        f"# TransMLA step 7: quality on the test workload, GQA-8 vs MLA-r512 ({stamp})", "",
        f"- Command: `python/.venv/bin/python python/transmla/eval_quality.py"
        f"{' --weights ' + str(args.weights) if args.weights else ''}`",
        f"- Model: `{work['model']}`, mlx {mx.__version__}, mlx-lm {mlx_lm.__version__}, {platform.platform()}",
        f"- Git: `{commit}`{' (uncommitted changes)' if dirty else ''}",
        f"- MLA weights: `{weights.relative_to(ROOT)}` (step 5a, rank {meta['rank']}; 8-bit, bfloat16, `fast` decode path, "
        "as in the step-6 benchmark)",
        f"- Workload: `{WORKLOAD.relative_to(ROOT)}`, {len(work['threads'])} threads, buckets {work['buckets']}",
        "- Metrics as kv_heads/eval_quality.py: Ref PPL = perplexity of the real next message (+ `<|im_end|>`), pooled; "
        "KL / top-1 on the same positions; replies = app procedure (3 sampled x 60 tokens, EOS ignored, cut at EOS); "
        "F1 = word overlap with the reference; distinct-2 = unique-bigram ratio over the 3 replies.",
        f"- GQA-4 rows: copied from `{GQA4_SUMMARY.relative_to(ROOT)}` (long-distilled GQA-4, same workload/procedure, "
        "earlier run) for reference.", "",
        *table, "", "Replies: `replies.md`; per thread: `per_thread.csv`.", "",
    ]
    (out_dir / "NOTES.md").write_text("\n".join(notes))
    print("\n".join(table))
    print(f"-> {out_dir}")


if __name__ == "__main__":
    main()
