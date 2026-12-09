"""Planted-fact recall, Baseline vs sliding window + sinks, Mac.

Workload: workloads/planted_facts.json (python/make_planted.py): the 60 benchmark threads with a
fact planted right after the system block and the last turn replaced by a question about it.
Prompts built exactly like the app (system prompt, chat turns, thinking off).

Per thread and config:
  1. Greedy reply (temp 0, up to 40 tokens, stops at EOS), prefill in chunks of 512 like the app.
     recall_greedy = an accepted answer string appears in the reply (case-insensitive).
  2. App-style replies (bench_mac.generate: 3 sampled, temp 0.7 / top-p 0.8 / top-k 20, seed
     1000 + thread index, cut at EOS). recall_sampled = fraction of the 3 containing the answer.
  3. answer_logprob: log P(reply starts with the answer string), teacher-forced through the
     config's cache (eval_quality.ref_logprobs). Continuous version of recall.
  4. fact_kept: fraction of the planted fact's tokens still in the cache after prefill
     (kept = position < sinks or position >= prompt_len - window).
Control: Baseline on `thread_no_fact` (same thread and question, no planted fact): shows the
answers cannot be guessed.

Configs (one model, differ only in the cache): Baseline, Window+sys-512, Window+sys-1024
(sinks = system block, 74 tokens), Window-1024 (4 sinks).

Writes results/sliding/recall_mac/<timestamp>/{per_thread.csv, summary.csv, replies.md, NOTES.md}.
Usage (repo root): python/.venv/bin/python python/sliding/eval_recall.py [--threads-per-bucket N]
Other weights (e.g. GQA-4 distilled, Baseline + control only, results under kv_heads):
    python/.venv/bin/python python/sliding/eval_recall.py --model models/kv_heads/export/Qwen3-1.7B-4bit-GQA4-distilled \
        --label "GQA-4 (distilled)" --configs Baseline Control --out-base results/kv_heads/recall_mac
"""

import argparse
import csv
import json
import platform
import sys
from datetime import datetime
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # python/
sys.path.insert(0, str(HERE))

import mlx.core as mx
import mlx_lm
from mlx_lm.models.cache import make_prompt_cache

import load_own
from bench import eos_ids_for, use  # importing bench also patches bench_mac.copy_cache
from bench_mac import generate
from check_equivalence import chat_turns, git_info, prompt_ids
from eval_quality import ref_logprobs

ROOT = HERE.parent.parent
WORKLOAD = ROOT / "workloads" / "planted_facts.json"
OUT_BASE = ROOT / "results" / "sliding" / "recall_mac"
PREFILL_STEP = 512
GREEDY_TOKENS = 40


def greedy_reply(model, tok, prompt, eos_ids):
    cache = make_prompt_cache(model)
    p = mx.array(prompt)
    L, off = len(prompt), 0
    while L - off > PREFILL_STEP:
        model(p[None, off:off + PREFILL_STEP], cache=cache)
        mx.eval([s for c in cache for s in c.state])
        off += PREFILL_STEP
    y = model(p[None, off:], cache=cache)[:, -1].argmax(-1)
    out = []
    for _ in range(GREEDY_TOKENS):
        t = y.item()
        if t in eos_ids:
            break
        out.append(t)
        y = model(y[:, None], cache=cache)[:, -1].argmax(-1)
    return tok.decode(out)


def has_answer(text, variants):
    t = text.lower()
    return any(v.lower() in t for v in variants)


def fact_span(t, tok, prompt, S):
    """Token span [lo, hi) of the planted exchange (fact + reply), as in make_planted.py:
    system block .. end of the first two turns. The workload stores it for the stock tokenizer; a
    model with its own tokenizer (Pruned SFT, trimmed vocab) gets it recomputed with that one."""
    if len(prompt) == t["prompt_tokens"] and S == t["system_tokens"]:
        return t["system_tokens"], t["fact_token_end"]
    # End of the 2nd turn = 3rd <|im_end|> (system, fact turn, reply turn) + its newline. (Rendering
    # only the first two turns is not a prefix: the template adds an empty <think> block to a final
    # assistant turn.)
    assert len(chat_turns(t["thread"])) > 2, t["id"]
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    ends = [i for i, x in enumerate(prompt) if x == im_end]
    return S, ends[2] + 2


def fact_kept(lo, hi, prompt_len, budget, sinks):
    if budget is None or prompt_len <= budget:
        return 1.0
    window = budget - sinks
    kept = sum(1 for q in range(lo, hi) if q < sinks or q >= prompt_len - window)
    return kept / (hi - lo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads-per-bucket", type=int)
    ap.add_argument("--model", help="weights path/repo (default: the workload's model)")
    ap.add_argument("--label", help="name for Baseline/Control rows with --model (e.g. 'GQA-4 (distilled)')")
    ap.add_argument("--configs", nargs="*", help="subset by name prefix, e.g. Baseline Control")
    ap.add_argument("--out-base", type=Path, default=OUT_BASE)
    args = ap.parse_args()

    stamp = datetime.now().strftime("%Y-%m-%dT%H%M%S")
    out_dir = args.out_base.resolve() / stamp
    out_dir.mkdir(parents=True, exist_ok=False)

    work = json.loads(WORKLOAD.read_text())
    model_src = str(Path(args.model).resolve()) if args.model and Path(args.model).exists() else (args.model or work["model"])
    model, tok, config = load_own.load(model_src, return_config=True)
    assert type(model).__module__ == "qwen3_own", type(model).__module__
    eos_ids = eos_ids_for(tok, config)
    sys_block = tok.apply_chat_template([{"role": "system", "content": work["system_prompt"]}], tokenize=True)
    S = len(sys_block)
    # (name, budget, sinks, thread field)
    configs = [("Baseline", None, 0, "thread"),
               ("Window+sys-512", 512, S, "thread"),
               ("Window+sys-1024", 1024, S, "thread"),
               ("Window-1024", 1024, 4, "thread"),
               ("Control (Baseline, no fact)", None, 0, "thread_no_fact")]
    if args.configs:
        configs = [c for c in configs if any(c[0].startswith(p) for p in args.configs)]
    if args.label:
        configs = [(args.label if n == "Baseline" else n.replace("Baseline", args.label), *rest)
                   for n, *rest in configs]
    names = [c[0] for c in configs]

    threads = []
    for b in work["buckets"]:
        threads += [t for t in work["threads"] if t["bucket"] == b][: args.threads_per_bucket]

    rows, md = [], [f"# Planted-fact recall replies ({stamp})", ""]
    for i, t in enumerate(threads):
        md += [f"## {t['id']} ({t['prompt_tokens']} tokens), answer: {t['answer']}", "",
               f"Fact: {t['fact']}  ", f"Question: {t['question']}", ""]
        for name, budget, sinks, field in configs:
            use(model, budget, sinks)
            prompt = prompt_ids(tok, work["system_prompt"], t[field])
            assert prompt[:S] == sys_block, t["id"]
            if field == "thread":
                lo, hi = fact_span(t, tok, prompt, S)
            g = greedy_reply(model, tok, prompt, eos_ids)
            _, replies = generate(model, tok, prompt, eos_ids, 1000 + i)
            replies += [""] * (3 - len(replies))
            ans = tok.encode(t["answer"], add_special_tokens=False)
            lp = ref_logprobs(model, prompt, ans)
            alp = mx.take_along_axis(lp, mx.array(ans)[:, None], axis=-1).sum().item()
            rows.append({
                "config": name, "budget": budget or "", "sinks": sinks, "bucket": t["bucket"],
                "thread_id": t["id"], "fact_index": t["fact_index"], "answer": t["answer"],
                "prompt_tokens": len(prompt),
                "fact_kept": fact_kept(lo, hi, len(prompt), budget, sinks) if field == "thread" else 0.0,
                "recall_greedy": has_answer(g, t["answer_variants"]),
                "recall_sampled": sum(has_answer(r, t["answer_variants"]) for r in replies) / 3,
                "answer_logprob": alp,
                "greedy": g, "reply1": replies[0], "reply2": replies[1], "reply3": replies[2],
            })
            r = rows[-1]
            md += [f"**{name}** (fact kept {r['fact_kept']:.0%}): greedy: {g}  ",
                   *[f"{k + 1}. {x}  " for k, x in enumerate(replies)], ""]
        use(model, None)
        print(f"{t['id']}: " + ", ".join(
            f"{r['config'].split(' ')[0]} {'Y' if r['recall_greedy'] else '-'}{r['recall_sampled']:.2f}"
            for r in rows[-len(configs):]), flush=True)

    with open(out_dir / "per_thread.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    summary = []
    for name in names:
        for b in work["buckets"] + ["all"]:
            rs = [r for r in rows if r["config"] == name and (b == "all" or r["bucket"] == b)]
            if rs:
                summary.append({
                    "config": name, "bucket": b, "threads": len(rs),
                    "fact_kept_mean": sum(r["fact_kept"] for r in rs) / len(rs),
                    "recall_greedy": sum(r["recall_greedy"] for r in rs) / len(rs),
                    "recall_sampled": sum(r["recall_sampled"] for r in rs) / len(rs),
                    "answer_logprob_median": median(r["answer_logprob"] for r in rs),
                })
    with open(out_dir / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    (out_dir / "replies.md").write_text("\n".join(md))

    def grid(key, fmt):
        L = ["| bucket | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
        for b in work["buckets"] + ["all"]:
            cells = [next((fmt.format(s[key]) for s in summary if s["config"] == n and s["bucket"] == b), "")
                     for n in names]
            L.append(f"| {b} | " + " | ".join(cells) + " |")
        return L

    commit, dirty = git_info()
    cmd = ("python/.venv/bin/python python/sliding/eval_recall.py"
           f"{' --threads-per-bucket ' + str(args.threads_per_bucket) if args.threads_per_bucket else ''}"
           f"{' --model ' + args.model if args.model else ''}"
           f"{' --label ' + repr(args.label) if args.label else ''}"
           f"{' --configs ' + ' '.join(args.configs) if args.configs else ''}"
           f"{' --out-base ' + str(args.out_base) if args.out_base != OUT_BASE else ''}")
    notes = [
        f"# Planted-fact recall: sliding window + sinks vs Baseline, Mac ({stamp})", "",
        f"- Command: `{cmd}`",
        f"- Model: `{args.model or work['model']}` (4-bit, {config['num_key_value_heads']} KV heads), owned qwen3_own.py, mlx {mx.__version__}, "
        f"mlx-lm {mlx_lm.__version__}, {platform.platform()}",
        f"- Configs run: {', '.join(names)}",
        f"- Git: `{commit}`{' (uncommitted changes)' if dirty else ''}",
        f"- Workload: `{WORKLOAD.relative_to(ROOT)}`, {len(threads)} threads, buckets {work['buckets']}; "
        f"fact at tokens {threads[0]['system_tokens']}..~{max(t['fact_token_end'] for t in threads)}, "
        "question at the end",
        f"- Configs: Baseline; Window+sys-512/1024 ({S} sinks = system block); Window-1024 (4 sinks); "
        "Control = Baseline on the same thread without the planted fact",
        "- recall greedy: answer in the greedy reply (40 tokens max). recall sampled: share of the 3 app-style "
        "replies containing it. answer logprob: log P(reply starts with the answer), median. fact kept: share "
        "of the fact's tokens in the cache after prefill.", "",
        "## Recall, greedy reply", "", *grid("recall_greedy", "{:.0%}"), "",
        "## Recall, 3 sampled replies (app procedure)", "", *grid("recall_sampled", "{:.0%}"), "",
        "## Answer log-prob (median)", "", *grid("answer_logprob_median", "{:.2f}"), "",
        "## Fact tokens kept after prefill (mean)", "", *grid("fact_kept_mean", "{:.0%}"), "",
        "Replies: `replies.md`; per thread: `per_thread.csv`.", "", "## Observations", "", "_(fill in)_", "",
    ]
    (out_dir / "NOTES.md").write_text("\n".join(notes))
    print(f"-> {out_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
