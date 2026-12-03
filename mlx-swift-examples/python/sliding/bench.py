"""Step 2: Mac speed/memory benchmark, Baseline vs sliding window + sinks (budgets 256/512/1024).

Per-run procedure is python/bench_mac.py's own `generate` (imported, not copied): workload
dailydialog_buckets.json, prompt like the app (thinking off), prefill chunks of 512, 3 sequential
replies x 60 tokens from copies of one prefilled cache (EOS ignored), temp 0.7 / top-p 0.8 /
top-k 20, seed 1000 + thread index, nominal thermal state before each run, 30 s between buckets.
Same CSV columns, so python/summarize.py reads the output.

How the method is plugged in without editing bench_mac.py:
  - `generate` builds its cache with mlx-lm's make_prompt_cache(model), which calls
    model.make_cache() when the model has one: set per config (absent for Baseline -> KVCache).
  - bench_mac.copy_cache always builds a KVCache (that would drop the window and reset RoPE
    offsets), so it is replaced here by one that copies SinkWindowCache with .copy() and falls
    back to the original for KVCache.

Design: one model, configs differ only in the cache. Every thread runs all configs back to
back; the order rotates per thread (Baseline, W256, W512, W1024 -> W256, W512, W1024, Baseline
-> ...), so each config is equally often first/last (cancels thermal/order drift). 1 warmup
per config. Method labels in the CSV: "Baseline", "Window-<budget>".

Writes results/sliding/bench_mac/<config>/<timestamp>/{bench_*.csv, NOTES.md}; refuses to overwrite.
Usage (repo root): python/.venv/bin/python python/sliding/bench.py [--budgets 256 512 1024]
    [--buckets ...] [--threads-per-bucket N] [--out-base DIR]
"""

import argparse
import csv
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # python/
sys.path.insert(0, str(HERE))

import mlx.core as mx
import mlx_lm

import bench_mac
import load_own
from bench_mac import HEADER, generate, thermal_state, wait_until_nominal
from check_equivalence import git_info, prompt_ids
from sink_cache import SinkWindowCache, make_cache

ROOT = HERE.parent.parent
WORKLOAD = ROOT / "workloads" / "dailydialog_buckets.json"
OUT_BASE = ROOT / "results" / "sliding" / "bench_mac"
SINKS = 4

_orig_copy_cache = bench_mac.copy_cache


def copy_cache(cache):
    if isinstance(cache[0], SinkWindowCache):
        return [c.copy() for c in cache]
    return _orig_copy_cache(cache)


bench_mac.copy_cache = copy_cache  # generate() looks it up in bench_mac's globals


def use(model, budget, sinks=SINKS):
    """Select the config: budget None = Baseline (mlx-lm KVCache), else sliding window + `sinks`
    sink tokens (budget includes the sinks)."""
    # Plain instance attribute (not an nn.Module child/parameter); make_prompt_cache checks hasattr.
    if budget is None:
        model.__dict__.pop("make_cache", None)
    else:
        model.__dict__["make_cache"] = lambda: make_cache(model, budget, sinks)


def eos_ids_for(tokenizer, config):
    eos = config.get("eos_token_id")
    ids = set(eos if isinstance(eos, list) else [eos])
    ids.add(tokenizer.convert_tokens_to_ids("<|im_end|>"))
    if tokenizer.eos_token_id is not None:
        ids.add(tokenizer.eos_token_id)
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budgets", type=int, nargs="*", default=[256, 512, 1024])
    ap.add_argument("--buckets", type=int, nargs="*")
    ap.add_argument("--threads-per-bucket", type=int)
    ap.add_argument("--bucket-pause", type=float, default=30.0)
    ap.add_argument("--out-base", type=Path, default=OUT_BASE)
    args = ap.parse_args()

    work = json.loads(WORKLOAD.read_text())
    model_name = work["model"].split("/")[-1]
    model, tok, config = load_own.load(work["model"], return_config=True)
    assert type(model).__module__ == "qwen3_own", type(model).__module__
    eos_ids = eos_ids_for(tok, config)

    configs = [("Baseline", None)] + [(f"Window-{b}", b) for b in args.budgets]
    seeds = {t["id"]: 1000 + i for i, t in enumerate(work["threads"])}
    buckets = args.buckets or work["buckets"]
    commit, dirty = git_info()
    stamp = datetime.now().strftime("%Y-%m-%dT%H%M%S")
    files, writers, out_dirs = {}, {}, {}
    for name, _ in configs:
        out_dirs[name] = args.out_base / name / stamp
        out_dirs[name].mkdir(parents=True, exist_ok=False)  # never overwrite a previous run
        files[name] = open(out_dirs[name] / f"bench_{model_name}_{name.lower()}_{stamp}.csv", "w", newline="")
        writers[name] = csv.writer(files[name])
        writers[name].writerow(HEADER)

    warm_ids = prompt_ids(tok, work["system_prompt"], work["threads"][0]["thread"])
    for name, budget in configs:
        print(f"warmup {name}")
        use(model, budget)
        generate(model, tok, warm_ids, eos_ids, 0)

    t_start, k = time.monotonic(), 0
    for bi, b in enumerate(buckets):
        items = [t for t in work["threads"] if t["bucket"] == b][: args.threads_per_bucket]
        for t in items:
            ids = prompt_ids(tok, work["system_prompt"], t["thread"])
            r = k % len(configs)
            order = configs[r:] + configs[:r]
            k += 1
            for name, budget in order:
                use(model, budget)
                cool = wait_until_nominal()
                th_start = thermal_state()
                s, replies = generate(model, tok, ids, eos_ids, seeds[t["id"]])
                replies += [""] * (3 - len(replies))
                writers[name].writerow([
                    model_name, name, "sequential", b, t["id"], seeds[t["id"]],
                    t["prompt_tokens"], s["prompt_tokens_app"],
                    str(t["prompt_tokens"] == s["prompt_tokens_app"]).lower(),
                    f"{s['ttft_ms']:.1f}", f"{s['prefill_tok_s']:.1f}",
                    f"{s['itl_p50_ms']:.2f}", f"{s['itl_p95_ms']:.2f}",
                    f"{s['decode_tok_s']:.2f}", f"{s['total_ms']:.1f}", s["gen_tokens"],
                    s["kv_bytes"], s["peak_bytes"], th_start, thermal_state(), f"{cool:.0f}",
                    str(s["think_leaked"]).lower(),
                    datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), *replies[:3],
                ])
                files[name].flush()
                print(f"  b{b} {t['id']} {name:<12} TTFT {s['ttft_ms']:7.0f} ms  "
                      f"ITL p50 {s['itl_p50_ms']:5.1f} ms  KV {s['kv_bytes'] / 2**20:6.1f} MB  "
                      f"peak {s['peak_bytes'] / 2**20:6.0f} MB")
        print(f"bucket {b}: done ({k} threads x {len(configs)} configs)")
        if bi < len(buckets) - 1 and args.bucket_pause > 0:
            time.sleep(args.bucket_pause)
    elapsed = time.monotonic() - t_start

    cmd = ("python/.venv/bin/python python/sliding/bench.py"
           f"{' --budgets ' + ' '.join(map(str, args.budgets)) if args.budgets != [256, 512, 1024] else ''}"
           f"{' --buckets ' + ' '.join(map(str, args.buckets)) if args.buckets else ''}"
           f"{' --threads-per-bucket ' + str(args.threads_per_bucket) if args.threads_per_bucket else ''}")
    for name, budget in configs:
        files[name].close()
        p = Path(files[name].name)
        rel = p.relative_to(ROOT) if p.is_relative_to(ROOT) else p
        (out_dirs[name] / "NOTES.md").write_text("\n".join([
            f"# Sliding window + sinks: Mac benchmark (interleaved), {name} ({stamp})", "",
            f"- Command: `{cmd}` (configs {', '.join(n for n, _ in configs)} interleaved per thread, "
            "rotating order)",
            f"- Config: {'Baseline: owned qwen3_own.py, mlx-lm KVCache (full)' if budget is None else f'sliding window + {SINKS} sinks, budget {budget} keys/layer/KV head (window {budget - SINKS}), SinkWindowCache'}",
            f"- Model: `{work['model']}` (4-bit), mlx {mx.__version__}, mlx-lm {mlx_lm.__version__}",
            f"- Machine: {platform.platform()}, Apple M1, 8 GB",
            f"- Git: `{commit}`{' (uncommitted changes)' if dirty else ''}",
            f"- Workload: `{WORKLOAD.relative_to(ROOT)}`, buckets {buckets}, {k} threads, 1 warmup per config",
            "- Per-run procedure: `bench_mac.generate` unchanged (prefill chunks 512, 3 sequential replies x 60 "
            f"tokens, EOS ignored, temp 0.7 / top-p 0.8 / top-k 20, seed 1000 + thread index, {args.bucket_pause:.0f} s "
            "between buckets, nominal thermal before each run); cache from model.make_cache, copies via SinkWindowCache.copy",
            f"- Wall time (all configs): {elapsed / 60:.1f} min",
            f"- Summarize: `python/.venv/bin/python python/summarize.py {rel}`", "",
            "## Observations", "", "_(fill in)_", "",
        ]))
        print(f"-> {rel}")


if __name__ == "__main__":
    main()
