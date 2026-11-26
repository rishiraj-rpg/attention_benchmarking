"""Mac baseline benchmark (GQA, full KV cache) with the owned Qwen3 (qwen3_own.py) or, with --stock, the library
mlx-lm Qwen3, mirroring the app's benchmark.

Same procedure and CSV columns as the iPhone run (LLMEvaluator.benchmark /
ReplyGenerator.generate), so python/summarize.py works unchanged:
  - prompt: system prompt + Them/Me chat turns, enable_thinking=False
  - prefill once, in chunks of 512 tokens; TTFT = start -> first token sampled
  - 3 replies decoded sequentially (batch 1), each from a copy of the prefilled cache
  - 60 tokens per reply, EOS ignored (fixed length); temp 0.7, top-p 0.8, top-k 20
  - seed per thread = 1000 + index in the JSON; 1 warmup run (thread 0, seed 0)
  - one run per thread (10 threads per bucket -> medians over 10 runs per bucket)
  - wait for nominal thermal state before each thread, 30 s pause between buckets
Mac thermal state comes from `pmset -g therm` ("nominal" when no warning is recorded).
Replies will not match the iPhone token-for-token (different RNG); timings are what matter.

Writes results/phaseA/baseline_mac_owned/<timestamp>/ (or baseline_mac_stock/ with --stock)
bench_<model>_baseline_<timestamp>.csv
(refuses to overwrite), then a NOTES.md. Run summarize.py on the CSV afterwards.

Usage:
  python/.venv/bin/python python/bench_mac.py            # owned
  python/.venv/bin/python python/bench_mac.py --stock    # library
  python/.venv/bin/python python/bench_mac.py --buckets 4096 --threads-per-bucket 1 --out-base /tmp/x
"""

import argparse
import csv
import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import mlx.core as mx
import mlx_lm
from mlx_lm.models.cache import KVCache, make_prompt_cache
from mlx_lm.sample_utils import make_sampler

import load_own
from check_equivalence import prompt_ids

ROOT = Path(__file__).resolve().parent.parent
WORKLOAD = ROOT / "workloads" / "dailydialog_buckets.json"
OUT_BASE = ROOT / "results" / "phaseA" / "baseline_mac_owned"
OUT_BASE_STOCK = ROOT / "results" / "phaseA" / "baseline_mac_stock"

NUM_REPLIES, MAX_TOKENS, PREFILL_STEP = 3, 60, 512
TEMP, TOP_P, TOP_K = 0.7, 0.8, 20

HEADER = [
    "model", "method", "decode_mode", "bucket", "thread_id", "seed", "prompt_tokens_json",
    "prompt_tokens_app", "tokens_match", "ttft_ms", "prefill_tok_s", "itl_p50_ms", "itl_p95_ms",
    "decode_tok_s", "total_ms", "gen_tokens", "kv_bytes", "peak_bytes", "thermal_start",
    "thermal_end", "cool_wait_s", "think_leaked", "timestamp", "reply1", "reply2", "reply3",
]


def thermal_state():
    out = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True).stdout
    if "No thermal warning level has been recorded" in out and \
            "No performance warning level has been recorded" in out:
        return "nominal"
    return "warning"


def wait_until_nominal(max_wait=600):
    start = time.monotonic()
    while thermal_state() != "nominal" and time.monotonic() - start < max_wait:
        print("  cooling (pmset reports a warning)...")
        time.sleep(10)
    return time.monotonic() - start


def percentile(sorted_vals, p):
    """Same index rule as the app: round((n - 1) * p)."""
    if not sorted_vals:
        return 0.0
    return sorted_vals[int(round((len(sorted_vals) - 1) * p))]


def copy_cache(cache):
    out = []
    for c in cache:
        n = KVCache()
        n.state = c.state  # sliced to offset; the next update allocates a new buffer
        out.append(n)
    return out


def generate(model, tokenizer, ids, eos_ids, seed):
    """One app-style reply-suggestion run. Returns (stats dict, replies)."""
    sampler = make_sampler(temp=TEMP, top_p=TOP_P, top_k=TOP_K)
    mx.random.seed(seed)
    prompt = mx.array(ids)
    L = len(ids)

    mx.clear_cache()
    mx.reset_peak_memory()
    start = time.perf_counter()

    cache = make_prompt_cache(model)
    offset = 0
    while L - offset > PREFILL_STEP:
        model(prompt[None, offset:offset + PREFILL_STEP], cache=cache)
        mx.eval([s for c in cache for s in c.state])
        offset += PREFILL_STEP
    logits = model(prompt[None, offset:], cache=cache)
    last = logits[:, -1, :]
    mx.eval([last] + [s for c in cache for s in c.state])

    def sample(lg):
        return sampler(lg - mx.logsumexp(lg, axis=-1, keepdims=True))

    tokens = [[] for _ in range(NUM_REPLIES)]
    ended = [False] * NUM_REPLIES
    itl, generated, decode_tokens = [], 0, 0
    first_token_time = None

    for row in range(NUM_REPLIES):
        c = copy_cache(cache)
        y = sample(last)
        mx.eval(y)
        if first_token_time is None:
            first_token_time = time.perf_counter()

        def accept(y):
            tid = y.item()
            if tid in eos_ids:
                ended[row] = True  # EOS ignored: keep decoding, stop adding to the reply
            elif not ended[row]:
                tokens[row].append(tid)
            return 1

        generated += accept(y)
        for _ in range(1, MAX_TOKENS):
            t0 = time.perf_counter()
            lg = model(y[:, None], cache=c)
            y = sample(lg[:, -1, :])
            mx.eval(y)
            itl.append((time.perf_counter() - t0) * 1000)
            n = accept(y)
            generated += n
            decode_tokens += n

    end = time.perf_counter()
    first = first_token_time or end
    replies, leaked = [], False
    for t in tokens:
        text = tokenizer.decode(t)
        leaked |= "<think>" in text or "</think>" in text
        replies.append(text.strip())

    itl.sort()
    decode_time = end - first
    stats = {
        "prompt_tokens_app": L,
        "ttft_ms": (first - start) * 1000,
        "prefill_tok_s": L / (first - start) if first > start else 0,
        "itl_p50_ms": percentile(itl, 0.5),
        "itl_p95_ms": percentile(itl, 0.95),
        "decode_tok_s": decode_tokens / decode_time if decode_time > 0 else 0,
        "total_ms": (end - start) * 1000,
        "gen_tokens": generated,
        "kv_bytes": sum(s.nbytes for c in cache for s in c.state),
        "peak_bytes": mx.get_peak_memory(),
        "think_leaked": leaked,
    }
    return stats, replies


def git_info():
    def run(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return run("rev-parse", "--short", "HEAD"), bool(run("status", "--porcelain"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--buckets", type=int, nargs="*", help="only these buckets (default: all)")
    ap.add_argument("--threads-per-bucket", type=int, help="limit threads per bucket (smoke/timing)")
    ap.add_argument("--bucket-pause", type=float, default=30.0, help="seconds between buckets")
    ap.add_argument("--stock", action="store_true",
                    help="use stock mlx_lm.load (library Qwen3) instead of the owned qwen3_own.py")
    ap.add_argument("--out-base", type=Path,
                    help="parent dir for the run folder (default: baseline_mac_owned or baseline_mac_stock)")
    args = ap.parse_args()

    work = json.loads(WORKLOAD.read_text())
    model_name = work["model"].split("/")[-1]
    stamp = datetime.now().strftime("%Y-%m-%dT%H%M%S")
    out_base = args.out_base or (OUT_BASE_STOCK if args.stock else OUT_BASE)
    out_dir = out_base / stamp
    out_dir.mkdir(parents=True, exist_ok=False)  # never overwrite a previous run
    csv_path = out_dir / f"bench_{model_name}_baseline_{stamp}.csv"

    if args.stock:
        model, tokenizer, config = mlx_lm.load(work["model"], return_config=True)
        expected_module = "mlx_lm.models.qwen3"
    else:
        model, tokenizer, config = load_own.load(work["model"], return_config=True)
        expected_module = "qwen3_own"
    assert type(model).__module__ == expected_module, type(model).__module__
    model_label = f"{type(model).__module__}.{type(model).__name__}"
    eos = config.get("eos_token_id")
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    eos_ids.add(tokenizer.convert_tokens_to_ids("<|im_end|>"))
    if tokenizer.eos_token_id is not None:
        eos_ids.add(tokenizer.eos_token_id)

    seeds = {t["id"]: 1000 + i for i, t in enumerate(work["threads"])}
    buckets = args.buckets or work["buckets"]

    def ids_for(t):
        return prompt_ids(tokenizer, work["system_prompt"], t["thread"])

    print("warmup")
    generate(model, tokenizer, ids_for(work["threads"][0]), eos_ids, 0)

    t_start = time.monotonic()
    n_rows = 0
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        for bi, b in enumerate(buckets):
            items = [t for t in work["threads"] if t["bucket"] == b][: args.threads_per_bucket]
            for ti, t in enumerate(items):
                cool = wait_until_nominal()
                th_start = thermal_state()
                ids = ids_for(t)
                s, replies = generate(model, tokenizer, ids, eos_ids, seeds[t["id"]])
                replies += [""] * (3 - len(replies))
                w.writerow([
                    model_name, "Baseline", "sequential", b, t["id"], seeds[t["id"]],
                    t["prompt_tokens"], s["prompt_tokens_app"],
                    str(t["prompt_tokens"] == s["prompt_tokens_app"]).lower(),
                    f"{s['ttft_ms']:.1f}", f"{s['prefill_tok_s']:.1f}",
                    f"{s['itl_p50_ms']:.2f}", f"{s['itl_p95_ms']:.2f}",
                    f"{s['decode_tok_s']:.2f}", f"{s['total_ms']:.1f}", s["gen_tokens"],
                    s["kv_bytes"], s["peak_bytes"], th_start, thermal_state(), f"{cool:.0f}",
                    str(s["think_leaked"]).lower(),
                    datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    *replies[:3],
                ])
                f.flush()
                n_rows += 1
                print(f"bucket {b} thread {ti + 1}/{len(items)} {t['id']}: "
                      f"TTFT {s['ttft_ms']:.0f} ms, ITL p50 {s['itl_p50_ms']:.1f} ms, "
                      f"total {s['total_ms'] / 1000:.1f} s")
            if bi < len(buckets) - 1 and args.bucket_pause > 0:
                time.sleep(args.bucket_pause)
    elapsed = time.monotonic() - t_start

    commit, dirty = git_info()
    notes = [
        f"# Mac baseline (GQA, full KV cache), {'stock mlx-lm Qwen3' if args.stock else 'owned qwen3_own.py'} ({stamp})",
        "",
        f"- Command: `python/.venv/bin/python python/bench_mac.py"
        f"{' --stock' if args.stock else ''}"
        f"{' --buckets ' + ' '.join(map(str, args.buckets)) if args.buckets else ''}"
        f"{' --threads-per-bucket ' + str(args.threads_per_bucket) if args.threads_per_bucket else ''}`",
        f"- Model: `{work['model']}` (4-bit, group 64), model class `{model_label}`, "
        f"mlx {mx.__version__}, mlx-lm {mlx_lm.__version__}",
        f"- Machine: {platform.platform()}, Apple M1, 8 GB",
        f"- Git: `{commit}`{' (uncommitted changes)' if dirty else ''}",
        f"- Workload: `{WORKLOAD.relative_to(ROOT)}`, buckets {buckets}, "
        f"{n_rows} runs (one per thread), 1 warmup",
        f"- Procedure mirrors the app: thinking off, prefill chunks of {PREFILL_STEP}, "
        f"{NUM_REPLIES} sequential replies x {MAX_TOKENS} tokens (EOS ignored), "
        f"temp {TEMP} / top-p {TOP_P} / top-k {TOP_K}, seed 1000 + thread index, "
        f"{args.bucket_pause:.0f} s pause between buckets",
        "- Thermal: `pmset -g therm` (nominal = no thermal/performance warning recorded)",
        f"- Wall time: {elapsed / 60:.1f} min",
        f"- CSV: `{csv_path.name}`; summarize with "
        f"`python/.venv/bin/python python/summarize.py "
        f"{csv_path.relative_to(ROOT) if csv_path.is_relative_to(ROOT) else csv_path}`",
        "",
        "## Observations",
        "",
        "_(fill in after summarize.py)_",
        "",
    ]
    (out_dir / "NOTES.md").write_text("\n".join(notes))
    print(f"\n{n_rows} runs in {elapsed / 60:.1f} min -> {csv_path}")


if __name__ == "__main__":
    main()
