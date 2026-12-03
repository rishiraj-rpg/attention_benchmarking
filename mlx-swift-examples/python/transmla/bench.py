"""Step 6: Mac speed/memory benchmark, GQA-8 vs MLA (TransMLA, step-5a weights).

Same per-run procedure, CSV columns and interleaved A/B design as python/kv_heads/bench.py
(which follows python/bench_mac.py): workload dailydialog_buckets.json, prefill chunks of 512,
3 sequential replies x 60 tokens from copies of the prefilled cache (EOS ignored), temp 0.7 /
top-p 0.8 / top-k 20, seed 1000 + thread index, 1 warmup per config, nominal thermal state
before each run, 30 s between buckets. Every thread runs with both configs back to back,
alternating which goes first. Both configs' weights are materialised before any timing.

MLA config: absorbed MLAAttention, new matrices 8-bit (group 64; 4-bit breaks quality, LOG
step 4), score matmuls in the model dtype, bfloat16 (`fast`; same quality as float32 scores, absorb/2026-12-02T213929). The cache
is the stock mlx-lm KVCache holding latent c (512) as "keys" and RoPE'd k_rope (64) as
"values", one head each: 576 values per token per layer vs 2048 for GQA-8.

Writes results/transmla/bench_mac/<config>/<timestamp>/{bench_*.csv, NOTES.md}; never overwrites.
Usage: python/.venv/bin/python python/transmla/bench.py [--buckets ...] [--threads-per-bucket N]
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
sys.path.insert(0, str(HERE.parent / "kv_heads"))
sys.path.insert(0, str(HERE.parent))

import mlx.core as mx  # noqa: E402
import mlx_lm  # noqa: E402

import load_own  # noqa: E402
from bench_mac import HEADER, generate, thermal_state, wait_until_nominal  # noqa: E402
from check_equivalence import git_info, prompt_ids  # noqa: E402
from validate import eos_ids_for  # noqa: E402  (kv_heads)
import mla  # noqa: E402

ROOT = HERE.parents[1]
WORKLOAD = ROOT / "workloads" / "dailydialog_buckets.json"
OUT_BASE = ROOT / "results" / "transmla" / "bench_mac"
BITS = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, help="mla_weights.safetensors (default: latest step-5a recovery run)")
    ap.add_argument("--buckets", type=int, nargs="*")
    ap.add_argument("--threads-per-bucket", type=int)
    ap.add_argument("--bucket-pause", type=float, default=30.0)
    ap.add_argument("--attn-dtype", choices=["model", "float16"], default="model",
                    help="dtype of the MLA part (model = bfloat16 here; float16 is faster on the M1, same quality)")
    args = ap.parse_args()
    weights = (args.weights or sorted((ROOT / "models" / "transmla" / "recovery").iterdir())[-1] / "mla_weights.safetensors").resolve()

    work = json.loads(WORKLOAD.read_text())
    model_name = work["model"].split("/")[-1]
    model, tok, config = load_own.load(return_config=True)
    eos_ids = eos_ids_for(tok, config)
    stock = [l.self_attn for l in model.layers]
    mats, meta = mla.load_mla_weights(weights)
    adt = mx.float16 if args.attn_dtype == "float16" else None
    mla_attns = [mla.MLAAttention(a, m, BITS, fast=True, dtype=adt) for a, m in zip(stock, mats)]
    del mats
    new_mb = sum(a.new_nbytes for a in mla_attns) / 2**20
    mla_name = "MLA-r512" + ("-fp16" if args.attn_dtype == "float16" else "")
    sets = {"GQA-8": stock, mla_name: mla_attns}
    names = list(sets)

    def use(name):
        for l, a in zip(model.layers, sets[name]):
            l.self_attn = a

    seeds = {t["id"]: 1000 + i for i, t in enumerate(work["threads"])}
    buckets = args.buckets or work["buckets"]
    commit, dirty = git_info()
    stamp = datetime.now().strftime("%Y-%m-%dT%H%M%S")
    files, writers, out_dirs = {}, {}, {}
    for name in names:
        out_dirs[name] = OUT_BASE / name / stamp
        out_dirs[name].mkdir(parents=True, exist_ok=False)
        files[name] = open(out_dirs[name] / f"bench_{model_name}_{name}_{stamp}.csv", "w", newline="")
        writers[name] = csv.writer(files[name])
        writers[name].writerow(HEADER)

    for name in names:
        print(f"warmup {name}", flush=True)
        use(name)
        generate(model, tok, prompt_ids(tok, work["system_prompt"], work["threads"][0]["thread"]), eos_ids, 0)

    t_start, k = time.monotonic(), 0
    for bi, b in enumerate(buckets):
        items = [t for t in work["threads"] if t["bucket"] == b][: args.threads_per_bucket]
        for t in items:
            ids = prompt_ids(tok, work["system_prompt"], t["thread"])
            order = names if k % 2 == 0 else names[::-1]
            k += 1
            for name in order:
                use(name)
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
        print(f"  bucket {b}: done ({k} threads x 2 configs, {(time.monotonic() - t_start) / 60:.0f} min)", flush=True)
        if bi < len(buckets) - 1 and args.bucket_pause > 0:
            time.sleep(args.bucket_pause)
    elapsed = time.monotonic() - t_start
    use("GQA-8")
    for name in names:
        files[name].close()
        rel = Path(files[name].name).relative_to(ROOT)
        (out_dirs[name] / "NOTES.md").write_text("\n".join([
            f"# TransMLA step 6: Mac benchmark (interleaved A/B), {name} ({stamp})", "",
            f"- Command: `python/.venv/bin/python python/transmla/bench.py"
            f"{' --buckets ' + ' '.join(map(str, args.buckets)) if args.buckets else ''}"
            f"{' --threads-per-bucket ' + str(args.threads_per_bucket) if args.threads_per_bucket else ''}"
            f"{' --attn-dtype ' + args.attn_dtype if args.attn_dtype != 'model' else ''}` "
            f"(GQA-8 and {mla_name} interleaved per thread, alternating order; weights of both materialised first)",
            f"- Model: `{work['model']}`, {name}"
            + (f" (MLA weights `{weights.relative_to(ROOT)}`, rank {meta['rank']}, new matrices {BITS}-bit "
               f"group 64 = {new_mb:.0f} MB, MLA part in {args.attn_dtype if args.attn_dtype != 'model' else 'bfloat16'}, fast score matmuls)" if name != "GQA-8" else " (stock)")
            + f", mlx {mx.__version__}, mlx-lm {mlx_lm.__version__}",
            f"- Machine: {platform.platform()}, Apple M1, 8 GB",
            f"- Git: `{commit}`{' (uncommitted changes)' if dirty else ''}",
            f"- Workload: `{WORKLOAD.relative_to(ROOT)}`, buckets {buckets}, {k} runs, 1 warmup",
            "- Per-run procedure identical to `python/bench_mac.py` (prefill chunks 512, 3 sequential replies x 60 "
            f"tokens, EOS ignored, temp 0.7 / top-p 0.8 / top-k 20, seed 1000 + thread index, {args.bucket_pause:.0f} s "
            "between buckets, nominal thermal before each run)",
            f"- Peak memory includes the resident weights of both configs (stock ~1 GB incl. the unused-by-MLA v_proj, "
            f"+ {new_mb:.0f} MB MLA matrices), identical for both, so differences = KV cache + activations",
            f"- Wall time (both configs): {elapsed / 60:.1f} min",
            f"- Summarize: `python/.venv/bin/python python/summarize.py {rel}`", "",
        ]))
        print(f"-> {rel}", flush=True)


if __name__ == "__main__":
    main()
