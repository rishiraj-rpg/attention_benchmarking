"""Step 4: Mac speed/memory benchmark, GQA-8 vs reduced-KV configs (see results/kv_heads/LOG.md).

Same per-run procedure and CSV columns as python/bench_mac.py (imports its generate / thermal
helpers): workload dailydialog_buckets.json, prefill chunks of 512, 3 sequential replies x 60 tokens
(EOS ignored), temp 0.7 / top-p 0.8 / top-k 20, seed 1000 + thread index, 1 warmup per config,
wait for nominal thermal state before each run, 30 s between buckets.
The model is loaded once; configs differ only in the attention projections + n_kv_heads.

Interleaved (A/B) design: all weights of both configs are materialised before any timing (so
peak memory includes the same resident weights for both), and every thread is run with both
configs back to back, alternating which goes first (ABBA...). This cancels the thermal / order
drift seen in the first, sequential-sweep version (results/kv_heads/comparison/2026-11-27T015812).

Configs (in this order): GQA-8 (stock), then GQA-<n> distilled (attn_weights.safetensors from
distill_lora.py; default latest). Speed/memory depend only on shapes, not on quality.

Writes results/kv_heads/bench_mac/<config>/<timestamp>/{bench_*.csv, NOTES.md}; refuses to overwrite.
Usage (repo root): python/.venv/bin/python python/kv_heads/bench.py [--n-kv 4] [--buckets ...] [--threads-per-bucket N]
"""

import argparse
import csv
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import mlx.core as mx
import mlx_lm

import convert  # sets sys.path to python/
from bench_mac import HEADER, generate, thermal_state, wait_until_nominal
from check_equivalence import git_info, prompt_ids
from distill_lora import PROJ, Modes
from eval_quality import load_attn
from recover_layerwise import MODEL_BASE, ROOT, WORKLOAD
from validate import eos_ids_for

OUT_BASE = ROOT / "results" / "kv_heads" / "bench_mac"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-kv", type=int, default=4, choices=[4, 2, 1])
    ap.add_argument("--weights", type=Path)
    ap.add_argument("--buckets", type=int, nargs="*")
    ap.add_argument("--threads-per-bucket", type=int)
    ap.add_argument("--bucket-pause", type=float, default=30.0)
    args = ap.parse_args()
    n = args.n_kv
    weights = (args.weights or sorted((MODEL_BASE / f"gqa{n}_distill").glob("*/attn_weights.safetensors"))[-1]).resolve()

    work = json.loads(WORKLOAD.read_text())
    model_name = work["model"].split("/")[-1]
    model, tok, config = convert.load_reduced(8)
    eos_ids = eos_ids_for(tok, config)
    modes = Modes(model)
    modes.add("GQA-8", 8, [{p: getattr(l.self_attn, p) for p in PROJ} for l in model.layers])
    red = f"{convert.LABELS[n]}-distilled"
    modes.add(red, n, load_attn(weights, model))

    names = ["GQA-8", red]
    mx.eval([m[p].parameters() for _, (_, ls) in modes.sets.items() for m in ls for p in PROJ])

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
        print(f"warmup {name}")
        modes.use(name)
        generate(model, tok, prompt_ids(tok, work["system_prompt"], work["threads"][0]["thread"]), eos_ids, 0)

    t_start, k = time.monotonic(), 0
    for bi, b in enumerate(buckets):
        items = [t for t in work["threads"] if t["bucket"] == b][: args.threads_per_bucket]
        for t in items:
            ids = prompt_ids(tok, work["system_prompt"], t["thread"])
            order = names if k % 2 == 0 else names[::-1]
            k += 1
            for name in order:
                modes.use(name)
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
        print(f"  bucket {b}: done ({k} threads x 2 configs)")
        if bi < len(buckets) - 1 and args.bucket_pause > 0:
            time.sleep(args.bucket_pause)
    elapsed = time.monotonic() - t_start
    for name in names:
        files[name].close()
        rel = Path(files[name].name).relative_to(ROOT)
        (out_dirs[name] / "NOTES.md").write_text("\n".join([
            f"# KV-head reduction: Mac benchmark (interleaved A/B), {name} ({stamp})", "",
            f"- Command: `python/.venv/bin/python python/kv_heads/bench.py --n-kv {n}"
            f"{' --buckets ' + ' '.join(map(str, args.buckets)) if args.buckets else ''}"
            f"{' --threads-per-bucket ' + str(args.threads_per_bucket) if args.threads_per_bucket else ''}` "
            f"(GQA-8 and {red} interleaved per thread, alternating order; weights of both materialised first)",
            f"- Model: `{work['model']}`, {name}"
            f"{f' (attention weights `{weights.relative_to(ROOT)}`)' if name != 'GQA-8' else ' (stock)'}, "
            f"mlx {mx.__version__}, mlx-lm {mlx_lm.__version__}",
            f"- Machine: {platform.platform()}, Apple M1, 8 GB",
            f"- Git: `{commit}`{' (uncommitted changes)' if dirty else ''}",
            f"- Workload: `{WORKLOAD.relative_to(ROOT)}`, buckets {buckets}, {k} runs, 1 warmup",
            "- Per-run procedure identical to `python/bench_mac.py` (prefill chunks 512, 3 sequential replies x 60 "
            f"tokens, EOS ignored, temp 0.7 / top-p 0.8 / top-k 20, seed 1000 + thread index, {args.bucket_pause:.0f} s "
            "between buckets, nominal thermal before each run)",
            "- Peak memory includes the resident weights of both configs (~1 GB stock + ~0.1 GB extra attention "
            "weights), identical for both, so differences = KV + activations",
            f"- Wall time (both configs): {elapsed / 60:.1f} min",
            f"- Summarize: `python/.venv/bin/python python/summarize.py {rel}`", "",
        ]))
        print(f"-> {rel}")


if __name__ == "__main__":
    main()
