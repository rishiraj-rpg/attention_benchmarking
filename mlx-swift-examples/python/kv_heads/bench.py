"""Step 4: Mac speed/memory benchmark, GQA-8 vs reduced-KV configs (see results/kv_heads/LOG.md).

Same procedure and CSV columns as python/bench_mac.py (imports its generate / thermal helpers):
workload dailydialog_buckets.json, prefill chunks of 512, 3 sequential replies x 60 tokens
(EOS ignored), temp 0.7 / top-p 0.8 / top-k 20, seed 1000 + thread index, 1 warmup per config,
wait for nominal thermal state before each thread, 30 s between buckets, --config-pause between configs.
The model is loaded once; configs differ only in the attention projections + n_kv_heads.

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
    ap.add_argument("--config-pause", type=float, default=120.0)
    args = ap.parse_args()
    n = args.n_kv
    weights = args.weights or sorted((MODEL_BASE / f"gqa{n}_distill").glob("*/attn_weights.safetensors"))[-1]

    work = json.loads(WORKLOAD.read_text())
    model_name = work["model"].split("/")[-1]
    model, tok, config = convert.load_reduced(8)
    eos_ids = eos_ids_for(tok, config)
    modes = Modes(model)
    modes.add("GQA-8", 8, [{p: getattr(l.self_attn, p) for p in PROJ} for l in model.layers])
    red = f"{convert.LABELS[n]}-distilled"
    modes.add(red, n, load_attn(weights, model))

    seeds = {t["id"]: 1000 + i for i, t in enumerate(work["threads"])}
    buckets = args.buckets or work["buckets"]
    commit, dirty = git_info()
    csvs = []
    for ci, name in enumerate(["GQA-8", red]):
        if ci > 0 and args.config_pause > 0:
            print(f"pause {args.config_pause:.0f} s between configs")
            time.sleep(args.config_pause)
        modes.use(name)
        stamp = datetime.now().strftime("%Y-%m-%dT%H%M%S")
        out_dir = OUT_BASE / name / stamp
        out_dir.mkdir(parents=True, exist_ok=False)
        csv_path = out_dir / f"bench_{model_name}_{name}_{stamp}.csv"
        csvs.append(csv_path)

        print(f"== {name}: warmup")
        generate(model, tok, prompt_ids(tok, work["system_prompt"], work["threads"][0]["thread"]), eos_ids, 0)
        t_start, n_rows = time.monotonic(), 0
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(HEADER)
            for bi, b in enumerate(buckets):
                items = [t for t in work["threads"] if t["bucket"] == b][: args.threads_per_bucket]
                for t in items:
                    cool = wait_until_nominal()
                    th_start = thermal_state()
                    ids = prompt_ids(tok, work["system_prompt"], t["thread"])
                    s, replies = generate(model, tok, ids, eos_ids, seeds[t["id"]])
                    replies += [""] * (3 - len(replies))
                    w.writerow([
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
                    f.flush()
                    n_rows += 1
                print(f"  bucket {b}: done ({n_rows} rows)")
                if bi < len(buckets) - 1 and args.bucket_pause > 0:
                    time.sleep(args.bucket_pause)
        elapsed = time.monotonic() - t_start
        rel = csv_path.relative_to(ROOT)
        (out_dir / "NOTES.md").write_text("\n".join([
            f"# KV-head reduction: Mac benchmark, {name} ({stamp})", "",
            f"- Command: `python/.venv/bin/python python/kv_heads/bench.py --n-kv {n}"
            f"{' --buckets ' + ' '.join(map(str, args.buckets)) if args.buckets else ''}"
            f"{' --threads-per-bucket ' + str(args.threads_per_bucket) if args.threads_per_bucket else ''}` "
            f"(config {ci + 1} of 2 in one process: GQA-8 then {red})",
            f"- Model: `{work['model']}`, {name}"
            f"{f' (attention weights `{weights.relative_to(ROOT)}`)' if name != 'GQA-8' else ' (stock)'}, "
            f"mlx {mx.__version__}, mlx-lm {mlx_lm.__version__}",
            f"- Machine: {platform.platform()}, Apple M1, 8 GB",
            f"- Git: `{commit}`{' (uncommitted changes)' if dirty else ''}",
            f"- Workload: `{WORKLOAD.relative_to(ROOT)}`, buckets {buckets}, {n_rows} runs, 1 warmup",
            "- Procedure identical to `python/bench_mac.py` (prefill chunks 512, 3 sequential replies x 60 tokens, "
            f"EOS ignored, temp 0.7 / top-p 0.8 / top-k 20, seed 1000 + thread index, {args.bucket_pause:.0f} s "
            "between buckets, nominal thermal before each thread)",
            f"- Wall time: {elapsed / 60:.1f} min",
            f"- Summarize: `python/.venv/bin/python python/summarize.py {rel}`", "",
        ]))
        print(f"  {n_rows} runs in {elapsed / 60:.1f} min -> {rel}")
    print("CSVs:", *[str(c.relative_to(ROOT)) for c in csvs])


if __name__ == "__main__":
    main()
