"""Step 6: iPhone sliding-window results vs Baseline, and iPhone vs Mac.

Reads the iPhone CSVs in results/sliding/bench_iphone/<config>/<stamp>/ (one Full run per config,
written by the LLMEval benchmark) and the Mac interleaved run in results/sliding/bench_mac/.
Writes results/sliding/comparison_iphone/<stamp>/{compare.csv, NOTES.md} (refuses to overwrite):
  - medians per bucket (TTFT, ITL p50/p95, total, KV, peak) per config
  - paired ratio vs Baseline (same thread, median over the 10 threads of config / baseline)
  - the same ratio on the Mac (Window-<budget>; Window+sys has no Mac speed run, its cache has the
    same budget so Window-<budget> is the Mac reference)
  - Baseline drift: today's Baseline vs earlier owned GQA-8 Baseline runs on the same phone
The iPhone configs ran one after another (not interleaved), so a config/baseline ratio also
contains run-to-run drift; the drift table bounds it.

Usage (repo root): python/.venv/bin/python python/sliding/compare_iphone.py
"""

from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
IPHONE = ROOT / "results" / "sliding" / "bench_iphone"
MAC = ROOT / "results" / "sliding" / "bench_mac"
OUT_BASE = ROOT / "results" / "sliding" / "comparison_iphone"
CONFIGS = ["Baseline", "Window+sys-512", "Window+sys-1024", "Window-1024"]
MAC_CONFIGS = ["Baseline", "Window-256", "Window-512", "Window-1024"]
# Earlier owned GQA-8 Baseline full runs on the same phone (drift reference)
OLD_BASELINES = {
    "2026-11-22": ROOT / "results/phaseA/baseline_iphone_owned/2026-11-22T153724",
    "2026-11-29": ROOT / "results/kv_heads/bench_iphone/GQA-8-own/2026-11-29T145403",
}
METRICS = [  # column, label, scale
    ("ttft_ms", "TTFT (s)", 1e-3),
    ("itl_p50_ms", "ITL p50 (ms)", 1),
    ("itl_p95_ms", "ITL p95 (ms)", 1),
    ("total_ms", "Total, 3 replies (s)", 1e-3),
    ("kv_bytes", "KV cache after prefill (MiB)", 2**-20),
    ("peak_bytes", "Peak memory (MiB)", 2**-20),
]
RATIO_METRICS = ["itl_p50_ms", "ttft_ms", "total_ms", "peak_bytes"]


def bench_csv(folder):
    files = [f for f in folder.glob("*.csv") if not f.name.startswith("summary_")]
    assert len(files) == 1, (folder, files)
    return files[0]


def latest(base, config):
    runs = sorted(p for p in (base / config).iterdir() if p.is_dir())
    return bench_csv(runs[-1])


def load(path):
    d = pd.read_csv(path)
    d["bucket"] = d["bucket"].astype(int)
    return d.set_index("thread_id")


def medians(runs, col, scale):
    return pd.DataFrame({n: d.groupby("bucket")[col].median() * scale for n, d in runs.items()})


def paired_ratio(runs, col, base="Baseline"):
    b = runs[base]
    out = {}
    for n, d in runs.items():
        if n == base:
            continue
        r = (d[col] / b[col].reindex(d.index)).rename("r").to_frame().join(d["bucket"])
        out[n] = r.groupby("bucket")["r"].median()
    return pd.DataFrame(out)


def md(df, fmt):
    cols = list(df.columns)
    lines = ["| bucket | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for b, row in df.iterrows():
        lines.append(f"| {b} | " + " | ".join(fmt.format(v) for v in row) + " |")
    return lines


def main():
    paths = {c: latest(IPHONE, c) for c in CONFIGS}
    runs = {c: load(p) for c, p in paths.items()}
    mac = {c: load(latest(MAC, c)) for c in MAC_CONFIGS}
    old = {k: load(bench_csv(v)) for k, v in OLD_BASELINES.items()}

    # Sanity
    sanity = []
    for c, d in runs.items():
        sanity.append(
            f"- {c}: {len(d)} rows, prompt tokens match {int((d['tokens_match'] == True).sum())}/{len(d)}, "
            f"gen tokens {sorted(d['gen_tokens'].unique())}, think leaked {int((d['think_leaked'] == True).sum())}, "
            f"thermal_start {d['thermal_start'].value_counts().to_dict()}, thermal_end "
            f"{d['thermal_end'].value_counts().to_dict()}, cooling wait total {d['cool_wait_s'].sum() / 60:.0f} min "
            f"(max {d['cool_wait_s'].max():.0f} s), {d['timestamp'].min()} -> {d['timestamp'].max()}")

    stamp = datetime.now().strftime("%Y-%m-%dT%H%M%S")
    out = OUT_BASE / stamp
    out.mkdir(parents=True, exist_ok=False)

    rows = []
    for col, _, scale in METRICS:
        m = medians(runs, col, scale)
        for b, row in m.iterrows():
            for c, v in row.items():
                rows.append({"device": "iphone", "metric": col, "bucket": b, "config": c, "median": v})
    for col in RATIO_METRICS:
        for dev, rr in (("iphone", runs), ("mac", mac)):
            r = paired_ratio(rr, col)
            for b, row in r.iterrows():
                for c, v in row.items():
                    rows.append({"device": dev, "metric": f"{col}_ratio_vs_baseline", "bucket": b, "config": c,
                                 "median": v})
    pd.DataFrame(rows).to_csv(out / "compare.csv", index=False)

    L = [f"# Sliding window + sinks vs Baseline, iPhone 13 Pro ({stamp})", "",
         "Medians over 10 threads per bucket, one Full run per config (Own copy, GQA-8, Release, plugged in).",
         "Source CSVs:", ""]
    L += [f"- {c}: `{p.relative_to(ROOT)}`" for c, p in paths.items()]
    L += ["", f"Command: `python/.venv/bin/python python/sliding/compare_iphone.py`", "", "## Sanity", ""] + sanity
    for col, label, scale in METRICS:
        L += ["", f"## Median {label}", ""] + md(medians(runs, col, scale), "{:.2f}" if scale != 1 else "{:.1f}")
    L += ["", "## Paired ratio vs Baseline (median over threads of config / Baseline, same thread)", "",
          "iPhone runs are sequential (not interleaved), so ratios include run-to-run drift; see the drift table."]
    for col in RATIO_METRICS:
        ri = paired_ratio(runs, col)
        rm = paired_ratio(mac, col).add_prefix("Mac ")
        L += ["", f"{col}: iPhone, and Mac (interleaved run 2026-11-30T201118) for reference", ""]
        L += md(ri.join(rm), "{:.2f}")
    # Drift: Baseline across days
    drift = {"2026-12-01 (today)": runs["Baseline"], **old}
    L += ["", "## Baseline drift on the phone (same config, different days)", ""]
    for col in ["itl_p50_ms", "ttft_ms", "total_ms"]:
        L += ["", f"{col} median", ""] + md(medians(drift, col, 1), "{:.1f}")
    L += ["", "## Observations", "", "_(fill in)_", ""]
    (out / "NOTES.md").write_text("\n".join(L))
    print("\n".join(L))
    print(f"-> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
