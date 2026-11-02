"""Summarize on-device benchmark CSVs into per-bucket tables and plots.

Reads the CSVs written by the LLMEval "Run benchmark" button (one row per
thread) and writes, next to the first input:
  summary_<stem>.csv         median and p95 of each metric per method x bucket
  summary_<stem>_thermal.csv TTFT / ITL medians split by thermal_end
  summary_<stem>.png         each metric vs prompt length (one line per method)

Usage:
  python/.venv/bin/python python/summarize.py                # all results/bench_*.csv
  python/.venv/bin/python python/summarize.py a.csv b.csv    # specific files

results/smoke/ is never read by default.
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

# (column, label, scale) -- scale converts the CSV unit to the plotted unit
METRICS = [
    ("ttft_ms", "Time to first token (s)", 1e-3),
    ("prefill_tok_s", "Prefill (tok/s)", 1),
    ("itl_p50_ms", "Inter-token latency p50 (ms)", 1),
    ("itl_p95_ms", "Inter-token latency p95 (ms)", 1),
    ("decode_tok_s", "Decode (tok/s)", 1),
    ("total_ms", "Total, 3 replies (s)", 1e-3),
    ("kv_bytes", "KV cache (MB)", 1e-6),
    ("peak_bytes", "Peak memory (MB)", 1e-6),
]

# Fixed categorical order: a method keeps its color whatever else is plotted.
METHOD_ORDER = ["Dense", "Window", "H2O", "Indexer"]
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, MUTED, GRID, SURFACE = "#1f1f1e", "#6b6a64", "#e4e3de", "#fcfcfb"


def load(paths):
    frames = []
    for p in paths:
        df = pd.read_csv(p)
        df["source"] = Path(p).name
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def check(df):
    """Print sanity checks; return False if any row fails."""
    problems = {
        "tokens_match false": ~df.tokens_match.astype(bool),
        "gen_tokens != 180": df.gen_tokens != 180,
        "think_leaked": df.think_leaked.astype(bool),
        "thermal_start not nominal": df.thermal_start != "nominal",
        "cool_wait_s >= 600 (cap hit)": df.cool_wait_s >= 600,
    }
    ok = True
    for name, mask in problems.items():
        if mask.any():
            ok = False
            print(f"WARN {name}: {', '.join(df.loc[mask, 'thread_id'])}")
    print(f"checks: {len(df)} rows, {'all passed' if ok else 'see warnings'}")
    return ok


def p95(s):
    return s.quantile(0.95)


def summarize(df):
    cols = [m for m, _, _ in METRICS]
    g = df.groupby(["method", "bucket"])
    out = g[cols].agg(["median", p95])
    out.columns = [f"{c}_{stat}" for c, stat in out.columns]
    out.insert(0, "n", g.size())
    out.insert(1, "prompt_tokens_median", g.prompt_tokens_app.median())
    out.insert(2, "n_end_fair_or_worse", g.thermal_end.apply(lambda s: (s != "nominal").sum()))
    out.insert(3, "cool_wait_s_total", g.cool_wait_s.sum())
    return out.reset_index()


def thermal_split(df):
    out = (
        df.groupby(["method", "bucket", "thermal_end"])
        .agg(n=("ttft_ms", "size"), ttft_ms=("ttft_ms", "median"),
             itl_p50_ms=("itl_p50_ms", "median"), prompt_tokens=("prompt_tokens_app", "median"))
        .reset_index()
    )
    return out


def plot(df, summary, out_png):
    methods = sorted(df.method.unique(), key=lambda m: (METHOD_ORDER.index(m) if m in METHOD_ORDER else 99, m))
    buckets = sorted(df.bucket.unique())
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5), facecolor=SURFACE)
    for ax, (col, label, scale) in zip(axes.flat, METRICS):
        ax.set_facecolor(SURFACE)
        for i, m in enumerate(methods):
            color = COLORS[METHOD_ORDER.index(m)] if m in METHOD_ORDER else COLORS[i % len(COLORS)]
            runs = df[df.method == m]
            ax.scatter(runs.prompt_tokens_app, runs[col] * scale, s=10, color=color,
                       alpha=0.35, linewidths=0, zorder=2)
            s = summary[summary.method == m]
            ax.plot(s.prompt_tokens_median, s[f"{col}_median"] * scale, color=color, lw=2,
                    marker="o", ms=6, markeredgecolor=SURFACE, markeredgewidth=2, label=m, zorder=3)
        ax.set_xscale("log", base=2)
        ax.set_xticks(buckets, [str(b) for b in buckets])
        ax.minorticks_off()
        ax.set_ylim(bottom=0)
        ax.set_title(label, loc="left", fontsize=11, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=9, length=0)
    for ax in axes[1]:
        ax.set_xlabel("Prompt tokens (log scale)", color=MUTED, fontsize=9)
    model = df.model.iloc[0]
    fig.suptitle(f"{model} on iPhone 13 Pro: median per bucket (line) and each thread (dots)",
                 x=0.01, ha="left", fontsize=13, color=INK)
    if len(methods) > 1:
        fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper right", frameon=False, ncol=len(methods))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_png, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="*", help="benchmark CSVs (default: results/bench_*.csv)")
    args = ap.parse_args()
    paths = [Path(p) for p in args.csv] or sorted(RESULTS.glob("bench_*.csv"))
    if not paths:
        sys.exit("no benchmark CSVs found in results/")

    df = load(paths)
    print("inputs:", ", ".join(p.name for p in paths))
    check(df)

    summary = summarize(df)
    thermal = thermal_split(df)
    stem = paths[0].stem if len(paths) == 1 else "combined"
    out_dir = paths[0].parent
    summary.to_csv(out_dir / f"summary_{stem}.csv", index=False, float_format="%.4g")
    thermal.to_csv(out_dir / f"summary_{stem}_thermal.csv", index=False, float_format="%.4g")
    plot(df, summary, out_dir / f"summary_{stem}.png")

    show = summary[["method", "bucket", "n", "prompt_tokens_median", "ttft_ms_median", "ttft_ms_p95",
                    "prefill_tok_s_median", "itl_p50_ms_median", "itl_p95_ms_median",
                    "decode_tok_s_median", "total_ms_median"]].copy()
    show["kv_MB"] = summary.kv_bytes_median / 1e6
    show["peak_MB"] = summary.peak_bytes_median / 1e6
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(show.round(1).to_string(index=False))
        print("\nby thermal_end:")
        print(thermal.round(1).to_string(index=False))
    print(f"\nwrote summary_{stem}.csv, summary_{stem}_thermal.csv, summary_{stem}.png in {out_dir}")


if __name__ == "__main__":
    main()
