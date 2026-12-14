"""Figures for the final presentation (FINAL_SLIDES.md).

Reads the existing benchmark / recall CSVs (no new measurements) and writes PNGs
to a new folder results/slides/<timestamp>/ (never overwrites).

Run: python/.venv/bin/python python/make_slide_figures.py
"""
import csv
import statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"

# iPhone 13 Pro benchmark CSVs (60 threads, 3 replies x 60 tokens, Release).
IPHONE = {
    "Baseline": R / "sliding/bench_iphone/Baseline/2026-12-01T182728/bench_Qwen3-1.7B-4bit_baseline_2026-12-01T182728.csv",
    "Window+sys-1024": R / "sliding/bench_iphone/Window+sys-1024/2026-12-01T165209/bench_Qwen3-1.7B-4bit_window+sys-1024_2026-12-01T165209.csv",
    "Window+sys-512": R / "sliding/bench_iphone/Window+sys-512/2026-12-01T151529/bench_Qwen3-1.7B-4bit_window+sys-512_2026-12-01T151529.csv",
    "GQA-4 distilled": R / "kv_heads/bench_iphone/GQA-4-distilled-own/2026-11-29T160327/bench_Qwen3-1.7B-4bit-GQA4-distilled_baseline_2026-11-29T160327.csv",
    "MLA (TransMLA)": R / "transmla/bench_iphone/MLA/2026-12-03T221504/bench_Qwen3-1.7B-4bit-MLA-r512_mla_2026-12-03T221504.csv",
    "Pruned SFT": R / "pruned_sft/bench_iphone/2026-12-06T162756/bench_b1-w5568-4bit-v69k-dwq_baseline_2026-12-06T162756.csv",
}
RECALL_SLIDING = R / "sliding/recall_mac/2026-12-01T170802/summary.csv"
RECALL_KV = R / "kv_heads/recall_mac/2026-12-01T203535/summary.csv"

# Reference categorical palette (dataviz skill), fixed order; Baseline = neutral ink.
COLOR = {
    "Baseline": "#4d4d4d",
    "Window+sys-1024": "#257de0",
    "Window+sys-512": "#f47230",
    "GQA-4 distilled": "#00b894",
    "MLA (TransMLA)": "#f2a600",
    "Pruned SFT": "#ee7fac",
}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
BUCKETS = [128, 256, 512, 1024, 2048, 4096]

plt.rcParams.update({
    "font.family": "Helvetica Neue",
    "font.size": 13,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2,
    "ytick.color": TEXT2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "figure.dpi": 200,
    "savefig.bbox": "tight",
})


def medians(path):
    rows = defaultdict(lambda: defaultdict(list))
    with open(path) as f:
        for r in csv.DictReader(f):
            b = int(r["bucket"])
            for k in ("ttft_ms", "itl_p50_ms", "total_ms", "kv_bytes", "peak_bytes"):
                rows[b][k].append(float(r[k]))
    return {b: {k: statistics.median(v) for k, v in d.items()} for b, d in rows.items()}


def recall(path):
    out = defaultdict(dict)
    with open(path) as f:
        for r in csv.DictReader(f):
            name = r.get("config") or r.get("Config")
            if r["bucket"].isdigit():
                out[name][int(r["bucket"])] = 100 * float(r["recall_greedy"])
    return out


def xaxis(ax):
    ax.set_xscale("log", base=2)
    ax.set_xticks(BUCKETS)
    ax.set_xticklabels(["128", "256", "512", "1K", "2K", "4K"])
    ax.set_xlabel("Thread length (prompt tokens)")
    ax.minorticks_off()


def end_labels(ax, series, fmt, min_gap):
    """Direct labels at the right end, nudged apart so they don't collide."""
    items = sorted(series, key=lambda s: s[1])
    placed = []
    for name, y in items:
        if placed and y - placed[-1] < min_gap:
            y = placed[-1] + min_gap
        placed.append(y)
        ax.annotate(fmt(name), xy=(4096, y), xytext=(10, 0), textcoords="offset points",
                    va="center", color=TEXT, fontsize=12)


def fig_itl(data, out):
    fig, ax = plt.subplots(figsize=(9, 5))
    ends = []
    for name, m in data.items():
        y = [m[b]["itl_p50_ms"] for b in BUCKETS]
        ax.plot(BUCKETS, y, color=COLOR[name], lw=2, marker="o", ms=7,
                markeredgecolor="white", markeredgewidth=1.5, label=name)
        ends.append((name, y[-1]))
    end_labels(ax, ends, lambda n: f"{n}  {dict(ends)[n]:.0f} ms", 1.6)
    xaxis(ax)
    ax.set_ylabel("Time per token, median (ms)")
    ax.set_ylim(30, 62)
    ax.set_title("Decode time per token vs thread length (iPhone 13 Pro)", loc="left", color=TEXT, fontsize=15)
    ax.legend(frameon=False, loc="upper left", fontsize=11)
    fig.savefig(out / "itl_vs_length.png")
    plt.close(fig)


def fig_total(data, out):
    fig, ax = plt.subplots(figsize=(9, 5))
    ends = []
    for name, m in data.items():
        y = [m[b]["total_ms"] / 1000 for b in BUCKETS]
        ax.plot(BUCKETS, y, color=COLOR[name], lw=2, marker="o", ms=7,
                markeredgecolor="white", markeredgewidth=1.5, label=name)
        ends.append((name, y[-1]))
    end_labels(ax, ends, lambda n: f"{n}  {dict(ends)[n]:.1f} s", 2.4)
    xaxis(ax)
    ax.set_ylabel("Total for 3 replies, median (s)")
    ax.set_ylim(0, 42)
    ax.set_title("Total time for three replies (iPhone 13 Pro)", loc="left", color=TEXT, fontsize=15)
    ax.legend(frameon=False, loc="upper left", fontsize=11)
    fig.savefig(out / "total_vs_length.png")
    plt.close(fig)


def fig_baseline_breakdown(base, out):
    """Stacked bars: prefill (TTFT) vs decode of 3 x 60 tokens, Baseline."""
    fig, ax = plt.subplots(figsize=(9, 5))
    x = range(len(BUCKETS))
    ttft = [base[b]["ttft_ms"] / 1000 for b in BUCKETS]
    dec = [(base[b]["total_ms"] - base[b]["ttft_ms"]) / 1000 for b in BUCKETS]
    ax.bar(x, ttft, width=0.6, color="#257de0", label="Prefill (time to first token)",
           edgecolor="white", linewidth=2)
    ax.bar(x, dec, bottom=ttft, width=0.6, color="#9dc8f7", label="Decode 3 × 60 tokens",
           edgecolor="white", linewidth=2)
    for i, (a, d) in enumerate(zip(ttft, dec)):
        ax.text(i, a + d + 0.5, f"{a + d:.1f} s", ha="center", color=TEXT, fontsize=12)
    ax.set_xticks(list(x))
    ax.set_xticklabels(["128", "256", "512", "1K", "2K", "4K"])
    ax.set_xlabel("Thread length (prompt tokens)")
    ax.set_ylabel("Seconds (median)")
    ax.set_ylim(0, 32)
    ax.set_title("Baseline: where the time goes (iPhone 13 Pro)", loc="left", color=TEXT, fontsize=15)
    ax.legend(frameon=False, loc="upper left", fontsize=11)
    fig.savefig(out / "baseline_breakdown.png")
    plt.close(fig)


def fig_4k(data, out):
    """Small multiples: % change vs Baseline at 4096 tokens, one axis per metric."""
    base = data["Baseline"][4096]
    methods = [n for n in data if n != "Baseline"]
    metrics = [("kv_bytes", "KV cache"), ("itl_p50_ms", "Time per token"),
               ("total_ms", "Total, 3 replies"), ("peak_bytes", "Peak memory")]
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.6), sharey=True)
    for ax, (k, title) in zip(axes, metrics):
        vals = [100 * (data[n][4096][k] / base[k] - 1) for n in methods]
        ax.bar(range(len(methods)), vals, color=[COLOR[n] for n in methods], width=0.7,
               edgecolor="white", linewidth=2)
        ax.axhline(0, color=TEXT2, lw=1)
        for i, v in enumerate(vals):
            ax.text(i, v + (2 if v >= 0 else -2), f"{v:+.0f}%", ha="center",
                    va="bottom" if v >= 0 else "top", color=TEXT, fontsize=11)
        ax.set_title(title, color=TEXT, fontsize=13)
        ax.set_xticks([])
        ax.set_ylim(-90, 50)
    axes[0].set_ylabel("Change vs Baseline at 4K tokens (%)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR[n]) for n in methods]
    fig.legend(handles, methods, frameon=False, loc="lower center", ncol=5, fontsize=12,
               bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("At 4K tokens on the iPhone: lower is better", x=0.06, ha="left", color=TEXT, fontsize=15)
    fig.savefig(out / "relative_4k.png")
    plt.close(fig)


def fig_recall(out):
    """Small multiples: each method vs Baseline (gray) and the no-fact control (dashed)."""
    s = recall(RECALL_SLIDING)
    k = recall(RECALL_KV)
    ctrl = [v for n, v in s.items() if n.startswith("Control")][0]
    panels = [
        ("Window-1024 (4 sinks)", s["Window-1024"], "#6a4ce2"),
        ("Window+sys-1024", s["Window+sys-1024"], COLOR["Window+sys-1024"]),
        ("Window+sys-512", s["Window+sys-512"], COLOR["Window+sys-512"]),
        ("GQA-4 distilled", k["GQA-4 (distilled)"], COLOR["GQA-4 distilled"]),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.4), sharey=True)
    for ax, (name, d, c) in zip(axes, panels):
        ax.plot(BUCKETS, [s["Baseline"][b] for b in BUCKETS], color="#b3b3b3", lw=2,
                marker="o", ms=6, markeredgecolor="white", label="Baseline")
        ax.plot(BUCKETS, [ctrl[b] for b in BUCKETS], color="#b3b3b3", lw=1.5, ls="--",
                label="No fact planted")
        ax.plot(BUCKETS, [d[b] for b in BUCKETS], color=c, lw=2.5, marker="o", ms=8,
                markeredgecolor="white", markeredgewidth=1.5, label=name)
        xaxis(ax)
        ax.set_xlabel("")
        ax.set_title(name, color=TEXT, fontsize=13)
        ax.set_ylim(-5, 108)
    axes[0].set_ylabel("Fact recalled, greedy reply (%)")
    axes[3].legend(handles=axes[3].lines[:2], frameon=False, loc="center right", fontsize=11)
    fig.supxlabel("Thread length (prompt tokens)", color=TEXT2, fontsize=13)
    fig.suptitle("Recall of a fact planted early in the thread (60 threads, Mac); gray = Baseline",
                 x=0.06, ha="left", color=TEXT, fontsize=15)
    fig.savefig(out / "recall.png")
    plt.close(fig)


def main():
    out = R / "slides" / datetime.now().strftime("%Y-%m-%dT%H%M%S")
    out.mkdir(parents=True, exist_ok=False)
    data = {n: medians(p) for n, p in IPHONE.items()}
    fig_baseline_breakdown(data["Baseline"], out)
    fig_itl(data, out)
    fig_total(data, out)
    fig_4k(data, out)
    fig_recall(out)
    with open(out / "medians_4k.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "ttft_ms", "itl_p50_ms", "total_ms", "kv_MB", "peak_MB"])
        for n, m in data.items():
            d = m[4096]
            w.writerow([n, f"{d['ttft_ms']:.0f}", f"{d['itl_p50_ms']:.1f}", f"{d['total_ms']:.0f}",
                        f"{d['kv_bytes'] / 1e6:.0f}", f"{d['peak_bytes'] / 1e6:.0f}"])
    (out / "NOTES.md").write_text(
        "# Slide figures\n\nGenerated by `python/make_slide_figures.py` from existing CSVs "
        "(no new measurements). Sources are listed at the top of the script. "
        "Speed/memory: iPhone 13 Pro, medians over 10 threads per bucket. Recall: Mac, greedy reply.\n")
    print(out)


if __name__ == "__main__":
    main()
