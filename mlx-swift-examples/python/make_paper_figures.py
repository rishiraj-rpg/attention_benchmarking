"""Figures for the workshop paper (report/).

Same sources as make_slide_figures.py plus the Window-1024 and Pruned SFT +
Window+sys-1024 iPhone runs. Reads existing CSVs only (no new measurements) and
writes vector PDFs sized for an IEEE two-column page to report/figures/, plus a
medians table (report/figures/medians.csv) used to check the numbers in the text.

Run: python/.venv/bin/python python/make_paper_figures.py
"""
import csv
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
OUT = ROOT / "report" / "figures"

IPHONE = {
    "GQA-8 (Baseline)": R / "sliding/bench_iphone/Baseline/2026-12-01T182728/bench_Qwen3-1.7B-4bit_baseline_2026-12-01T182728.csv",
    "Window-1024": R / "sliding/bench_iphone/Window-1024/2026-12-01T054449/bench_Qwen3-1.7B-4bit_window-1024_2026-12-01T054449.csv",
    "Window+sys-1024": R / "sliding/bench_iphone/Window+sys-1024/2026-12-01T165209/bench_Qwen3-1.7B-4bit_window+sys-1024_2026-12-01T165209.csv",
    "Window+sys-512": R / "sliding/bench_iphone/Window+sys-512/2026-12-01T151529/bench_Qwen3-1.7B-4bit_window+sys-512_2026-12-01T151529.csv",
    "GQA-4 distilled": R / "kv_heads/bench_iphone/GQA-4-distilled-own/2026-11-29T160327/bench_Qwen3-1.7B-4bit-GQA4-distilled_baseline_2026-11-29T160327.csv",
    "MLA (TransMLA)": R / "transmla/bench_iphone/MLA/2026-12-03T221504/bench_Qwen3-1.7B-4bit-MLA-r512_mla_2026-12-03T221504.csv",
    "Pruned SFT": R / "pruned_sft/bench_iphone/2026-12-06T162756/bench_b1-w5568-4bit-v69k-dwq_baseline_2026-12-06T162756.csv",
    "Pruned + Window+sys-1024": R / "pruned_sft/bench_iphone/window+sys-1024/2026-12-09T192809/bench_b1-w5568-4bit-v69k-dwq_window+sys-1024_2026-12-09T192809.csv",
}
RECALL_SLIDING = R / "sliding/recall_mac/2026-12-01T170802/summary.csv"
RECALL_KV = R / "kv_heads/recall_mac/2026-12-01T203535/summary.csv"

COLOR = {
    "GQA-8 (Baseline)": "#4d4d4d",
    "Window-1024": "#6a4ce2",
    "Window+sys-1024": "#257de0",
    "Window+sys-512": "#f47230",
    "GQA-4 distilled": "#00b894",
    "MLA (TransMLA)": "#f2a600",
    "Pruned SFT": "#ee7fac",
    "Pruned + Window+sys-1024": "#a3195b",
}
TEXT, TEXT2, GRID = "#191919", "#555555", "#e3e3e3"
BUCKETS = [128, 256, 512, 1024, 2048, 4096]
COL_W, TEXT_W = 3.45, 7.0  # inches, IEEE conference

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "legend.fontsize": 6.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.edgecolor": "#bbbbbb",
    "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2,
    "ytick.color": TEXT2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "lines.linewidth": 1.3,
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


def medians(path):
    rows = defaultdict(lambda: defaultdict(list))
    with open(path) as f:
        for r in csv.DictReader(f):
            b = int(r["bucket"])
            for k in ("ttft_ms", "itl_p50_ms", "total_ms", "kv_bytes", "peak_bytes", "decode_tok_s"):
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


def xaxis(ax, label=True):
    ax.set_xscale("log", base=2)
    ax.set_xticks(BUCKETS)
    ax.set_xticklabels(["128", "256", "512", "1K", "2K", "4K"])
    if label:
        ax.set_xlabel("Thread length (prompt tokens)")
    ax.minorticks_off()


def line(ax, x, y, name, **kw):
    ax.plot(x, y, color=COLOR.get(name, kw.pop("color", TEXT)), marker="o", ms=3.2,
            markeredgecolor="white", markeredgewidth=0.6, label=name, **kw)


def fig_baseline(base):
    fig, ax = plt.subplots(figsize=(COL_W, 1.9))
    x = range(len(BUCKETS))
    ttft = [base[b]["ttft_ms"] / 1000 for b in BUCKETS]
    dec = [(base[b]["total_ms"] - base[b]["ttft_ms"]) / 1000 for b in BUCKETS]
    ax.bar(x, ttft, width=0.62, color="#257de0", label="Prefill (TTFT)", edgecolor="white", lw=0.8)
    ax.bar(x, dec, bottom=ttft, width=0.62, color="#9dc8f7", label=r"Decode, $3\times60$ tokens",
           edgecolor="white", lw=0.8)
    for i, (a, d) in enumerate(zip(ttft, dec)):
        ax.text(i, a + d + 0.5, f"{a + d:.1f}", ha="center", color=TEXT, fontsize=6.5)
    ax.set_xticks(list(x))
    ax.set_xticklabels(["128", "256", "512", "1K", "2K", "4K"])
    ax.set_xlabel("Thread length (prompt tokens)")
    ax.set_ylabel("Time (s, median)")
    ax.set_ylim(0, 32)
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(OUT / "baseline_breakdown.pdf")
    plt.close(fig)


def fig_itl(data):
    names = ["GQA-8 (Baseline)", "Window+sys-1024", "GQA-4 distilled", "MLA (TransMLA)",
             "Pruned SFT", "Pruned + Window+sys-1024"]
    fig, ax = plt.subplots(figsize=(COL_W, 2.2))
    for n in names:
        ls = "--" if n.startswith("Pruned") else "-"
        line(ax, BUCKETS, [data[n][b]["itl_p50_ms"] for b in BUCKETS], n, ls=ls)
    xaxis(ax)
    ax.set_ylabel("Time per token, ITL p50 (ms)")
    ax.set_ylim(30, 62)
    ax.legend(frameon=False, loc="lower center", ncol=3, columnspacing=0.8, handlelength=2.0,
              bbox_to_anchor=(0.45, 1.0), fontsize=6)
    fig.savefig(OUT / "itl_vs_length.pdf")
    plt.close(fig)


def fig_relative_4k(data):
    base = data["GQA-8 (Baseline)"][4096]
    methods = ["Window+sys-1024", "Window+sys-512", "GQA-4 distilled", "MLA (TransMLA)",
               "Pruned SFT", "Pruned + Window+sys-1024"]
    metrics = [("kv_bytes", "KV cache"), ("itl_p50_ms", "Time per token (ITL)"),
               ("total_ms", "Total, 3 replies"), ("peak_bytes", "Peak memory")]
    fig, axes = plt.subplots(1, 4, figsize=(TEXT_W, 1.85), sharey=True)
    for ax, (k, title) in zip(axes, metrics):
        vals = [100 * (data[n][4096][k] / base[k] - 1) for n in methods]
        ax.bar(range(len(methods)), vals, color=[COLOR[n] for n in methods], width=0.75,
               edgecolor="white", lw=0.6)
        ax.axhline(0, color=TEXT2, lw=0.7)
        for i, v in enumerate(vals):
            ax.text(i, v + (2 if v >= 0 else -2), f"{v:+.0f}", ha="center",
                    va="bottom" if v >= 0 else "top", color=TEXT, fontsize=6)
        ax.set_title(title, color=TEXT)
        ax.set_xticks([])
        ax.set_ylim(-92, 50)
    axes[0].set_ylabel("Change vs GQA-8 at 4K (%)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR[n]) for n in methods]
    fig.legend(handles, methods, frameon=False, loc="lower center", ncol=6,
               bbox_to_anchor=(0.5, -0.1), handlelength=1.2, columnspacing=1.2)
    fig.savefig(OUT / "relative_4k.pdf")
    plt.close(fig)


def fig_recall():
    s = recall(RECALL_SLIDING)
    k = recall(RECALL_KV)
    ctrl = [v for n, v in s.items() if n.startswith("Control")][0]
    panels = [
        ("Window-1024 (4 sinks)", s["Window-1024"], COLOR["Window-1024"]),
        ("Window+sys-1024", s["Window+sys-1024"], COLOR["Window+sys-1024"]),
        ("Window+sys-512", s["Window+sys-512"], COLOR["Window+sys-512"]),
        ("GQA-4 distilled", k["GQA-4 (distilled)"], COLOR["GQA-4 distilled"]),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(TEXT_W, 1.75), sharey=True)
    for ax, (name, d, c) in zip(axes, panels):
        ax.plot(BUCKETS, [s["Baseline"][b] for b in BUCKETS], color="#aaaaaa", marker="o", ms=2.8,
                markeredgecolor="white", markeredgewidth=0.5, label="GQA-8 (Baseline)")
        ax.plot(BUCKETS, [ctrl[b] for b in BUCKETS], color="#aaaaaa", lw=1.0, ls="--",
                label="No fact planted")
        ax.plot(BUCKETS, [d[b] for b in BUCKETS], color=c, lw=1.6, marker="o", ms=3.5,
                markeredgecolor="white", markeredgewidth=0.6, label=name)
        xaxis(ax, label=False)
        ax.set_title(name, color=TEXT)
        ax.set_ylim(-5, 108)
    axes[0].set_ylabel("Fact recalled (%)")
    axes[3].legend(handles=axes[3].lines[:2], frameon=False, loc="center right")
    fig.supxlabel("Thread length (prompt tokens)", color=TEXT2, fontsize=8, y=-0.1)
    fig.savefig(OUT / "recall.pdf")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = {n: medians(p) for n, p in IPHONE.items()}
    fig_baseline(data["GQA-8 (Baseline)"])
    fig_itl(data)
    fig_relative_4k(data)
    fig_recall()
    base = data["GQA-8 (Baseline)"]
    with open(OUT / "medians.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "bucket", "ttft_ms", "itl_p50_ms", "decode_tok_s", "total_ms", "kv_MB",
                    "peak_MB", "d_itl_%", "d_total_%", "d_peak_%", "d_ttft_%"])
        for n, m in data.items():
            for b in BUCKETS:
                d = m[b]
                w.writerow([n, b, f"{d['ttft_ms']:.0f}", f"{d['itl_p50_ms']:.1f}", f"{d['decode_tok_s']:.1f}",
                            f"{d['total_ms']:.0f}", f"{d['kv_bytes'] / 1e6:.1f}", f"{d['peak_bytes'] / 1e6:.0f}",
                            f"{100 * (d['itl_p50_ms'] / base[b]['itl_p50_ms'] - 1):+.1f}",
                            f"{100 * (d['total_ms'] / base[b]['total_ms'] - 1):+.1f}",
                            f"{100 * (d['peak_bytes'] / base[b]['peak_bytes'] - 1):+.1f}",
                            f"{100 * (d['ttft_ms'] / base[b]['ttft_ms'] - 1):+.1f}"])
    print(OUT)


if __name__ == "__main__":
    main()
