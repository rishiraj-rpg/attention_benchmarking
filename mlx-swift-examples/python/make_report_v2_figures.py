"""Figures for the restructured report (report_v2/).

Reuses make_paper_figures.py for the four figures that come from the iPhone
benchmark CSVs (baseline breakdown, ITL vs. length, change at 4K, medians.csv),
redraws the recall figure with an optional extra line for the GQA-4 recall
fine-tune, and adds two figures whose numbers come from the keyboard repo
(model choice, pruned model). Reads existing result files only.

Run:
    python/.venv/bin/python python/make_report_v2_figures.py
    # once the GQA-4 recall fine-tune has a recall run (eval_recall.py summary.csv):
    python/.venv/bin/python python/make_report_v2_figures.py \
        --gqa4-ft-recall results/kv_heads/recall_mac/<timestamp>/summary.csv
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import make_paper_figures as base

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "report_v2" / "figures"
base.OUT = OUT

TEXT, TEXT2 = base.TEXT, base.TEXT2
BUCKETS = base.BUCKETS
COL_W, TEXT_W = base.COL_W, base.TEXT_W
BLUE, BLUE_LIGHT, GRAY, GRAY_LIGHT = "#257de0", "#9dc8f7", "#6b7280", "#c9d1e0"
PINK = base.COLOR["Pruned SFT"]
GREEN, GREEN_DARK = base.COLOR["GQA-4 distilled"], "#00755e"

# ---------------------------------------------------------------------------
# Numbers from the keyboard repo (keyboard-llm-data-private), not from this repo.
# Model ladder: eval/runs/summary.csv, runs <model>-eval, 949 eval_v1 threads;
#   good_rate = share of replies the judge rates good or excellent; peak = median
#   peak MLX memory on a Mac (4-bit builds, short threads).
MODEL_LADDER = [
    # label, good-or-better %, peak GB (None = cloud), role
    ("SmolLM2\n135M", 0.2, 0.4, "other"),
    ("Qwen3\n0.6B", 9.2, 0.6, "other"),
    ("Qwen3\n1.7B", 51.1, 1.4, "chosen"),
    ("Qwen3\n4B", 81.7, 2.7, "other"),
    ("Qwen3\n8B", 89.4, 5.0, "other"),
    ("GPT-6 Luna\n(cloud)", 99.0, None, "cloud"),
]
# 4-bit file composition, MB: docs/NEURON_PRUNING_PLAN.md, "Size correction" (round 01)
#   and rounds 01-02 savings (55.7 MB of MLP, 95.7 MB of embedding).
FILE_PARTS = [
    ("Unpruned 4-bit\n(968 MB)", 594.5, 198.2, 175.0),
    ("Pruned + trimmed\n(817 MB)", 538.8, 198.2, 79.3),
]
# Judge score (0-3) lost against the 16-bit SFT model, paired by thread, 949 held-out
#   threads: docs/NEURON_PRUNING_PLAN.md, "Held-out results" (s.e. 0.012-0.014).
QUALITY_LOSS = [
    ("Plain 4-bit (968 MB)", -0.146, "ref"),
    ("Trimmed + corrected (872 MB)", -0.044, "step"),
    ("+ 9.4% of neurons removed (817 MB)", -0.037, "chosen"),
    ("+ 19.8% of neurons removed (755 MB)", -0.086, "step"),
]
# ---------------------------------------------------------------------------


def fig_model_choice():
    fig, ax = plt.subplots(figsize=(COL_W, 1.7))
    x = range(len(MODEL_LADDER))
    color = {"chosen": BLUE, "other": GRAY_LIGHT, "cloud": GRAY}
    vals = [m[1] for m in MODEL_LADDER]
    ax.bar(x, vals, width=0.66, color=[color[m[3]] for m in MODEL_LADDER], edgecolor="white", lw=0.8)
    for i, m in enumerate(MODEL_LADDER):
        ax.text(i, m[1] + 2.5, f"{m[1]:.0f}%", ha="center", color=TEXT, fontsize=7,
                fontweight="bold" if m[3] == "chosen" else "normal")
    ax.set_xticks(list(x))
    ax.set_xticklabels([m[0] + ("\n" + f"{m[2]:.1f} GB" if m[2] else "\n") for m in MODEL_LADDER],
                       fontsize=6.5)
    ax.set_ylabel("Replies rated good\nor excellent (%)")
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="x", length=0)
    fig.savefig(OUT / "model_choice.pdf")
    plt.close(fig)


def fig_pruned():
    fig, (a, b) = plt.subplots(1, 2, figsize=(TEXT_W, 1.5), gridspec_kw={"width_ratios": [1.0, 1.0], "wspace": 0.75})
    # (a) what the file is made of
    parts = [("MLP layers", BLUE), ("Attention", GRAY_LIGHT), ("Token embedding", BLUE_LIGHT)]
    for row, (label, *mb) in enumerate(FILE_PARTS):
        left = 0
        for (name, c), v in zip(parts, mb):
            a.barh(row, v, left=left, height=0.52, color=c, edgecolor="white", lw=1.0,
                   label=name if row == 0 else None)
            a.text(left + v / 2, row, f"{int(v + 0.5)}", ha="center", va="center", fontsize=6.5,
                   color="white" if c == BLUE else TEXT)
            left += v
    a.set_yticks([0, 1])
    a.set_yticklabels([p[0] for p in FILE_PARTS])
    a.invert_yaxis()
    a.set_xlim(0, 1000)
    a.set_xlabel("4-bit weights file (MB)")
    a.grid(axis="y", visible=False)
    a.grid(axis="x", visible=True)
    a.tick_params(axis="y", length=0)
    a.legend(frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.0), handlelength=1.1,
             columnspacing=1.0)
    # (b) quality lost against the 16-bit model
    color = {"ref": GRAY, "step": GRAY_LIGHT, "chosen": PINK}
    for row, (label, v, role) in enumerate(QUALITY_LOSS):
        b.barh(row, -v, height=0.6, color=color[role], edgecolor="white", lw=0.8)
        b.text(-v + 0.004, row, f"−{-v:.2f}", va="center", fontsize=6.5, color=TEXT,
               fontweight="bold" if role == "chosen" else "normal")
    b.set_yticks(range(len(QUALITY_LOSS)))
    b.set_yticklabels([q[0] for q in QUALITY_LOSS])
    b.invert_yaxis()
    b.set_xlim(0, 0.18)
    b.set_xticks([0, 0.05, 0.10, 0.15])
    b.set_xlabel("Judge score lost vs. the 16-bit model (0–3 scale)")
    b.grid(axis="y", visible=False)
    b.grid(axis="x", visible=True)
    b.tick_params(axis="y", length=0)
    fig.savefig(OUT / "pruned_model.pdf")
    plt.close(fig)


def fig_recall(ft_csv=None):
    """Same four panels as the first report. With ft_csv (an eval_recall.py summary.csv of
    the fine-tuned GQA-4), the GQA-4 panel gets a second line for the fine-tuned model."""
    s = base.recall(base.RECALL_SLIDING)
    k = base.recall(base.RECALL_KV)
    ctrl = [v for n, v in s.items() if n.startswith("Control")][0]
    panels = [
        ("Window-1024 (4 sinks)", s["Window-1024"], base.COLOR["Window-1024"]),
        ("Window+sys-1024", s["Window+sys-1024"], base.COLOR["Window+sys-1024"]),
        ("Window+sys-512", s["Window+sys-512"], base.COLOR["Window+sys-512"]),
        ("GQA-4 distilled", k["GQA-4 (distilled)"], GREEN),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(TEXT_W, 1.75), sharey=True)
    for ax, (name, d, c) in zip(axes, panels):
        ax.plot(BUCKETS, [s["Baseline"][b] for b in BUCKETS], color="#aaaaaa", marker="o", ms=2.8,
                markeredgecolor="white", markeredgewidth=0.5, label="GQA-8 (Baseline)")
        ax.plot(BUCKETS, [ctrl[b] for b in BUCKETS], color="#aaaaaa", lw=1.0, ls="--",
                label="No fact planted")
        ax.plot(BUCKETS, [d[b] for b in BUCKETS], color=c, lw=1.6, marker="o", ms=3.5,
                markeredgecolor="white", markeredgewidth=0.6, label=name)
        base.xaxis(ax, label=False)
        ax.set_title(name, color=TEXT)
        ax.set_ylim(-5, 108)
    handles = axes[3].lines[:2]
    if ft_csv:
        ft = base.recall(ft_csv)
        name = [n for n in ft if not n.startswith("Control")][0]
        (h,) = axes[3].plot(BUCKETS, [ft[name][b] for b in BUCKETS], color=GREEN_DARK, lw=1.6, marker="s",
                            ms=3.2, markeredgecolor="white", markeredgewidth=0.6, label="+ recall fine-tune")
        handles = handles + [h]
        axes[3].set_title("GQA-4 (+ recall fine-tune)", color=TEXT)
    axes[0].set_ylabel("Fact recalled (%)")
    # with the extra line the GQA-4 panel is full, so the key moves to the free area of panel 3
    (axes[2] if ft_csv else axes[3]).legend(handles=handles, frameon=False, loc="center right")
    fig.supxlabel("Thread length (prompt tokens)", color=TEXT2, fontsize=8, y=-0.1)
    fig.savefig(OUT / "recall.pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gqa4-ft-recall", type=Path, default=None,
                    help="summary.csv of eval_recall.py for the recall-fine-tuned GQA-4 (optional)")
    ap.add_argument("--out", type=Path, default=None, help="output folder (default: report_v2/figures)")
    args = ap.parse_args()
    if args.out:
        global OUT
        OUT = args.out.resolve()
        base.OUT = OUT
    base.main()  # baseline_breakdown, itl_vs_length, relative_4k, recall, medians.csv -> report_v2/figures
    fig_recall(args.gqa4_ft_recall)  # overwrites recall.pdf
    fig_model_choice()
    fig_pruned()
    print(OUT)


if __name__ == "__main__":
    main()
