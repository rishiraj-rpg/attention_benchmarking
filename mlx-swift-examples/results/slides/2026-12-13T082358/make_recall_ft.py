"""Slide recall figure (same style as make_slide_figures.fig_recall, GQA-8 naming) plus the
GQA-4 recall fine-tune line. Writes results/slides/<timestamp>/recall_ft.png."""
import sys
from datetime import datetime
from pathlib import Path
sys.path.insert(0, str(Path.cwd() / "python"))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import make_slide_figures as m

FT = m.R / "kv_heads/recall_mac/2026-12-12T131111/summary.csv"
out = m.R / "slides" / datetime.now().strftime("%Y-%m-%dT%H%M%S"); out.mkdir(parents=True)
s, k, ft = m.recall(m.RECALL_SLIDING), m.recall(m.RECALL_KV), m.recall(FT)
ctrl = [v for n, v in s.items() if n.startswith("Control")][0]
ftd = ft["GQA-4 (recall-FT)"]
panels = [("Window-1024 (4 sinks)", s["Window-1024"], "#6a4ce2"),
          ("Window+sys-1024", s["Window+sys-1024"], m.COLOR["Window+sys-1024"]),
          ("Window+sys-512", s["Window+sys-512"], m.COLOR["Window+sys-512"]),
          ("GQA-4 distilled", k["GQA-4 (distilled)"], m.COLOR["GQA-4 distilled"])]
fig, axes = plt.subplots(1, 4, figsize=(15, 4.4), sharey=True)
for ax, (name, d, c) in zip(axes, panels):
    ax.plot(m.BUCKETS, [s["Baseline"][b] for b in m.BUCKETS], color="#b3b3b3", lw=2, marker="o", ms=6,
            markeredgecolor="white", label="GQA-8")
    ax.plot(m.BUCKETS, [ctrl[b] for b in m.BUCKETS], color="#b3b3b3", lw=1.5, ls="--", label="No fact planted")
    ax.plot(m.BUCKETS, [d[b] for b in m.BUCKETS], color=c, lw=2.5, marker="o", ms=8,
            markeredgecolor="white", markeredgewidth=1.5, label=name)
    m.xaxis(ax); ax.set_xlabel(""); ax.set_title(name, color=m.TEXT, fontsize=13); ax.set_ylim(-5, 108)
(h,) = axes[3].plot(m.BUCKETS, [ftd[b] for b in m.BUCKETS], color="#00755e", lw=2.5, marker="s", ms=8,
                    markeredgecolor="white", markeredgewidth=1.5, label="+ recall fine-tune")
axes[3].set_title("GQA-4 (+ recall fine-tune)", color=m.TEXT, fontsize=13)
axes[0].set_ylabel("Fact recalled, greedy reply (%)")
axes[3].legend(handles=axes[2].lines[:2] + [axes[3].lines[2], h], frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.38), fontsize=10)
fig.supxlabel("Thread length (prompt tokens)", color=m.TEXT2, fontsize=13)
fig.suptitle("Recall of a fact planted early in the thread (60 threads, Mac); gray = GQA-8",
             x=0.06, ha="left", color=m.TEXT, fontsize=15)
fig.savefig(out / "recall_ft.png")
print(out / "recall_ft.png", ftd)
