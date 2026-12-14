"""Build FINAL_SLIDES.pptx (final presentation) from FINAL_SLIDES.md + result CSVs.

Charts are native PowerPoint charts built from the benchmark/recall CSVs (same sources as
python/make_slide_figures.py). Speaker notes are taken verbatim from FINAL_SLIDES.md.

Needs python-pptx (not in the project venv):
  python3 -m venv /tmp/pptenv && /tmp/pptenv/bin/pip install python-pptx
  /tmp/pptenv/bin/python python/make_final_pptx.py
"""
import csv
import re
import statistics
from collections import defaultdict
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_MARKER_STYLE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
OUT = ROOT / "FINAL_SLIDES_v2.pptx"
REPO = "github.com/rishiraj-rpg/attention_benchmarking"

IPHONE = {
    "Baseline": R / "sliding/bench_iphone/Baseline/2026-12-01T182728/bench_Qwen3-1.7B-4bit_baseline_2026-12-01T182728.csv",
    "Window+sys-1024": R / "sliding/bench_iphone/Window+sys-1024/2026-12-01T165209/bench_Qwen3-1.7B-4bit_window+sys-1024_2026-12-01T165209.csv",
    "Window+sys-512": R / "sliding/bench_iphone/Window+sys-512/2026-12-01T151529/bench_Qwen3-1.7B-4bit_window+sys-512_2026-12-01T151529.csv",
    "GQA-4": R / "kv_heads/bench_iphone/GQA-4-distilled-own/2026-11-29T160327/bench_Qwen3-1.7B-4bit-GQA4-distilled_baseline_2026-11-29T160327.csv",
    "MLA": R / "transmla/bench_iphone/MLA/2026-12-03T221504/bench_Qwen3-1.7B-4bit-MLA-r512_mla_2026-12-03T221504.csv",
}
RECALL_SLIDING = R / "sliding/recall_mac/2026-12-01T170802/summary.csv"
RECALL_KV = R / "kv_heads/recall_mac/2026-12-01T203535/summary.csv"
BUCKETS = [128, 256, 512, 1024, 2048, 4096]
BLABEL = ["128", "256", "512", "1K", "2K", "4K"]

# ---------- design system ----------
INK = RGBColor(0x12, 0x1A, 0x2B)
BODY = RGBColor(0x2E, 0x34, 0x40)
MUTED = RGBColor(0x6B, 0x72, 0x80)
GRID = RGBColor(0xE3, 0xE6, 0xEA)
CARD = RGBColor(0xF3, 0xF5, 0xF8)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
DARK_CARD = RGBColor(0x1F, 0x29, 0x3D)
SOFT = RGBColor(0xB4, 0xBF, 0xD1)
GOOD = RGBColor(0x12, 0x80, 0x4A)
BAD = RGBColor(0xC2, 0x41, 0x1C)
# One color per method, used on every slide (cards, charts, tables).
M = {
    "Baseline": RGBColor(0x6B, 0x72, 0x80),
    "Window+sys-1024": RGBColor(0x25, 0x7D, 0xE0),
    "Window+sys-512": RGBColor(0x8F, 0xBF, 0xF5),
    "GQA-4": RGBColor(0x00, 0xA0, 0x84),
    "MLA": RGBColor(0xE0, 0x9A, 0x00),
}
FONT = "Calibri"
SECTIONS = ["Setup", "Baseline", "Methods", "Results", "Takeaways"]

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


# ---------- data ----------
def medians(path):
    rows = defaultdict(lambda: defaultdict(list))
    with open(path) as f:
        for r in csv.DictReader(f):
            for k in ("ttft_ms", "itl_p50_ms", "total_ms", "kv_bytes", "peak_bytes"):
                rows[int(r["bucket"])][k].append(float(r[k]))
    return {b: {k: statistics.median(v) for k, v in d.items()} for b, d in rows.items()}


def recall(path):
    out = defaultdict(dict)
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["bucket"].isdigit():
                out[r["config"]][int(r["bucket"])] = 100 * float(r["recall_greedy"])
    return out


D = {n: medians(p) for n, p in IPHONE.items()}
REC = {**recall(RECALL_SLIDING), **recall(RECALL_KV)}


def pct(method, key, b=4096):
    return 100 * (D[method][b][key] / D["Baseline"][b][key] - 1)


def notes_from_md():
    md = (ROOT / "FINAL_SLIDES.md").read_text()
    out = {}
    for block in re.split(r"\n## Slide ", md)[1:]:
        n = int(block.split(":", 1)[0])
        m = re.search(r"\*\*Speaker notes[^\n]*\*\*\s*(.*?)(?:\n---|\Z)", block, re.S)
        out[n] = m.group(1).strip().strip('"') if m else ""
    return out


NOTES = notes_from_md()


# ---------- primitives ----------
def bg(slide, color):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = color


def text(slide, x, y, w, h, paras, size=16, color=BODY, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, gap=6):
    """paras: str | list of (str | list of (text, opts))."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    for i, p in enumerate([paras] if isinstance(paras, str) else paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        para.space_after = Pt(gap)
        for t, o in (p if isinstance(p, list) else [(p, {})]):
            r = para.add_run()
            r.text = t
            r.font.name = FONT
            r.font.size = Pt(o.get("size", size))
            r.font.bold = o.get("bold", bold)
            r.font.color.rgb = o.get("color", color)
    return tb


def box(slide, x, y, w, h, fill=CARD, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.fill.background()
    s.shadow.inherit = False
    return s


def dot(slide, x, y, color, d=0.2):
    box(slide, x, y, d, d, color, MSO_SHAPE.OVAL)


def chip(slide, x, y, method, size=14, color=BODY, bold=True):
    """Method name with its color dot: the deck's recurring motif."""
    dot(slide, x, y + (size / 72) * 0.28, M[method], d=size / 72 * 0.75)
    text(slide, x + size / 72 * 1.05, y, 3.5, size / 72 * 1.4, method, size=size, bold=bold, color=color)


def header(slide, section, headline):
    """Same frame on every content slide: section tracker + takeaway headline."""
    x = 0.6
    for s_ in SECTIONS:
        on = s_ == section
        t = s_.upper()
        w = len(t) * 0.105 + 0.25
        text(slide, x, 0.38, w, 0.3, t, size=11, bold=True, color=M["Window+sys-1024"] if on else GRID)
        x += w + 0.15
    text(slide, 0.6, 0.72, 12.1, 1.0, headline, size=28, bold=True, color=INK)


def footer(slide, n, src=""):
    if src:
        text(slide, 0.6, 7.02, 11.2, 0.28, src, size=10, color=MUTED)
    text(slide, 12.2, 7.02, 0.53, 0.28, str(n), size=10, color=MUTED, align=PP_ALIGN.RIGHT)


def stat(slide, x, y, w, h, big, label, color=INK, big_size=30):
    box(slide, x, y, w, h)
    text(slide, x + 0.22, y + 0.15, w - 0.44, big_size / 72 * 1.3, big, size=big_size, bold=True, color=color)
    off = 0.15 + big_size / 72 * 1.3
    text(slide, x + 0.22, y + off, w - 0.44, h - off - 0.08, label, size=13, color=BODY)


def note_card(slide, x, y, w, h, head, body, size=14):
    box(slide, x, y, w, h)
    text(slide, x + 0.22, y + 0.15, w - 0.44, h - 0.25, [[(head + " ", {"bold": True, "color": INK}), (body, {})]],
         size=size)


def table(slide, rows, x, y, w, col_w, size=13, row_h=0.38, hi=(), method_col=False):
    nr, nc = len(rows), len(rows[0])
    t = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr)).table
    for j, cw in enumerate(col_w):
        t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            c = t.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.1)
            c.margin_top = c.margin_bottom = Inches(0.02)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid()
            c.fill.fore_color.rgb = INK if i == 0 else (CARD if i in hi else WHITE)
            p = c.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            if method_col and j == 0 and i > 0 and val in M:
                r0 = p.add_run()
                r0.text = "● "
                r0.font.size = Pt(size)
                r0.font.color.rgb = M[val]
            r = p.add_run()
            r.text = str(val)
            r.font.name = FONT
            r.font.size = Pt(size)
            r.font.bold = i == 0 or i in hi
            r.font.color.rgb = WHITE if i == 0 else BODY
    return t


def style_chart(ch, legend=True, size=12, y_title=None, y_fmt=None, y_min=None, y_max=None, x_title=None):
    ch.font.name = FONT
    ch.font.size = Pt(size)
    ch.font.color.rgb = MUTED
    ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.TOP
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(size)
        ch.legend.font.color.rgb = BODY
    va, ca = ch.value_axis, ch.category_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = GRID
    va.major_gridlines.format.line.width = Pt(0.75)
    va.format.line.fill.background()
    ca.format.line.color.rgb = GRID
    va.tick_labels.font.size = Pt(size)
    ca.tick_labels.font.size = Pt(size)
    if y_fmt:
        va.tick_labels.number_format = y_fmt
        va.tick_labels.number_format_is_linked = False
    if y_min is not None:
        va.minimum_scale = y_min
    if y_max is not None:
        va.maximum_scale = y_max
    for ax, t in ((va, y_title), (ca, x_title)):
        if t:
            ax.has_title = True
            ax.axis_title.text_frame.text = t
            f = ax.axis_title.text_frame.paragraphs[0].runs[0].font
            f.size, f.bold, f.color.rgb, f.name = Pt(size), False, MUTED, FONT


def line_chart(slide, x, y, w, h, series, **kw):
    cd = CategoryChartData()
    cd.categories = BLABEL
    for name, vals in series:
        cd.add_series(name, vals)
    ch = slide.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(x), Inches(y), Inches(w), Inches(h), cd).chart
    style_chart(ch, x_title="Thread length (tokens)", **kw)
    for s_, (name, _) in zip(ch.plots[0].series, series):
        c = M.get(name, MUTED)
        s_.smooth = False
        s_.format.line.color.rgb = c
        s_.format.line.width = Pt(3 if name != "Baseline" else 2.5)
        s_.marker.style = XL_MARKER_STYLE.CIRCLE
        s_.marker.size = 8
        s_.marker.format.fill.solid()
        s_.marker.format.fill.fore_color.rgb = c
        s_.marker.format.line.color.rgb = WHITE
    return ch


def bar_chart(slide, x, y, w, h, cats, series, colors, stacked=False, labels=True, label_fmt='0',
              gap=60, overlap=None, **kw):
    cd = CategoryChartData()
    cd.categories = cats
    for name, vals in series:
        cd.add_series(name, vals)
    kind = XL_CHART_TYPE.COLUMN_STACKED if stacked else XL_CHART_TYPE.COLUMN_CLUSTERED
    ch = slide.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), cd).chart
    style_chart(ch, **kw)
    plot = ch.plots[0]
    plot.gap_width = gap
    if overlap is not None:
        plot.overlap = overlap
    for s_, c in zip(plot.series, colors):
        s_.invert_if_negative = False
        s_.format.fill.solid()
        s_.format.fill.fore_color.rgb = c
    if labels:
        plot.has_data_labels = True
        dl = plot.data_labels
        dl.number_format = label_fmt
        dl.number_format_is_linked = False
        dl.font.size = Pt(11)
        dl.font.color.rgb = BODY
        dl.position = XL_LABEL_POSITION.CENTER if stacked else XL_LABEL_POSITION.OUTSIDE_END
    return ch


def new(n, dark=False):
    s = prs.slides.add_slide(BLANK)
    bg(s, INK if dark else WHITE)
    if NOTES.get(n):
        s.notes_slide.notes_text_frame.text = NOTES[n]
    return s


# =====================================================================
# 1. Title
s = new(1, dark=True)
text(s, 0.8, 0.85, 11, 0.35, "E&C-ENG 690D  ·  ON-DEVICE DEEP LEARNING  ·  FINAL PRESENTATION", size=13, bold=True,
     color=SOFT)
text(s, 0.8, 1.35, 11.6, 1.9, "Which KV-cache reduction actually helps an LLM on an iPhone?", size=44, bold=True,
     color=WHITE)
text(s, 0.8, 3.0, 11.2, 0.9,
     "On-device reply suggestions: paste a chat thread, get three replies generated entirely on an "
     "iPhone 13 Pro. No text leaves the phone.", size=18, color=SOFT)
b = D["Baseline"][4096]
for i, (big, lab) in enumerate([(f"{b['ttft_ms'] / 1000:.0f} s", "to the first word"),
                                (f"{b['total_ms'] / 1000:.0f} s", "for three replies"),
                                (f"{b['peak_bytes'] / 1e9:.1f} GB", "peak memory")]):
    x = 0.8 + i * 2.75
    box(s, x, 4.25, 2.5, 1.4, DARK_CARD)
    text(s, x + 0.25, 4.38, 2.1, 0.75, big, size=40, bold=True, color=WHITE)
    text(s, x + 0.25, 5.12, 2.1, 0.4, lab, size=15, color=SOFT)
text(s, 9.15, 4.5, 3.5, 1.0, ["Today, for a 4K-token thread", "Qwen3-1.7B, 4-bit, full KV cache"], size=15,
     color=SOFT)
text(s, 0.8, 6.45, 11.5, 0.4, "Abhishek Mishra   ·   Rishiraj Girmal   ·   Poojitha Singh", size=17, color=WHITE)

# =====================================================================
# 2. Setup
s = new(2)
header(s, "Setup", "One app, one model, one benchmark: every method is measured the same way on the phone")
box(s, 0.6, 1.95, 3.0, 4.85, CARD)
text(s, 0.75, 3.95, 2.7, 0.9, ["App screenshot", "(paste box · 3 reply chips · stats · method picker)"], size=13,
     color=MUTED, align=PP_ALIGN.CENTER)
steps = [("1", "Paste thread"), ("2", "Chat template,\nthinking off"), ("3", "One prefill\n→ KV cache"),
         ("4", "3 replies, each from\na copy of the cache")]
for i, (k, st) in enumerate(steps):
    x = 4.0 + i * 2.2
    box(s, x, 1.95, 2.0, 1.25, CARD)
    text(s, x + 0.15, 2.03, 0.4, 0.35, k, size=14, bold=True, color=M["Window+sys-1024"])
    text(s, x + 0.15, 2.35, 1.75, 0.8, st, size=14, bold=True, color=INK)
facts = [
    ("Model", "Qwen3-1.7B, 4-bit weights, fp16 KV cache. Same weights for every method."),
    ("Runtime", "MLX Swift on the GPU. Our copy of Qwen3.swift matches stock MLX exactly (logit difference 0); each method is an edit to it."),
    ("Benchmark", "60 DailyDialog threads: 10 each at 128 / 256 / 512 / 1K / 2K / 4K tokens. Seeded sampling, CSV export."),
    ("Fair runs", "Each thread starts only at nominal thermal state (a hot phone was 25% slower). Baseline repeats agree within ~1% across days."),
    ("Rule", "A method must physically drop keys/values. Masking computes over everything and saves nothing."),
]
for i, (k, v) in enumerate(facts):
    y = 3.5 + i * 0.66
    text(s, 4.0, y, 1.5, 0.6, k, size=15, bold=True, color=INK)
    text(s, 5.5, y, 7.2, 0.62, v, size=15)
footer(s, 2, "iPhone 13 Pro (A15, 6 GB), Release build, plugged in.")

# =====================================================================
# 3. Baseline
s = new(3)
header(s, "Baseline", "Without any method, long threads are slow; the KV cache is only part of the cost")
pre = [round(D["Baseline"][k]["ttft_ms"] / 1000, 1) for k in BUCKETS]
dec = [round((D["Baseline"][k]["total_ms"] - D["Baseline"][k]["ttft_ms"]) / 1000, 1) for k in BUCKETS]
bar_chart(s, 0.5, 1.85, 7.7, 5.0, BLABEL, [("Prefill (to first token)", pre), ("Decode 3 × 60 tokens", dec)],
          [RGBColor(0x3A, 0x44, 0x57), RGBColor(0xC5, 0xCB, 0xD5)], stacked=True, label_fmt='0.0', gap=55,
          overlap=100, y_title="Seconds (median)", x_title="Thread length (tokens)")
it128, it4k = D["Baseline"][128]["itl_p50_ms"], D["Baseline"][4096]["itl_p50_ms"]
stat(s, 8.55, 1.95, 4.2, 1.5, f"~{it128:.0f} ms / token", "reading 1 GB of 4-bit weights, even with a tiny cache. No method changes it.")
stat(s, 8.55, 3.6, 4.2, 1.5, f"+{it4k - it128:.0f} ms at 4K", f"attention over the cache ({it128:.0f} → {it4k:.0f} ms): the most a KV method can win (~30%)")
stat(s, 8.55, 5.25, 4.2, 1.5, f"{D['Baseline'][4096]['kv_bytes'] / 1e6:.0f} MB KV cache",
     "at 4K tokens (~115 KB / token), a quarter of peak memory")
footer(s, 3, "Medians of 10 threads per length. Prefill is mostly projections + MLP over every prompt token.")

# =====================================================================
# 4. Methods
s = new(4)
header(s, "Methods", "Three ways to shrink the KV cache, all from the same pretrained checkpoint")
cols = [
    ("Window+sys-1024", "Fewer tokens", "Sliding window + sinks", "Keep the system prompt + the latest tokens (1024 keys)",
     "No training", "StreamingLLM (Xiao et al., 2024)"),
    ("GQA-4", "Fewer heads", "GQA-8 → GQA-4", "Average pairs of KV heads: 8 → 4",
     "Pooling + distillation toward GQA-8", "GQA (Ainslie et al., 2023)"),
    ("MLA", "Smaller per token", "GQA → latent attention", "Compress each token to a 576-value latent",
     "Conversion + layer-wise recovery", "TransMLA (Meng et al., 2025)"),
]
for i, (m, k, name, what, train, prior) in enumerate(cols):
    x = 0.6 + i * 4.1
    box(s, x, 1.95, 3.85, 4.75)
    dot(s, x + 0.3, 2.22, M[m], d=0.3)
    text(s, x + 0.75, 2.13, 3.0, 0.5, k, size=22, bold=True, color=INK)
    text(s, x + 0.3, 2.72, 3.3, 0.35, name, size=15, bold=True, color=M[m])
    text(s, x + 0.3, 3.12, 3.3, 0.7, what, size=14)
    kv = D[m][4096]["kv_bytes"] / 1e6
    text(s, x + 0.3, 3.9, 3.3, 0.75, [[(f"{kv:.0f} MB", {"size": 36, "bold": True, "color": INK}),
                                       (f"   {pct(m, 'kv_bytes'):+.0f}%", {"size": 20, "bold": True, "color": M[m]})]])
    text(s, x + 0.3, 4.62, 3.3, 0.3, "KV cache at 4K tokens (Baseline 470 MB)", size=12, color=MUTED)
    text(s, x + 0.3, 5.1, 3.3, 0.6, [[("Weights: ", {"bold": True}), (train, {})]], size=14)
    text(s, x + 0.3, 5.75, 3.3, 0.6, [[("Prior work: ", {"bold": True}), (prior, {})]], size=14)
footer(s, 4, "Planned, not done: score-based selection (H2O) and a trained top-k indexer. Future work.")

# =====================================================================
# 5. Sliding window
s = new(5)
header(s, "Results", "Fewer tokens: with a sliding window, decode time stops growing with thread length")
line_chart(s, 0.5, 1.85, 7.7, 5.0,
           [(n, [round(D[n][k]["itl_p50_ms"], 1) for k in BUCKETS]) for n in ("Baseline", "Window+sys-1024", "Window+sys-512")],
           y_title="Time per token, median (ms)", y_fmt='0', y_min=35, y_max=60)
chip(s, 8.55, 1.95, "Window+sys-1024", size=15)
for i, (k, lab) in enumerate([("itl_p50_ms", "time per token"), ("total_ms", "total, 3 replies"),
                              ("peak_bytes", "peak memory")]):
    x = 8.55 + i * 1.43
    box(s, x, 2.4, 1.33, 1.25)
    text(s, x, 2.5, 1.33, 0.55, f"{pct('Window+sys-1024', k):+.0f}%", size=26, bold=True, color=GOOD,
         align=PP_ALIGN.CENTER)
    text(s, x + 0.05, 3.05, 1.23, 0.55, lab, size=12, align=PP_ALIGN.CENTER)
text(s, 8.55, 3.75, 4.2, 0.3, "at 4K vs Baseline; equals Baseline below the budget", size=12, color=MUTED)
text(s, 8.55, 4.2, 4.2, 0.35, "Ablation: what to keep as sinks (4K threads)", size=14, bold=True, color=INK)
table(s, [["", "4 tokens", "System prompt"],
          ["Words / reply (Baseline 13.5)", "25.1", "10.2"],
          ["Mean KL vs Baseline", "0.55", "0.26"]],
      8.55, 4.6, 4.2, [2.2, 0.9, 1.1], size=12, row_h=0.36, hi=(2,))
text(s, 8.55, 5.85, 4.2, 0.9, [[("Ablation: budget. ", {"bold": True, "color": INK}),
                                ("512 keys is 3% faster than 1024 but mean KL 0.51 vs 0.26 → we use 1024.", {})]],
     size=13)
footer(s, 5, "Speed/memory: iPhone. KL and reply length: Mac, same model and code.")

# =====================================================================
# 6. GQA-4
s = new(6)
header(s, "Results", "Fewer heads: pooling breaks the model, distillation brings it back, the phone gains less")
bar_chart(s, 0.5, 1.85, 7.7, 5.0, ["Pooled", "+ layer-wise", "+ distillation*", "+ long-thread\ndistillation"],
          [("KL vs GQA-8", [10.8, 1.35, 0.67, 0.88])], [M["GQA-4"]], legend=False, label_fmt='0.00', gap=70,
          y_title="KL divergence vs GQA-8 (lower = closer)", y_fmt='0', y_min=0, y_max=12)
text(s, 0.7, 6.55, 7.4, 0.3, "*validation set, 512 tokens; last bar = 60 test threads. ~7 h on an 8 GB M1.",
     size=11, color=MUTED)
chip(s, 8.55, 1.95, "GQA-4", size=15)
cards = [(f"{pct('GQA-4', 'itl_p50_ms'):+.0f}%", "time per token at 4K", GOOD),
         (f"{pct('GQA-4', 'peak_bytes'):+.0f}%", "peak memory at 4K", GOOD),
         ("−3 to −5%", "speed at short threads", MUTED),
         ("56% vs 19%", "GPT-4o judge prefers GQA-8 vs GQA-4", BAD)]
for i, (big, lab, col) in enumerate(cards):
    r_, c_ = divmod(i, 2)
    x, y = 8.55 + c_ * 2.15, 2.4 + r_ * 1.6
    box(s, x, y, 2.05, 1.45)
    text(s, x + 0.18, y + 0.15, 1.8, 0.55, big, size=24, bold=True, color=col)
    text(s, x + 0.18, y + 0.72, 1.8, 0.7, lab, size=12)
note_card(s, 8.55, 5.65, 4.2, 1.15, "Ablation:", "pooling only V → KL 4.5, only K → 10.0. The keys are what breaks.", size=13)
footer(s, 6, "Speed/memory: iPhone vs Baseline. Quality: Mac. Human blind check (12 pairs) milder: 5 wins / 5 ties / 2 losses.")

# =====================================================================
# 7. MLA
s = new(7)
header(s, "Results", "Smaller tokens: MLA cuts the cache by 72% and is slower on the phone at every length")
kv_c = [round(pct("MLA", "kv_bytes", k)) for k in BUCKETS]
tot_c = [round(pct("MLA", "total_ms", k)) for k in BUCKETS]
bar_chart(s, 0.5, 1.85, 7.7, 5.0, BLABEL, [("KV cache", kv_c), ("Total time, 3 replies", tot_c)],
          [RGBColor(0xF2, 0xC9, 0x6B), M["MLA"]], label_fmt='+0"%";-0"%"', gap=60, overlap=-10,
          y_title="Change vs Baseline (%)", y_fmt='+0;-0;0', y_min=-90, y_max=50, x_title="Thread length (tokens)")
chip(s, 8.55, 1.95, "MLA", size=15)
text(s, 8.55, 2.4, 4.2, 0.35, "We reproduce TransMLA on Qwen3", size=14, bold=True, color=INK)
text(s, 8.55, 2.75, 4.2, 0.65, "merge heads → RoRoPE → FreqFold 4 → joint K/V PCA to rank 512", size=13)
table(s, [["Ablation (validation)", "KL vs GQA-8"],
          ["Partial RoPE, no RoRoPE", "12.9"],
          ["+ RoRoPE (FreqFold 4)", "1.15"],
          ["+ PCA, 8-bit, layer-wise recovery", "0.32"]],
      8.55, 3.45, 4.2, [3.0, 1.2], size=12, row_h=0.34, hi=(3,))
note_card(s, 8.55, 4.95, 4.2, 1.85, "Why slower:",
          "it reads 3.5× less cache but does 4.5× more arithmetic per cached token, with no fused kernel. "
          "One reply at a time, the phone is bound by compute and weight reads.", size=13)
footer(s, 7, "Adaptations: q/k-norm before RoPE → rotation at runtime; 8-bit new matrices (4-bit fails on outlier dims). Test-thread KL 0.69 (GQA-4: 0.88).")

# =====================================================================
# 8. Recall
s = new(8)
header(s, "Results", "The hidden cost: every method forgets a fact from early in a long thread")
rec_series = [("Baseline", REC["Baseline"]), ("Window+sys-1024", REC["Window+sys-1024"]),
              ("GQA-4", REC["GQA-4 (distilled)"])]
bar_chart(s, 0.5, 1.85, 7.7, 5.0, BLABEL, [(n, [d[k] for k in BUCKETS]) for n, d in rec_series],
          [M[n] for n, _ in rec_series], label_fmt='0', gap=50, overlap=-5,
          y_title="Fact recalled, greedy reply (%)", y_fmt='0', y_min=0, y_max=110, x_title="Thread length (tokens)")
text(s, 8.55, 1.95, 4.2, 0.9, "Test: plant a gate code / name / room number after the system prompt; ask about it "
     "in the last turn. 60 threads.", size=13, color=MUTED)
stat(s, 8.55, 2.95, 4.2, 1.2, "87% → 0%", "Baseline vs every method at 2K–4K tokens", color=BAD, big_size=28)
note_card(s, 8.55, 4.3, 4.2, 1.15, "Window: all-or-nothing.",
          "Fact still in the cache → recalled 84/90. Evicted → 0/78.", size=13)
note_card(s, 8.55, 5.6, 4.2, 1.2, "GQA-4 forgets what it still has:",
          "10% overall. KL and the LLM judge missed it.", size=13)
footer(s, 8, "Mac, same model and code. Overall recall: Baseline 87%, Window+sys-1024 47%, GQA-4 10%, no fact planted 2%. MLA not measured.")

# =====================================================================
# 9. Summary
s = new(9)
header(s, "Takeaways", "Cache size is not speed: on the phone, the sliding window wins")
methods = ["Window+sys-1024", "GQA-4", "MLA"]
cats = ["KV cache", "Time per token", "Total, 3 replies", "Peak memory"]
keys = ["kv_bytes", "itl_p50_ms", "total_ms", "peak_bytes"]
bar_chart(s, 0.5, 1.85, 7.7, 3.75, cats, [(m, [round(pct(m, k)) for k in keys]) for m in methods],
          [M[m] for m in methods], label_fmt='+0"%";-0"%"', gap=60, overlap=-5,
          y_title="Change vs Baseline at 4K (%)", y_fmt='+0;-0;0', y_min=-90, y_max=50)
table(s, [["Method", "Median KL (4K)", "Recall 2–4K", "Training"],
          ["Baseline", "0", "70–90%", "none"],
          ["Window+sys-1024", "0.24", "0%", "none"],
          ["GQA-4", "0.72", "0%", "~7 h"],
          ["MLA", "0.69*", "not measured", "layer-wise"]],
      0.6, 5.65, 7.5, [2.4, 1.7, 1.7, 1.7], size=11, row_h=0.26, hi=(2,), method_col=True)
lessons = [
    ("Cache size ≠ speed.", "One reply at a time, the phone waits on weight reads. MLA: −72% cache, +36% time."),
    ("Gains only for long threads.", "Below ~1K tokens every method is within ±5% of Baseline."),
    ("Winner: Window+sys-1024.", "Fastest, lightest, no training, closest replies; forgets what's outside the window."),
    ("Test recall, not just similarity.", "GQA-4 looked fine on KL and the judge; recall fell 87% → 10%."),
]
for i, (h, b_) in enumerate(lessons):
    y = 1.95 + i * 1.22
    box(s, 8.55, y, 4.2, 1.1)
    text(s, 8.72, y + 0.13, 0.4, 0.4, str(i + 1), size=22, bold=True, color=M["Window+sys-1024"])
    text(s, 9.15, y + 0.13, 3.45, 0.9, [[(h + " ", {"bold": True, "color": INK}), (b_, {})]], size=13)
footer(s, 9, "*MLA KL over all lengths. Next: H2O / trained indexer to keep early facts; batched 3-reply decode; energy (no per-app power API on iOS).")

# =====================================================================
# 10. Demo
s = new(10, dark=True)
text(s, 0.8, 0.6, 11.5, 0.8, "Demo", size=40, bold=True, color=WHITE)
box(s, 0.8, 1.6, 8.0, 4.5, DARK_CARD)
text(s, 0.8, 3.45, 8.0, 0.8, ["Recorded demo video (~1 min)", "insert video here"], size=18, color=SOFT,
     align=PP_ALIGN.CENTER)
for i, st in enumerate(["Paste a long thread", "Baseline → Suggest replies", "Switch to Window+sys-1024",
                        "Same thread: faster, lighter"]):
    y = 1.75 + i * 0.85
    text(s, 9.3, y, 0.5, 0.5, str(i + 1), size=22, bold=True, color=RGBColor(0x6A, 0xAB, 0xF1))
    text(s, 9.8, y + 0.05, 3.0, 0.7, st, size=16, color=WHITE)
text(s, 0.8, 6.45, 11.5, 0.4, [[("Code  ", {"bold": True, "color": WHITE}), (REPO, {})]], size=16, color=SOFT)

prs.save(OUT)
print(OUT)
