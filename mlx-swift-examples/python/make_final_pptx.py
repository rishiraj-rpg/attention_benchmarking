"""Build FINAL_SLIDES.pptx from FINAL_SLIDES.md content + results/slides figures.

Needs python-pptx (not in the project venv):
  python3 -m venv /tmp/pptenv && /tmp/pptenv/bin/pip install python-pptx
  /tmp/pptenv/bin/python python/make_final_pptx.py
Speaker notes are taken verbatim from FINAL_SLIDES.md.
"""
import re
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "results/slides/2026-12-03T213221"
OUT = ROOT / "FINAL_SLIDES.pptx"
REPO = "github.com/rishiraj-rpg/attention_benchmarking"

# Palette: deep ink + the chart blue as the single accent (matches the figures).
INK = RGBColor(0x14, 0x1B, 0x2D)      # dark slides, titles
BODY = RGBColor(0x2B, 0x2F, 0x38)
MUTED = RGBColor(0x6B, 0x72, 0x80)
ACCENT = RGBColor(0x25, 0x7D, 0xE0)   # Window+sys-1024 blue in the figures
TINT = RGBColor(0xEE, 0xF4, 0xFC)     # card background
GOOD = RGBColor(0x0B, 0x7A, 0x3E)
BAD = RGBColor(0xC2, 0x3B, 0x22)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
SOFT = RGBColor(0xB8, 0xC4, 0xD9)     # muted text on dark
HEAD, BODYF = "Calibri", "Calibri"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


# ---------- helpers ----------
def notes_from_md():
    md = (ROOT / "FINAL_SLIDES.md").read_text()
    out = {}
    for block in re.split(r"\n## Slide ", md)[1:]:
        n = int(block.split(":", 1)[0])
        m = re.search(r"\*\*Speaker notes[^\n]*\*\*\s*(.*?)(?:\n---|\Z)", block, re.S)
        out[n] = m.group(1).strip().strip('"').replace('"\n', "\n") if m else ""
    return out


NOTES = notes_from_md()


def bg(slide, color):
    f = slide.background.fill
    f.solid()
    f.fore_color.rgb = color


def text(slide, x, y, w, h, paras, size=16, color=BODY, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, font=BODYF, space_after=6):
    """paras: list of str or list of [(text, {opts})] runs."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    if isinstance(paras, str):
        paras = [paras]
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        para.space_after = Pt(space_after)
        runs = p if isinstance(p, list) else [(p, {})]
        for t, o in runs:
            r = para.add_run()
            r.text = t
            r.font.name = o.get("font", font)
            r.font.size = Pt(o.get("size", size))
            r.font.bold = o.get("bold", bold)
            r.font.italic = o.get("italic", False)
            r.font.color.rgb = o.get("color", color)
    return tb


def bullets(slide, x, y, w, h, items, size=16, color=BODY, gap=8):
    paras = []
    for it in items:
        runs = it if isinstance(it, list) else [(it, {})]
        paras.append([("•  ", {"color": ACCENT, "bold": True})] + runs)
    return text(slide, x, y, w, h, paras, size=size, color=color, space_after=gap)


def card(slide, x, y, w, h, fill=TINT):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.adjustments[0] = 0.08
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.fill.background()
    s.shadow.inherit = False
    return s


def stat(slide, x, y, w, h, big, label, big_color=ACCENT, fill=TINT, label_color=BODY, big_size=36):
    card(slide, x, y, w, h, fill)
    text(slide, x + 0.25, y + 0.18, w - 0.5, 0.75, big, size=big_size, bold=True, color=big_color, font=HEAD)
    off = 0.18 + big_size / 72 * 1.25
    text(slide, x + 0.25, y + off, w - 0.5, h - off - 0.08, label, size=14, color=label_color)


def title(slide, t, sub=None):
    text(slide, 0.6, 0.4, 12.1, 0.8, t, size=34, bold=True, color=INK, font=HEAD)
    if sub:
        text(slide, 0.6, 1.15, 12.1, 0.45, sub, size=17, color=MUTED, font=BODYF)


def image(slide, name, x, y, w=None, h=None):
    p = str(FIG / name)
    kw = {}
    if w:
        kw["width"] = Inches(w)
    if h:
        kw["height"] = Inches(h)
    return slide.shapes.add_picture(p, Inches(x), Inches(y), **kw)


def table(slide, rows, x, y, w, col_w, size=13, row_h=0.36, bold_rows=(), hi_rows=()):
    nr, nc = len(rows), len(rows[0])
    t = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr)).table
    for j, cw in enumerate(col_w):
        t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            c = t.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.08)
            c.margin_top = c.margin_bottom = Inches(0.03)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid()
            if i == 0:
                c.fill.fore_color.rgb = INK
            elif i in hi_rows:
                c.fill.fore_color.rgb = TINT
            else:
                c.fill.fore_color.rgb = WHITE if i % 2 else RGBColor(0xF6, 0xF7, 0xF9)
            tf = c.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(val)
            r.font.name = BODYF
            r.font.size = Pt(size)
            r.font.bold = i == 0 or i in bold_rows
            r.font.color.rgb = WHITE if i == 0 else BODY
    return t


def footer(slide, n, src=None):
    if src:
        text(slide, 0.6, 7.0, 10.5, 0.3, src, size=10, color=MUTED)
    text(slide, 12.2, 7.0, 0.6, 0.3, str(n), size=10, color=MUTED, align=PP_ALIGN.RIGHT)


def new(n, dark=False):
    s = prs.slides.add_slide(BLANK)
    bg(s, INK if dark else WHITE)
    if n in NOTES and NOTES[n]:
        s.notes_slide.notes_text_frame.text = NOTES[n]
    return s


def arrow(slide, x, y, w=0.35, h=0.3, color=MUTED):
    a = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    a.fill.solid()
    a.fill.fore_color.rgb = color
    a.line.fill.background()


# ---------- 1. Title ----------
s = new(1, dark=True)
text(s, 0.8, 0.9, 11.5, 0.4, "E&C-ENG 690D · On-Device Deep Learning · Final presentation",
     size=16, color=SOFT)
text(s, 0.8, 1.45, 11.8, 1.8, "On-Device Reply Suggestions: Which KV-Cache Reduction Actually Helps on an iPhone?",
     size=40, bold=True, color=WHITE, font=HEAD)
text(s, 0.8, 3.35, 11.5, 0.8,
     "Three replies to a pasted chat thread, generated entirely on an iPhone 13 Pro (A15, 6 GB). No text leaves the phone.",
     size=18, color=SOFT)
for i, (big, lab) in enumerate([("18 s", "to the first word"), ("28 s", "for three replies"),
                                ("2 GB", "peak memory")]):
    x = 0.8 + i * 3.0
    card(s, x, 4.3, 2.7, 1.45, RGBColor(0x22, 0x2C, 0x45))
    text(s, x + 0.25, 4.45, 2.3, 0.7, big, size=40, bold=True, color=RGBColor(0x6A, 0xAB, 0xF1), font=HEAD)
    text(s, x + 0.25, 5.2, 2.3, 0.4, lab, size=15, color=WHITE)
text(s, 9.95, 4.55, 2.8, 1.0, ["Baseline, 4K-token thread", "Qwen3-1.7B, 4-bit"], size=15, color=SOFT)
text(s, 0.8, 6.45, 11.5, 0.4, "Abhishek Mishra  ·  Rishiraj Girmal  ·  Poojitha Singh", size=17, color=WHITE)

# ---------- 2. App and setup ----------
s = new(2)
title(s, "The app and the setup", "One screen, one model, one benchmark: every method runs in the same app on the phone")
card(s, 0.6, 1.85, 3.1, 4.95, RGBColor(0xF1, 0xF2, 0xF4))
text(s, 0.8, 3.9, 2.7, 0.9, ["App screenshot", "(paste box, 3 reply chips, stats line, method picker)"],
     size=13, color=MUTED, align=PP_ALIGN.CENTER)
steps = ["Pasted thread", "Chat template\n(thinking off)", "One prefill\n→ KV cache", "3 replies, each from\na copy of the cache"]
x0, wbox = 4.1, 1.85
for i, st in enumerate(steps):
    x = x0 + i * (wbox + 0.42)
    card(s, x, 1.9, wbox, 1.05, TINT)
    text(s, x + 0.1, 1.9, wbox - 0.2, 1.05, st, size=14, bold=True, color=INK, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE)
    if i < 3:
        arrow(s, x + wbox + 0.05, 2.28)
bullets(s, 4.1, 3.35, 8.6, 3.5, [
    [("Model: ", {"bold": True}), ("Qwen3-1.7B, 4-bit weights, fp16 KV cache. Same weights for every attention method (0.6B replies didn't make sense).", {})],
    [("Runtime: ", {"bold": True}), ("MLX Swift on the GPU. Our own copy of Qwen3.swift matches stock MLX exactly (logit difference 0); each method is an edit to it.", {})],
    [("Benchmark in the app: ", {"bold": True}), ("60 DailyDialog threads, 10 each at 128 / 256 / 512 / 1K / 2K / 4K tokens → CSV. Seeded sampling; waits for nominal thermal state (a hot phone was 25% slower).", {})],
    [("Rule: ", {"bold": True}), ("a method must physically drop keys/values. Masking computes over everything and saves nothing.", {})],
], size=16, gap=10)
footer(s, 2)

# ---------- 3. Baseline ----------
s = new(3)
title(s, "Baseline: where the time goes", "Weight reads set a floor; the cache matters only for long threads")
image(s, "baseline_breakdown.png", 0.6, 1.8, w=7.3)
stat(s, 8.4, 1.8, 4.3, 1.62, "~40 ms / token", "reading the 4-bit weights, even with an empty cache. No attention method changes this.")
stat(s, 8.4, 3.47, 4.3, 1.62, "+17 ms at 4K", "the cache's share of decode (40 → 57 ms): at most ~30% for a cache method to win")
stat(s, 8.4, 5.14, 4.3, 1.62, "470 MB KV", "at 4K tokens (~115 KB per token), about ¼ of the 2.05 GB peak")
footer(s, 3, "iPhone 13 Pro, Release, medians of 10 threads per length. Prefill = projections + MLP over every prompt token.")

# ---------- 4. Three ways ----------
s = new(4)
title(s, "Three ways to shrink the KV cache", "All three start from the same pretrained checkpoint and run in the same app on the phone")
cols = [
    ("Fewer tokens", "Sliding window + sinks", "117 MB", "−75%", "No training", "StreamingLLM (Xiao et al., 2024)"),
    ("Fewer heads", "GQA-8 → GQA-4", "235 MB", "−50%", "Pool head pairs + distillation toward GQA-8", "GQA (Ainslie et al., 2023)"),
    ("Smaller per token", "GQA → MLA latent", "132 MB", "−72%", "Conversion + layer-wise recovery", "TransMLA (Meng et al., 2025)"),
]
for i, (k, m, kv, pct, w_, prior) in enumerate(cols):
    x = 0.6 + i * 4.1
    card(s, x, 1.85, 3.8, 4.25)
    text(s, x + 0.3, 2.05, 3.2, 0.5, k, size=24, bold=True, color=INK, font=HEAD)
    text(s, x + 0.3, 2.6, 3.2, 0.4, m, size=16, color=BODY)
    text(s, x + 0.3, 3.15, 3.2, 0.8, [[(kv, {"size": 38, "bold": True, "color": ACCENT}),
                                       ("  " + pct, {"size": 20, "bold": True, "color": ACCENT})]])
    text(s, x + 0.3, 3.9, 3.2, 0.3, "KV at 4K (Baseline 470 MB)", size=12, color=MUTED)
    text(s, x + 0.3, 4.45, 3.2, 0.8, [[("Weights: ", {"bold": True}), (w_, {})]], size=14)
    text(s, x + 0.3, 5.35, 3.2, 0.6, [[("Prior work: ", {"bold": True}), (prior, {})]], size=14)
text(s, 0.6, 6.3, 12.1, 0.6,
     [[("Planned, not done: ", {"bold": True}),
       ("score-based selection (H2O) and a trained top-k indexer (DeepSeek Sparse Attention style). Future work.", {})]],
     size=15, color=MUTED)
footer(s, 4)

# ---------- 5. Sliding window ----------
s = new(5)
title(s, "Sliding window: decode stops growing with length",
      "Window+sys-1024 = last tokens + the 74-token system prompt kept as sinks, 1024 keys in total")
image(s, "itl_vs_length.png", 0.6, 1.75, w=7.4)
for i, (big, lab) in enumerate([("−24%", "time per token"), ("−11%", "total, 3 replies"), ("−24%", "peak memory")]):
    x = 8.35 + i * 1.5
    card(s, x, 1.8, 1.38, 1.3)
    text(s, x, 1.9, 1.38, 0.6, big, size=26, bold=True, color=GOOD, align=PP_ALIGN.CENTER, font=HEAD)
    text(s, x + 0.08, 2.5, 1.22, 0.55, lab, size=12, color=BODY, align=PP_ALIGN.CENTER)
text(s, 8.35, 3.2, 4.4, 0.35, "vs Baseline at 4K; equals Baseline below the budget", size=12, color=MUTED)
text(s, 8.35, 3.65, 4.4, 0.35, "Ablation: which tokens are sinks (4K)", size=15, bold=True, color=INK)
table(s, [["", "4 sinks", "System prompt"],
          ["Words per reply (Baseline 13.5)", "25.1", "10.2"],
          ["Mean KL vs Baseline", "0.55", "0.26"],
          ["Speed / memory", "same", "same"]],
      8.35, 4.05, 4.4, [2.2, 1.0, 1.2], size=12, row_h=0.36)
text(s, 8.35, 5.65, 4.4, 0.9,
     [[("Ablation: budget. ", {"bold": True}),
       ("512 vs 1024 keys: 3% faster, 6% lighter, but mean KL 0.51 vs 0.26 at 4K → we pick 1024.", {})]],
     size=14)
footer(s, 5, "Speed/memory: iPhone 13 Pro. Quality (KL, reply length): Mac, same model and code.")

# ---------- 6. Recall ----------
s = new(6)
title(s, "Hidden cost: recall of an early fact",
      "Plant a gate code / name / room number after the system prompt, ask about it in the last turn")
image(s, "recall.png", 1.42, 1.75, w=10.5)
y = 1.75 + 10.5 / 2.867 + 0.2
stat(s, 0.6, y, 3.8, 1.2, "87% → 0%", "Baseline vs all methods at 2K–4K", big_size=28)
card(s, 4.65, y, 3.95, 1.2)
text(s, 4.9, y + 0.12, 3.5, 1.0,
     [[("Window: all-or-nothing. ", {"bold": True}),
       ("Fact still in the cache → recalled 84/90. Evicted → 0/78, same as never planting it.", {})]], size=14)
card(s, 8.85, y, 3.85, 1.2)
text(s, 9.1, y + 0.12, 3.4, 1.0,
     [[("GQA-4 forgets a fact it still has: ", {"bold": True}),
       ("10% overall. KL, top-1 and the LLM judge all missed it.", {})]], size=14)
footer(s, 6, "Mac, 60 threads, greedy reply. Overall recall: Baseline 87%, Window-1024 63%, Window+sys-1024 47%, Window+sys-512 32%, GQA-4 10%, no fact 2%.")

# ---------- 7. GQA-4 ----------
s = new(7)
title(s, "Fewer heads: GQA-8 → GQA-4, rescued by distillation",
      "Averaging pairs of KV heads breaks the model; training toward the original brings it back")
table(s, [["Stage", "KL vs GQA-8", "Top-1"],
          ["Pooled (dequantize → average → 4-bit)", "10.8", "1.6%"],
          ["+ layer-wise fix", "1.35", "61%"],
          ["+ LoRA distillation (KL to GQA-8)*", "0.67", "71%"],
          ["+ long-thread distillation (final, test threads)", "0.88", "63%"]],
      0.6, 1.85, 7.2, [4.6, 1.3, 1.3], size=14, row_h=0.48, bold_rows=(4,), hi_rows=(4,))
text(s, 0.6, 4.35, 7.2, 0.3, "*validation set, 512 tokens. ~7 h on an 8 GB M1. 0/60 <think> leaks after training.",
     size=12, color=MUTED)
text(s, 0.6, 4.8, 7.2, 1.6,
     [[("Ablation: what breaks it? ", {"bold": True}),
       ("Pooling only V → KL 4.5; only K → KL 10.0. The keys are the problem.", {})]], size=16)
for i, (big, lab, col) in enumerate([("−16%", "time per token at 4K", GOOD), ("−24%", "peak memory at 4K", GOOD),
                                     ("56% vs 19%", "GPT-4o judge prefers GQA-8 vs GQA-4", BAD),
                                     ("87% → 10%", "early-fact recall", BAD)]):
    r, c = divmod(i, 2)
    x, y = 8.2 + c * 2.3, 1.85 + r * 2.0
    card(s, x, y, 2.15, 1.8)
    text(s, x + 0.15, y + 0.2, 1.85, 0.6, big, size=24 if len(big) > 6 else 30, bold=True, color=col, font=HEAD)
    text(s, x + 0.15, y + 0.9, 1.85, 0.8, lab, size=13, color=BODY)
text(s, 8.2, 5.95, 4.5, 0.8, "Only −3 to −5% at short threads. Human blind check (12 pairs) milder: 5 wins / 5 ties / 2 losses.",
     size=13, color=MUTED)
footer(s, 7, "Speed/memory: iPhone 13 Pro vs Baseline. Quality: Mac, 60 test threads.")

# ---------- 8. MLA ----------
s = new(8)
title(s, "Smaller per token: TransMLA → MLA (prior work)",
      "We reproduce TransMLA on Qwen3: merge heads → RoRoPE → FreqFold 4 → joint K/V PCA to rank 512")
bullets(s, 0.6, 1.85, 6.4, 3.2, [
    [("Cache: 576 values per token per layer instead of 2048 (−72%).", {"bold": True})],
    [("Our adaptations: ", {"bold": True}), ("Qwen3 normalizes q/k before RoPE, so the rotation runs at runtime; new matrices in 8-bit (4-bit fails: outlier dims up to 141× the median); layer-wise recovery (distillation made it worse).", {})],
    [("Ablation: ", {"bold": True}), ("no RoRoPE → KL 12.9 (garbage); RoRoPE → 1.15; final → 0.32 (validation), 0.69 on test threads.", {})],
    [("Better quality than GQA-4 (KL 0.69 vs 0.88) with a 44% smaller cache.", {})],
], size=15, gap=10)
card(s, 0.6, 5.35, 6.4, 1.45)
text(s, 0.85, 5.5, 5.9, 1.2,
     [[("Why slower: ", {"bold": True}),
       ("the absorbed form reads 3.5× less cache but does 4.5× more arithmetic per cached token, with no fused MLA kernel. At batch 1 the phone is limited by compute and weight reads, not cache size.", {})]],
     size=14)
table(s, [["iPhone, GQA-8 → MLA", "128 tokens", "4096 tokens"],
          ["KV cache", "15 → 4 MB", "470 → 132 MB"],
          ["Time per token", "+20%", "+3%"],
          ["Time to first token", "+5%", "+55%"],
          ["Total, 3 replies", "+19%", "+36%"],
          ["Peak memory", "+6%", "−1%"]],
      7.4, 1.85, 5.3, [2.3, 1.4, 1.6], size=15, row_h=0.5, bold_rows=(4,), hi_rows=(4,))
stat(s, 7.4, 5.35, 5.3, 1.45, "−72% cache, +36% time", "at 4K tokens on the phone", big_color=BAD, big_size=28)
footer(s, 8, "MLA speedups in DeepSeek come from large-batch serving + FlashMLA; neither applies to one reply at a time on a phone.")

# ---------- 9. Summary ----------
s = new(9)
title(s, "All methods side by side: cache size is not speed",
      "Change vs Baseline at 4K-token threads on the iPhone (lower is better)")
image(s, "relative_4k.png", 0.6, 1.65, w=7.9)
table(s, [["Method", "Median KL", "Recall 2–4K"],
          ["Baseline", "0", "70–90%"],
          ["Window+sys-1024", "0.24", "0%"],
          ["Window+sys-512", "0.52", "0%"],
          ["GQA-4 distilled", "0.72", "0%"],
          ["MLA (TransMLA)", "0.69*", "n/m"]],
      0.6, 5.05, 7.9, [3.3, 2.3, 2.3], size=12, row_h=0.3, hi_rows=(2,))
lessons = [
    ("Cache size ≠ speed.", "At batch 1 the phone waits on weight reads. MLA: −72% cache, +36% time."),
    ("Gains only at long threads.", "Below ~1K tokens every method is within ±5% of Baseline."),
    ("Winner: Window+sys-1024.", "Fastest, lightest, no training, closest to Baseline; forgets what's outside the window."),
    ("Test recall, not just similarity.", "GQA-4 looked fine on KL and the judge but recall fell 87% → 10%."),
]
for i, (h, b) in enumerate(lessons):
    y = 1.7 + i * 1.28
    card(s, 8.85, y, 3.85, 1.15)
    text(s, 9.05, y + 0.12, 3.5, 0.95, [[(f"{i + 1}. {h} ", {"bold": True, "color": INK}), (b, {})]], size=13)
footer(s, 9, "KL: 4K threads, Mac (*MLA: all lengths). n/m = not measured. Future: H2O / trained indexer, batched decode, energy.")

# ---------- 10. Demo ----------
s = new(10, dark=True)
text(s, 0.8, 0.6, 11.5, 0.8, "Demo", size=40, bold=True, color=WHITE, font=HEAD)
card(s, 0.8, 1.6, 8.0, 4.5, RGBColor(0x22, 0x2C, 0x45))
text(s, 0.8, 3.4, 8.0, 0.8, ["Recorded demo video (~1 min)", "Insert video here"], size=18, color=SOFT,
     align=PP_ALIGN.CENTER)
text(s, 9.3, 1.7, 3.4, 3.0, [
    [("1. ", {"bold": True, "color": WHITE}), ("Paste a long thread", {})],
    [("2. ", {"bold": True, "color": WHITE}), ("Baseline → Suggest replies → stats", {})],
    [("3. ", {"bold": True, "color": WHITE}), ("Switch to Window+sys-1024, same thread", {})],
    [("4. ", {"bold": True, "color": WHITE}), ("Faster replies, lower memory", {})],
], size=16, color=SOFT, space_after=12)
text(s, 0.8, 6.45, 11.5, 0.4, [[("Code: ", {"bold": True, "color": WHITE}), (REPO, {})]], size=16, color=SOFT)
s.notes_slide.notes_text_frame.text = (
    "Play the video. One-line intro: \"Here is the app on the phone, first with the baseline and then "
    "with the sliding window on the same long thread.\"")

prs.save(OUT)
print(OUT)
