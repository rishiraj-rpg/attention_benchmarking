"""Build FINAL_PRESENTATION.pptx: final talk mapped onto the 690OD project rubric.

Same visual style as FINAL_SLIDES.pptx (make_final_pptx.py), extended to cover every rubric item:
implementation/device integration, compression techniques (incl. the pruned SFT model), novelty +
prior-work comparison, speed/resources, accuracy after deployment, ablations, demo/deliverables.
Figures: results/slides/2026-12-06T160811 (python/make_slide_figures.py). Speaker notes are inline.

Needs python-pptx (not in the project venv):
  python3 -m venv /tmp/pptenv && /tmp/pptenv/bin/pip install python-pptx
  /tmp/pptenv/bin/python python/make_final_presentation.py
"""
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "results/slides/2026-12-06T160811"
OUT = ROOT / "FINAL_PRESENTATION.pptx"
REPO = "github.com/rishiraj-rpg/attention_benchmarking"

INK = RGBColor(0x14, 0x1B, 0x2D)
BODY = RGBColor(0x2B, 0x2F, 0x38)
MUTED = RGBColor(0x6B, 0x72, 0x80)
ACCENT = RGBColor(0x25, 0x7D, 0xE0)
TINT = RGBColor(0xEE, 0xF4, 0xFC)
GOOD = RGBColor(0x0B, 0x7A, 0x3E)
BAD = RGBColor(0xC2, 0x3B, 0x22)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
SOFT = RGBColor(0xB8, 0xC4, 0xD9)
DARK_CARD = RGBColor(0x22, 0x2C, 0x45)
LIGHT_BLUE = RGBColor(0x6A, 0xAB, 0xF1)
FONT = "Calibri"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
N = [0]


# ---------- helpers (same style as make_final_pptx.py) ----------
def text(slide, x, y, w, h, paras, size=16, color=BODY, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, space_after=6):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    for i, p in enumerate([paras] if isinstance(paras, str) else paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        para.space_after = Pt(space_after)
        for t, o in (p if isinstance(p, list) else [(p, {})]):
            r = para.add_run()
            r.text = t
            r.font.name = FONT
            r.font.size = Pt(o.get("size", size))
            r.font.bold = o.get("bold", bold)
            r.font.color.rgb = o.get("color", color)
    return tb


def bullets(slide, x, y, w, h, items, size=16, gap=8):
    paras = [[("•  ", {"color": ACCENT, "bold": True})] + (it if isinstance(it, list) else [(it, {})])
             for it in items]
    return text(slide, x, y, w, h, paras, size=size, space_after=gap)


def card(slide, x, y, w, h, fill=TINT):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.adjustments[0] = 0.08
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.fill.background()
    s.shadow.inherit = False
    return s


def stat(slide, x, y, w, h, big, label, big_color=ACCENT, big_size=32):
    card(slide, x, y, w, h)
    text(slide, x + 0.25, y + 0.16, w - 0.5, big_size / 72 * 1.3, big, size=big_size, bold=True, color=big_color)
    off = 0.16 + big_size / 72 * 1.3
    text(slide, x + 0.25, y + off, w - 0.5, h - off - 0.08, label, size=14)


def title(slide, t, sub=None, rubric=None):
    text(slide, 0.6, 0.4, 10.0 if rubric else 12.1, 0.8, t, size=32, bold=True, color=INK)
    if sub:
        text(slide, 0.6, 1.1, 12.1, 0.45, sub, size=16, color=MUTED)
    if rubric:  # small tag: which rubric section this slide answers
        card(slide, 10.75, 0.48, 1.98, 0.42, TINT)
        text(slide, 10.75, 0.48, 1.98, 0.42, rubric, size=11, bold=True, color=ACCENT, align=PP_ALIGN.CENTER,
             anchor=MSO_ANCHOR.MIDDLE)


def image(slide, name, x, y, w):
    return slide.shapes.add_picture(str(FIG / name), Inches(x), Inches(y), width=Inches(w))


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
            c.fill.fore_color.rgb = (INK if i == 0 else TINT if i in hi_rows
                                     else WHITE if i % 2 else RGBColor(0xF6, 0xF7, 0xF9))
            c.text_frame.word_wrap = True
            p = c.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(val)
            r.font.name = FONT
            r.font.size = Pt(size)
            r.font.bold = i == 0 or i in bold_rows
            r.font.color.rgb = WHITE if i == 0 else BODY
    return t


def arrow(slide, x, y, w=0.32, h=0.28):
    a = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    a.fill.solid()
    a.fill.fore_color.rgb = MUTED
    a.line.fill.background()


def new(notes, dark=False, src=None):
    N[0] += 1
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = INK if dark else WHITE
    s.notes_slide.notes_text_frame.text = notes
    if not dark:
        if src:
            text(s, 0.6, 7.02, 11.0, 0.3, src, size=10, color=MUTED)
        text(s, 12.2, 7.02, 0.53, 0.3, str(N[0]), size=10, color=MUTED, align=PP_ALIGN.RIGHT)
    return s


# =====================================================================
# 1. Title
s = new("We built an app that suggests replies to a chat thread with a model running entirely on an iPhone. The problem is long threads: 18 seconds to the first word, 28 for three replies, 2 gigabytes of memory. Our question: which compression technique actually makes this faster and lighter on a real phone, and at what quality cost?", dark=True)
text(s, 0.8, 0.9, 11.5, 0.4, "E&C-ENG 690D · On-Device Deep Learning · Final presentation", size=16, color=SOFT)
text(s, 0.8, 1.45, 11.8, 1.8, "On-Device Reply Suggestions: Which KV-Cache Reduction Actually Helps on an iPhone?",
     size=40, bold=True, color=WHITE)
text(s, 0.8, 3.35, 11.5, 0.8, "Three replies to a pasted chat thread, generated entirely on an iPhone 13 Pro "
     "(A15, 6 GB). No text leaves the phone.", size=18, color=SOFT)
for i, (big, lab) in enumerate([("18 s", "to the first word"), ("28 s", "for three replies"),
                                ("2 GB", "peak memory")]):
    x = 0.8 + i * 3.0
    card(s, x, 4.3, 2.7, 1.45, DARK_CARD)
    text(s, x + 0.25, 4.45, 2.3, 0.7, big, size=40, bold=True, color=LIGHT_BLUE)
    text(s, x + 0.25, 5.2, 2.3, 0.4, lab, size=15, color=WHITE)
text(s, 9.95, 4.55, 2.8, 1.0, ["Baseline, 4K-token thread", "Qwen3-1.7B, 4-bit"], size=15, color=SOFT)
text(s, 0.8, 6.45, 11.5, 0.4, "Abhishek Mishra  ·  Rishiraj Girmal  ·  Poojitha Singh", size=17, color=WHITE)

# =====================================================================
# 2. Problem, contributions, prior work
s = new("Our contribution is a measured comparison on a real phone, not a new algorithm. We apply four compression techniques to the same model and run them all in one iPhone app: three shrink the attention cache in different ways, one prunes weights. We add three things of our own: the system prompt kept as attention sinks, TransMLA ported to Qwen3 and the phone, and a recall test that exposes a failure the usual metrics miss. We compare against StreamingLLM, GQA head pooling and TransMLA.",
        src="Model: Qwen3-1.7B, 4-bit weights. Workload: 60 DailyDialog test threads, 10 each at 128 to 4K tokens.")
title(s, "Our contribution", "A measured comparison of compression techniques for an LLM on a real phone",
      rubric="NOVELTY")
contribs = [
    ("Four techniques, one model, one phone.",
     "Sliding window, KV-head reduction + distillation, MLA conversion and a pruned SFT model, all on "
     "Qwen3-1.7B 4-bit, in one iPhone app, on the same 60 conversations."),
    ("Window+sys:", "keep the whole 74-token system prompt as attention sinks instead of StreamingLLM's 4 "
     "tokens. Fixes reply length at no cost."),
    ("TransMLA on Qwen3 and on the iPhone:", "adapted to Qwen3's q/k-norm before RoPE; MLA attention "
     "written in MLX Swift and run on the phone."),
    ("Planted-fact recall test:", "shows long-range memory loss that KL, top-1 and an LLM judge all miss."),
]
for i, (h, b) in enumerate(contribs):
    y = 1.85 + i * 1.12
    text(s, 0.6, y, 0.5, 0.5, str(i + 1), size=30, bold=True, color=ACCENT)
    text(s, 1.2, y + 0.05, 6.6, 1.0, [[(h + " ", {"bold": True, "color": INK}), (b, {})]], size=15)
card(s, 8.3, 1.85, 4.43, 4.45)
text(s, 8.55, 2.0, 4.0, 0.45, "Prior methods we reproduce", size=18, bold=True, color=INK)
for i, (m, ref) in enumerate([("StreamingLLM", "attention sinks + sliding window (Xiao et al., ICLR 2024)"),
                              ("GQA", "pooling KV heads + uptraining (Ainslie et al., EMNLP 2023)"),
                              ("TransMLA", "GQA → multi-head latent attention (Meng et al., 2025)")]):
    y = 2.6 + i * 1.15
    text(s, 8.55, y, 4.0, 1.05, [[(m, {"bold": True, "color": ACCENT, "size": 16})], [(ref, {})]], size=14,
         space_after=2)
text(s, 8.55, 5.95, 4.0, 0.3, "Baseline: the model's own full attention", size=13, color=MUTED)

# =====================================================================
# 3. System + device integration
s = new("The app has one screen: paste a thread, get three replies with live stats, and pick a method. The model runs with MLX Swift on the phone's GPU. The thread is processed once, and each reply is sampled from its own copy of that cache. We copied the model code into the app and verified on the phone that it matches the library exactly, so every method is an edit to one file. We also handle the phone's failure modes: we wait for a cool phone before each run, decode replies one at a time because batching corrupted them, and strip stray thinking tags.",
        src="iPhone 13 Pro (A15 GPU, 6 GB), Release build, plugged in. Code: Applications/LLMEval (Swift), python/ (Mac experiments).")
title(s, "System and device integration", "One-screen iOS app; every method runs in it on the phone",
      rubric="IMPLEMENTATION")
card(s, 0.6, 1.8, 2.9, 4.95, RGBColor(0xF1, 0xF2, 0xF4))
text(s, 0.75, 3.85, 2.6, 0.9, ["App screenshot", "(paste box, 3 reply chips, stats line, pickers)"], size=13,
     color=MUTED, align=PP_ALIGN.CENTER)
steps = ["Pasted thread", "Chat template\n(thinking off)", "Prefill once\n(512-token chunks)",
         "3 replies from\ncopies of the cache"]
for i, st in enumerate(steps):
    x = 3.85 + i * 2.27
    card(s, x, 1.85, 1.9, 1.0)
    text(s, x + 0.08, 1.85, 1.74, 1.0, st, size=13, bold=True, color=INK, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE)
    if i < 3:
        arrow(s, x + 1.93, 2.21)
text(s, 3.85, 3.1, 4.3, 0.35, "Designed for the device", size=16, bold=True, color=INK)
bullets(s, 3.85, 3.5, 4.3, 3.3, [
    "Qwen3-1.7B, 4-bit weights (968 MB), fp16 KV cache",
    "MLX Swift on the A15 GPU (Metal)",
    "One prefill shared by all 3 replies",
    "Own model code = stock MLX on the phone: Δlogit 0, 180/180 replies identical",
], size=14, gap=6)
text(s, 8.5, 3.1, 4.25, 0.35, "Error handling on the phone", size=16, bold=True, color=INK)
bullets(s, 8.5, 3.5, 4.25, 3.3, [
    "Thermal: wait for nominal state before each run (hot phone: 25% slower)",
    "Batched 3-reply decode corrupted replies 2–3 → decode one at a time",
    "Stray </think> tags stripped from the shown reply",
    "Seeded sampler: identical replies across runs",
], size=14, gap=6)

# =====================================================================
# 4. Baseline profile
s = new("Here is the baseline on the phone: about 8 seconds for three replies on short threads, 28 on long ones. Two numbers set the limits. One token costs about 40 milliseconds even with an almost empty cache; that's reading the weights, and no attention method changes it. At 4K it rises to 57, so a cache method can win at most about 30% of decode. And the cache reaches 470 megabytes at 4K, a quarter of peak memory.",
        src="Medians of 10 threads per length. Prefill = projections + MLP over every prompt token, so cache methods barely change it.")
title(s, "Baseline: where the time and memory go", "Weight reads set a floor; the KV cache matters for long threads",
      rubric="SPEED · MEMORY")
image(s, "baseline_breakdown.png", 0.6, 1.75, w=7.3)
stat(s, 8.4, 1.75, 4.33, 1.25, "40 → 57 ms / token", "decode at 128 → 4K tokens (24 → 17 tok/s)", big_size=26)
stat(s, 8.4, 3.12, 4.33, 1.25, "~40 ms floor", "reading the weights; a cache method can win ≤ ~30%", big_size=26)
stat(s, 8.4, 4.49, 4.33, 1.25, "470 MB KV cache", "at 4K tokens (115 KB / token)", big_size=26)
stat(s, 8.4, 5.86, 4.33, 1.0, "2.05 GB peak", "", big_size=26)

# =====================================================================
# 5. Techniques
s = new("These are the four techniques, all on top of 4-bit weights. Three shrink the KV cache along "
        "different axes: keep fewer tokens with a sliding window, keep fewer heads by merging Qwen's 8 "
        "key-value heads into 4 and recovering with distillation, or make each token's entry smaller by "
        "converting to latent attention. The fourth works on the weights instead: a model fine-tuned for "
        "replies with 9% of its MLP neurons pruned. Score-based and trained token selection were planned "
        "and are future work.",
        src="All on Qwen3-1.7B with 4-bit weights. Planned, not done: H2O score-based eviction and a trained top-k indexer.")
title(s, "Compression techniques applied", "Three ways to shrink the KV cache + one way to shrink the weights",
      rubric="OPTIMIZATION")
cols = [
    ("Fewer tokens", "Sliding window + sinks", "117 MB KV", "No training", "StreamingLLM"),
    ("Fewer heads", "GQA-8 → GQA-4", "235 MB KV", "Pooling + distillation", "GQA"),
    ("Smaller per token", "GQA → MLA latent", "132 MB KV", "Conversion + layer-wise recovery", "TransMLA"),
    ("Fewer weights", "Pruned SFT model", "817 MB weights", "SFT + 9.4% MLP pruning + vocab trim", "(weights: 968 MB)"),
]
for i, (k, m, big, how, ref) in enumerate(cols):
    x = 0.6 + i * 3.07
    card(s, x, 1.8, 2.87, 4.6)
    text(s, x + 0.25, 2.0, 2.4, 0.5, k, size=21, bold=True, color=INK)
    text(s, x + 0.25, 2.5, 2.4, 0.4, m, size=15)
    text(s, x + 0.25, 3.15, 2.4, 0.6, big, size=26, bold=True, color=ACCENT)
    text(s, x + 0.25, 3.75, 2.4, 0.3, "at 4K (Baseline 470 MB KV)" if i < 3 else "Baseline 968 MB", size=12,
         color=MUTED)
    text(s, x + 0.25, 4.35, 2.4, 0.9, [[("How: ", {"bold": True}), (how, {})]], size=14)
    text(s, x + 0.25, 5.4, 2.4, 0.8, [[("Prior work: ", {"bold": True}), (ref, {})]] if i < 3 else
         [[("Same attention ", {"bold": True}), ("(GQA-8, full cache)", {})]], size=14)

# =====================================================================
# 6. Sliding window
s = new("The sliding window gives the clearest win. Decode time stops growing with thread length: about 42 milliseconds per token while the baseline climbs to 57. At 4K tokens that's 24% faster per token, 11% less total time and a quarter less peak memory. Two ablations: with StreamingLLM's 4 sink tokens our system prompt is evicted and replies double in length; keeping the whole system prompt fixes this at the same speed. And 512 keys is only 3% faster than 1024 but clearly worse, so we use 1024.",
        src="Speed/memory: iPhone 13 Pro. KL, reply length: Mac, same model and code.")
title(s, "Fewer tokens: sliding window + sinks", "Decode time stops growing with thread length",
      rubric="RESULTS")
image(s, "itl_vs_length.png", 0.6, 1.7, w=7.4)
for i, (big, lab) in enumerate([("−24%", "time per token"), ("−11%", "total, 3 replies"), ("−24%", "peak memory")]):
    x = 8.35 + i * 1.48
    card(s, x, 1.75, 1.38, 1.3)
    text(s, x, 1.85, 1.38, 0.6, big, size=26, bold=True, color=GOOD, align=PP_ALIGN.CENTER)
    text(s, x + 0.08, 2.45, 1.22, 0.55, lab, size=12, align=PP_ALIGN.CENTER)
text(s, 8.35, 3.15, 4.4, 0.35, "Window+sys-1024 vs Baseline at 4K tokens", size=12, color=MUTED)
text(s, 8.35, 3.6, 4.4, 0.35, "Ablation: which tokens are sinks (4K)", size=15, bold=True, color=INK)
table(s, [["", "4 tokens", "System prompt"],
          ["Words / reply (Baseline 13.5)", "25.1", "10.2"],
          ["Mean KL vs Baseline", "0.55", "0.26"],
          ["Speed / memory", "same", "same"]],
      8.35, 4.0, 4.4, [2.2, 1.0, 1.2], size=12, row_h=0.36)
text(s, 8.35, 5.6, 4.4, 1.0, [[("Ablation: budget. ", {"bold": True}),
                               ("512 vs 1024 keys: 3% faster, but mean KL 0.51 vs 0.26 → we use 1024.", {})]],
     size=14)

# =====================================================================
# 7. GQA-4
s = new("Next, fewer heads. Simply averaging pairs of key-value heads destroys the model, and an ablation shows the keys are what breaks. Distillation toward the original model, first per layer, then with LoRA on long threads, brings it back to fluent replies. On the phone at 4K it's 16% faster per token with a quarter less peak memory, but only 3 to 5% at short threads, and an LLM judge prefers the original about three times as often.",
        src="Speed/memory: iPhone vs Baseline. Quality: Mac, 60 test threads. Human blind check (12 pairs): 5 wins / 5 ties / 2 losses.")
title(s, "Fewer heads: GQA-4, rescued by distillation",
      "Averaging pairs of KV heads breaks the model; training toward the original brings it back",
      rubric="RESULTS")
table(s, [["Stage (knowledge distillation)", "KL vs GQA-8", "Top-1"],
          ["Pooled (dequantize → average → 4-bit)", "10.8", "1.6%"],
          ["+ layer-wise fix (MSE to GQA-8)", "1.35", "61%"],
          ["+ LoRA distillation (KL to GQA-8)*", "0.67", "71%"],
          ["+ long-thread distillation (final, test set)", "0.88", "63%"]],
      0.6, 1.85, 7.2, [4.6, 1.3, 1.3], size=14, row_h=0.48, bold_rows=(4,), hi_rows=(4,))
text(s, 0.6, 4.35, 7.2, 0.3, "*validation set, 512 tokens. ~7 h on an 8 GB M1 Mac. 0/60 <think> leaks.",
     size=12, color=MUTED)
text(s, 0.6, 4.85, 7.2, 1.5, [[("Ablation: what breaks it? ", {"bold": True}),
                               ("Pooling only V → KL 4.5; only K → KL 10.0. The keys are the problem.", {})]],
     size=16)
for i, (big, lab, col) in enumerate([("−16%", "time per token at 4K", GOOD), ("−24%", "peak memory at 4K", GOOD),
                                     ("−3 to −5%", "speed at short threads", MUTED),
                                     ("56% vs 19%", "LLM judge prefers GQA-8 vs GQA-4", BAD)]):
    r, c = divmod(i, 2)
    x, y = 8.2 + c * 2.3, 1.85 + r * 2.0
    card(s, x, y, 2.15, 1.8)
    text(s, x + 0.15, y + 0.2, 1.85, 0.6, big, size=24 if len(big) > 5 else 30, bold=True, color=col)
    text(s, x + 0.15, y + 0.9, 1.85, 0.8, lab, size=13)

# =====================================================================
# 8. MLA
s = new("Our main prior-work comparison is TransMLA, which converts a model to DeepSeek's latent attention. Reproducing it on Qwen3 needed two adaptations: the rotation has to run after Qwen's query and key norms, and outlier dimensions forced 8-bit storage. It cuts the cache by 72% with better quality than GQA-4. But on the phone it is slower everywhere, 36% at 4K, and peak memory doesn't drop: it reads less memory but does more arithmetic per token. That pays off on large-batch servers with fused kernels, not for one reply at a time on a phone.",
        src="MLA speedups reported for DeepSeek come from large-batch serving + fused FlashMLA kernels; neither applies here.")
title(s, "Smaller per token: TransMLA → MLA (prior work)",
      "Reproduced on Qwen3: merge heads → RoRoPE → FreqFold 4 → joint K/V PCA to rank 512", rubric="PRIOR WORK")
bullets(s, 0.6, 1.85, 6.4, 3.3, [
    [("Cache: 576 values per token per layer instead of 2048 (−72%).", {"bold": True})],
    [("Our adaptations: ", {"bold": True}), ("rotation applied after Qwen3's q/k-norm at runtime; new matrices "
      "in 8-bit (4-bit fails: outlier dims up to 141× the median); layer-wise recovery.", {})],
    [("Ablation: ", {"bold": True}), ("no RoRoPE → KL 12.9; RoRoPE → 1.15; final → 0.32 (validation), 0.69 on "
      "test threads.", {})],
    [("Better quality than GQA-4 (KL 0.69 vs 0.88) with a 44% smaller cache.", {})],
], size=15, gap=10)
card(s, 0.6, 5.35, 6.4, 1.45)
text(s, 0.85, 5.5, 5.9, 1.2, [[("Why slower: ", {"bold": True}),
                              ("it reads 3.5× less cache but does 4.5× more arithmetic per cached token, with no "
                               "fused kernel. One reply at a time, the phone is bound by compute and weight reads.",
                               {})]], size=14)
table(s, [["iPhone, GQA-8 → MLA", "128 tokens", "4096 tokens"],
          ["KV cache", "15 → 4 MB", "470 → 132 MB"],
          ["Time per token", "+20%", "+3%"],
          ["Time to first token", "+5%", "+55%"],
          ["Total, 3 replies", "+19%", "+36%"],
          ["Peak memory", "+6%", "−1%"]],
      7.4, 1.85, 5.33, [2.3, 1.4, 1.63], size=15, row_h=0.5, bold_rows=(4,), hi_rows=(4,))
stat(s, 7.4, 5.35, 5.33, 1.45, "−72% cache, +36% time", "at 4K tokens on the phone", big_color=BAD, big_size=28)

# =====================================================================
# 9. Pruned SFT
s = new("The fourth technique works on the weights: a model fine-tuned on replies, with 9% of its MLP neurons pruned and its vocabulary trimmed, from 968 down to 817 megabytes. Every token reads fewer weights, so it is 15% faster on short threads, where the cache methods do nothing. At 4K the gain shrinks to 11% because the untouched cache takes over. So pruning and the window are complementary. Its replies aren't directly comparable, since it's a different fine-tuned model.",
        src="iPhone 13 Pro, same app prompt and benchmark; Pruned SFT = SFT v0, intermediate 5568, vocab 68,896, 4-bit. Quality not comparable (different model).")
title(s, "Fewer weights: pruned SFT model", "Pruning helps where the cache methods can't: short threads",
      rubric="RESULTS")
table(s, [["iPhone, Baseline → Pruned SFT", "128 tokens", "1K tokens", "4K tokens"],
          ["Time per token", "40.4 → 34.2 ms", "44.8 → 37.4 ms", "57.3 → 51.0 ms"],
          ["Change", "−15%", "−17%", "−11%"],
          ["Total, 3 replies", "−15%", "−13%", "−8%"],
          ["Time to first token", "−15%", "−7%", "−7%"],
          ["Peak memory", "−16%", "−11%", "−10%"],
          ["KV cache", "+2%", "+1%", "+1%"]],
      0.6, 1.85, 7.6, [2.8, 1.6, 1.6, 1.6], size=14, row_h=0.5, bold_rows=(2,), hi_rows=(2,))
text(s, 0.6, 5.55, 7.6, 1.2, "KV cache is unchanged (same attention); +1–2% because the trimmed vocabulary "
     "makes each thread a few tokens longer.", size=13, color=MUTED)
stat(s, 8.6, 1.85, 4.13, 1.45, "968 → 817 MB", "4-bit weights (−16%)", big_size=30)
stat(s, 8.6, 3.5, 4.13, 1.45, "−15% / token", "on short threads, where cache methods give ~0%", big_color=GOOD,
     big_size=30)
card(s, 8.6, 5.15, 4.13, 1.6)
text(s, 8.85, 5.3, 3.7, 1.35, [[("Complementary: ", {"bold": True, "color": INK}),
                                ("pruning wins on short threads, the sliding window on long ones.", {})]],
     size=15)

# =====================================================================
# 10. Accuracy after deployment
s = new("Accuracy after deployment, in two parts. First, the phone computes what the reference computes: our model code matches the library exactly, the window matches the baseline when nothing is evicted, and the MLA port matches the Mac up to fp16 rounding. Second, each method's cost. The window stays closest to the baseline. But when we plant a fact early in the thread and ask about it at the end, the baseline recalls it 70 to 90% of the time at long lengths and every method drops to zero. GQA-4 forgets it even though it's still in the cache, which KL and the LLM judge never showed.",
        src="Quality and recall: Mac, same model and code (60 threads). Recall: greedy reply contains the planted fact; no-fact control 2%.")
title(s, "Accuracy after on-device deployment", "The phone matches the reference; each method's quality cost",
      rubric="ACCURACY")
table(s, [["Method", "On-device check (iPhone)", "KL vs Baseline (4K)", "Recall at 2–4K"],
          ["Baseline (own code)", "= stock MLX: Δlogit 0, 180/180 replies identical", "0", "70–90%"],
          ["Window+sys-1024", "no eviction: Δlogit 0 vs Baseline; cache capped", "0.24", "0%"],
          ["GQA-4 distilled", "fluent, 0/180 <think> leaks", "0.72", "0%"],
          ["MLA (TransMLA)", "= Mac reference: top-1 3/3, 169/180 greedy tokens", "0.69*", "not measured"]],
      0.6, 1.75, 12.13, [2.4, 5.33, 2.2, 2.2], size=12, row_h=0.34, hi_rows=(2,))
image(s, "recall.png", 0.6, 3.6, w=9.4)
stat(s, 10.25, 3.7, 2.48, 1.45, "87% → 0%", "recall at 2–4K tokens, all methods", big_color=BAD, big_size=26)
card(s, 10.25, 5.3, 2.48, 1.5)
text(s, 10.42, 5.4, 2.15, 1.35, [[("GQA-4 ", {"bold": True, "color": INK}),
                                  ("forgets a fact still in its cache (10% overall).", {})]], size=13)

# =====================================================================
# 11. Ablations
s = new("Each design choice was isolated with an ablation: which tokens to keep as sinks and how many keys for the window; which part of pooling breaks GQA-4 and how much each recovery stage restores; whether MLA needs the rotation and 8-bit storage. Going below 4 KV heads would save under half a millisecond per token, so we stopped at 4.",
        src="KL = KL divergence of next-token distributions vs the reference model (lower = closer). Mac unless noted.")
title(s, "Ablations: isolating each design choice", "Seven ablations across the three KV-cache methods",
      rubric="ABLATIONS")
table(s, [["Design choice", "Variants compared", "Result", "Decision"],
          ["Window: sink tokens", "4 tokens vs 74-token system prompt", "words/reply 25.1 vs 10.2; KL 0.55 vs 0.26", "system prompt"],
          ["Window: budget", "256 / 512 / 1024 keys", "KL at 4K 0.78 / 0.51 / 0.26; 512 only 3% faster", "1024"],
          ["GQA-4: what breaks", "pool V only / K only / both", "KL 4.5 / 10.0 / 10.8", "keys need recovery"],
          ["GQA-4: recovery", "none → layer-wise → distill → long distill", "KL 10.8 → 1.35 → 0.67 → 0.88", "distillation"],
          ["GQA: how many heads", "8 / 4 / 1 KV heads (kernel time, 4K)", "10.9 / 6.6 / 6.2 ms per token", "stop at 4"],
          ["MLA: RoPE handling", "no RoRoPE / RoRoPE / + PCA + recovery", "KL 12.9 / 1.15 / 0.32", "RoRoPE essential"],
          ["MLA: storage", "new matrices 4-bit vs fp16 (8-bit = fp16)", "KL 3.74 vs 1.48 (before recovery)", "8-bit"]],
      0.6, 1.8, 12.13, [2.5, 3.6, 3.9, 2.13], size=13, row_h=0.6)

# =====================================================================
# 12. Trade-offs + lessons
s = new("At 4,000 tokens, the sliding window with the system prompt kept wins for long threads: a quarter faster per token, a quarter less memory, no training, closest replies. GQA-4 gives about half that at a quality cost, pruning helps most on short threads, and MLA is the slowest despite a small cache. Lessons: one reply at a time, reading the weights dominates, so a smaller cache only helps if it removes work; cache gains appear only for long threads; and always test recall. Next: score-based and trained token selection, batched decoding, combining pruning with the window, and measuring energy.",
        src="Energy not measured: iOS has no per-app power API (would need Instruments energy log or battery-drain runs). Runs start at nominal thermal state.")
title(s, "Trade-offs: cache size is not speed", "Change vs Baseline at 4K-token threads on the iPhone (lower is better)",
      rubric="TRADE-OFFS")
image(s, "relative_4k.png", 0.6, 1.65, w=7.9)
table(s, [["Method", "Quality cost", "Recall 2–4K", "Training"],
          ["Window+sys-1024", "KL 0.24", "0%", "none"],
          ["GQA-4 distilled", "KL 0.72, judge 56/19", "0%", "~7 h distill"],
          ["MLA (TransMLA)", "KL 0.69", "n/m", "layer-wise"],
          ["Pruned SFT", "different model", "n/m", "SFT + prune"]],
      0.6, 5.1, 7.9, [2.5, 2.2, 1.4, 1.8], size=12, row_h=0.33, hi_rows=(1,))
lessons = [
    ("Cache size ≠ speed.", "One reply at a time, the phone waits on weight reads. MLA: −72% cache, +36% time."),
    ("Short vs long threads.", "Pruning wins below 1K tokens (−15%); the window wins at 4K (−24% per token)."),
    ("Long threads: Window+sys-1024.", "Fastest, lightest, no training, closest replies."),
    ("Test recall.", "Every method loses early facts; KL and an LLM judge don't show it."),
]
for i, (h, b) in enumerate(lessons):
    y = 1.7 + i * 1.3
    card(s, 8.85, y, 3.88, 1.18)
    text(s, 9.05, y + 0.12, 3.5, 1.0, [[(f"{i + 1}. {h} ", {"bold": True, "color": INK}), (b, {})]], size=13)

# =====================================================================
# 13. Demo + deliverables
s = new("Play the video. One-line intro: \"Here is the app on the phone, first with the baseline and then with "
        "the sliding window on the same long thread.\" Close: code, paper and demo video are linked here.",
        dark=True)
text(s, 0.8, 0.6, 11.5, 0.8, "Demo", size=40, bold=True, color=WHITE)
card(s, 0.8, 1.6, 8.0, 4.5, DARK_CARD)
text(s, 0.8, 3.4, 8.0, 0.8, ["Recorded demo video (~1 min)", "Insert video here"], size=18, color=SOFT,
     align=PP_ALIGN.CENTER)
text(s, 9.3, 1.65, 3.4, 2.6, [
    [("1. ", {"bold": True, "color": WHITE}), ("Paste a long thread", {})],
    [("2. ", {"bold": True, "color": WHITE}), ("Baseline → Suggest replies → stats", {})],
    [("3. ", {"bold": True, "color": WHITE}), ("Switch to Window+sys-1024, same thread", {})],
    [("4. ", {"bold": True, "color": WHITE}), ("Faster replies, lower memory", {})],
], size=16, color=SOFT, space_after=12)
text(s, 9.3, 4.45, 3.4, 1.7, [
    [("Deliverables", {"bold": True, "color": WHITE})],
    [("Code + docs: GitHub", {})],
    [("Workshop-style paper", {})],
    [("Demo video: course YouTube", {})],
], size=15, color=SOFT, space_after=6)
text(s, 0.8, 6.45, 11.5, 0.4, [[("Code: ", {"bold": True, "color": WHITE}), (REPO, {})]], size=16, color=SOFT)

prs.save(OUT)
print(OUT, len(prs.slides), "slides")
