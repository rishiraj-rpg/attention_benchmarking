# Final Presentation: Slide Content

**Total time:** 8 minutes: about 7:00 of talk over 9 slides, plus about 1:00 of recorded demo on slide 10. Each slide gives its rubric section, the content to put on the slide (keep it short), and speaker notes (what to say; not on the slide). Speaker notes are written at about 150 words per minute.

**Story in one line:** on a phone, a smaller KV cache only helps if it removes work the phone is actually waiting on. A sliding window does that. Fewer heads (GQA-4) helps a little. A smaller per-token cache (MLA) does not. Every method that drops information also loses facts from early in the thread.

| # | Slide | Rubric section | Time |
|---|---|---|---|
| 1 | Title + problem | — | 0:30 |
| 2 | App and setup on the iPhone | Implementation, device integration | 0:45 |
| 3 | Baseline: where the time goes | Inference speed, resource utilization | 0:50 |
| 4 | Three ways to shrink the KV cache | Novelty, prior work | 0:40 |
| 5 | Sliding window + sinks on the iPhone | Speed, memory, ablation | 0:55 |
| 6 | Hidden cost: planted-fact recall | Accuracy, ablation | 0:45 |
| 7 | Fewer KV heads: GQA-8 → GQA-4 with distillation | Model optimization (distillation), ablation | 0:45 |
| 8 | Smaller cache per token: TransMLA → MLA | Prior-work comparison | 0:45 |
| 9 | All methods side by side + lessons | Trade-off analysis | 0:45 |
| 10 | Demo | Demo | ~1:00 (video) |

Units: MB = 10^6 bytes throughout. All speed/memory changes are ratios of medians against one Baseline iPhone run (2026-12-01); figures are in `results/slides/2026-12-03T213221/` (from `python/make_slide_figures.py`). Medians over 10 DailyDialog threads per length bucket, iPhone 13 Pro, Release build, phone plugged in, every run started at nominal thermal state. "Total" = time to first token (TTFT) + 3 replies × 60 tokens.

---

## Slide 1: On-Device Reply Suggestions: Which KV-Cache Reduction Actually Helps on an iPhone?

**On slide:**
- Paste a chat thread → **three suggested replies, generated entirely on an iPhone 13 Pro** (A15, 6 GB). No text leaves the phone.
- Problem: long threads are slow and heavy. At 4K tokens: **18 s to the first word, 28 s for three replies, 2 GB peak memory**.
- Question: **which way of shrinking the attention KV cache makes replies faster and lighter on the phone, and what does it cost in quality?**
- Abhishek Mishra · Rishiraj Girmal · Poojitha Singh · E&C-ENG 690D

**Speaker notes (30 s):**
"We built an app that suggests replies to a chat thread using a language model that runs entirely on an iPhone, so nothing leaves the phone. The problem is long threads. With 4,000 tokens of conversation you wait 18 seconds for the first word and almost half a minute for three replies, and memory reaches 2 gigabytes. Our question: which way of shrinking the attention cache actually makes this faster on a phone, and what does each one cost in quality?"

---

## Slide 2: The App and the Setup

**On slide (left: screenshot of the app; right: pipeline):**
- **Model:** Qwen3-1.7B, 4-bit weights, fp16 KV cache, thinking mode off. Same weights for every attention method.
- **Pipeline:** thread → chat template → **one prefill** → 3 replies sampled from copies of the cache (temperature 0.7, top-p 0.8, top-k 20).
- **Runtime:** MLX Swift on the GPU. We own the model code: our copy of `Qwen3.swift` matches stock MLX exactly (logit difference 0). Every method is an edit to this file.
- **Benchmark in the app:** 60 DailyDialog test threads (10 each at 128 / 256 / 512 / 1K / 2K / 4K tokens) → CSV. Waits for nominal thermal state before each thread; seeded sampler.
- **Rule:** a method must *physically* drop keys/values. Masking saves nothing.

**Speaker notes (45 s):**
"The app has one screen: paste, tap, get three replies with live speed and memory stats. We use Qwen3 1.7B at 4 bits. We first tried 0.6B, and its replies didn't make sense. The thread is processed once, and each reply is sampled from its own copy of that cache. We copied the model code into the app and checked that it matches the original exactly, so every attention method is an edit to one Swift file. The benchmark runs inside the app on 60 real conversations at six lengths. Phones throttle when hot: a hot phone was 25% slower. So before every thread the app waits until iOS reports a nominal thermal state. Baseline runs on three different days agree within about 1%. One rule for every method: it has to physically remove keys and values. Masking still computes over everything and saves nothing."

---

## Slide 3: Baseline: Where the Time Goes

**On slide (table + figure `results/slides/2026-12-03T213221/baseline_breakdown.png`):**

| Prompt tokens | TTFT | ITL (per token) | Total, 3 replies | KV cache | Peak memory |
|---|---|---|---|---|---|
| 128 | 0.78 s | 40 ms | 8.1 s | 15 MB | 1.1 GB |
| 1024 | 4.2 s | 45 ms | 12.4 s | 118 MB | 1.4 GB |
| 4096 | **18.0 s** | **57 ms** | **28.4 s** | **470 MB** | **2.1 GB** |

- **Decode:** ~40 ms of every token is reading the 4-bit weights (fixed). Attention over the cache adds +17 ms at 4K. **A cache method can win at most ~30% of decode time.**
- **Prefill:** TTFT is mostly projections + MLP over every prompt token. A KV method barely touches it.
- KV cache grows **~115 KB per token**. At 4K it is ~¼ of peak memory.

**Speaker notes (50 s):**
"Here is the baseline on the phone. Short threads take about 8 seconds for three replies, long ones 28 seconds. Two numbers set the limits for everything that follows. First, generating one token costs about 40 milliseconds even with an almost empty cache. That is the time to read a gigabyte of weights, and no attention method changes it. As the cache grows to 4,000 tokens this rises to 57 milliseconds, so the most any cache method can save is that extra 17, about 30% of decode. Second, the 18 seconds before the first word is mostly the matrix multiplications over every prompt token, which a cache method barely touches. Memory is where the cache matters most: 470 megabytes at 4K, growing by 115 kilobytes per token."

---

## Slide 4: Three Ways to Shrink the KV Cache

**On slide (diagram: one cache, three cuts):**

| | Fewer **tokens** | Fewer **heads** | Smaller **per token** |
|---|---|---|---|
| Method | Sliding window + sinks (StreamingLLM) | GQA-8 → GQA-4 (pool head pairs) | GQA → MLA (TransMLA) |
| Changes weights? | No | Yes: pool + **distillation** toward GQA-8 | Yes: conversion + layer-wise recovery |
| KV at 4K | 117 MB (−75%) | 235 MB (−50%) | 132 MB (−72%) |
| Prior work | Xiao et al. 2024 | Ainslie et al. 2023 (GQA) | Meng et al. 2025 (TransMLA) |

- All three start from the **same pretrained checkpoint** and run in the **same app** on the phone.
- Planned but not done: score-based selection (H2O) and a trained top-k indexer (DeepSeek Sparse Attention style). Future work.

**Speaker notes (40 s):**
"A KV cache has three dimensions you can cut. You can keep fewer tokens: a sliding window over the most recent tokens plus a few 'sink' tokens at the start, as in StreamingLLM. You can keep fewer heads: we merge Qwen's 8 key-value heads into 4 and then use distillation to recover quality. Or you can make each token's entry smaller: TransMLA converts the attention into DeepSeek-style latent attention, compressing each token to a 576-number latent. The window needs no training; the other two change weights. All three start from the same checkpoint and all three run on the phone. Score-based and trained token selection were planned, and are future work."

---

## Slide 5: Sliding Window + Sinks on the iPhone

**On slide (figure `results/slides/2026-12-03T213221/itl_vs_length.png`):**
- **Decode becomes flat in context length:** ITL 42–43 ms from 128 to 4K tokens (Baseline 40 → 57 ms).
- At 4K, Window+sys-1024 vs Baseline: **ITL −24%**, **total −11%** (28.4 → 25.1 s), **peak −24%** (2.05 → 1.56 GB), **KV 470 → 117 MB**.
- Below the budget it **equals Baseline exactly** (automated check: logit difference 0).
- **Ablation: which tokens to keep as sinks.**

| At 4K tokens (Mac quality run) | 4 sinks (Window-1024) | System prompt as sinks (Window+sys-1024) |
|---|---|---|
| Words per reply (Baseline 13.5) | 25.1 | **10.2** |
| KL vs Baseline (mean) | 0.55 | **0.26** |
| Speed / memory | same | same |

- **Ablation: budget.** 512 vs 1024 keys: 3% faster, 6% lighter, but mean KL 0.51 vs 0.26 at 4K.

**Speaker notes (55 s):**
"The sliding window gives the clearest win. Decode time stops growing with thread length: it stays at about 42 milliseconds per token, while the baseline climbs to 57. At 4K tokens that is 24% faster per token, 11% less total time, and a quarter less peak memory; the cache is capped at 117 megabytes. Total time improves less than per-token time because the window barely changes prefill. Two ablations. First, which tokens to keep. StreamingLLM keeps 4 sink tokens, but then our system prompt, which tells the model to reply briefly, gets evicted and replies double in length. Keeping the 74-token system block as sinks fixes this and halves the divergence from the baseline, at the same speed. Second, the budget: 512 keys is only 3% faster than 1024 but clearly worse in quality, so we pick 1024."

---

## Slide 6: The Hidden Cost: Recall of an Early Fact

**On slide (figure `results/slides/2026-12-03T213221/recall.png` + table):**
- Test: plant a fact right after the system prompt (gate code, name, room number…), then ask about it in the last turn. 60 threads, greedy reply. Mac (same model and code as the phone).

| Thread length | Baseline | Window+sys-1024 | Window-1024 | GQA-4 distilled | No fact planted (control) |
|---|---|---|---|---|---|
| 128–512 | 80–100% | 80–100% | 80–100% | 10–40% | 0–10% |
| 1024 | 80% | 0% | 100% | 0% | 0% |
| 2048–4096 | 70–90% | **0%** | **0%** | **0%** | 0% |
| All | 87% | 47% | 63% | 10% | 2% |

- **Window: all-or-nothing.** If the fact is still in the cache, recalled 84/90 times. Once evicted, 0/78: no partial memory.
- **GQA-4 loses it even though the fact is in the cache.** KL, top-1 agreement and an LLM judge all missed this; only the recall test showed it.

**Speaker notes (45 s):**
"Reply-quality metrics hide one important failure, so we built a recall test. We plant a fact early in the thread, say a gate code, and ask about it at the end. The baseline recalls it 87% of the time, still 70 to 90% at 4,000 tokens. The sliding window is all-or-nothing: if the fact is still in the window it's recalled as well as the baseline; once it's evicted, recall is zero, the same as never planting it. GQA-4 is more surprising. The fact is still in its cache, yet it is recalled only 10% of the time. Our quality metrics and the LLM judge never showed this. This is the case score-based or trained token selection is designed to fix."

---

## Slide 7: Fewer Heads: GQA-8 → GQA-4 with Distillation

**On slide:**
- Pool each pair of KV heads (dequantize → average → requantize to 4-bit) → **gibberish** (KL 10.8, top-1 1.6%).
- **Ablation: what breaks it:** pooling only V → KL 4.5; only K → KL 10.0. Keys are the problem.
- Recovery (Mac, ~7 h on an 8 GB M1): layer-wise fix → LoRA distillation (KL to GQA-8) → long-thread distillation.

| Stage | KL vs GQA-8 | Top-1 agreement |
|---|---|---|
| Pooled | 10.8 | 1.6% |
| + layer-wise | 1.35 | 61% |
| + short distillation | 0.67* | 71%* |
| + long-thread distillation (final, 60 test threads) | **0.88** | **63%**, 0 `<think>` leaks |

*validation set, 512 tokens

- iPhone, 4K tokens: **ITL −16%, total −8%, peak −24%**. At 128 tokens only −3 to −5%.
- Quality: GPT-4o judge prefers GQA-8 in 56% of pairs, GQA-4 in 19%. 12-pair human blind check: 5 wins / 5 ties / 2 losses for GQA-4.

**Speaker notes (45 s):**
"Next, fewer heads. Simply averaging pairs of key-value heads destroys the model: the output is gibberish. An ablation shows the keys are what breaks. We recovered it with distillation: first a per-layer fix, then LoRA training to match the original model's output distribution, including on long threads. That takes it from gibberish to fluent replies with no thinking-tag leaks. On the phone at 4K tokens it is 16% faster per token and uses a quarter less peak memory, but at short threads the gain is only 3 to 5%. Quality is usable but not equal: an LLM judge prefers the original about three times as often, and long-range recall is gone. Overall it is worse than the sliding window on every measure."

---

## Slide 8: Smaller Cache per Token: TransMLA → MLA (Prior-Work Comparison)

**On slide:**
- We reproduce TransMLA (Meng et al. 2025) on Qwen3: merge heads → RoRoPE → FreqFold 4 → joint K/V PCA to rank 512. **Cache: 576 values per token per layer instead of 2048 (−72%).**
- **Our adaptations:** Qwen3 normalizes q/k before RoPE, so the rotation runs on the norm outputs at runtime. The new matrices are stored at 8-bit (4-bit fails because of outlier dims up to 141× the median). Layer-wise recovery instead of fine-tuning (distillation made it worse).
- **Ablation:** partial RoPE without RoRoPE → KL 12.9 (garbage); with RoRoPE → 1.15; final → **0.32** (validation), **0.69** on test threads. Better than GQA-4 (0.88) with a 44% smaller cache.

| iPhone, GQA-8 → MLA | 128 tokens | 4096 tokens |
|---|---|---|
| KV cache | 15 → 4 MB | 470 → 132 MB |
| ITL | +20% | +3% |
| TTFT | +5% | **+55%** |
| Total, 3 replies | +19% | **+36%** |
| Peak memory | +6% | −1% |

- **Why slower:** the absorbed form reads 3.5× less cache but does 4.5× more arithmetic per cached token, and there is no fused MLA kernel. At batch 1 the phone is limited by compute and weight reads, not cache size.

**Speaker notes (45 s):**
"Our comparison against prior work is TransMLA, which converts an existing model to DeepSeek's latent attention. We reproduced it on Qwen3, which needed two adaptations: Qwen normalizes queries and keys before the rotation, and its outlier dimensions forced 8-bit storage for the new matrices. The rotation step is essential; without it the model breaks. The result compresses the cache by 72%, with better quality than GQA-4. But on the phone it is slower everywhere: 36% slower at 4K, mostly in prefill, and peak memory does not drop. MLA reads less memory but does more arithmetic per token. That pays off in DeepSeek's large-batch servers with fused kernels, not in single-request decoding on a phone."

---

## Slide 9: All Methods Side by Side, and Lessons

**On slide (figure `results/slides/2026-12-03T213221/relative_4k.png` or the table; backup figure `results/slides/2026-12-03T213221/total_vs_length.png`):**

| Method | KV cache | ITL | Total, 3 replies | Peak memory | Quality (median KL vs Baseline, Mac) | Early-fact recall at 2–4K |
|---|---|---|---|---|---|---|
| Baseline (GQA-8) | 470 MB | 57 ms | 28.4 s | 2.05 GB | 0 | 70–90% |
| **Window+sys-1024** | **117 MB** | **−24%** | **−11%** | **−24%** | 0.24 (4K) | 0% |
| Window+sys-512 | 59 MB | −27% | −14% | −28% | 0.52 (4K) | 0% |
| GQA-4 distilled | 235 MB | −16% | −8% | −24% | 0.72 (4K) | 0% |
| MLA (TransMLA) | 132 MB | +3% | **+36%** | −1% | 0.69 (all lengths) | not measured |

**Lessons:**
1. **Cache size is not speed.** At batch 1 the phone waits on weight reads (~40 ms/token). A method helps only if it removes work. MLA saves 72% of the cache and is 36% slower.
2. **Gains only appear at long threads.** Below ~1K tokens every method is within ±5% of Baseline.
3. **Winner: Window+sys-1024.** It is fastest and lightest, needs no training, and stays closest to Baseline. Its cost is forgetting anything before the window.
4. **Test recall, not just similarity.** GQA-4 looked fine on KL and the LLM judge but lost 87% → 10% recall.

**Limitations / future work:** H2O and the trained indexer (to keep early facts while capping the cache); fixing batched 3-reply decode (currently sequential, about 3× slower decode); energy not measured. iOS has no per-app power API, so this would need Xcode Instruments' energy log or battery-drain runs.

**Speaker notes (45 s):**
"Putting it together at 4,000 tokens. The sliding window with the system prompt kept is the clear winner: a quarter faster per token, a quarter less memory, no training, and the replies closest to the baseline. GQA-4 gives about half of that, at a real quality cost. MLA has the second-smallest cache and is the slowest. Our main lesson: on a phone, generating one reply at a time, the bottleneck is reading the weights, so a smaller cache only helps if it removes work. Gains appear only for long threads. And always test recall: every method that drops information loses facts from early in the thread, which the usual metrics don't show. Next steps: score-based and trained selection to keep those facts, fixing batched decoding, and measuring energy."

---

## Slide 10: Demo

**On slide:**
- **[Recorded video, ~1 min]**: paste a long thread → pick Baseline → Suggest replies → stats; switch to Window+sys-1024 → same thread → faster, lower memory.
- Repo link + QR code.

**Speaker notes:** play the video; no talking needed beyond a one-line intro: "Here is the app on the phone, first with the baseline and then with the sliding window on the same long thread."

---

## Q&A prep (not on slides)

- **Why not just mask attention?** Masking still computes over every key. Only removing keys/values saves time and memory.
- **Why doesn't the window speed up TTFT much (−4% at 4K on the phone)?** Prefill is dominated by projections + MLP over every prompt token. The window only shrinks the attention part.
- **Why is peak memory sometimes +1–4% at 256–1024 tokens with the window?** Each reply copy of the window cache is materialized; Baseline's copy is a lazy slice.
- **Why did MLA fail when DeepSeek reports speedups?** Their gains come from large-batch serving and fused kernels (FlashMLA). We decode one reply at a time and use no custom kernels.
- **Why not GQA-2 / MQA-1?** Attention kernel time at 4K: 10.9 / 6.6 / 6.2 ms for 8 / 4 / 1 heads. Going below 4 heads saves <0.5 ms per ~28 ms token (Mac) at another ~7 h of distillation each.
- **Why do slide numbers differ slightly from the experiment summaries (e.g. GQA-4 −15% vs −16%)?** The slides compare every method against one Baseline run; the summaries used paired or same-session baselines. Differences are ≤1 point; Baseline drift across days is ~1%.
- **Is GQA-4's 4-bit requantization fair?** GQA-4 received training and GQA-8 did not; the comparison is "GQA-4 distilled toward GQA-8".
- **Was any data leaked from the test threads?** Distillation used the DailyDialog train split, with the 47 dialogs duplicating test threads removed.
- **Energy?** Not measured. iOS gives no per-app power reading; the options are Xcode Instruments' energy log or repeated runs while watching battery drain. Since every method runs the same weights, energy should roughly track total time.
- **How reliable are the phone numbers?** Baseline medians on 11-22, 11-29 and 12-01 agree within ~1%. Runs start only at nominal thermal state.
- **Why are the 3 replies decoded sequentially?** The batched path corrupted replies 2 and 3 (root cause not found). Sequential decoding from cache copies is correct and is the same for every method.
