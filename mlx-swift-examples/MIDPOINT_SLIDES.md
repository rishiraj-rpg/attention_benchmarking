# Midpoint Presentation: Slide Content

**Total time:** 4 minutes, 6 slides. Each slide lists its rubric section, the content to put on the slide (keep it short), and speaker notes (what to say; not on the slide). Results are compared with the proposal (`On-Device-Keyboard-LLM-690D-Proposal.pdf`).

| # | Slide | Rubric section | Time |
|---|---|---|---|
| 1 | Title: where we started | — | 0:20 |
| 2 | Proposal → now: updated scope | Progress report | 0:45 |
| 3 | What's done + challenges | Progress report | 0:40 |
| 4 | Prototype demo | Technical demonstration | 0:30 |
| 5 | Dense baseline vs proposal targets | Technical demonstration | 0:55 |
| 6 | Remaining milestones, risks, mitigations | Future plans | 0:50 |

Items marked **[confirm]** are scope decisions the whole team should agree on before presenting.

---

## Slide 1: On-Device Reply Suggestions: Which Attention Method Wins on an iPhone?

**On slide:**
- Three full-sentence reply suggestions, generated **entirely on an iPhone 13 Pro** (A15, 6 GB); no text leaves the phone
- Proposal question: *which compression strategy keeps a phone LLM fast and accurate under a memory budget?*
- Midpoint focus: **Rung 1, attention / KV-cache policy**, measured on real hardware
- Abhishek Mishra · Rishiraj Girmal · Poojitha Singh · E&C-ENG 690D

**Speaker notes (20 s):**
"We proposed an on-device keyboard LLM that drafts replies without sending anything off the phone. Our proposal laid out four compression rungs. For the midpoint we focused on the first, attention and KV-cache policy, and built a working app with a clean, measured baseline on the real phone."

---

## Slide 2: Proposal → Now: What Changed and Why

**On slide (table):**

| | Proposal | Now | Why |
|---|---|---|---|
| App | iOS keyboard extension | Standalone app, paste the chat | iOS sandboxing: a keyboard can't read incoming messages from other apps |
| Features | Real-time editor + 3 replies | **3 replies only** | Focus effort on one feature, measured properly **[confirm]** |
| Model | SmolLM2-135M / 360M | **Qwen3-1.7B, 4-bit** | 0.6B replies were already incoherent; smaller would be worse |
| Memory budget | ≤ 200 MB (keyboard cap) | No cap; we **measure** memory | 1.7B 4-bit weights alone are ~1 GB |
| Runtime | ExecuTorch / Core ML | **MLX Swift** (GPU) | One framework for Mac experiments and the phone **[confirm]** |
| Rungs | Attention → quant → pruning → distillation | **Attention / KV policy, studied deeply:** dense, sliding window, H2O, trained top-k indexer | Attention changes which tokens are used, not weights, so it's comparable on one model **[confirm]** |
| Baseline | Same model, fp16, dense | Same model, **4-bit weights, fp16 KV cache, dense** | All methods share the same weights |

**Speaker notes (45 s):**
"The biggest change is scope. A keyboard extension can't read messages from other apps, so we built a standalone app where you paste the conversation. We dropped the editor to focus on replies. On the model: we first tried Qwen3-0.6B and its replies were incoherent, so the proposed 135–360M models would be worse. We moved to Qwen3-1.7B at 4 bits, which means the 200 MB keyboard budget no longer applies; instead we measure memory directly. Finally, instead of four shallow rungs, we go deep on rung 1: four attention methods on the same model, from a simple sliding window up to a trained token selector."

---

## Slide 3: Progress and Challenges

**On slide (done):**
1. ✅ App on the iPhone: paste → 3 tap-to-copy replies + live stats (TTFT, tok/s, memory) + method picker
2. ✅ One prefill, three sampled replies from copies of the KV cache
3. ✅ Workload: 60 DailyDialog test threads, 10 per bucket at 128 / 256 / 512 / 1K / 2K / 4K tokens
4. ✅ In-app benchmark: thermal control, seeded sampling, CSV export
5. ✅ **Full dense baseline on the iPhone: 60/60 valid runs**

**On slide (challenges → fixes):**

| Challenge | Fix |
|---|---|
| Phone heats up: 4K-token TTFT 18.6 s → 23.3 s when hot | Wait for iOS "nominal" thermal state before every run |
| Sampling not reproducible (MLX sampler seeds from the clock) | Our own seeded sampler: identical replies across runs |
| Batched 3-reply decode broke replies 2 and 3 | Decode one at a time from cache copies (bug under investigation) |

**Speaker notes (40 s):**
"The app works end to end on the phone, and the dense baseline is complete: 60 real conversations across six lengths, all valid. Three challenges stood out. Heat: a hot phone was 25% slower, so the app now waits until iOS reports a normal thermal state before each run. Reproducibility: MLX's sampler seeded from the clock, so we wrote a seeded one; two runs now give identical replies. And decoding the three replies as a batch corrupted two of them, so for now we decode them one after another."

---

## Slide 4: Prototype Demo

**On slide:**
- **[Screen recording, ~15 s]**: paste thread → Suggest replies → 3 chips + stats line
- Real example (DailyDialog, 128 tokens):
  > **Them:** Henry married Rose only after her father's money, didn't he?
  > **Me:** Yeah. But he soon feel regretted for it.
  > **Them:** But he seems to be very happy with Rose.
  >
  > **Replies:** "Yeah, but he still feels bad about it." · "Yeah, but he's got a lot of stuff to regret now." · "Yeah, but he's also got a lot on his plate now."

**Speaker notes (30 s):**
"Here's the app on the phone. [Play the clip.] The thread is formatted with Qwen's chat template with thinking turned off, processed once into a KV cache, and each reply is sampled from its own copy of that cache. Every attention method we add will change only which keys and values that cache keeps."

---

## Slide 5: Initial Metrics: Dense Baseline vs Proposal Targets

**On slide (table + plot `results/summary_bench_Qwen3-1.7B-4bit_dense_2026-11-02T215645.png`, or just its TTFT / ITL / KV panels):**

| Prompt tokens | First token | Per token | 3 replies (3 × 60 tokens) | KV cache | Peak memory |
|---|---|---|---|---|---|
| 128 | 0.78 s | 43 ms | 8.6 s | 15 MB | 1.1 GB |
| 1024 | 4.2 s | 46 ms | 12.6 s | 118 MB | 1.4 GB |
| 4096 | **18.0 s** | **60 ms** | **29.0 s** | **470 MB** | **2.1 GB** |

*Medians of 10 threads per bucket; every run started at nominal thermal state.*

**Against the proposal targets:**
- **3 replies ≤ 2.5 s: missed** even at 128 tokens (8.6 s). At short prompts, decoding 180 tokens one reply at a time is ~90% of the time, so fixing batched decode is the first lever.
- **Memory ≤ 200 MB: KV cache alone passes 200 MB by ~2K tokens** (233 MB), and grows ~115 KB per token.
- **Long threads:** TTFT is 62% of the total at 4K tokens and decode slows 39% (43 → 60 ms/token) as the cache grows. **This is exactly what a sliding window / sparse attention should cut**, supporting the proposal's hypothesis that gains grow with context length.

**Speaker notes (55 s):**
"These are our dense numbers on the phone. Against our proposal targets, we're honest: three replies take 8.6 seconds even for short threads, against a 2.5-second target. At short lengths almost all of that is decoding replies one at a time, so fixing the batched path should give a large speedup on its own. For long threads the cost moves to reading the context: at 4K tokens you wait 18 seconds for the first word, and the KV cache alone reaches 470 MB, more than twice the 200 MB budget we proposed. Decoding also slows 39% as the cache grows. This is exactly what attention methods target, and it fits our hypothesis that savings grow with context length. Runs are very consistent, under 2% variation at long lengths, so we can measure small improvements."

---

## Slide 6: Remaining Milestones, Risks and Mitigations

**On slide (milestones):**
1. Own the attention code (Python + Swift copy of Qwen3); verify it matches stock (logit diff ~1e-5)
2. **Sliding window** (last N + 4 sink tokens) → **H2O** (evict low-attention tokens) → **trained top-k indexer**
3. Same 60-thread benchmark on the phone for each method + KV budget sweep
4. Reply quality: ROUGE-L, BERTScore vs the real next message, plus recall of a fact planted early in the thread
5. Fix batched decode; final efficiency–quality comparison (Pareto front) with failed configurations

**On slide (risks → mitigations):**

| Risk | Mitigation |
|---|---|
| Savings on paper don't become real speed on the phone (selection/gather overhead) | Physically drop keys/values, never just mask; time the selection step separately |
| Quality drops at small budgets | Sweep the budget; planted-fact recall; at full budget each method must match dense output |
| Trained indexer takes too long | Done last; train only a small indexer with the model frozen; stretch goal |
| Thermal noise hides small gains | Nominal-start rule, medians of 10, same threads and seeds for every method |
| Energy not yet measured (proposal metric) | **[confirm]** add if a reliable on-device method fits; otherwise report as a limitation |

**Speaker notes (50 s):**
"Next we copy the model's attention code into the project and verify it matches the original exactly. Then we add the methods one at a time: sliding window, H2O, and the trained indexer, each benchmarked on the same 60 threads, with a sweep over cache budgets. For quality we compare replies to the real next message with ROUGE-L and BERTScore, and test whether a fact planted early in the thread is still recalled. The main risk is that savings in theory don't turn into real speed on the phone, so we physically drop keys and values instead of masking them and time the selection overhead separately. The final deliverable is the efficiency–quality trade-off across methods, including what didn't work. Thank you; happy to take questions."

---

## Q&A prep (not on slides)

- **Why not a keyboard extension, as proposed?** iOS sandboxing means a keyboard can't read messages in other apps, and extensions have a strict memory cap (~200 MB) that a usable model doesn't fit.
- **Why not SmolLM2-135M/360M?** Qwen3-0.6B replies were already incoherent and confused the speakers; smaller models would be worse.
- **What happened to quantization, pruning and distillation?** **[confirm]** Weights are already 4-bit for all methods. KV-cache quantization and fine-tuning are possible follow-ups after the attention comparison. Pruning and distillation need retraining and are out of the current scope.
- **Why not just mask attention?** Masking still computes over every key, so it saves nothing. Only physically removing keys/values cuts time and memory.
- **Why is the 2.5 s target missed?** Replies are 3 × 60 tokens decoded one at a time (~43 ms/token). The benchmark forces exactly 60 tokens each for comparable timing, so real replies, which stop earlier, are faster. Batched decode would roughly triple decode throughput.
- **How reliable is thermal control?** iOS doesn't expose temperatures, but its thermal state is what it uses to throttle. Two seeded smoke runs with different cooling histories matched within 4%.
- **Why DailyDialog?** Real two-person conversations. We use the test split, keeping the train split for optional fine-tuning.
- **Mac baseline?** [Fill in after the Q24 decision: dropped / small subset / full.]
