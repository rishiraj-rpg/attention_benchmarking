# KV-head reduction side experiment: summary (closed 2026-11-30)

**Question:** can Qwen3-1.7B-4bit's 8 KV heads (GQA-8) be reduced by checkpoint conversion, and what does that buy on the Mac and the iPhone?

**Answer:** GQA-4 works after two rounds of distillation toward GQA-8.
- **Memory:** KV cache -50%; peak memory -240 MB at 4096 tokens.
- **Speed:** decode ITL at 4096 tokens -13% on the Mac and -15% on the iPhone 13 Pro, where peak memory is also -24%.
- **Quality:** fluent replies, no `</think>` leaks, but not equivalent to GQA-8 (KL 0.88, top-1 63%). A GPT-4o judge prefers GQA-8 in 56% of reply pairs and GQA-4 in 19%; a 12-pair human blind check was milder (2 losses, 5 ties, 5 wins).
- **Recall (added 2026-12-01):** GQA-4 has lost long-range recall. A fact planted early in the thread is recalled in 10% of threads (GQA-8: 87%): 40% at 128 tokens, 0% from 1024 on, although the fact is in the cache. See "Planted-fact recall" below.

## Takeaway

**Training-free KV-head pooling breaks the model, but distillation toward the original recovers usable replies, giving up to 15% faster decoding and 24% lower peak memory on an iPhone at a moderate quality cost.**

Distillation is the key result. Pooling alone gives gibberish; the pipeline (layer-wise fix + two LoRA distillation rounds, ~7 h on an 8 GB M1) makes GQA-4 usable:

| | Pooled only | After distillation |
|---|---|---|
| Replies | gibberish | fluent, on-topic |
| KL vs GQA-8 | 10.8 | 0.88 |
| Top-1 agreement with GQA-8 | 1.6% | 63% |
| `</think>` leaks (60 test threads) | n/a (broken) | 0/60 |

(Pooled numbers are from the DailyDialog validation set and the final ones from the 60 test threads; the gap is too large for that difference to matter.)

- **Latency is a real reduction, confirmed on the phone with a drift check.** At 4096 tokens: -15% ITL, +19% decode tok/s, -9% total time, -24% peak memory. At short threads the gain is -3% to -5%.
- **Long-range recall is lost** (10% vs 87%, see below): the main hidden cost of GQA-4.
- **Replies are usable, not equivalent.** They are the same length as GQA-8's (12.5 vs 12.7 words) but often less specific. GPT-4o prefers GQA-8 in 56% of pairs; the human blind check was milder (5 wins, 5 ties, 2 losses out of 12).
- **Lesson for the main comparison:** halving the KV does not halve the time on the phone. Decode is dominated by weight reads, so KV savings pay off mainly at long context. This is the reference point for sliding window / H2O / the trained indexer, which also reduce the keys/values used. The distillation recipe (KL to the unchanged baseline) is the same idea as the planned indexer training.

GQA-2 and MQA-1 were not pursued. The detailed running log is `LOG.md`; code is in `python/kv_heads/` (see its README).

## Pipeline (GQA-4)

| Stage | What | Script | Mac time | Result folder |
|---|---|---|---|---|
| 0. Pool | Dequantize k/v, mean-pool head pairs, requantize (group 64, 4-bit) | `convert.py` | seconds | `validation/2026-11-26T171304`, `diagnostic/2026-11-26T175505` |
| 1. Layer-wise | Per layer, retrain pooled k/v (fp32, MSE to GQA-8 attention output), requantize | `recover_layerwise.py` | 22 min | `recovery/2026-11-26T185756` |
| 2. Distill (short) | LoRA r=16 on q/k/v/o, KL to GQA-8, 3000 steps × 256 tokens | `distill_lora.py` | 247 min | `distill/2026-11-26T202730` |
| 3. Distill (long) | Same LoRA, 400 app-format threads of 512–4096 tokens, KL on the last 128 positions + the reply | `distill_long.py` | 164 + 125 min (stopped by memory pressure at step 200, resumed) | `distill_long/2026-11-27T023336` |

## Quality vs GQA-8

**DailyDialog validation set**, 512-token sequences (steps 0–2):

| Config | KL vs GQA-8 | Top-1 agreement |
|---|---|---|
| Re-pack control (8 heads, requantized) | 0.012 | 96.3% |
| Pooled GQA-4 / GQA-2 / MQA-1 | 10.8 / 11.8 / 14.2 | 1.6% / 0.6% / 0.1% (gibberish) |
| Pooled, V only / K only (GQA-4) | 4.5 / 10.0 | 24.6% / 15.1% (K pooling is the main break) |
| GQA-4 layer-wise | 1.35 | 60.8% |
| GQA-4 short distill | 0.67 | 70.5% |

**Test workload** (60 app-format threads, `workloads/dailydialog_buckets.json`): median KL vs GQA-8 per bucket, `</think>` leaks out of 10 in brackets.

| Bucket (tokens) | Short distill (`quality_mac/2026-11-27T005856`) | + long distill (`quality_mac/2026-11-27T103520`) |
|---|---|---|
| 128 | 0.93 (0) | 0.82 (0) |
| 256 | 1.24 (1) | 0.98 (0) |
| 512 | 1.25 (0) | 1.00 (0) |
| 1024 | 1.66 (10) | 0.94 (0) |
| 2048 | 2.42 (9) | 0.99 (0) |
| 4096 | 2.79 (10) | 0.72 (0) |
| all | 1.49, top-1 52%, 30 leaks | **0.88, top-1 63%, 0 leaks** |

Final GQA-4 replies are fluent and on-topic at every length, often worded differently from GQA-8.

## Reply quality judged pairwise (`llm_judge/2026-11-30T002041`)

GPT-4o compared GQA-8 and final GQA-4 replies (same seed) on all 180 reply pairs (60 test threads × 3), in both A/B orders. A win or loss counts only when both orders agree.

| | GQA-4 win | Tie | GQA-4 loss |
|---|---|---|---|
| LLM judge, 180 pairs | 34 (19%) | 46 (26%) | 100 (56%) |
| Human blind check, 12 pairs | 5 | 5 | 2 |
| LLM judge on the same 12 pairs | 5 | 1 | 6 |

- The judge prefers GQA-8 clearly (25% GQA-4 wins among decided pairs; equal models would be ~50%). The reasons it gives are about specificity and relevance, not length (12.7 vs 12.5 words).
- There is no trend with thread length (win-or-tie 30–63% per bucket, within noise).
- The human rater is milder: they rated most of the judge's GQA-8 wins as ties, and matched the judge on 5/12 outcomes. The quality gap is real but moderate; replies are usable, often less specific.

## Speed and memory on the Mac (interleaved A/B, `comparison/2026-11-27T022738`)

GQA-8 → GQA-4. Medians over 10 threads per bucket; app procedure (3 replies × 60 tokens). M1 8 GB.

| Bucket | ITL p50 ms | Decode tok/s | TTFT ms | Total (3 replies) ms | KV MB | Peak MB |
|---|---|---|---|---|---|---|
| 128 | 22.8 → 22.1 (-3%) | 43.1 → 44.6 | 598 → 576 (-4%) | 4695 → 4546 (-3%) | 15 → 7.5 | 1383 → 1361 |
| 512 | 23.7 → 22.7 (-4%) | 41.1 → 43.1 | 1889 → 1828 (-3%) | 6201 → 5934 (-4%) | 58 → 29 | 1920 → 1873 |
| 1024 | 25.2 → 23.6 (-6%) | 38.8 → 41.4 | 3228 → 3097 (-4%) | 7799 → 7373 (-5%) | 118 → 59 | 1856 → 1775 |
| 2048 | 28.2 → 25.5 (-10%) | 34.5 → 38.2 | 6728 → 6463 (-4%) | 11879 → 11075 (-7%) | 233 → 117 | 2065 → 1936 |
| 4096 | 32.1 → 27.9 (-13%) | 28.8 → 34.9 (+21%) | 14400 → 13529 (-6%) | 20193 → 18522 (-8%) | 470 → 235 | 2240 → 2000 |

(256-token bucket omitted here: -3% to -4% on every metric; see the comparison folder.)

- Speed and memory depend only on tensor shapes. The benchmark ran with the short-distill weights, and the numbers apply unchanged to the final long-distill weights.
- **Decode gain grows with context.** Halving the KV halves the attention reads; the ~22 ms/token of weight reads stays the same.
- **Prefill is compute-bound,** so TTFT gains only 3–6%.

## Speed and memory on the iPhone (`comparison_iphone/2026-11-29T235628`)

iPhone 13 Pro (A15, 6 GB), Release build `9a791ab`, Own copy + Baseline attention, app benchmark procedure. Runs were sequential in one session: GQA-8 → GQA-4 → GQA-8 (stock code, as a drift check). GQA-8 → GQA-4, medians over 10 threads per bucket:

| Bucket | ITL p50 ms | Decode tok/s | TTFT ms | Total (3 replies) ms | KV MB | Peak MB |
|---|---|---|---|---|---|---|
| 128 | 40.8 → 39.4 (-3%) | 23.9 → 24.8 | 775 → 750 (-3%) | 8200 → 7882 (-4%) | 15 → 7.5 | 1119 → 1066 |
| 512 | 42.2 → 40.4 (-4%) | 23.1 → 24.1 | 2451 → 2367 (-3%) | 10060 → 9677 (-4%) | 58 → 29 | 1487 → 1405 |
| 1024 | 44.8 → 42.5 (-5%) | 21.7 → 22.9 | 4195 → 4056 (-3%) | 12360 → 11770 (-5%) | 118 → 59 | 1396 → 1314 |
| 2048 | 48.5 → 43.6 (-10%) | 20.0 → 22.3 | 8756 → 8403 (-4%) | 17620 → 16350 (-7%) | 233 → 117 | 1664 → 1464 |
| 4096 | 57.2 → 48.4 (**-15%**) | 16.9 → 20.1 (**+19%**) | 18000 → 17180 (-5%) | 28430 → 25990 (**-9%**) | 470 → 235 | 2052 → 1561 (**-24%**) |

- The two GQA-8 runs, 2.5 h apart, agree within 1.6% on every metric (`comparison_iphone_drift/2026-11-29T235629`). The GQA-4 gains are real.
- Gains are somewhat larger than on the Mac: ITL -15% vs -13%, and peak -491 vs -240 MB at 4096. Peak saves ~2× the KV saving, likely because the prefilled cache and the per-reply copy are both resident.
- 0 `<think>` leaks in 180 phone replies; replies are fluent but differ from GQA-8, matching the Mac quality eval.

## Planted-fact recall (`recall_mac/2026-12-01T203535`, added 2026-12-01)

Workload `workloads/planted_facts.json`: the 60 test threads with a fact (gate code, name, room number...) planted right after the system prompt and the last turn replaced by a question about it. Greedy reply; recall = the answer appears in it. GQA-8 numbers from `results/sliding/recall_mac/2026-12-01T170802` (same threads and seeds).

| Bucket | GQA-8 | GQA-4 distilled | GQA-4 no-fact control |
|---|---|---|---|
| 128 | 100% | 40% | 0% |
| 256 | 80% | 10% | 0% |
| 512 | 100% | 10% | 0% |
| 1024 | 80% | 0% | 0% |
| 2048 | 90% | 0% | 0% |
| 4096 | 70% | 0% | 0% |
| all | 87% | **10%** | 0% |

- At >=512 tokens GQA-4's replies are mostly the same as without the fact (invented codes like "1234"). The answer log-prob (-11 median) is above the control (-17) but far from GQA-8 (-0.6 to -6.5).
- Distillation toward GQA-8 on chat text recovered local next-token behaviour (KL 0.88) but not retrieval of an exact token far back. KL, top-1 and the LLM judge did not show this; the recall test is needed to see it.
- Compared with the sliding window (`results/sliding/`): Window+sys-1024 is faster on the phone (-12% vs -9% total at 4096), has a smaller KV cache (-75% vs -50%), is closer to GQA-8 on replies, and keeps recall for facts within its window. GQA-4 is worse on every measure.

## Why GQA-2 / MQA-1 were not pursued
- **Little extra speed.** Attention kernel time at 4096 tokens over 28 layers (`sdpa_micro.py`) is 10.9 / 6.6 / 6.2 ms for 8 / 4 / 1 KV heads, so going below 4 heads saves <0.5 ms of a ~28 ms token.
- **Little extra memory.** KV at 4096 tokens is 224 MB (GQA-4) vs 112 MB (GQA-2) vs 56 MB (MQA-1), at most ~170 MB more, while the weights are ~1 GB.
- **Higher cost, worse expected quality.** Each config needs ~7–8 h of distillation on this Mac. Pooling damage is larger (KL 11.8 / 14.2 before recovery), and GQA-4 already does not fully recover.

## Caveats
- **GQA-4 is not equivalent to GQA-8.** It has 0.88 nats/token KL and 63% top-1 agreement on the test workload. Its replies are plausible but different from GQA-8's.
- **Reference-reply perplexity is misleading here** (GQA-8 313.9 vs GQA-4 29.5). GQA-8 is confidently wrong on turn-boundary tokens, so lower PPL does not mean better replies. The evidence above is KL, top-1, leaks and replies.
- **Uneven adaptation budget.** The 4-bit weights were requantized after LoRA fusion. GQA-8 received no training, so the comparison is "GQA-4 distilled toward the GQA-8 teacher".
- **iPhone runs are sequential, not interleaved.** A repeated GQA-8 run showed ≤1.6% drift.
- **Timing method.** Sequential benchmark sweeps on this Mac drift ~±10%. Only the interleaved A/B numbers are used.
- **Training data.** It came from the DailyDialog train split. The 47 dialogs that duplicate test-workload dialogs were removed.

## Artifacts
- Weights (gitignored, `models/kv_heads/`):
  - final GQA-4 attention: `gqa4_distill_long/2026-11-27T023336/attn_weights.safetensors` (fused q/k/v/o, 4-bit)
  - layer-wise k/v: `gqa4_layerwise/2026-11-26T185756/`
- Evaluate: `python/.venv/bin/python python/kv_heads/eval_quality.py --weights <attn_weights.safetensors>`
- Benchmark: `python/.venv/bin/python python/kv_heads/bench.py --weights <attn_weights.safetensors>`

## Possible follow-ups (not planned)
- GQA-2 for a full quality-vs-heads curve, only if time remains after the main attention-method comparison.
