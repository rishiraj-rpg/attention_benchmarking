# KV-head reduction experiment: running log

Separate experiment (not one of the 4 attention methods). Code: `python/kv_heads/`. Each run has
its own folder with full NOTES.md; this file collects the key observations and decisions in order.

## 2026-11-26: Step 1 validation (`validation/2026-11-26T171304/`)
- Mean-pooling conversion is mechanically correct:
  - Shapes, cache (1, n, T, 128) and KV bytes/token (112 / 56 / 28 / 14 KiB) all as expected.
  - GQA-8 bypass is bit-exact vs. stock.
  - Exact head-mapping test (`check_mapping.py`) gives Δlogit 0.
- Training-free GQA-4 / GQA-2 / MQA-1 output gibberish (0/60 greedy tokens match).
- Re-pack (dequantize → requantize, no pooling) changes 16% of packed 4-bit values. Greedy decoding diverges after 28 tokens, but replies stay fluent.

## 2026-11-26: Decision
- Quality metrics on gibberish are meaningless, so recover quality first.
- Use distillation toward GQA-8 (the teacher), not LoRA SFT on DailyDialog. This keeps the baseline untouched and the comparison fair.
- Order: layer-wise K/V reconstruction first, LoRA distillation only if needed.
- All compute stays on the M1 Mac in MLX; no Unity/PyTorch port.

## 2026-11-26: Step 0 diagnostic (`diagnostic/2026-11-26T175505/`)
Held-out DailyDialog **validation** split, 16 seqs × 4 dialogs, 9,895 tokens.

| Config | K / V heads | PPL | KL vs GQA-8 | top-1 agree |
|---|---|---|---|---|
| GQA-8 | 8 / 8 | 124.8 | 0 | 100% |
| re-pack | 8 / 8 | 124.0 | 0.012 | 96.3% |
| V-only-4 | 8 / 4 | 1,383 | 4.5 | 24.6% |
| K-only-4 | 4 / 8 | 232,795 | 10.0 | 15.1% |
| GQA-4 | 4 / 4 | 244,177 | 10.8 | 1.6% |
| GQA-2 | 2 / 2 | 614,979 | 11.8 | 0.6% |
| MQA-1 | 1 / 1 | 4.7M | 14.2 | 0.1% |
| K-only-1 / V-only-1 | 1/8, 8/1 | 3.6M / 3.3M | 13.0 / 13.6 | 0.9% / 0.1% |

- Re-pack is nearly free, so requantization is not the problem. The step 1 greedy divergence was a harmless near-tie.
- **K pooling is the main break.** K-only-4 is almost as bad as full GQA-4. V pooling hurts less but is still unusable (11× perplexity at 4 heads, as bad as K at 1 head).
- Damage grows with the pooling factor. Recovery must train both K and V. Start with GQA-4.
- Absolute PPL is high because all DailyDialog chat tokens are scored. Compare only relative to GQA-8.
- Runtime was ~25 min, 2.5× the estimate. Later estimates are scaled accordingly.

## 2026-11-26: Step 1 layer-wise K/V recovery, GQA-4 (`recovery/2026-11-26T185756/`)
- Calibration: DailyDialog train, 84 × 512-token chunks (8 holdout). **47 train dialogs dropped as exact duplicates of test-workload dialogs.**
- Per layer: train pooled k/v (fp32, mean init) to match the GQA-8 attention-block output on the recovered model's own inputs. 300 Adam steps, lr 1e-4 (1e-4 ≈ 3e-4 > 1e-3 on layer 0). Then 4-bit requantization.

| Config | PPL (val) | KL vs GQA-8 | top-1 |
|---|---|---|---|
| GQA-8 | 124.8 | 0 | 100% |
| re-pack | 124.0 | 0.012 | 96.3% |
| GQA-4 mean-pooled | 244,177 | 10.84 | 1.6% |
| **GQA-4 layer-wise recovered** | **166.3** | **1.35** | **60.8%** |

- Huge recovery, but not usable yet: replies are fluent but off-topic or repetitive, and one leaks `</think>`.
- The per-layer error floor (0.13-0.32 rel. MSE) is a capacity limit, and errors add up across layers.
- Next candidate: step 3, end-to-end distillation (KL to GQA-8) starting from these weights.
- Weights: `models/kv_heads/gqa4_layerwise/2026-11-26T185756/` (gitignored). Recovery 22 min + eval 12 min.

## 2026-11-26: Step 3 LoRA distillation, GQA-4: setup and timing trials
- Script `python/kv_heads/distill_lora.py`:
  - Student: step 1 k/v + LoRA r=16 (scale 20) on q/k/v/o, 5.96M params.
  - Teacher: stock GQA-8 in the same model (projections swapped per pass).
  - Loss: full-vocab KL(teacher‖student).
  - Data: all DailyDialog train minus the 47 test duplicates, 1.88M tokens.
- Timing trials (lr 2e-5):

| Setting | s/step | tok/s | peak mem | note |
|---|---|---|---|---|
| chunk 512 | 42.8 | 12 | 4.98 GB | swapping on 8 GB, 1 epoch ≈ 44 h |
| chunk 512 + grad checkpoint | 24.9 | 21 | 3.53 GB | still swapping |
| **chunk 256 + grad checkpoint** | **4.0** | **64** | **2.26 GB** | no swap, chosen |

- Early signal: holdout KL 1.26 → 0.65 after just 31 steps (chunk 512). Distillation corrects the accumulated layer-wise error quickly.
- Launched: 3000 steps × 256 tokens (0.77M tokens, ~0.4 epoch), eval every 250 steps, ~3.5 h + ~15 min eval.

## 2026-11-27: Step 3 result, GQA-4 distilled (`distill/2026-11-26T202730/`)

| Config | KL vs GQA-8 (val) | top-1 | PPL (val, all tokens) | NLL on regular tokens* |
|---|---|---|---|---|
| GQA-8 | 0 | 100% | 124.8 | 1.985 |
| GQA-4 layer-wise (step 1) | 1.35 | 60.8% | 166.3 | n/a |
| **GQA-4 distilled** | **0.67** | **70.5%** | 53.5 (artifact) | **2.100** (≈ +12% PPL) |

\*Tokens where GQA-8's NLL ≤ 8 (79%), from `python/kv_heads/nll_breakdown.py`.
- Replies are now sensible and on-topic but blander than GQA-8's. No `</think>` leak, no repetition.
- Holdout KL flattens at ~0.47 after ~2000 steps. Training took 247 min, thermal nominal.
- **Whole-sequence perplexity is misleading on this set.** GQA-8 is confidently wrong on turn-boundary tokens (`user`/`assistant`/`<|im_end|>`), which carry 48% of its NLL, and the smoother student scores better there. Use KL/top-1 and reference-reply perplexity instead.
- Next: step 2-style evaluation on the test workload (reference-reply perplexity, KL, app-style replies), then the speed/memory benchmark.

## 2026-11-27: Quality on the test workload, GQA-8 vs GQA-4 distilled (`quality_mac/2026-11-27T005856/`)

| Bucket | KL vs GQA-8 (median) | top-1 | threads with `</think>` leak | KV MB (8 → 4 heads) |
|---|---|---|---|---|
| 128 | 0.94 | 62% | 0/10 | 14.4 → 7.2 |
| 256 | 1.24 | 55% | 1/10 | 27.7 → 13.8 |
| 512 | 1.25 | 56% | 0/10 | 55.7 → 27.8 |
| 1024 | 1.66 | 59% | 10/10 | 113 → 56 |
| 2048 | 2.42 | 40% | 9/10 | 223 → 111 |
| 4096 | 2.80 | 42% | 10/10 | 448 → 224 |

- **Usable at ≤512 tokens, not at ≥1024**, where `</think>` leaks appear in almost every thread and KL more than doubles. The likely cause is distillation on 256-token chunks only, so long context was never trained.
- Reference-reply perplexity (GQA-4 61.6 vs GQA-8 313.9) shows the same smoothing artifact as before (unverified per token). Not used as evidence.
- Next candidate: distill on long app-format sequences (1k-4k tokens, system prompt + thread + generation prompt), computing KL only on a subset of positions (e.g. the last ~256) so full-vocab logits fit in 8 GB.

## 2026-11-27: Step 4 Mac benchmark, GQA-8 vs GQA-4 distilled (`bench_mac/`, `comparison/2026-11-27T015812/`)
- Sequential sweeps (GQA-8 first, then GQA-4, 60 threads each, same procedure as `bench_mac.py`):
  - KV is -50% everywhere.
  - ITL / decode / TTFT changes are within ±10% with no consistent sign. This is confounded by run order/thermal.
  - Peak memory is confounded by lazy weight loading (+140 MB for GQA-4 at small buckets).
- Controlled checks:

| Measurement | 8 KV heads | 4 KV heads | 1 KV head |
|---|---|---|---|
| SDPA kernel, 28 layers, 4096 tok (`sdpa_micro.py`) | 10.9 ms | 6.6 ms | 6.2 ms |
| SDPA kernel, 28 layers, 1024 tok | 3.1 ms | 2.4 ms | 2.0 ms |
| Real model decode, 4096 tok, interleaved (`decode_ab.py`) | 36.2 ms | **31.4 ms (-13%)** | n/a |
| Real model decode, 128 tok, interleaved | 25.1 ms | 24.1 ms (-4%) | n/a |

- **Real but small decode gain at long context.** Halving KV heads saves ~4-5 ms of ~36 ms per token at 4096. Weight reads (~1 GB) dominate the rest. Going to MQA-1 would barely help further: kernel 6.6 → 6.2 ms.
- **Method lesson:** for A/B speed comparisons, materialise weights first and interleave configs per thread. Sequential sweeps drift by ~10% on this Mac.

## 2026-11-27: Step 4 rerun, interleaved A/B benchmark (`bench_mac/*/2026-11-27T020624/`, `comparison/2026-11-27T022738/`)
- `bench.py` was changed: weights of both configs are materialised before timing, and each thread runs both configs back to back in alternating order.

| Bucket | ITL p50 ms | Decode tok/s | TTFT ms | Total 3 replies ms | KV MB | Peak MB |
|---|---|---|---|---|---|---|
| 128 | 22.8 → 22.1 (-3.0%) | 43.2 → 44.6 (+3.3%) | 598 → 576 (-3.6%) | 4695 → 4546 (-3.2%) | 15.1 → 7.5 | 1383 → 1361 |
| 256 | 23.1 → 22.3 (-3.4%) | 42.5 → 44.2 (+4.1%) | 967 → 931 (-3.7%) | 5131 → 4937 (-3.8%) | 29.0 → 14.5 | 1585 → 1555 |
| 512 | 23.7 → 22.7 (-4.3%) | 41.1 → 43.1 (+5.0%) | 1889 → 1828 (-3.2%) | 6201 → 5934 (-4.3%) | 58.4 → 29.2 | 1920 → 1873 |
| 1024 | 25.2 → 23.6 (-6.2%) | 38.8 → 41.4 (+6.8%) | 3228 → 3097 (-4.1%) | 7799 → 7373 (-5.5%) | 118 → 59 | 1856 → 1775 |
| 2048 | 28.2 → 25.5 (-9.6%) | 34.5 → 38.2 (+10.7%) | 6728 → 6463 (-3.9%) | 11880 → 11080 (-6.8%) | 233 → 117 | 2065 → 1936 |
| 4096 | 32.1 → 27.9 (-13.3%) | 28.8 → 34.9 (+21.0%) | 14400 → 13530 (-6.1%) | 20190 → 18520 (-8.3%) | 470 → 235 | 2240 → 2000 |

- **Halving KV heads gives:**
  - -50% KV memory.
  - Up to -13% ITL / +21% decode tok/s and -8% total reply time at 4096 tokens.
  - Only -3-4% at ≤512 tokens.
  - -240 MB peak memory at 4096.
- Decode stays dominated by ~1 GB of 4-bit weight reads. MQA-1 would add little speed (kernel 6.6 → 6.2 ms).
- **Trade-off today:** the context lengths where GQA-4 is clearly faster (≥2048) are exactly where distilled GQA-4's quality fails. Long-context distillation would be needed to make the speed gain usable.
