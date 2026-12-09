# Final experiment: Pruned SFT + Window+sys-1024 on the iPhone (2026-12-09)

Slide 18 projected the combination; this is the measurement.

- Run: `results/pruned_sft/bench_iphone/window+sys-1024/2026-12-09T192809/` (iPhone 13 Pro, Release, plugged in,
  60 threads x 3 replies x 60 tokens ignoreEOS, sequential decode, seeded). App: Model = Pruned SFT,
  Attention = Window+sys, budget 1024 (sinks = system block, 76 tokens with the trimmed tokenizer).
- Pairwise tables (medians per bucket), `python/compare_runs.py`:
  - `vs_gqa8/2026-12-09T173410` — vs GQA-8 Baseline (`results/sliding/bench_iphone/Baseline/2026-12-01T182728`)
  - `vs_pruned/2026-12-09T173411` — vs Pruned Baseline (`results/pruned_sft/bench_iphone/2026-12-06T162756`)
  - `vs_gqa8_winsys/2026-12-09T173411` — vs GQA-8 Window+sys-1024 (`results/sliding/bench_iphone/Window+sys-1024/2026-12-01T165209`)

## Headline (vs GQA-8 Baseline)

| | 128 tokens | 1K tokens | 4K tokens | Slide 18 projection (4K) |
|---|---|---|---|---|
| Time per token (ITL p50) | 40.4 → 34.5 ms (−15%) | 44.8 → 37.0 ms (−17%) | 57.3 → 36.8 ms (**−36%**) | ≈ 37 ms (−35%) |
| Decode tok/s | +17% | +21% | **+57%** | |
| Total, 3 replies | −15% | −13% | **−20%** (28.4 → 22.6 s) | |
| TTFT | −15% | −7% | −12% | |
| Peak memory | −16% | −8% | **−34%** (2.05 → 1.37 GB) | ≈ −30% |
| KV cache | 15 MB (+2%) | 117 MB (−1%) | 117 MB (−75%) | 117 MB |

## Observations

- Projection confirmed: at 4K ITL −36% (projected −35%), peak −34% (projected −30%). The two savings stack
  (0.89 x 0.76 ≈ 0.68 expected from the separate runs; measured 0.64).
- ITL is flat from 1K to 4K (37.0 / 36.9 / 36.8 ms): with the cache capped at 1024 keys, a 4K thread decodes
  like a 1K thread on the pruned model (Pruned Baseline at 1K: 37.4 ms).
- vs Pruned Baseline: identical below the budget (128–512: all metrics within ±2%, 112/180 replies
  word-for-word equal, all from non-evicting threads, seeded sampler), then ITL −11% at 2K and −28% at 4K,
  total −13% and peak −26% at 4K. Same pattern as the window on GQA-8.
- vs GQA-8 Window+sys-1024: the pruning gain is constant across lengths (ITL −15%, peak −11 to −19%,
  total −10 to −15%), because the window removes the length-dependent part and pruning the per-token weight reads.
- Total time gains less than ITL (−20% at 4K): TTFT (prefill) is still 16 s at 4K; the window only shrinks
  attention in prefill, pruning only the MLP share.
- KV 117.4 MB (= 112 MiB = 1024 tokens x 28 layers x 8 KV heads x 128 x 2 x fp16) at 1K/2K/4K: cache physically
  capped. 1K bucket already evicts (prompts ~1040 tokens).
- `</think>` leaks: 27/60 rows (Pruned Baseline 29/60); stripped in the app. Not caused by the window.
- Thermal: start nominal 59/60; end nominal 37, fair 21, serious 2 (b4096_05, b4096_07; their ITL 36.8 /
  37.1 ms, same as the rest). Wall time 82 min (Pruned Baseline: 160 min).
- Quality (Mac, `results/pruned_sft/quality_mac/2026-12-09T173748`): KL vs Pruned Baseline median 0.002 / 0.038 /
  0.082 at 1K / 2K / 4K (stock model's window: 0.24 at 4K); top-1 87% at 4K; ref PPL +5% at 4K.
- Recall (Mac, `results/pruned_sft/recall_mac/2026-12-09T142914`): greedy, 2–4K: Pruned Baseline 30%, Pruned + window 0%
  (fact evicted); overall 30% vs 12%; no-fact control 0%. Pruned SFT hedges ("I can't recall…") with the app prompt,
  so its recall is low even at 128 tokens (40%); stock Qwen3-1.7B Baseline: 87%.
- Mac equivalence (`results/pruned_sft/equivalence_mac/2026-12-09T142522`): budget ≥ tokens → exactly Pruned Baseline.

## Slide 18, measured

| | GQA-8 | Window+sys | Pruned SFT | Both (measured) |
|---|---|---|---|---|
| Time per token, 4K | 57.3 ms | 43.3 ms (−24%) | 51.0 ms (−11%) | **36.8 ms (−36%)** |
| Time per token, 128 | 40.4 ms | ~0% | 34.2 ms (−15%) | **34.5 ms (−15%)** |
| Peak memory, 4K | 2.05 GB | −24% | −10% | **1.37 GB (−34%)** |
| KV cache / weights | 470 / 968 MB | 117 / 968 MB | 470 / 817 MB | 117 / 817 MB |
| Quality (KL vs own Baseline, 4K) | reference | 0.24 | +0.11 judge vs 4-bit | **0.08** |
| Recall at 2–4K | 70–90% | 0% | 30% (hedges) | **0%** |
