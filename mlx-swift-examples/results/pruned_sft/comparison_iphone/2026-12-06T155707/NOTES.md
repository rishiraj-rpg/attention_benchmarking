# Comparison: gqa8 vs pruned_sft (2026-12-06T155707)

- gqa8: `results/sliding/bench_iphone/Baseline/2026-12-01T182728/bench_Qwen3-1.7B-4bit_baseline_2026-12-01T182728.csv`
- pruned_sft: `results/pruned_sft/bench_iphone/2026-12-06T162756/bench_b1-w5568-4bit-v69k-dwq_baseline_2026-12-06T162756.csv`
- Command: `python/.venv/bin/python python/compare_runs.py results/sliding/bench_iphone/Baseline/2026-12-01T182728/bench_Qwen3-1.7B-4bit_baseline_2026-12-01T182728.csv results/pruned_sft/bench_iphone/2026-12-06T162756/bench_b1-w5568-4bit-v69k-dwq_baseline_2026-12-06T162756.csv --labels gqa8 pruned_sft --out-base results/pruned_sft/comparison_iphone`

Medians per bucket; diff = (pruned_sft − gqa8) / gqa8.

| bucket | n | TTFT ms gqa8 | TTFT ms pruned_sft | diff | ITL p50 ms gqa8 | ITL p50 ms pruned_sft | diff | ITL p95 ms gqa8 | ITL p95 ms pruned_sft | diff | decode tok/s gqa8 | decode tok/s pruned_sft | diff | total ms gqa8 | total ms pruned_sft | diff | KV MB gqa8 | KV MB pruned_sft | diff | peak MB gqa8 | peak MB pruned_sft | diff |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 10 | 775.9 | 658.6 | -15.1% | 40.4 | 34.2 | -15.4% | 41.5 | 35.4 | -14.6% | 24.1 | 28.5 | +18.0% | 8105.8 | 6873.9 | -15.2% | 15.1 | 15.4 | +2.3% | 1119.5 | 946.1 | -15.5% |
| 256 | 10 | 1249.8 | 1120.2 | -10.4% | 40.8 | 34.7 | -15.0% | 41.7 | 36.3 | -12.9% | 23.9 | 28.0 | +17.2% | 8730.8 | 7469.6 | -14.4% | 29.0 | 29.6 | +2.0% | 1230.8 | 1051.5 | -14.6% |
| 512 | 10 | 2450.6 | 1997.5 | -18.5% | 42.1 | 35.6 | -15.5% | 43.2 | 37.0 | -14.3% | 23.1 | 27.3 | +17.9% | 10074.2 | 8497.5 | -15.7% | 58.4 | 59.1 | +1.2% | 1486.8 | 1219.5 | -18.0% |
| 1024 | 10 | 4196.6 | 3893.9 | -7.2% | 44.8 | 37.4 | -16.5% | 45.9 | 38.8 | -15.4% | 21.7 | 25.9 | +19.5% | 12357.2 | 10715.2 | -13.3% | 118.1 | 119.1 | +0.8% | 1395.8 | 1237.7 | -11.3% |
| 2048 | 10 | 8753.2 | 7956.8 | -9.1% | 48.2 | 41.4 | -14.2% | 49.3 | 43.0 | -12.9% | 20.1 | 23.4 | +16.3% | 17618.6 | 15568.8 | -11.6% | 233.4 | 235.8 | +1.0% | 1663.5 | 1388.7 | -16.5% |
| 4096 | 10 | 18014.5 | 16781.5 | -6.8% | 57.3 | 51.0 | -11.1% | 58.6 | 52.3 | -10.9% | 16.9 | 18.9 | +12.0% | 28378.0 | 26097.2 | -8.0% | 470.0 | 473.2 | +0.7% | 2051.7 | 1838.1 | -10.4% |

Per-thread checks:

- Threads in both runs: 60
- KV cache bytes identical: 0/60
- Prompt token counts identical: 0/60
- Replies word-for-word identical: 0/180

## Observations

- Different model, not an attention method: Pruned SFT = Qwen3-1.7B SFT v0 (keyboard repo), 9.4 % MLP neurons removed
  (intermediate 5568), vocab trimmed to 68,896, 4-bit scales corrected. Same attention (GQA-8), Baseline full cache,
  `OwnQwen3Model`, app reply prompt (not its SFT prompt), 3 x 60 tokens ignoreEOS. Quality not comparable.
- Speed: decode +12 to +20 %, ITL p50 -11 to -17 %, TTFT -7 to -19 %, total -8 to -16 %. Gains shrink at 4096
  where attention over the KV cache (unchanged) is a larger share of the work.
- Memory: peak -10 to -18 % (about 170-270 MB less); weights 817 vs 968 MB.
- KV cache +0.7 to +2.3 %: same attention, but the trimmed tokenizer makes every thread a few tokens longer
  (prompt tokens equal 0/60). Not a KV regression.
- Replies differ 180/180: different model and tokenizer, expected.
- `</think>` leak: think_leaked true in 29/60 rows (128: 0/10, 256: 3, 512: 4, 1024: 5, 2048: 8, 4096: 9). The app
  strips everything up to the last `</think>` (LLMEvaluator.swift ReplyGenerator); 0/180 shown replies contain it.
  Cause: app prompt is not the model's SFT prompt (keyboard repo eval/common.py build_messages "single").
- Thermal: thermal_end fair in 26/60 rows; wall time 160 min (mostly cool-down waits) vs 58 min for GQA-8.
