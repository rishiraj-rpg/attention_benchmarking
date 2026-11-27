# Comparison: GQA-8 vs GQA-4-distilled (2026-11-27T015812)

- GQA-8: `results/kv_heads/bench_mac/GQA-8/2026-11-27T013205/bench_Qwen3-1.7B-4bit_GQA-8_2026-11-27T013205.csv`
- GQA-4-distilled: `results/kv_heads/bench_mac/GQA-4-distilled/2026-11-27T014605/bench_Qwen3-1.7B-4bit_GQA-4-distilled_2026-11-27T014605.csv`
- Command: `python/.venv/bin/python python/compare_runs.py results/kv_heads/bench_mac/GQA-8/2026-11-27T013205/bench_Qwen3-1.7B-4bit_GQA-8_2026-11-27T013205.csv results/kv_heads/bench_mac/GQA-4-distilled/2026-11-27T014605/bench_Qwen3-1.7B-4bit_GQA-4-distilled_2026-11-27T014605.csv --labels GQA-8 GQA-4-distilled --out-base results/kv_heads/comparison`

Medians per bucket; diff = (GQA-4-distilled − GQA-8) / GQA-8.

| bucket | n | TTFT ms GQA-8 | TTFT ms GQA-4-distilled | diff | ITL p50 ms GQA-8 | ITL p50 ms GQA-4-distilled | diff | ITL p95 ms GQA-8 | ITL p95 ms GQA-4-distilled | diff | decode tok/s GQA-8 | decode tok/s GQA-4-distilled | diff | total ms GQA-8 | total ms GQA-4-distilled | diff | KV MB GQA-8 | KV MB GQA-4-distilled | diff | peak MB GQA-8 | peak MB GQA-4-distilled | diff |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 10 | 597.4 | 576.6 | -3.5% | 22.7 | 22.0 | -3.3% | 24.9 | 23.9 | -4.2% | 43.3 | 44.9 | +3.7% | 4678.0 | 4513.6 | -3.5% | 15.1 | 7.5 | -50.0% | 1217.8 | 1360.6 | +11.7% |
| 256 | 10 | 967.7 | 930.3 | -3.9% | 23.0 | 22.2 | -3.5% | 25.2 | 24.3 | -3.6% | 42.8 | 44.4 | +3.9% | 5101.1 | 4910.5 | -3.7% | 29.0 | 14.5 | -50.0% | 1420.0 | 1555.5 | +9.5% |
| 512 | 10 | 1890.2 | 1831.6 | -3.1% | 23.7 | 22.8 | -3.7% | 25.9 | 25.1 | -2.8% | 41.5 | 43.0 | +3.6% | 6159.2 | 5951.9 | -3.4% | 58.4 | 29.2 | -50.0% | 1754.9 | 1872.8 | +6.7% |
| 1024 | 10 | 3230.4 | 3107.4 | -3.8% | 25.0 | 27.2 | +8.8% | 27.4 | 30.1 | +10.1% | 39.1 | 36.4 | -7.0% | 7763.9 | 7969.0 | +2.6% | 118.1 | 59.1 | -50.0% | 1690.5 | 1774.9 | +5.0% |
| 2048 | 10 | 6729.9 | 6572.5 | -2.3% | 28.1 | 29.0 | +3.5% | 30.5 | 32.7 | +7.3% | 34.4 | 33.8 | -1.8% | 11875.8 | 11830.2 | -0.4% | 233.4 | 116.7 | -50.0% | 1899.9 | 1935.7 | +1.9% |
| 4096 | 10 | 13925.4 | 14655.5 | +5.2% | 32.0 | 31.2 | -2.5% | 37.6 | 35.3 | -6.0% | 28.5 | 31.5 | +10.6% | 20260.2 | 20264.8 | +0.0% | 470.0 | 235.0 | -50.0% | 2075.2 | 2000.0 | -3.6% |

Per-thread checks:

- Threads in both runs: 60
- KV cache bytes identical: 0/60
- Prompt token counts identical: 60/60
- Replies word-for-word identical: 1/180

## Observations

_(fill in)_


## Observations (added after the run)
- **KV cache is exactly -50% at every bucket.** Prompt tokens match 60/60.
- **The sequential sweep shows almost no speed change.** ITL p50 is -3% at ≤512, +9% at 1024, +3% at 2048 and -3% at 4096, which is within run-to-run noise. Decode tok/s moves by -7% to +11%.
- **That under-reports the real gain; it is an order/thermal artifact.** GQA-4 ran second, 12 min after GQA-8, and `pmset` only flags hard throttling.
  - `python/kv_heads/sdpa_micro.py`, the attention kernel alone at 4096 tokens: 8 heads 10.9 ms, 4 heads 6.6 ms, 1 head 6.2 ms per decode step (28 layers). At 1024: 3.1 / 2.4 / 2.0 ms.
  - `python/kv_heads/decode_ab.py`, the real model with configs interleaved (6 rounds × 20 steps): at 4096, **GQA-8 36.2 vs GQA-4 31.4 ms/token (-13%)**. At 128: 25.1 vs 24.1 ms (-4%).
  - So GQA-4 saves ~4-5 ms/token at 4096. The rest of the step is weight-bandwidth bound (~1 GB of 4-bit weights) and unchanged. MQA-1 would add little: 6.2 vs 6.6 ms kernel time.
- **Peak memory is not comparable in this run.** The distilled weights are loaded lazily (`mx.load`) and materialise during the GQA-4 sweep, adding ~140 MB at small buckets. The net at 4096 is -75 MB despite -224 MB of KV.
- **Fix for a rerun:** evaluate all weights before timing and alternate configs per thread (ABBA), not one full sweep per config.
- TTFT: -2% to -4% at ≤2048, +5% at 4096. Prefill is compute-bound, so KV heads matter little.
