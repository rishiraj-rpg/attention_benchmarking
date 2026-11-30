# Comparison: GQA-8-stock vs GQA-4-distilled (2026-11-29T235630)

- GQA-8-stock: `results/kv_heads/bench_iphone/GQA-8-stock/2026-11-29T172713/bench_Qwen3-1.7B-4bit_baseline_2026-11-29T172713.csv`
- GQA-4-distilled: `results/kv_heads/bench_iphone/GQA-4-distilled-own/2026-11-29T160327/bench_Qwen3-1.7B-4bit-GQA4-distilled_baseline_2026-11-29T160327.csv`
- Command: `python/.venv/bin/python python/compare_runs.py results/kv_heads/bench_iphone/GQA-8-stock/2026-11-29T172713/bench_Qwen3-1.7B-4bit_baseline_2026-11-29T172713.csv results/kv_heads/bench_iphone/GQA-4-distilled-own/2026-11-29T160327/bench_Qwen3-1.7B-4bit-GQA4-distilled_baseline_2026-11-29T160327.csv --labels GQA-8-stock GQA-4-distilled --out-base results/kv_heads/comparison_iphone`

Medians per bucket; diff = (GQA-4-distilled − GQA-8-stock) / GQA-8-stock.

| bucket | n | TTFT ms GQA-8-stock | TTFT ms GQA-4-distilled | diff | ITL p50 ms GQA-8-stock | ITL p50 ms GQA-4-distilled | diff | ITL p95 ms GQA-8-stock | ITL p95 ms GQA-4-distilled | diff | decode tok/s GQA-8-stock | decode tok/s GQA-4-distilled | diff | total ms GQA-8-stock | total ms GQA-4-distilled | diff | KV MB GQA-8-stock | KV MB GQA-4-distilled | diff | peak MB GQA-8-stock | peak MB GQA-4-distilled | diff |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 10 | 776.0 | 750.4 | -3.3% | 40.6 | 39.4 | -2.9% | 41.6 | 40.4 | -3.0% | 24.0 | 24.8 | +3.1% | 8125.3 | 7882.5 | -3.0% | 15.1 | 7.5 | -50.0% | 1119.5 | 1066.2 | -4.8% |
| 256 | 10 | 1258.2 | 1211.8 | -3.7% | 40.9 | 39.5 | -3.7% | 42.0 | 40.4 | -3.8% | 23.8 | 24.7 | +3.9% | 8699.2 | 8369.2 | -3.8% | 29.0 | 14.5 | -50.0% | 1230.8 | 1172.9 | -4.7% |
| 512 | 10 | 2450.4 | 2367.2 | -3.4% | 42.6 | 40.4 | -5.2% | 44.0 | 41.6 | -5.5% | 22.8 | 24.1 | +5.5% | 10118.3 | 9677.2 | -4.4% | 58.4 | 29.2 | -50.0% | 1486.8 | 1404.6 | -5.5% |
| 1024 | 10 | 4194.8 | 4056.2 | -3.3% | 44.9 | 42.5 | -5.2% | 46.0 | 43.3 | -5.8% | 21.7 | 22.9 | +5.9% | 12385.0 | 11773.3 | -4.9% | 118.1 | 59.1 | -50.0% | 1395.8 | 1313.5 | -5.9% |
| 2048 | 10 | 8757.2 | 8403.2 | -4.0% | 48.3 | 43.6 | -9.7% | 49.6 | 44.7 | -9.8% | 20.0 | 22.3 | +11.4% | 17622.2 | 16348.5 | -7.2% | 233.4 | 116.7 | -50.0% | 1663.5 | 1464.0 | -12.0% |
| 4096 | 10 | 17967.8 | 17183.2 | -4.4% | 57.1 | 48.4 | -15.3% | 58.2 | 49.4 | -15.2% | 17.0 | 20.1 | +18.5% | 28403.0 | 25990.8 | -8.5% | 470.0 | 235.0 | -50.0% | 2051.7 | 1561.4 | -23.9% |

Per-thread checks:

- Threads in both runs: 60
- KV cache bytes identical: 0/60
- Prompt token counts identical: 60/60
- Replies word-for-word identical: 1/180

## Observations

- Same comparison against the 3rd run (GQA-8 stock) instead of run 1: ITL -15.3% at 4096, total -8.5%, peak -24%. It matches the run-1 comparison within ~0.5 percentage points. GQA-4 ran between the two GQA-8 runs, so the result does not depend on which baseline is used.
