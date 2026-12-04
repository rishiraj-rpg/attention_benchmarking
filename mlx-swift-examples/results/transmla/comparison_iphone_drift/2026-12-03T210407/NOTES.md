# Comparison: GQA-8-1129 vs GQA-8-1201 (2026-12-03T210407)

- GQA-8-1129: `results/kv_heads/bench_iphone/GQA-8-own/2026-11-29T145403/bench_Qwen3-1.7B-4bit_baseline_2026-11-29T145403.csv`
- GQA-8-1201: `results/sliding/bench_iphone/Baseline/2026-12-01T182728/bench_Qwen3-1.7B-4bit_baseline_2026-12-01T182728.csv`
- Command: `python/.venv/bin/python python/compare_runs.py results/kv_heads/bench_iphone/GQA-8-own/2026-11-29T145403/bench_Qwen3-1.7B-4bit_baseline_2026-11-29T145403.csv results/sliding/bench_iphone/Baseline/2026-12-01T182728/bench_Qwen3-1.7B-4bit_baseline_2026-12-01T182728.csv --labels GQA-8-1129 GQA-8-1201 --out-base results/transmla/comparison_iphone_drift`

Medians per bucket; diff = (GQA-8-1201 − GQA-8-1129) / GQA-8-1129.

| bucket | n | TTFT ms GQA-8-1129 | TTFT ms GQA-8-1201 | diff | ITL p50 ms GQA-8-1129 | ITL p50 ms GQA-8-1201 | diff | ITL p95 ms GQA-8-1129 | ITL p95 ms GQA-8-1201 | diff | decode tok/s GQA-8-1129 | decode tok/s GQA-8-1201 | diff | total ms GQA-8-1129 | total ms GQA-8-1201 | diff | KV MB GQA-8-1129 | KV MB GQA-8-1201 | diff | peak MB GQA-8-1129 | peak MB GQA-8-1201 | diff |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 10 | 775.3 | 775.9 | +0.1% | 40.8 | 40.4 | -0.9% | 42.3 | 41.5 | -1.9% | 23.9 | 24.1 | +1.1% | 8200.3 | 8105.8 | -1.2% | 15.1 | 15.1 | +0.0% | 1119.5 | 1119.5 | +0.0% |
| 256 | 10 | 1261.2 | 1249.8 | -0.9% | 40.9 | 40.8 | -0.2% | 42.4 | 41.7 | -1.7% | 23.8 | 23.9 | +0.4% | 8778.2 | 8730.8 | -0.5% | 29.0 | 29.0 | +0.0% | 1230.8 | 1230.8 | +0.0% |
| 512 | 10 | 2451.1 | 2450.6 | -0.0% | 42.2 | 42.1 | -0.2% | 43.3 | 43.2 | -0.4% | 23.0 | 23.1 | +0.3% | 10061.6 | 10074.2 | +0.1% | 58.4 | 58.4 | +0.0% | 1486.8 | 1486.8 | +0.0% |
| 1024 | 10 | 4195.2 | 4196.6 | +0.0% | 44.8 | 44.8 | -0.0% | 46.0 | 45.9 | -0.2% | 21.7 | 21.7 | -0.1% | 12364.8 | 12357.2 | -0.1% | 118.1 | 118.1 | +0.0% | 1395.8 | 1395.8 | +0.0% |
| 2048 | 10 | 8755.7 | 8753.2 | -0.0% | 48.5 | 48.2 | -0.5% | 49.5 | 49.3 | -0.3% | 20.0 | 20.1 | +0.4% | 17618.7 | 17618.6 | -0.0% | 233.4 | 233.4 | +0.0% | 1663.5 | 1663.5 | +0.0% |
| 4096 | 10 | 18004.1 | 18014.5 | +0.1% | 57.2 | 57.3 | +0.1% | 58.8 | 58.6 | -0.3% | 16.9 | 16.9 | -0.1% | 28427.6 | 28378.0 | -0.2% | 470.0 | 470.0 | +0.0% | 2051.7 | 2051.7 | +0.0% |

Per-thread checks:

- Threads in both runs: 60
- KV cache bytes identical: 60/60
- Prompt token counts identical: 60/60
- Replies word-for-word identical: 180/180

## Observations

_(fill in)_

## Observations

- GQA-8 Baseline iPhone runs from 11-29 (kv_heads, GQA-8-own) and 12-01 (sliding, Baseline): all medians within 2%, KV/peak identical. Used to justify comparing MLA (12-03) against the 12-01 Baseline without a re-run.
