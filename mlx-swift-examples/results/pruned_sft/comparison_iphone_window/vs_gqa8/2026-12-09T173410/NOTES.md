# Comparison: gqa8 vs pruned_winsys (2026-12-09T173410)

- gqa8: `results/sliding/bench_iphone/Baseline/2026-12-01T182728/bench_Qwen3-1.7B-4bit_baseline_2026-12-01T182728.csv`
- pruned_winsys: `results/pruned_sft/bench_iphone/window+sys-1024/2026-12-09T192809/bench_b1-w5568-4bit-v69k-dwq_window+sys-1024_2026-12-09T192809.csv`
- Command: `python/.venv/bin/python python/compare_runs.py results/sliding/bench_iphone/Baseline/2026-12-01T182728/bench_Qwen3-1.7B-4bit_baseline_2026-12-01T182728.csv results/pruned_sft/bench_iphone/window+sys-1024/2026-12-09T192809/bench_b1-w5568-4bit-v69k-dwq_window+sys-1024_2026-12-09T192809.csv --labels gqa8 pruned_winsys --out-base results/pruned_sft/comparison_iphone_window/vs_gqa8`

Medians per bucket; diff = (pruned_winsys − gqa8) / gqa8.

| bucket | n | TTFT ms gqa8 | TTFT ms pruned_winsys | diff | ITL p50 ms gqa8 | ITL p50 ms pruned_winsys | diff | ITL p95 ms gqa8 | ITL p95 ms pruned_winsys | diff | decode tok/s gqa8 | decode tok/s pruned_winsys | diff | total ms gqa8 | total ms pruned_winsys | diff | KV MB gqa8 | KV MB pruned_winsys | diff | peak MB gqa8 | peak MB pruned_winsys | diff |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 10 | 775.9 | 656.1 | -15.4% | 40.4 | 34.5 | -14.7% | 41.5 | 35.7 | -13.9% | 24.1 | 28.2 | +16.9% | 8105.8 | 6933.7 | -14.5% | 15.1 | 15.4 | +2.3% | 1119.5 | 938.3 | -16.2% |
| 256 | 10 | 1249.8 | 1112.8 | -11.0% | 40.8 | 34.6 | -15.2% | 41.7 | 35.9 | -13.8% | 23.9 | 28.0 | +17.4% | 8730.8 | 7464.9 | -14.5% | 29.0 | 29.6 | +2.0% | 1230.8 | 1048.8 | -14.8% |
| 512 | 10 | 2450.6 | 2031.0 | -17.1% | 42.1 | 35.4 | -15.8% | 43.2 | 37.1 | -14.1% | 23.1 | 27.3 | +18.1% | 10074.2 | 8505.1 | -15.6% | 58.4 | 59.1 | +1.2% | 1486.8 | 1226.7 | -17.5% |
| 1024 | 10 | 4196.6 | 3924.6 | -6.5% | 44.8 | 37.0 | -17.3% | 45.9 | 38.5 | -16.2% | 21.7 | 26.2 | +20.7% | 12357.2 | 10705.2 | -13.4% | 118.1 | 117.4 | -0.6% | 1395.8 | 1281.5 | -8.2% |
| 2048 | 10 | 8753.2 | 7977.3 | -8.9% | 48.2 | 36.9 | -23.5% | 49.3 | 38.3 | -22.4% | 20.1 | 26.4 | +31.1% | 17618.6 | 14697.9 | -16.6% | 233.4 | 117.4 | -49.7% | 1663.5 | 1365.1 | -17.9% |
| 4096 | 10 | 18014.5 | 15928.7 | -11.6% | 57.3 | 36.8 | -35.8% | 58.6 | 38.2 | -34.9% | 16.9 | 26.4 | +56.5% | 28378.0 | 22635.0 | -20.2% | 470.0 | 117.4 | -75.0% | 2051.7 | 1365.1 | -33.5% |

Per-thread checks:

- Threads in both runs: 60
- KV cache bytes identical: 1/60
- Prompt token counts identical: 0/60
- Replies word-for-word identical: 0/180

## Observations

_(fill in)_
