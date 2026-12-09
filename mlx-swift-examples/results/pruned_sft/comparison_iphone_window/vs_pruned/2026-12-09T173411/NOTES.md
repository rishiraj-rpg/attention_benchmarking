# Comparison: pruned vs pruned_winsys (2026-12-09T173411)

- pruned: `results/pruned_sft/bench_iphone/2026-12-06T162756/bench_b1-w5568-4bit-v69k-dwq_baseline_2026-12-06T162756.csv`
- pruned_winsys: `results/pruned_sft/bench_iphone/window+sys-1024/2026-12-09T192809/bench_b1-w5568-4bit-v69k-dwq_window+sys-1024_2026-12-09T192809.csv`
- Command: `python/.venv/bin/python python/compare_runs.py results/pruned_sft/bench_iphone/2026-12-06T162756/bench_b1-w5568-4bit-v69k-dwq_baseline_2026-12-06T162756.csv results/pruned_sft/bench_iphone/window+sys-1024/2026-12-09T192809/bench_b1-w5568-4bit-v69k-dwq_window+sys-1024_2026-12-09T192809.csv --labels pruned pruned_winsys --out-base results/pruned_sft/comparison_iphone_window/vs_pruned`

Medians per bucket; diff = (pruned_winsys − pruned) / pruned.

| bucket | n | TTFT ms pruned | TTFT ms pruned_winsys | diff | ITL p50 ms pruned | ITL p50 ms pruned_winsys | diff | ITL p95 ms pruned | ITL p95 ms pruned_winsys | diff | decode tok/s pruned | decode tok/s pruned_winsys | diff | total ms pruned | total ms pruned_winsys | diff | KV MB pruned | KV MB pruned_winsys | diff | peak MB pruned | peak MB pruned_winsys | diff |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 10 | 658.6 | 656.1 | -0.4% | 34.2 | 34.5 | +0.9% | 35.4 | 35.7 | +0.8% | 28.5 | 28.2 | -0.9% | 6873.9 | 6933.7 | +0.9% | 15.4 | 15.4 | +0.0% | 946.1 | 938.3 | -0.8% |
| 256 | 10 | 1120.2 | 1112.8 | -0.7% | 34.7 | 34.6 | -0.2% | 36.3 | 35.9 | -1.0% | 28.0 | 28.0 | +0.1% | 7469.6 | 7464.9 | -0.1% | 29.6 | 29.6 | +0.0% | 1051.5 | 1048.8 | -0.3% |
| 512 | 10 | 1997.5 | 2031.0 | +1.7% | 35.6 | 35.4 | -0.4% | 37.0 | 37.1 | +0.3% | 27.3 | 27.3 | +0.1% | 8497.5 | 8505.1 | +0.1% | 59.1 | 59.1 | +0.0% | 1219.5 | 1226.7 | +0.6% |
| 1024 | 10 | 3893.9 | 3924.6 | +0.8% | 37.4 | 37.0 | -1.0% | 38.8 | 38.5 | -1.0% | 25.9 | 26.2 | +1.0% | 10715.2 | 10705.2 | -0.1% | 119.1 | 117.4 | -1.4% | 1237.7 | 1281.5 | +3.5% |
| 2048 | 10 | 7956.8 | 7977.3 | +0.3% | 41.4 | 36.9 | -10.9% | 43.0 | 38.3 | -10.8% | 23.4 | 26.4 | +12.7% | 15568.8 | 14697.9 | -5.6% | 235.8 | 117.4 | -50.2% | 1388.7 | 1365.1 | -1.7% |
| 4096 | 10 | 16781.5 | 15928.7 | -5.1% | 51.0 | 36.8 | -27.8% | 52.3 | 38.2 | -27.0% | 18.9 | 26.4 | +39.8% | 26097.2 | 22635.0 | -13.3% | 473.2 | 117.4 | -75.2% | 1838.1 | 1365.1 | -25.7% |

Per-thread checks:

- Threads in both runs: 60
- KV cache bytes identical: 30/60
- Prompt token counts identical: 60/60
- Replies word-for-word identical: 112/180

## Observations

_(fill in)_
