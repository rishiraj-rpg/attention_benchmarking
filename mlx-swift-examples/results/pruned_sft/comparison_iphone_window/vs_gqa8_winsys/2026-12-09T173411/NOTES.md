# Comparison: gqa8_winsys vs pruned_winsys (2026-12-09T173411)

- gqa8_winsys: `results/sliding/bench_iphone/Window+sys-1024/2026-12-01T165209/bench_Qwen3-1.7B-4bit_window+sys-1024_2026-12-01T165209.csv`
- pruned_winsys: `results/pruned_sft/bench_iphone/window+sys-1024/2026-12-09T192809/bench_b1-w5568-4bit-v69k-dwq_window+sys-1024_2026-12-09T192809.csv`
- Command: `python/.venv/bin/python python/compare_runs.py results/sliding/bench_iphone/Window+sys-1024/2026-12-01T165209/bench_Qwen3-1.7B-4bit_window+sys-1024_2026-12-01T165209.csv results/pruned_sft/bench_iphone/window+sys-1024/2026-12-09T192809/bench_b1-w5568-4bit-v69k-dwq_window+sys-1024_2026-12-09T192809.csv --labels gqa8_winsys pruned_winsys --out-base results/pruned_sft/comparison_iphone_window/vs_gqa8_winsys`

Medians per bucket; diff = (pruned_winsys − gqa8_winsys) / gqa8_winsys.

| bucket | n | TTFT ms gqa8_winsys | TTFT ms pruned_winsys | diff | ITL p50 ms gqa8_winsys | ITL p50 ms pruned_winsys | diff | ITL p95 ms gqa8_winsys | ITL p95 ms pruned_winsys | diff | decode tok/s gqa8_winsys | decode tok/s pruned_winsys | diff | total ms gqa8_winsys | total ms pruned_winsys | diff | KV MB gqa8_winsys | KV MB pruned_winsys | diff | peak MB gqa8_winsys | peak MB pruned_winsys | diff |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 10 | 772.0 | 656.1 | -15.0% | 40.7 | 34.5 | -15.3% | 42.1 | 35.7 | -15.2% | 23.9 | 28.2 | +17.8% | 8151.4 | 6933.7 | -14.9% | 15.1 | 15.4 | +2.3% | 1111.3 | 938.3 | -15.6% |
| 256 | 10 | 1252.7 | 1112.8 | -11.2% | 41.1 | 34.6 | -15.7% | 42.5 | 35.9 | -15.4% | 23.7 | 28.0 | +18.2% | 8751.9 | 7464.9 | -14.7% | 29.0 | 29.6 | +2.0% | 1242.7 | 1048.8 | -15.6% |
| 512 | 10 | 2444.6 | 2031.0 | -16.9% | 41.9 | 35.4 | -15.5% | 43.1 | 37.1 | -14.0% | 23.2 | 27.3 | +17.6% | 10046.3 | 8505.1 | -15.3% | 58.4 | 59.1 | +1.2% | 1509.1 | 1226.7 | -18.7% |
| 1024 | 10 | 4194.4 | 3924.6 | -6.4% | 43.4 | 37.0 | -14.6% | 44.4 | 38.5 | -13.4% | 22.4 | 26.2 | +16.9% | 12088.0 | 10705.2 | -11.4% | 117.4 | 117.4 | +0.0% | 1445.1 | 1281.5 | -11.3% |
| 2048 | 10 | 8757.0 | 7977.3 | -8.9% | 43.5 | 36.9 | -15.2% | 44.7 | 38.3 | -14.3% | 22.4 | 26.4 | +17.6% | 16691.9 | 14697.9 | -11.9% | 117.4 | 117.4 | +0.0% | 1597.9 | 1365.1 | -14.6% |
| 4096 | 10 | 17274.2 | 15928.7 | -7.8% | 43.3 | 36.8 | -15.1% | 44.6 | 38.2 | -14.5% | 22.5 | 26.4 | +17.5% | 25141.4 | 22635.0 | -10.0% | 117.4 | 117.4 | +0.0% | 1564.3 | 1365.1 | -12.7% |

Per-thread checks:

- Threads in both runs: 60
- KV cache bytes identical: 28/60
- Prompt token counts identical: 0/60
- Replies word-for-word identical: 0/180

## Observations

_(fill in)_
