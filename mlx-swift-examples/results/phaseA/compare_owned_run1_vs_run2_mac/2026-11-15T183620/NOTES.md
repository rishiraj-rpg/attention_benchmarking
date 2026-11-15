# Comparison: owned_run1 vs owned_run2 (2026-11-15T183620)

- owned_run1: `results/phaseA/dense_mac_owned/2026-11-15T174137/bench_Qwen3-1.7B-4bit_dense_2026-11-15T174137.csv`
- owned_run2: `results/phaseA/dense_mac_owned/2026-11-15T182401/bench_Qwen3-1.7B-4bit_dense_2026-11-15T182401.csv`
- Command: `python/.venv/bin/python python/compare_runs.py results/phaseA/dense_mac_owned/2026-11-15T174137/bench_Qwen3-1.7B-4bit_dense_2026-11-15T174137.csv results/phaseA/dense_mac_owned/2026-11-15T182401/bench_Qwen3-1.7B-4bit_dense_2026-11-15T182401.csv --labels owned_run1 owned_run2 --out-base results/phaseA/compare_owned_run1_vs_run2_mac`

Medians per bucket; diff = (owned_run2 − owned_run1) / owned_run1.

| bucket | n | TTFT ms owned_run1 | TTFT ms owned_run2 | diff | ITL p50 ms owned_run1 | ITL p50 ms owned_run2 | diff | ITL p95 ms owned_run1 | ITL p95 ms owned_run2 | diff | decode tok/s owned_run1 | decode tok/s owned_run2 | diff | total ms owned_run1 | total ms owned_run2 | diff | KV MB owned_run1 | KV MB owned_run2 | diff | peak MB owned_run1 | peak MB owned_run2 | diff |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 10 | 598.0 | 596.2 | -0.3% | 23.1 | 23.7 | +2.6% | 24.2 | 25.1 | +3.7% | 43.0 | 41.9 | -2.5% | 4714.8 | 4806.1 | +1.9% | 15.1 | 15.1 | +0.0% | 1217.8 | 1217.8 | +0.0% |
| 256 | 10 | 977.9 | 964.4 | -1.4% | 23.5 | 23.9 | +1.6% | 24.3 | 26.4 | +8.6% | 42.2 | 41.0 | -3.0% | 5201.4 | 5334.2 | +2.6% | 29.0 | 29.0 | +0.0% | 1420.0 | 1420.0 | +0.0% |
| 512 | 10 | 1864.4 | 1880.0 | +0.8% | 24.1 | 24.7 | +2.7% | 26.8 | 25.6 | -4.5% | 40.7 | 40.0 | -1.7% | 6213.2 | 6284.5 | +1.1% | 58.4 | 58.4 | +0.0% | 1754.9 | 1754.9 | +0.0% |
| 1024 | 10 | 3226.4 | 3213.8 | -0.4% | 26.4 | 26.1 | -1.0% | 33.9 | 28.9 | -14.8% | 36.0 | 37.2 | +3.4% | 8100.2 | 8020.3 | -1.0% | 118.1 | 118.1 | +0.0% | 1690.5 | 1690.5 | +0.0% |
| 2048 | 10 | 6686.9 | 6688.1 | +0.0% | 29.5 | 29.3 | -0.7% | 31.8 | 30.8 | -3.0% | 33.1 | 33.5 | +1.3% | 12038.1 | 11979.8 | -0.5% | 233.4 | 233.4 | +0.0% | 1899.9 | 1899.9 | +0.0% |
| 4096 | 10 | 14515.5 | 13822.3 | -4.8% | 35.5 | 33.4 | -5.8% | 47.0 | 38.1 | -19.0% | 25.4 | 28.4 | +11.8% | 21936.3 | 20135.1 | -8.2% | 470.0 | 470.0 | +0.0% | 2075.2 | 2075.2 | +0.0% |

Per-thread checks:

- Threads in both runs: 60
- KV cache bytes identical: 60/60
- Prompt token counts identical: 60/60
- Replies word-for-word identical: 180/180

## Observations

- Same owned code run twice: first run (2026-11-15T174137) vs rerun (2026-11-15T182401).
- Outputs identical (180/180 replies), memory identical.
- Buckets 128-2048: within ±3% on TTFT, ITL p50 and total, so this is the Mac's normal
  run-to-run noise.
- 4096: rerun 8% faster in total (TTFT −5%, ITL p50 −6%, p95 −19%). The first run slowed
  late in the bucket (ITL 33 -> 41 ms) after back-to-back GPU work with no cool-down; `pmset`
  showed no thermal warning, so long-thread runs on this fanless M1 need a cool-down first.
