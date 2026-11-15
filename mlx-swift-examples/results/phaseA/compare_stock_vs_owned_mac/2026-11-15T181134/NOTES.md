> **Superseded** by compare_stock_vs_owned_mac/2026-11-15T183619 (owned rerun after a cool-down).
> Kept for the record; its owned run's 4096 bucket was slowed by machine state.

# Comparison: stock vs owned (2026-11-15T181134)

- stock: `results/phaseA/dense_mac_stock/2026-11-15T175852/bench_Qwen3-1.7B-4bit_dense_2026-11-15T175852.csv`
- owned: `results/phaseA/dense_mac_owned/2026-11-15T174137/bench_Qwen3-1.7B-4bit_dense_2026-11-15T174137.csv`
- Command: `python/.venv/bin/python python/compare_runs.py results/phaseA/dense_mac_stock/2026-11-15T175852/bench_Qwen3-1.7B-4bit_dense_2026-11-15T175852.csv results/phaseA/dense_mac_owned/2026-11-15T174137/bench_Qwen3-1.7B-4bit_dense_2026-11-15T174137.csv --labels stock owned --out-base results/phaseA/compare_stock_vs_owned_mac`

Medians per bucket; diff = (owned − stock) / stock.

| bucket | n | TTFT ms stock | TTFT ms owned | diff | ITL p50 ms stock | ITL p50 ms owned | diff | ITL p95 ms stock | ITL p95 ms owned | diff | decode tok/s stock | decode tok/s owned | diff | total ms stock | total ms owned | diff | KV MB stock | KV MB owned | diff | peak MB stock | peak MB owned | diff |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 10 | 596.9 | 598.0 | +0.2% | 23.1 | 23.1 | -0.1% | 23.8 | 24.2 | +1.4% | 43.0 | 43.0 | -0.1% | 4697.2 | 4714.8 | +0.4% | 15.1 | 15.1 | +0.0% | 1217.8 | 1217.8 | +0.0% |
| 256 | 10 | 979.0 | 977.9 | -0.1% | 23.6 | 23.5 | -0.1% | 25.0 | 24.3 | -2.8% | 41.9 | 42.2 | +0.8% | 5266.5 | 5201.4 | -1.2% | 29.0 | 29.0 | +0.0% | 1420.0 | 1420.0 | +0.0% |
| 512 | 10 | 1864.5 | 1864.4 | -0.0% | 24.0 | 24.1 | +0.1% | 26.1 | 26.8 | +2.7% | 41.0 | 40.7 | -0.7% | 6156.2 | 6213.2 | +0.9% | 58.4 | 58.4 | +0.0% | 1754.9 | 1754.9 | +0.0% |
| 1024 | 10 | 3181.3 | 3226.4 | +1.4% | 27.8 | 26.4 | -5.3% | 30.9 | 33.9 | +9.8% | 35.3 | 36.0 | +2.1% | 8261.5 | 8100.2 | -2.0% | 118.1 | 118.1 | +0.0% | 1690.5 | 1690.5 | +0.0% |
| 2048 | 10 | 6620.0 | 6686.9 | +1.0% | 28.5 | 29.5 | +3.8% | 31.0 | 31.8 | +2.6% | 33.7 | 33.1 | -1.9% | 11834.0 | 12038.1 | +1.7% | 233.4 | 233.4 | +0.0% | 1899.9 | 1899.9 | +0.0% |
| 4096 | 10 | 14032.1 | 14515.5 | +3.4% | 33.6 | 35.5 | +5.6% | 39.5 | 47.0 | +19.0% | 28.2 | 25.4 | -10.0% | 20502.5 | 21936.3 | +7.0% | 470.0 | 470.0 | +0.0% | 2075.2 | 2075.2 | +0.0% |

Per-thread checks:

- Threads in both runs: 60
- KV cache bytes identical: 60/60
- Prompt token counts identical: 60/60
- Replies word-for-word identical: 180/180

## Observations

- Outputs identical: KV bytes 60/60, prompt tokens 60/60, and all 180 sampled replies word-for-word
  identical, as expected from the Mac equivalence check (0 logit difference).
- Peak memory and KV cache size identical in every bucket.
- Timing medians within ±2% for buckets 128-2048 (ITL p95 up to ~10%, a noisy tail statistic).
- 4096: owned run is ~3% slower TTFT, ~6% slower ITL p50, ~7% slower total. Per-thread values show
  the owned run drifting upward late in the bucket (ITL p50 33 -> 41 ms, TTFT up to 17 s) while the
  stock run stayed flat (one outlier, 40 ms). Since the code is identical (same outputs, same
  kernels), this is machine-state noise (sustained load on a passively cooled, 8 GB M1, running
  right after the equivalence check), not a model difference. `pmset` reported no thermal warning
  in either run, so it is not a sensitive enough thermal signal on the Mac.
- Conclusion: the owned copy reproduces stock outputs exactly and has the same speed and memory
  within run-to-run noise. The owned run (dense_mac_owned/2026-11-15T174137) is kept as the Mac
  dense reference.
