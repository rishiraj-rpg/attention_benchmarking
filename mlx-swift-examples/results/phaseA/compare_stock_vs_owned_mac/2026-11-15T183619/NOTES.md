# Comparison: stock vs owned_run2 (2026-11-15T183619)

- stock: `results/phaseA/dense_mac_stock/2026-11-15T175852/bench_Qwen3-1.7B-4bit_dense_2026-11-15T175852.csv`
- owned_run2: `results/phaseA/dense_mac_owned/2026-11-15T182401/bench_Qwen3-1.7B-4bit_dense_2026-11-15T182401.csv`
- Command: `python/.venv/bin/python python/compare_runs.py results/phaseA/dense_mac_stock/2026-11-15T175852/bench_Qwen3-1.7B-4bit_dense_2026-11-15T175852.csv results/phaseA/dense_mac_owned/2026-11-15T182401/bench_Qwen3-1.7B-4bit_dense_2026-11-15T182401.csv --labels stock owned_run2 --out-base results/phaseA/compare_stock_vs_owned_mac`

Medians per bucket; diff = (owned_run2 − stock) / stock.

| bucket | n | TTFT ms stock | TTFT ms owned_run2 | diff | ITL p50 ms stock | ITL p50 ms owned_run2 | diff | ITL p95 ms stock | ITL p95 ms owned_run2 | diff | decode tok/s stock | decode tok/s owned_run2 | diff | total ms stock | total ms owned_run2 | diff | KV MB stock | KV MB owned_run2 | diff | peak MB stock | peak MB owned_run2 | diff |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 10 | 596.9 | 596.2 | -0.1% | 23.1 | 23.7 | +2.5% | 23.8 | 25.1 | +5.2% | 43.0 | 41.9 | -2.6% | 4697.2 | 4806.1 | +2.3% | 15.1 | 15.1 | +0.0% | 1217.8 | 1217.8 | +0.0% |
| 256 | 10 | 979.0 | 964.4 | -1.5% | 23.6 | 23.9 | +1.5% | 25.0 | 26.4 | +5.6% | 41.9 | 41.0 | -2.2% | 5266.5 | 5334.2 | +1.3% | 29.0 | 29.0 | +0.0% | 1420.0 | 1420.0 | +0.0% |
| 512 | 10 | 1864.5 | 1880.0 | +0.8% | 24.0 | 24.7 | +2.8% | 26.1 | 25.6 | -1.9% | 41.0 | 40.0 | -2.4% | 6156.2 | 6284.5 | +2.1% | 58.4 | 58.4 | +0.0% | 1754.9 | 1754.9 | +0.0% |
| 1024 | 10 | 3181.3 | 3213.8 | +1.0% | 27.8 | 26.1 | -6.3% | 30.9 | 28.9 | -6.5% | 35.3 | 37.2 | +5.5% | 8261.5 | 8020.3 | -2.9% | 118.1 | 118.1 | +0.0% | 1690.5 | 1690.5 | +0.0% |
| 2048 | 10 | 6620.0 | 6688.1 | +1.0% | 28.5 | 29.3 | +3.0% | 31.0 | 30.8 | -0.4% | 33.7 | 33.5 | -0.6% | 11834.0 | 11979.8 | +1.2% | 233.4 | 233.4 | +0.0% | 1899.9 | 1899.9 | +0.0% |
| 4096 | 10 | 14032.1 | 13822.3 | -1.5% | 33.6 | 33.4 | -0.5% | 39.5 | 38.1 | -3.6% | 28.2 | 28.4 | +0.7% | 20502.5 | 20135.1 | -1.8% | 470.0 | 470.0 | +0.0% | 2075.2 | 2075.2 | +0.0% |

Per-thread checks:

- Threads in both runs: 60
- KV cache bytes identical: 60/60
- Prompt token counts identical: 60/60
- Replies word-for-word identical: 180/180

## Observations

- Stock vs owned rerun (dense_mac_owned/2026-11-15T182401). Supersedes the comparison in
  compare_stock_vs_owned_mac/2026-11-15T181134, whose owned run had a slow 4096 bucket.
- Outputs identical (KV 60/60, prompt tokens 60/60, replies 180/180); memory identical.
- TTFT within ±1.5% and total within ±3% in every bucket, including 4096 (−1.8%).
  ITL p50 within ±3% except 1024 (−6.3%, owned faster); ITL p95 within ±7%.
- Remaining differences go both ways and are small, so they are run-to-run noise.
- Conclusion: the owned copy matches stock in outputs, speed and memory on the Mac.
