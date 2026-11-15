# Mac dense baseline, stock mlx-lm Qwen3 (2026-11-15T175852)

- Command: `python/.venv/bin/python python/bench_mac.py --stock`
- Model: `mlx-community/Qwen3-1.7B-4bit` (4-bit, group 64), model class `mlx_lm.models.qwen3.Model`, mlx 0.29.3, mlx-lm 0.29.1
- Machine: macOS-26.7.1-arm64-arm-64bit, Apple M1, 8 GB
- Git: `1fc669d` (uncommitted changes)
- Workload: `workloads/dailydialog_buckets.json`, buckets [128, 256, 512, 1024, 2048, 4096], 60 runs (one per thread), 1 warmup
- Procedure mirrors the app: thinking off, prefill chunks of 512, 3 sequential replies x 60 tokens (EOS ignored), temp 0.7 / top-p 0.8 / top-k 20, seed 1000 + thread index, 30 s pause between buckets
- Thermal: `pmset -g therm` (nominal = no thermal/performance warning recorded)
- Wall time: 12.1 min
- CSV: `bench_Qwen3-1.7B-4bit_dense_2026-11-15T175852.csv`; summarize with `python/.venv/bin/python python/summarize.py results/phaseA/dense_mac_stock/2026-11-15T175852/bench_Qwen3-1.7B-4bit_dense_2026-11-15T175852.csv`

## Observations

- Library (stock mlx-lm) Qwen3, run to compare speed against the owned copy on the Mac.
- All 60 rows passed summarize.py checks; all nominal per `pmset`.
- Medians (TTFT / ITL p50 / total for 3 replies): 128: 597 ms / 23.1 ms / 4.7 s;
  1024: 3.18 s / 27.8 ms / 8.3 s; 4096: 14.0 s / 33.6 ms / 20.5 s.
- Comparison with the owned copy: compare_stock_vs_owned_mac/2026-11-15T183619 (within noise).
