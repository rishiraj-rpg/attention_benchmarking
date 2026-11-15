# Mac dense baseline, owned qwen3_own.py (2026-11-15T182401)

- Command: `python/.venv/bin/python python/bench_mac.py`
- Model: `mlx-community/Qwen3-1.7B-4bit` (4-bit, group 64), model class `qwen3_own.Model`, mlx 0.29.3, mlx-lm 0.29.1
- Machine: macOS-26.7.1-arm64-arm-64bit, Apple M1, 8 GB
- Git: `1fc669d` (uncommitted changes)
- Workload: `workloads/dailydialog_buckets.json`, buckets [128, 256, 512, 1024, 2048, 4096], 60 runs (one per thread), 1 warmup
- Procedure mirrors the app: thinking off, prefill chunks of 512, 3 sequential replies x 60 tokens (EOS ignored), temp 0.7 / top-p 0.8 / top-k 20, seed 1000 + thread index, 30 s pause between buckets
- Thermal: `pmset -g therm` (nominal = no thermal/performance warning recorded)
- Wall time: 12.0 min
- CSV: `bench_Qwen3-1.7B-4bit_dense_2026-11-15T182401.csv`; summarize with `python/.venv/bin/python python/summarize.py results/phaseA/dense_mac_owned/2026-11-15T182401/bench_Qwen3-1.7B-4bit_dense_2026-11-15T182401.csv`

## Observations

- Rerun of dense_mac_owned/2026-11-15T174137 (requested after that run looked slow at 4096).
  Started after a 3-minute idle cool-down, right after the stock run had finished.
- All 60 rows passed summarize.py checks; all nominal per `pmset`.
- Medians (TTFT / ITL p50 / total for 3 replies): 128: 596 ms / 23.7 ms / 4.8 s;
  1024: 3.21 s / 26.1 ms / 8.0 s; 4096: 13.8 s / 33.4 ms / 20.1 s. KV and peak memory unchanged.
- vs. stock (dense_mac_stock/2026-11-15T175852): every bucket within ±3% on TTFT and total,
  ITL p50 within ±3% except 1024 (−6%); 180/180 replies identical.
- vs. first owned run: 4096 now 8% faster in total (ITL p50 −6%, p95 −19%); other buckets
  within ±3%. The first run's 4096 bucket was slowed by machine state, not code.
- This run replaces 2026-11-15T174137 as the Mac dense reference (owned code).
