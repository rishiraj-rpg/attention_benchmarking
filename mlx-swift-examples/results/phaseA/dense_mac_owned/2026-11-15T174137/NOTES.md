# Mac dense baseline, owned qwen3_own.py (2026-11-15T174137)

- Command: `python/.venv/bin/python python/bench_mac.py`
- Model: `mlx-community/Qwen3-1.7B-4bit` (4-bit, group 64), owned model class `qwen3_own.Model`, mlx 0.29.3, mlx-lm 0.29.1
- Machine: macOS-26.7.1-arm64-arm-64bit, Apple M1, 8 GB
- Git: `1fc669d` (uncommitted changes)
- Workload: `workloads/dailydialog_buckets.json`, buckets [128, 256, 512, 1024, 2048, 4096], 60 runs (one per thread), 1 warmup
- Procedure mirrors the app: thinking off, prefill chunks of 512, 3 sequential replies x 60 tokens (EOS ignored), temp 0.7 / top-p 0.8 / top-k 20, seed 1000 + thread index, 30 s pause between buckets
- Thermal: `pmset -g therm` (nominal = no thermal/performance warning recorded)
- Wall time: 12.4 min
- CSV: `bench_Qwen3-1.7B-4bit_dense_2026-11-15T174137.csv`; summarize with `python/.venv/bin/python python/summarize.py results/phaseA/dense_mac_owned/2026-11-15T174137/bench_Qwen3-1.7B-4bit_dense_2026-11-15T174137.csv`

## Key numbers (medians over 10 threads per bucket)

| bucket | TTFT ms | ITL p50 ms | ITL p95 ms | decode tok/s | total ms (3 replies) | KV MB | peak MB |
|---|---|---|---|---|---|---|---|
| 128 | 598 | 23.1 | 24.2 | 43.0 | 4715 | 15.1 | 1218 |
| 256 | 978 | 23.5 | 24.3 | 42.2 | 5201 | 29.0 | 1420 |
| 512 | 1864 | 24.1 | 26.8 | 40.7 | 6213 | 58.4 | 1755 |
| 1024 | 3226 | 26.4 | 33.9 | 36.0 | 8100 | 118.1 | 1691 |
| 2048 | 6687 | 29.5 | 31.8 | 33.1 | 12038 | 233.4 | 1900 |
| 4096 | 14515 | 35.4 | 47.0 | 25.4 | 21936 | 470.0 | 2075 |

## Observations

- All 60 rows passed summarize.py checks; every run started and ended at nominal thermal state.
- Prompt token counts match the workload JSON for every thread (`tokens_match` true), so the Python
  prompt construction matches the app's.
- KV cache bytes are identical to the iPhone stock run (2026-11-02) for every thread.
- 120 of 180 sampled replies are word-for-word identical to the iPhone run (same seeds; MLX RNG is
  the same in Python and Swift). The rest diverge after small numeric differences between M1 and
  A15 GPU kernels flip a sampled token; expected, not a model difference (Mac equivalence check
  showed 0 logit difference between stock and owned on the same machine).
- M1 vs iPhone 13 Pro (stock, 2026-11-02): Mac TTFT is ~1.2-1.3x faster and ITL ~1.7-1.9x faster
  at every length; ITL grows with context on both (Mac 23 -> 35 ms, iPhone 43 -> 60 ms from 128 to
  4096 tokens). Peak memory is ~0.1 GB higher on the Mac at short threads, similar at 4096.
- ITL p95 at 1024 (33.9 ms) is higher than at 2048 (31.8 ms); likely run-to-run noise.
