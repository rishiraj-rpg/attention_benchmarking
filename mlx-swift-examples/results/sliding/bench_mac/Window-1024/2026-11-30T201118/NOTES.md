# Sliding window + sinks: Mac benchmark (interleaved), Window-1024 (2026-11-30T201118)

- Command: `python/.venv/bin/python python/sliding/bench.py` (configs Baseline, Window-256, Window-512, Window-1024 interleaved per thread, rotating order)
- Config: sliding window + 4 sinks, budget 1024 keys/layer/KV head (window 1020), SinkWindowCache
- Model: `mlx-community/Qwen3-1.7B-4bit` (4-bit), mlx 0.29.3, mlx-lm 0.29.1
- Machine: macOS-26.7.1-arm64-arm-64bit, Apple M1, 8 GB
- Git: `c26265b` (uncommitted changes)
- Workload: `workloads/dailydialog_buckets.json`, buckets [128, 256, 512, 1024, 2048, 4096], 60 threads, 1 warmup per config
- Per-run procedure: `bench_mac.generate` unchanged (prefill chunks 512, 3 sequential replies x 60 tokens, EOS ignored, temp 0.7 / top-p 0.8 / top-k 20, seed 1000 + thread index, 30 s between buckets, nominal thermal before each run); cache from model.make_cache, copies via SinkWindowCache.copy
- Wall time (all configs): 54.9 min
- Summarize: `python/.venv/bin/python python/summarize.py results/sliding/bench_mac/Window-1024/2026-11-30T201118/bench_Qwen3-1.7B-4bit_window-1024_2026-11-30T201118.csv`

## Observations

See `results/sliding/comparison_mac/2026-11-30T201118/NOTES.md` (all four configs compared).
