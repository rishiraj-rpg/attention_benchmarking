# KV-head reduction: Mac benchmark, GQA-8 (2026-11-27T013205)

- Command: `python/.venv/bin/python python/kv_heads/bench.py --n-kv 4` (config 1 of 2 in one process: GQA-8 then GQA-4-distilled)
- Model: `mlx-community/Qwen3-1.7B-4bit`, GQA-8 (stock), mlx 0.29.3, mlx-lm 0.29.1
- Machine: macOS-26.7.1-arm64-arm-64bit, Apple M1, 8 GB
- Git: `048ef8f` (uncommitted changes)
- Workload: `workloads/dailydialog_buckets.json`, buckets [128, 256, 512, 1024, 2048, 4096], 60 runs, 1 warmup
- Procedure identical to `python/bench_mac.py` (prefill chunks 512, 3 sequential replies x 60 tokens, EOS ignored, temp 0.7 / top-p 0.8 / top-k 20, seed 1000 + thread index, 30 s between buckets, nominal thermal before each thread)
- Wall time: 11.9 min
- Summarize: `python/.venv/bin/python python/summarize.py results/kv_heads/bench_mac/GQA-8/2026-11-27T013205/bench_Qwen3-1.7B-4bit_GQA-8_2026-11-27T013205.csv`
