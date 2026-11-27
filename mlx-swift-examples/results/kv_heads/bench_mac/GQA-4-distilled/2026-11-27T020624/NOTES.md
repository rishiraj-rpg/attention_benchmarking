# KV-head reduction: Mac benchmark (interleaved A/B), GQA-4-distilled (2026-11-27T020624)

- Command: `python/.venv/bin/python python/kv_heads/bench.py --n-kv 4` (GQA-8 and GQA-4-distilled interleaved per thread, alternating order; weights of both materialised first)
- Model: `mlx-community/Qwen3-1.7B-4bit`, GQA-4-distilled (attention weights `models/kv_heads/gqa4_distill/2026-11-26T202730/attn_weights.safetensors`), mlx 0.29.3, mlx-lm 0.29.1
- Machine: macOS-26.7.1-arm64-arm-64bit, Apple M1, 8 GB
- Git: `40d5415` (uncommitted changes)
- Workload: `workloads/dailydialog_buckets.json`, buckets [128, 256, 512, 1024, 2048, 4096], 60 runs, 1 warmup
- Per-run procedure identical to `python/bench_mac.py` (prefill chunks 512, 3 sequential replies x 60 tokens, EOS ignored, temp 0.7 / top-p 0.8 / top-k 20, seed 1000 + thread index, 30 s between buckets, nominal thermal before each run)
- Peak memory includes the resident weights of both configs (~1 GB stock + ~0.1 GB extra attention weights), identical for both, so differences = KV + activations
- Wall time (both configs): 20.8 min
- Summarize: `python/.venv/bin/python python/summarize.py results/kv_heads/bench_mac/GQA-4-distilled/2026-11-27T020624/bench_Qwen3-1.7B-4bit_GQA-4-distilled_2026-11-27T020624.csv`
