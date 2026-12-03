# TransMLA step 6: Mac benchmark (interleaved A/B), MLA-r512-fp16 (2026-12-02T234222)

- Command: `python/.venv/bin/python python/transmla/bench.py --attn-dtype float16` (GQA-8 and MLA-r512-fp16 interleaved per thread, alternating order; weights of both materialised first)
- Model: `mlx-community/Qwen3-1.7B-4bit`, MLA-r512-fp16 (MLA weights `models/transmla/recovery/2026-12-02T171910/mla_weights.safetensors`, rank 512, new matrices 8-bit group 64 = 110 MB, MLA part in float16, fast score matmuls), mlx 0.29.3, mlx-lm 0.29.1
- Machine: macOS-26.7.1-arm64-arm-64bit, Apple M1, 8 GB
- Git: `50b9b85` (uncommitted changes)
- Workload: `workloads/dailydialog_buckets.json`, buckets [128, 256, 512, 1024, 2048, 4096], 60 runs, 1 warmup
- Per-run procedure identical to `python/bench_mac.py` (prefill chunks 512, 3 sequential replies x 60 tokens, EOS ignored, temp 0.7 / top-p 0.8 / top-k 20, seed 1000 + thread index, 30 s between buckets, nominal thermal before each run)
- Peak memory includes the resident weights of both configs (stock ~1 GB incl. the unused-by-MLA v_proj, + 110 MB MLA matrices), identical for both, so differences = KV cache + activations
- Wall time (both configs): 27.5 min
- Summarize: `python/.venv/bin/python python/summarize.py results/transmla/bench_mac/MLA-r512-fp16/2026-12-02T234222/bench_Qwen3-1.7B-4bit_MLA-r512-fp16_2026-12-02T234222.csv`
