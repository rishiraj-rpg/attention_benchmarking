# TransMLA step 6: Mac benchmark (interleaved A/B), GQA-8 (2026-12-02T210321)

- Command: `python/.venv/bin/python python/transmla/bench.py` (GQA-8 and MLA-r512 interleaved per thread, alternating order; weights of both materialised first)
- Model: `mlx-community/Qwen3-1.7B-4bit`, GQA-8 (stock), mlx 0.29.3, mlx-lm 0.29.1
- Machine: macOS-26.7.1-arm64-arm-64bit, Apple M1, 8 GB
- Git: `50b9b85` (uncommitted changes)
- Workload: `workloads/dailydialog_buckets.json`, buckets [128, 256, 512, 1024, 2048, 4096], 60 runs, 1 warmup
- Per-run procedure identical to `python/bench_mac.py` (prefill chunks 512, 3 sequential replies x 60 tokens, EOS ignored, temp 0.7 / top-p 0.8 / top-k 20, seed 1000 + thread index, 30 s between buckets, nominal thermal before each run)
- Peak memory includes the resident weights of both configs (stock ~1 GB incl. the unused-by-MLA v_proj, + 110 MB MLA matrices), identical for both, so differences = KV cache + activations
- Wall time (both configs): 34.1 min
- Summarize: `python/.venv/bin/python python/summarize.py results/transmla/bench_mac/GQA-8/2026-12-02T210321/bench_Qwen3-1.7B-4bit_GQA-8_2026-12-02T210321.csv`

**INVALID for MLA speed/memory (found after the run):** the MLA matrices were built in float16 while the model runs in bfloat16, so the MLA path was promoted to float32 (cache stored in float32: KV only -44% instead of -72%, float32 attention math). Fixed in mla.MLAAttention (dtype = model dtype); rerun in a later bench_mac/<timestamp>. See results/transmla/LOG.md step 6.
