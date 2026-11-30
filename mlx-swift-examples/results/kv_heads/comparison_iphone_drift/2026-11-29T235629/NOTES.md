# Comparison: GQA-8-own vs GQA-8-stock (2026-11-29T235629)

- GQA-8-own: `results/kv_heads/bench_iphone/GQA-8-own/2026-11-29T145403/bench_Qwen3-1.7B-4bit_baseline_2026-11-29T145403.csv`
- GQA-8-stock: `results/kv_heads/bench_iphone/GQA-8-stock/2026-11-29T172713/bench_Qwen3-1.7B-4bit_baseline_2026-11-29T172713.csv`
- Command: `python/.venv/bin/python python/compare_runs.py results/kv_heads/bench_iphone/GQA-8-own/2026-11-29T145403/bench_Qwen3-1.7B-4bit_baseline_2026-11-29T145403.csv results/kv_heads/bench_iphone/GQA-8-stock/2026-11-29T172713/bench_Qwen3-1.7B-4bit_baseline_2026-11-29T172713.csv --labels GQA-8-own GQA-8-stock --out-base results/kv_heads/comparison_iphone_drift`

Medians per bucket; diff = (GQA-8-stock − GQA-8-own) / GQA-8-own.

| bucket | n | TTFT ms GQA-8-own | TTFT ms GQA-8-stock | diff | ITL p50 ms GQA-8-own | ITL p50 ms GQA-8-stock | diff | ITL p95 ms GQA-8-own | ITL p95 ms GQA-8-stock | diff | decode tok/s GQA-8-own | decode tok/s GQA-8-stock | diff | total ms GQA-8-own | total ms GQA-8-stock | diff | KV MB GQA-8-own | KV MB GQA-8-stock | diff | peak MB GQA-8-own | peak MB GQA-8-stock | diff |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 10 | 775.3 | 776.0 | +0.1% | 40.8 | 40.6 | -0.5% | 42.3 | 41.6 | -1.5% | 23.9 | 24.0 | +0.7% | 8200.3 | 8125.3 | -0.9% | 15.1 | 15.1 | +0.0% | 1119.5 | 1119.5 | +0.0% |
| 256 | 10 | 1261.2 | 1258.2 | -0.2% | 40.9 | 40.9 | +0.2% | 42.4 | 42.0 | -0.9% | 23.8 | 23.8 | +0.1% | 8778.2 | 8699.2 | -0.9% | 29.0 | 29.0 | +0.0% | 1230.8 | 1230.8 | +0.0% |
| 512 | 10 | 2451.1 | 2450.4 | -0.0% | 42.2 | 42.6 | +1.2% | 43.3 | 44.0 | +1.6% | 23.0 | 22.8 | -1.0% | 10061.6 | 10118.3 | +0.6% | 58.4 | 58.4 | +0.0% | 1486.8 | 1486.8 | +0.0% |
| 1024 | 10 | 4195.2 | 4194.8 | -0.0% | 44.8 | 44.9 | +0.1% | 46.0 | 46.0 | +0.0% | 21.7 | 21.7 | -0.3% | 12364.8 | 12385.0 | +0.2% | 118.1 | 118.1 | +0.0% | 1395.8 | 1395.8 | +0.0% |
| 2048 | 10 | 8755.7 | 8757.2 | +0.0% | 48.5 | 48.3 | -0.2% | 49.5 | 49.6 | +0.1% | 20.0 | 20.0 | +0.0% | 17618.7 | 17622.2 | +0.0% | 233.4 | 233.4 | +0.0% | 1663.5 | 1663.5 | +0.0% |
| 4096 | 10 | 18004.1 | 17967.8 | -0.2% | 57.2 | 57.1 | -0.2% | 58.8 | 58.2 | -1.0% | 16.9 | 17.0 | +0.3% | 28427.6 | 28403.0 | -0.1% | 470.0 | 470.0 | +0.0% | 2051.7 | 2051.7 | +0.0% |

Per-thread checks:

- Threads in both runs: 60
- KV cache bytes identical: 60/60
- Prompt token counts identical: 60/60
- Replies word-for-word identical: 180/180

## Observations

- Drift check: GQA-8 with own code (run 1, 14:54) vs stock code (run 3, 17:27, ~2.5 h later). All medians within 1.6% (most within 0.5%). KV and peak memory identical, replies 180/180 identical (seeded sampling, stock == own).
- The phone benchmark is stable across a 4.5 h session with thermal waits, so single sequential runs per config are adequate for effects ≥ ~2%.
