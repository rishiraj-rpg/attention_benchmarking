# Comparison: GQA-8 vs MLA (2026-12-03T210406)

- GQA-8: `results/sliding/bench_iphone/Baseline/2026-12-01T182728/bench_Qwen3-1.7B-4bit_baseline_2026-12-01T182728.csv`
- MLA: `results/transmla/bench_iphone/MLA/2026-12-03T221504/bench_Qwen3-1.7B-4bit-MLA-r512_mla_2026-12-03T221504.csv`
- Command: `python/.venv/bin/python python/compare_runs.py results/sliding/bench_iphone/Baseline/2026-12-01T182728/bench_Qwen3-1.7B-4bit_baseline_2026-12-01T182728.csv results/transmla/bench_iphone/MLA/2026-12-03T221504/bench_Qwen3-1.7B-4bit-MLA-r512_mla_2026-12-03T221504.csv --labels GQA-8 MLA --out-base results/transmla/comparison_iphone`

Medians per bucket; diff = (MLA − GQA-8) / GQA-8.

| bucket | n | TTFT ms GQA-8 | TTFT ms MLA | diff | ITL p50 ms GQA-8 | ITL p50 ms MLA | diff | ITL p95 ms GQA-8 | ITL p95 ms MLA | diff | decode tok/s GQA-8 | decode tok/s MLA | diff | total ms GQA-8 | total ms MLA | diff | KV MB GQA-8 | KV MB MLA | diff | peak MB GQA-8 | peak MB MLA | diff |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 10 | 775.9 | 817.9 | +5.4% | 40.4 | 48.5 | +20.0% | 41.5 | 50.1 | +20.8% | 24.1 | 20.2 | -16.4% | 8105.8 | 9645.3 | +19.0% | 15.1 | 4.2 | -71.9% | 1119.5 | 1181.3 | +5.5% |
| 256 | 10 | 1249.8 | 1320.2 | +5.6% | 40.8 | 48.8 | +19.6% | 41.7 | 50.0 | +19.9% | 23.9 | 20.1 | -16.0% | 8730.8 | 10146.0 | +16.2% | 29.0 | 8.2 | -71.9% | 1230.8 | 1321.0 | +7.3% |
| 512 | 10 | 2450.6 | 2699.6 | +10.2% | 42.1 | 49.4 | +17.4% | 43.2 | 50.5 | +16.9% | 23.1 | 19.8 | -14.2% | 10074.2 | 11625.5 | +15.4% | 58.4 | 16.4 | -71.9% | 1486.8 | 1673.4 | +12.6% |
| 1024 | 10 | 4196.6 | 5003.9 | +19.2% | 44.8 | 50.2 | +12.0% | 45.9 | 51.3 | +11.7% | 21.7 | 19.5 | -10.0% | 12357.2 | 14062.6 | +13.8% | 118.1 | 33.2 | -71.9% | 1395.8 | 1742.5 | +24.8% |
| 2048 | 10 | 8753.2 | 11411.9 | +30.4% | 48.2 | 52.9 | +9.8% | 49.3 | 54.1 | +9.7% | 20.1 | 18.5 | -8.0% | 17618.6 | 20973.8 | +19.0% | 233.4 | 65.7 | -71.9% | 1663.5 | 1963.9 | +18.1% |
| 4096 | 10 | 18014.5 | 27910.8 | +54.9% | 57.3 | 58.8 | +2.7% | 58.6 | 60.0 | +2.3% | 16.9 | 16.7 | -1.2% | 28378.0 | 38496.4 | +35.7% | 470.0 | 132.2 | -71.9% | 2051.7 | 2031.3 | -1.0% |

Per-thread checks:

- Threads in both runs: 60
- KV cache bytes identical: 0/60
- Prompt token counts identical: 60/60
- Replies word-for-word identical: 6/180

## Observations

_(fill in)_

## Observations (TransMLA step 8, iPhone 13 Pro, Release)

- GQA-8 = existing Baseline run `results/sliding/bench_iphone/Baseline/2026-12-01T182728` (no re-run: baseline code unchanged; the two earlier GQA-8 iPhone runs, 11-29 and 12-01, agree within 2% on every metric, `results/transmla/comparison_iphone_drift/2026-12-03T210407`). MLA = `results/transmla/bench_iphone/MLA/2026-12-03T221504` (54/60 threads started nominal, 6 fair; 0 think leaks; prompt tokens 60/60 equal).
- **KV cache −71.9% at every length** (470 → 132 MB at 4096), as designed.
- **Decode (ITL p50):** MLA slower, but the gap shrinks with length: +8.1 ms (+20%) at 128 → +1.5 ms (+2.7%) at 4096. Fixed per-token cost of the extra MLA ops / 8-bit weights, partly offset by reading 3.6x less KV as the cache grows. Extrapolated crossover just beyond 4096 tokens. (Mac: +4.5 ms flat.)
- **Prefill (TTFT):** MLA slower and worse with length: +5% at 128 → +55% at 4096. The absorbed form is used for prefill too: scores over 576 dims per head (vs 128) with explicit matmul + float32 softmax instead of fused SDPA. DeepSeek prefills in the decompressed form; not done here.
- **Total for 3 replies:** +14% to +36% (worst at 4096, from TTFT).
- **Peak memory:** not reduced; +5% to +25% at 128–2048 (explicit float32 score matrices and extra weights in prefill), −1% at 4096 where the KV saving catches up.
- Replies equal 6/180: expected (different model; quality measured on the Mac, step 7).
- Conclusion matches the Mac: MLA delivers the memory saving of the KV cache but no speed gain at these lengths on the phone with stock MLX ops.
