# Comparison: GQA-8 vs GQA-4-distilled (2026-11-27T022738)

- GQA-8: `results/kv_heads/bench_mac/GQA-8/2026-11-27T020624/bench_Qwen3-1.7B-4bit_GQA-8_2026-11-27T020624.csv`
- GQA-4-distilled: `results/kv_heads/bench_mac/GQA-4-distilled/2026-11-27T020624/bench_Qwen3-1.7B-4bit_GQA-4-distilled_2026-11-27T020624.csv`
- Command: `python/.venv/bin/python python/compare_runs.py results/kv_heads/bench_mac/GQA-8/2026-11-27T020624/bench_Qwen3-1.7B-4bit_GQA-8_2026-11-27T020624.csv results/kv_heads/bench_mac/GQA-4-distilled/2026-11-27T020624/bench_Qwen3-1.7B-4bit_GQA-4-distilled_2026-11-27T020624.csv --labels GQA-8 GQA-4-distilled --out-base results/kv_heads/comparison`

Medians per bucket; diff = (GQA-4-distilled − GQA-8) / GQA-8.

| bucket | n | TTFT ms GQA-8 | TTFT ms GQA-4-distilled | diff | ITL p50 ms GQA-8 | ITL p50 ms GQA-4-distilled | diff | ITL p95 ms GQA-8 | ITL p95 ms GQA-4-distilled | diff | decode tok/s GQA-8 | decode tok/s GQA-4-distilled | diff | total ms GQA-8 | total ms GQA-4-distilled | diff | KV MB GQA-8 | KV MB GQA-4-distilled | diff | peak MB GQA-8 | peak MB GQA-4-distilled | diff |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 10 | 597.7 | 576.4 | -3.6% | 22.8 | 22.1 | -3.0% | 25.0 | 24.2 | -3.1% | 43.1 | 44.6 | +3.3% | 4695.4 | 4545.8 | -3.2% | 15.1 | 7.5 | -50.0% | 1382.9 | 1360.6 | -1.6% |
| 256 | 10 | 966.9 | 930.7 | -3.7% | 23.1 | 22.3 | -3.4% | 25.3 | 24.4 | -3.6% | 42.4 | 44.2 | +4.1% | 5130.6 | 4937.3 | -3.8% | 29.0 | 14.5 | -50.0% | 1585.1 | 1555.5 | -1.9% |
| 512 | 10 | 1888.8 | 1828.3 | -3.2% | 23.7 | 22.7 | -4.3% | 26.0 | 25.0 | -4.2% | 41.1 | 43.1 | +5.0% | 6201.2 | 5933.9 | -4.3% | 58.4 | 29.2 | -50.0% | 1920.0 | 1872.8 | -2.5% |
| 1024 | 10 | 3227.6 | 3096.8 | -4.1% | 25.2 | 23.6 | -6.2% | 27.6 | 25.9 | -6.3% | 38.8 | 41.4 | +6.8% | 7799.0 | 7373.2 | -5.5% | 118.1 | 59.1 | -50.0% | 1855.6 | 1774.9 | -4.4% |
| 2048 | 10 | 6727.5 | 6462.6 | -3.9% | 28.2 | 25.5 | -9.6% | 31.0 | 28.0 | -9.7% | 34.5 | 38.2 | +10.7% | 11878.5 | 11075.1 | -6.8% | 233.4 | 116.7 | -50.0% | 2065.1 | 1935.7 | -6.3% |
| 4096 | 10 | 14399.9 | 13528.5 | -6.1% | 32.1 | 27.9 | -13.3% | 36.6 | 30.8 | -16.0% | 28.8 | 34.9 | +21.0% | 20192.6 | 18521.9 | -8.3% | 470.0 | 235.0 | -50.0% | 2240.4 | 2000.0 | -10.7% |

Per-thread checks:

- Threads in both runs: 60
- KV cache bytes identical: 0/60
- Prompt token counts identical: 60/60
- Replies word-for-word identical: 1/180

## Observations

_(fill in)_


## Observations (interleaved A/B: GQA-8 → GQA-4 distilled, medians over 10 threads per bucket)

| Bucket | ITL p50 ms | Decode tok/s | TTFT ms | Total 3 replies ms | KV MB | Peak MB |
|---|---|---|---|---|---|---|
| 128 | 22.8 → 22.1 (-3.0%) | 43.2 → 44.6 (+3.3%) | 598 → 576 (-3.6%) | 4695 → 4546 (-3.2%) | 15.1 → 7.5 | 1383 → 1361 |
| 256 | 23.1 → 22.3 (-3.4%) | 42.5 → 44.2 (+4.1%) | 967 → 931 (-3.7%) | 5131 → 4937 (-3.8%) | 29.0 → 14.5 | 1585 → 1555 |
| 512 | 23.7 → 22.7 (-4.3%) | 41.1 → 43.1 (+5.0%) | 1889 → 1828 (-3.2%) | 6201 → 5934 (-4.3%) | 58.4 → 29.2 | 1920 → 1873 |
| 1024 | 25.2 → 23.6 (-6.2%) | 38.8 → 41.4 (+6.8%) | 3228 → 3097 (-4.1%) | 7799 → 7373 (-5.5%) | 118 → 59 | 1856 → 1775 |
| 2048 | 28.2 → 25.5 (-9.6%) | 34.5 → 38.2 (+10.7%) | 6728 → 6463 (-3.9%) | 11880 → 11080 (-6.8%) | 233 → 117 | 2065 → 1936 |
| 4096 | 32.1 → 27.9 (-13.3%) | 28.8 → 34.9 (+21.0%) | 14400 → 13530 (-6.1%) | 20190 → 18520 (-8.3%) | 470 → 235 | 2240 → 2000 |

- **Clean and monotone once drift is controlled.** Every metric improves for GQA-4 at every bucket, and the gain grows with context.
- **Decode** is -3% ITL at 128 tokens and -13% at 4096, i.e. +21% decode tok/s at 4096. This matches `decode_ab.py` (-13%) and the kernel microbenchmark: attention over half the KV saves ~4 ms/token at 4096, and the ~22 ms of weight reads per token is unchanged.
- **TTFT** is -3% to -6%. Prefill is compute-bound, so fewer KV heads matter little.
- **Total time for 3 replies** is -3% to -8%.
- **Peak memory** is -22 MB at 128 and -240 MB at 4096, roughly the KV saving (235 MB). Both configs have the same resident weights here.
- KV halves exactly (fp16, 56 KiB/token for GQA-4).
- The sequential-sweep run (`comparison/2026-11-27T015812`) showed ±10% noise. The interleaved design is required for A/B comparisons on this Mac.
- **Quality caveat (`quality_mac/2026-11-27T005856`):** these speed gains only come with usable replies at ≤512 tokens, where the gain is just 3-4%. At 2048-4096, where the gain is 10-13%, distilled GQA-4 currently leaks `</think>` and drifts.
