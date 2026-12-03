# Comparison: GQA-8 vs MLA-r512 (2026-12-02T213746)

- GQA-8: `results/transmla/bench_mac/GQA-8/2026-12-02T210321/bench_Qwen3-1.7B-4bit_GQA-8_2026-12-02T210321.csv`
- MLA-r512: `results/transmla/bench_mac/MLA-r512/2026-12-02T210321/bench_Qwen3-1.7B-4bit_MLA-r512_2026-12-02T210321.csv`
- Command: `python/.venv/bin/python python/compare_runs.py results/transmla/bench_mac/GQA-8/2026-12-02T210321/bench_Qwen3-1.7B-4bit_GQA-8_2026-12-02T210321.csv results/transmla/bench_mac/MLA-r512/2026-12-02T210321/bench_Qwen3-1.7B-4bit_MLA-r512_2026-12-02T210321.csv --labels GQA-8 MLA-r512 --out-base results/transmla/comparison`

Medians per bucket; diff = (MLA-r512 − GQA-8) / GQA-8.

| bucket | n | TTFT ms GQA-8 | TTFT ms MLA-r512 | diff | ITL p50 ms GQA-8 | ITL p50 ms MLA-r512 | diff | ITL p95 ms GQA-8 | ITL p95 ms MLA-r512 | diff | decode tok/s GQA-8 | decode tok/s MLA-r512 | diff | total ms GQA-8 | total ms MLA-r512 | diff | KV MB GQA-8 | KV MB MLA-r512 | diff | peak MB GQA-8 | peak MB MLA-r512 | diff |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 10 | 613.1 | 459.5 | -25.1% | 24.9 | 37.7 | +51.3% | 29.6 | 45.9 | +55.4% | 39.3 | 25.5 | -35.1% | 5157.4 | 7393.9 | +43.4% | 15.1 | 8.5 | -43.8% | 1334.3 | 1482.4 | +11.1% |
| 256 | 10 | 1139.4 | 1056.1 | -7.3% | 31.0 | 40.8 | +31.7% | 38.6 | 51.5 | +33.3% | 30.5 | 22.7 | -25.3% | 7041.9 | 9151.4 | +30.0% | 29.0 | 16.3 | -43.8% | 1536.5 | 1783.1 | +16.1% |
| 512 | 10 | 2808.5 | 2527.6 | -10.0% | 33.1 | 42.5 | +28.6% | 39.3 | 52.9 | +34.5% | 29.5 | 22.3 | -24.4% | 8927.1 | 10343.4 | +15.9% | 58.4 | 32.8 | -43.8% | 1871.4 | 2409.8 | +28.8% |
| 1024 | 10 | 4647.9 | 4302.6 | -7.4% | 28.4 | 41.6 | +46.5% | 35.6 | 49.2 | +38.0% | 33.9 | 23.4 | -31.1% | 9853.5 | 11844.4 | +20.2% | 118.1 | 66.4 | -43.7% | 1807.0 | 2286.1 | +26.5% |
| 2048 | 10 | 9159.9 | 9915.2 | +8.2% | 28.4 | 44.1 | +55.2% | 31.4 | 49.8 | +58.7% | 34.4 | 21.8 | -36.5% | 14322.0 | 18316.1 | +27.9% | 233.4 | 131.3 | -43.7% | 2016.4 | 2568.6 | +27.4% |
| 4096 | 10 | 21707.1 | 37931.9 | +74.7% | 41.2 | 59.2 | +43.8% | 46.3 | 97.0 | +109.6% | 24.0 | 13.7 | -43.1% | 29172.5 | 52604.3 | +80.3% | 470.0 | 264.4 | -43.7% | 2191.8 | 2724.0 | +24.3% |

Per-thread checks:

- Threads in both runs: 60
- KV cache bytes identical: 0/60
- Prompt token counts identical: 60/60
- Replies word-for-word identical: 6/180

## Observations

_(fill in)_

**INVALID for MLA speed/memory (found after the run):** the MLA matrices were built in float16 while the model runs in bfloat16, so the MLA path was promoted to float32 (cache stored in float32: KV only -44% instead of -72%, float32 attention math). Fixed in mla.MLAAttention (dtype = model dtype); rerun in a later bench_mac/<timestamp>. See results/transmla/LOG.md step 6.
