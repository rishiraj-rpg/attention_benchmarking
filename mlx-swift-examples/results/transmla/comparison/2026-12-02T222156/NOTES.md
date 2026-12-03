# Comparison: GQA-8 vs MLA-r512 (2026-12-02T222156)

- GQA-8: `results/transmla/bench_mac/GQA-8/2026-12-02T215053/bench_Qwen3-1.7B-4bit_GQA-8_2026-12-02T215053.csv`
- MLA-r512: `results/transmla/bench_mac/MLA-r512/2026-12-02T215053/bench_Qwen3-1.7B-4bit_MLA-r512_2026-12-02T215053.csv`
- Command: `python/.venv/bin/python python/compare_runs.py results/transmla/bench_mac/GQA-8/2026-12-02T215053/bench_Qwen3-1.7B-4bit_GQA-8_2026-12-02T215053.csv results/transmla/bench_mac/MLA-r512/2026-12-02T215053/bench_Qwen3-1.7B-4bit_MLA-r512_2026-12-02T215053.csv --labels GQA-8 MLA-r512 --out-base results/transmla/comparison`

Medians per bucket; diff = (MLA-r512 − GQA-8) / GQA-8.

| bucket | n | TTFT ms GQA-8 | TTFT ms MLA-r512 | diff | ITL p50 ms GQA-8 | ITL p50 ms MLA-r512 | diff | ITL p95 ms GQA-8 | ITL p95 ms MLA-r512 | diff | decode tok/s GQA-8 | decode tok/s MLA-r512 | diff | total ms GQA-8 | total ms MLA-r512 | diff | KV MB GQA-8 | KV MB MLA-r512 | diff | peak MB GQA-8 | peak MB MLA-r512 | diff |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 10 | 896.0 | 965.1 | +7.7% | 31.2 | 36.9 | +18.2% | 33.0 | 39.6 | +19.9% | 32.2 | 27.6 | -14.4% | 6397.4 | 7360.0 | +15.0% | 15.1 | 4.2 | -71.9% | 1334.3 | 1308.6 | -1.9% |
| 256 | 10 | 1306.8 | 1459.2 | +11.7% | 26.1 | 31.0 | +19.0% | 30.7 | 37.0 | +20.3% | 37.6 | 31.5 | -16.2% | 6043.9 | 7077.9 | +17.1% | 29.0 | 8.2 | -71.9% | 1536.5 | 1555.1 | +1.2% |
| 512 | 10 | 2392.1 | 2810.2 | +17.5% | 26.4 | 31.2 | +17.9% | 30.6 | 36.8 | +20.4% | 36.9 | 31.4 | -15.0% | 7070.3 | 8444.5 | +19.4% | 58.4 | 16.4 | -71.9% | 1871.4 | 2000.7 | +6.9% |
| 1024 | 10 | 4668.9 | 5613.1 | +20.2% | 27.1 | 32.0 | +18.1% | 33.6 | 35.5 | +5.7% | 35.6 | 30.6 | -14.0% | 9532.0 | 11339.5 | +19.0% | 118.1 | 33.2 | -71.9% | 1807.0 | 1933.1 | +7.0% |
| 2048 | 10 | 9542.1 | 12214.5 | +28.0% | 28.6 | 35.4 | +23.8% | 31.6 | 40.3 | +27.5% | 34.1 | 26.7 | -21.7% | 14734.5 | 18854.4 | +28.0% | 233.4 | 65.7 | -71.9% | 2016.4 | 2090.5 | +3.7% |
| 4096 | 10 | 20814.2 | 33717.6 | +62.0% | 37.5 | 52.5 | +40.0% | 46.7 | 58.0 | +24.2% | 24.6 | 18.4 | -25.1% | 28167.1 | 43468.7 | +54.3% | 470.0 | 132.2 | -71.9% | 2191.8 | 2219.9 | +1.3% |

Per-thread checks:

- Threads in both runs: 60
- KV cache bytes identical: 0/60
- Prompt token counts identical: 60/60
- Replies word-for-word identical: 7/180

## Observations

_(fill in)_
