# Comparison: GQA-8 vs MLA-r512-fp16 (2026-12-03T001012)

- GQA-8: `results/transmla/bench_mac/GQA-8/2026-12-02T234222/bench_Qwen3-1.7B-4bit_GQA-8_2026-12-02T234222.csv`
- MLA-r512-fp16: `results/transmla/bench_mac/MLA-r512-fp16/2026-12-02T234222/bench_Qwen3-1.7B-4bit_MLA-r512-fp16_2026-12-02T234222.csv`
- Command: `python/.venv/bin/python python/compare_runs.py results/transmla/bench_mac/GQA-8/2026-12-02T234222/bench_Qwen3-1.7B-4bit_GQA-8_2026-12-02T234222.csv results/transmla/bench_mac/MLA-r512-fp16/2026-12-02T234222/bench_Qwen3-1.7B-4bit_MLA-r512-fp16_2026-12-02T234222.csv --labels GQA-8 MLA-r512-fp16 --out-base results/transmla/comparison`

Medians per bucket; diff = (MLA-r512-fp16 − GQA-8) / GQA-8.

| bucket | n | TTFT ms GQA-8 | TTFT ms MLA-r512-fp16 | diff | ITL p50 ms GQA-8 | ITL p50 ms MLA-r512-fp16 | diff | ITL p95 ms GQA-8 | ITL p95 ms MLA-r512-fp16 | diff | decode tok/s GQA-8 | decode tok/s MLA-r512-fp16 | diff | total ms GQA-8 | total ms MLA-r512-fp16 | diff | KV MB GQA-8 | KV MB MLA-r512-fp16 | diff | peak MB GQA-8 | peak MB MLA-r512-fp16 | diff |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 10 | 597.8 | 615.0 | +2.9% | 22.7 | 27.1 | +19.3% | 24.9 | 29.4 | +18.1% | 43.5 | 36.4 | -16.3% | 4668.9 | 5478.1 | +17.3% | 15.1 | 4.2 | -71.9% | 1334.3 | 1294.9 | -3.0% |
| 256 | 10 | 964.6 | 1004.2 | +4.1% | 23.0 | 27.5 | +19.6% | 25.3 | 29.7 | +17.4% | 43.0 | 36.0 | -16.3% | 5110.9 | 5924.1 | +15.9% | 29.0 | 8.2 | -71.9% | 1536.5 | 1523.9 | -0.8% |
| 512 | 10 | 1884.3 | 2078.1 | +10.3% | 23.7 | 28.4 | +19.6% | 26.0 | 30.5 | +17.6% | 41.5 | 34.8 | -16.2% | 6131.7 | 7161.9 | +16.8% | 58.4 | 16.4 | -71.9% | 1871.4 | 1968.7 | +5.2% |
| 1024 | 10 | 3240.9 | 3807.1 | +17.5% | 25.0 | 29.6 | +18.0% | 27.3 | 31.9 | +16.7% | 39.2 | 33.3 | -15.1% | 7750.8 | 9121.5 | +17.7% | 118.1 | 33.2 | -71.9% | 1807.0 | 1944.6 | +7.6% |
| 2048 | 10 | 7917.4 | 9583.0 | +21.0% | 28.3 | 32.1 | +13.6% | 30.9 | 35.6 | +15.3% | 34.8 | 30.0 | -13.6% | 12975.6 | 15475.8 | +19.3% | 233.4 | 65.7 | -71.9% | 2016.4 | 2098.1 | +4.1% |
| 4096 | 10 | 21167.4 | 31234.2 | +47.6% | 36.3 | 53.6 | +47.7% | 45.7 | 62.3 | +36.1% | 25.7 | 18.3 | -28.8% | 28175.7 | 41076.7 | +45.8% | 470.0 | 132.2 | -71.9% | 2191.8 | 2224.1 | +1.5% |

Per-thread checks:

- Threads in both runs: 60
- KV cache bytes identical: 0/60
- Prompt token counts identical: 60/60
- Replies word-for-word identical: 6/180

## Observations

_(fill in)_
