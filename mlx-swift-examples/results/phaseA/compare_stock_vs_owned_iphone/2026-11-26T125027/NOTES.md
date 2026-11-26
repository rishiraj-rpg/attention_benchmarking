# Comparison: stock vs owned (2026-11-26T125027)

- stock: `results/bench_Qwen3-1.7B-4bit_dense_2026-11-02T215645.csv`
- owned: `results/phaseA/baseline_iphone_owned/2026-11-22T153724/bench_Qwen3-1.7B-4bit_baseline_2026-11-22T153724.csv`
- Command: `python/.venv/bin/python python/compare_runs.py results/bench_Qwen3-1.7B-4bit_dense_2026-11-02T215645.csv results/phaseA/baseline_iphone_owned/2026-11-22T153724/bench_Qwen3-1.7B-4bit_baseline_2026-11-22T153724.csv --labels stock owned --out-base results/phaseA/compare_stock_vs_owned_iphone`

Medians per bucket; diff = (owned − stock) / stock.

| bucket | n | TTFT ms stock | TTFT ms owned | diff | ITL p50 ms stock | ITL p50 ms owned | diff | ITL p95 ms stock | ITL p95 ms owned | diff | decode tok/s stock | decode tok/s owned | diff | total ms stock | total ms owned | diff | KV MB stock | KV MB owned | diff | peak MB stock | peak MB owned | diff |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 10 | 778.5 | 775.5 | -0.4% | 42.9 | 40.5 | -5.6% | 45.0 | 41.4 | -8.0% | 22.6 | 24.1 | +6.6% | 8567.3 | 8106.1 | -5.4% | 15.1 | 15.1 | +0.0% | 1119.5 | 1119.5 | +0.0% |
| 256 | 10 | 1326.7 | 1248.7 | -5.9% | 43.3 | 41.2 | -4.8% | 45.3 | 42.9 | -5.3% | 22.4 | 23.6 | +5.2% | 9193.9 | 8811.9 | -4.2% | 29.0 | 29.0 | +0.0% | 1230.8 | 1230.8 | +0.0% |
| 512 | 10 | 2451.8 | 2452.8 | +0.0% | 44.5 | 42.8 | -3.8% | 46.4 | 44.4 | -4.3% | 21.8 | 22.8 | +4.5% | 10583.0 | 10152.2 | -4.1% | 58.4 | 58.4 | +0.0% | 1486.8 | 1486.8 | +0.0% |
| 1024 | 10 | 4212.9 | 4324.1 | +2.6% | 45.9 | 44.8 | -2.3% | 47.2 | 46.4 | -1.6% | 21.2 | 21.7 | +2.5% | 12559.8 | 12425.0 | -1.1% | 118.1 | 118.1 | +0.0% | 1395.8 | 1395.8 | +0.0% |
| 2048 | 10 | 8781.5 | 8782.1 | +0.0% | 50.0 | 48.3 | -3.5% | 51.3 | 49.9 | -2.7% | 19.4 | 20.0 | +3.3% | 17903.6 | 17596.8 | -1.7% | 233.4 | 233.4 | +0.0% | 1663.5 | 1663.5 | +0.0% |
| 4096 | 10 | 18040.3 | 18006.1 | -0.2% | 59.5 | 57.3 | -3.8% | 61.1 | 58.5 | -4.3% | 16.2 | 16.9 | +4.4% | 28981.8 | 28368.5 | -2.1% | 470.0 | 470.0 | +0.0% | 2051.7 | 2051.7 | +0.0% |

Per-thread checks:

- Threads in both runs: 60
- KV cache bytes identical: 60/60
- Prompt token counts identical: 60/60
- Replies word-for-word identical: 180/180

## Observations

**Verdict: the owned Swift model (`OwnQwen3Model`) reproduces the stock baseline on the iPhone. Phase A passes.**

- **Outputs are identical:** 180/180 replies match word for word, prompt tokens 60/60, and KV cache bytes and peak memory 60/60 (same seeds). This agrees with the bit-exact equivalence check run on the phone on 2026-11-22 (report `../../equivalence_iphone/equivalence_2026-11-22T152840.txt`).
- **TTFT** is within −5.9% to +2.6% per bucket, inside the spread between threads in a bucket (up to ~23% at short buckets).
- **ITL p50** is 2–6% lower in every bucket, so the total is 1–5% lower. The code is bit-identical, so this is drift between the two days (Nov 2 vs Nov 22), not the code. A stock smoke test on Nov 22 (`../../equivalence_iphone/bench_Qwen3-1.7B-4bit_baseline_2026-11-22T152304.csv`, 1 thread per bucket) was also 5–6% faster on ITL than Nov 2 on the same threads. A same-day stock full run would be needed to separate the two exactly. That isn't needed here.
- Both runs used a Release build with the phone plugged in, and every thread started at thermal "nominal". Cool-down waits totalled 59 min (stock) and 71 min (owned).
- **Use the owned run (`../../baseline_iphone_owned/2026-11-22T153724`) as the iPhone Baseline reference** for the Phase B / attention-method comparisons, since those will run on the same owned code.
