# iPhone Baseline, owned model (2026-11-22T153724)

- **What:** full benchmark in the app (Run benchmark → Full run) with Model code = **Own copy** (`OwnQwen3Model`, `Applications/LLMEval/Models/OwnQwen3.swift`) and method **Baseline** (GQA over the full KV cache).
- **Setup:** iPhone 13 Pro, Release build, plugged in. `mlx-community/Qwen3-1.7B-4bit`, KV cache fp16.
- **Workload:** `workloads/dailydialog_buckets.json`, 10 threads × 6 buckets. 3 sequential replies × 60 tokens (EOS ignored), temp 0.7 / top-p 0.8 / top-k 20, seed 1000 + thread index.
- **Code:** uncommitted Steps 5–6 on top of git `bf83ae5`.
- **Run:** 15:37–17:05 UTC (88 min, of which 71 min were cool-down waits). All 60 threads started at "nominal"; 27 ended at "fair" (all 10 in the 4096 bucket).
- **Checks:** model_class `OwnQwen3Model` on all rows; prompt tokens match the workload 60/60; no `<think>`.
- **Files:** `summary_*.csv` / `.png` / `_box.png` / `_thermal.csv` from `python/summarize.py`.

| bucket | TTFT ms | ITL p50 ms | decode tok/s | total s | KV MB | peak MB |
|---|---|---|---|---|---|---|
| 128 | 776 | 40.5 | 24.1 | 8.1 | 15.1 | 1120 |
| 256 | 1249 | 41.2 | 23.6 | 8.8 | 29.0 | 1231 |
| 512 | 2453 | 42.8 | 22.8 | 10.2 | 58.4 | 1487 |
| 1024 | 4324 | 44.8 | 21.7 | 12.4 | 118.1 | 1396 |
| 2048 | 8782 | 48.3 | 20.0 | 17.6 | 233.4 | 1664 |
| 4096 | 18006 | 57.3 | 16.9 | 28.4 | 470.0 | 2052 |

## Observations
- Matches the Nov 2 stock baseline: identical replies, KV and peak memory; TTFT within noise; ITL 2–6% lower because of drift between the days. See `../../compare_stock_vs_owned_iphone/2026-11-26T125027/NOTES.md`.
- TTFT grows roughly linearly with prompt length (~4.4 ms/token at 4096). Prefill throughput peaks at ~240 tok/s around 1024 tokens.
- ITL rises from 40.5 to 57.3 ms (+41%) going from 128 to 4096 tokens. That growth is the attention/KV-read cost that the attention methods target. KV cache is 112 KB per token (470 MB at 4096).
- This is the **iPhone Baseline reference** for the later method comparisons.
