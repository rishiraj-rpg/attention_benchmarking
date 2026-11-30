# KV-head reduction: iPhone benchmark, GQA-4-distilled-own (2026-11-29T160327)

- Config: GQA-4 (distilled), Own copy (OwnQwen3Model); weights bundled from `models/kv_heads/export/Qwen3-1.7B-4bit-GQA4-distilled` (export/2026-11-27T111821); attention method Baseline (full KV cache)
- Device: iPhone 13 Pro (A15, 6 GB), Release build of LLMEval at commit `9a791ab`, plugged in (run by the user on 2026-11-29)
- Order: 2nd of 3 runs in one session (GQA-8 own → GQA-4 own → GQA-8 stock); 16:06–17:17 UTC (70 min), cool-wait total 57 min
- Workload `workloads/dailydialog_buckets.json` (60 threads, 128–4096), app benchmark procedure (3 sequential replies × 60 tokens, EOS ignored, seeded sampling, waits for nominal thermal state before each run)
- Checks: 60/60 prompt token counts match the JSON; 0 `<think>` leaks; 180 generated tokens per thread
- CSV copied from the app's Documents folder via results/kv_heads/bench_iphone/incoming/ (filename prefix added during transfer removed); summary via `python/summarize.py`
